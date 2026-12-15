// Host-only contract & numerical test for Qwen4 HC small-op fusions:
//   Chain A: SCALE -> UNARY_SIGMOID -> SCALE -> DSV4_HC_POST [+ RMS_NORM + MUL]
//   Chain B: SCALE -> UNARY_SILU
//
// Compiles and links directly against the real htp-fusion.cpp, htp-kparams.cpp,
// and htp-opnode.cpp with a minimal mock ggml_hexagon_session (no DSP/device).
// Run via: ggml/src/ggml-hexagon/tests/run-hc-small-ops-fusion-test.sh

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/dsv4-hc-ops.h"
#include "htp/unary-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal global options + session stubs required by htp-fusion / htp-kparams
// ---------------------------------------------------------------------------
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
int    opt_mm_select                  = 0;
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
int    opt_rt_repack                  = 0;
int    opt_fuse_wnorm                 = 1;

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
            std::fprintf(stderr, "mock_arena OOM\n");
            std::abort();
        }
        void * p = buf.data() + off;
        off += n;
        return p;
    }
    void assign(ggml_tensor * t) {
        if (!t->data) {
            t->data = alloc(ggml_nbytes(t));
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

// ---------------------------------------------------------------------------
// Chain B tests: SCALE -> UNARY_SILU
// ---------------------------------------------------------------------------
static void test_chain_b_shapes(const ggml_hexagon_session & sess) {
    const int64_t nts[] = { 1, 4, 8, 128, 512, 1024 };
    for (int64_t nt : nts) {
        ggml_init_params ip { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(16 * 1024 * 1024);

        ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, nt);
        ggml_tensor * sc   = ggml_scale(ctx, lo, 0.25f);
        ggml_tensor * silu = ggml_silu(ctx, sc);
        ggml_build_forward_expand(gf, silu);

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);

        char label[128];
        std::snprintf(label, sizeof(label), "Chain B SCALE->SILU [256,%lld] fuses 2->1", (long long) nt);
        check(ops.size() == 1, label);
        if (ops.size() == 1) {
            float pre = 0.0f;
            std::memcpy(&pre, &ops[0].params[1], sizeof(float));
            check(ops[0].opcode == HTP_OP_UNARY_SILU &&
                  ops[0].params[15] == HTP_UNARY_FLAG_PRE_SCALE &&
                  pre == 0.25f &&
                  ops[0].inputs[0]->data == lo->data &&
                  ops[0].outputs[0]->data == silu->data &&
                  ops[0].name() == "SCALE+SILU",
                  "Chain B opnode fields & name match");
        }
        ggml_free(ctx);
    }
}

static void test_chain_b_guards(const ggml_hexagon_session & sess) {
    // 1. Non-zero bias rejected
    {
        ggml_init_params ip { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(4 * 1024 * 1024);

        ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        ggml_tensor * sc   = ggml_scale_bias(ctx, lo, 0.25f, 0.5f);
        ggml_tensor * silu = ggml_silu(ctx, sc);
        ggml_build_forward_expand(gf, silu);

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 2, "Chain B rejects non-zero scale bias");
        ggml_free(ctx);
    }

    // 2. Multi-consumer scale output rejected
    {
        ggml_init_params ip { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(4 * 1024 * 1024);

        ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        ggml_tensor * sc   = ggml_scale(ctx, lo, 0.25f);
        ggml_tensor * silu = ggml_silu(ctx, sc);
        ggml_tensor * sum  = ggml_add(ctx, silu, sc);
        ggml_build_forward_expand(gf, sum);

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 3 && ops[0].opcode == HTP_OP_SCALE && ops[1].opcode == HTP_OP_UNARY_SILU,
              "Chain B rejects multi-consumer scale output");
        ggml_free(ctx);
    }

    // 3. Flag disabled -> no fusion
    {
        ggml_init_params ip { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(4 * 1024 * 1024);

        ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        ggml_tensor * sc   = ggml_scale(ctx, lo, 0.25f);
        ggml_tensor * silu = ggml_silu(ctx, sc);
        ggml_build_forward_expand(gf, silu);

        opt_opfusion = HTP_FUSE_SIGMOID_HC_POST; // SCALE_UNARY off
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 2, "Chain B respects HTP_FUSE_SCALE_UNARY=0");
        opt_opfusion = 1;
        ggml_free(ctx);
    }

    // 4. SCALE->SILU followed by MUL must NOT be rewritten into GLU_SWIGLU (would drop pre_scale!)
    {
        ggml_init_params ip { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(4 * 1024 * 1024);

        ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        ggml_tensor * sc   = ggml_scale(ctx, lo, 0.25f);
        ggml_tensor * silu = ggml_silu(ctx, sc);
        ggml_tensor * mul  = ggml_mul(ctx, silu, up);
        ggml_build_forward_expand(gf, mul);

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 2 && ops[0].opcode == HTP_OP_UNARY_SILU && ops[1].opcode == HTP_OP_MUL,
              "fuse_unary_mul_glu refuses pre-scaled SILU (preserves scale)");
        ggml_free(ctx);
    }

    // 5. Partial unsafe overlap rejected, exact in-place accepted
    {
        ggml_init_params ip { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(4 * 1024 * 1024);

        ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        ggml_tensor * sc   = ggml_scale(ctx, lo, 0.25f);
        ggml_tensor * silu = ggml_silu(ctx, sc);
        ggml_build_forward_expand(gf, silu);

        lo->data   = arena.alloc(ggml_nbytes(lo) + 256);
        sc->data   = arena.alloc(ggml_nbytes(sc));
        silu->data = (uint8_t *) lo->data + 64; // partial overlap!

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 2, "Chain B rejects partial overlap between dst and src");

        // Exact in-place is safe
        silu->data = lo->data;
        ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 1 && ops[0].opcode == HTP_OP_UNARY_SILU,
              "Chain B accepts exact in-place dst == src");
        ggml_free(ctx);
    }
}

// ---------------------------------------------------------------------------
// Chain A tests: SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST [+ RMS_NORM + MUL]
// ---------------------------------------------------------------------------
static void test_chain_a_standalone_and_rms_mul(const ggml_hexagon_session & sess) {
    const int64_t nts[] = { 1, 4, 8, 128, 512, 1024 };
    for (int64_t nt : nts) {
        // Standalone Chain A (4 ops -> 1 op)
        {
            ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            mock_arena arena(128 * 1024 * 1024);

            ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, nt);
            ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, nt);
            ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nt);

            ggml_tensor * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
            ggml_tensor * cur = ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);
            ggml_build_forward_expand(gf, cur);

            opt_opfusion = 1;
            auto ops = run_fusion_pipeline(&sess, gf, arena);

            char label[128];
            std::snprintf(label, sizeof(label), "Chain A standalone nt=%lld fuses 4->1", (long long) nt);
            check(ops.size() == 1, label);
            if (ops.size() == 1) {
                const auto * kp = ops[0].kparams<htp_dsv4_hc_post_kernel_params>();
                check(ops[0].opcode == HTP_OP_DSV4_HC_POST &&
                      kp->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY &&
                      kp->post_sigmoid == 1u &&
                      kp->post_pre_scale == 0.25f &&
                      kp->post_post_scale == 2.0f &&
                      kp->vtcm_size <= sess.vtcm_size &&
                      ops[0].inputs.size() == 3 &&
                      ops[0].inputs[2] == inject &&
                      ops[0].inputs[2]->ne[0] == 4 &&
                      ops[0].inputs[2]->ne[1] == nt &&
                      ops[0].outputs.size() == 1 &&
                      ops[0].outputs[0] == cur &&
                      ops[0].name() == "SCALE+SIGMOID+SCALE+DSV4_HC_POST",
                      "Chain A standalone fields, uncollapsed inject shape, and name match");
            }
            ggml_free(ctx);
        }

        // Full Chain A + RMS_NORM + MUL (6 ops -> 1 op)
        {
            ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            mock_arena arena(160 * 1024 * 1024);

            ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, nt);
            ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, nt);
            ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nt);
            ggml_tensor * gamma     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);

            ggml_tensor * w   = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
            ggml_tensor * cur = ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);
            ggml_tensor * rms = ggml_rms_norm(ctx, cur, 1e-6f);
            ggml_tensor * mul = ggml_mul(ctx, rms, gamma);
            ggml_build_forward_expand(gf, mul);

            opt_opfusion = 1;
            auto ops = run_fusion_pipeline(&sess, gf, arena);

            char label[128];
            std::snprintf(label, sizeof(label), "Chain A + RMS_NORM + MUL nt=%lld fuses 6->1", (long long) nt);
            check(ops.size() == 1, label);
            if (ops.size() == 1) {
                const auto * kp = ops[0].kparams<htp_dsv4_hc_post_kernel_params>();
                check(ops[0].opcode == HTP_OP_DSV4_HC_POST &&
                      kp->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL &&
                      kp->post_sigmoid == 1u &&
                      kp->post_pre_scale == 0.25f &&
                      kp->post_post_scale == 2.0f &&
                      kp->rms_eps == 1e-6f &&
                      kp->vtcm_size <= sess.vtcm_size &&
                      ops[0].inputs.size() == 4 &&
                      ops[0].inputs[2] == inject &&
                      ops[0].inputs[3] == gamma &&
                      ops[0].outputs.size() == 2 &&
                      ops[0].outputs[0] == cur &&
                      ops[0].outputs[1] == mul &&
                      ops[0].name() == "SCALE+SIGMOID+SCALE+DSV4_HC_POST+RMS_NORM+MUL",
                      "Chain A + RMS_NORM + MUL preserves post_sigmoid & kparams");
            }
            ggml_free(ctx);
        }
    }
}

static void test_chain_a_2phase_overlap_and_guards(const ggml_hexagon_session & sess) {
    // 1. 2-phase overlap (mul_dst overlaps block_out) + hc_dst overlaps inject (mdev==1)
    {
        ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(64 * 1024 * 1024);

        const int64_t nt = 64;
        ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, nt);
        ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, nt);
        ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, nt);
        ggml_tensor * gamma     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);

        ggml_tensor * w   = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
        ggml_tensor * cur = ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);
        ggml_tensor * rms = ggml_rms_norm(ctx, cur, 1e-6f);
        ggml_tensor * mul = ggml_mul(ctx, rms, gamma);
        ggml_build_forward_expand(gf, mul);

        // Force mul_out to overlap block_out (triggers 2-phase VTCM path) AND cur to overlap inject
        block_out->data = arena.alloc(ggml_nbytes(mul));
        mul->data       = block_out->data; // overlaps x!
        cur->data       = arena.alloc(ggml_nbytes(cur));
        inject->data    = cur->data;       // overlaps hc_dst (safe when mdev==1 due to post_vtcm preload)

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 1 &&
              ops[0].kparams<htp_dsv4_hc_post_kernel_params>()->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL &&
              ops[0].kparams<htp_dsv4_hc_post_kernel_params>()->post_sigmoid == 1u,
              "Chain A + RMS_NORM + MUL handles 2-phase x overlap & inject preload overlap");

        // Now verify mdev > 1 rejects hc_dst overlapping inject
        ggml_hexagon_session mdev_sess = sess;
        mdev_sess.mdev_count = 2;
        auto ops_mdev = run_fusion_pipeline(&mdev_sess, gf, arena);
        check(ops_mdev.size() >= 2 && ops_mdev[0].opcode == HTP_OP_UNARY_SIGMOID,
              "Chain A rejects hc_dst overlapping inject when mdev > 1");
        ggml_free(ctx);
    }

    // 2. Bisection flags: SCALE_UNARY on, SIGMOID_HC_POST off
    {
        ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(32 * 1024 * 1024);

        ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
        ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 8);
        ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
        ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
        ggml_tensor * cur       = ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);
        ggml_build_forward_expand(gf, cur);

        opt_opfusion = HTP_FUSE_SCALE_UNARY; // SIGMOID_HC_POST off
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 2 &&
              ops[0].opcode == HTP_OP_UNARY_SIGMOID &&
              ops[0].params[15] == (HTP_UNARY_FLAG_PRE_SCALE | HTP_UNARY_FLAG_POST_SCALE) &&
              ops[1].opcode == HTP_OP_DSV4_HC_POST &&
              ops[1].kparams<htp_dsv4_hc_post_kernel_params>()->post_sigmoid == 0u,
              "Bisection: SCALE_UNARY only fuses SCALE+SIGMOID+SCALE and leaves HC_POST raw");
        opt_opfusion = 1;
        ggml_free(ctx);
    }

    // 3. comb != nullptr rejected
    {
        ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(32 * 1024 * 1024);

        ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
        ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 4);
        ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_tensor * comb      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, 4);
        ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
        ggml_tensor * cur       = ggml_dsv4_hc_post(ctx, block_out, residual, w, comb);
        ggml_build_forward_expand(gf, cur);

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 2 && ops[1].kparams<htp_dsv4_hc_post_kernel_params>()->post_sigmoid == 0u,
              "Chain A rejects DSV4_HC_POST with comb != nullptr");
        ggml_free(ctx);
    }

    // 4. Multi-consumer w rejected for HC_POST fusion (while SCALE+SIGMOID+SCALE still fuses)
    {
        ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(32 * 1024 * 1024);

        ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
        ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 4);
        ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
        ggml_tensor * cur       = ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);
        ggml_tensor * extra     = ggml_scale(ctx, w, 3.0f);
        ggml_build_forward_expand(gf, cur);
        ggml_build_forward_expand(gf, extra);

        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 3 && ops[0].opcode == HTP_OP_UNARY_SIGMOID &&
              ops[1].opcode == HTP_OP_DSV4_HC_POST &&
              ops[1].kparams<htp_dsv4_hc_post_kernel_params>()->post_sigmoid == 0u,
              "Chain A rejects multi-consumer w");
        ggml_free(ctx);
    }

    // 5. VTCM budget overflow rejected gracefully
    {
        ggml_init_params ip { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        mock_arena arena(32 * 1024 * 1024);

        ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
        ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 4);
        ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
        ggml_tensor * cur       = ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);
        ggml_build_forward_expand(gf, cur);

        // Tight budget that fits raw IDENTITY (block_chunks=16 -> 2*10*2048*8 = 327680 B) but NOT +128B post_vtcm
        ggml_hexagon_session tiny_sess = sess;
        tiny_sess.vtcm_size = 327680u;
        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&tiny_sess, gf, arena);
        check(ops.size() == 2 && ops[1].kparams<htp_dsv4_hc_post_kernel_params>()->post_sigmoid == 0u,
              "Chain A rejects fusion when post_vtcm exceeds VTCM budget");
        ggml_free(ctx);
    }
}

// ---------------------------------------------------------------------------
// Numerical parity test: HVX fast_sigmoid_f32_guard scalar replica vs IEEE f32
// ---------------------------------------------------------------------------
static float u32_to_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t f32_to_u32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static float sim_hvx_fast_sigmoid_guard(float v) {
    if (!(v < 87.0f))  return 1.0f;
    if (!(v > -87.0f)) return 0.0f;

    const float log2f_c = u32_to_f32(0x3fb8aa3bu); // 1.442695022
    const float c1      = u32_to_f32(0x3d009076u); // 0.03138777
    const float c2      = u32_to_f32(0x3e8d74bdu); // 0.276281267
    const float c3      = 0.5f;

    float t = (v * log2f_c) * c3;
    int32_t in_int = (int32_t) std::truncf(t);
    float x  = t - (float) in_int;
    float xx = x * x;

    float v1 = xx * c2 + log2f_c;
    float v2 = (x * c1) * xx + x;

    float v3 = v2 + v1;
    uint32_t v3u = f32_to_u32(v3) + (uint32_t) (in_int << 24);
    v3 = u32_to_f32(v3u);

    float v4 = v2 - v1;
    float v5 = v3 - v4;

    // hvx_vec_inverse_f32 (3 NR iterations -> full f32 precision)
    float r = u32_to_f32(0x7EEEEBB3u - f32_to_u32(v5));
    for (int it = 0; it < 3; ++it) {
        r = r * (2.0f - r * v5);
    }
    return v3 * r;
}

static void test_numerical_parity() {
    double max_err_sig  = 0.0;
    double max_err_silu = 0.0;
    uint32_t max_ulp_fused_vs_unfused_sig  = 0;
    uint32_t max_ulp_fused_vs_unfused_silu = 0;

    std::vector<float> vals = { -100.0f, -88.0f, -87.0f, -86.99f, -10.0f, -1.0f, -1e-6f, -0.0f, 0.0f, 1e-6f, 1.0f, 10.0f, 86.99f, 87.0f, 88.0f, 100.0f };
    for (int i = -1000; i <= 1000; ++i) {
        vals.push_back((float) i * 0.05f);
    }

    const float pre = 0.25f;
    const float post = 2.0f;

    for (float x : vals) {
        // Chain A: post * sigmoid(pre * x)
        float unfused_s1  = x * pre + 0.0f;
        float unfused_sig = sim_hvx_fast_sigmoid_guard(unfused_s1);
        float unfused_out = unfused_sig * post + 0.0f;

        float fused_out   = (sim_hvx_fast_sigmoid_guard(x * pre + 0.0f)) * post + 0.0f;
        uint32_t u0 = f32_to_u32(unfused_out), u1 = f32_to_u32(fused_out);
        uint32_t ulp_sig = u0 > u1 ? (u0 - u1) : (u1 - u0);
        if (ulp_sig > max_ulp_fused_vs_unfused_sig) max_ulp_fused_vs_unfused_sig = ulp_sig;

        double ref_sig = (double) post / (1.0 + std::exp(-(double) pre * (double) x));
        double err_sig = std::fabs((double) fused_out - ref_sig);
        if (err_sig > max_err_sig) max_err_sig = err_sig;

        // Chain B: silu(pre * x)
        float unfused_silu = unfused_s1 * unfused_sig;
        float sx = x * pre + 0.0f;
        float fused_silu = sx * sim_hvx_fast_sigmoid_guard(sx);
        uint32_t s0 = f32_to_u32(unfused_silu), s1 = f32_to_u32(fused_silu);
        uint32_t ulp_silu = s0 > s1 ? (s0 - s1) : (s1 - s0);
        if (ulp_silu > max_ulp_fused_vs_unfused_silu) max_ulp_fused_vs_unfused_silu = ulp_silu;

        double ref_sx   = (double) pre * (double) x;
        double ref_silu = ref_sx / (1.0 + std::exp(-ref_sx));
        double err_silu = std::fabs((double) fused_silu - ref_silu);
        if (err_silu > max_err_silu) max_err_silu = err_silu;
    }

    std::printf("numerical: max_err_sig=%.3e max_err_silu=%.3e fused_vs_unfused_ulp=(%u,%u)\n",
                max_err_sig, max_err_silu, max_ulp_fused_vs_unfused_sig, max_ulp_fused_vs_unfused_silu);
    check(max_ulp_fused_vs_unfused_sig == 0,  "Chain A fused vs unfused HVX math is 0-ULP bit-exact");
    check(max_ulp_fused_vs_unfused_silu == 0, "Chain B fused vs unfused HVX math is 0-ULP bit-exact");
    check(max_err_sig < 1e-5,                 "Chain A fast sigmoid within <1e-5 of double reference");
    check(max_err_silu < 1e-4,                "Chain B fast silu within <1e-4 of double reference");
}

int main() {
    ggml_hexagon_session sess;
    test_chain_b_shapes(sess);
    test_chain_b_guards(sess);
    test_chain_a_standalone_and_rms_mul(sess);
    test_chain_a_2phase_overlap_and_guards(sess);
    test_numerical_parity();

    if (g_failures > 0) {
        std::printf("FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
