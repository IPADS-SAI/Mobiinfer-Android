// Host-only unit test for HTP prefill wave-2 fusion updates:
//   1. Mixed-quant HMX MUL_MAT_NX fusion (Q6_K + Q4_K in both orders, negative guards for HVX/F16/NX_SWIGLU)
//   2. MUL+WSUM+SHEXP and MUL+ADD_WSUM+SHEXP populate kp.n_hvx = sess.n_hvx
//   3. MUL_MAT+DSV4_HC_PRE M > 32 VTCM reservation includes double-buffered act[0..1]
//
// Run via: ggml/src/ggml-hexagon/tests/run-prefill-wave2-fusion-test.sh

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
#include <vector>

// Minimal global options + session stubs required by htp-fusion / htp-kparams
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

static int g_failures = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("ok    %s\n", msg);
    }
}

static void assign_mock_addrs(ggml_cgraph * gf) {
    uintptr_t addr = 0x10000000ull;
    auto assign_one = [&](ggml_tensor * t) {
        if (!t || t->data != nullptr) return;
        t->data = (void *) addr;
        addr += (ggml_nbytes(t) + 0x10000ull) & ~0xFFFFull;
    };
    for (int i = 0; i < gf->n_leafs; ++i) assign_one(gf->leafs[i]);
    for (int i = 0; i < gf->n_nodes; ++i) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) assign_one(gf->nodes[i]->src[s]);
        assign_one(gf->nodes[i]);
    }
}

static std::vector<htp_opnode> solve_and_fuse(const ggml_hexagon_session & sess, ggml_cgraph * gf) {
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    std::vector<htp_opnode> batch;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (ggml_op_is_empty(n->op)) continue;
        const htp_op_code opc = htp_op_remap(n);
        if (opc == HTP_OP_INVALID) {
            std::fprintf(stderr, "unsupported op %s\n", ggml_op_desc(n));
            std::abort();
        }
        htp_opnode op(opc, n);
        if (!htp_kparams_solve(&sess, op)) {
            std::fprintf(stderr, "htp_kparams_solve failed for %s\n", ggml_op_desc(n));
            std::abort();
        }
        if (!batch.empty() && htp_fusion_try_fuse(&sess, batch.back(), op)) {
            continue;
        }
        batch.push_back(std::move(op));
    }
    return batch;
}

static void test_mixed_quant_mul_mat_nx() {
    std::printf("\n=== [1] Mixed-Quant HMX MUL_MAT_NX Fusion ===\n");
    ggml_hexagon_session sess;
    sess.vtcm_size = 8u * 1024u * 1024u;
    sess.n_hvx     = 8;
    sess.n_hmx     = 1;

    // 1a. Q6_K [2048, 8192] + Q4_K [2048, 32] + Q4_K [2048, 4096] on HMX (M=128) -> 1 MUL_MAT_NX op
    {
        std::vector<uint8_t> mem(4u * 1024u * 1024u);
        ggml_init_params ip { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2048, 128);
        ggml_tensor * w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2048, 8192);
        ggml_tensor * w1  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 2048, 32);
        ggml_tensor * w2  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 2048, 4096);
        ggml_hexagon_tensor_set_flags(w0, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_hexagon_tensor_set_flags(w1, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_hexagon_tensor_set_flags(w2, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);

        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, act);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, act);
        ggml_tensor * y2 = ggml_mul_mat(ctx, w2, act);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        ggml_build_forward_expand(gf, y2);

        auto batch = solve_and_fuse(sess, gf);
        const bool ok = batch.size() == 1 &&
                        batch[0].opcode == HTP_OP_MUL_MAT_NX &&
                        batch[0].outputs.size() == 3 &&
                        batch[0].kparams<htp_mm_kernel_params>()->n_hmx > 0 &&
                        batch[0].kparams<htp_mm_kernel_params>()->n_weights == 3 &&
                        batch[0].kparams<htp_mm_kernel_params>()->vtcm_size <= sess.vtcm_size;
        check(ok, "Q6_K + Q4_K + Q4_K (M=128) fuses into 1 HMX MUL_MAT_NX");
        ggml_free(ctx);
    }

    // 1b. Reversed order: Q4_K [2048, 256] first + Q6_K [2048, 2048] second -> re-solves for Q6_K
    {
        std::vector<uint8_t> mem(4u * 1024u * 1024u);
        ggml_init_params ip { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2048, 128);
        ggml_tensor * w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 2048, 256);
        ggml_tensor * w1  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2048, 2048);
        ggml_hexagon_tensor_set_flags(w0, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_hexagon_tensor_set_flags(w1, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);

        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, act);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, act);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);

        auto batch = solve_and_fuse(sess, gf);
        const bool ok = batch.size() == 1 &&
                        batch[0].opcode == HTP_OP_MUL_MAT_NX &&
                        batch[0].outputs.size() == 2 &&
                        batch[0].kparams<htp_mm_kernel_params>()->n_hmx > 0 &&
                        batch[0].kparams<htp_mm_kernel_params>()->tile_size == (int32_t) htp_tensor_get_tile_size(GGML_TYPE_Q6_K) &&
                        batch[0].kparams<htp_mm_kernel_params>()->vtcm_size <= sess.vtcm_size;
        check(ok, "Q4_K + Q6_K reversed order re-solves kparams for heavier Q6_K and fuses");
        ggml_free(ctx);
    }

    // 1c. Negative guard: HVX decode (M=1, n_hmx=0) MUST NOT fuse mixed quant types
    {
        std::vector<uint8_t> mem(4u * 1024u * 1024u);
        ggml_init_params ip { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2048, 1);
        ggml_tensor * w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2048, 1024);
        ggml_tensor * w1  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 2048, 1024);
        ggml_hexagon_tensor_set_flags(w0, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_hexagon_tensor_set_flags(w1, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);

        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, act);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, act);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);

        auto batch = solve_and_fuse(sess, gf);
        check(batch.size() == 2 && batch[0].opcode == HTP_OP_MUL_MAT && batch[1].opcode == HTP_OP_MUL_MAT,
              "HVX decode (M=1) rejects mixed-quant MUL_MAT_NX");
        ggml_free(ctx);
    }

    // 1d. Negative guard: quantized + F16 MUST NOT fuse on HMX
    {
        std::vector<uint8_t> mem(4u * 1024u * 1024u);
        ggml_init_params ip { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2048, 128);
        ggml_tensor * w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2048, 1024);
        ggml_tensor * w1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16,  2048, 1024);
        ggml_hexagon_tensor_set_flags(w0, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_hexagon_tensor_set_flags(w1, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);

        ggml_tensor * y0 = ggml_mul_mat(ctx, w0, act);
        ggml_tensor * y1 = ggml_mul_mat(ctx, w1, act);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);

        auto batch = solve_and_fuse(sess, gf);
        check(batch.size() == 2 && batch[0].opcode == HTP_OP_MUL_MAT && batch[1].opcode == HTP_OP_MUL_MAT,
              "Q6_K + F16 rejects mixed-quant MUL_MAT_NX");
        ggml_free(ctx);
    }

    // 1e. Negative guard: mixed-quant MUL_MAT_NX + GLU_SWIGLU MUST NOT fuse into NX_SWIGLU
    {
        std::vector<uint8_t> mem(4u * 1024u * 1024u);
        ggml_init_params ip { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2048, 128);
        ggml_tensor * w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2048, 512);
        ggml_tensor * w1  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 2048, 512);
        ggml_hexagon_tensor_set_flags(w0, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_hexagon_tensor_set_flags(w1, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);

        ggml_tensor * g  = ggml_mul_mat(ctx, w0, act);
        ggml_tensor * u  = ggml_mul_mat(ctx, w1, act);
        ggml_tensor * sw = ggml_swiglu_split(ctx, g, u);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, sw);

        auto batch = solve_and_fuse(sess, gf);
        bool fused_nx_swiglu = (batch.size() == 2) && htp_fusion_try_fuse_nx_swiglu(&sess, batch[0], batch[1]);
        check(batch.size() == 2 && batch[0].opcode == HTP_OP_MUL_MAT_NX && !fused_nx_swiglu,
              "Mixed-quant MUL_MAT_NX refuses downstream NX_SWIGLU fusion");
        ggml_free(ctx);
    }
}

static void test_wsum_shexp_nhvx() {
    std::printf("\n=== [2] MUL+WSUM+SHEXP & MUL+ADD_WSUM+SHEXP kp.n_hvx ===\n");
    ggml_hexagon_session sess;
    sess.vtcm_size = 8u * 1024u * 1024u;
    sess.n_hvx     = 8;
    sess.n_hmx     = 1;

    std::vector<uint8_t> mem(4u * 1024u * 1024u);
    ggml_init_params ip { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    const int64_t ne0 = 2048;
    const int64_t nt  = 128;
    ggml_tensor * moe_exp  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, 8, nt);
    ggml_tensor * moe_w    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1,   8, nt);
    ggml_tensor * sh_out   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);
    ggml_tensor * sh_gate  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1,   nt);
    ggml_tensor * residual = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);
    ggml_tensor * tmp_a    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);
    ggml_tensor * tmp_b    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nt);

    ggml_tensor * moe_flat = ggml_add(ctx, tmp_a, tmp_b);
    ggml_tensor * sh_mul   = ggml_mul(ctx, sh_out, sh_gate);
    ggml_tensor * sum1     = ggml_add(ctx, moe_flat, sh_mul);
    ggml_tensor * sum2     = ggml_add(ctx, residual, sum1);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sum2);
    assign_mock_addrs(gf);
    // Ensure leaf-only moe_exp and moe_w also have valid non-overlapping addresses
    moe_exp->data = (void *) 0x50000000ull;
    moe_w->data   = (void *) 0x60000000ull;
    htp_fusion_tag_graph(gf);

    // Construct the WEIGHTED_SUM + MUL_SCALAR_ADD + residual ADD opnodes and invoke fusion helpers directly
    htp_opnode wsum_op(HTP_OP_ADD, moe_flat);
    wsum_op.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM;
    wsum_op.inputs     = { moe_exp, moe_w };
    wsum_op.outputs    = { moe_flat };

    htp_opnode shexp_op(HTP_OP_ADD, sum1);
    shexp_op.params[15] = HTP_BINARY_VARIANT_MUL_SCALAR_ADD;
    shexp_op.inputs     = { moe_flat, sh_out, sh_gate };
    shexp_op.outputs    = { sum1 };

    htp_opnode add2_op(HTP_OP_ADD, sum2);
    add2_op.inputs  = { residual, sum1 };
    add2_op.outputs = { sum2 };

    bool ok1 = htp_fusion_try_fuse_wsum_shexp(&sess, wsum_op, shexp_op);
    check(ok1 && wsum_op.kparams<htp_binary_kernel_params>()->n_hvx == sess.n_hvx,
          "fuse_wsum_shexp sets kp.n_hvx = sess.n_hvx (8)");

    bool ok2 = ok1 && htp_fusion_try_fuse(&sess, wsum_op, add2_op);
    check(ok2 && wsum_op.kparams<htp_binary_kernel_params>()->n_hvx == sess.n_hvx,
          "fuse_wsum_shexp_add preserves kp.n_hvx = sess.n_hvx (8)");

    ggml_free(ctx);
}

static void test_hc_pre_double_buf_vtcm() {
    std::printf("\n=== [3] MUL_MAT+DSV4_HC_PRE M>32 Double-Buffer VTCM Budget ===\n");
    ggml_hexagon_session sess;
    sess.vtcm_size = 8u * 1024u * 1024u;
    sess.n_hvx     = 8;
    sess.n_hmx     = 1;

    std::vector<uint8_t> mem(4u * 1024u * 1024u);
    ggml_init_params ip { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    const int64_t nt = 128;
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 8192);
    ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  256, nt);
    ggml_tensor * hc_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  2048, 4, nt);
    ggml_tensor * g_mm = ggml_mul_mat(ctx, w, act);
    ggml_tensor * g_3d = ggml_reshape_3d(ctx, g_mm, 2048, 4, nt);
    ggml_tensor * out  = ggml_dsv4_hc_pre(ctx, hc_x, g_3d, 0.25f, true);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    auto batch = solve_and_fuse(sess, gf);
    const auto * kp = batch.empty() ? nullptr : batch[0].kparams<htp_mm_kernel_params>();
    const size_t mc = kp ? (size_t) kp->m_chunk : 0u;
    const size_t out_bytes = mc * 2048u * sizeof(uint16_t);
    const size_t expected_vtcm =
        2048u +
        4u * 2048u * 256u * sizeof(uint16_t) +
        2u * mc * 256u * sizeof(uint16_t) +
        2u * out_bytes +
        mc * 2048u * sizeof(float) +
        2u * (size_t) sess.n_hvx * 2u * 2u * 2048u * sizeof(float);

    check(batch.size() == 1 && kp != nullptr &&
          kp->kernel_type == HTP_MM_KERNEL_HMX_2D_HC_PRE &&
          (size_t) kp->vtcm_size == expected_vtcm &&
          (size_t) kp->vtcm_size <= sess.vtcm_size,
          "M=128 MUL_MAT+DSV4_HC_PRE VTCM reservation includes 2x act_bytes double buffer");
    ggml_free(ctx);
}

int main() {
    test_mixed_quant_mul_mat_nx();
    test_wsum_shexp_nhvx();
    test_hc_pre_double_buf_vtcm();
    if (g_failures != 0) {
        std::printf("\nFAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("\nALL PREFILL WAVE-2 FUSION TESTS PASSED\n");
    return 0;
}
