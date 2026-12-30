// Host-only contract unit test for decode MUL_MAT optimizations:
//   - Single-row untiled F32 MUL_MAT ([K, 1] x [K, M]) selects HVX (n_hmx == 0, n_prefetch == 2)
//   - htp_opnode_collapse preserves [1, M] on fuseable MUL_MAT-fed SIGMOID (and still collapses non-fuseable)
//   - Full 6-op Shared Expert sequence WITH real htp_kparams_solve() + htp_opnode_collapse() collapses
//     to 1 HTP_MM_VARIANT_FFN_SWIGLU_SGATE op at M=6, and 1 HTP_MM_VARIANT_SIGMOID op at M=39/512
//   - Narrow-N large-K Q2_K ([8192, 256] x [8192, 6]) selects n_chunk == 64 (4 chunks) on 12 MiB VTCM
//
// Links directly against real htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp, and ggml.c.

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
    const char * name       = "HTP0-v85";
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
static const ggml_tensor * g_mock_ext_tensor_0 = nullptr;
static const ggml_tensor * g_mock_ext_tensor_1 = nullptr;

bool htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor * t) {
    if (!t) return false;
    if (t == g_mock_ext_tensor_0 || t == g_mock_ext_tensor_1) return true;
    return opt_dma64 && ((ggml_hexagon_tensor_get_flags(t) & HTP_TENSOR_WEIGHT) != 0);
}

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

static void run_try_fuse_seq(const ggml_hexagon_session & sess, std::vector<htp_opnode> & batch, const htp_opnode & node) {
    if (!batch.empty() && htp_fusion_try_fuse(&sess, batch.back(), node)) {
        if (batch.size() >= 2 &&
            (htp_fusion_try_fuse_nx_swiglu(&sess, batch[batch.size() - 2], batch.back()) ||
             htp_fusion_try_fuse_ffn_sgate(&sess, batch[batch.size() - 2], batch.back()))) {
            batch.pop_back();
        }
        return;
    }
    batch.push_back(node);
}

static void test_cut_b_shexp_end_to_end(int64_t m, bool expect_ffn_sgate, bool dma64_weights, size_t vtcm_mb = 12) {
    ggml_hexagon_session sess;
    sess.vtcm_size = vtcm_mb * 1024u * 1024u;
    opt_dma64 = dma64_weights;
    g_mock_ext_tensor_0 = nullptr;
    g_mock_ext_tensor_1 = nullptr;
    std::vector<uint8_t> mem(4u * 1024u * 1024u);
    struct ggml_init_params ip = { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * cur     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2048, m);
    ggml_tensor * up_w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_K, 2048, 512);
    ggml_tensor * gate_w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_K, 2048, 512);
    ggml_tensor * down_w  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_K, 512,  2048);
    ggml_tensor * sgate_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2048, 1);

    ggml_hexagon_tensor_set_flags(up_w,    HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_hexagon_tensor_set_flags(gate_w,  HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_hexagon_tensor_set_flags(down_w,  HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_hexagon_tensor_set_flags(sgate_w, HTP_TENSOR_WEIGHT);

    ggml_tensor * up_out   = ggml_mul_mat(ctx, up_w, cur);
    ggml_tensor * gate_out = ggml_mul_mat(ctx, gate_w, cur);
    ggml_tensor * sw_out   = ggml_swiglu_split(ctx, gate_out, up_out);
    ggml_tensor * ffn_out  = ggml_mul_mat(ctx, down_w, sw_out);
    ggml_tensor * sg_raw   = ggml_mul_mat(ctx, sgate_w, cur);
    ggml_tensor * sg_out   = ggml_sigmoid(ctx, sg_raw);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ffn_out);
    ggml_build_forward_expand(gf, sg_out);
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    std::vector<htp_opnode> solved;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        htp_op_code opc = htp_op_remap(n);
        if (opc == HTP_OP_INVALID) continue;
        htp_opnode node(opc, n);
        check(htp_kparams_solve(&sess, node), "htp_kparams_solve succeeded");
        if (n == sg_raw) {
            const auto * kp = node.kparams<htp_mm_kernel_params>();
            check(kp->n_hmx == 0 && kp->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM && kp->n_prefetch == 2,
                  "sg_raw [2048,1] F32 selects HVX_F32_F32_VTCM (n_hmx=0, n_prefetch=2)");
        }
        if (n == sg_out) {
            check(node.inputs[0]->ne[0] == 1 && node.inputs[0]->ne[1] == m,
                  "fuseable MUL_MAT-fed SIGMOID preserves [1, M] shape (not collapsed to [M, 1])");
        }
        solved.push_back(std::move(node));
    }

    std::vector<htp_opnode> batch;
    for (const auto & n : solved) {
        run_try_fuse_seq(sess, batch, n);
    }

    if (expect_ffn_sgate) {
        check(batch.size() == 1 &&
              batch[0].opcode == HTP_OP_MUL_MAT_NX &&
              batch[0].params[15] == HTP_MM_VARIANT_FFN_SWIGLU_SGATE &&
              batch[0].inputs.size() == 5 && batch[0].outputs.size() == 2 &&
              batch[0].inputs[4] == sgate_w &&
              batch[0].kparams<htp_mm_kernel_params>()->n_chunk == 512,
              dma64_weights
                  ? "M=6 DMA64-extended sgate_w fuses 6-op Shared Expert into 1 FFN_SWIGLU_SGATE op"
                  : "M=6 real kparams+collapse fuses 6-op Shared Expert into 1 FFN_SWIGLU_SGATE op");
    } else {
        // Prefill M>32: NX_SWIGLU + down + MUL_MAT[SIGMOID] (gate_inp + sigmoid fused into 1 op!)
        check(!batch.empty() &&
              batch.back().opcode == HTP_OP_MUL_MAT &&
              batch.back().params[15] == HTP_MM_VARIANT_SIGMOID,
              "Prefill M>32 fuses [2048,1] MUL_MAT + SIGMOID into 1 HTP_MM_VARIANT_SIGMOID op");
    }

    // Negative guard: extended sg_dst MUST still reject FFN_SWIGLU_SGATE (HVX direct store).
    if (expect_ffn_sgate && dma64_weights) {
        g_mock_ext_tensor_0 = sg_out;
        std::vector<htp_opnode> neg_batch;
        for (const auto & n : solved) {
            run_try_fuse_seq(sess, neg_batch, n);
        }
        check(neg_batch.size() >= 2 &&
              neg_batch[0].opcode == HTP_OP_MUL_MAT_NX &&
              neg_batch[0].params[15] == HTP_MM_VARIANT_FFN_SWIGLU,
              "M=6 extended sg_dst stays rejected by FFN_SWIGLU_SGATE guard");
        g_mock_ext_tensor_0 = nullptr;
    }

    opt_dma64 = false;
    ggml_free(ctx);
}

static void test_cut_b_non_fuseable_sigmoid_still_collapses() {
    ggml_hexagon_session sess;
    std::vector<uint8_t> mem(1024u * 1024u);
    struct ggml_init_params ip = { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 6);
    ggml_tensor * out = ggml_sigmoid(ctx, x);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    htp_opnode node(HTP_OP_UNARY_SIGMOID, out);
    check(htp_kparams_solve(&sess, node), "plain [1,6] SIGMOID solves");
    check(node.inputs[0]->ne[0] == 6 && node.inputs[0]->ne[1] == 1,
          "non-MUL_MAT [1,6] SIGMOID still collapses to [6,1]");
    ggml_free(ctx);
}

static void test_narrow_n_large_k_chunk64() {
    ggml_hexagon_session sess;
    std::vector<uint8_t> mem(2u * 1024u * 1024u);
    struct ggml_init_params ip = { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_K, 8192, 256);
    ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  8192, 6);
    ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_tensor * out = ggml_mul_mat(ctx, w, act);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    assign_mock_addrs(gf);

    htp_opnode node(HTP_OP_MUL_MAT, out);
    check(htp_kparams_solve(&sess, node), "narrow-N large-K Q2_K [8192,256] M=6 solves");
    const auto * kp = node.kparams<htp_mm_kernel_params>();
    check(kp->n_hmx == 1 && kp->pipeline == 1 && kp->n_chunk == 64,
          "narrow-N large-K Q2_K [8192,256] M=6 picks pipelined n_chunk == 64 (4 chunks) on 12 MiB VTCM");
    ggml_free(ctx);
}

static void test_v85_smallm_hmx_budget_cap() {
    auto solve_one = [](size_t vtcm_mb, int arch, ggml_type wtype, int64_t K, int64_t N, int64_t M) {
        opt_arch = arch;
        ggml_hexagon_session sess;
        sess.vtcm_size = vtcm_mb * 1024u * 1024u;
        std::vector<uint8_t> mem(2u * 1024u * 1024u);
        struct ggml_init_params ip = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, wtype, K, N);
        ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor * out = ggml_mul_mat(ctx, w, act);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        assign_mock_addrs(gf);

        htp_opnode node(HTP_OP_MUL_MAT, out);
        const bool ok = htp_kparams_solve(&sess, node);
        htp_mm_kernel_params kp {};
        if (ok) kp = *node.kparams<htp_mm_kernel_params>();
        ggml_free(ctx);
        return std::pair<bool, htp_mm_kernel_params>(ok, kp);
    };

    // 1. ffn_down [6144, 2048] Q4_0 M=6 on 12 MiB v85: capped to <=6 MiB (n_chunk <= 192, not 352)
    {
        auto [ok, kp] = solve_one(12, 85, GGML_TYPE_Q4_0, 6144, 2048, 6);
        check(ok && kp.n_hmx == 1 && kp.pipeline == 1 &&
              kp.n_chunk > 0 && kp.n_chunk <= 192 &&
              (size_t) kp.vtcm_size <= 6u * 1024u * 1024u,
              "v85 12MiB ffn_down Q4_0 [6144,2048] M=6 caps to <=6 MiB (n_chunk<=192, frees >=6 MiB for pin)");
    }
    // 2. K=4096 [4096, 2048] Q4_0 M=6 on 12 MiB v85: capped to <=6 MiB (n_chunk <= 256)
    {
        auto [ok, kp] = solve_one(12, 85, GGML_TYPE_Q4_0, 4096, 2048, 6);
        check(ok && kp.n_hmx == 1 && kp.pipeline == 1 &&
              kp.n_chunk > 0 && kp.n_chunk <= 256 &&
              (size_t) kp.vtcm_size <= 6u * 1024u * 1024u,
              "v85 12MiB Q4_0 [4096,2048] M=6 caps to <=6 MiB (n_chunk<=256)");
    }
    // 3. K=2048 [2048, 6144] Q4_0 M=6 on 12 MiB v85: capped to <=6 MiB (n_chunk <= 576)
    {
        auto [ok, kp] = solve_one(12, 85, GGML_TYPE_Q4_0, 2048, 6144, 6);
        check(ok && kp.n_hmx == 1 && kp.pipeline == 1 &&
              kp.n_chunk >= 512 && kp.n_chunk <= 576 &&
              (size_t) kp.vtcm_size <= 6u * 1024u * 1024u,
              "v85 12MiB Q4_0 [2048,6144] M=6 caps to <=6 MiB (n_chunk in [512,576])");
    }
    // 4. lm_head [2048, 248320] Q4_0 M=6 on 12 MiB v85: N > 16384 stays uncapped (>8 MiB, n_chunk >= 960)
    {
        auto [ok, kp] = solve_one(12, 85, GGML_TYPE_Q4_0, 2048, 248320, 6);
        check(ok && kp.n_hmx == 1 && kp.pipeline == 1 &&
              kp.n_chunk >= 960 &&
              (size_t) kp.vtcm_size > 8u * 1024u * 1024u,
              "v85 12MiB lm_head [2048,248320] M=6 stays uncapped at full 12 MiB steady-state throughput");
    }
    // 5. v81 8 MiB invariance: [6144, 2048] Q4_0 M=6 keeps full 8 MiB budget (n_chunk > 192)
    {
        auto [ok, kp] = solve_one(8, 81, GGML_TYPE_Q4_0, 6144, 2048, 6);
        check(ok && kp.n_hmx == 1 && kp.pipeline == 1 &&
              kp.n_chunk > 192 &&
              (size_t) kp.vtcm_size <= 8u * 1024u * 1024u,
              "v81 8MiB ffn_down Q4_0 [6144,2048] M=6 remains strictly invariant");
    }
    opt_arch = 85;
}

static void test_slot_init_up_batched_hvx_prefetch() {
    auto solve_3d = [](size_t vtcm_mb, int arch, int64_t ne02, int64_t ne11, int64_t ne12) {
        opt_arch = arch;
        ggml_hexagon_session sess;
        sess.vtcm_size = vtcm_mb * 1024u * 1024u;
        std::vector<uint8_t> mem(2u * 1024u * 1024u);
        struct ggml_init_params ip = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 512, 2048, ne02);
        ggml_tensor * act = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  512, ne11, ne12);
        ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor * out = ggml_mul_mat(ctx, w, act);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        assign_mock_addrs(gf);

        htp_opnode node(HTP_OP_MUL_MAT, out);
        const bool ok = htp_kparams_solve(&sess, node);
        htp_mm_kernel_params kp {};
        if (ok) kp = *node.kparams<htp_mm_kernel_params>();
        ggml_free(ctx);
        return std::pair<bool, htp_mm_kernel_params>(ok, kp);
    };

    // 1. slot_init_up [512, 2048, 6] x [512, 1, 6] on v81 (8 MiB): recovers full 16-deep prefetch
    {
        auto [ok, kp] = solve_3d(8, 81, 6, 1, 6);
        check(ok && kp.n_hmx == 0 && kp.n_prefetch == 16,
              "v81 8MiB slot_init_up [512,2048,6]x[512,1,6] recovers n_prefetch == 16 (not 2)");
    }
    // 2. slot_init_up [512, 2048, 6] x [512, 1, 6] on v85 (12 MiB): recovers full 32-deep prefetch with >=1 MiB headroom
    {
        auto [ok, kp] = solve_3d(12, 85, 6, 1, 6);
        check(ok && kp.n_hmx == 0 && kp.n_prefetch == 32 &&
              (size_t) kp.vtcm_size + (1u << 20) <= 12u * 1024u * 1024u,
              "v85 12MiB slot_init_up [512,2048,6]x[512,1,6] recovers n_prefetch == 32 with >=1 MiB headroom");
    }
    // 3. Negative guard: per-batch ne11=6 > HTP_MM_HMX_MIN_NROWS stays clamped at n_prefetch == 2
    {
        auto [ok, kp] = solve_3d(12, 85, 6, 6, 6);
        check(ok && kp.n_hmx == 0 && kp.n_prefetch == 2,
              "batched 3D [512,2048,6]x[512,6,6] (ne11=6 > 4) keeps n_prefetch == 2");
    }
    // 4. Negative guard: grouped weight-broadcast [512,2048,2]x[512,1,10] (rows_per_slice=5 > 4) stays at n_prefetch == 2
    {
        auto [ok, kp] = solve_3d(12, 85, 2, 1, 10);
        check(ok && kp.n_hmx == 0 && kp.n_prefetch == 2,
              "grouped 3D [512,2048,2]x[512,1,10] (rows_per_slice=5 > 4) keeps n_prefetch == 2");
    }
    opt_arch = 85;
}

static void test_routed_occupancy_plans() {
    auto solve = [](ggml_type type, int k, int slots, int tokens, int mdev_count = 1) {
        ggml_hexagon_session sess;
        sess.vtcm_size = 8u * 1024u * 1024u;
        sess.n_hvx = 6;
        sess.mdev_count = mdev_count;
        std::vector<uint8_t> mem(2u * 1024u * 1024u);
        ggml_context * ctx = ggml_init({ mem.size(), mem.data(), true });
        ggml_tensor * w = ggml_new_tensor_3d(ctx, type, k, 512, 256);
        ggml_tensor * act = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, slots, tokens);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
        ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor * out = ggml_mul_mat_id(ctx, w, act, ids);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        assign_mock_addrs(gf);
        htp_opnode node(HTP_OP_MUL_MAT_ID, out);
        htp_mm_kernel_params kp {};
        const bool ok = htp_kparams_solve(&sess, node);
        if (ok) kp = *node.kparams<htp_mm_kernel_params>();
        ggml_free(ctx);
        return kp;
    };

    auto kp = solve(GGML_TYPE_IQ3_NL, 2048, 1, 32);
    check(kp.kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW && kp.n_prefetch >= 2, "token window still selects HVX");
    kp = solve(GGML_TYPE_IQ3_NL, 2048, 1, 160);
    check(kp.n_hmx && kp.n_prefetch >= 2, "IQ3_NL gate/up carries HMX and HVX plans");
    kp = solve(GGML_TYPE_IQ4_NL, 512, 8, 160);
    check(kp.n_hmx && kp.n_prefetch >= 2, "IQ4_NL down carries HMX and HVX plans");
    kp = solve(GGML_TYPE_IQ4_NL, 2048, 8, 160);
    check(kp.n_hmx && kp.n_prefetch == 0, "HVX plan omitted when activations exceed VTCM");
    kp = solve(GGML_TYPE_IQ3_NL, 2048, 1, 161);
    check(kp.n_hmx && kp.n_prefetch == 0, "wide prefill keeps HMX plan");
    kp = solve(GGML_TYPE_Q4_0, 2048, 1, 160);
    check(kp.n_hmx && kp.n_prefetch == 0, "other quants keep HMX plan");
    kp = solve(GGML_TYPE_IQ3_NL, 2048, 1, 160, 2);
    check(kp.n_hmx && kp.n_prefetch == 0, "multi-device routed kernels keep HMX plan");
    const int old_window = opt_mm_moe_hvx_first_max_nrows;
    opt_mm_moe_hvx_first_max_nrows = 4;
    kp = solve(GGML_TYPE_IQ3_NL, 2048, 1, 160);
    opt_mm_moe_hvx_first_max_nrows = old_window;
    check(kp.n_hmx && kp.n_prefetch == 0, "explicit HVX-first window disables the occupancy selector");
}

int main() {
    std::printf("=== Decode MUL_MAT host kparams & fusion contract tests ===\n");
    test_cut_b_shexp_end_to_end(6, true, false, 12);
    test_cut_b_shexp_end_to_end(6, true, true, 12);
    test_cut_b_shexp_end_to_end(6, true, true, 8);
    test_cut_b_shexp_end_to_end(39, false, true, 12);
    test_cut_b_shexp_end_to_end(512, false, true, 12);
    test_cut_b_non_fuseable_sigmoid_still_collapses();
    test_narrow_n_large_k_chunk64();
    test_v85_smallm_hmx_budget_cap();
    test_slot_init_up_batched_hvx_prefetch();
    test_routed_occupancy_plans();

    if (g_failures != 0) {
        std::printf("FAIL: test-decode-mulmat-opt (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test-decode-mulmat-opt (ALL CHECKS PASSED)\n");
    return 0;
}
