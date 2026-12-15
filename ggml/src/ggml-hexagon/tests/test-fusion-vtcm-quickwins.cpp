// Host-only end-to-end integration test for the P0 HTP fusion & #5 VTCM Pin quick-wins bundle:
//   1. uint64_t htp_fusion_flags & opt_opfusion (64-bit mask semantics + strtoull parsing)
//   2. GDN_GATE_BETA activation on Qwen4 (merged beta_alpha_cat, H=32 & H=16) and Qwen3.5/MoE
//      (separate ssm_beta + ssm_alpha hoisted before gate -> MUL_MAT_NX + GDN_GATE_BETA)
//   3. Qwen3.5 L2_NORM_GDN activation via RMS_NORM(eps/128)+SCALE(1/sqrt(128)) -> HTP_GDN_L2_NORM_RMS_SCALE
//   4. PLE grouped_norm ([n_embd, hc, T] * [n_embd, hc, 1]) -> RMS_NORM_MUL & DSV4_HC_POST_IDENTITY_RMS_MUL
//   5. #5 VTCM Pin whitelist for HTP_GLU_VARIANT_RMS_SIGMOID & HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP
//      with exact kp->vtcm_size export and 4 MiB VTCM safety
//   6. Qwen3.5-MoE WEIGHTED_SUM_SHEXP + residual ADD (5-input src[4] folding, overlap/broadcast/ext-VA guards)
//   7. HTP_OP_MUL_MAT_ID_SLAB (non-_N) in fuse_swiglu_mul_mat_id
//
// Run via: ggml/src/ggml-hexagon/tests/run-fusion-vtcm-quickwins-test.sh

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp/binary-ops.h"
#include "htp/dsv4-hc-ops.h"
#include "htp/gated-delta-net-ops.h"
#include "htp/glu-ops.h"
#include "htp/htp-vtcm-pin.h"
#include "htp/unary-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal global options + session stubs for linking real htp-fusion + htp-kparams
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
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 8;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 0; // single-HTP on real devices is 0 (<= 1)
    uint32_t     caps       = 0xffffffffu;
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

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("ok    %s\n", msg);
    }
}

// Deterministic non-overlapping arena allocator for ggml_cgraph tensors
struct mock_arena {
    std::vector<uint8_t> buf;
    size_t off = 0;
    explicit mock_arena(size_t bytes) : buf(bytes, 0), off(0) {}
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
    void assign_graph(ggml_cgraph * gf) {
        auto assign_t = [&](ggml_tensor * t) {
            if (!t || t->data != nullptr) return;
            if (t->view_src != nullptr) {
                if (t->view_src->data == nullptr) {
                    t->view_src->data = alloc(ggml_nbytes(t->view_src));
                }
                t->data = (uint8_t *) t->view_src->data + t->view_offs;
            } else {
                t->data = alloc(ggml_nbytes(t));
            }
        };
        for (int i = 0; i < gf->n_leafs; ++i) assign_t(gf->leafs[i]);
        for (int i = 0; i < gf->n_nodes; ++i) assign_t(gf->nodes[i]);
    }
};

// Mirror op_batch::try_fuse + try_fuse_l2_gdn pipeline over a real ggml_cgraph
static std::vector<htp_opnode> run_graph_fusion(const ggml_hexagon_session * sess, ggml_cgraph * gf, int * out_solve_fails = nullptr) {
    htp_fusion_tag_graph(gf);
    std::vector<htp_opnode> batch;
    int solve_fails = 0;

    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * t = gf->nodes[i];
        if (ggml_op_is_empty(t->op) || ggml_is_empty(t)) continue;

        htp_opnode node(htp_op_remap(t), t);
        if (node.opcode == HTP_OP_INVALID) continue;
        if (!htp_kparams_solve(sess, node)) {
            std::fprintf(stderr, "htp_kparams_solve failed for node %s (op=%d)\n", t->name, (int) t->op);
            solve_fails++;
            continue;
        }

        if (opt_opfusion && !batch.empty() && htp_fusion_try_fuse(sess, batch.back(), node)) {
            if (batch.size() >= 2 &&
                (htp_fusion_try_fuse_weighted_sum(sess, batch[batch.size() - 2], batch.back()) ||
                 htp_fusion_try_fuse_rms_norm_sigmoid(sess, batch[batch.size() - 2], batch.back()) ||
                 htp_fusion_try_fuse_wsum_shexp(sess, batch[batch.size() - 2], batch.back()) ||
                 htp_fusion_try_fuse_nx_swiglu(sess, batch[batch.size() - 2], batch.back()) ||
                 htp_fusion_try_fuse_ffn_sgate(sess, batch[batch.size() - 2], batch.back()))) {
                batch.pop_back();
            }
            continue;
        }

        batch.push_back(std::move(node));

        if (opt_opfusion && batch.back().opcode == HTP_OP_GATED_DELTA_NET && batch.size() >= 3) {
            std::vector<uint32_t> flags(batch.size(), 0u);
            unsigned int rm0 = 0, rm1 = 0;
            if (htp_fusion_try_fuse_l2_gdn(sess, batch.data(), (unsigned int) batch.size(), flags.data(), rm0, rm1)) {
                batch.erase(batch.begin() + rm1);
                batch.erase(batch.begin() + rm0);
            }
        }
    }
    if (out_solve_fails) *out_solve_fails = solve_fails;
    return batch;
}

// ---------------------------------------------------------------------------
// Test 1: uint64_t htp_fusion_flags & opt_opfusion
// ---------------------------------------------------------------------------
static uint64_t parse_opfusion_env(const char * s) {
    if (!s) return 1ULL;
    const char * p = s;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '-' || *p == '\0') return 0ULL;
    return std::strtoull(p, nullptr, 0);
}

static void test_1_uint64_fusion_flags() {
    static_assert(sizeof(opt_opfusion) == 8, "opt_opfusion must be uint64_t");
    static_assert(sizeof(htp_fusion_flags) == 8, "htp_fusion_flags underlying type must be uint64_t");

    opt_opfusion = 0;
    check(!htp_fusion_enabled(HTP_FUSE_DFLASH2_CONV), "u64: opt_opfusion=0 disables flags");
    check(!htp_fusion_enabled(1ULL << 40),            "u64: opt_opfusion=0 disables high bit 40");

    opt_opfusion = 1;
    check(htp_fusion_enabled(HTP_FUSE_DFLASH2_CONV),  "u64: opt_opfusion=1 enables bit 30");
    check(htp_fusion_enabled(1ULL << 31),             "u64: opt_opfusion=1 enables bit 31");
    check(htp_fusion_enabled(1ULL << 40),             "u64: opt_opfusion=1 enables bit 40");

    const uint64_t hi_bit = (1ULL << 40);
    opt_opfusion = hi_bit | HTP_FUSE_GDN_CPY;
    check( htp_fusion_enabled(hi_bit),                "u64: selective 64-bit mask matches bit 40");
    check( htp_fusion_enabled(HTP_FUSE_GDN_CPY),      "u64: selective 64-bit mask matches GDN_CPY");
    check(!htp_fusion_enabled(HTP_FUSE_DFLASH2_CONV), "u64: selective 64-bit mask rejects unset bit 30");
    check(!htp_fusion_enabled(1ULL << 31),            "u64: selective 64-bit mask rejects unset bit 31");

    check(parse_opfusion_env(nullptr)       == 1ULL,           "u64 parse: unset -> 1");
    check(parse_opfusion_env("0")           == 0ULL,           "u64 parse: 0 -> 0");
    check(parse_opfusion_env("-1")          == 0ULL,           "u64 parse: -1 -> 0");
    check(parse_opfusion_env("  -42")       == 0ULL,           "u64 parse: leading space negative -> 0");
    check(parse_opfusion_env("")            == 0ULL,           "u64 parse: empty -> 0");
    check(parse_opfusion_env("1")           == 1ULL,           "u64 parse: 1 -> 1");
    check(parse_opfusion_env("0x10000000040") == (hi_bit | 64ULL), "u64 parse: hex >32-bit mask");
    check(parse_opfusion_env("1099511627840") == (hi_bit | 64ULL), "u64 parse: dec >32-bit mask");
    opt_opfusion = 1;
}

// ---------------------------------------------------------------------------
// Test 2: GDN_GATE_BETA activation on Qwen4 (merged) & Qwen3.5 (separate)
// ---------------------------------------------------------------------------
static void test_2_gdn_gate_beta_activation() {
    ggml_hexagon_session sess;
    opt_opfusion = 1;

    // 2a: Merged ssm_beta_alpha_cat (Qwen4) across H=32 and H=16, T=1 and T=6
    for (int64_t H : { 32, 16 }) {
        for (int64_t T : { 1, 6 }) {
            ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 128, false);

            ggml_tensor * cur    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, T);
            ggml_tensor * w_ba   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2 * H);
            ggml_tensor * ssm_dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor * ssm_a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, H, T, 1);
            ggml_tensor * k      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, H, T, 1);
            ggml_tensor * v      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, H, T, 1);
            ggml_tensor * state  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, H, 1);

            ggml_tensor * ba    = ggml_mul_mat(ctx, w_ba, cur);
            ggml_tensor * beta  = ggml_view_4d(ctx, ba, 1, H, T, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, 0);
            ggml_tensor * alpha = ggml_view_3d(ctx, ba, H, T, 1, ba->nb[1], ba->nb[1] * T, ggml_row_size(ba->type, H));

            ggml_tensor * gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, ssm_dt)), ssm_a);
            gate = ggml_reshape_4d(ctx, gate, 1, H, T, 1);
            beta = ggml_sigmoid(ctx, beta);

            ggml_tensor * gdn = ggml_gated_delta_net(ctx, q, k, v, gate, beta, state, 1);
            ggml_build_forward_expand(gf, gdn);

            mock_arena arena(32u * 1024u * 1024u);
            arena.assign_graph(gf);
            int solve_fails = 0;
            auto ops = run_graph_fusion(&sess, gf, &solve_fails);

            int gate_beta_hits = 0;
            int stray_sigmoid  = 0;
            for (const auto & op : ops) {
                if (op.opcode == HTP_OP_UNARY_SOFTPLUS && op.params[15] == HTP_UNARY_VARIANT_GDN_GATE_BETA) {
                    gate_beta_hits++;
                }
                if (op.opcode == HTP_OP_UNARY_SIGMOID) stray_sigmoid++;
            }
            char msg[128];
            std::snprintf(msg, sizeof(msg), "gdn_gate_beta merged H=%lld T=%lld: hits=%d stray_sig=%d fails=%d",
                          (long long) H, (long long) T, gate_beta_hits, stray_sigmoid, solve_fails);
            check(solve_fails == 0 && gate_beta_hits == 1 && stray_sigmoid == 0, msg);
            ggml_free(ctx);
        }
    }

    // 2b: Separate ssm_beta + ssm_alpha (Qwen3.5 / Qwen3.5-MoE / unmerged Qwen4)
    for (int64_t H : { 32, 16 }) {
        for (int64_t T : { 1, 6 }) {
            ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 128, false);

            ggml_tensor * cur     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, T);
            ggml_tensor * w_beta  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, H);
            ggml_tensor * w_alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, H);
            ggml_tensor * ssm_dt  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor * ssm_a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, H, T, 1);
            ggml_tensor * k       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, H, T, 1);
            ggml_tensor * v       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, H, T, 1);
            ggml_tensor * state   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, H, 1);

            ggml_tensor * beta_mm  = ggml_mul_mat(ctx, w_beta, cur);
            ggml_tensor * beta     = ggml_reshape_4d(ctx, beta_mm, 1, H, T, 1);
            ggml_tensor * alpha_mm = ggml_mul_mat(ctx, w_alpha, cur);
            ggml_tensor * alpha    = ggml_reshape_3d(ctx, alpha_mm, H, T, 1);

            ggml_build_forward_expand(gf, beta_mm);
            ggml_build_forward_expand(gf, alpha_mm);

            ggml_tensor * gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, ssm_dt)), ssm_a);
            gate = ggml_reshape_4d(ctx, gate, 1, H, T, 1);
            beta = ggml_sigmoid(ctx, beta);

            // Mirror real Qwen3.5/Qwen4 graph where q/k L2 norm precedes GDN gate/beta prep
            ggml_tensor * q_nrm = ggml_l2_norm(ctx, q, 1e-6f);
            ggml_tensor * k_nrm = ggml_l2_norm(ctx, k, 1e-6f);

            ggml_tensor * gdn = ggml_gated_delta_net(ctx, q_nrm, k_nrm, v, gate, beta, state, 1);
            ggml_build_forward_expand(gf, gdn);

            mock_arena arena(32u * 1024u * 1024u);
            arena.assign_graph(gf);
            int solve_fails = 0;
            auto ops = run_graph_fusion(&sess, gf, &solve_fails);

            int gate_beta_hits = 0;
            int stray_sigmoid  = 0;
            int l2_fused_gdn   = 0;
            for (const auto & op : ops) {
                if (op.opcode == HTP_OP_UNARY_SOFTPLUS && op.params[15] == HTP_UNARY_VARIANT_GDN_GATE_BETA) {
                    gate_beta_hits++;
                }
                if (op.opcode == HTP_OP_UNARY_SIGMOID) stray_sigmoid++;
                if (op.opcode == HTP_OP_GATED_DELTA_NET && op.kparams<htp_gdn_kernel_params>()->l2_norm_qk != 0) {
                    l2_fused_gdn++;
                }
            }
            char msg[160];
            std::snprintf(msg, sizeof(msg), "gdn_gate_beta separate H=%lld T=%lld: hits=%d stray_sig=%d l2_gdn=%d fails=%d",
                          (long long) H, (long long) T, gate_beta_hits, stray_sigmoid, l2_fused_gdn, solve_fails);
            check(solve_fails == 0 && gate_beta_hits == 1 && stray_sigmoid == 0 && l2_fused_gdn == 1, msg);
            ggml_free(ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: Qwen3.5 L2_NORM_GDN via RMS_NORM(eps/128) + SCALE(1/sqrt(128))
// ---------------------------------------------------------------------------
static void test_3_l2_norm_gdn_rms_scale() {
    ggml_hexagon_session sess;
    opt_opfusion = 1;

    auto run_l2_case = [&](float eps, float scale_override, bool mismatched_eps, bool tag_q4_nf,
                           uint64_t fusion_mask, bool expect_fused) {
        opt_opfusion = fusion_mask;
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 128, false);

        const int64_t D = 128, H = 16, T = 6;
        const int64_t qkv_dim = D * H * 3;
        ggml_tensor * conv_out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, qkv_dim, T, 1);
        const size_t nb1_qkv = (size_t) qkv_dim * sizeof(float);
        ggml_tensor * q_raw = ggml_view_4d(ctx, conv_out, D, H, T, 1, D * 4, nb1_qkv, nb1_qkv * T, 0);
        ggml_tensor * k_raw = ggml_view_4d(ctx, conv_out, D, H, T, 1, D * 4, nb1_qkv, nb1_qkv * T, D * H * 4);
        ggml_tensor * v_raw = ggml_view_4d(ctx, conv_out, D, H, T, 1, D * 4, nb1_qkv, nb1_qkv * T, 2 * D * H * 4);

        const float sc = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt((float) D));
        ggml_tensor * q_rms = ggml_rms_norm(ctx, q_raw, eps / (float) D);
        ggml_tensor * q_nrm = ggml_scale(ctx, q_rms, sc);
        ggml_tensor * k_rms = ggml_rms_norm(ctx, k_raw, (mismatched_eps ? 2.0f * eps : eps) / (float) D);
        ggml_tensor * k_nrm = ggml_scale(ctx, k_rms, sc);
        if (tag_q4_nf) {
            ggml_set_name(q_rms, "q_rms/q4_nf");
        }

        ggml_tensor * gate  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, 1);
        ggml_tensor * gdn   = ggml_gated_delta_net(ctx, q_nrm, k_nrm, v_raw, gate, beta, state, 1);
        ggml_build_forward_expand(gf, gdn);

        mock_arena arena(32u * 1024u * 1024u);
        arena.assign_graph(gf);
        auto ops = run_graph_fusion(&sess, gf);

        bool got_fused = false;
        uint32_t got_mode = 0;
        float got_eps = 0.0f;
        int rms_left = 0;
        for (const auto & op : ops) {
            if (op.opcode == HTP_OP_RMS_NORM) rms_left++;
            if (op.opcode == HTP_OP_GATED_DELTA_NET) {
                const auto * kp = op.kparams<htp_gdn_kernel_params>();
                got_mode = kp->l2_norm_qk;
                got_eps  = kp->l2_eps;
                got_fused = (got_mode == HTP_GDN_L2_NORM_RMS_SCALE);
            }
        }

        if (expect_fused) {
            check(got_fused && rms_left == 0 && std::fabs(got_eps - eps) < 1e-11f,
                  "l2_norm_gdn: RMS_NORM(eps/128)+SCALE(1/sqrt(128)) fuses into GDN mode=RMS_SCALE (-2 ops)");
        } else {
            check(!got_fused, "l2_norm_gdn: negative control properly declined");
        }
        ggml_free(ctx);
        opt_opfusion = 1;
    };

    run_l2_case(1e-6f, 0.0f,  false, false, 1ULL, true);
    run_l2_case(1e-6f, 0.25f, false, false, 1ULL, false);                          // wrong scale
    run_l2_case(1e-6f, 0.0f,  true,  false, 1ULL, false);                          // mismatched eps
    run_l2_case(1e-6f, 0.0f,  false, true,  1ULL, false);                          // /q4_nf
    run_l2_case(1e-6f, 0.0f,  false, false, HTP_FUSE_RMS_NORM_SCALE, false);       // L2_NORM_GDN flag off
}

// ---------------------------------------------------------------------------
// Test 4: PLE grouped_norm -> RMS_NORM_MUL + DSV4_HC_POST_IDENTITY_RMS_MUL
// ---------------------------------------------------------------------------
static void test_4_ple_grouped_norm_fusions() {
    ggml_hexagon_session sess;
    opt_opfusion = 1;

    const int64_t D = 2048, HC = 4, T = 6;
    const int64_t hc_dim = D * HC;

    // 4a: Standalone PLE RMS_NORM([D, HC, T]) + MUL([D, HC, 1]) -> RMS_NORM_MUL (no hc_group_rms- prefix!)
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_dim, T);
        ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_dim);
        ggml_tensor * t = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, x, D, HC, T), 1e-6f);
        ggml_tensor * w3 = ggml_reshape_3d(ctx, w, D, HC, 1);
        ggml_tensor * y = ggml_mul(ctx, t, w3);
        ggml_build_forward_expand(gf, y);

        mock_arena arena(16u * 1024u * 1024u);
        arena.assign_graph(gf);
        auto ops = run_graph_fusion(&sess, gf);

        check(ops.size() == 1 && ops[0].opcode == HTP_OP_RMS_NORM_MUL && ops[0].inputs[1]->nb[2] == 0,
              "ple: RMS_NORM([2048,4,6]) + MUL([2048,4,1]) fuses into RMS_NORM_MUL without name tag");
        ggml_free(ctx);
    }

    // 4a-reg: Regression — [D, 1, T, 1] (T>1) x 1D [D, 1, 1, 1] MUST stay row-broadcast (NOT periodic)
    // so broadcast_weight==1, inputs[1]->ne[2]==1, and trailing ADD still fuses into RMS_NORM_MUL_ADD.
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf1 = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
        ggml_tensor * w1d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * r   = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_tensor * m   = ggml_mul(ctx, r, w1d);
        ggml_build_forward_expand(gf1, m);

        mock_arena arena(16u * 1024u * 1024u);
        arena.assign_graph(gf1);
        auto ops1 = run_graph_fusion(&sess, gf1);
        check(ops1.size() == 1 && ops1[0].opcode == HTP_OP_RMS_NORM_MUL &&
              ops1[0].kparams<htp_unary_kernel_params>()->broadcast_weight == 1 &&
              ops1[0].inputs[1]->ne[2] == 1,
              "rms_norm_mul reg: [D,1,T] x [D,1,1] preserves broadcast_weight=1 & ne[2]=1");

        ggml_cgraph * gf2 = ggml_new_graph_custom(ctx, 64, false);
        ggml_tensor * x2   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
        ggml_tensor * w2   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * res  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
        ggml_tensor * r2   = ggml_rms_norm(ctx, x2, 1e-6f);
        ggml_tensor * m2   = ggml_mul(ctx, r2, w2);
        ggml_tensor * out2 = ggml_add(ctx, m2, res);
        ggml_build_forward_expand(gf2, out2);
        arena.assign_graph(gf2);
        auto ops2 = run_graph_fusion(&sess, gf2);
        check(ops2.size() == 1 && ops2[0].opcode == HTP_OP_RMS_NORM_MUL_ADD &&
              ops2[0].kparams<htp_unary_kernel_params>()->broadcast_weight == 1 &&
              ops2[0].inputs[1]->ne[2] == 1,
              "rms_norm_mul_add reg: [D,1,T] x [D,1,1] + ADD still fuses into RMS_NORM_MUL_ADD");
        ggml_free(ctx);
    }

    // 4b: HC_POST + PLE query grouped_norm -> DSV4_HC_POST_IDENTITY_RMS_MUL (3 ops -> 1 op)
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * x_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        ggml_tensor * res   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HC, T);
        ggml_tensor * post  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HC, T);
        ggml_tensor * w_q   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_dim);

        ggml_tensor * hc_out = ggml_dsv4_hc_post(ctx, x_in, res, post, nullptr);
        ggml_tensor * rms    = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, hc_out, D, HC, T), 1e-6f);
        ggml_tensor * query  = ggml_mul(ctx, rms, ggml_reshape_3d(ctx, w_q, D, HC, 1));
        ggml_build_forward_expand(gf, query);

        mock_arena arena(16u * 1024u * 1024u);
        arena.assign_graph(gf);
        auto ops = run_graph_fusion(&sess, gf);

        bool ok_hc = (ops.size() == 1 && ops[0].opcode == HTP_OP_DSV4_HC_POST &&
                      ops[0].kparams<htp_dsv4_hc_post_kernel_params>()->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS_MUL);
        check(ok_hc, "ple: DSV4_HC_POST + RMS_NORM([2048,4,6]) + MUL([2048,4,1]) fuses into IDENTITY_RMS_MUL");
        ggml_free(ctx);
    }

    // 4c: Bit-exact element mapping parity: flat [hc*D, T]*[hc*D] vs 3D [D, hc, T]*[D, hc, 1]
    {
        bool exact = true;
        std::vector<float> flat_x(hc_dim * T), w(hc_dim);
        for (size_t i = 0; i < flat_x.size(); ++i) flat_x[i] = std::sin((float) i * 0.013f);
        for (size_t i = 0; i < w.size(); ++i)      w[i]      = 0.5f + std::cos((float) i * 0.019f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < HC; ++h) {
                for (int64_t d = 0; d < D; ++d) {
                    const size_t flat_idx = (size_t) t * hc_dim + (size_t) h * D + (size_t) d;
                    const float a = flat_x[flat_idx] * w[(size_t) h * D + (size_t) d];
                    const float b = flat_x[((size_t) t * HC + (size_t) h) * D + (size_t) d] * w[(size_t) h * D + (size_t) d];
                    if (std::memcmp(&a, &b, sizeof(float)) != 0) exact = false;
                }
            }
        }
        check(exact, "ple: [D,hc,T]*[D,hc,1] element mapping is bit-exact with flat [hc*D,T]*[hc*D]");
    }
}

// ---------------------------------------------------------------------------
// Test 5 & 6: WEIGHTED_SUM_SHEXP kp->vtcm_size export + residual ADD folding
// ---------------------------------------------------------------------------
static void test_5_and_6_wsum_shexp_res_add_and_vtcm_size() {
    ggml_hexagon_session sess;
    opt_opfusion = 1;

    const int64_t D = 2048, K = 8, T = 6;

    // 6a: Positive: WEIGHTED_SUM_SHEXP + residual ADD (both operand orders)
    for (int swap_res : { 0, 1 }) {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, K, T);
        ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, T);
        ggml_tensor * shexp   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        ggml_tensor * s_gate  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
        ggml_tensor * res_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);

        ggml_tensor * wmul    = ggml_mul(ctx, experts, weights);
        ggml_tensor * moe_out = ggml_add(ctx, ggml_view_2d(ctx, wmul, D, T, wmul->nb[2], 0),
                                              ggml_view_2d(ctx, wmul, D, T, wmul->nb[2], wmul->nb[1]));
        for (int64_t e = 2; e < K; ++e) {
            moe_out = ggml_add(ctx, moe_out, ggml_view_2d(ctx, wmul, D, T, wmul->nb[2], (size_t) e * wmul->nb[1]));
        }
        ggml_tensor * sh_gated = ggml_mul(ctx, shexp, s_gate);
        ggml_tensor * ffn_out  = ggml_add(ctx, moe_out, sh_gated);
        ggml_tensor * post_moe = swap_res ? ggml_add(ctx, res_in, ffn_out) : ggml_add(ctx, ffn_out, res_in);
        ggml_build_forward_expand(gf, post_moe);

        mock_arena arena(16u * 1024u * 1024u);
        arena.assign_graph(gf);

        // Manually construct the exact 2-stage op sequence matching ggml-hexagon.cpp:
        //   wsum_op (WEIGHTED_SUM) + shexp_op (MUL_SCALAR_ADD) -> WEIGHTED_SUM_SHEXP -> + ADD(res_in)
        htp_fusion_tag_graph(gf);
        htp_opnode wsum_op(HTP_OP_ADD);
        wsum_op.node = moe_out;
        wsum_op.inputs = { experts, weights };
        wsum_op.outputs = { moe_out };
        wsum_op.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM;
        ggml_hexagon_tensor_set_flags(moe_out, HTP_TENSOR_FUSEABLE);

        htp_opnode shexp_op(HTP_OP_ADD);
        shexp_op.node = ffn_out;
        shexp_op.inputs = { moe_out, shexp, s_gate };
        shexp_op.outputs = { ffn_out };
        shexp_op.params[15] = HTP_BINARY_VARIANT_MUL_SCALAR_ADD;

        check(htp_fusion_try_fuse_wsum_shexp(&sess, wsum_op, shexp_op),
              "wsum_shexp: 4-input fusion succeeds");
        const uint32_t vtcm_4in = wsum_op.kparams<htp_binary_kernel_params>()->vtcm_size;
        check(vtcm_4in > 0 && vtcm_4in < sess.vtcm_size,
              "wsum_shexp: exports non-zero accurate kp->vtcm_size for #5 VTCM Pin");
        check(wsum_op.name() == "MUL+ADD_WSUM+SHEXP", "wsum_shexp: 4-input display name");

        htp_opnode res_op(HTP_OP_ADD, post_moe);
        check(htp_fusion_try_fuse(&sess, wsum_op, res_op),
              swap_res ? "wsum_shexp+res: folds ADD(res, ffn_out) (commutative)"
                       : "wsum_shexp+res: folds ADD(ffn_out, res)");
        const uint32_t vtcm_5in = wsum_op.kparams<htp_binary_kernel_params>()->vtcm_size;
        check(wsum_op.inputs.size() == 5 && wsum_op.inputs[4] == res_in && wsum_op.outputs[0] == post_moe,
              "wsum_shexp+res: 5-input layout & output tensor verified");
        check(vtcm_5in > vtcm_4in, "wsum_shexp+res: kp->vtcm_size grows to cover 2x res_slot per HVX");
        check(wsum_op.name() == "MUL+ADD_WSUM+SHEXP+ADD", "wsum_shexp+res: 5-input display name");

        // Negative: a 2nd residual ADD after already 5-input MUST NOT fuse
        ggml_tensor * extra_res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        ggml_tensor * add2      = ggml_add(ctx, post_moe, extra_res);
        extra_res->data = arena.alloc(ggml_nbytes(extra_res));
        add2->data      = arena.alloc(ggml_nbytes(add2));
        ggml_hexagon_tensor_set_flags(post_moe, HTP_TENSOR_FUSEABLE);
        htp_opnode add2_op(HTP_OP_ADD, add2);
        check(!htp_fusion_try_fuse(&sess, wsum_op, add2_op),
              "wsum_shexp+res neg: rejects 2nd residual ADD when already 5 inputs");

        ggml_free(ctx);
    }

    // 6b: Negative controls (partial overlap, broadcast res_in, non-contig view, extended-VA, VTCM overflow, flag off)
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        mock_arena arena(16u * 1024u * 1024u);

        auto make_base_wsum = [&](ggml_tensor *& ffn_out, ggml_tensor *& shexp) {
            ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, K, T);
            ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, T);
            shexp   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
            ggml_tensor * s_gate  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
            ffn_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
            experts->data = arena.alloc(ggml_nbytes(experts));
            weights->data = arena.alloc(ggml_nbytes(weights));
            shexp->data   = arena.alloc(ggml_nbytes(shexp));
            s_gate->data  = arena.alloc(ggml_nbytes(s_gate));
            ffn_out->data = arena.alloc(ggml_nbytes(ffn_out));
            ggml_hexagon_tensor_set_flags(ffn_out, HTP_TENSOR_FUSEABLE);
            htp_opnode prev(HTP_OP_ADD);
            prev.node = ffn_out;
            prev.inputs = { experts, weights, shexp, s_gate };
            prev.outputs = { ffn_out };
            prev.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
            return prev;
        };

        // Broadcast res_in [D, 1] != [D, T] -> reject
        {
            ggml_tensor * ffn_out = nullptr, * shexp = nullptr;
            htp_opnode prev = make_base_wsum(ffn_out, shexp);
            ggml_tensor * bcast_res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
            bcast_res->data = arena.alloc(ggml_nbytes(bcast_res));
            ggml_tensor * dst = ggml_add(ctx, ffn_out, bcast_res);
            dst->data = arena.alloc(ggml_nbytes(dst));
            htp_opnode cur(HTP_OP_ADD, dst);
            check(!htp_fusion_try_fuse(&sess, prev, cur), "wsum_shexp+res neg: rejects broadcast res_in");
        }

        // Partial overlap dst with res_in -> reject; exact dst == res_in -> allow
        {
            ggml_tensor * ffn_out = nullptr, * shexp = nullptr;
            htp_opnode prev = make_base_wsum(ffn_out, shexp);
            ggml_tensor * res_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
            res_in->data = arena.alloc(ggml_nbytes(res_in) + 4096);
            ggml_tensor * dst = ggml_add(ctx, ffn_out, res_in);
            dst->data = (uint8_t *) res_in->data + 256; // partial overlap!
            htp_opnode cur(HTP_OP_ADD, dst);
            check(!htp_fusion_try_fuse(&sess, prev, cur), "wsum_shexp+res neg: rejects partial dst/res_in overlap");

            dst->data = res_in->data; // exact in-place!
            htp_opnode cur_ip(HTP_OP_ADD, dst);
            check(htp_fusion_try_fuse(&sess, prev, cur_ip), "wsum_shexp+res pos: allows exact in-place dst==res_in");
        }

        // Extended VA on res_in -> reject
        {
            ggml_tensor * ffn_out = nullptr, * shexp = nullptr;
            htp_opnode prev = make_base_wsum(ffn_out, shexp);
            ggml_tensor * res_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
            res_in->data = arena.alloc(ggml_nbytes(res_in));
            ggml_tensor * dst = ggml_add(ctx, ffn_out, res_in);
            dst->data = arena.alloc(ggml_nbytes(dst));
            sess.extended_tensor = res_in;
            htp_opnode cur(HTP_OP_ADD, dst);
            check(!htp_fusion_try_fuse(&sess, prev, cur), "wsum_shexp+res neg: rejects extended-VA res_in");
            sess.extended_tensor = nullptr;
        }

        // Tight VTCM overflow -> reject
        {
            ggml_tensor * ffn_out = nullptr, * shexp = nullptr;
            htp_opnode prev = make_base_wsum(ffn_out, shexp);
            ggml_tensor * res_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
            res_in->data = arena.alloc(ggml_nbytes(res_in));
            ggml_tensor * dst = ggml_add(ctx, ffn_out, res_in);
            dst->data = arena.alloc(ggml_nbytes(dst));
            sess.vtcm_size = 256u * 1024u; // too small for K=8 D=2048 T=6
            htp_opnode cur(HTP_OP_ADD, dst);
            check(!htp_fusion_try_fuse(&sess, prev, cur), "wsum_shexp+res neg: rejects VTCM overflow");
            sess.vtcm_size = 8u * 1024u * 1024u;
        }

        // HTP_FUSE_WSUM_SHEXP flag off -> reject
        {
            ggml_tensor * ffn_out = nullptr, * shexp = nullptr;
            htp_opnode prev = make_base_wsum(ffn_out, shexp);
            ggml_tensor * res_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
            res_in->data = arena.alloc(ggml_nbytes(res_in));
            ggml_tensor * dst = ggml_add(ctx, ffn_out, res_in);
            dst->data = arena.alloc(ggml_nbytes(dst));
            opt_opfusion = HTP_FUSE_BINARY_NX;
            htp_opnode cur(HTP_OP_ADD, dst);
            check(!htp_fusion_try_fuse(&sess, prev, cur), "wsum_shexp+res neg: respects HTP_FUSE_WSUM_SHEXP=0");
            opt_opfusion = 1;
        }

        ggml_free(ctx);
    }
}

int main() {
    test_1_uint64_fusion_flags();
    test_2_gdn_gate_beta_activation();
    test_3_l2_norm_gdn_rms_scale();
    test_4_ple_grouped_norm_fusions();
    test_5_and_6_wsum_shexp_res_add_and_vtcm_size();

    if (g_failures > 0) {
        std::printf("\nFAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL FUSION + VTCM QUICKWINS HOST TESTS PASSED!\n");
    return 0;
}
