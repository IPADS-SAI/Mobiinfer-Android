// Host-only test simulating real ggml_gallocr buffer allocation on 40-layer
// Qwen4-35B-A3B-shaped graphs (n_tokens = 1, 7, 512, 1024) and running real
// HTP fusion (htp_fusion_tag_graph + htp_kparams_solve + htp_fusion_try_fuse).
//
// Verifies:
//   1. SWIGLU + MUL_MAT_ID (HMX & HVX) hits 100% across all 40 layers (0 ov_gate_up misses),
//      covering separate gate/up, prefill_split_overlap (mul_mat_id_inplace views),
//      merged gate_up, and SILU+MUL chains — including heavy-hole fragmentation scenarios
//      where the baseline hits significant ov_gate_up misses.
//   2. DSV4_HC_POST + RMS_NORM + MUL hits 100% across all HC sites (0 residual partial-overlap
//      misses and 0 x_ov 2-phase VTCM staging fallbacks), covering both non-view residual
//      and view residual (final layer get_rows + reshape_3d).
//   3. Allocator safety invariants:
//      - Multi-consumer residual is never overwritten by RMS_NORM.
//      - GGML_TENSOR_FLAG_OUTPUT residual is never overwritten by RMS_NORM.
//      - Multi-buffer (HTP0 vs CPU) mismatch never aliases across buffers.
//      - Unfused execution order has zero unsafe live-range aliasing.
//   4. Prints exact BEFORE (GGML_GALLOCR_FUSION_LAYOUT=0) vs AFTER (=1) fusion hit counts
//      and exact ggml_gallocr compute buffer size delta in MiB.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/dsv4-hc-ops.h"
#include "htp/matmul-ops.h"
#include "htp/unary-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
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
int    opt_mm_select                  = 2;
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
int    opt_opfusion                   = 1;
int    opt_rt_repack                  = 1;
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

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return true; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}
bool ggml_hexagon_slab_meta_get(const ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

// ---------------------------------------------------------------------------
// Minimal virtual-address ggml_backend_buffer_type matching Hexagon alignment (128B)
// ---------------------------------------------------------------------------
namespace {

struct mock_buf_ctx {
    uintptr_t base;
    size_t    size;
};

static uintptr_t g_next_vaddr = 0x1000000000ULL;

static void mock_buf_free(ggml_backend_buffer_t buf) {
    delete static_cast<mock_buf_ctx *>(buf->context);
}

static void * mock_buf_get_base(ggml_backend_buffer_t buf) {
    return reinterpret_cast<void *>(static_cast<mock_buf_ctx *>(buf->context)->base);
}

static enum ggml_status mock_buf_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}

static void mock_buf_reset(ggml_backend_buffer_t) {}

static const char * mock_buft_name_htp(ggml_backend_buffer_type_t) { return "HTP0-mock"; }
static const char * mock_buft_name_cpu(ggml_backend_buffer_type_t) { return "CPU-mock"; }

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new mock_buf_ctx();
    ctx->size  = size;
    g_next_vaddr = (g_next_vaddr + 0x100000ULL - 1ULL) & ~(0x100000ULL - 1ULL);
    ctx->base  = g_next_vaddr;
    g_next_vaddr += ((size + 0x100000ULL) & ~(0x100000ULL - 1ULL));

    auto * buf = new ggml_backend_buffer();
    std::memset(buf, 0, sizeof(*buf));
    buf->iface.free_buffer = mock_buf_free;
    buf->iface.get_base    = mock_buf_get_base;
    buf->iface.init_tensor = mock_buf_init_tensor;
    buf->iface.reset       = mock_buf_reset;
    buf->buft              = buft;
    buf->context           = ctx;
    buf->size              = size;
    buf->usage             = GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    return buf;
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t) { return 128; }
static size_t mock_buft_get_max_size(ggml_backend_buffer_type_t) { return (size_t) 4ULL * 1024ULL * 1024ULL * 1024ULL; }
static size_t mock_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * t) { return ggml_nbytes(t); }

static ggml_backend_buffer_type make_mock_buft(const char * (*name_fn)(ggml_backend_buffer_type_t)) {
    ggml_backend_buffer_type bt {};
    bt.iface.get_name       = name_fn;
    bt.iface.alloc_buffer   = mock_buft_alloc_buffer;
    bt.iface.get_alignment  = mock_buft_get_alignment;
    bt.iface.get_max_size   = mock_buft_get_max_size;
    bt.iface.get_alloc_size = mock_buft_get_alloc_size;
    return bt;
}

static ggml_backend_buffer_type g_mock_buft_htp = make_mock_buft(mock_buft_name_htp);
static ggml_backend_buffer_type g_mock_buft_cpu = make_mock_buft(mock_buft_name_cpu);

} // namespace

// Backend functions called by ggml-alloc.c
extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name(buft);
}
ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return buft->iface.alloc_buffer(buft, size);
}
ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor **, int) {
    return buft->iface.alloc_buffer(buft, 128);
}
size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_alignment(buft);
}
size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_max_size(buft);
}
size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * t) {
    return buft->iface.get_alloc_size(buft, t);
}
size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t, ggml_tensor **, int) {
    return 0;
}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }

void ggml_backend_buffer_free(ggml_backend_buffer_t buf) {
    if (!buf) return;
    if (buf->iface.free_buffer) buf->iface.free_buffer(buf);
    delete buf;
}
void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buf) {
    return buf->iface.get_base(buf);
}
size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buf) {
    return buf->size;
}
size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buf) {
    return ggml_backend_buft_get_alignment(buf->buft);
}
size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buf, const ggml_tensor * t) {
    return ggml_backend_buft_get_alloc_size(buf->buft, t);
}
void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buf, enum ggml_backend_buffer_usage usage) {
    buf->usage = usage;
}
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buf) {
    return buf ? buf->usage : GGML_BACKEND_BUFFER_USAGE_ANY;
}
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "HTP0-mock"; }
void ggml_backend_buffer_reset(ggml_backend_buffer_t buf) {
    if (buf && buf->iface.reset) buf->iface.reset(buf);
}
enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buf, ggml_tensor * t, void * addr) {
    t->buffer = buf;
    t->data   = addr;
    return GGML_STATUS_SUCCESS;
}
enum ggml_status ggml_backend_view_init(ggml_tensor * t) {
    GGML_ASSERT(t->view_src != NULL);
    t->buffer = t->view_src->buffer;
    t->data   = (char *) t->view_src->data + t->view_offs;
    return GGML_STATUS_SUCCESS;
}
ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t) { return &g_mock_buft_htp; }
void ggml_backend_tensor_memset(ggml_tensor *, uint8_t, size_t, size_t) {}
void ggml_backend_tensor_set(ggml_tensor *, const void *, size_t, size_t) {}
} // extern "C"

// ---------------------------------------------------------------------------
// Live-range verifier: proves unfused execution never aliases two live tensors
// ---------------------------------------------------------------------------
static bool verify_unfused_live_ranges(const ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, int> last_use;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * n = gf->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (n->src[j]) {
                const ggml_tensor * root = n->src[j]->view_src ? n->src[j]->view_src : n->src[j];
                last_use[root] = i;
            }
        }
        if (n->view_src) {
            last_use[n->view_src] = i;
        }
    }

    std::vector<const ggml_tensor *> live;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * n = gf->nodes[i];
        if (!n->view_src && n->buffer != nullptr && n->data != nullptr && ggml_nbytes(n) > 0) {
            const uintptr_t n0 = (uintptr_t) n->data;
            const uintptr_t n1 = n0 + ggml_nbytes(n);
            for (const ggml_tensor * prev : live) {
                const auto it = last_use.find(prev);
                const bool prev_is_output = (prev->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
                const bool prev_alive_after = prev_is_output || (it != last_use.end() && it->second > i);
                const bool prev_alive_now   = prev_is_output || (it != last_use.end() && it->second >= i);
                if (!prev_alive_now) continue;

                const uintptr_t p0 = (uintptr_t) prev->data;
                const uintptr_t p1 = p0 + ggml_nbytes(prev);
                if (!(n0 < p1 && p0 < n1)) continue;

                // Overlap with a tensor live AFTER node i is always illegal
                if (prev_alive_after) {
                    std::fprintf(stderr, "ALIAS BUG: node %d (%s %s) [%p,%p) overlaps still-live %s [%p,%p)\n",
                                 i, ggml_op_desc(n), n->name, (void *) n0, (void *) n1,
                                 prev->name, (void *) p0, (void *) p1);
                    return false;
                }
                // Overlap with a dying src[j] at node i is only legal for exact in-place on can_inplace ops
                bool legal_inplace = false;
                if (ggml_op_can_inplace(n->op)) {
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (n->src[j] == prev && n->data == prev->data && ggml_are_same_layout(n, prev)) {
                            legal_inplace = true;
                            break;
                        }
                    }
                }
                if (!legal_inplace) {
                    std::fprintf(stderr, "ALIAS BUG: node %d (%s %s) [%p,%p) illegally overlaps dying %s [%p,%p)\n",
                                 i, ggml_op_desc(n), n->name, (void *) n0, (void *) n1,
                                 prev->name, (void *) p0, (void *) p1);
                    return false;
                }
            }
            live.push_back(n);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B-shaped graph builder + fusion analyzer
// ---------------------------------------------------------------------------
enum class moe_mode {
    SEPARATE,
    PREFILL_SPLIT_OVERLAP,
    MERGED_GATE_UP,
    SILU_MUL,
};

struct weight_arena {
    uintptr_t cur = 0x4000000000ULL;
    void assign_weight(ggml_tensor * t, bool tiled = true) {
        cur = (cur + 255ULL) & ~255ULL;
        t->data = reinterpret_cast<void *>(cur);
        cur += ((ggml_nbytes(t) + 255ULL) & ~255ULL);
        if (tiled && ggml_is_quantized(t->type)) {
            ggml_hexagon_tensor_set_flags(t, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        } else {
            ggml_hexagon_tensor_set_flags(t, HTP_TENSOR_WEIGHT);
        }
    }
};

struct fusion_stats {
    int swiglu_mmid_total         = 0;
    int swiglu_mmid_fused         = 0;
    int swiglu_mmid_hmx_total     = 0;
    int swiglu_mmid_hmx_fused     = 0;
    int swiglu_mmid_ov_gate_up    = 0;

    int hc_post_total             = 0;
    int hc_post_rms_fused         = 0;
    int hc_post_rms_mul_fused     = 0;
    int hc_post_res_partial_ov    = 0;
    int hc_post_res_exact_inplace = 0;
    int hc_post_res_disjoint      = 0;
    int hc_post_x_ov              = 0;

    size_t gallocr_bytes          = 0;
    bool   live_range_ok          = true;
};

static fusion_stats run_qwen4_scenario(
        int64_t  n_tokens,
        int      n_layers,
        moe_mode mode,
        bool     final_layer_out_ids,
        bool     with_qsa_hole,
        bool     verbose_misses) {
    // Qwen4-35B-A3B exact dimensions
    const int64_t n_embd        = 2048;
    const int64_t hc            = 4;
    const int64_t hc_dim        = n_embd * hc; // 8192
    const int64_t hc_lr         = 256;
    const int64_t n_ff_exp      = 512;
    const int64_t n_ff_shexp    = 512;
    const int64_t n_expert      = 256;
    const int64_t n_expert_used = 8;
    const int64_t n_head        = 16;
    const int64_t n_head_kv     = 2;
    const int64_t head_dim      = 256;
    const int64_t ssm_d_state   = 128;
    const int64_t ssm_n_group   = 16;
    const int64_t ssm_dt_rank   = 32;
    const int64_t conv_dim      = ssm_d_state * ssm_n_group * 2 + ssm_d_state * ssm_dt_rank; // 8192
    const int64_t value_dim     = ssm_d_state * ssm_dt_rank;                                  // 4096

    ggml_init_params ip {};
    ip.mem_size   = 128u * 1024u * 1024u;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx != nullptr);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, false);
    weight_arena wa;

    auto mk_w = [&](ggml_type tp, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) -> ggml_tensor * {
        ggml_tensor * t = (ne2 > 1) ? ggml_new_tensor_3d(ctx, tp, ne0, ne1, ne2)
                        : (ne1 > 1) ? ggml_new_tensor_2d(ctx, tp, ne0, ne1)
                                    : ggml_new_tensor_1d(ctx, tp, ne0);
        wa.assign_weight(t, ggml_is_quantized(tp));
        return t;
    };

    ggml_tensor * w_hc_norm   = mk_w(GGML_TYPE_F32,  hc_dim);
    ggml_tensor * w_hc_down   = mk_w(GGML_TYPE_Q4_0, hc_dim, hc_lr);
    ggml_tensor * w_hc_inject = mk_w(GGML_TYPE_Q4_0, hc_dim, hc);
    ggml_tensor * w_hc_up     = mk_w(GGML_TYPE_Q4_0, hc_lr, hc_dim);

    ggml_tensor * w_wqkv      = mk_w(GGML_TYPE_Q4_0, n_embd, conv_dim);
    ggml_tensor * w_z         = mk_w(GGML_TYPE_Q4_0, n_embd, value_dim);
    ggml_tensor * w_ba        = mk_w(GGML_TYPE_Q4_0, n_embd, ssm_dt_rank * 2);
    ggml_tensor * w_conv1d    = mk_w(GGML_TYPE_F32,  4, conv_dim);
    ggml_tensor * w_ssm_out   = mk_w(GGML_TYPE_Q4_0, value_dim, n_embd);
    ggml_tensor * w_conv_st   = mk_w(GGML_TYPE_F32,  3, conv_dim);
    ggml_tensor * w_ple_key   = mk_w(GGML_TYPE_Q4_0, n_embd, hc_dim);
    ggml_tensor * w_ple_val   = mk_w(GGML_TYPE_Q4_0, n_embd, n_embd);

    ggml_tensor * w_wq        = mk_w(GGML_TYPE_Q4_0, n_embd, head_dim * n_head * 2);
    ggml_tensor * w_wk        = mk_w(GGML_TYPE_Q4_0, n_embd, head_dim * n_head_kv);
    ggml_tensor * w_wv        = mk_w(GGML_TYPE_Q4_0, n_embd, head_dim * n_head_kv);
    ggml_tensor * w_wo        = mk_w(GGML_TYPE_Q4_0, head_dim * n_head, n_embd);
    ggml_tensor * w_qsa_proj  = mk_w(GGML_TYPE_Q4_0, n_embd, 4096);

    ggml_tensor * w_gate_inp  = mk_w(GGML_TYPE_F32,  n_embd, n_expert);
    ggml_tensor * w_up_exps   = mk_w(GGML_TYPE_Q2_K, n_embd, n_ff_exp, n_expert);
    ggml_tensor * w_gate_exps = mk_w(GGML_TYPE_Q2_K, n_embd, n_ff_exp, n_expert);
    ggml_tensor * w_gu_exps   = mk_w(GGML_TYPE_Q2_K, n_embd, n_ff_exp * 2, n_expert);
    ggml_tensor * w_down_exps = mk_w(GGML_TYPE_Q2_K, n_ff_exp, n_embd, n_expert);

    ggml_tensor * w_up_sh     = mk_w(GGML_TYPE_Q4_0, n_embd, n_ff_shexp);
    ggml_tensor * w_gate_sh   = mk_w(GGML_TYPE_Q4_0, n_embd, n_ff_shexp);
    ggml_tensor * w_down_sh   = mk_w(GGML_TYPE_Q4_0, n_ff_shexp, n_embd);
    ggml_tensor * w_g_inp_sh  = mk_w(GGML_TYPE_F32,  n_embd, 1);

    ggml_tensor * inpL = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inpL);
    ggml_tensor * inp_out_ids = nullptr;
    if (final_layer_out_ids) {
        inp_out_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(inp_out_ids);
    }

    ggml_tensor * res_hc = ggml_repeat_4d(ctx,
            ggml_reshape_3d(ctx, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);

    auto build_hc_mix = [&](ggml_tensor * x, ggml_tensor ** out_inject, int il) -> ggml_tensor * {
        const int64_t nt = x->ne[2];
        ggml_tensor * xn = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_format_name(xn, "hc_group_rms-%d", il);
        ggml_tensor * gamma = ggml_reshape_3d(ctx, w_hc_norm, n_embd, hc, 1);
        xn = ggml_mul_inplace(ctx, xn, gamma);
        ggml_format_name(xn, "hc_group_scaled-%d", il);
        xn = ggml_reshape_2d(ctx, xn, hc_dim, nt);

        ggml_tensor * lo = ggml_mul_mat(ctx, w_hc_down, xn);
        if (out_inject) {
            *out_inject = ggml_mul_mat(ctx, w_hc_inject, xn);
            ggml_build_forward_expand(gf, lo);
            ggml_build_forward_expand(gf, *out_inject);
        }
        lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / (float) hc));
        ggml_tensor * gate_logits = ggml_mul_mat(ctx, w_hc_up, lo);
        ggml_tensor * xn_3d = ggml_reshape_3d(ctx, xn, n_embd, hc, nt);
        ggml_tensor * g_3d  = ggml_reshape_3d(ctx, gate_logits, n_embd, hc, nt);
        return ggml_dsv4_hc_pre(ctx, xn_3d, g_3d, 1.0f / (float) hc, /*gated=*/ true);
    };

    auto build_hc_combine = [&](ggml_tensor * residual, ggml_tensor * block_out, ggml_tensor * inject) -> ggml_tensor * {
        ggml_tensor * w = ggml_sigmoid(ctx, ggml_scale(ctx, inject, 1.0f / (float) hc));
        w = ggml_scale(ctx, w, 2.0f);
        return ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);
    };

    for (int il = 0; il < n_layers; ++il) {
        // Layer 1 PLE block
        if (il == 1) {
            ggml_tensor * ple_emb = ggml_reshape_2d(ctx, inpL, n_embd, n_tokens);
            ggml_tensor * p_key   = ggml_mul_mat(ctx, w_ple_key, ple_emb);
            ggml_tensor * p_val   = ggml_mul_mat(ctx, w_ple_val, ple_emb);
            ggml_tensor * p_k3    = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, p_key, n_embd, hc, n_tokens), 1e-6f);
            ggml_tensor * p_q3    = ggml_rms_norm(ctx, res_hc, 1e-6f);
            ggml_tensor * p_s     = ggml_sum_rows(ctx, ggml_mul(ctx, p_k3, p_q3));
            ggml_tensor * p_gate  = ggml_sigmoid(ctx, p_s);
            ggml_tensor * p_v3    = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, p_val, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
            ggml_tensor * p_gated = ggml_mul(ctx, p_v3, p_gate);
            res_hc = ggml_add(ctx, res_hc, p_gated);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc, &inject, il);
        ggml_build_forward_expand(gf, cur);

        if ((il + 1) % 4 != 0) {
            ggml_tensor * qkv = ggml_mul_mat(ctx, w_wqkv, cur);
            ggml_tensor * z   = ggml_mul_mat(ctx, w_z, cur);
            ggml_tensor * ba  = ggml_mul_mat(ctx, w_ba, cur);
            ggml_tensor * qkv_t = ggml_transpose(ctx, qkv);
            ggml_tensor * conv_in = ggml_concat(ctx, w_conv_st, qkv_t, 0);
            ggml_tensor * conv_out = ggml_silu_inplace(ctx, ggml_ssm_conv(ctx, conv_in, w_conv1d));
            ggml_tensor * q_c = ggml_l2_norm(ctx, ggml_view_3d(ctx, conv_out, ssm_d_state, ssm_n_group, n_tokens,
                                                               (size_t) ssm_d_state * 4, conv_out->nb[1], 0), 1e-6f);
            ggml_tensor * k_c = ggml_l2_norm(ctx, ggml_view_3d(ctx, conv_out, ssm_d_state, ssm_n_group, n_tokens,
                                                               (size_t) ssm_d_state * 4, conv_out->nb[1],
                                                               (size_t) ssm_d_state * ssm_n_group * 4), 1e-6f);
            ggml_tensor * v_c = ggml_view_3d(ctx, conv_out, ssm_d_state, ssm_dt_rank, n_tokens,
                                             (size_t) ssm_d_state * 4, conv_out->nb[1],
                                             (size_t) (conv_dim - value_dim) * 4);
            ggml_tensor * g   = ggml_sigmoid(ctx, z);
            ggml_tensor * ba_s   = ggml_sum_rows(ctx, ba);
            ggml_tensor * qk_cat = ggml_concat(ctx,
                                               ggml_reshape_2d(ctx, q_c, ssm_d_state * ssm_n_group, n_tokens),
                                               ggml_reshape_2d(ctx, k_c, ssm_d_state * ssm_n_group, n_tokens), 0);
            ggml_tensor * v_2d   = ggml_cont_2d(ctx, v_c, value_dim, n_tokens);
            ggml_tensor * o      = ggml_mul(ctx, ggml_add(ctx, ggml_add(ctx, v_2d, qk_cat), ba_s), g);
            cur = ggml_mul_mat(ctx, w_ssm_out, o);
        } else {
            ggml_tensor * qsa_extra = nullptr;
            if (with_qsa_hole) {
                // Realistic QSA indexer + score expansion scratch creating 8 MiB holes (u512)
                ggml_tensor * qsa_a = ggml_mul_mat(ctx, w_qsa_proj, cur);
                ggml_tensor * qsa_b = ggml_relu(ctx, ggml_add(ctx, qsa_a, ggml_scale(ctx, qsa_a, 0.5f)));
                qsa_extra = ggml_sum_rows(ctx, qsa_b);
            }
            ggml_tensor * qfull = ggml_mul_mat(ctx, w_wq, cur);
            ggml_tensor * k     = ggml_mul_mat(ctx, w_wk, cur);
            ggml_tensor * v     = ggml_mul_mat(ctx, w_wv, cur);
            ggml_tensor * kv_s  = ggml_sum_rows(ctx, ggml_add(ctx, k, v));
            if (qsa_extra) kv_s = ggml_add(ctx, kv_s, qsa_extra);
            ggml_tensor * q_h = ggml_cont(ctx, ggml_view_2d(ctx, qfull, head_dim * n_head, n_tokens, qfull->nb[1], 0));
            ggml_tensor * g_h = ggml_cont(ctx, ggml_view_2d(ctx, qfull, head_dim * n_head, n_tokens, qfull->nb[1],
                                                            (size_t) head_dim * n_head * sizeof(float)));
            ggml_tensor * gated = ggml_mul(ctx, ggml_add(ctx, q_h, kv_s), ggml_sigmoid(ctx, g_h));
            cur = ggml_mul_mat(ctx, w_wo, gated);
        }

        if (il == n_layers - 1 && inp_out_ids) {
            cur    = ggml_get_rows(ctx, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx, inject, inp_out_ids);
            res_hc = ggml_reshape_2d(ctx, res_hc, n_embd * hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject);

        cur = build_hc_mix(res_hc, &inject, il);
        const int64_t nt_ffn = cur->ne[1];

        // Shared expert before MoE
        ggml_tensor * sh_up   = ggml_mul_mat(ctx, w_up_sh, cur);
        ggml_tensor * sh_gate = ggml_mul_mat(ctx, w_gate_sh, cur);
        ggml_tensor * sh_act  = ggml_swiglu_split(ctx, sh_gate, sh_up);
        ggml_tensor * ffn_shexp = ggml_mul_mat(ctx, w_down_sh, sh_act);
        ggml_tensor * sh_g = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_g_inp_sh, cur));
        ggml_build_forward_expand(gf, ffn_shexp);
        ggml_build_forward_expand(gf, sh_g);

        // Optional 8 MiB hole right before SWIGLU to stress gallocr aliasing of down onto gate/up
        ggml_tensor * hole_tag = nullptr;
        if (with_qsa_hole) {
            ggml_tensor * tmp_hole = ggml_mul_mat(ctx, w_qsa_proj, cur); // [4096, nt] = 8 MiB at u512
            hole_tag = ggml_sum_rows(ctx, tmp_hole);
            ggml_build_forward_expand(gf, hole_tag);
        }

        // MoE router
        ggml_tensor * logits = ggml_mul_mat(ctx, w_gate_inp, cur);
        ggml_tensor * probs  = ggml_soft_max(ctx, logits);
        ggml_tensor * ids    = ggml_top_k(ctx, probs, n_expert_used);
        ggml_tensor * probs3 = ggml_reshape_3d(ctx, probs, 1, n_expert, nt_ffn);
        ggml_tensor * weights = ggml_get_rows(ctx, probs3, ids);
        weights = ggml_reshape_2d(ctx, weights, n_expert_used, nt_ffn);
        ggml_tensor * w_sum = ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 6.103515625e-5f, 1e30f);
        weights = ggml_div(ctx, weights, w_sum);
        weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, nt_ffn);
        ggml_build_forward_expand(gf, weights);

        // Routed experts
        ggml_tensor * cur3 = ggml_reshape_3d(ctx, cur, n_embd, 1, nt_ffn);
        ggml_tensor * gate = nullptr;
        ggml_tensor * up   = nullptr;
        if (mode == moe_mode::SEPARATE || mode == moe_mode::SILU_MUL) {
            up   = ggml_mul_mat_id(ctx, w_up_exps,   cur3, ids);
            gate = ggml_mul_mat_id(ctx, w_gate_exps, cur3, ids);
        } else if (mode == moe_mode::PREFILL_SPLIT_OVERLAP) {
            ggml_tensor * gate_a = ggml_mul_mat_id(ctx, w_gate_exps, cur3, ids);
            ggml_tensor * up_a   = ggml_mul_mat_id(ctx, w_up_exps,   cur3, ids);
            ggml_build_forward_expand(gf, gate_a);
            ggml_build_forward_expand(gf, up_a);
            up   = ggml_mul_mat_id_inplace(ctx, w_up_exps,   cur3, ids, up_a);
            gate = ggml_mul_mat_id_inplace(ctx, w_gate_exps, cur3, ids, gate_a);
        } else {
            ggml_tensor * gu = ggml_mul_mat_id(ctx, w_gu_exps, cur3, ids);
            gate = ggml_view_3d(ctx, gu, n_ff_exp, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
            up   = ggml_view_3d(ctx, gu, n_ff_exp, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff_exp * gu->nb[0]);
        }

        ggml_tensor * swiglu = nullptr;
        if (mode == moe_mode::SILU_MUL) {
            ggml_build_forward_expand(gf, up);
            ggml_build_forward_expand(gf, gate);
            ggml_tensor * g_silu = ggml_silu(ctx, gate);
            swiglu = ggml_mul(ctx, g_silu, up);
        } else {
            swiglu = ggml_swiglu_split(ctx, gate, up);
        }
        ggml_format_name(swiglu, "ffn_moe_swiglu-%d", il);
        ggml_tensor * down = ggml_mul_mat_id(ctx, w_down_exps, swiglu, ids);
        ggml_format_name(down, "ffn_moe_down-%d", il);

        ggml_tensor * wsum = ggml_mul(ctx, down, weights);
        ggml_build_forward_expand(gf, wsum);
        ggml_tensor * moe_out = nullptr;
        for (int64_t e = 0; e < n_expert_used; ++e) {
            ggml_tensor * ei = ggml_view_2d(ctx, wsum, n_embd, nt_ffn, wsum->nb[2], (size_t) e * wsum->nb[1]);
            ggml_build_forward_expand(gf, ei);
            moe_out = moe_out ? ggml_add(ctx, moe_out, ei) : ei;
        }
        ffn_shexp = ggml_mul(ctx, ffn_shexp, sh_g);
        if (hole_tag) ffn_shexp = ggml_add(ctx, ffn_shexp, hole_tag);
        cur = ggml_add(ctx, moe_out, ffn_shexp);

        res_hc = build_hc_combine(res_hc, cur, inject);
    }

    // Final hc_head mix
    ggml_tensor * final_cur = build_hc_mix(res_hc, nullptr, -1);
    ggml_set_output(final_cur);
    ggml_build_forward_expand(gf, final_cur);

    ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
    GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

    fusion_stats st {};
    st.gallocr_bytes = ggml_gallocr_get_buffer_size(galloc, 0);
    st.live_range_ok = verify_unfused_live_ranges(gf);

    htp_fusion_tag_graph(gf);

    ggml_hexagon_session sess {};
    std::vector<htp_opnode> batch;
    batch.reserve(gf->n_nodes);

    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (ggml_op_is_empty(n->op)) continue;

        const htp_op_code opcode = htp_op_remap(n);
        if (opcode == HTP_OP_INVALID) {
            batch.clear();
            continue;
        }

        htp_opnode op(opcode, n);
        if (opcode == HTP_OP_MUL_MAT_ID && n->src[1]->ne[2] < n->src[0]->ne[2]) {
            htp_mm_kernel_params kp {};
            kp.kernel_type  = HTP_MM_KERNEL_HVX_QUANT_ROW;
            kp.n_hvx        = (uint8_t) sess.n_hvx;
            kp.n_hmx        = 0;
            kp.act_row_size = (uint32_t) n->src[1]->nb[1];
            kp.n_prefetch   = 2;
            op.set_kparams(kp);
        } else if (!htp_kparams_solve(&sess, op)) {
            batch.clear();
            continue;
        }

        const bool is_swiglu_mmid_cand =
            !batch.empty() &&
            batch.back().opcode == HTP_OP_GLU_SWIGLU &&
            op.opcode == HTP_OP_MUL_MAT_ID;
        bool is_swiglu_hmx = false;
        bool is_ov_gate_up = false;
        if (is_swiglu_mmid_cand) {
            st.swiglu_mmid_total++;
            const auto * kp = op.kparams<htp_mm_kernel_params>();
            is_swiglu_hmx = (kp->n_hmx > 0);
            if (is_swiglu_hmx) st.swiglu_mmid_hmx_total++;
            const ggml_tensor * g = nullptr;
            const ggml_tensor * u = nullptr;
            if (batch.back().node->op == GGML_OP_GLU) {
                g = batch.back().node->src[0];
                u = batch.back().node->src[1];
            } else if (batch.back().node->op == GGML_OP_UNARY && !batch.back().fused.empty()) {
                g = batch.back().node->src[0];
                const ggml_tensor * m = batch.back().fused[0];
                u = (m->src[0] == batch.back().node) ? m->src[1] : m->src[0];
            }
            const ggml_tensor * d = op.dst();
            if (u) {
                is_ov_gate_up = htp_tensors_overlap(d, g) || htp_tensors_overlap(d, u);
            } else if (g) {
                is_ov_gate_up = htp_tensors_overlap(d, g);
            }
        }

        const bool is_hc_rms_cand =
            !batch.empty() &&
            batch.back().opcode == HTP_OP_DSV4_HC_POST &&
            op.opcode == HTP_OP_RMS_NORM;
        if (is_hc_rms_cand) {
            st.hc_post_total++;
            const ggml_tensor * res = batch.back().inputs[1];
            const ggml_tensor * x   = batch.back().inputs[0];
            const ggml_tensor * rms = n;
            if (htp_tensors_overlap(rms, res)) {
                if (rms->data == res->data && ggml_are_same_stride(rms, res)) {
                    st.hc_post_res_exact_inplace++;
                } else {
                    st.hc_post_res_partial_ov++;
                    if (verbose_misses) {
                        std::printf("  MISS HC_POST+RMS (%s): rms=%p res=%p diff=%td\n",
                                    n->name, rms->data, res->data,
                                    (ptrdiff_t) ((uintptr_t) rms->data - (uintptr_t) res->data));
                    }
                }
            } else {
                st.hc_post_res_disjoint++;
            }
            if (htp_tensors_overlap(rms, x)) {
                st.hc_post_x_ov++;
            }
        }

        const bool is_hc_rms_mul_cand =
            !batch.empty() &&
            batch.back().opcode == HTP_OP_DSV4_HC_POST &&
            batch.back().kparams<htp_dsv4_hc_post_kernel_params>()->kernel_type == HTP_DSV4_HC_POST_KERNEL_IDENTITY_RMS &&
            op.opcode == HTP_OP_MUL;

        const bool fused = !batch.empty() && htp_fusion_try_fuse(&sess, batch.back(), op);
        if (is_swiglu_mmid_cand) {
            if (fused) {
                st.swiglu_mmid_fused++;
                if (is_swiglu_hmx) st.swiglu_mmid_hmx_fused++;
            } else {
                if (is_ov_gate_up) st.swiglu_mmid_ov_gate_up++;
                if (verbose_misses) {
                    std::printf("  MISS SWIGLU+MMID (%s): hmx=%d ov_gate_up=%d\n",
                                n->name, (int) is_swiglu_hmx, (int) is_ov_gate_up);
                }
            }
        }
        if (is_hc_rms_cand && fused) {
            st.hc_post_rms_fused++;
        }
        if (is_hc_rms_mul_cand && fused) {
            st.hc_post_rms_mul_fused++;
        }

        if (!fused) {
            batch.push_back(std::move(op));
        }
    }

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return st;
}

// ---------------------------------------------------------------------------
// Safety unit tests for edge cases in ggml-alloc.c
// ---------------------------------------------------------------------------
static int test_safety_edge_cases() {
    int fails = 0;
    auto check = [&](bool cond, const char * msg) {
        if (!cond) {
            std::printf("  FAIL safety: %s\n", msg);
            fails++;
        } else {
            std::printf("  ok   safety: %s\n", msg);
        }
    };

    setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);

    // 1. Multi-consumer residual: residual used by DSV4_HC_POST AND a later ADD after RMS_NORM
    {
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * x0   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8); ggml_set_input(x0);
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);    ggml_set_input(post);
        ggml_tensor * res  = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x0, 2048, 1, 8), 2048, 4, 8, 1);
        ggml_tensor * hc   = ggml_dsv4_hc_post(ctx, x0, res, post, nullptr);
        ggml_tensor * rms  = ggml_rms_norm(ctx, hc, 1e-6f);
        ggml_tensor * out  = ggml_add(ctx, rms, res); // second consumer of res AFTER rms!
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
        GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

        check(!htp_tensors_overlap(rms, res), "multi-consumer residual is NOT overwritten by RMS_NORM");
        check(verify_unfused_live_ranges(gf), "multi-consumer residual live-range check");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    // 2. Output-flagged residual: residual has GGML_TENSOR_FLAG_OUTPUT
    {
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * x0   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8); ggml_set_input(x0);
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);    ggml_set_input(post);
        ggml_tensor * res  = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x0, 2048, 1, 8), 2048, 4, 8, 1);
        ggml_set_output(res);
        ggml_tensor * hc   = ggml_dsv4_hc_post(ctx, x0, res, post, nullptr);
        ggml_tensor * rms  = ggml_rms_norm(ctx, hc, 1e-6f);
        ggml_set_output(rms);
        ggml_build_forward_expand(gf, rms);

        ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
        GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

        check(!htp_tensors_overlap(rms, res), "GGML_TENSOR_FLAG_OUTPUT residual is NOT overwritten by RMS_NORM");
        check(verify_unfused_live_ranges(gf), "output residual live-range check");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    // 3. Multi-buffer safety: residual allocated on CPU (buf 1), DSV4_HC_POST + RMS_NORM on HTP0 (buf 0)
    {
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * x0   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8); ggml_set_input(x0);
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);    ggml_set_input(post);
        ggml_tensor * res  = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x0, 2048, 1, 8), 2048, 4, 8, 1);
        ggml_tensor * hc   = ggml_dsv4_hc_post(ctx, x0, res, post, nullptr);
        ggml_tensor * rms  = ggml_rms_norm(ctx, hc, 1e-6f);
        ggml_set_output(rms);
        ggml_build_forward_expand(gf, rms);

        ggml_backend_buffer_type_t bufts[2] = { &g_mock_buft_htp, &g_mock_buft_cpu };
        std::vector<int> node_bufs(gf->n_nodes, 0);
        std::vector<int> leaf_bufs(gf->n_leafs, 0);
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i] == res) node_bufs[i] = 1; // put residual on CPU buffer 1
        }
        ggml_gallocr_t galloc = ggml_gallocr_new_n(bufts, 2);
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc, gf, node_bufs.data(), leaf_bufs.data()));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

        check(res->buffer != rms->buffer, "multi-buffer: RMS_NORM on HTP0 does NOT reuse residual on CPU");
        check(!htp_tensors_overlap(rms, res), "multi-buffer: disjoint addresses across buffers");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    // 4. Direct ov_gate_up stress test for separate, split_ov, merged_gu, and silu_mul:
    //    Place an 8 MiB tensor (`side`) that dies at `gate`/`up` so `swiglu` takes `side`'s
    //    8 MiB best-fit hole while `up`+`gate` sit at the tail of the chunk. In baseline (LAYOUT=0),
    //    freeing `up`+`gate` merges them into the tail free block and `down` (32 MiB) lands directly
    //    on top of `up`/`gate` (ov_gate_up=1 -> HMX fusion REJECTED). With LAYOUT=1, `up` and `gate`
    //    stay live across `down`, guaranteeing ov_gate_up=0 and 100% HMX fusion!
    auto run_ov_stress = [&](const char * label, moe_mode m) {
        const int64_t nt = 512, n_embd = 2048, n_ff = 512, n_exp = 256, k = 8;
        auto run_once = [&](const char * env_val, bool & out_fused, bool & out_ov, size_t & out_bytes) {
            setenv("GGML_GALLOCR_FUSION_LAYOUT", env_val, 1);
            ggml_init_params ip { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            auto mk = [&](ggml_type tp, int64_t a, int64_t b, int64_t c = 1) {
                ggml_tensor * t = c > 1 ? ggml_new_tensor_3d(ctx, tp, a, b, c)
                                        : ggml_new_tensor_2d(ctx, tp, a, b);
                wa.assign_weight(t, ggml_is_quantized(tp));
                return t;
            };
            ggml_tensor * w_side = mk(GGML_TYPE_Q4_0, n_embd, 4096);
            ggml_tensor * w_up   = mk(GGML_TYPE_Q2_K, n_embd, n_ff, n_exp);
            ggml_tensor * w_gate = mk(GGML_TYPE_Q2_K, n_embd, n_ff, n_exp);
            ggml_tensor * w_gu   = mk(GGML_TYPE_Q2_K, n_embd, n_ff * 2, n_exp);
            ggml_tensor * w_down = mk(GGML_TYPE_Q2_K, n_ff, n_embd, n_exp);

            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt); ggml_set_input(x);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, nt);      ggml_set_input(ids);

            // `side` (8 MiB) is live during up/gate allocation, then dies right before SWIGLU,
            // creating an exact 8 MiB best-fit hole for `swiglu` while up/gate sit at the chunk tail.
            ggml_tensor * side = ggml_mul_mat(ctx, w_side, x); // 8 MiB
            ggml_build_forward_expand(gf, side);

            ggml_tensor * x3   = ggml_reshape_3d(ctx, x, n_embd, 1, nt);
            ggml_tensor * gate = nullptr;
            ggml_tensor * up   = nullptr;
            if (m == moe_mode::SEPARATE) {
                up   = ggml_mul_mat_id(ctx, w_up,   x3, ids);
                gate = ggml_mul_mat_id(ctx, w_gate, x3, ids);
                ggml_build_forward_expand(gf, up);
                ggml_build_forward_expand(gf, gate);
            } else if (m == moe_mode::SILU_MUL) {
                // Allocate gate before up so up sits at the chunk tail and gets overwritten by down
                // in baseline after mul(silu(gate), up) reuses gate in-place and frees up.
                gate = ggml_mul_mat_id(ctx, w_gate, x3, ids);
                up   = ggml_mul_mat_id(ctx, w_up,   x3, ids);
                ggml_build_forward_expand(gf, gate);
                ggml_build_forward_expand(gf, up);
            } else if (m == moe_mode::PREFILL_SPLIT_OVERLAP) {
                ggml_tensor * ga = ggml_mul_mat_id(ctx, w_gate, x3, ids);
                ggml_tensor * ua = ggml_mul_mat_id(ctx, w_up,   x3, ids);
                ggml_build_forward_expand(gf, ga);
                ggml_build_forward_expand(gf, ua);
                up   = ggml_mul_mat_id_inplace(ctx, w_up,   x3, ids, ua);
                gate = ggml_mul_mat_id_inplace(ctx, w_gate, x3, ids, ga);
                ggml_build_forward_expand(gf, up);
                ggml_build_forward_expand(gf, gate);
            } else {
                ggml_tensor * gu = ggml_mul_mat_id(ctx, w_gu, x3, ids);
                ggml_build_forward_expand(gf, gu);
                gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                up   = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff * gu->nb[0]);
            }

            // Free `side` right before SWIGLU by consuming it into a tiny 1-row sum
            ggml_tensor * side_s = ggml_sum_rows(ctx, side);
            ggml_build_forward_expand(gf, side_s);

            ggml_tensor * swiglu = (m == moe_mode::SILU_MUL)
                ? ggml_mul(ctx, ggml_silu(ctx, gate), up)
                : ggml_swiglu_split(ctx, gate, up);
            ggml_tensor * down = ggml_mul_mat_id(ctx, w_down, swiglu, ids);
            ggml_set_output(down);
            ggml_set_output(side_s);
            ggml_build_forward_expand(gf, down);

            ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
            GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
            out_bytes = ggml_gallocr_get_buffer_size(galloc, 0);
            GGML_ASSERT(verify_unfused_live_ranges(gf));

            out_ov = htp_tensors_overlap(down, gate) || htp_tensors_overlap(down, up);
            htp_fusion_tag_graph(gf);
            ggml_hexagon_session sess {};
            std::vector<htp_opnode> batch;
            out_fused = false;
            for (int i = 0; i < gf->n_nodes; ++i) {
                ggml_tensor * n = gf->nodes[i];
                if (ggml_op_is_empty(n->op)) continue;
                const htp_op_code oc = htp_op_remap(n);
                if (oc == HTP_OP_INVALID) { batch.clear(); continue; }
                htp_opnode op(oc, n);
                if (!htp_kparams_solve(&sess, op)) { batch.clear(); continue; }
                const bool is_cand = !batch.empty() && batch.back().opcode == HTP_OP_GLU_SWIGLU && op.opcode == HTP_OP_MUL_MAT_ID;
                const bool f = !batch.empty() && htp_fusion_try_fuse(&sess, batch.back(), op);
                if (is_cand && f) out_fused = true;
                if (!f) batch.push_back(std::move(op));
            }
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
        };

        bool b_fused = false, b_ov = false, a_fused = false, a_ov = false, def_fused = false, def_ov = false;
        size_t b_bytes = 0, a_bytes = 0, def_bytes = 0;
        setenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX", "0", 1);
        run_once("1", def_fused, def_ov, def_bytes);
        setenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX", "1", 1);
        run_once("0", b_fused, b_ov, b_bytes);
        run_once("1", a_fused, a_ov, a_bytes);
        std::printf("  ov_gate_up stress %-10s | DEF: fused=%d (%.2f MiB) | HMX=1 BEFORE: ov=%d fused=%d (%.2f MiB) -> AFTER: ov=%d fused=%d (%.2f MiB)\n",
                    label, (int) def_fused, def_bytes / (1024.0 * 1024.0),
                    (int) b_ov, (int) b_fused, b_bytes / (1024.0 * 1024.0),
                    (int) a_ov, (int) a_fused, a_bytes / (1024.0 * 1024.0));
        check(!def_fused && def_bytes == b_bytes, "default HMX=0 skips HMX SWIGLU+MMID and avoids peak RAM inflation");
        check(b_ov && !b_fused, "baseline reproduces ov_gate_up HMX fusion miss");
        check(!a_ov && a_fused, "fusion layout eliminates ov_gate_up and unlocks HMX fusion");
    };

    run_ov_stress("separate",  moe_mode::SEPARATE);
    run_ov_stress("split_ov",  moe_mode::PREFILL_SPLIT_OVERLAP);
    run_ov_stress("merged_gu", moe_mode::MERGED_GATE_UP);
    run_ov_stress("silu_mul",  moe_mode::SILU_MUL);
    unsetenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX");

    return fails;
}

int main(int argc, char ** argv) {
    bool verbose = (argc > 1 && std::strcmp(argv[1], "-v") == 0);
    int failures = 0;

    struct scenario {
        const char * label;
        int64_t      nt;
        moe_mode     mode;
        bool         out_ids;
        bool         qsa_hole;
    };

    const scenario cases[] = {
        { "decode  T=1    separate",      1,    moe_mode::SEPARATE,              false, false },
        { "verify  T=7    separate",      7,    moe_mode::SEPARATE,              false, false },
        { "prefill T=512  separate",      512,  moe_mode::SEPARATE,              false, false },
        { "prefill T=512  sep+qsa_hole",  512,  moe_mode::SEPARATE,              false, true  },
        { "prefill T=512  split_ov",      512,  moe_mode::PREFILL_SPLIT_OVERLAP, false, false },
        { "prefill T=512  split_ov+hole", 512,  moe_mode::PREFILL_SPLIT_OVERLAP, false, true  },
        { "prefill T=512  split_ov+out",  512,  moe_mode::PREFILL_SPLIT_OVERLAP, true,  false },
        { "prefill T=512  merged_gu",     512,  moe_mode::MERGED_GATE_UP,        false, false },
        { "prefill T=512  silu_mul+hole", 512,  moe_mode::SILU_MUL,              false, true  },
        { "prefill T=1024 separate",      1024, moe_mode::SEPARATE,              false, false },
        { "prefill T=1024 split_ov+hole", 1024, moe_mode::PREFILL_SPLIT_OVERLAP, false, true  },
    };

    // First verify default mode (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=0):
    // HVX decode/verify (T<=32) is 100% fused, HMX prefill (T>32) is unfused with +0.00 MiB gallocr delta,
    // and DSV4_HC_POST+RMS_NORM+MUL is 100% fused across all scenarios.
    unsetenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX");
    std::printf("=== Default mode (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=0: HVX-only SWIGLU+MMID) ===\n");
    for (const auto & sc : cases) {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "0", 1);
        fusion_stats b = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, false);
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        fusion_stats a = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, false);
        const int expected_fused = a.swiglu_mmid_total - a.swiglu_mmid_hmx_total;
        if (!a.live_range_ok || a.swiglu_mmid_fused != expected_fused || a.swiglu_mmid_hmx_fused != 0 ||
            a.hc_post_rms_mul_fused != a.hc_post_total || a.hc_post_res_partial_ov != 0 || a.hc_post_x_ov != 0 ||
            (sc.nt > 32 && a.gallocr_bytes > b.gallocr_bytes)) {
            std::printf("  FAIL default %s: swiglu=%d/%d (exp %d) hc=%d/%d bytes=%zu->%zu\n",
                        sc.label, a.swiglu_mmid_fused, a.swiglu_mmid_total, expected_fused,
                        a.hc_post_rms_mul_fused, a.hc_post_total, b.gallocr_bytes, a.gallocr_bytes);
            failures++;
        }
    }
    std::printf("  default mode checks complete (failures=%d)\n\n", failures);

    // Next verify opt-in HMX mode (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1):
    setenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX", "1", 1);
    std::printf("=== Opt-in HMX mode (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1) ===\n");
    std::printf("%-29s | %-23s | %-24s | %-27s\n",
                "Scenario", "gallocr buf (B -> A, d)", "SWIGLU+MMID HMX (B -> A)", "HC_POST+RMS+MUL (B -> A)");
    std::printf("------------------------------+-------------------------+--------------------------+----------------------------\n");

    for (const auto & sc : cases) {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "0", 1);
        fusion_stats b = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, false);

        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        fusion_stats a = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, verbose);

        const double b_mib = (double) b.gallocr_bytes / (1024.0 * 1024.0);
        const double a_mib = (double) a.gallocr_bytes / (1024.0 * 1024.0);
        const double d_mib = a_mib - b_mib;

        std::printf("%-29s | %6.2f->%6.2f (%+6.2f) | %2d/%2d(ov=%2d)->%2d/%2d(ov=%2d) | %2d/%2d(p=%2d,x=%2d)->%2d/%2d(p=%2d,x=%2d)\n",
                    sc.label,
                    b_mib, a_mib, d_mib,
                    b.swiglu_mmid_fused, b.swiglu_mmid_total, b.swiglu_mmid_ov_gate_up,
                    a.swiglu_mmid_fused, a.swiglu_mmid_total, a.swiglu_mmid_ov_gate_up,
                    b.hc_post_rms_mul_fused, b.hc_post_total, b.hc_post_res_partial_ov, b.hc_post_x_ov,
                    a.hc_post_rms_mul_fused, a.hc_post_total, a.hc_post_res_partial_ov, a.hc_post_x_ov);

        if (!a.live_range_ok) {
            std::printf("  FAIL %s: unfused live-range aliasing detected!\n", sc.label);
            failures++;
        }
        if (a.swiglu_mmid_fused != a.swiglu_mmid_total ||
            a.swiglu_mmid_hmx_fused != a.swiglu_mmid_hmx_total ||
            a.swiglu_mmid_ov_gate_up != 0) {
            std::printf("  FAIL %s: SWIGLU+MMID fusion incomplete (%d/%d, ov=%d)\n",
                        sc.label, a.swiglu_mmid_fused, a.swiglu_mmid_total, a.swiglu_mmid_ov_gate_up);
            failures++;
        }
        if (a.hc_post_rms_fused != a.hc_post_total ||
            a.hc_post_rms_mul_fused != a.hc_post_total ||
            a.hc_post_res_partial_ov != 0 ||
            a.hc_post_x_ov != 0) {
            std::printf("  FAIL %s: DSV4_HC_POST+RMS_NORM+MUL fusion incomplete (%d/%d, part=%d, x_ov=%d)\n",
                        sc.label, a.hc_post_rms_mul_fused, a.hc_post_total, a.hc_post_res_partial_ov, a.hc_post_x_ov);
            failures++;
        }
    }

    std::printf("\nSafety edge cases:\n");
    failures += test_safety_edge_cases();

    if (failures > 0) {
        std::printf("\nFAILED (%d check(s))\n", failures);
        return 1;
    }
    std::printf("\nALL SCENARIOS 100%% FUSED & ALL SAFETY CHECKS PASSED!\n");
    return 0;
}
