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
#include "htp/lightning-indexer-ops.h"
#include "htp/matmul-ops.h"
#include "htp/ssm-conv.h"
#include "htp/top-k-mask-ops.h"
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
uint64_t opt_opfusion                   = 1;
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

    int concat_ssm_conv_total           = 0;
    int concat_ssm_conv_fused           = 0;
    int concat_ssm_conv_silu_fused      = 0;
    int concat_ssm_conv_x_partial_ov    = 0;
    int concat_ssm_conv_state_ov        = 0;
    int concat_ssm_conv_x_exact_inplace = 0;
    int concat_ssm_conv_x_disjoint      = 0;

    int conv_snap_total                 = 0;
    int conv_snap_fused                 = 0;

    size_t gallocr_bytes          = 0;
    bool   live_range_ok          = true;
};

static fusion_stats run_qwen4_scenario(
        int64_t  n_tokens,
        int      n_layers,
        moe_mode mode,
        bool     final_layer_out_ids,
        bool     with_qsa_hole,
        bool     with_dflash2,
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
    ggml_tensor * w_conv_st   = mk_w(GGML_TYPE_F32,  3 * conv_dim, 6 * 16); // recurrent conv_states_all ring + rollback slots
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
    ggml_tensor * inp_rs_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(inp_rs_idx);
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
        // DFlash2 extract layers [20, 24, 28, 32, 36]: hc_stream_mean(res_hc) kept live as extra graph outputs
        if (with_dflash2 && (il == 20 || il == 24 || il == 28 || il == 32 || il == 36)) {
            ggml_tensor * acc = ggml_view_2d(ctx, res_hc, n_embd, n_tokens, res_hc->nb[2], 0);
            for (int64_t s = 1; s < hc; ++s) {
                acc = ggml_add(ctx, acc, ggml_view_2d(ctx, res_hc, n_embd, n_tokens, res_hc->nb[2], (size_t) s * res_hc->nb[1]));
            }
            ggml_tensor * layer_inp = ggml_scale(ctx, acc, 1.0f / (float) hc);
            ggml_format_name(layer_inp, "layer_inp-%d", il);
            ggml_set_output(layer_inp);
            ggml_build_forward_expand(gf, layer_inp);
        }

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
            ggml_tensor * st_rows = ggml_get_rows(ctx, w_conv_st, inp_rs_idx);
            ggml_tensor * state   = ggml_reshape_3d(ctx, st_rows, 3, conv_dim, 1);
            ggml_format_name(state, "conv_state_at-%d", il);

            ggml_tensor * qkv_raw   = ggml_mul_mat(ctx, w_wqkv, cur);
            ggml_tensor * qkv_mixed = ggml_reshape_3d(ctx, qkv_raw, conv_dim, n_tokens, 1);
            ggml_format_name(qkv_mixed, "linear_attn_qkv_mixed-%d", il);
            ggml_tensor * z   = ggml_mul_mat(ctx, w_z, cur);
            ggml_tensor * ba  = ggml_mul_mat(ctx, w_ba, cur);
            ggml_build_forward_expand(gf, qkv_mixed);
            ggml_build_forward_expand(gf, z);
            ggml_build_forward_expand(gf, ba);

            std::vector<ggml_tensor *> deferred_cpys;
            if (n_tokens >= 16) {
                // Mirror qwen4exp.cpp:1601-1622 prefill fast path: stage x_tail BEFORE CONCAT/SSM_CONV
                ggml_tensor * x_tail = ggml_view_3d(ctx, qkv_mixed, conv_dim, 3, 1,
                                                    qkv_mixed->nb[1], qkv_mixed->nb[2],
                                                    (size_t) (n_tokens - 3) * qkv_mixed->nb[1]);
                ggml_tensor * tail_cont = ggml_cont(ctx, ggml_transpose(ctx, x_tail));
                ggml_build_forward_expand(gf, tail_cont);
                ggml_tensor * dst_st = ggml_view_2d(ctx, w_conv_st, 3 * conv_dim, 1, w_conv_st->nb[1], 0);
                deferred_cpys.push_back(ggml_cpy(ctx, tail_cont, dst_st));
            }

            ggml_tensor * qkv_t = ggml_transpose(ctx, qkv_mixed);
            ggml_tensor * conv_in = ggml_concat(ctx, state, qkv_t, 0);
            if (n_tokens >= 2 && n_tokens <= 15) {
                // Mirror qwen4exp.cpp:1623-1646 verify defer_snaps rollback path (T <= 15)
                const size_t row_size = ggml_row_size(w_conv_st->type, 3 * conv_dim);
                for (int64_t s_slot = 0; s_slot < n_tokens; ++s_slot) {
                    const int64_t s_idx = n_tokens - s_slot;
                    ggml_tensor * tail = ggml_view_3d(ctx, conv_in, 3, conv_dim, 1,
                                                      conv_in->nb[1], conv_in->nb[2],
                                                      ggml_row_size(conv_in->type, s_idx));
                    const size_t row = (size_t) s_slot * 6u * row_size;
                    ggml_tensor * dst_st = ggml_view_2d(ctx, w_conv_st, 3 * conv_dim, 1, w_conv_st->nb[1], row);
                    ggml_tensor * src_st = ggml_cont(ctx, tail);
                    deferred_cpys.push_back(ggml_cpy(ctx, src_st, dst_st));
                }
            }
            ggml_tensor * conv_proper = ggml_ssm_conv(ctx, conv_in, w_conv1d);
            ggml_format_name(conv_proper, "conv_output_raw-%d", il);
            ggml_tensor * conv_out = ggml_silu_inplace(ctx, conv_proper);
            ggml_format_name(conv_out, "conv_output_silu-%d", il);
            if (!deferred_cpys.empty()) {
                ggml_build_forward_expand(gf, conv_out);
                for (ggml_tensor * cpy : deferred_cpys) {
                    ggml_build_forward_expand(gf, cpy);
                }
            }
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

        const bool is_concat_ssm_conv_cand =
            !batch.empty() &&
            batch.back().opcode == HTP_OP_CONCAT &&
            op.opcode == HTP_OP_SSM_CONV &&
            op.kparams<htp_ssm_conv_kernel_params>()->n_t >= 16;
        const bool is_conv_snap_start =
            !batch.empty() &&
            batch.back().opcode == HTP_OP_CONCAT &&
            op.opcode == HTP_OP_SSM_CONV &&
            op.kparams<htp_ssm_conv_kernel_params>()->n_t >= 2 &&
            op.kparams<htp_ssm_conv_kernel_params>()->n_t <= 15;
        if (is_conv_snap_start) {
            st.conv_snap_total++;
        }
        if (is_concat_ssm_conv_cand) {
            st.concat_ssm_conv_total++;
            const ggml_tensor * st_t = batch.back().inputs[0];
            const ggml_tensor * xt   = batch.back().inputs[1];
            const ggml_tensor * cdst = op.dst();
            const bool inplace_x = (cdst->data == xt->data) && (cdst->nb[1] == xt->nb[0]);
            if (inplace_x) {
                st.concat_ssm_conv_x_exact_inplace++;
            } else if (htp_tensors_overlap(cdst, xt)) {
                st.concat_ssm_conv_x_partial_ov++;
                if (verbose_misses) {
                    std::printf("  MISS CONCAT+SSM_CONV (%s): dst=%p x_trans=%p diff=%td\n",
                                n->name, cdst->data, xt->data,
                                (ptrdiff_t) ((uintptr_t) cdst->data - (uintptr_t) xt->data));
                }
            } else {
                st.concat_ssm_conv_x_disjoint++;
            }
            if (htp_tensors_overlap(cdst, st_t)) {
                st.concat_ssm_conv_state_ov++;
                if (verbose_misses) {
                    std::printf("  MISS CONCAT+SSM_CONV state_ov (%s): dst=%p state=%p\n",
                                n->name, cdst->data, st_t->data);
                }
            }
        }

        const bool is_direct_ssm_silu_cand =
            !batch.empty() &&
            batch.back().opcode == HTP_OP_SSM_CONV &&
            batch.back().kparams<htp_ssm_conv_kernel_params>()->direct == 1 &&
            op.opcode == HTP_OP_UNARY_SILU;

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
        if (is_concat_ssm_conv_cand && fused) {
            st.concat_ssm_conv_fused++;
        }
        if (is_direct_ssm_silu_cand && fused) {
            st.concat_ssm_conv_silu_fused++;
        }

        if (!fused) {
            batch.push_back(std::move(op));
            if (batch.size() >= 6 && batch.back().opcode == HTP_OP_CPY) {
                std::vector<uint32_t> op_flags(batch.size(), 0);
                unsigned int n_ops = (unsigned int) batch.size();
                if (htp_fusion_try_fuse_conv_snap(&sess, batch.data(), n_ops, op_flags.data())) {
                    batch.resize(n_ops);
                    st.conv_snap_fused++;
                }
            }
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

    // 5. CONCAT + SSM_CONV + SILU partial-overlap stress test & safety edge cases:
    //    5a. Direct partial-overlap stress: allocate an 8 MiB `hole` right before `qkv_mixed` (32 MiB)
    //        and free `hole` before `CONCAT`. With GGML_GALLOCR_FUSION_SSM_CONV=0, freeing `qkv_mixed`
    //        at `CONCAT` coalesces with `hole` so `conv_out` lands at `x_trans - 8 MiB` (partial overlap ->
    //        CONCAT+SSM_CONV+SILU REJECTED!). With GGML_GALLOCR_FUSION_SSM_CONV=1, `conv_out` reuses
    //        `x_trans` at exact offset 0 (`inplace_x=1`), unlocking fusion with +0.00 MiB delta!
    {
        auto run_ssm_stress = [&](const char * env_ssm, bool & out_fused, bool & out_inplace, bool & out_part_ov, size_t & out_bytes) {
            setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
            setenv("GGML_GALLOCR_FUSION_SSM_CONV", env_ssm, 1);
            const int64_t C = 8192, T = 1024, n_embd = 2048;
            ggml_init_params ip { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            auto mk = [&](ggml_type tp, int64_t a, int64_t b) {
                ggml_tensor * t = ggml_new_tensor_2d(ctx, tp, a, b);
                wa.assign_weight(t, ggml_is_quantized(tp));
                return t;
            };
            ggml_tensor * w_hole   = mk(GGML_TYPE_Q4_0, n_embd, 2048); // 8 MiB at T=1024
            ggml_tensor * w_qkv    = mk(GGML_TYPE_Q4_0, n_embd, C);    // 32 MiB at T=1024
            ggml_tensor * w_conv1d = mk(GGML_TYPE_F32,  4, C);
            ggml_tensor * w_st_all = mk(GGML_TYPE_F32,  3 * C, 6);

            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T); ggml_set_input(x);
            ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);         ggml_set_input(idx);

            ggml_tensor * hole     = ggml_mul_mat(ctx, w_hole, x); // 8 MiB sits right before qkv
            ggml_tensor * qkv_raw  = ggml_mul_mat(ctx, w_qkv,  x); // 32 MiB immediately after hole
            ggml_tensor * qkv      = ggml_reshape_3d(ctx, qkv_raw, C, T, 1);
            ggml_build_forward_expand(gf, hole);
            ggml_build_forward_expand(gf, qkv);

            // Free `hole` before CONCAT while keeping a tiny summary output alive
            ggml_tensor * hole_s = ggml_sum_rows(ctx, hole);
            ggml_set_output(hole_s);
            ggml_build_forward_expand(gf, hole_s);

            // Stage x_tail BEFORE CONCAT/SSM_CONV (exact qwen4exp.cpp prefill order)
            ggml_tensor * x_tail = ggml_view_3d(ctx, qkv, C, 3, 1, qkv->nb[1], qkv->nb[2], (size_t) (T - 3) * qkv->nb[1]);
            ggml_tensor * tail_c = ggml_cont(ctx, ggml_transpose(ctx, x_tail));
            ggml_build_forward_expand(gf, tail_c);

            ggml_tensor * st_rows = ggml_get_rows(ctx, w_st_all, idx);
            ggml_tensor * state   = ggml_reshape_3d(ctx, st_rows, 3, C, 1);
            ggml_tensor * x_trans = ggml_transpose(ctx, qkv);
            ggml_tensor * conv_in = ggml_concat(ctx, state, x_trans, 0);
            ggml_tensor * conv_p  = ggml_ssm_conv(ctx, conv_in, w_conv1d);
            ggml_tensor * conv_o  = ggml_silu_inplace(ctx, conv_p);
            ggml_tensor * conv_s  = ggml_sum_rows(ctx, conv_o);
            ggml_set_output(conv_s);
            ggml_build_forward_expand(gf, conv_s);

            ggml_tensor * st_dst = ggml_view_2d(ctx, w_st_all, 3 * C, 1, w_st_all->nb[1], 0);
            ggml_tensor * cpy    = ggml_cpy(ctx, tail_c, st_dst);
            ggml_set_output(cpy);
            ggml_build_forward_expand(gf, cpy);

            ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
            GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
            out_bytes = ggml_gallocr_get_buffer_size(galloc, 0);
            GGML_ASSERT(verify_unfused_live_ranges(gf));
            GGML_ASSERT(!htp_tensors_overlap(tail_c, conv_o));
            GGML_ASSERT(!htp_tensors_overlap(tail_c, qkv_raw));

            out_inplace = (conv_p->data == x_trans->data) && (conv_p->nb[1] == x_trans->nb[0]);
            out_part_ov = !out_inplace && htp_tensors_overlap(conv_p, x_trans);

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
                const bool f = !batch.empty() && htp_fusion_try_fuse(&sess, batch.back(), op);
                if (!f) batch.push_back(std::move(op));
                if (!batch.empty() && batch.back().opcode == HTP_OP_SSM_CONV &&
                    batch.back().kparams<htp_ssm_conv_kernel_params>()->direct == 1 &&
                    batch.back().kparams<htp_ssm_conv_kernel_params>()->silu == 1) {
                    out_fused = true;
                }
            }
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
        };

        bool b_f = false, b_in = false, b_po = false, a_f = false, a_in = false, a_po = false;
        size_t b_b = 0, a_b = 0;
        run_ssm_stress("0", b_f, b_in, b_po, b_b);
        run_ssm_stress("1", a_f, a_in, a_po, a_b);
        std::printf("  ssm_conv stress            | SSM=0: po=%d in=%d fused=%d (%.2f MiB) -> SSM=1: po=%d in=%d fused=%d (%.2f MiB)\n",
                    (int) b_po, (int) b_in, (int) b_f, b_b / (1024.0 * 1024.0),
                    (int) a_po, (int) a_in, (int) a_f, a_b / (1024.0 * 1024.0));
        check(b_po && !b_f, "baseline SSM=0 reproduces x_trans partial-overlap miss on CONCAT+SSM_CONV+SILU");
        check(a_in && !a_po && a_f, "SSM=1 unlocks exact inplace_x CONCAT+SSM_CONV+SILU [direct] fusion");
        check(a_b <= b_b, "SSM=1 adds +0.00 MiB (zero peak compute RAM increase)");
        unsetenv("GGML_GALLOCR_FUSION_SSM_CONV");
    }

    //    5b. Multi-consumer x_trans / qkv_mixed (extra consumer reads qkv AFTER SSM_CONV):
    //        SSM_CONV must NOT overwrite qkv_mixed (and still fuses in disjoint mode!).
    {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        const int64_t C = 256, T = 32, n_embd = 64;
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        weight_arena wa;
        ggml_tensor * w_qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, C); wa.assign_weight(w_qkv, true);
        ggml_tensor * w_k   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  4, C);      wa.assign_weight(w_k, false);
        ggml_tensor * w_st  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  3 * C, 2); wa.assign_weight(w_st, false);
        ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_embd, T); ggml_set_input(x);
        ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  1);         ggml_set_input(idx);

        ggml_tensor * qkv_raw = ggml_mul_mat(ctx, w_qkv, x);
        ggml_tensor * qkv     = ggml_reshape_3d(ctx, qkv_raw, C, T, 1);
        ggml_tensor * st      = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w_st, idx), 3, C, 1);
        ggml_tensor * conv_in = ggml_concat(ctx, st, ggml_transpose(ctx, qkv), 0);
        ggml_tensor * conv_p  = ggml_ssm_conv(ctx, conv_in, w_k);
        ggml_tensor * conv_o  = ggml_silu_inplace(ctx, conv_p);
        // Second consumer reading qkv_raw AFTER SSM_CONV!
        ggml_tensor * out     = ggml_add(ctx, conv_o, qkv_raw);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
        GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
        check(!htp_tensors_overlap(conv_p, qkv_raw), "multi-consumer qkv_mixed is NOT overwritten by SSM_CONV");
        check(!htp_tensors_overlap(conv_p, st), "multi-consumer qkv_mixed: SSM_CONV also avoids overlapping state");
        check(verify_unfused_live_ranges(gf), "multi-consumer qkv_mixed live-range check");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    //    5c. GGML_TENSOR_FLAG_OUTPUT on qkv_mixed: SSM_CONV must NOT overwrite qkv_mixed
    {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        const int64_t C = 256, T = 32, n_embd = 64;
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        weight_arena wa;
        ggml_tensor * w_qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, C); wa.assign_weight(w_qkv, true);
        ggml_tensor * w_k   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  4, C);      wa.assign_weight(w_k, false);
        ggml_tensor * w_st  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  3 * C, 2); wa.assign_weight(w_st, false);
        ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_embd, T); ggml_set_input(x);
        ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  1);         ggml_set_input(idx);

        ggml_tensor * qkv_raw = ggml_mul_mat(ctx, w_qkv, x);
        ggml_set_output(qkv_raw);
        ggml_tensor * qkv     = ggml_reshape_3d(ctx, qkv_raw, C, T, 1);
        ggml_tensor * st      = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w_st, idx), 3, C, 1);
        ggml_tensor * conv_in = ggml_concat(ctx, st, ggml_transpose(ctx, qkv), 0);
        ggml_tensor * conv_p  = ggml_ssm_conv(ctx, conv_in, w_k);
        ggml_set_output(conv_p);
        ggml_build_forward_expand(gf, conv_p);

        ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
        GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
        check(!htp_tensors_overlap(conv_p, qkv_raw), "GGML_TENSOR_FLAG_OUTPUT qkv_mixed is NOT overwritten by SSM_CONV");
        check(verify_unfused_live_ranges(gf), "output qkv_mixed live-range check");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    //    5d. Non-contiguous x_trans (strided slice of wider qkvz tensor, nb[0] > C*4 and/or view_offs > 0)
    {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        const int64_t C = 256, Z = 128, T = 32, n_embd = 64;
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        weight_arena wa;
        ggml_tensor * w_qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, C + Z); wa.assign_weight(w_qkvz, true);
        ggml_tensor * w_k    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  4, C);          wa.assign_weight(w_k, false);
        ggml_tensor * w_st   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  3 * C, 2);      wa.assign_weight(w_st, false);
        ggml_tensor * x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_embd, T);     ggml_set_input(x);
        ggml_tensor * idx    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  1);             ggml_set_input(idx);

        ggml_tensor * qkvz    = ggml_mul_mat(ctx, w_qkvz, x);
        ggml_tensor * qkv_v   = ggml_view_3d(ctx, qkvz, C, T, 1, qkvz->nb[1], qkvz->nb[1] * T, (size_t) Z * sizeof(float));
        ggml_tensor * st      = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w_st, idx), 3, C, 1);
        ggml_tensor * conv_in = ggml_concat(ctx, st, ggml_transpose(ctx, qkv_v), 0);
        ggml_tensor * conv_p  = ggml_ssm_conv(ctx, conv_in, w_k);
        ggml_set_output(conv_p);
        ggml_build_forward_expand(gf, conv_p);

        ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
        GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
        check(verify_unfused_live_ranges(gf), "non-contiguous strided x_trans live-range check");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    //    5e. Multi-buffer safety: qkv_mixed on CPU (buf 1), CONCAT+SSM_CONV on HTP0 (buf 0)
    {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        const int64_t C = 256, T = 32, n_embd = 64;
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        weight_arena wa;
        ggml_tensor * w_qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, C); wa.assign_weight(w_qkv, true);
        ggml_tensor * w_k   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  4, C);      wa.assign_weight(w_k, false);
        ggml_tensor * w_st  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  3 * C, 2); wa.assign_weight(w_st, false);
        ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_embd, T); ggml_set_input(x);
        ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  1);         ggml_set_input(idx);

        ggml_tensor * qkv_raw = ggml_mul_mat(ctx, w_qkv, x);
        ggml_tensor * qkv     = ggml_reshape_3d(ctx, qkv_raw, C, T, 1);
        ggml_tensor * st      = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w_st, idx), 3, C, 1);
        ggml_tensor * conv_in = ggml_concat(ctx, st, ggml_transpose(ctx, qkv), 0);
        ggml_tensor * conv_p  = ggml_ssm_conv(ctx, conv_in, w_k);
        ggml_set_output(conv_p);
        ggml_build_forward_expand(gf, conv_p);

        ggml_backend_buffer_type_t bufts[2] = { &g_mock_buft_htp, &g_mock_buft_cpu };
        std::vector<int> node_bufs(gf->n_nodes, 0);
        std::vector<int> leaf_bufs(gf->n_leafs, 0);
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i] == qkv_raw) node_bufs[i] = 1;
        }
        ggml_gallocr_t galloc = ggml_gallocr_new_n(bufts, 2);
        GGML_ASSERT(ggml_gallocr_reserve_n(galloc, gf, node_bufs.data(), leaf_bufs.data()));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
        check(qkv_raw->buffer != conv_p->buffer, "multi-buffer: SSM_CONV on HTP0 does NOT reuse qkv_mixed on CPU");
        check(!htp_tensors_overlap(conv_p, qkv_raw), "multi-buffer: disjoint addresses across buffers for SSM_CONV");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

    //    5f. q4rsdump non-deferred snapshot mode (T=6, CONT+CPY expanded BEFORE SSM_CONV):
    //        prev non-empty node before SSM_CONV is CPY (not CONCAT), so allocator skips reuse cleanly.
    {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        const int64_t C = 256, T = 6, n_embd = 64;
        ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        weight_arena wa;
        ggml_tensor * w_qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_embd, C); wa.assign_weight(w_qkv, true);
        ggml_tensor * w_k   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  4, C);      wa.assign_weight(w_k, false);
        ggml_tensor * w_st  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  3 * C, 6 * 16); wa.assign_weight(w_st, false);
        ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_embd, T); ggml_set_input(x);
        ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  1);         ggml_set_input(idx);

        ggml_tensor * qkv_raw = ggml_mul_mat(ctx, w_qkv, x);
        ggml_tensor * qkv     = ggml_reshape_3d(ctx, qkv_raw, C, T, 1);
        ggml_tensor * st      = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w_st, idx), 3, C, 1);
        ggml_tensor * conv_in = ggml_concat(ctx, st, ggml_transpose(ctx, qkv), 0);
        const size_t row_size = ggml_row_size(w_st->type, 3 * C);
        for (int64_t s = 0; s < T; ++s) {
            ggml_tensor * tail = ggml_view_3d(ctx, conv_in, 3, C, 1, conv_in->nb[1], conv_in->nb[2],
                                              ggml_row_size(conv_in->type, T - s));
            ggml_tensor * dst_st = ggml_view_2d(ctx, w_st, 3 * C, 1, w_st->nb[1], (size_t) s * 6u * row_size);
            ggml_tensor * cpy = ggml_cpy(ctx, ggml_cont(ctx, tail), dst_st);
            ggml_set_output(cpy);
            ggml_build_forward_expand(gf, cpy);
        }
        ggml_tensor * conv_o = ggml_silu_inplace(ctx, ggml_ssm_conv(ctx, conv_in, w_k));
        ggml_set_output(conv_o);
        ggml_build_forward_expand(gf, conv_o);

        ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
        GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
        check(verify_unfused_live_ranges(gf), "q4rsdump non-deferred snapshot mode live-range check");
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }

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
        bool         dflash2;
    };

    const scenario cases[] = {
        { "decode  T=1    separate",      1,    moe_mode::SEPARATE,              false, false, false },
        { "verify  T=2    sep+dflash2",   2,    moe_mode::SEPARATE,              false, false, true  },
        { "verify  T=3    sep+dflash2",   3,    moe_mode::SEPARATE,              false, false, true  },
        { "verify  T=6    sep+dflash2",   6,    moe_mode::SEPARATE,              false, false, true  },
        { "verify  T=7    separate",      7,    moe_mode::SEPARATE,              false, false, false },
        { "prefill T=512  separate",      512,  moe_mode::SEPARATE,              false, false, false },
        { "prefill T=512  sep+qsa_hole",  512,  moe_mode::SEPARATE,              false, true,  false },
        { "prefill T=512  sep+dflash2",   512,  moe_mode::SEPARATE,              false, false, true  },
        { "prefill T=512  split_ov",      512,  moe_mode::PREFILL_SPLIT_OVERLAP, false, false, false },
        { "prefill T=512  split_ov+hole", 512,  moe_mode::PREFILL_SPLIT_OVERLAP, false, true,  false },
        { "prefill T=512  split_ov+out",  512,  moe_mode::PREFILL_SPLIT_OVERLAP, true,  false, false },
        { "prefill T=512  merged_gu",     512,  moe_mode::MERGED_GATE_UP,        false, false, false },
        { "prefill T=512  silu_mul+hole", 512,  moe_mode::SILU_MUL,              false, true,  false },
        { "prefill T=1024 separate",      1024, moe_mode::SEPARATE,              false, false, false },
        { "prefill T=1024 sep+dflash2",   1024, moe_mode::SEPARATE,              false, false, true  },
        { "prefill T=1024 split_ov+hole", 1024, moe_mode::PREFILL_SPLIT_OVERLAP, false, true,  false },
        { "prefill T=1024 split+df2+hl",  1024, moe_mode::PREFILL_SPLIT_OVERLAP, false, true,  true  },
    };

    // First verify default mode (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=0):
    // Compare isolated SSM_CONV A/B (GGML_GALLOCR_FUSION_SSM_CONV=0 vs =1 under LAYOUT=1):
    //   - Proves exact +0.00 MiB delta on top of existing LAYOUT=1 across ALL scenarios (prefill + verify + dflash2)
    //   - Proves CONCAT+SSM_CONV+SILU [direct] reaches 30/30 (100%) on all prefill scenarios (including dflash2)
    //   - Proves CONCAT+SSM_CONV+SILU+SNAP [direct_snap] reaches 30/30 (100%) on all verify scenarios (T=2,3,6,7)
    unsetenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX");
    std::printf("=== Default mode (isolated SSM_CONV=0 -> SSM_CONV=1 under LAYOUT=1, HMX=0) ===\n");
    for (const auto & sc : cases) {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "0", 1);
        unsetenv("GGML_GALLOCR_FUSION_SSM_CONV");
        fusion_stats l0 = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, sc.dflash2, false);

        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        setenv("GGML_GALLOCR_FUSION_SSM_CONV", "0", 1);
        fusion_stats b = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, sc.dflash2, false);

        setenv("GGML_GALLOCR_FUSION_SSM_CONV", "1", 1);
        fusion_stats a = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, sc.dflash2, verbose);

        const int expected_fused = a.swiglu_mmid_total - a.swiglu_mmid_hmx_total;
        if (sc.nt >= 16) {
            std::printf("  %-29s | buf %6.2f->%6.2f (%+6.2f MiB) | CONCAT+SSM_CONV+SILU %2d/%2d(po=%2d,st=%2d)->%2d/%2d(in=%2d,po=%2d,st=%2d)\n",
                        sc.label,
                        b.gallocr_bytes / (1024.0 * 1024.0),
                        a.gallocr_bytes / (1024.0 * 1024.0),
                        ((double) a.gallocr_bytes - (double) b.gallocr_bytes) / (1024.0 * 1024.0),
                        b.concat_ssm_conv_silu_fused, b.concat_ssm_conv_total, b.concat_ssm_conv_x_partial_ov, b.concat_ssm_conv_state_ov,
                        a.concat_ssm_conv_silu_fused, a.concat_ssm_conv_total, a.concat_ssm_conv_x_exact_inplace,
                        a.concat_ssm_conv_x_partial_ov, a.concat_ssm_conv_state_ov);
        } else if (sc.nt >= 2) {
            std::printf("  %-29s | buf %6.2f->%6.2f (%+6.2f MiB) | CONV_SNAP [direct=2] %2d/%2d -> %2d/%2d\n",
                        sc.label,
                        b.gallocr_bytes / (1024.0 * 1024.0),
                        a.gallocr_bytes / (1024.0 * 1024.0),
                        ((double) a.gallocr_bytes - (double) b.gallocr_bytes) / (1024.0 * 1024.0),
                        b.conv_snap_fused, b.conv_snap_total,
                        a.conv_snap_fused, a.conv_snap_total);
        }
        const bool non_dflash2_ram_ok = sc.dflash2 || sc.nt <= 32 || (a.gallocr_bytes <= l0.gallocr_bytes);
        if (!a.live_range_ok || a.swiglu_mmid_fused != expected_fused || a.swiglu_mmid_hmx_fused != 0 ||
            a.hc_post_rms_mul_fused != a.hc_post_total || a.hc_post_res_partial_ov != 0 || a.hc_post_x_ov != 0 ||
            a.concat_ssm_conv_fused != a.concat_ssm_conv_total ||
            a.concat_ssm_conv_silu_fused != a.concat_ssm_conv_total ||
            a.concat_ssm_conv_x_partial_ov != 0 || a.concat_ssm_conv_state_ov != 0 ||
            a.conv_snap_fused != a.conv_snap_total ||
            a.gallocr_bytes > b.gallocr_bytes || !non_dflash2_ram_ok) {
            std::printf("  FAIL default %s: swiglu=%d/%d (exp %d) hc=%d/%d ssm=%d/%d(po=%d,st=%d) snap=%d/%d bytes=%zu->%zu (l0=%zu)\n",
                        sc.label, a.swiglu_mmid_fused, a.swiglu_mmid_total, expected_fused,
                        a.hc_post_rms_mul_fused, a.hc_post_total,
                        a.concat_ssm_conv_silu_fused, a.concat_ssm_conv_total,
                        a.concat_ssm_conv_x_partial_ov, a.concat_ssm_conv_state_ov,
                        a.conv_snap_fused, a.conv_snap_total,
                        b.gallocr_bytes, a.gallocr_bytes, l0.gallocr_bytes);
            failures++;
        }
    }
    unsetenv("GGML_GALLOCR_FUSION_SSM_CONV");
    std::printf("  default mode checks complete (failures=%d)\n\n", failures);

    // Next verify opt-in HMX mode (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1):
    setenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX", "1", 1);
    std::printf("=== Opt-in HMX mode (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1) ===\n");
    std::printf("%-29s | %-23s | %-24s | %-27s | %-22s\n",
                "Scenario", "gallocr buf (B -> A, d)", "SWIGLU+MMID HMX (B -> A)", "HC_POST+RMS+MUL (B -> A)", "SSM_CONV+SILU (B -> A)");
    std::printf("------------------------------+-------------------------+--------------------------+-----------------------------+-----------------------\n");

    for (const auto & sc : cases) {
        setenv("GGML_GALLOCR_FUSION_LAYOUT", "0", 1);
        fusion_stats b = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, sc.dflash2, false);

        setenv("GGML_GALLOCR_FUSION_LAYOUT", "1", 1);
        fusion_stats a = run_qwen4_scenario(sc.nt, 40, sc.mode, sc.out_ids, sc.qsa_hole, sc.dflash2, verbose);

        const double b_mib = (double) b.gallocr_bytes / (1024.0 * 1024.0);
        const double a_mib = (double) a.gallocr_bytes / (1024.0 * 1024.0);
        const double d_mib = a_mib - b_mib;

        std::printf("%-29s | %6.2f->%6.2f (%+6.2f) | %2d/%2d(ov=%2d)->%2d/%2d(ov=%2d) | %2d/%2d(p=%2d,x=%2d)->%2d/%2d(p=%2d,x=%2d) | %2d/%2d -> %2d/%2d (po=%d)\n",
                    sc.label,
                    b_mib, a_mib, d_mib,
                    b.swiglu_mmid_fused, b.swiglu_mmid_total, b.swiglu_mmid_ov_gate_up,
                    a.swiglu_mmid_fused, a.swiglu_mmid_total, a.swiglu_mmid_ov_gate_up,
                    b.hc_post_rms_mul_fused, b.hc_post_total, b.hc_post_res_partial_ov, b.hc_post_x_ov,
                    a.hc_post_rms_mul_fused, a.hc_post_total, a.hc_post_res_partial_ov, a.hc_post_x_ov,
                    b.concat_ssm_conv_silu_fused, b.concat_ssm_conv_total,
                    a.concat_ssm_conv_silu_fused, a.concat_ssm_conv_total, a.concat_ssm_conv_x_partial_ov);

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
        if (a.concat_ssm_conv_fused != a.concat_ssm_conv_total ||
            a.concat_ssm_conv_silu_fused != a.concat_ssm_conv_total ||
            a.concat_ssm_conv_x_partial_ov != 0 ||
            a.concat_ssm_conv_state_ov != 0) {
            std::printf("  FAIL %s: CONCAT+SSM_CONV+SILU fusion incomplete (%d/%d, part_x=%d, st_ov=%d)\n",
                        sc.label, a.concat_ssm_conv_silu_fused, a.concat_ssm_conv_total,
                        a.concat_ssm_conv_x_partial_ov, a.concat_ssm_conv_state_ov);
            failures++;
        }
    }

    std::printf("\nSafety edge cases:\n");
    failures += test_safety_edge_cases();

    // ViT affine LayerNorm & broadcast-bias MUL_MAT_ADD fusion contracts
    std::printf("\nViT fusion contracts (NORM+MUL[+ADD] & MUL_MAT_ADD):\n");
    {
        auto check_vit = [&](bool cond, const char * msg) {
            if (!cond) {
                std::printf("  FAIL vit-fusion: %s\n", msg);
                failures++;
            } else {
                std::printf("  ok   vit-fusion: %s\n", msg);
            }
        };

        auto run_fuse_graph = [](ggml_cgraph * gf, const ggml_hexagon_session & sess, std::vector<htp_opnode> & out_ops) {
            out_ops.clear();
            ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
            GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
            htp_fusion_tag_graph(gf);

            for (int i = 0; i < gf->n_nodes; ++i) {
                ggml_tensor * n = gf->nodes[i];
                if (ggml_is_empty(n) || ggml_op_is_empty(n->op)) {
                    continue;
                }
                const htp_op_code opcode = htp_op_remap(n);
                if (opcode == HTP_OP_INVALID) {
                    continue;
                }
                htp_opnode op(opcode, n);
                if (!htp_kparams_solve(&sess, op)) {
                    continue;
                }
                if (!out_ops.empty() && htp_fusion_try_fuse(&sess, out_ops.back(), op)) {
                    continue;
                }
                out_ops.push_back(std::move(op));
            }
            ggml_gallocr_free(galloc);
        };

        ggml_hexagon_session sess;
        sess.vtcm_size = 8u * 1024u * 1024u;
        sess.n_hvx     = 8;
        sess.n_hmx     = 1;

        // 1. Positive: NORM -> MUL(1d F32) -> ADD(1d F32) fuses to 1 op (HTP_NORM_VARIANT_MUL_ADD)
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(x);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(w);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(b);
            ggml_tensor * n = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * m = ggml_mul(ctx, n, w);
            ggml_tensor * a = ggml_add(ctx, m, b);
            ggml_set_output(a);
            ggml_build_forward_expand(gf, a);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 1 && ops[0].opcode == HTP_OP_NORM && ops[0].params[15] == HTP_NORM_VARIANT_MUL_ADD,
                      "NORM + MUL(1d) + ADD(1d) fuses to HTP_NORM_VARIANT_MUL_ADD");
            ggml_free(ctx);
        }

        // 2. Positive: NORM -> MUL(1d F32) alone fuses to HTP_NORM_VARIANT_MUL
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(x);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(w);
            ggml_tensor * n = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * m = ggml_mul(ctx, n, w);
            ggml_set_output(m);
            ggml_build_forward_expand(gf, m);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 1 && ops[0].opcode == HTP_OP_NORM && ops[0].params[15] == HTP_NORM_VARIANT_MUL,
                      "NORM + MUL(1d) fuses to HTP_NORM_VARIANT_MUL");
            ggml_free(ctx);
        }

        // 3. Reject intervening TRANSPOSE between NORM and MUL (direct fusion call + graph pass)
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64); ggml_set_input(x);
            ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);     ggml_set_input(w);
            ggml_tensor * n  = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * nt = ggml_transpose(ctx, n);
            ggml_tensor * m  = ggml_mul(ctx, nt, w);
            ggml_set_output(m);
            ggml_build_forward_expand(gf, m);

            ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
            GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
            htp_fusion_tag_graph(gf);

            htp_opnode op_n(HTP_OP_NORM, n);
            htp_opnode op_m(HTP_OP_MUL,  m);
            const bool fused = htp_fusion_try_fuse(&sess, op_n, op_m);
            check_vit(!fused && op_n.params[15] == HTP_NORM_VARIANT_NONE && op_n.fused.empty(),
                      "NORM -> TRANSPOSE -> MUL(1d) is REJECTED");
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
        }

        // 4. Reject intervening zero-offset VIEW between NORM and MUL
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(x);
            ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(w);
            ggml_tensor * n  = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * nv = ggml_view_2d(ctx, n, 1152, 64, n->nb[1], 0);
            ggml_tensor * m  = ggml_mul(ctx, nv, w);
            ggml_set_output(m);
            ggml_build_forward_expand(gf, m);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 2 && ops[0].params[15] == HTP_NORM_VARIANT_NONE,
                      "NORM -> VIEW -> MUL(1d) is REJECTED");
            ggml_free(ctx);
        }

        // 4b. Reject intervening zero-offset VIEW between NORM_MUL and ADD
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(x);
            ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(w);
            ggml_tensor * b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(b);
            ggml_tensor * n  = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * m  = ggml_mul(ctx, n, w);
            ggml_tensor * mv = ggml_view_2d(ctx, m, 1152, 64, m->nb[1], 0);
            ggml_tensor * a  = ggml_add(ctx, mv, b);
            ggml_set_output(a);
            ggml_build_forward_expand(gf, a);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 2 && ops[0].opcode == HTP_OP_NORM && ops[0].params[15] == HTP_NORM_VARIANT_MUL,
                      "NORM -> MUL(1d) -> VIEW -> ADD(1d) rejects ADD fusion");
            ggml_free(ctx);
        }

        // 5. Reject multi-use NORM output
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(x);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(w);
            ggml_tensor * n = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * m = ggml_mul(ctx, n, w);
            ggml_tensor * o = ggml_add(ctx, m, n); // second consumer of n
            ggml_set_output(o);
            ggml_build_forward_expand(gf, o);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() >= 2 && ops[0].opcode == HTP_OP_NORM && ops[0].params[15] == HTP_NORM_VARIANT_NONE,
                      "multi-use NORM output is REJECTED");
            ggml_free(ctx);
        }

        // 6. Reject non-1D weight and F16 weight
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(x);
            ggml_tensor * w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(w2);
            ggml_tensor * n  = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * m  = ggml_mul(ctx, n, w2);
            ggml_set_output(m);
            ggml_build_forward_expand(gf, m);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 2 && ops[0].params[15] == HTP_NORM_VARIANT_NONE,
                      "NORM + MUL(2D weight) is REJECTED");
            ggml_free(ctx);
        }
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(x);
            ggml_tensor * w16 = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1152);     ggml_set_input(w16);
            ggml_tensor * n   = ggml_norm(ctx, x, 1e-6f);
            ggml_tensor * m   = ggml_mul(ctx, n, w16);
            ggml_set_output(m);
            ggml_build_forward_expand(gf, m);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() >= 1 && ops[0].opcode == HTP_OP_NORM && ops[0].params[15] == HTP_NORM_VARIANT_NONE,
                      "NORM + MUL(F16 weight) is REJECTED");
            ggml_free(ctx);
        }

        // 7. MUL_MAT_ADD: ViT ffn_up 1D [4320,1,1,1] F32 bias accepted; [1,1,1,1] scalar & [144,1,1,1] sub-row rejected;
        //    2D [4320,3888] residual still obeys strict HMX efficiency guard.
        {
            auto test_mm_add = [&](int64_t b_ne0, int64_t b_ne1, bool expect_fused, const char * label) {
                ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                weight_arena wa;
                ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1152, 4320);
                wa.assign_weight(w, true);
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 3888); ggml_set_input(x);
                ggml_tensor * b = (b_ne1 == 1)
                    ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, b_ne0)
                    : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, b_ne0, b_ne1);
                ggml_set_input(b);
                ggml_tensor * mm  = ggml_mul_mat(ctx, w, x);
                ggml_tensor * out = ggml_add(ctx, mm, b);
                ggml_set_output(out);
                ggml_build_forward_expand(gf, out);

                std::vector<htp_opnode> ops;
                run_fuse_graph(gf, sess, ops);
                const bool got_fused = (ops.size() == 1 && ops[0].opcode == HTP_OP_MUL_MAT_ADD);
                check_vit(got_fused == expect_fused, label);
                ggml_free(ctx);
            };

            test_mm_add(4320, 1,    true,  "MUL_MAT_ADD accepts 1D [4320,1,1,1] F32 ViT ffn_up bias");
            test_mm_add(1,    1,    false, "MUL_MAT_ADD rejects [1,1,1,1] scalar broadcast");
            test_mm_add(144,  1,    false, "MUL_MAT_ADD rejects [144,1,1,1] sub-row broadcast");
            test_mm_add(4320, 3888, false, "MUL_MAT_ADD rejects 2D [4320,3888] residual when HMX efficiency shrinks");
        }

        // 8. MUL_MAT[+ADD] + GELU fusion contracts (HTP_MM_VARIANT_GELU)
        {
            // Positive: Q8_0 HMX MUL_MAT + ADD(1d bias) + GELU -> 1 op with HTP_MM_VARIANT_GELU
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1152, 4320);
            wa.assign_weight(w, true);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 128); ggml_set_input(x);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4320);      ggml_set_input(b);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            ggml_tensor * ad = ggml_add(ctx, mm, b);
            ggml_tensor * ge = ggml_gelu(ctx, ad);
            ggml_set_output(ge);
            ggml_build_forward_expand(gf, ge);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 1 && ops[0].opcode == HTP_OP_MUL_MAT_ADD &&
                      ops[0].params[15] == HTP_MM_VARIANT_GELU,
                      "MUL_MAT + ADD(1d) + GELU fuses to HTP_MM_VARIANT_GELU");
            ggml_free(ctx);
        }
        {
            // Positive (P1-1 regression test): 3D Q8_0 HMX MUL_MAT + 3D ADD + GELU must keep
            // outputs[0] 2D-collapsed to match the 2D-collapsed inputs[1] and inputs[2].
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 512, 512);
            wa.assign_weight(w, true);
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 16, 4); ggml_set_input(x);
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 16, 4); ggml_set_input(b);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            ggml_tensor * ad = ggml_add(ctx, mm, b);
            ggml_tensor * ge = ggml_gelu(ctx, ad);
            ggml_set_output(ge);
            ggml_build_forward_expand(gf, ge);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 1 && ops[0].opcode == HTP_OP_MUL_MAT_ADD &&
                      ops[0].params[15] == HTP_MM_VARIANT_GELU &&
                      ops[0].inputs.size() == 3 && ops[0].outputs.size() == 1 &&
                      ops[0].inputs[1]->ne[2] == 1 && ops[0].inputs[2]->ne[2] == 1 &&
                      ops[0].outputs[0]->ne[2] == 1 &&
                      ops[0].outputs[0]->ne[1] == ops[0].inputs[1]->ne[1] &&
                      ops[0].outputs[0]->ne[1] == 64,
                      "3D MUL_MAT + ADD(3D) + GELU preserves 2D-collapsed output matching inputs[1..2]");
            ggml_free(ctx);
        }
        {
            // Negative (P1-2 regression test): MUL_MAT + GELU feeding DSV4_HC_PRE must NOT fuse
            // DSV4_HC_PRE into MUL_MAT[GELU] (which would silently drop the fused GELU).
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 8192);
            wa.assign_weight(w, true);
            ggml_tensor * act  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);      ggml_set_input(act);
            ggml_tensor * hc_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 64);  ggml_set_input(hc_x);
            ggml_tensor * mm   = ggml_mul_mat(ctx, w, act);
            ggml_tensor * ge   = ggml_gelu(ctx, mm);
            ggml_tensor * g_3d = ggml_reshape_3d(ctx, ge, 2048, 4, 64);
            ggml_tensor * out  = ggml_dsv4_hc_pre(ctx, hc_x, g_3d, 0.25f, true);
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 2 &&
                      ops[0].opcode == HTP_OP_MUL_MAT && ops[0].params[15] == HTP_MM_VARIANT_GELU &&
                      ops[1].opcode == HTP_OP_DSV4_HC_PRE,
                      "MUL_MAT + GELU -> DSV4_HC_PRE is REJECTED (never drops fused GELU)");
            ggml_free(ctx);
        }
        {
            // Negative: multi-use MUL_MAT_ADD output must NOT fuse GELU
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 1152, 4320);
            wa.assign_weight(w, true);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 128); ggml_set_input(x);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4320);      ggml_set_input(b);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, x);
            ggml_tensor * ad = ggml_add(ctx, mm, b);
            ggml_tensor * ge = ggml_gelu(ctx, ad);
            ggml_tensor * o  = ggml_add(ctx, ge, ad); // second consumer of ad
            ggml_set_output(o);
            ggml_build_forward_expand(gf, o);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() >= 2 && ops[0].opcode == HTP_OP_MUL_MAT_ADD &&
                      ops[0].params[15] == HTP_MM_VARIANT_NONE,
                      "multi-use MUL_MAT_ADD + GELU is REJECTED");
            ggml_free(ctx);
        }

        // 9. Dual-output residual ADD + NORM + MUL(1d) + ADD(1d) fusion contracts
        {
            // Positive: residual ADD (multi-use!) + NORM + MUL(1d) + ADD(1d) -> 1 op with 2 outputs
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(a);
            ggml_tensor * b  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(b);
            ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(w);
            ggml_tensor * bi = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1152);     ggml_set_input(bi);
            ggml_tensor * s  = ggml_add(ctx, a, b);
            ggml_tensor * n  = ggml_norm(ctx, s, 1e-6f);
            ggml_tensor * m  = ggml_mul(ctx, n, w);
            ggml_tensor * ln = ggml_add(ctx, m, bi);
            ggml_tensor * out = ggml_add(ctx, s, ln); // s is preserved for residual skip!
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 2 && ops[0].opcode == HTP_OP_NORM &&
                      ops[0].params[15] == HTP_NORM_VARIANT_ADD_NORM_MUL_ADD &&
                      ops[0].outputs.size() == 2 && ops[0].outputs[0] == s && ops[0].outputs[1] == ln,
                      "residual ADD + NORM + MUL(1d) + ADD(1d) fuses to dual-output HTP_NORM_VARIANT_ADD_NORM_MUL_ADD");
            ggml_free(ctx);
        }
        {
            // Negative: intervening VIEW between ADD and NORM is REJECTED
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(a);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64); ggml_set_input(b);
            ggml_tensor * s = ggml_add(ctx, a, b);
            ggml_tensor * v = ggml_view_2d(ctx, s, 1152, 64, s->nb[1], 0);
            ggml_tensor * n = ggml_norm(ctx, v, 1e-6f);
            ggml_set_output(n);
            ggml_build_forward_expand(gf, n);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            check_vit(ops.size() == 2 && ops[0].opcode == HTP_OP_ADD && ops[1].opcode == HTP_OP_NORM,
                      "ADD -> VIEW -> NORM is REJECTED");
            ggml_free(ctx);
        }

        // 10. Vision ROPE + PERMUTE(0,2,1,3) + CPY(F16) fusion contracts
        {
            // Positive: ROPE([72,16,64]) -> PERMUTE(0,2,1,3) -> CPY(F16) fuses to HTP_ROPE_FUSE_PERMUTE_F16
            // (keep pos live across layers via an extra consumer, matching real ViT graph).
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            int sections[4] = { 18, 18, 18, 18 };
            ggml_tensor * q_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 72, 16, 64); ggml_set_input(q_in);
            ggml_tensor * k_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 72, 16, 64); ggml_set_input(k_in);
            ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64 * 4);     ggml_set_input(pos);
            ggml_set_output(pos);
            ggml_tensor * kr   = ggml_rope_multi(ctx, k_in, pos, nullptr, 36, sections, GGML_ROPE_TYPE_VISION,
                                                 32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * kp   = ggml_permute(ctx, kr, 0, 2, 1, 3);
            ggml_tensor * kf16 = ggml_cast(ctx, kp, GGML_TYPE_F16);
            ggml_tensor * qr   = ggml_rope_multi(ctx, q_in, pos, nullptr, 36, sections, GGML_ROPE_TYPE_VISION,
                                                 32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_set_output(kf16);
            ggml_set_output(qr);
            ggml_build_forward_expand(gf, kf16);
            ggml_build_forward_expand(gf, qr);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            const auto * rkp = (ops.size() == 2 && ops[0].opcode == HTP_OP_ROPE)
                ? ops[0].kparams<htp_rope_kernel_params>() : nullptr;
            check_vit(rkp != nullptr && (rkp->fuse_flags & HTP_ROPE_FUSE_PERMUTE_F16) != 0u &&
                      ops[0].outputs.size() == 1 && ops[0].outputs[0] == kf16,
                      "Vision ROPE + PERMUTE(0,2,1,3) + CPY(F16) fuses to HTP_ROPE_FUSE_PERMUTE_F16");
            ggml_free(ctx);
        }
        {
            // Negative safety: when gallocr reuses pos's buffer for kf16 (last consumer of pos),
            // overlap guard must REJECT fusion to avoid corrupting pos mid-kernel.
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            int sections[4] = { 18, 18, 18, 18 };
            ggml_tensor * k_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 72, 16, 64); ggml_set_input(k_in);
            ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64 * 4);     ggml_set_input(pos);
            ggml_tensor * kr   = ggml_rope_multi(ctx, k_in, pos, nullptr, 36, sections, GGML_ROPE_TYPE_VISION,
                                                 32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * kp   = ggml_permute(ctx, kr, 0, 2, 1, 3);
            ggml_tensor * kf16 = ggml_cast(ctx, kp, GGML_TYPE_F16);
            ggml_set_output(kf16);
            ggml_build_forward_expand(gf, kf16);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            const auto * rkp = (!ops.empty() && ops[0].opcode == HTP_OP_ROPE)
                ? ops[0].kparams<htp_rope_kernel_params>() : nullptr;
            check_vit(ops.size() == 2 && rkp != nullptr && (rkp->fuse_flags & HTP_ROPE_FUSE_PERMUTE_F16) == 0u,
                      "ROPE + PERMUTE + CPY(F16) overlapping pos buffer is REJECTED");
            ggml_free(ctx);
        }
        {
            // Negative: CPY(F32) (non-F16 destination) is REJECTED
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            int sections[4] = { 18, 18, 18, 18 };
            ggml_tensor * k_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 72, 16, 64); ggml_set_input(k_in);
            ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64 * 4);     ggml_set_input(pos);
            ggml_tensor * kr   = ggml_rope_multi(ctx, k_in, pos, nullptr, 36, sections, GGML_ROPE_TYPE_VISION,
                                                 32768, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * kp   = ggml_permute(ctx, kr, 0, 2, 1, 3);
            ggml_tensor * kf32 = ggml_cont(ctx, kp);
            ggml_set_output(kf32);
            ggml_build_forward_expand(gf, kf32);

            std::vector<htp_opnode> ops;
            run_fuse_graph(gf, sess, ops);
            const auto * rkp = (!ops.empty() && ops[0].opcode == HTP_OP_ROPE)
                ? ops[0].kparams<htp_rope_kernel_params>() : nullptr;
            check_vit(ops.size() == 2 && rkp != nullptr && (rkp->fuse_flags & HTP_ROPE_FUSE_PERMUTE_F16) == 0u,
                      "ROPE + PERMUTE(0,2,1,3) + CONT(F32) is REJECTED");
            ggml_free(ctx);
        }
    }

    // MiniCPM5 MoE router fusion contracts (SIGMOID + ADD(bias) + ARGSORT->VIEW + GET_ROWS + ROWNORM + SCALE)
    std::printf("\nMiniCPM5 MoE router fusion contracts:\n");
    {
        auto check_mcpm5 = [&](bool cond, const char * msg) {
            if (!cond) {
                std::printf("  FAIL minicpm5-router: %s\n", msg);
                failures++;
            } else {
                std::printf("  ok   minicpm5-router: %s\n", msg);
            }
        };

        auto run_router_fuse = [](ggml_cgraph * gf, const ggml_hexagon_session & sess, std::vector<htp_opnode> & out_ops) {
            out_ops.clear();
            std::vector<uint32_t> out_flags;
            ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
            GGML_ASSERT(ggml_gallocr_reserve(galloc, gf));
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
            htp_fusion_tag_graph(gf);

            auto try_router = [&]() {
                if (out_ops.size() < 3) return;
                const unsigned int start = out_ops.size() > 8u ? (unsigned int) (out_ops.size() - 8u) : 0u;
                unsigned int sub_n = (unsigned int) out_ops.size() - start;
                if (htp_fusion_try_fuse_moe_router(&sess, &out_ops[start], sub_n, &out_flags[start])) {
                    out_ops.resize(start + sub_n);
                    out_flags.resize(start + sub_n);
                }
            };

            for (int i = 0; i < gf->n_nodes; ++i) {
                ggml_tensor * n = gf->nodes[i];
                if (ggml_is_empty(n) || ggml_op_is_empty(n->op)) {
                    continue;
                }
                const htp_op_code opcode = htp_op_remap(n);
                if (opcode == HTP_OP_INVALID) {
                    continue;
                }
                htp_opnode op(opcode, n);
                if (opcode != HTP_OP_CLAMP && opcode != HTP_OP_DIV) {
                    if (!htp_kparams_solve(&sess, op)) {
                        continue;
                    }
                }
                if (!out_ops.empty() && htp_fusion_try_fuse(&sess, out_ops.back(), op)) {
                    if (out_ops.back().opcode == HTP_OP_DIV) {
                        try_router();
                    }
                    continue;
                }
                out_ops.push_back(std::move(op));
                out_flags.push_back(0u);
                if (out_ops.back().opcode == HTP_OP_DIV) {
                    try_router();
                }
            }
            ggml_gallocr_free(galloc);
        };

        ggml_hexagon_session sess;
        sess.vtcm_size = 8u * 1024u * 1024u;
        sess.n_hvx     = 8;
        sess.n_hmx     = 1;

        // 1. Positive: full MiniCPM5 prefill/verify chain (E=160, k=16, M=6 and M=512):
        //    MUL_MAT(HMX) -> SIGMOID -> ADD(bias) -> ARGSORT->VIEW -> GET_ROWS -> SUM_ROWS+CLAMP+DIV -> SCALE
        for (int64_t M : { int64_t(6), int64_t(512) }) {
            ggml_init_params ip { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * w_inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 160);
            wa.assign_weight(w_inp, false);
            ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, M); ggml_set_input(cur);
            ggml_tensor * bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);
            wa.assign_weight(bias, false);
            ggml_tensor * logits = ggml_mul_mat(ctx, w_inp, cur);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, M), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, M);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_tensor * w_out  = ggml_scale(ctx, ggml_reshape_3d(ctx, w_norm, 1, 16, M), 2.5f);
            ggml_set_output(w_out);
            ggml_build_forward_expand(gf, w_out);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            const uint32_t exp_flags = HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_BIAS |
                                       HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE;
            check_mcpm5(ops.size() == 2 &&
                        ops[0].opcode == HTP_OP_MUL_MAT && ops[0].params[15] == HTP_MM_VARIANT_NONE &&
                        ops[1].opcode == HTP_OP_TOP_K && ops[1].params[15] == HTP_SORT_VARIANT_MOE_ROUTER &&
                        (uint32_t) ops[1].params[3] == exp_flags &&
                        ops[1].inputs.size() == 2 && ops[1].outputs.size() == 2 &&
                        ops[1].outputs[0] == sel && ops[1].outputs[1] == w_out,
                        M == 6 ? "MiniCPM5 M=6 HMX router fuses to MUL_MAT + MOE_ROUTER[SIGMOID|BIAS|NORM|SCALE]"
                               : "MiniCPM5 M=512 prefill router fuses to MUL_MAT + MOE_ROUTER[SIGMOID|BIAS|NORM|SCALE]");
            ggml_free(ctx);
        }

        // 2. Positive: decode M=1 F32 gate_inp (HVX MUL_MAT[SIGMOID] + MOE_ROUTER[NO_SOFTMAX|BIAS|NORM|SCALE] -> 2 HTP ops),
        //    M=1 pre-computed logits (CPU MUL_MAT -> 1 HTP op MOE_ROUTER[SIGMOID|BIAS|NORM|SCALE]),
        //    AND Q8_0 tiled gate_inp (HVX MUL_MAT[SIGMOID] + MOE_ROUTER[NO_SOFTMAX|BIAS|NORM|SCALE] -> 2 HTP ops)
        {
            ggml_init_params ip { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * w_inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 160);
            wa.assign_weight(w_inp, false);
            ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1); ggml_set_input(cur);
            ggml_tensor * bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);
            wa.assign_weight(bias, false);
            ggml_tensor * logits = ggml_mul_mat(ctx, w_inp, cur);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 1), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 1);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_tensor * w_out  = ggml_scale(ctx, ggml_reshape_3d(ctx, w_norm, 1, 16, 1), 2.5f);
            ggml_set_output(w_out);
            ggml_build_forward_expand(gf, w_out);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            const uint32_t exp_flags = HTP_ROUTER_FLAG_NO_SOFTMAX | HTP_ROUTER_FLAG_BIAS |
                                       HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE;
            check_mcpm5(ops.size() == 2 &&
                        ops[0].opcode == HTP_OP_MUL_MAT && ops[0].params[15] == HTP_MM_VARIANT_SIGMOID &&
                        ops[1].opcode == HTP_OP_TOP_K && ops[1].params[15] == HTP_SORT_VARIANT_MOE_ROUTER &&
                        (uint32_t) ops[1].params[3] == exp_flags &&
                        ops[1].inputs.size() == 2 && ops[1].inputs[0] == probs && ops[1].inputs[1] == bias &&
                        ops[1].outputs[0] == sel && ops[1].outputs[1] == w_out,
                        "MiniCPM5 M=1 F32-gate_inp decode fuses to MUL_MAT[SIGMOID] + MOE_ROUTER[NO_SOFTMAX|BIAS|NORM|SCALE]");
            ggml_free(ctx);
        }
        {
            ggml_init_params ip { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 1); ggml_set_input(logits);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);
            wa.assign_weight(bias, false);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 1), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 1);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_tensor * w_out  = ggml_scale(ctx, ggml_reshape_3d(ctx, w_norm, 1, 16, 1), 2.5f);
            ggml_set_output(w_out);
            ggml_build_forward_expand(gf, w_out);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            const uint32_t exp_flags = HTP_ROUTER_FLAG_SIGMOID | HTP_ROUTER_FLAG_BIAS |
                                       HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE;
            check_mcpm5(ops.size() == 1 &&
                        ops[0].opcode == HTP_OP_TOP_K && ops[0].params[15] == HTP_SORT_VARIANT_MOE_ROUTER &&
                        (uint32_t) ops[0].params[3] == exp_flags &&
                        ops[0].inputs.size() == 2 && ops[0].inputs[0] == logits && ops[0].inputs[1] == bias &&
                        ops[0].outputs[0] == sel && ops[0].outputs[1] == w_out,
                        "MiniCPM5 M=1 input-logits decode fuses to 1 MOE_ROUTER[SIGMOID|BIAS|NORM|SCALE]");
            ggml_free(ctx);
        }
        {
            ggml_init_params ip { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            weight_arena wa;
            ggml_tensor * w_inp = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2048, 160);
            wa.assign_weight(w_inp, true);
            ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1); ggml_set_input(cur);
            ggml_tensor * bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);
            wa.assign_weight(bias, false);
            ggml_tensor * logits = ggml_mul_mat(ctx, w_inp, cur);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 1), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 1);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_tensor * w_out  = ggml_scale(ctx, ggml_reshape_3d(ctx, w_norm, 1, 16, 1), 2.5f);
            ggml_set_output(w_out);
            ggml_build_forward_expand(gf, w_out);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            const uint32_t exp_flags = HTP_ROUTER_FLAG_NO_SOFTMAX | HTP_ROUTER_FLAG_BIAS |
                                       HTP_ROUTER_FLAG_NORM | HTP_ROUTER_FLAG_SCALE;
            check_mcpm5(ops.size() == 2 &&
                        ops[0].opcode == HTP_OP_MUL_MAT && ops[0].params[15] == HTP_MM_VARIANT_SIGMOID &&
                        ops[1].opcode == HTP_OP_TOP_K && ops[1].params[15] == HTP_SORT_VARIANT_MOE_ROUTER &&
                        (uint32_t) ops[1].params[3] == exp_flags &&
                        ops[1].inputs.size() == 2 && ops[1].inputs[0] == probs && ops[1].inputs[1] == bias &&
                        ops[1].outputs[0] == sel && ops[1].outputs[1] == w_out,
                        "MiniCPM5 M=1 Q8_0 decode fuses to MUL_MAT[SIGMOID] + MOE_ROUTER[NO_SOFTMAX|BIAS|NORM|SCALE]");
            ggml_free(ctx);
        }

        // 3. Negative: intervening VIEW between ADD and ARGSORT is REJECTED
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(logits);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);    ggml_set_input(bias);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * sel_pv = ggml_view_2d(ctx, sel_p, 160, 6, sel_p->nb[1], 0);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_pv, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 6), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 6);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_set_output(w_norm);
            ggml_build_forward_expand(gf, w_norm);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            bool any_router = false;
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_TOP_K && o.params[15] == HTP_SORT_VARIANT_MOE_ROUTER) any_router = true;
            }
            check_mcpm5(!any_router && ops.size() >= 4,
                        "MiniCPM5 intervening VIEW between ADD and ARGSORT is REJECTED");
            ggml_free(ctx);
        }

        // 4. Negative: multi-use probs (3rd consumer) is REJECTED
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(logits);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);    ggml_set_input(bias);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 6), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 6);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_tensor * extra  = ggml_scale(ctx, probs, 1.5f);
            ggml_set_output(w_norm);
            ggml_set_output(extra);
            ggml_build_forward_expand(gf, w_norm);
            ggml_build_forward_expand(gf, extra);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            bool any_router = false;
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_TOP_K && o.params[15] == HTP_SORT_VARIANT_MOE_ROUTER) any_router = true;
            }
            check_mcpm5(!any_router,
                        "MiniCPM5 multi-use probs (3rd consumer) is REJECTED");
            ggml_free(ctx);
        }

        // 5. Negative: wrong 2D bias shape is REJECTED
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(logits);
            ggml_tensor * bias2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(bias2d);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias2d);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 6), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 6);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_set_output(w_norm);
            ggml_build_forward_expand(gf, w_norm);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            bool any_router = false;
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_TOP_K && o.params[15] == HTP_SORT_VARIANT_MOE_ROUTER) any_router = true;
            }
            check_mcpm5(!any_router,
                        "MiniCPM5 2D bias shape is REJECTED");
            ggml_free(ctx);
        }

        // 6. Negative: non-zero view_offs on ARGSORT view is REJECTED
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(logits);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);    ggml_set_input(bias);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * as_out = ggml_argsort(ctx, sel_p, GGML_SORT_ORDER_DESC);
            ggml_tensor * sel    = ggml_view_2d(ctx, as_out, 16, 6, as_out->nb[1], 16 * sizeof(int32_t));
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 6), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 6);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_set_output(w_norm);
            ggml_build_forward_expand(gf, w_norm);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            bool any_router = false;
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_TOP_K && o.params[15] == HTP_SORT_VARIANT_MOE_ROUTER) any_router = true;
            }
            check_mcpm5(!any_router,
                        "MiniCPM5 non-zero view_offs on ARGSORT view is REJECTED");
            ggml_free(ctx);
        }

        // 7. Negative: contiguous ARGSORT view with nb[1] == k * 4 (!= E * 4) is REJECTED
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(logits);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);    ggml_set_input(bias);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * as_out = ggml_argsort(ctx, sel_p, GGML_SORT_ORDER_DESC);
            ggml_tensor * sel    = ggml_view_2d(ctx, as_out, 16, 6, 16 * sizeof(int32_t), 0);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 6), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 6);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_set_output(w_norm);
            ggml_build_forward_expand(gf, w_norm);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            bool any_router = false;
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_TOP_K && o.params[15] == HTP_SORT_VARIANT_MOE_ROUTER) any_router = true;
            }
            check_mcpm5(!any_router,
                        "MiniCPM5 contiguous ARGSORT view (nb[1]=k*4 != E*4) is REJECTED");
            ggml_free(ctx);
        }

        // 8. Negative: mismatched ARGSORT view stride nb[1] != E * 4 is REJECTED
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(logits);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);    ggml_set_input(bias);
            ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * as_out = ggml_argsort(ctx, sel_p, GGML_SORT_ORDER_DESC);
            ggml_tensor * sel    = ggml_view_2d(ctx, as_out, 16, 6, 64 * sizeof(int32_t), 0);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 6), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 6);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_set_output(w_norm);
            ggml_build_forward_expand(gf, w_norm);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            bool any_router = false;
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_TOP_K && o.params[15] == HTP_SORT_VARIANT_MOE_ROUTER) any_router = true;
            }
            check_mcpm5(!any_router,
                        "MiniCPM5 mismatched ARGSORT view stride (nb[1]=64*4 != E*4) is REJECTED");
            ggml_free(ctx);
        }

        // 9. Negative: in-place ggml_sigmoid_inplace (view_src != nullptr) is REJECTED
        {
            ggml_init_params ip { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 6); ggml_set_input(logits);
            ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 160);    ggml_set_input(bias);
            ggml_tensor * probs  = ggml_sigmoid_inplace(ctx, logits);
            ggml_tensor * sel_p  = ggml_add(ctx, probs, bias);
            ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, 16);
            ggml_tensor * w_raw  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, 160, 6), sel);
            ggml_tensor * w_2d   = ggml_reshape_2d(ctx, w_raw, 16, 6);
            ggml_tensor * w_sum  = ggml_clamp(ctx, ggml_sum_rows(ctx, w_2d), 6.103515625e-5f, INFINITY);
            ggml_tensor * w_norm = ggml_div(ctx, w_2d, w_sum);
            ggml_set_output(w_norm);
            ggml_build_forward_expand(gf, w_norm);

            std::vector<htp_opnode> ops;
            run_router_fuse(gf, sess, ops);
            bool any_router = false;
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_TOP_K && o.params[15] == HTP_SORT_VARIANT_MOE_ROUTER) any_router = true;
            }
            check_mcpm5(!any_router,
                        "MiniCPM5 in-place ggml_sigmoid_inplace (view_src != nullptr) is REJECTED");
            ggml_free(ctx);
        }
    }

    // QSA gallocr fusion contracts:
    //   1. index_k_proj + index_q_proj -> HTP_OP_MUL_MAT_NX (T=1 HVX & T=6 HMX)
    //   2. 4K (1024) / 8K (1984) / 16K (4032) QSA Lightning Indexer (UNIT_WEIGHTS|MASK_F32):
    //      GGML_GALLOCR_FUSION_LAYOUT=0 aliases SUM_ROWS onto Q (misses), =1 hits 100%
    //   3. QSA block_topk 10->1 HTP_TOP_K_MASK_BLOCK_PICK at 4K/8K/16K:
    //      GGML_GALLOCR_FUSION_LAYOUT=0 aliases ADD onto sc_in at 16K (misses), =1 hits 100%
    {
        std::printf("\nQSA gallocr fusion contracts (MUL_MAT_NX + 4K/8K/16K LIGHTNING_INDEXER + BLOCK_PICK):\n");
        auto check_qsa = [&](bool cond, const char * msg) {
            if (!cond) {
                std::printf("  FAIL qsa-gallocr: %s\n", msg);
                failures++;
            } else {
                std::printf("  ok   qsa-gallocr: %s\n", msg);
            }
        };

        struct qsa_gallocr_res {
            int n_mmnx    = 0;
            int n_lid     = 0;
            int n_lid_add = 0;
            int n_bp      = 0;
        };

        auto run_qsa_gallocr = [&](int64_t n_kv, int64_t n_tps, bool use_block_topk, bool layout_on) -> qsa_gallocr_res {
            setenv("GGML_GALLOCR_FUSION_LAYOUT", layout_on ? "1" : "0", 1);
            const int prev_arch = opt_arch;
            const size_t prev_nhvx = opt_nhvx;
            const int prev_li = opt_li_select;
            opt_arch = 79;
            opt_nhvx = 6;
            opt_li_select = 2;
            opt_opfusion = 1;

            ggml_hexagon_session sess{};
            sess.vtcm_size = 8u * 1024u * 1024u;
            sess.n_hvx     = 6;
            sess.n_hmx     = 1;

            const int64_t idx_dim  = 128;
            const int64_t n_idx_h  = 4;
            const int64_t r        = 4;
            const int64_t n_embd   = 2048;
            const int64_t n_blocks = (n_kv + r - 1) / r;
            const int64_t width    = 2051;
            const int64_t k_blk    = (width + r - 1) / r + 1;

            ggml_init_params gp = { 32u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_cgraph * gf   = ggml_new_graph_custom(ctx, 512, false);

            auto make_ext = [&](ggml_tensor * t, bool tiled_weight) {
                g_next_vaddr = (g_next_vaddr + 4095ULL) & ~4095ULL;
                t->data = reinterpret_cast<void *>(g_next_vaddr);
                g_next_vaddr += ((ggml_nbytes(t) + 4095u) & ~size_t(4095u)) + 4096u;
                if (tiled_weight) {
                    ggml_hexagon_tensor_set_flags(t, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
                }
                return t;
            };

            ggml_tensor * cur       = make_ext(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tps), false);
            ggml_tensor * wk_idx    = make_ext(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, idx_dim), true);
            ggml_tensor * wq_idx    = make_ext(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd, idx_dim * n_idx_h), true);
            ggml_tensor * q_norm    = make_ext(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim), false);
            ggml_tensor * inp_pos   = make_ext(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_tps), false);
            ggml_tensor * blk_k     = make_ext(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, idx_dim, n_blocks + 1), false);
            ggml_tensor * bias      = make_ext(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, n_tps, 1), false);
            ggml_tensor * kq_mask   = make_ext(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tps, 1, 1), false);
            ggml_tensor * blk_cells = make_ext(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r * n_blocks, 1), false);
            ggml_tensor * pick_idx  = make_ext(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, width, n_tps), false);
            ggml_set_name(pick_idx, "qsa_block_pick_idx");
            ggml_tensor * zero_f32  = make_ext(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1), false);
            ggml_tensor * cell_blk  = make_ext(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, 1), false);

            int sections[4] = { 16, 16, 16, 16 };
            ggml_tensor * k_raw = ggml_mul_mat(ctx, wk_idx, cur);
            ggml_tensor * q_raw = ggml_mul_mat(ctx, wq_idx, cur);
            ggml_build_forward_expand(gf, k_raw);
            ggml_build_forward_expand(gf, q_raw);

            ggml_tensor * q = ggml_reshape_3d(ctx, q_raw, idx_dim, n_idx_h, n_tps);
            q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), q_norm);
            q = ggml_rope_multi(ctx, q, inp_pos, nullptr, idx_dim, sections,
                                GGML_ROPE_TYPE_MROPE, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

            ggml_tensor * pooled  = ggml_view_3d(ctx, blk_k, idx_dim, n_blocks, 1, blk_k->nb[1], blk_k->nb[2], 0);
            ggml_tensor * q_cont  = ggml_cont(ctx, q);
            ggml_tensor * q_flat  = ggml_reshape_3d(ctx, q_cont, idx_dim, n_idx_h * n_tps, 1);
            ggml_tensor * score   = ggml_mul_mat(ctx, pooled, q_flat);
            score = ggml_reshape_4d(ctx, score, n_blocks, n_idx_h, n_tps, 1);
            score = ggml_relu_inplace(ctx, score);
            score = ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3));
            score = ggml_sum_rows(ctx, score);
            score = ggml_reshape_3d(ctx, score, n_blocks, n_tps, 1);
            score = ggml_add(ctx, score, bias);

            ggml_tensor * final_out = nullptr;
            if (use_block_topk) {
                ggml_tensor * top_blk        = ggml_top_k(ctx, score, (int) k_blk);
                ggml_tensor * sc_3d          = ggml_reshape_3d(ctx, score, 1, n_blocks, n_tps);
                ggml_tensor * top_blk_2d     = ggml_reshape_2d(ctx, top_blk, k_blk, n_tps);
                ggml_tensor * top_scores     = ggml_reshape_2d(ctx, ggml_get_rows(ctx, sc_3d, top_blk_2d), k_blk, n_tps);
                ggml_tensor * order          = ggml_argsort(ctx, top_scores, GGML_SORT_ORDER_DESC);
                ggml_tensor * top_blk_3d     = ggml_reshape_3d(ctx, top_blk, 1, k_blk, n_tps);
                ggml_tensor * top_blk_sorted = ggml_reshape_1d(ctx, ggml_get_rows(ctx, top_blk_3d, order), k_blk * n_tps);
                ggml_tensor * blk_cells_2d   = ggml_reshape_2d(ctx, blk_cells, r, n_blocks);
                ggml_tensor * cand_cells     = ggml_reshape_3d(ctx, ggml_get_rows(ctx, blk_cells_2d, top_blk_sorted), 1, k_blk * r, n_tps);
                ggml_tensor * tk             = ggml_get_rows(ctx, cand_cells, pick_idx);
                ggml_tensor * top_k          = ggml_reshape_4d(ctx, ggml_reshape_3d(ctx, tk, width, n_tps, 1), width, n_tps, 1, 1);
                ggml_build_forward_expand(gf, top_k);

                ggml_tensor * kq_mask_all = ggml_fill(ctx, kq_mask, -INFINITY);
                kq_mask_all = ggml_view_4d(ctx, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], 1,
                                           kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);
                ggml_tensor * top_k_3d    = ggml_view_4d(ctx, top_k, top_k->ne[0], top_k->ne[1], 1, 1,
                                                         top_k->nb[1], top_k->nb[2], top_k->nb[3], 0);
                ggml_tensor * zeros_base  = ggml_repeat_4d(ctx, zero_f32, 1, top_k_3d->ne[0], top_k_3d->ne[1], 1);
                ggml_build_forward_expand(gf, zeros_base);
                ggml_tensor * zeros = ggml_fill(ctx, zeros_base, 0.0f);
                ggml_tensor * km    = ggml_set_rows(ctx, kq_mask_all, zeros, top_k_3d);
                km = ggml_view_4d(ctx, km, km->ne[1], km->ne[2], 1, 1, km->nb[2], km->nb[3], km->nb[3], 0);
                final_out = ggml_add_inplace(ctx, km, kq_mask);
            } else {
                ggml_tensor * exp = ggml_get_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, score, 1, 0, 2, 3)), cell_blk);
                exp = ggml_cont(ctx, ggml_permute(ctx, exp, 1, 0, 2, 3));
                exp = ggml_add_inplace(ctx, exp, ggml_reshape_3d(ctx, ggml_cast(ctx, kq_mask, GGML_TYPE_F32), n_kv, n_tps, 1));
                final_out = ggml_cont(ctx, ggml_top_k(ctx, exp, width));
            }
            ggml_build_forward_expand(gf, final_out);

            ggml_backend_buffer_type bt = make_mock_buft(mock_buft_name_htp);
            ggml_gallocr_t ga = ggml_gallocr_new(&bt);
            ggml_gallocr_alloc_graph(ga, gf);

            htp_fusion_tag_graph(gf);
            std::vector<htp_opnode> ops;
            for (int i = 0; i < gf->n_nodes; ++i) {
                ggml_tensor * t = gf->nodes[i];
                if (!t || ggml_op_is_empty(t->op) || t->op == GGML_OP_VIEW ||
                    t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE) {
                    continue;
                }
                const htp_op_code opc = htp_op_remap(t);
                if (opc == HTP_OP_INVALID) continue;
                htp_opnode n(opc, t);
                if (!htp_kparams_solve(&sess, n)) continue;
                if (!ops.empty() && htp_fusion_try_fuse(&sess, ops.back(), n)) continue;
                ops.push_back(std::move(n));
                auto rw = [&](auto fn, unsigned win) {
                    const unsigned n_all = (unsigned) ops.size();
                    const unsigned st    = n_all > win ? n_all - win : 0u;
                    unsigned sub         = n_all - st;
                    std::vector<uint32_t> fl(sub, 0u);
                    if (fn(&sess, ops.data() + st, sub, fl.data())) {
                        ops.resize(st + sub);
                        return true;
                    }
                    return false;
                };
                if (ops.back().opcode == HTP_OP_SUM_ROWS) {
                    rw(htp_fusion_try_fuse_qsa_lightning_indexer, 5u);
                } else if (ops.back().opcode == HTP_OP_ADD) {
                    if (!rw(htp_fusion_try_fuse_top_k_mask, 12u)) {
                        rw(htp_fusion_try_fuse_qsa_expand_add, 5u);
                    }
                }
            }

            qsa_gallocr_res res{};
            for (const auto & o : ops) {
                if (o.opcode == HTP_OP_MUL_MAT_NX) res.n_mmnx++;
                if (o.opcode == HTP_OP_LIGHTNING_INDEXER) {
                    res.n_lid++;
                    if (o.kparams<htp_lid_kernel_params>()->flags & HTP_LID_FLAG_MASK_F32) {
                        res.n_lid_add++;
                    }
                }
                if (o.opcode == HTP_OP_TOP_K_MASK &&
                    (o.kparams<htp_top_k_mask_kernel_params>()->flags & HTP_TOP_K_MASK_BLOCK_PICK)) {
                    res.n_bp++;
                }
            }

            ggml_gallocr_free(ga);
            ggml_free(ctx);
            opt_arch = prev_arch;
            opt_nhvx = prev_nhvx;
            opt_li_select = prev_li;
            return res;
        };

        for (int64_t n_kv : { (int64_t) 4096, (int64_t) 7936, (int64_t) 16128 }) {
            for (int64_t T : { (int64_t) 1, (int64_t) 6 }) {
                for (bool btk : { false, true }) {
                    const auto before = run_qsa_gallocr(n_kv, T, btk, false);
                    const auto after  = run_qsa_gallocr(n_kv, T, btk, true);
                    char msg[160];
                    std::snprintf(msg, sizeof(msg),
                                  "n_kv=%lld T=%lld btk=%d: mmnx=%d lid+add=%d->%d bp=%d->%d",
                                  (long long) n_kv, (long long) T, (int) btk,
                                  after.n_mmnx, before.n_lid_add, after.n_lid_add, before.n_bp, after.n_bp);
                    const bool ok = (after.n_mmnx == 1) &&
                                    (after.n_lid == 1) &&
                                    (after.n_lid_add == 1) &&
                                    (!btk || after.n_bp == 1);
                    check_qsa(ok, msg);
                }
            }
        }
        unsetenv("GGML_GALLOCR_FUSION_LAYOUT");
    }

    if (failures > 0) {
        std::printf("\nFAILED (%d check(s))\n", failures);
        return 1;
    }
    std::printf("\nALL SCENARIOS 100%% FUSED & ALL SAFETY CHECKS PASSED!\n");
    return 0;
}
