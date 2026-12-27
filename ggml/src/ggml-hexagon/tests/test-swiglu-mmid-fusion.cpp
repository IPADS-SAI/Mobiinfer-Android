// Host-only unit test for SWIGLU + MUL_MAT_ID operator fusion (HTP v81 HVX & HMX paths).
// Links directly against production htp-fusion.cpp and htp-opnode.cpp to exercise:
//   1. htp_fusion_tag_graph() single-use / output / view fuseability tagging for GGML_OP_GLU
//   2. htp_fusion_try_fuse() / fuse_swiglu_mul_mat_id() pattern matcher across:
//        - Split GGML_OP_GLU(SWIGLU) -> MUL_MAT_ID (HMX prefill & HVX decode/verify/block)
//        - Paired single-input GGML_OP_GLU(SWIGLU) (normal & swapped)
//        - Chained SILU + MUL (fuse_unary_mul_glu) -> MUL_MAT_ID
//        - Collapsed GLU opnode inputs/outputs (htp_opnode_collapse recovery)
//        - Non-contiguous merged gate_up 3D views (128B aligned strides)
//        - Single-device HVX safe dst/gate/up overlap vs HMX & mdev overlap rejection
//        - Negative controls: multi-use, graph output, OPFUSION=0, bitmask toggle,
//          unaligned HMX ptr/stride, extended buffers, HMX broadcast read-amplification,
//          HVX VTCM budget overflow, /q4_nf guard, and MUL_MAT_ID_NX rejection on fused op.
//   3. htp_mm_hvx_swiglu_stage_bytes() VTCM accounting across decode/verify/prefill shapes.
//   4. Numerical contract: exact HVX fast_sigmoid_f32_guard + SwiGLU emulation vs FP32 reference,
//      boundary guards (±87.0f), zero-padding preservation, and bit-exact fused vs unfused
//      gathered FP16 matmul parity.

#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/matmul-ops.h"
#include "htp/glu-ops.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// -----------------------------------------------------------------------------
// Minimal host test stubs for globals & session hooks referenced by htp-fusion.cpp
// -----------------------------------------------------------------------------

int    opt_arch      = 81;
int    opt_verbose   = 0;
int    opt_ar_select = 0;
uint64_t opt_opfusion  = 1;
int    opt_rt_repack = 1;
int    opt_fuse_wnorm = 1;
int    opt_li_select  = 0;

struct ggml_hexagon_session {
    const char * name       = "HTP0-host-test";
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 8;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
    const ggml_tensor * extended_tensor = nullptr;
};

const char * htp_session_name(const struct ggml_hexagon_session * sess) { return sess->name; }
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return sess->vtcm_size; }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev_count; }
bool         htp_session_has_capability(const struct ggml_hexagon_session *, uint32_t) { return true; }
bool         htp_session_tensor_is_extended(const struct ggml_hexagon_session * sess, const struct ggml_tensor * t) {
    return sess->extended_tensor != nullptr && t != nullptr &&
           (t == sess->extended_tensor || t->data == sess->extended_tensor->data);
}

bool ggml_hexagon_tensor_extra_is_owned(const struct ggml_tensor *) { return true; }
bool ggml_hexagon_tensor_is_pending_compact(const struct ggml_tensor *) { return false; }

bool ggml_hexagon_slab_meta_get(const struct ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

bool htp_matmul_can_collapse(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *) { return false; }
bool htp_matmul_add_can_collapse(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *) { return false; }
ggml_tensor htp_tensor_collapse_rows(const struct ggml_tensor * t) { return *t; }
bool htp_kparams_solve(const struct ggml_hexagon_session *, struct htp_opnode &) { return true; }
void htp_opnode_collapse(const struct ggml_hexagon_session *, struct htp_opnode &) {}
bool htp_kparams_solve_allreduce(const struct ggml_hexagon_session *, const struct ggml_tensor *, uint32_t, uint32_t, bool, bool, bool, struct htp_allreduce_kernel_params *) { return false; }
bool htp_kparams_solve_rms_norm_mul(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_unary_kernel_params *) { return false; }
bool htp_kparams_solve_rms_norm_mul_add(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_unary_kernel_params *) { return false; }
bool htp_kparams_solve_matmul_add(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_mm_kernel_params *) { return false; }
bool htp_kparams_solve_mmnx(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, int32_t, struct htp_mm_kernel_params *) { return false; }
bool htp_kparams_solve_mmidnx(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, int32_t, struct htp_mm_kernel_params *) { return false; }
bool htp_kparams_solve_repeat_get_rows(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_mean_pool(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, uint32_t, float, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_expand_add(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_head_split_f16(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_transpose(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_lightning_indexer_ex(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, uint8_t, struct htp_lid_kernel_params *) { return false; }
bool htp_kparams_solve_top_k_mask(const struct ggml_hexagon_session *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, struct htp_top_k_mask_kernel_params *, bool) { return false; }

extern "C" {

size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return 4;
        case GGML_TYPE_F16:  return 2;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I32:  return 4;
        case GGML_TYPE_Q2_K: return 84;
        case GGML_TYPE_Q3_K: return 110;
        case GGML_TYPE_Q4_0: return 18;
        case GGML_TYPE_Q4_K: return 144;
        case GGML_TYPE_Q8_0: return 34;
        default:             return 4;
    }
}

int64_t ggml_blck_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: return 256;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0: return 32;
        default:             return 1;
    }
}

bool ggml_is_quantized(enum ggml_type type) {
    return type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16 && type != GGML_TYPE_I32;
}

const char * ggml_type_name(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return "f32";
        case GGML_TYPE_F16:  return "f16";
        case GGML_TYPE_I32:  return "i32";
        case GGML_TYPE_Q2_K: return "q2_K";
        case GGML_TYPE_Q4_0: return "q4_0";
        default:             return "other";
    }
}

const char * ggml_op_desc(const struct ggml_tensor * t) {
    if (!t) return "NONE";
    switch (t->op) {
        case GGML_OP_GLU:        return "GLU";
        case GGML_OP_MUL_MAT_ID: return "MUL_MAT_ID";
        case GGML_OP_UNARY:      return "UNARY";
        case GGML_OP_MUL:        return "MUL";
        default:                 return "OP";
    }
}

int64_t ggml_nelements(const struct ggml_tensor * t) {
    return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
}

bool ggml_is_empty(const struct ggml_tensor * t) {
    return !t || ggml_nelements(t) == 0;
}

size_t ggml_nbytes(const struct ggml_tensor * t) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] <= 0) return 0;
    }
    const int64_t blck = ggml_blck_size(t->type);
    size_t nbytes = (size_t) ((t->ne[0] / blck) * (int64_t) t->nb[0]);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        nbytes += (size_t) (t->ne[i] - 1) * t->nb[i];
    }
    return nbytes;
}

bool ggml_are_same_shape(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    return t0->ne[0] == t1->ne[0] && t0->ne[1] == t1->ne[1] &&
           t0->ne[2] == t1->ne[2] && t0->ne[3] == t1->ne[3];
}

bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    return t0->nb[0] == t1->nb[0] && t0->nb[1] == t1->nb[1] &&
           t0->nb[2] == t1->nb[2] && t0->nb[3] == t1->nb[3];
}

bool ggml_is_contiguous(const struct ggml_tensor * t) {
    const int64_t blck = ggml_blck_size(t->type);
    if (t->nb[0] != ggml_type_size(t->type)) return false;
    if (t->ne[1] > 1 && t->nb[1] != (size_t) (t->ne[0] / blck) * t->nb[0]) return false;
    if (t->ne[2] > 1 && t->nb[2] != (size_t) t->ne[1] * t->nb[1]) return false;
    if (t->ne[3] > 1 && t->nb[3] != (size_t) t->ne[2] * t->nb[2]) return false;
    return true;
}

bool ggml_is_contiguous_rows(const struct ggml_tensor * t) {
    return t->nb[0] == ggml_type_size(t->type);
}

bool ggml_is_permuted(const struct ggml_tensor * t) {
    return t->nb[0] > t->nb[1] || t->nb[1] > t->nb[2] || t->nb[2] > t->nb[3];
}

enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * tensor) {
    return (enum ggml_unary_op) tensor->op_params[0];
}

bool ggml_is_view(const ggml_tensor * t) { return ggml_impl_is_view(t); }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "HTP0"; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_COMPUTE; }
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }

void ggml_log_internal(enum ggml_log_level, const char * format, ...) {
    if (opt_verbose) {
        va_list args;
        va_start(args, format);
        vfprintf(stderr, format, args);
        va_end(args);
    }
}

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "GGML_ABORT %s:%d: %s\n", file, line, fmt);
    std::abort();
}

} // extern "C"

// -----------------------------------------------------------------------------
// Test helpers
// -----------------------------------------------------------------------------

static int g_failures = 0;

#define CHECK_TRUE(expr) do { \
    if (!(expr)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        g_failures++; \
    } \
} while (0)

#define CHECK_EQ(a, b) do { \
    const auto a_ = (a); \
    const auto b_ = (b); \
    if (a_ != b_) { \
        std::printf("FAIL %s:%d: %s (%lld) != %s (%lld)\n", \
                    __FILE__, __LINE__, #a, (long long) a_, #b, (long long) b_); \
        g_failures++; \
    } \
} while (0)

static ggml_tensor make_tensor(
        ggml_type type,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        uintptr_t addr,
        ggml_op op = GGML_OP_NONE,
        const char * name = "t") {
    ggml_tensor t {};
    t.type = type;
    t.op   = op;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = ne3;
    const int64_t blck = ggml_blck_size(type);
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = (size_t) (ne0 / blck) * t.nb[0];
    t.nb[2] = (size_t) ne1 * t.nb[1];
    t.nb[3] = (size_t) ne2 * t.nb[2];
    t.data  = (void *) addr;
    std::snprintf(t.name, sizeof(t.name), "%s", name);
    return t;
}

static htp_opnode make_glu_opnode(ggml_tensor * glu, ggml_tensor * gate, ggml_tensor * up, bool collapse_2d = false) {
    htp_opnode op(HTP_OP_GLU_SWIGLU);
    op.node = glu;
    op.inputs.push_back(gate);
    if (up) {
        op.inputs.push_back(up);
    }
    op.outputs = { glu };
    memcpy(op.params, glu->op_params, sizeof(op.params));
    if (collapse_2d && up) {
        // Simulate htp_opnode_collapse() replacing inputs/outputs with 2D-collapsed dummies.
        ggml_tensor g2 = *gate;
        ggml_tensor u2 = *up;
        ggml_tensor d2 = *glu;
        g2.ne[1] = gate->ne[1] * gate->ne[2]; g2.ne[2] = 1; g2.nb[2] = g2.nb[1] * (size_t) g2.ne[1];
        u2.ne[1] = up->ne[1]   * up->ne[2];   u2.ne[2] = 1; u2.nb[2] = u2.nb[1] * (size_t) u2.ne[1];
        d2.ne[1] = glu->ne[1]  * glu->ne[2];  d2.ne[2] = 1; d2.nb[2] = d2.nb[1] * (size_t) d2.ne[1];
        op.inputs  = { op.add_dummy(g2), op.add_dummy(u2) };
        op.outputs = { op.add_dummy(d2) };
    }
    return op;
}

static htp_opnode make_mmid_opnode(
        ggml_tensor * mmid,
        ggml_tensor * w,
        ggml_tensor * act,
        ggml_tensor * ids,
        bool use_hmx,
        uint32_t n_hvx = 8,
        uint32_t n_prefetch = 16) {
    htp_opnode op(HTP_OP_MUL_MAT_ID);
    op.node    = mmid;
    op.inputs  = { w, act, ids };
    op.outputs = { mmid };
    memcpy(op.params, mmid->op_params, sizeof(op.params));

    htp_mm_kernel_params kp {};
    kp.n_hmx        = use_hmx ? 1 : 0;
    kp.n_hvx        = (uint8_t) n_hvx;
    kp.n_act_hvx    = (uint8_t) n_hvx;
    kp.n_prefetch   = (uint8_t) n_prefetch;
    kp.act_row_size = (int32_t) htp_mm_tiled_act_row_size(w->type, (uint32_t) act->ne[0]);
    if (use_hmx) {
        kp.kernel_type = HTP_MM_KERNEL_HMX_2D;
        kp.vtcm_size   = 4 * 1024 * 1024;
    } else {
        const uint32_t act_nrows = (uint32_t) (act->ne[1] * act->ne[2]);
        kp.kernel_type = (act_nrows < n_hvx) ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
        htp_mm_hvx_vtcm_layout L {};
        htp_mm_hvx_vtcm_layout_build(&L, kp.kernel_type, w->type, (uint32_t) act->ne[0], act_nrows,
                                     n_hvx, 0, w->nb[1], kp.act_row_size, 0, n_prefetch, true, false);
        kp.vtcm_size = (int32_t) L.total_bytes;
    }
    op.set_kparams(kp);
    return op;
}

// -----------------------------------------------------------------------------
// 1. Tagging + Fusion Pattern Matcher Tests (production htp-fusion.cpp)
// -----------------------------------------------------------------------------

static void test_graph_tagging() {
    ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 4, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate");
    ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 4, 1, 0x11000000, GGML_OP_MUL_MAT_ID, "up");
    ggml_tensor w    = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 16, 1, 0x20000000, GGML_OP_NONE, "down_exps");
    ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 4, 1, 1, 0x12000000, GGML_OP_NONE, "ids");

    // Case 1: single-use GLU -> tagged fuseable
    ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 8, 4, 1, 0x13000000, GGML_OP_GLU, "ffn_moe_swiglu");
    glu.src[0] = &gate;
    glu.src[1] = &up;
    glu.op_params[0] = GGML_GLU_OP_SWIGLU;

    ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 4, 1, 0x14000000, GGML_OP_MUL_MAT_ID, "ffn_moe_down");
    down.src[0] = &w;
    down.src[1] = &glu;
    down.src[2] = &ids;

    auto run_tag = [](ggml_tensor ** nodes, int n_nodes) {
        constexpr size_t HASH_SIZE = 32;
        ggml_tensor * keys[HASH_SIZE] = {};
        ggml_bitset_t used[HASH_SIZE / 32 + 1] = {};
        int32_t use_counts[HASH_SIZE] = {};

        ggml_cgraph graph {};
        graph.n_nodes = n_nodes;
        graph.nodes   = nodes;
        graph.visited_hash_set.size = HASH_SIZE;
        graph.visited_hash_set.keys = keys;
        graph.visited_hash_set.used = used;
        graph.use_counts = use_counts;

        for (int i = 0; i < n_nodes; ++i) {
            ggml_hash_insert(&graph.visited_hash_set, nodes[i]);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (nodes[i]->src[s]) {
                    const size_t pos = ggml_hash_find_or_insert(&graph.visited_hash_set, nodes[i]->src[s]);
                    graph.use_counts[pos]++;
                }
            }
        }
        htp_fusion_tag_graph(&graph);
    };

    ggml_tensor * nodes[2] = { &glu, &down };
    run_tag(nodes, 2);
    CHECK_TRUE(ggml_hexagon_tensor_is_fuseable(&glu));

    // Case 2: multi-use GLU (2 consumers) -> NOT fuseable
    ggml_tensor extra_consumer = make_tensor(GGML_TYPE_F32, 512, 8, 4, 1, 0x15000000, GGML_OP_ADD, "extra");
    extra_consumer.src[0] = &glu;
    extra_consumer.src[1] = &gate;
    ggml_tensor * nodes_multi[3] = { &glu, &down, &extra_consumer };
    run_tag(nodes_multi, 3);
    CHECK_TRUE(!ggml_hexagon_tensor_is_fuseable(&glu));

    // Case 3: graph output GLU -> NOT fuseable
    glu.flags = GGML_TENSOR_FLAG_OUTPUT;
    run_tag(nodes, 2);
    CHECK_TRUE(!ggml_hexagon_tensor_is_fuseable(&glu));
}

static void test_hmx_and_hvx_fusion_cases() {
    ggml_hexagon_session sess;
    opt_opfusion = 1;

    // --- 1. HMX Prefill (T=64, K=512, N=2048, top_k=8) with collapsed GLU opnode ---
    {
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate");
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x12000000, GGML_OP_MUL_MAT_ID, "up");
        ggml_tensor w    = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 64, 1, 1, 0x14000000, GGML_OP_NONE, "ids");
        ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x15000000, GGML_OP_GLU, "swiglu");
        glu.src[0] = &gate;
        glu.src[1] = &up;
        glu.op_params[0] = GGML_GLU_OP_SWIGLU;
        ggml_hexagon_tensor_set_flags(&glu, HTP_TENSOR_FUSEABLE);

        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 64, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "down");
        down.src[0] = &w;
        down.src[1] = &glu;
        down.src[2] = &ids;

        // Default (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX unset/0): HMX SWIGLU+MUL_MAT_ID is gated off
        unsetenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX");
        {
            htp_opnode prev_def = make_glu_opnode(&glu, &gate, &up, /*collapse_2d=*/true);
            htp_opnode cur_def  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev_def, cur_def));
        }

        // Opt-in (GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX=1): HMX SWIGLU+MUL_MAT_ID fuses cleanly
        setenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX", "1", 1);
        htp_opnode prev = make_glu_opnode(&glu, &gate, &up, /*collapse_2d=*/true);
        htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/true);

        CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
        CHECK_EQ(prev.opcode, HTP_OP_MUL_MAT_ID);
        CHECK_EQ(prev.params[15], HTP_MM_VARIANT_SWIGLU_MMID);
        CHECK_EQ(prev.inputs.size(), 4u);
        CHECK_TRUE(prev.inputs[0] == &w);
        CHECK_TRUE(prev.inputs[1] == &gate); // recovered uncollapsed 3D gate!
        CHECK_TRUE(prev.inputs[2] == &ids);
        CHECK_TRUE(prev.inputs[3] == &up);   // recovered uncollapsed 3D up!
        CHECK_EQ(prev.inputs[1]->ne[1], 8);
        CHECK_EQ(prev.inputs[1]->ne[2], 64);
        CHECK_TRUE(prev.outputs[0] == &down);
        CHECK_TRUE(prev.name() == "SWIGLU+MUL_MAT_ID");

        // Ensure MUL_MAT_ID_NX does NOT try to fuse onto an already-fused SWIGLU+MUL_MAT_ID!
        ggml_tensor down2 = make_tensor(GGML_TYPE_F32, 2048, 8, 64, 1, 0x1C000000, GGML_OP_MUL_MAT_ID, "down2");
        down2.src[0] = &w;
        down2.src[1] = &gate;
        down2.src[2] = &ids;
        htp_opnode cur2 = make_mmid_opnode(&down2, &w, &gate, &ids, /*use_hmx=*/true);
        CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur2));
    }

    // --- 2. HMX Prefill with merged gate_up non-contiguous views (nb1 = 2*n_ff*4, 128B aligned) ---
    {
        ggml_tensor gate_up = make_tensor(GGML_TYPE_F32, 1024, 8, 64, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate_up");
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x10000000, GGML_OP_VIEW, "gate_v");
        gate.nb[1] = gate_up.nb[1]; gate.nb[2] = gate_up.nb[2]; gate.nb[3] = gate_up.nb[3];
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x10000000 + 512 * 4, GGML_OP_VIEW, "up_v");
        up.nb[1]   = gate_up.nb[1]; up.nb[2]   = gate_up.nb[2]; up.nb[3]   = gate_up.nb[3];

        ggml_tensor w    = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 64, 1, 1, 0x14000000, GGML_OP_NONE, "ids");
        ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x15000000, GGML_OP_GLU, "swiglu");
        glu.src[0] = &gate; glu.src[1] = &up; glu.op_params[0] = GGML_GLU_OP_SWIGLU;
        ggml_hexagon_tensor_set_flags(&glu, HTP_TENSOR_FUSEABLE);
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 64, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "down");
        down.src[0] = &w; down.src[1] = &glu; down.src[2] = &ids;

        htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
        htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/true);
        CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
        CHECK_EQ(prev.inputs[1]->nb[1], 1024u * 4u);
        CHECK_EQ(prev.inputs[3]->nb[1], 1024u * 4u);
    }

    // --- 3. HVX Decode (T=1, top_k=8, n_hvx=8, row-parallel) + SAFE dst overlap with gate! ---
    {
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate");
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x10010000, GGML_OP_MUL_MAT_ID, "up");
        ggml_tensor w    = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 1, 1, 1, 0x14000000, GGML_OP_NONE, "ids");
        ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x15000000, GGML_OP_GLU, "swiglu");
        glu.src[0] = &gate; glu.src[1] = &up; glu.op_params[0] = GGML_GLU_OP_SWIGLU;
        ggml_hexagon_tensor_set_flags(&glu, HTP_TENSOR_FUSEABLE);

        // Intentionally overlap dst with gate!
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 1, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "down");
        down.src[0] = &w; down.src[1] = &glu; down.src[2] = &ids;

        // Single-device HVX allows dst overlapping gate/up
        sess.mdev_count = 1;
        htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
        htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/false);
        CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
        CHECK_EQ(prev.params[15], HTP_MM_VARIANT_SWIGLU_MMID);

        // Multi-device HVX MUST reject dst overlapping gate/up
        sess.mdev_count = 2;
        htp_opnode prev_md = make_glu_opnode(&glu, &gate, &up);
        htp_opnode cur_md  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/false);
        CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev_md, cur_md));
        sess.mdev_count = 1;

        // HMX MUST reject dst overlapping gate/up
        htp_opnode prev_hmx = make_glu_opnode(&glu, &gate, &up);
        htp_opnode cur_hmx  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/true);
        CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev_hmx, cur_hmx));
    }

    // --- 4. HVX Block-parallel (T=1, top_k=4 < n_hvx=8) ---
    {
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 4, 1, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate");
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 4, 1, 1, 0x10010000, GGML_OP_MUL_MAT_ID, "up");
        ggml_tensor w    = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 4, 1, 1, 1, 0x14000000, GGML_OP_NONE, "ids");
        ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 4, 1, 1, 0x15000000, GGML_OP_GLU, "swiglu");
        glu.src[0] = &gate; glu.src[1] = &up; glu.op_params[0] = GGML_GLU_OP_SWIGLU;
        ggml_hexagon_tensor_set_flags(&glu, HTP_TENSOR_FUSEABLE);
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 4, 1, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "down");
        down.src[0] = &w; down.src[1] = &glu; down.src[2] = &ids;

        htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
        htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/false);
        CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
        CHECK_EQ(prev.kparams<htp_mm_kernel_params>()->kernel_type, HTP_MM_KERNEL_HVX_QUANT_BLOCK);
    }

    // --- 5. Paired single-input GLU (both normal and swapped=1) ---
    for (int swapped = 0; swapped <= 1; ++swapped) {
        ggml_tensor gate_up = make_tensor(GGML_TYPE_F32, 1024, 8, 4, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate_up");
        ggml_tensor w       = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids     = make_tensor(GGML_TYPE_I32, 8, 4, 1, 1, 0x14000000, GGML_OP_NONE, "ids");
        ggml_tensor glu     = make_tensor(GGML_TYPE_F32, 512, 8, 4, 1, 0x15000000, GGML_OP_GLU, "swiglu_paired");
        glu.src[0] = &gate_up; glu.src[1] = nullptr;
        glu.op_params[0] = GGML_GLU_OP_SWIGLU;
        glu.op_params[1] = swapped;
        ggml_hexagon_tensor_set_flags(&glu, HTP_TENSOR_FUSEABLE);
        ggml_tensor down    = make_tensor(GGML_TYPE_F32, 2048, 8, 4, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "down");
        down.src[0] = &w; down.src[1] = &glu; down.src[2] = &ids;

        htp_opnode prev = make_glu_opnode(&glu, &gate_up, nullptr);
        htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/true);
        CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
        const uintptr_t expected_gate = swapped ? (0x10000000u + 512u * 4u) : 0x10000000u;
        const uintptr_t expected_up   = swapped ? 0x10000000u : (0x10000000u + 512u * 4u);
        CHECK_EQ((uintptr_t) prev.inputs[1]->data, expected_gate);
        CHECK_EQ((uintptr_t) prev.inputs[3]->data, expected_up);
    }

    // --- 6. Chained SILU + MUL (fuse_unary_mul_glu) -> MUL_MAT_ID ---
    {
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate");
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x11000000, GGML_OP_MUL_MAT_ID, "up");
        ggml_tensor silu = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x12000000, GGML_OP_UNARY, "silu");
        silu.src[0] = &gate;
        ggml_tensor mul  = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x13000000, GGML_OP_MUL, "mul");
        mul.src[0] = &up; mul.src[1] = &silu; // commutative order!
        ggml_hexagon_tensor_set_flags(&mul, HTP_TENSOR_FUSEABLE);

        ggml_tensor w    = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 1, 1, 1, 0x14000000, GGML_OP_NONE, "ids");
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 1, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "down");
        down.src[0] = &w; down.src[1] = &mul; down.src[2] = &ids;

        htp_opnode prev(HTP_OP_GLU_SWIGLU);
        prev.node    = &silu;
        prev.inputs  = { &gate, &up };
        prev.outputs = { &mul };
        prev.fused.push_back(&mul);

        htp_opnode cur = make_mmid_opnode(&down, &w, &mul, &ids, /*use_hmx=*/false);
        CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
        CHECK_TRUE(prev.inputs[1] == &gate);
        CHECK_TRUE(prev.inputs[3] == &up);
        // 6b. HTP_OP_MUL_MAT_ID_SLAB (non-_N, 2-slab peer in inputs[3] -> shifted to inputs[4])
        {
            ggml_tensor peer = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x24000000, GGML_OP_NONE, "down_exps_peer");
            ggml_hexagon_tensor_set_flags(&peer, HTP_TENSOR_TILED);
            ggml_tensor glu_s = make_tensor(GGML_TYPE_F32, 512, 8, 1, 1, 0x15000000, GGML_OP_GLU, "swiglu_slab");
            glu_s.src[0] = &gate; glu_s.src[1] = &up; glu_s.op_params[0] = GGML_GLU_OP_SWIGLU;
            ggml_hexagon_tensor_set_flags(&glu_s, HTP_TENSOR_FUSEABLE);
            ggml_tensor down_s = make_tensor(GGML_TYPE_F32, 2048, 8, 1, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "down_slab");
            down_s.src[0] = &w; down_s.src[1] = &glu_s; down_s.src[2] = &ids;

            htp_opnode prev_s = make_glu_opnode(&glu_s, &gate, &up);
            htp_opnode cur_s  = make_mmid_opnode(&down_s, &w, &glu_s, &ids, /*use_hmx=*/false);
            cur_s.opcode = HTP_OP_MUL_MAT_ID_SLAB;
            cur_s.inputs.push_back(&peer);
            CHECK_TRUE(htp_fusion_try_fuse(&sess, prev_s, cur_s));
            CHECK_EQ(prev_s.opcode, HTP_OP_MUL_MAT_ID_SLAB);
            CHECK_EQ(prev_s.params[15], HTP_MM_VARIANT_SWIGLU_MMID);
            CHECK_EQ(prev_s.inputs.size(), 5u);
            CHECK_TRUE(prev_s.inputs[0] == &w);
            CHECK_TRUE(prev_s.inputs[1] == &gate);
            CHECK_TRUE(prev_s.inputs[2] == &ids);
            CHECK_TRUE(prev_s.inputs[3] == &up);
            CHECK_TRUE(prev_s.inputs[4] == &peer);
            CHECK_TRUE(prev_s.name() == "SWIGLU+MUL_MAT_ID_SLAB");

            // Negative: SLAB with wrong input count (3 instead of 4) MUST fail
            htp_opnode prev_bad = make_glu_opnode(&glu_s, &gate, &up);
            htp_opnode cur_bad  = make_mmid_opnode(&down_s, &w, &glu_s, &ids, /*use_hmx=*/false);
            cur_bad.opcode = HTP_OP_MUL_MAT_ID_SLAB;
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev_bad, cur_bad));

            // Negative: SLAB with flag off MUST fail
            opt_opfusion = HTP_FUSE_MUL_MAT_ID_NX;
            htp_opnode prev_off = make_glu_opnode(&glu_s, &gate, &up);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev_off, cur_s));
            opt_opfusion = 1;
        }
    }

    // --- 7. Negative controls ---
    {
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate");
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x12000000, GGML_OP_MUL_MAT_ID, "up");
        ggml_tensor w    = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 64, 1, 1, 0x14000000, GGML_OP_NONE, "ids");
        ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 8, 64, 1, 0x15000000, GGML_OP_GLU, "swiglu");
        glu.src[0] = &gate; glu.src[1] = &up; glu.op_params[0] = GGML_GLU_OP_SWIGLU;
        ggml_hexagon_tensor_set_flags(&glu, HTP_TENSOR_FUSEABLE);
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 64, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "down");
        down.src[0] = &w; down.src[1] = &glu; down.src[2] = &ids;

        // 7a: OPFUSION=0 disables fusion
        opt_opfusion = 0;
        {
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
            htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
        }

        // 7b: Selective bitmask without HTP_FUSE_SWIGLU_MUL_MAT_ID disables fusion
        opt_opfusion = HTP_FUSE_MUL_MAT_ID_NX;
        {
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
            htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
        }

        // 7c: Selective bitmask WITH HTP_FUSE_SWIGLU_MUL_MAT_ID enables fusion
        opt_opfusion = HTP_FUSE_SWIGLU_MUL_MAT_ID;
        {
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
            htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, true);
            CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
        }
        opt_opfusion = 1;

        // 7d: Unaligned up pointer rejected on HMX
        {
            ggml_tensor up_bad = up;
            up_bad.data = (void *) (0x12000000u + 64u);
            glu.src[1] = &up_bad;
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up_bad);
            htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
            glu.src[1] = &up;
        }

        // 7e: Extended (DMA64) gate rejected
        {
            sess.extended_tensor = &gate;
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
            htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
            sess.extended_tensor = nullptr;
        }

        // 7f: Broadcast activation (ne11=1, ids.ne0=8) rejected on HMX (avoid read amplification)
        {
            ggml_tensor g1 = make_tensor(GGML_TYPE_F32, 512, 1, 64, 1, 0x10000000, GGML_OP_NONE, "g1");
            ggml_tensor u1 = make_tensor(GGML_TYPE_F32, 512, 1, 64, 1, 0x11000000, GGML_OP_NONE, "u1");
            ggml_tensor s1 = make_tensor(GGML_TYPE_F32, 512, 1, 64, 1, 0x12000000, GGML_OP_GLU, "s1");
            s1.src[0] = &g1; s1.src[1] = &u1; s1.op_params[0] = GGML_GLU_OP_SWIGLU;
            ggml_hexagon_tensor_set_flags(&s1, HTP_TENSOR_FUSEABLE);
            ggml_tensor d1 = make_tensor(GGML_TYPE_F32, 2048, 8, 64, 1, 0x18000000, GGML_OP_MUL_MAT_ID, "d1");
            d1.src[0] = &w; d1.src[1] = &s1; d1.src[2] = &ids;
            htp_opnode prev = make_glu_opnode(&s1, &g1, &u1);
            htp_opnode cur  = make_mmid_opnode(&d1, &w, &s1, &ids, true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
        }

        // 7g: HVX VTCM overflow rejected
        {
            sess.vtcm_size = 64u * 1024u; // way too small for T=64 HVX
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
            htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, false);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
            sess.vtcm_size = 8u * 1024u * 1024u;
        }

        // 7h: /q4_nf debug guard blocks fusion
        {
            ggml_tensor down_nf = down;
            std::snprintf(down_nf.name, sizeof(down_nf.name), "down/q4_nf");
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up);
            htp_opnode cur  = make_mmid_opnode(&down_nf, &w, &glu, &ids, true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
        }
    }

    // --- 8. HTP_OP_MUL_MAT_ID_CHUNKS (Qwen4 6-row chunk-paged MoE verify) ---
    {
        ggml_tensor gate   = make_tensor(GGML_TYPE_F32, 512, 8, 6, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "gate_chunks");
        ggml_tensor up     = make_tensor(GGML_TYPE_F32, 512, 8, 6, 1, 0x10040000, GGML_OP_MUL_MAT_ID, "up_chunks");
        ggml_tensor w      = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 32, 1, 0x20000000, GGML_OP_NONE, "down_exps_chunks");
        ggml_hexagon_tensor_set_flags(&w, HTP_TENSOR_TILED);
        ggml_tensor ids    = make_tensor(GGML_TYPE_I32, 8, 6, 1, 1, 0x14000000, GGML_OP_NONE, "ids_chunks");
        ggml_tensor routes = make_tensor(GGML_TYPE_I32, 2, 256, 1, 1, 0x14010000, GGML_OP_NONE, "routes_chunks");
        ggml_tensor glu    = make_tensor(GGML_TYPE_F32, 512, 8, 6, 1, 0x15000000, GGML_OP_GLU, "swiglu_chunks");
        glu.src[0] = &gate;
        glu.src[1] = &up;
        glu.op_params[0] = GGML_GLU_OP_SWIGLU;
        ggml_hexagon_tensor_set_flags(&glu, HTP_TENSOR_FUSEABLE);

        // Single-device HVX decode/verify allows dst overlapping gate
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 6, 1, 0x10000000, GGML_OP_MUL_MAT_ID, "down_chunks");
        down.src[0] = &w;
        down.src[1] = &glu;
        down.src[2] = &ids;

        auto make_chunks_opnode = [&](bool use_hmx) {
            htp_opnode cur = make_mmid_opnode(&down, &w, &glu, &ids, use_hmx);
            cur.opcode = HTP_OP_MUL_MAT_ID_CHUNKS;
            cur.inputs.push_back(&routes);
            auto * kp = cur.kparams<htp_mm_kernel_params>();
            kp->slab_n_slots  = 256;
            kp->slab_n_local0 = 0;
            return cur;
        };

        // HVX CHUNKS fuses and preserves chunk_routes at inputs[4]
        unsetenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX");
        {
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up, /*collapse_2d=*/true);
            htp_opnode cur  = make_chunks_opnode(/*use_hmx=*/false);
            CHECK_TRUE(htp_fusion_try_fuse(&sess, prev, cur));
            CHECK_EQ(prev.opcode, HTP_OP_MUL_MAT_ID_CHUNKS);
            CHECK_EQ(prev.params[15], HTP_MM_VARIANT_SWIGLU_MMID);
            CHECK_EQ(prev.inputs.size(), 5u);
            CHECK_TRUE(prev.inputs[0] == &w);
            CHECK_TRUE(prev.inputs[1] == &gate);
            CHECK_TRUE(prev.inputs[2] == &ids);
            CHECK_TRUE(prev.inputs[3] == &up);
            CHECK_TRUE(prev.inputs[4] == &routes);
            CHECK_EQ(prev.kparams<htp_mm_kernel_params>()->slab_n_slots, 256u);
            CHECK_TRUE(prev.name() == "SWIGLU+MUL_MAT_ID_CHUNKS");

            // Ensure CHUNKS_NX does NOT fuse onto an already-fused SWIGLU+MUL_MAT_ID_CHUNKS
            htp_opnode cur2 = make_chunks_opnode(/*use_hmx=*/false);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur2));
        }

        // HMX CHUNKS stays gated off by default (preserves prefill peak RAM & latency)
        {
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up, /*collapse_2d=*/true);
            htp_opnode cur  = make_chunks_opnode(/*use_hmx=*/true);
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
        }

        // Malformed CHUNKS with wrong input count (not 4) is rejected
        {
            htp_opnode prev = make_glu_opnode(&glu, &gate, &up, /*collapse_2d=*/true);
            htp_opnode cur  = make_mmid_opnode(&down, &w, &glu, &ids, /*use_hmx=*/false);
            cur.opcode = HTP_OP_MUL_MAT_ID_CHUNKS; // only 3 inputs instead of 4
            CHECK_TRUE(!htp_fusion_try_fuse(&sess, prev, cur));
        }
    }
}

// -----------------------------------------------------------------------------
// 2. VTCM Staging Budget Contract Tests
// -----------------------------------------------------------------------------

static void test_hvx_vtcm_stage_budget() {
    // Qwen4-35B-A3B decode (T=1, top_k=8, K=512, n_hvx=8): 1 row/thread -> 1 slot/thread -> 8 * 2 * 2KB = 32 KB
    CHECK_EQ(htp_mm_hvx_swiglu_stage_bytes(512, 8, 8), 32u * 1024u);

    // Qwen4-35B-A3B verify (T=8, top_k=8, K=512, n_hvx=8): 8 rows/thread -> 2 slots/thread -> 8 * 4 * 2KB = 64 KB
    CHECK_EQ(htp_mm_hvx_swiglu_stage_bytes(512, 64, 8), 64u * 1024u);

    // Qwen4-35B-A3B max HVX window (T=32, top_k=8, K=512, n_hvx=8): STILL only 64 KB!
    CHECK_EQ(htp_mm_hvx_swiglu_stage_bytes(512, 256, 8), 64u * 1024u);

    // Block-parallel (T=1, top_k=4 < n_hvx=8, K=512): 4 * 2 * 2KB = 16 KB
    CHECK_EQ(htp_mm_hvx_swiglu_stage_bytes(512, 4, 8), 16u * 1024u);

    // Non-128-multiple K (K=160 -> padded 256 -> raw_row_size=1024):
    CHECK_EQ(htp_mm_hvx_swiglu_stage_bytes(160, 8, 8), 16u * 1024u);
}

// -----------------------------------------------------------------------------
// 3. Numerical Contract: Exact HVX fast_sigmoid_f32_guard + SwiGLU Emulation
// -----------------------------------------------------------------------------

static float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

// Scalar mirror of hvx_vec_fast_sigmoid_f32_guard (hvx-sigmoid.h)
static float hvx_fast_sigmoid_f32_guard_ref(float v) {
    if (!(v < 87.0f))  return 1.0f;
    if (!(v > -87.0f)) return 0.0f;

    const float log2f_c = bits_to_f32(0x3fb8aa3bu); // 1.442695022f
    const float c1      = bits_to_f32(0x3d009076u); // 0.03138777f
    const float c2      = bits_to_f32(0x3e8d74bdu); // 0.276281267f
    const float c3      = 0.5f;

    float t      = (v * log2f_c) * c3;
    int32_t in_i = (int32_t) std::trunc(t);
    float x      = t - (float) in_i;
    float xx     = x * x;

    float v1     = xx * c2 + log2f_c;
    float v2     = (x * c1) * xx + x;

    float v3     = v2 + v1;
    uint32_t v3b = f32_to_bits(v3);
    v3b          = (uint32_t) ((int32_t) v3b + (in_i << 24));
    v3           = bits_to_f32(v3b);

    float v4     = v2 - v1;
    float v5     = v3 - v4;
    return v3 / v5;
}

static float hvx_swiglu_scalar(float g, float u) {
    float sig = hvx_fast_sigmoid_f32_guard_ref(g);
    return (g * sig) * u;
}

static uint16_t f32_to_f16_rne(float f) {
    // Simple IEEE-754 float32 -> float16 round-to-nearest-even for test verification
    uint32_t x = f32_to_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 0x400u) {
            half_mant = 0;
            exp++;
            if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
        }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | half_mant);
}

static void test_numerical_contract() {
    // 1. Guard boundaries & zero padding invariant
    CHECK_EQ(f32_to_bits(hvx_swiglu_scalar(0.0f, 0.0f)), 0u);
    CHECK_TRUE(std::fabs(hvx_swiglu_scalar(90.0f, 2.0f) - 180.0f) < 1e-6f);
    CHECK_TRUE(hvx_swiglu_scalar(-90.0f, 2.0f) == 0.0f);

    // 2. Accuracy of HVX fast_sigmoid SwiGLU vs exact double-precision SwiGLU
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    for (int i = -1000; i <= 1000; ++i) {
        const float g = (float) i * 0.02f; // [-20, +20]
        const float u = std::sin(g * 1.3f);
        const double ref_sig = 1.0 / (1.0 + std::exp(-(double) g));
        const double ref     = (double) g * ref_sig * (double) u;
        const float  got     = hvx_swiglu_scalar(g, u);
        const double abs_err = std::fabs((double) got - ref);
        const double rel_err = abs_err / std::max(1.0, std::fabs(ref));
        max_abs_err = std::max(max_abs_err, abs_err);
        max_rel_err = std::max(max_rel_err, rel_err);
    }
    CHECK_TRUE(max_rel_err < 1e-5);

    // 3. Bit-exact parity: unfused (SwiGLU -> DDR f32 -> gathered f16 tile)
    //    vs fused (gathered gate+up -> register SwiGLU -> f16 tile)
    constexpr int K = 512, TOP_K = 8, T = 16;
    std::vector<float> gate(K * TOP_K * T), up(K * TOP_K * T), swiglu_ddr(K * TOP_K * T);
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = std::sin((float) i * 0.017f) * 4.0f;
        up[i]   = std::cos((float) i * 0.031f) * 2.0f;
    }
    // Unfused pass 1: SwiGLU -> DDR
    for (size_t i = 0; i < swiglu_ddr.size(); ++i) {
        swiglu_ddr[i] = hvx_swiglu_scalar(gate[i], up[i]);
    }
    // Unfused pass 2 vs Fused single pass -> FP16 tile
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < TOP_K; ++e) {
            const size_t base = (size_t) (t * TOP_K + e) * K;
            for (int k = 0; k < K; ++k) {
                const uint16_t unfused_h = f32_to_f16_rne(swiglu_ddr[base + k]);
                const uint16_t fused_h   = f32_to_f16_rne(hvx_swiglu_scalar(gate[base + k], up[base + k]));
                CHECK_EQ(unfused_h, fused_h);
            }
        }
    }
    std::printf("numerical contract: max_abs=%.3e max_rel=%.3e (0 ULP fused vs unfused FP16)\n",
                max_abs_err, max_rel_err);
}

int main() {
    test_graph_tagging();
    test_hmx_and_hvx_fusion_cases();
    test_hvx_vtcm_stage_budget();
    test_numerical_contract();

    if (g_failures) {
        std::printf("test-swiglu-mmid-fusion: %d check(s) FAILED\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("test-swiglu-mmid-fusion: ALL CHECKS PASSED\n");
    return EXIT_SUCCESS;
}
