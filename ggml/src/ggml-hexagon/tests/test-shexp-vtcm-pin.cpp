// Host C++17 unit test for:
//   #4 Shared Expert / Dense FFN fusions:
//      - MUL_MAT_NX(up, gate) + SWIGLU -> HTP_MM_VARIANT_NX_SWIGLU
//      - NX_SWIGLU + MUL_MAT(down)     -> HTP_MM_VARIANT_FFN_SWIGLU
//      - FFN_SWIGLU + MUL_MAT(sgate)+SIGMOID -> HTP_MM_VARIANT_FFN_SWIGLU_SGATE (5 ops -> 1 op)
//      - Standalone SWIGLU + MUL_MAT   -> HTP_MM_VARIANT_SWIGLU_MM (HVX m=1..3 & HMX fallback)
//      - Standalone MUL_MAT + SIGMOID  -> HTP_MM_VARIANT_SIGMOID
//   #5 Inter-Op VTCM transient pinning (htp-vtcm-pin.h + htp-dcache.h bypass)

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp/htp-dcache.h"
#include "htp/htp-vtcm-pin.h"
#include "htp/matmul-ops.h"
#include "htp/unary-ops.h"

// Minimal host session mock matching test-swiglu-mmid-fusion.cpp
struct ggml_hexagon_session {
    uint32_t n_hvx      = 8;
    uint32_t n_hmx      = 1;
    uint32_t mdev_count = 1; // A session without peers still includes its local HTP.
    size_t   vtcm_size  = 8 * 1024 * 1024;
    const ggml_tensor * extended_tensor = nullptr;
};

int opt_verbose = 0;
uint64_t opt_opfusion = 1;
int opt_vtcm_pin = 1;
int opt_fuse_wnorm = 1;
int opt_mm_select = 2;
int opt_arch = 81;
int opt_mm_dense_hvx_max_rows = -1;
int opt_fa_select = 1;
int opt_fa_split = 0;
int opt_li_select = 1;
int opt_gdn_select = 1;
int opt_ar_select = 1;
int opt_ar_scatter = 0;
int opt_opbatch = 1024;
int opt_opqueue = 16;
int opt_optrace = 0;
int opt_oppoll = 0;
int opt_rt_repack = 0;

uint32_t htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
size_t   htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
const char * htp_session_name(const ggml_hexagon_session * s) { (void)s; return "HTP0"; }
bool htp_session_tensor_is_extended(const ggml_hexagon_session * s, const ggml_tensor * t) {
    return s && s->extended_tensor && t == s->extended_tensor;
}
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }

// Stub kparams solvers needed by htp-fusion.cpp link
bool htp_kparams_solve_mmnx(const ggml_hexagon_session * sess, const ggml_tensor * src0, const ggml_tensor * act,
                            int32_t n_weights, struct htp_mm_kernel_params * kp) {
    memset(kp, 0, sizeof(*kp));
    const int64_t m = act->ne[1] * act->ne[2] * act->ne[3];
    kp->n_hvx = (uint8_t) sess->n_hvx;
    kp->n_weights = (uint8_t) n_weights;
    kp->tile_size = htp_tensor_get_tile_size(src0->type);
    kp->aligned_tile_size = htp_tensor_get_tile_padded_size(src0->type);
    if (sess->n_hmx > 0 && m >= 4) {
        kp->kernel_type = HTP_MM_KERNEL_HMX_2D;
        kp->n_hmx = 1;
        kp->pipeline = 1;
        kp->m_chunk = (int32_t) hex_align_up((size_t) m, 32);
        kp->n_chunk = (int32_t) std::min<int64_t>(src0->ne[1], 512);
        kp->n_act_hvx = (uint8_t) sess->n_hvx;
        kp->vtcm_size = 2 * 1024 * 1024;
    } else {
        kp->kernel_type = HTP_MM_KERNEL_HVX_QUANT_ROW;
        kp->n_hmx = 0;
        kp->n_prefetch = 2;
        kp->act_row_size = (int32_t) htp_mm_tiled_act_row_size(src0->type, (uint32_t) act->ne[0]);
        kp->vtcm_size = 512 * 1024;
    }
    return true;
}
bool htp_kparams_solve_mmidnx(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int32_t, struct htp_mm_kernel_params *) { return false; }
bool htp_kparams_solve_matmul_add(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_mm_kernel_params *) { return false; }
bool htp_kparams_solve_allreduce(const ggml_hexagon_session *, const ggml_tensor *, uint32_t, uint32_t, bool, bool, bool, struct htp_allreduce_kernel_params *) { return false; }
bool htp_kparams_solve_rms_norm_mul(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_unary_kernel_params *) { return false; }
bool htp_kparams_solve_rms_norm_mul_add(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_unary_kernel_params *) { return false; }
bool htp_kparams_solve_repeat_get_rows(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_mean_pool(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, uint32_t, float, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_expand_add(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_transpose(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_get_rows_head_split_f16(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_get_rows_kernel_params *) { return false; }
bool htp_kparams_solve_lightning_indexer_ex(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, uint8_t, struct htp_lid_kernel_params *) { return false; }
bool htp_kparams_solve_unary_mul_glu(const ggml_hexagon_session *, uint32_t, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_glu_kernel_params *) { return false; }
bool htp_kparams_solve_top_k_mask(const ggml_hexagon_session *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, struct htp_top_k_mask_kernel_params *, bool) { return false; }
bool htp_matmul_can_collapse(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
bool htp_rows_stride(const int64_t * ne, const size_t * nb, size_t * stride) { (void)ne; *stride = nb[1]; return true; }
ggml_tensor htp_tensor_collapse_rows(const ggml_tensor * t) { return *t; }
bool htp_kparams_solve(const ggml_hexagon_session *, htp_opnode &) { return false; }
bool htp_kparams_solve(const ggml_hexagon_session *, const ggml_tensor *, void *) { return false; }
void htp_opnode_collapse(const ggml_hexagon_session *, htp_opnode &) {}

// ggml helpers needed by htp-fusion.cpp
bool ggml_is_contiguous(const ggml_tensor * t) {
    return t->nb[0] == ggml_type_size(t->type) &&
           t->nb[1] == (size_t) (t->ne[0] / ggml_blck_size(t->type)) * t->nb[0];
}
bool ggml_are_same_shape(const ggml_tensor * a, const ggml_tensor * b) {
    return a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] && a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3];
}
bool ggml_are_same_stride(const ggml_tensor * a, const ggml_tensor * b) {
    return a->nb[0] == b->nb[0] && a->nb[1] == b->nb[1] && a->nb[2] == b->nb[2] && a->nb[3] == b->nb[3];
}
size_t ggml_nbytes(const ggml_tensor * t) {
    return (size_t) (t->ne[0] / ggml_blck_size(t->type)) * ggml_type_size(t->type) *
           (size_t) t->ne[1] * (size_t) t->ne[2] * (size_t) t->ne[3];
}
size_t ggml_type_size(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return 4;
        case GGML_TYPE_F16:  return 2;
        case GGML_TYPE_I32:  return 4;
        case GGML_TYPE_Q4_0: return 18;
        case GGML_TYPE_Q4_K: return 144;
        case GGML_TYPE_Q6_K: return 210;
        case GGML_TYPE_Q2_K: return 84;
        default: return 4;
    }
}
int64_t ggml_blck_size(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_I32:  return 1;
        case GGML_TYPE_Q4_0: return 32;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q2_K: return 256;
        default: return 1;
    }
}
bool ggml_is_quantized(ggml_type type) { return ggml_blck_size(type) > 1; }
enum ggml_unary_op ggml_get_unary_op(const ggml_tensor * t) { return (enum ggml_unary_op) t->op_params[0]; }
enum ggml_glu_op ggml_get_glu_op(const ggml_tensor * t) { return (enum ggml_glu_op) t->op_params[0]; }
const char * ggml_op_name(enum ggml_op op) { (void)op; return "OP"; }
const char * ggml_op_desc(const ggml_tensor * t) { (void)t; return "OP"; }
const char * ggml_type_name(enum ggml_type type) { (void)type; return "TYPE"; }
bool ggml_is_view(const ggml_tensor * t) { return ggml_impl_is_view(t); }
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_COMPUTE; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "BUF"; }
bool ggml_is_permuted(const ggml_tensor *) { return false; }
bool ggml_is_contiguous_rows(const ggml_tensor * t) { return ggml_is_contiguous(t); }
int64_t ggml_nelements(const ggml_tensor * t) { return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]; }
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "GGML_ABORT %s:%d %s\n", file, line, fmt);
    std::abort();
}
void ggml_log_internal(ggml_log_level, const char *, ...) {}
struct ggml_hexagon_slab_meta;
bool ggml_hexagon_slab_meta_get(const ggml_tensor *, ggml_hexagon_slab_meta *) { return false; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return false; }
bool htp_matmul_add_can_collapse(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
bool ggml_is_empty(const ggml_tensor * t) { return ggml_nelements(t) == 0; }
bool htp_session_has_capability(const ggml_hexagon_session *, uint32_t) { return false; }

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); g_fail++; } \
} while (0)

static ggml_tensor make_tensor(ggml_type type, int64_t ne0, int64_t ne1, uintptr_t addr, uint32_t hex_flags = 0, ggml_op op = GGML_OP_NONE) {
    ggml_tensor t {};
    t.type  = type;
    t.op    = op;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = 1; t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = (size_t) (ne0 / ggml_blck_size(type)) * t.nb[0];
    t.nb[2] = t.nb[1] * (size_t) ne1;
    t.nb[3] = t.nb[2];
    t.data  = (void *) addr;
    t.extra = (void *) (uintptr_t) hex_flags;
    return t;
}

static htp_opnode make_mm_node(const ggml_hexagon_session & sess, ggml_tensor * w, ggml_tensor * x, ggml_tensor * dst, bool use_hmx) {
    dst->op = GGML_OP_MUL_MAT;
    dst->src[0] = w;
    dst->src[1] = x;
    htp_opnode op;
    op.opcode  = HTP_OP_MUL_MAT;
    op.node    = dst;
    op.inputs  = { w, x };
    op.outputs = { dst };
    htp_mm_kernel_params kp {};
    kp.n_hvx = (uint8_t) sess.n_hvx;
    kp.tile_size = htp_tensor_get_tile_size(w->type);
    kp.aligned_tile_size = htp_tensor_get_tile_padded_size(w->type);
    if (use_hmx) {
        kp.kernel_type = HTP_MM_KERNEL_HMX_2D;
        kp.n_hmx = 1;
        kp.pipeline = 1;
        kp.m_chunk = (int32_t) hex_align_up((size_t) x->ne[1], 32);
        kp.n_chunk = (int32_t) std::min<int64_t>(w->ne[1], 512);
        kp.n_act_hvx = (uint8_t) sess.n_hvx;
        kp.vtcm_size = 2 * 1024 * 1024;
    } else {
        kp.kernel_type = (w->type == GGML_TYPE_F32) ? HTP_MM_KERNEL_HVX_F32_F32_VTCM : HTP_MM_KERNEL_HVX_QUANT_ROW;
        kp.n_hmx = 0;
        kp.n_prefetch = 2;
        kp.act_row_size = (w->type == GGML_TYPE_F32) ? (int32_t) (x->ne[0] * 4)
                                                     : (int32_t) htp_mm_tiled_act_row_size(w->type, (uint32_t) x->ne[0]);
        kp.vtcm_size = 512 * 1024;
    }
    op.set_kparams(kp);
    return op;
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

static void test_shexp_6op_to_1op_hmx() {
    ggml_hexagon_session sess; // 8 MiB VTCM, 8 HVX, 1 HMX, single-HTP
    // Exact Qwen4/Qwen3.5 Shared Expert shapes: K=2048, N_ff=512, D=2048, M=6
    // Heterogeneous quant: up/gate=Q4_K, down=Q6_K, gate_inp=F32!
    ggml_tensor cur        = make_tensor(GGML_TYPE_F32,  2048, 6,    0x10000000);
    ggml_tensor up_w       = make_tensor(GGML_TYPE_Q4_K, 2048, 512,  0x20000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_tensor gate_w     = make_tensor(GGML_TYPE_Q4_K, 2048, 512,  0x21000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_tensor down_w     = make_tensor(GGML_TYPE_Q6_K, 512,  2048, 0x22000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_tensor sgate_w    = make_tensor(GGML_TYPE_F32,  2048, 1,    0x23000000, HTP_TENSOR_WEIGHT);

    ggml_tensor up_out     = make_tensor(GGML_TYPE_F32,  512,  6,    0x11000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor gate_out   = make_tensor(GGML_TYPE_F32,  512,  6,    0x12000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor sw_out     = make_tensor(GGML_TYPE_F32,  512,  6,    0x13000000, HTP_TENSOR_FUSEABLE, GGML_OP_GLU);
    sw_out.src[0] = &gate_out;
    sw_out.src[1] = &up_out;
    ggml_tensor ffn_out    = make_tensor(GGML_TYPE_F32,  2048, 6,    0x14000000);
    ggml_tensor sg_raw     = make_tensor(GGML_TYPE_F32,  1,    6,    0x15000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor sg_out     = make_tensor(GGML_TYPE_F32,  1,    6,    0x16000000, 0, GGML_OP_UNARY);
    sg_out.src[0] = &sg_raw;

    htp_opnode op_up   = make_mm_node(sess, &up_w,   &cur, &up_out,   true);
    htp_opnode op_gate = make_mm_node(sess, &gate_w, &cur, &gate_out, true);

    htp_opnode op_sw;
    op_sw.opcode  = HTP_OP_GLU_SWIGLU;
    op_sw.node    = &sw_out;
    op_sw.inputs  = { &gate_out, &up_out };
    op_sw.outputs = { &sw_out };

    htp_opnode op_dn = make_mm_node(sess, &down_w,  &sw_out, &ffn_out, true);
    htp_opnode op_sg = make_mm_node(sess, &sgate_w, &cur,    &sg_raw,  false);

    htp_opnode op_sig;
    op_sig.opcode  = HTP_OP_UNARY_SIGMOID;
    op_sig.node    = &sg_out;
    op_sig.inputs  = { &sg_raw };
    op_sig.outputs = { &sg_out };

    std::vector<htp_opnode> batch;
    run_try_fuse_seq(sess, batch, op_up);
    run_try_fuse_seq(sess, batch, op_gate);
    CHECK(batch.size() == 1 && batch[0].opcode == HTP_OP_MUL_MAT_NX, "up+gate fuse into MUL_MAT_NX");

    run_try_fuse_seq(sess, batch, op_sw);
    CHECK(batch.size() == 1 && batch[0].params[15] == HTP_MM_VARIANT_NX_SWIGLU, "NX+SWIGLU -> NX_SWIGLU");
    // Canonical order: src[0]=gate_w, src[1]=up_w even though up_w came first!
    CHECK(batch[0].inputs[0] == &gate_w && batch[0].inputs[1] == &up_w, "NX_SWIGLU canonicalizes gate_w/up_w order");

    run_try_fuse_seq(sess, batch, op_dn);
    CHECK(batch.size() == 1 && batch[0].params[15] == HTP_MM_VARIANT_FFN_SWIGLU, "NX_SWIGLU+down -> FFN_SWIGLU");

    run_try_fuse_seq(sess, batch, op_sg);
    CHECK(batch.size() == 2, "sg_raw queued as op #2");

    run_try_fuse_seq(sess, batch, op_sig);
    CHECK(batch.size() == 1 && batch[0].opcode == HTP_OP_MUL_MAT_NX &&
          batch[0].params[15] == HTP_MM_VARIANT_FFN_SWIGLU_SGATE, "6 GGML ops (5 HTP ops) collapse to 1 FFN_SWIGLU_SGATE op");
    CHECK(batch[0].inputs.size() == 5 && batch[0].outputs.size() == 2, "FFN_SWIGLU_SGATE has 5 inputs & 2 outputs");
    CHECK(batch[0].inputs[0] == &gate_w && batch[0].inputs[1] == &up_w &&
          batch[0].inputs[2] == &down_w && batch[0].inputs[3] == &cur && batch[0].inputs[4] == &sgate_w,
          "FFN_SWIGLU_SGATE input order exact");
    CHECK(batch[0].outputs[0] == &ffn_out && batch[0].outputs[1] == &sg_out, "FFN_SWIGLU_SGATE output order exact");
    const auto * kp = batch[0].kparams<htp_mm_kernel_params>();
    CHECK(kp->down_tile_size == HTP_TENSOR_TILE_SIZE_Q6_K && kp->down_n_chunk > 0 && (size_t) kp->vtcm_size <= sess.vtcm_size,
          "FFN_SWIGLU_SGATE solves heterogeneous Q4_K+Q6_K VTCM budget cleanly");
    std::printf("PASS: test_shexp_6op_to_1op_hmx (5 HTP ops -> 1 op, vtcm=%.2f MiB, nc_up=%d nc_dn=%d)\n",
                (double) kp->vtcm_size / (1024.0 * 1024.0), kp->n_chunk, kp->down_n_chunk);
}

static void test_hvx_decode_and_prefill_guards() {
    ggml_hexagon_session sess;

    // Case A: HVX decode M=2 (n_hmx=0): up+gate=MUL_MAT_NX, SWIGLU+down=SWIGLU_MM, sgate+sig=SIGMOID (5 -> 3 ops)
    ggml_tensor cur     = make_tensor(GGML_TYPE_F32,  2048, 2,    0x10000000);
    ggml_tensor up_w    = make_tensor(GGML_TYPE_Q4_K, 2048, 512,  0x20000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_tensor gate_w  = make_tensor(GGML_TYPE_Q4_K, 2048, 512,  0x21000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_tensor down_w  = make_tensor(GGML_TYPE_Q4_K, 512,  2048, 0x22000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
    ggml_tensor sgate_w = make_tensor(GGML_TYPE_F32,  2048, 1,    0x23000000, HTP_TENSOR_WEIGHT);
    ggml_tensor up_out  = make_tensor(GGML_TYPE_F32,  512,  2,    0x11000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor gt_out  = make_tensor(GGML_TYPE_F32,  512,  2,    0x12000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor sw_out  = make_tensor(GGML_TYPE_F32,  512,  2,    0x13000000, HTP_TENSOR_FUSEABLE, GGML_OP_GLU);
    sw_out.src[0] = &gt_out; sw_out.src[1] = &up_out;
    ggml_tensor ffn_out = make_tensor(GGML_TYPE_F32,  2048, 2,    0x14000000);
    ggml_tensor sg_raw  = make_tensor(GGML_TYPE_F32,  1,    2,    0x15000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor sg_out  = make_tensor(GGML_TYPE_F32,  1,    2,    0x16000000, 0, GGML_OP_UNARY);
    sg_out.src[0] = &sg_raw;

    std::vector<htp_opnode> batch;
    run_try_fuse_seq(sess, batch, make_mm_node(sess, &up_w,   &cur, &up_out, false));
    run_try_fuse_seq(sess, batch, make_mm_node(sess, &gate_w, &cur, &gt_out, false));
    htp_opnode op_sw; op_sw.opcode = HTP_OP_GLU_SWIGLU; op_sw.node = &sw_out; op_sw.inputs = {&gt_out, &up_out}; op_sw.outputs = {&sw_out};
    run_try_fuse_seq(sess, batch, op_sw);
    run_try_fuse_seq(sess, batch, make_mm_node(sess, &down_w, &sw_out, &ffn_out, false));
    run_try_fuse_seq(sess, batch, make_mm_node(sess, &sgate_w, &cur, &sg_raw, false));
    htp_opnode op_sig; op_sig.opcode = HTP_OP_UNARY_SIGMOID; op_sig.node = &sg_out; op_sig.inputs = {&sg_raw}; op_sig.outputs = {&sg_out};
    run_try_fuse_seq(sess, batch, op_sig);

    CHECK(batch.size() == 3, "HVX M=2 collapses 5 HTP ops -> 3 ops");
    CHECK(batch[0].opcode == HTP_OP_MUL_MAT_NX && batch[0].params[15] == HTP_MM_VARIANT_NONE, "op0 is HVX MUL_MAT_NX");
    CHECK(batch[1].opcode == HTP_OP_MUL_MAT && batch[1].params[15] == HTP_MM_VARIANT_SWIGLU_MM &&
          batch[1].inputs.size() == 4 && batch[1].inputs[2] == nullptr && batch[1].inputs[3] == &up_out,
          "op1 is HVX SWIGLU_MM with up in src[3] and src[2]==nullptr");
    CHECK(batch[2].opcode == HTP_OP_MUL_MAT && batch[2].params[15] == HTP_MM_VARIANT_SIGMOID, "op2 is HVX MUL_MAT+SIGMOID");

    // Case B: Prefill M=128 (>32) must fuse NX_SWIGLU + SIGMOID, and NOT fuse FFN_SWIGLU (avoids 4x weight re-read)
    ggml_tensor p_cur  = make_tensor(GGML_TYPE_F32, 2048, 128, 0x10000000);
    ggml_tensor p_up   = make_tensor(GGML_TYPE_F32, 512,  128, 0x11000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor p_gt   = make_tensor(GGML_TYPE_F32, 512,  128, 0x12000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor p_sw   = make_tensor(GGML_TYPE_F32, 512,  128, 0x13000000, HTP_TENSOR_FUSEABLE, GGML_OP_GLU);
    p_sw.src[0] = &p_gt; p_sw.src[1] = &p_up;
    ggml_tensor p_ffn  = make_tensor(GGML_TYPE_F32, 2048, 128, 0x14000000);
    ggml_tensor p_sgr  = make_tensor(GGML_TYPE_F32, 1,    128, 0x15000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor p_sg   = make_tensor(GGML_TYPE_F32, 1,    128, 0x16000000, 0, GGML_OP_UNARY);
    p_sg.src[0] = &p_sgr;

    std::vector<htp_opnode> pbatch;
    run_try_fuse_seq(sess, pbatch, make_mm_node(sess, &up_w,   &p_cur, &p_up, true));
    run_try_fuse_seq(sess, pbatch, make_mm_node(sess, &gate_w, &p_cur, &p_gt, true));
    htp_opnode pop_sw; pop_sw.opcode = HTP_OP_GLU_SWIGLU; pop_sw.node = &p_sw; pop_sw.inputs = {&p_gt, &p_up}; pop_sw.outputs = {&p_sw};
    run_try_fuse_seq(sess, pbatch, pop_sw);
    run_try_fuse_seq(sess, pbatch, make_mm_node(sess, &down_w,  &p_sw,  &p_ffn, true));
    run_try_fuse_seq(sess, pbatch, make_mm_node(sess, &sgate_w, &p_cur, &p_sgr, false));
    htp_opnode pop_sig; pop_sig.opcode = HTP_OP_UNARY_SIGMOID; pop_sig.node = &p_sg; pop_sig.inputs = {&p_sgr}; pop_sig.outputs = {&p_sg};
    run_try_fuse_seq(sess, pbatch, pop_sig);

    CHECK(pbatch.size() == 3, "Prefill M=128 collapses 5 HTP ops -> 3 ops (NX_SWIGLU + MUL_MAT + SIGMOID)");
    CHECK(pbatch[0].params[15] == HTP_MM_VARIANT_NX_SWIGLU, "Prefill op0 is NX_SWIGLU");
    CHECK(pbatch[1].opcode == HTP_OP_MUL_MAT && pbatch[1].params[15] == HTP_MM_VARIANT_NONE, "Prefill op1 keeps separate down MUL_MAT");
    CHECK(pbatch[2].opcode == HTP_OP_MUL_MAT && pbatch[2].params[15] == HTP_MM_VARIANT_SIGMOID, "Prefill op2 is MUL_MAT+SIGMOID");

    // Case C: Multi-device (mdev.count == 2) blocks FFN_SWIGLU
    sess.mdev_count = 2;
    ggml_tensor m_cur  = make_tensor(GGML_TYPE_F32, 2048, 6, 0x10000000);
    ggml_tensor m_up   = make_tensor(GGML_TYPE_F32, 512,  6, 0x11000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor m_gt   = make_tensor(GGML_TYPE_F32, 512,  6, 0x12000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor m_sw   = make_tensor(GGML_TYPE_F32, 512,  6, 0x13000000, HTP_TENSOR_FUSEABLE, GGML_OP_GLU);
    m_sw.src[0] = &m_gt; m_sw.src[1] = &m_up;
    ggml_tensor m_ffn  = make_tensor(GGML_TYPE_F32, 2048, 6, 0x14000000);
    std::vector<htp_opnode> mbatch;
    run_try_fuse_seq(sess, mbatch, make_mm_node(sess, &up_w, &m_cur, &m_up, true));
    run_try_fuse_seq(sess, mbatch, make_mm_node(sess, &gate_w, &m_cur, &m_gt, true));
    htp_opnode mop_sw; mop_sw.opcode = HTP_OP_GLU_SWIGLU; mop_sw.node = &m_sw; mop_sw.inputs = {&m_gt, &m_up}; mop_sw.outputs = {&m_sw};
    run_try_fuse_seq(sess, mbatch, mop_sw);
    run_try_fuse_seq(sess, mbatch, make_mm_node(sess, &down_w, &m_sw, &m_ffn, true));
    CHECK(mbatch.size() == 2 && mbatch[0].params[15] == HTP_MM_VARIANT_NX_SWIGLU, "mdev>1 safely declines FFN_SWIGLU");

    // Case D: F32 / BF16 weights rejected by fuse_ffn_swiglu_down (div-by-zero tile_k guard)
    sess.mdev_count = 1;
    ggml_tensor f32_down_w = make_tensor(GGML_TYPE_F32, 512, 2048, 0x03500000, HTP_TENSOR_TILED);
    ggml_tensor d_cur = make_tensor(GGML_TYPE_F32, 2048, 6, 0x10000000);
    ggml_tensor d_up  = make_tensor(GGML_TYPE_F32, 512,  6, 0x11000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor d_gt  = make_tensor(GGML_TYPE_F32, 512,  6, 0x12000000, HTP_TENSOR_FUSEABLE);
    ggml_tensor d_sw  = make_tensor(GGML_TYPE_F32, 512,  6, 0x13000000, HTP_TENSOR_FUSEABLE, GGML_OP_GLU);
    d_sw.src[0] = &d_gt; d_sw.src[1] = &d_up;
    ggml_tensor d_ffn = make_tensor(GGML_TYPE_F32, 2048, 6, 0x14000000);
    std::vector<htp_opnode> dbatch;
    run_try_fuse_seq(sess, dbatch, make_mm_node(sess, &up_w, &d_cur, &d_up, true));
    run_try_fuse_seq(sess, dbatch, make_mm_node(sess, &gate_w, &d_cur, &d_gt, true));
    htp_opnode dop_sw; dop_sw.opcode = HTP_OP_GLU_SWIGLU; dop_sw.node = &d_sw; dop_sw.inputs = {&d_gt, &d_up}; dop_sw.outputs = {&d_sw};
    run_try_fuse_seq(sess, dbatch, dop_sw);
    htp_opnode dop_dn = make_mm_node(sess, &f32_down_w, &d_sw, &d_ffn, true);
    run_try_fuse_seq(sess, dbatch, dop_dn);
    CHECK(dbatch.size() == 2 && dbatch[0].params[15] == HTP_MM_VARIANT_NX_SWIGLU,
          "fuse_ffn_swiglu_down rejects F32 down weight cleanly");

    // Case E: Wide multi-chunk dense FFN (e.g. DFlash2 K=2048, n_ff=6144 > n_chunk=512, D=2048, M=6)
    // fuses into pipelined multi-chunk NX_SWIGLU (reserving 4 output slots in VTCM) while
    // keeping FFN_SWIGLU declined so down_proj runs as plain DMA-pipelined MUL_MAT.
    {
        ggml_tensor w_cur  = make_tensor(GGML_TYPE_F32,  2048, 6,    0x10000000);
        ggml_tensor w_up   = make_tensor(GGML_TYPE_Q4_0, 2048, 6144, 0x20000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor w_gate = make_tensor(GGML_TYPE_Q4_0, 2048, 6144, 0x22000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor w_down = make_tensor(GGML_TYPE_Q4_0, 6144, 2048, 0x24000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor w_upo  = make_tensor(GGML_TYPE_F32,  6144, 6,    0x11000000, HTP_TENSOR_FUSEABLE);
        ggml_tensor w_gto  = make_tensor(GGML_TYPE_F32,  6144, 6,    0x12000000, HTP_TENSOR_FUSEABLE);
        ggml_tensor w_swo  = make_tensor(GGML_TYPE_F32,  6144, 6,    0x13000000, HTP_TENSOR_FUSEABLE, GGML_OP_GLU);
        w_swo.src[0] = &w_gto; w_swo.src[1] = &w_upo;
        ggml_tensor w_ffn  = make_tensor(GGML_TYPE_F32,  2048, 6,    0x14000000);

        std::vector<htp_opnode> wbatch;
        run_try_fuse_seq(sess, wbatch, make_mm_node(sess, &w_up,   &w_cur, &w_upo, true));
        run_try_fuse_seq(sess, wbatch, make_mm_node(sess, &w_gate, &w_cur, &w_gto, true));
        htp_opnode wop_sw; wop_sw.opcode = HTP_OP_GLU_SWIGLU; wop_sw.node = &w_swo; wop_sw.inputs = {&w_gto, &w_upo}; wop_sw.outputs = {&w_swo};
        run_try_fuse_seq(sess, wbatch, wop_sw);
        run_try_fuse_seq(sess, wbatch, make_mm_node(sess, &w_down, &w_swo, &w_ffn, true));
        const auto * wkp = wbatch[0].kparams<htp_mm_kernel_params>();
        CHECK(wbatch.size() == 2 &&
              wbatch[0].opcode == HTP_OP_MUL_MAT_NX && wbatch[0].params[15] == HTP_MM_VARIANT_NX_SWIGLU &&
              wkp->n_chunk >= 32 && (wkp->n_chunk & 31) == 0 && (size_t) wkp->vtcm_size <= sess.vtcm_size &&
              wbatch[1].opcode == HTP_OP_MUL_MAT && wbatch[1].params[15] == HTP_MM_VARIANT_NONE,
              "wide multi-chunk dense FFN (n_ff=6144 > n_chunk) fuses pipelined NX_SWIGLU + plain MUL_MAT while declining FFN_SWIGLU");

        // Negative guard: tight VTCM that cannot even fit 3-slot pipeline at nc=32 declines NX_SWIGLU cleanly
        ggml_hexagon_session tiny_sess = sess;
        tiny_sess.vtcm_size = 256 * 1024;
        std::vector<htp_opnode> tbatch;
        run_try_fuse_seq(tiny_sess, tbatch, make_mm_node(tiny_sess, &w_up,   &w_cur, &w_upo, true));
        run_try_fuse_seq(tiny_sess, tbatch, make_mm_node(tiny_sess, &w_gate, &w_cur, &w_gto, true));
        run_try_fuse_seq(tiny_sess, tbatch, wop_sw);
        run_try_fuse_seq(tiny_sess, tbatch, make_mm_node(tiny_sess, &w_down, &w_swo, &w_ffn, true));
        CHECK(tbatch.size() == 2 &&
              tbatch[0].opcode == HTP_OP_MUL_MAT_NX && tbatch[0].params[15] == HTP_MM_VARIANT_NONE &&
              tbatch[1].opcode == HTP_OP_MUL_MAT && tbatch[1].params[15] == HTP_MM_VARIANT_SWIGLU_MM,
              "wide multi-chunk dense FFN falls back to MUL_MAT_NX + SWIGLU_MM when VTCM cannot fit 3rd output slot");
    }

    // Case E2: Wide prefill dense FFN (Qwen3-4B K=2560, n_ff=9728, M=128) fuses into 4-slot
    // pipelined NX_SWIGLU preserving m_chunk=128 and fitting 8 MiB VTCM.
    {
        ggml_tensor q_cur  = make_tensor(GGML_TYPE_F32,  2560, 128,  0x10000000);
        ggml_tensor q_up   = make_tensor(GGML_TYPE_Q4_0, 2560, 9728, 0x20000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor q_gate = make_tensor(GGML_TYPE_Q4_0, 2560, 9728, 0x22000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor q_down = make_tensor(GGML_TYPE_Q4_0, 9728, 2560, 0x24000000, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor q_upo  = make_tensor(GGML_TYPE_F32,  9728, 128,  0x11000000, HTP_TENSOR_FUSEABLE);
        ggml_tensor q_gto  = make_tensor(GGML_TYPE_F32,  9728, 128,  0x12000000, HTP_TENSOR_FUSEABLE);
        ggml_tensor q_swo  = make_tensor(GGML_TYPE_F32,  9728, 128,  0x13000000, HTP_TENSOR_FUSEABLE, GGML_OP_GLU);
        q_swo.src[0] = &q_gto; q_swo.src[1] = &q_upo;
        ggml_tensor q_ffn  = make_tensor(GGML_TYPE_F32,  2560, 128,  0x14000000);

        std::vector<htp_opnode> qbatch;
        run_try_fuse_seq(sess, qbatch, make_mm_node(sess, &q_up,   &q_cur, &q_upo, true));
        run_try_fuse_seq(sess, qbatch, make_mm_node(sess, &q_gate, &q_cur, &q_gto, true));
        htp_opnode qop_sw; qop_sw.opcode = HTP_OP_GLU_SWIGLU; qop_sw.node = &q_swo; qop_sw.inputs = {&q_gto, &q_upo}; qop_sw.outputs = {&q_swo};
        run_try_fuse_seq(sess, qbatch, qop_sw);
        run_try_fuse_seq(sess, qbatch, make_mm_node(sess, &q_down, &q_swo, &q_ffn, true));
        const auto * qkp = qbatch[0].kparams<htp_mm_kernel_params>();
        CHECK(qbatch.size() == 2 &&
              qbatch[0].opcode == HTP_OP_MUL_MAT_NX && qbatch[0].params[15] == HTP_MM_VARIANT_NX_SWIGLU &&
              qkp->m_chunk == 128 && qkp->n_chunk >= 320 && (size_t) qkp->vtcm_size <= sess.vtcm_size &&
              qbatch[1].opcode == HTP_OP_MUL_MAT && qbatch[1].params[15] == HTP_MM_VARIANT_NONE,
              "Qwen3-4B wide dense prefill M=128 fuses 4-slot NX_SWIGLU preserving m_chunk=128 within 8 MiB VTCM");
    }

    std::printf("PASS: test_hvx_decode_and_prefill_guards\n");
}

static htp_op_desc make_desc(uint32_t opcode, std::initializer_list<uint16_t> srcs, std::initializer_list<uint16_t> dsts, int32_t vtcm_need = 0) {
    htp_op_desc d {};
    d.opcode = opcode;
    for (int i = 0; i < HTP_OP_MAX_INPUTS; ++i) d.src[i] = 0xffffu;
    for (int i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) d.dst[i] = 0xffffu;
    int idx = 0;
    for (uint16_t s : srcs) d.src[idx++] = s;
    idx = 0;
    for (uint16_t dst : dsts) d.dst[idx++] = dst;
    if (vtcm_need > 0) {
        switch (opcode) {
            case HTP_OP_MUL_MAT:
            case HTP_OP_MUL_MAT_ADD:
            case HTP_OP_MUL_MAT_NX:
            case HTP_OP_MUL_MAT_ID:
            case HTP_OP_MUL_MAT_ID_CHUNKS:
            case HTP_OP_MUL_MAT_ID_CHUNKS_NX:
            case HTP_OP_MUL_MAT_ID_SLAB:
            case HTP_OP_MUL_MAT_ID_SLAB_NX:
            case HTP_OP_MUL_MAT_ID_SLAB_N: {
                htp_mm_kernel_params kp {};
                kp.vtcm_size = vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            case HTP_OP_ADD:
            case HTP_OP_MUL:
            case HTP_OP_SUB: {
                htp_binary_kernel_params kp {};
                kp.vtcm_size = (uint32_t) vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            case HTP_OP_RMS_NORM:
            case HTP_OP_RMS_NORM_MUL:
            case HTP_OP_RMS_NORM_MUL_ADD:
            case HTP_OP_UNARY_SILU:
            case HTP_OP_UNARY_SIGMOID:
            case HTP_OP_SCALE: {
                htp_unary_kernel_params kp {};
                kp.vtcm_size = (uint32_t) vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            case HTP_OP_GLU_SWIGLU:
            case HTP_OP_GLU_SIGMOID: {
                htp_glu_kernel_params kp {};
                kp.vtcm_size = (uint32_t) vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            case HTP_OP_SSM_CONV: {
                htp_ssm_conv_kernel_params kp {};
                kp.vtcm_size = (uint32_t) vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            case HTP_OP_DSV4_HC_PRE: {
                htp_dsv4_hc_pre_kernel_params kp {};
                kp.vtcm_size = (uint32_t) vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            case HTP_OP_DSV4_HC_POST: {
                htp_dsv4_hc_post_kernel_params kp {};
                kp.vtcm_size = (uint32_t) vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            case HTP_OP_GATED_DELTA_NET: {
                htp_gdn_kernel_params kp {};
                kp.vtcm_size = (uint32_t) vtcm_need;
                memcpy(d.kernel_params, &kp, sizeof(kp));
                break;
            }
            default:
                break;
        }
    }
    return d;
}

static void test_vtcm_pin_planner_and_dcache_bypass() {
    const uintptr_t vtcm_base = 0x90000000u;
    const size_t    vtcm_size = 8u * 1024u * 1024u;

    // 3-op chain:
    //   op0: MUL_MAT(ssm_out) --[48 KiB t1]--> op1: DSV4_HC_POST+RMS --[192 KiB t2]--> op2: MUL_MAT(hc_down)+HC_PRE
    //   op3: MOE_MAP_SLOTS (barrier after op2)
    //   op4: MUL_MAT_ID_CHUNKS_NX --[96 KiB t4, 96 KiB t5]--> op5: MUL_MAT_ID_CHUNKS
    htp_tensor tens[8] {};
    tens[0] = { 0x10000000, 48 * 1024,  0,                   HTP_TYPE_F32, 0, 0, {2048, 6, 1, 1}, {4, 8192, 49152, 49152} };
    tens[1] = { 0x10010000, 48 * 1024,  HTP_TENSOR_FUSEABLE, HTP_TYPE_F32, 0, 1, {2048, 6, 1, 1}, {4, 8192, 49152, 49152} };
    tens[2] = { 0x10020000, 192 * 1024, HTP_TENSOR_FUSEABLE, HTP_TYPE_F32, 0, 2, {2048, 4, 6, 1}, {4, 8192, 32768, 196608} };
    tens[3] = { 0x10060000, 48 * 1024,  0,                   HTP_TYPE_F32, 0, 3, {2048, 6, 1, 1}, {4, 8192, 49152, 49152} };
    tens[4] = { 0x10070000, 96 * 1024,  HTP_TENSOR_FUSEABLE, HTP_TYPE_F32, 0, 4, {512,  8, 6, 1}, {4, 2048, 16384, 98304} };
    tens[5] = { 0x10090000, 96 * 1024,  HTP_TENSOR_FUSEABLE, HTP_TYPE_F32, 0, 5, {512,  8, 6, 1}, {4, 2048, 16384, 98304} };
    tens[6] = { 0x100B0000, 384 * 1024, 0,                   HTP_TYPE_F32, 0, 6, {2048, 8, 6, 1}, {4, 8192, 65536, 393216} };
    // Non-fuseable output tensor (must NEVER be pinned)
    tens[7] = { 0x10120000, 48 * 1024,  0,                   HTP_TYPE_F32, 0, 7, {2048, 6, 1, 1}, {4, 8192, 49152, 49152} };

    htp_op_desc ops[6];
    ops[0] = make_desc(HTP_OP_MUL_MAT,              {0},    {1},    2 * 1024 * 1024);
    ops[1] = make_desc(HTP_OP_DSV4_HC_POST,         {1},    {2},    512 * 1024);
    ops[2] = make_desc(HTP_OP_MUL_MAT,              {2},    {3},    5 * 1024 * 1024);
    ops[3] = make_desc(HTP_OP_MOE_MAP_SLOTS,        {3},    {7});
    ops[4] = make_desc(HTP_OP_MUL_MAT_ID_CHUNKS_NX, {3},    {4, 5}, 1 * 1024 * 1024);
    ops[5] = make_desc(HTP_OP_MUL_MAT_ID_CHUNKS,    {4, 5}, {6},    2 * 1024 * 1024);

    htp_vtcm_pin_bank in_b {}, out_b {};
    in_b.low_offset = in_b.high_offset = vtcm_size;

    // op0 -> op1: pins t1 (48 KiB) at top of VTCM
    htp_vtcm_pin_plan_pair(ops, 6, 0, tens, 8, vtcm_base, vtcm_size, &in_b, &out_b);
    CHECK(out_b.count == 1 && out_b.slots[0].ti == 1 && out_b.total_bytes == 48 * 1024, "op0->op1 pins 48 KiB t1");
    CHECK(out_b.low_offset == vtcm_size - 48 * 1024 && out_b.high_offset == vtcm_size, "t1 placed at top of VTCM");
    // Verify htp_dcache_tensor_range skips VTCM-pinned tensor!
    uint32_t ds = 0, de = 0;
    CHECK(htp_dcache_tensor_range(&tens[1], &ds, &de) == true, "unpinned DDR tensor is dcache-tracked");
    CHECK(htp_dcache_tensor_range(&out_b.slots[0].tens, &ds, &de) == false, "VTCM-pinned tensor bypasses dcache tracking/flush");

    // op1 -> op2: chained ping-pong! in_b has t1 [orig-48K, orig), out_b pins t2 [orig-240K, orig-48K)
    in_b = out_b;
    htp_vtcm_pin_plan_pair(ops, 6, 1, tens, 8, vtcm_base, vtcm_size, &in_b, &out_b);
    CHECK(out_b.count == 1 && out_b.slots[0].ti == 2 && out_b.total_bytes == 192 * 1024, "op1->op2 chains 192 KiB t2");
    CHECK(out_b.high_offset == in_b.low_offset && out_b.low_offset == vtcm_size - 240 * 1024,
          "chained out_b is strictly disjoint below in_b");

    // op2 -> op3 (MOE_MAP_SLOTS): MUST refuse pinning!
    in_b = out_b;
    htp_vtcm_pin_plan_pair(ops, 6, 2, tens, 8, vtcm_base, vtcm_size, &in_b, &out_b);
    CHECK(out_b.count == 0, "never pins across MOE_MAP_SLOTS");

    // op4 -> op5: pins BOTH gate_id (t4) + up_id (t5) = 192 KiB simultaneously!
    in_b = out_b;
    htp_vtcm_pin_plan_pair(ops, 6, 4, tens, 8, vtcm_base, vtcm_size, &in_b, &out_b);
    CHECK(out_b.count == 2 && out_b.total_bytes == 192 * 1024, "op4->op5 pins both 96 KiB gate+up outputs");
    CHECK(out_b.slots[0].tens.data != out_b.slots[1].tens.data, "2-slot pins have disjoint VTCM addresses");

    // Negative safety checks:
    // 1. VTCM overflow: if op0 needs 7.98 MiB, must decline 48 KiB pin
    htp_op_desc tight_ops[2] = {
        make_desc(HTP_OP_MUL_MAT, {0}, {1}, (int32_t) (vtcm_size - 32 * 1024)),
        make_desc(HTP_OP_DSV4_HC_POST, {1}, {2}, 512 * 1024),
    };
    htp_vtcm_pin_bank empty_b {}; empty_b.low_offset = empty_b.high_offset = vtcm_size;
    htp_vtcm_pin_plan_pair(tight_ops, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 0, "declines pin when matmul kparams->vtcm_size leaves insufficient headroom");

    // 2. Later reader at op2 reading an alias of t1 before overwrite -> MUST refuse pinning!
    htp_tensor alias_tens[4] = { tens[0], tens[1], tens[2], tens[3] };
    alias_tens[3].data = tens[1].data + 1024; // partial overlap with t1!
    htp_op_desc alias_ops[3] = {
        make_desc(HTP_OP_MUL_MAT, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_DSV4_HC_POST, {1}, {2}, 512 * 1024),
        make_desc(HTP_OP_ADD, {2, 3}, {0}, 256 * 1024), // reads alias_tens[3] overlapping t1!
    };
    htp_vtcm_pin_plan_pair(alias_ops, 3, 0, alias_tens, 4, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 0, "declines pin when later op reads overlapping DDR range");

    // 3. Q4_DSP_BOUNDARY flag -> MUST refuse pinning!
    htp_op_desc bnd_ops[2] = { ops[0], ops[1] };
    bnd_ops[0].flags = HTP_OPFLAGS_Q4_DSP_BOUNDARY;
    htp_vtcm_pin_plan_pair(bnd_ops, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 0, "declines pin on HTP_OPFLAGS_Q4_DSP_BOUNDARY");

    // 4. [P0-1] 4 MiB VTCM (v73/v75/v79) + large non-matmul kparams->vtcm_size -> MUST refuse pinning!
    const size_t vtcm_4m = 4u * 1024u * 1024u;
    htp_vtcm_pin_bank empty_4m {}; empty_4m.low_offset = empty_4m.high_offset = vtcm_4m;
    htp_op_desc nonmm_large_4m[2] = {
        make_desc(HTP_OP_MUL_MAT, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_DSV4_HC_POST, {1}, {2}, (int32_t) (vtcm_4m - 96 * 1024)), // +64 KiB slack leaves only 32 KiB < 48 KiB
    };
    htp_vtcm_pin_plan_pair(nonmm_large_4m, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
    CHECK(out_b.count == 0, "4 MiB VTCM declines pin when non-matmul kparams->vtcm_size leaves insufficient headroom");

    // Also test large unary kparams->vtcm_size on 4 MiB VTCM (prefill RMS_NORM/UNARY)
    htp_op_desc unary_large_4m[2] = {
        make_desc(HTP_OP_RMS_NORM, {0}, {1}, (int32_t) (vtcm_4m - 64 * 1024)),
        make_desc(HTP_OP_MUL_MAT, {1}, {2}, 1 * 1024 * 1024),
    };
    htp_vtcm_pin_plan_pair(unary_large_4m, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
    CHECK(out_b.count == 0, "4 MiB VTCM declines pin when RMS_NORM kparams->vtcm_size fills VTCM");

    // 5. [P0-1] Non-matmul op with vtcm_size == 0 (unknown) or dynamic-layout binary variant -> MUST refuse!
    htp_op_desc zero_kp_ops[2] = {
        make_desc(HTP_OP_MUL_MAT, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_DSV4_HC_POST, {1}, {2}, 0), // vtcm_size == 0 -> unknown
    };
    htp_vtcm_pin_plan_pair(zero_kp_ops, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 0, "declines pin when non-matmul kparams->vtcm_size == 0");

    htp_op_desc dyn_bin_ops[2] = {
        make_desc(HTP_OP_MUL_MAT, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_ADD, {1}, {2}, 256 * 1024),
    };
    dyn_bin_ops[1].params[15] = HTP_BINARY_VARIANT_MUL_SCALAR_ADD;
    htp_vtcm_pin_plan_pair(dyn_bin_ops, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 0, "declines pin on non-whitelisted dynamic-layout fused binary variant");

    // 5b. WEIGHTED_SUM_SHEXP with vtcm_size == 0 MUST decline, with accurate vtcm_size MUST pin
    htp_op_desc wsum_zero_ops[2] = {
        make_desc(HTP_OP_MUL_MAT_NX, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_ADD, {1}, {2}, 0),
    };
    wsum_zero_ops[1].params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
    htp_vtcm_pin_plan_pair(wsum_zero_ops, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 0, "declines pin on WEIGHTED_SUM_SHEXP with vtcm_size == 0");

    htp_op_desc wsum_ok_ops[2] = {
        make_desc(HTP_OP_MUL_MAT_NX, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_ADD, {1}, {2}, 768 * 1024),
    };
    wsum_ok_ops[1].params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
    htp_vtcm_pin_plan_pair(wsum_ok_ops, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 1 && out_b.slots[0].ti == 1,
          "pins FFN_SWIGLU_SGATE -> WEIGHTED_SUM_SHEXP when kp->vtcm_size is accurate");

    htp_op_desc wsum_tight_4m[2] = {
        make_desc(HTP_OP_MUL_MAT_NX, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_ADD, {1}, {2}, 4 * 1024 * 1024 - 96 * 1024),
    };
    wsum_tight_4m[1].params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
    htp_vtcm_pin_plan_pair(wsum_tight_4m, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
    CHECK(out_b.count == 0, "4 MiB VTCM declines pin when WEIGHTED_SUM_SHEXP kp->vtcm_size + slack overflows");

    // 5c. HTP_GLU_VARIANT_RMS_SIGMOID (SWIGLU & SIGMOID): vtcm_size == 0 declines, valid vtcm_size pins
    htp_op_desc rms_glu_zero[2] = {
        make_desc(HTP_OP_GATED_DELTA_NET, {0}, {1}, 512 * 1024),
        make_desc(HTP_OP_GLU_SWIGLU, {1}, {2}, 0),
    };
    rms_glu_zero[1].params[15] = HTP_GLU_VARIANT_RMS_SIGMOID;
    htp_vtcm_pin_plan_pair(rms_glu_zero, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
    CHECK(out_b.count == 0, "declines pin on RMS_SIGMOID with vtcm_size == 0");

    for (uint32_t glu_op : { (uint32_t) HTP_OP_GLU_SWIGLU, (uint32_t) HTP_OP_GLU_SIGMOID }) {
        htp_op_desc rms_glu_ok[2] = {
            make_desc(HTP_OP_GATED_DELTA_NET, {0}, {1}, 512 * 1024),
            make_desc(glu_op, {1}, {2}, 256 * 1024),
        };
        rms_glu_ok[1].params[15] = HTP_GLU_VARIANT_RMS_SIGMOID;
        htp_vtcm_pin_plan_pair(rms_glu_ok, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
        CHECK(out_b.count == 1 && out_b.slots[0].ti == 1,
              "4 MiB VTCM pins GDN -> RMS_SIGMOID when kp->vtcm_size fits");

        htp_op_desc rms_glu_tight[2] = {
            make_desc(HTP_OP_GATED_DELTA_NET, {0}, {1}, 512 * 1024),
            make_desc(glu_op, {1}, {2}, 4 * 1024 * 1024 - 96 * 1024),
        };
        rms_glu_tight[1].params[15] = HTP_GLU_VARIANT_RMS_SIGMOID;
        htp_vtcm_pin_plan_pair(rms_glu_tight, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
        CHECK(out_b.count == 0,
              "4 MiB VTCM declines pin when RMS_SIGMOID kp->vtcm_size + slack overflows");
    }

    // 5d. DFLASH2_CONV, DFLASH2_CONV_ADD, and MUL_MAT_ADD VTCM pinning + negative headroom/zero guards
    for (int32_t df_var : { HTP_BINARY_VARIANT_DFLASH2_CONV, HTP_BINARY_VARIANT_DFLASH2_CONV_ADD }) {
        htp_op_desc df_zero[2] = {
            make_desc(HTP_OP_MUL_MAT, {0}, {1}, 1 * 1024 * 1024),
            make_desc(HTP_OP_ADD, {1}, {2}, 0),
        };
        df_zero[1].params[15] = df_var;
        htp_vtcm_pin_plan_pair(df_zero, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
        CHECK(out_b.count == 0, "declines pin on DFLASH2_CONV(_ADD) with vtcm_size == 0");

        htp_op_desc df_chain[3] = {
            make_desc(HTP_OP_MUL_MAT, {0}, {1}, 1 * 1024 * 1024),
            make_desc(HTP_OP_ADD,     {1}, {2}, 512 * 1024),
            make_desc(HTP_OP_MUL_MAT, {2}, {3}, 1 * 1024 * 1024),
        };
        df_chain[1].params[15] = df_var;
        htp_vtcm_pin_plan_pair(df_chain, 3, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
        CHECK(out_b.count == 1 && out_b.slots[0].ti == 1,
              "pins MUL_MAT -> DFLASH2_CONV(_ADD) when kp->vtcm_size is valid");
        htp_vtcm_pin_bank df_in = out_b;
        htp_vtcm_pin_plan_pair(df_chain, 3, 1, tens, 8, vtcm_base, vtcm_size, &df_in, &out_b);
        CHECK(out_b.count == 1 && out_b.slots[0].ti == 2 && out_b.high_offset == df_in.low_offset,
              "chains DFLASH2_CONV(_ADD) -> MUL_MAT with disjoint VTCM pin slot");

        htp_op_desc df_tight_4m[2] = {
            make_desc(HTP_OP_ADD,     {0}, {1}, 4 * 1024 * 1024 - 96 * 1024),
            make_desc(HTP_OP_MUL_MAT, {1}, {2}, 1 * 1024 * 1024),
        };
        df_tight_4m[0].params[15] = df_var;
        htp_vtcm_pin_plan_pair(df_tight_4m, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
        CHECK(out_b.count == 0,
              "4 MiB VTCM declines pin when DFLASH2_CONV(_ADD) kp->vtcm_size + slack overflows");
    }

    {
        htp_op_desc mma_zero[2] = {
            make_desc(HTP_OP_RMS_NORM,    {0}, {1}, 256 * 1024),
            make_desc(HTP_OP_MUL_MAT_ADD, {3, 1, 7}, {2}, 0),
        };
        htp_vtcm_pin_plan_pair(mma_zero, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
        CHECK(out_b.count == 0, "declines pin on MUL_MAT_ADD with vtcm_size == 0");

        htp_op_desc mma_chain[3] = {
            make_desc(HTP_OP_RMS_NORM,    {0}, {1}, 256 * 1024),
            make_desc(HTP_OP_MUL_MAT_ADD, {3, 1, 7}, {2}, 2 * 1024 * 1024),
            make_desc(HTP_OP_ADD,         {2, 0}, {6}, 256 * 1024),
        };
        htp_vtcm_pin_plan_pair(mma_chain, 3, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
        CHECK(out_b.count == 1 && out_b.slots[0].ti == 1 && out_b.slots[0].src_slot == 1,
              "pins RMS_NORM -> MUL_MAT_ADD act input (src[1])");
        htp_vtcm_pin_bank mma_in = out_b;
        htp_vtcm_pin_plan_pair(mma_chain, 3, 1, tens, 8, vtcm_base, vtcm_size, &mma_in, &out_b);
        CHECK(out_b.count == 1 && out_b.slots[0].ti == 2 && out_b.high_offset == mma_in.low_offset,
              "chains MUL_MAT_ADD -> ADD output with disjoint VTCM pin slot");

        htp_op_desc mma_tight_4m[2] = {
            make_desc(HTP_OP_RMS_NORM,    {0}, {1}, 256 * 1024),
            make_desc(HTP_OP_MUL_MAT_ADD, {3, 1, 7}, {2}, 4 * 1024 * 1024 - 96 * 1024),
        };
        htp_vtcm_pin_plan_pair(mma_tight_4m, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
        CHECK(out_b.count == 0,
              "4 MiB VTCM declines pin when MUL_MAT_ADD kp->vtcm_size + slack overflows");

        // Negative P1 guard: HMX batched MUL_MAT_ADD must decline pinning (bias DMA OOB hazard)
        htp_op_desc mma_batched_cons[2] = {
            make_desc(HTP_OP_RMS_NORM,    {0}, {1}, 256 * 1024),
            make_desc(HTP_OP_MUL_MAT_ADD, {3, 7, 1}, {2}, 1 * 1024 * 1024),
        };
        ((htp_mm_kernel_params *) mma_batched_cons[1].kernel_params)->kernel_type = HTP_MM_KERNEL_HMX_BATCHED;
        htp_vtcm_pin_plan_pair(mma_batched_cons, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
        CHECK(out_b.count == 0,
              "declines pin into HMX_BATCHED MUL_MAT_ADD (bias DMA OOB guard)");

        htp_op_desc mma_batched_prod[2] = {
            make_desc(HTP_OP_MUL_MAT_ADD, {3, 7, 0}, {1}, 1 * 1024 * 1024),
            make_desc(HTP_OP_ADD,         {1, 0}, {2}, 256 * 1024),
        };
        ((htp_mm_kernel_params *) mma_batched_prod[0].kernel_params)->kernel_type = HTP_MM_KERNEL_HMX_BATCHED;
        htp_vtcm_pin_plan_pair(mma_batched_prod, 2, 0, tens, 8, vtcm_base, vtcm_size, &empty_b, &out_b);
        CHECK(out_b.count == 0,
              "declines pin out of HMX_BATCHED MUL_MAT_ADD");
    }

    // Positive 4 MiB VTCM sanity: small non-matmul kparams->vtcm_size DOES pin 48 KiB
    htp_op_desc ok_4m[2] = {
        make_desc(HTP_OP_MUL_MAT, {0}, {1}, 1 * 1024 * 1024),
        make_desc(HTP_OP_RMS_NORM, {1}, {2}, 512 * 1024),
    };
    htp_vtcm_pin_plan_pair(ok_4m, 2, 0, tens, 8, vtcm_base, vtcm_4m, &empty_4m, &out_b);
    CHECK(out_b.count == 1 && out_b.slots[0].ti == 1, "4 MiB VTCM pins 48 KiB when both kparams->vtcm_size fit");

    std::printf("PASS: test_vtcm_pin_planner_and_dcache_bypass\n");
}

static void test_tag_graph_view_pin_guards() {
    auto run_tag = [](ggml_tensor ** nodes, int n_nodes) {
        constexpr size_t HASH_SIZE = 64;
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

    ggml_tensor x = make_tensor(GGML_TYPE_F32, 2048, 6, 0x10000000);
    ggml_tensor w = make_tensor(GGML_TYPE_Q4_0, 2048, 2048, 0x10100000);

    // Case 1: Clean direct single-use MUL_MAT -> ADD: MUST receive HTP_TENSOR_HOST_PINNABLE
    ggml_tensor t_clean = make_tensor(GGML_TYPE_F32, 2048, 6, 0x11000000, 0, GGML_OP_MUL_MAT);
    t_clean.src[0] = &w; t_clean.src[1] = &x;
    ggml_tensor c_clean = make_tensor(GGML_TYPE_F32, 2048, 6, 0x11100000, 0, GGML_OP_ADD);
    c_clean.src[0] = &t_clean; c_clean.src[1] = &x;
    ggml_tensor * g1[2] = { &t_clean, &c_clean };
    run_tag(g1, 2);
    CHECK(ggml_hexagon_tensor_is_fuseable(&t_clean), "clean direct single-use node is FUSEABLE");
    CHECK((ggml_hexagon_tensor_get_flags(&t_clean) & HTP_TENSOR_HOST_PINNABLE) != 0,
          "clean direct single-use node receives HTP_TENSOR_HOST_PINNABLE");

    // Case 2 [P0-2]: T1 -> RESHAPE V1 (view_src=T1) with use_count(V1)==2 (consumed by c1 + c2)
    // T1 has direct use_count==1 (only V1), so WITHOUT the view scan it would wrongly get HOST_PINNABLE!
    ggml_tensor t1 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x12000000, 0, GGML_OP_MUL_MAT);
    t1.src[0] = &w; t1.src[1] = &x;
    ggml_tensor v1 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x12000000, 0, GGML_OP_RESHAPE);
    v1.src[0] = &t1; v1.view_src = &t1;
    ggml_tensor c1 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x12100000, 0, GGML_OP_ADD);
    c1.src[0] = &v1; c1.src[1] = &x;
    ggml_tensor c2 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x12200000, 0, GGML_OP_ADD);
    c2.src[0] = &v1; c2.src[1] = &x;
    ggml_tensor * g2[4] = { &t1, &v1, &c1, &c2 };
    run_tag(g2, 4);
    CHECK((ggml_hexagon_tensor_get_flags(&t1) & HTP_TENSOR_HOST_PINNABLE) == 0,
          "[P0-2] tensor consumed by multi-use RESHAPE view MUST NOT get HTP_TENSOR_HOST_PINNABLE");

    // Case 3 [P0-2]: T2 -> VIEW V2 (view_src=T2, GGML_TENSOR_FLAG_OUTPUT) -> c3
    ggml_tensor t2 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x13000000, 0, GGML_OP_MUL_MAT);
    t2.src[0] = &w; t2.src[1] = &x;
    ggml_tensor v2 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x13000000, 0, GGML_OP_VIEW);
    v2.src[0] = &t2; v2.view_src = &t2;
    v2.flags |= GGML_TENSOR_FLAG_OUTPUT;
    ggml_tensor c3 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x13100000, 0, GGML_OP_ADD);
    c3.src[0] = &v2; c3.src[1] = &x;
    ggml_tensor * g3[3] = { &t2, &v2, &c3 };
    run_tag(g3, 3);
    CHECK((ggml_hexagon_tensor_get_flags(&t2) & HTP_TENSOR_HOST_PINNABLE) == 0,
          "[P0-2] tensor consumed by OUTPUT-flagged VIEW MUST NOT get HTP_TENSOR_HOST_PINNABLE");

    // Case 4 [P0-2]: Nested sub-view chain T3 -> V3a -> V3b
    ggml_tensor t3 = make_tensor(GGML_TYPE_F32, 2048, 6, 0x14000000, 0, GGML_OP_MUL_MAT);
    t3.src[0] = &w; t3.src[1] = &x;
    ggml_tensor v3a = make_tensor(GGML_TYPE_F32, 2048, 6, 0x14000000, 0, GGML_OP_RESHAPE);
    v3a.src[0] = &t3; v3a.view_src = &t3;
    ggml_tensor v3b = make_tensor(GGML_TYPE_F32, 1024, 12, 0x14000000, 0, GGML_OP_VIEW);
    v3b.src[0] = &v3a; v3b.view_src = &v3a;
    ggml_tensor c4 = make_tensor(GGML_TYPE_F32, 1024, 12, 0x14100000, 0, GGML_OP_ADD);
    c4.src[0] = &v3b; c4.src[1] = &v3b;
    ggml_tensor * g4[4] = { &t3, &v3a, &v3b, &c4 };
    run_tag(g4, 4);
    CHECK((ggml_hexagon_tensor_get_flags(&t3) & HTP_TENSOR_HOST_PINNABLE) == 0,
          "[P0-2] tensor with nested view chain MUST NOT get HTP_TENSOR_HOST_PINNABLE");

    std::printf("PASS: test_tag_graph_view_pin_guards\n");
}

static void test_private_down_edge() {
    htp_op_desc ops[3] = {};
    htp_tensor  t[9]   = {};
    for (auto & op : ops) {
        memset(op.src, 0xff, sizeof op.src);
        memset(op.dst, 0xff, sizeof op.dst);
    }
    for (int i = 0; i < 9; i++) {
        t[i].size = 128;
        t[i].data = 0x100000u * (i + 1);
    }
    t[4].data = 0x20000000;
    auto & mm = ops[1], &sum = ops[2];
    auto & down     = t[4];
    mm.opcode       = HTP_OP_MUL_MAT_ID;
    mm.src[0]       = 0;
    mm.src[1]       = 1;
    mm.src[2]       = 2;
    mm.dst[0]       = 4;
    auto & kp       = *reinterpret_cast<htp_mm_kernel_params *>(mm.kernel_params);
    kp.moe_f16_down = 1;
    kp.n_hmx        = 1;
    kp.pipeline     = 1;
    sum.opcode      = HTP_OP_ADD;
    sum.params[15]  = HTP_BINARY_VARIANT_WEIGHTED_SUM;
    sum.src[0]      = 4;
    sum.src[1]      = 5;
    sum.dst[0]      = 6;
    down.ne[0]      = 2048;
    down.ne[1]      = 8;
    down.ne[2]      = 4096;
    down.ne[3]      = 1;
    down.nb[0]      = 4;
    down.nb[1]      = 8192;
    down.nb[2]      = 65536;
    down.nb[3]      = 268435456;
    down.size       = 268435456;
    down.type       = HTP_TYPE_F32;
    down.flags      = HTP_TENSOR_FUSEABLE;

    auto check = [&](bool want, int where, uint32_t index = 1u, unsigned n = 3u, unsigned nt = 9u) {
        if (htp_moe_down_can_pack(ops, index, n, t, nt) != want) {
            std::fprintf(stderr, "FAIL private MoE down edge at %d\n", where);
            ++g_fail;
        }
    };
#define REJECT(field, x)        \
    do {                        \
        auto backup = (field);  \
        (field)     = (x);      \
        check(false, __LINE__); \
        (field) = backup;       \
    } while (0)
    check(true, __LINE__);
    check(false, __LINE__, 0);
    check(false, __LINE__, UINT32_MAX);
    check(false, __LINE__, 2);
    check(false, __LINE__, 1, 2);
    check(false, __LINE__, 1, 3, 4);
    for (uint32_t n : { 512u, 1024u, 2048u, 3072u, 4096u }) {
        down.ne[2] = n;
        down.size  = 65536 * n;
        check(true, __LINE__);
        REJECT(down.size, down.size - 1);
    }
    REJECT(down.ne[2], 4097);
    REJECT(down.ne[2], 511);
    REJECT(down.ne[1], 7);
    REJECT(down.ne[0], 2047);
    REJECT(down.ne[3], 2);
    REJECT(down.nb[1], 8200);
    REJECT(down.nb[0], 2);
    REJECT(down.nb[2], 65535);
    REJECT(down.data, 0);
    REJECT(down.data, 0xffffffffu);
    REJECT(down.data, 1ull << 40);
    REJECT(down.type, HTP_TYPE_F16);
    for (unsigned flag : std::vector<unsigned>{
             0u, HTP_TENSOR_FUSEABLE | HTP_TENSOR_TILED, HTP_TENSOR_FUSEABLE | HTP_TENSOR_FENCE,
             HTP_TENSOR_FUSEABLE | HTP_TENSOR_WEIGHT, HTP_TENSOR_FUSEABLE | HTP_TENSOR_VTCM_PINNED }) {
        REJECT(down.flags, flag);
    }
    REJECT(kp.moe_f16_down, 0);
    REJECT(kp.moe_f16_down, 2);
    REJECT(kp.pipeline, 0);
    REJECT(mm.flags, HTP_OPFLAGS_Q4_DSP_BOUNDARY);
    REJECT(sum.flags, HTP_OPFLAGS_Q4_SKIP_HMX);
    REJECT(mm.params[0], 1);
    REJECT(mm.params[15], HTP_MM_VARIANT_SWIGLU_MMID);
    REJECT(kp.n_hmx, 0);
    REJECT(sum.params[15], HTP_BINARY_VARIANT_NONE);
    REJECT(kp.w8a8_group_tiles, 64);
    REJECT(mm.opcode, HTP_OP_MUL_MAT_ID_SLAB);
    REJECT(sum.opcode, HTP_OP_MUL);
    REJECT(mm.src[1], 4);
    REJECT(sum.src[0], 3);
    REJECT(sum.dst[0], 4);
    REJECT(mm.src[0], 10);
    REJECT(mm.dst[1], 1);
    REJECT(sum.src[3], 4);
    for (int i : { 0, 1, 2, 5 }) {
        REJECT(t[i].data, down.data + 1024);
    }
    REJECT(down.data, down.data + 4);
    REJECT(mm.dst[3], 8);
    REJECT(mm.src[0], UINT16_MAX);
    REJECT(mm.src[1], UINT16_MAX);
    REJECT(mm.src[2], UINT16_MAX);
    REJECT(sum.dst[2], 8);
    REJECT(sum.src[1], UINT16_MAX);
    // The sum may reuse a slice of the down buffer.
    t[6].data = down.data + 16384;
    check(true, __LINE__);
    sum.params[15] = HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP;
    sum.src[2]     = 7;
    sum.src[3]     = 8;
    check(true, __LINE__);
    REJECT(sum.src[2], UINT16_MAX);
    REJECT(sum.src[3], UINT16_MAX);
    REJECT(t[7].data, down.data + down.size - 1);
    REJECT(t[8].data, down.data - 1);
#undef REJECT
    // No dependence on the previous request or on a gate/up fusion.
    ops[0] = mm;
    ops[1] = sum;
    check(true, __LINE__, 0, 2);
}

int main() {
    test_private_down_edge();
    test_shexp_6op_to_1op_hmx();
    test_hvx_decode_and_prefill_guards();
    test_vtcm_pin_planner_and_dcache_bypass();
    test_tag_graph_view_pin_guards();
    if (g_fail) {
        std::fprintf(stderr, "FAILED %d checks\n", g_fail);
        return 1;
    }
    std::printf("ALL SHEXP FUSION + VTCM PIN HOST TESTS PASSED!\n");
    return 0;
}
