// Host-only unit test for:
//   1. K=8 colocated SWIGLU + MUL_MAT_ID_SLAB_N fusion (HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED)
//      across Qwen4 (Q2_K/Q3_K/Q4_0) and MiniCPM5 (Q3_K/Q3_K_COMPACT), positive & negative
//      up-gate offsets, paired GLU, SILU+MUL chain, K=2..7 legacy preservation, and fail-closed
//      negative guards.
//   2. Inter-op VTCM pinning (htp-vtcm-pin.h) for SLAB_NX -> SWIGLU+SLAB_N(K=8 colocated):
//      - 2-slot simultaneous pin (both up + gate in VTCM) on 8/12 MiB and 4 MiB VTCM
//      - 1-slot partial pin (up-only VTCM + gate DDR, gate-only VTCM + up DDR)
//      - Neither pinned (both DDR + explicit coloc_up dcache flush)
//      - gallocr down-over-gate/up DDR aliasing safe VTCM pinning
//      - Later k>=p+2 implicit coloc_up reader rejection & partial overlap fail-closed guards
//   3. PR #399 P2 hardening guards in fuse_mul_mat_id_slab_nx (non-tiled stride mismatch &
//      weight/dst overlap rejection).
//
// Compiles and links real htp-fusion.cpp, htp-kparams.cpp, and htp-opnode.cpp.

#include "ggml.h"
#include "ggml-backend-impl.h"
#include "ggml-hexagon-config.h"
#include "ggml-hexagon-elastic.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp/htp-dcache.h"
#include "htp/htp-vtcm-pin.h"
#include "htp/matmul-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

// ---- Minimal Hexagon runtime stubs ----
struct ggml_hexagon_session {
    const char * name;
    uint32_t     n_hvx;
    uint32_t     n_hmx;
    size_t       vtcm_size;
    uint32_t     mdev_count;
};

int      opt_arch                       = 81;
size_t   opt_ndev                       = 1;
size_t   opt_nhvx                       = 8;
int      opt_nhmx                       = 1;
size_t   opt_vmem                       = 0;
int      opt_etm                        = 0;
int      opt_verbose                    = 0;
int      opt_profile                    = 0;
bool     opt_hostbuf                    = false;
bool     opt_dma64                      = true;
int      opt_power_mode                 = 0;
size_t   opt_mbuf_dyn                   = 0;
size_t   opt_mbuf_static                = 0;
size_t   opt_mbuf_total                 = 0;
int      opt_mm_select                  = 2;
bool     opt_moe_hmx_pipeline           = true;
bool     opt_moe_hmx_serial             = false;
int      opt_mm_moe_hvx_first_max_nrows = -1;
int      opt_mm_dense_hvx_max_rows      = -1;
int      opt_fa_select                  = 2;
int      opt_fa_split                   = 0;
int      opt_li_select                  = 1;
int      opt_gdn_select                 = 0;
int      opt_ar_select                  = 0;
int      opt_ar_scatter                 = 0;
int      opt_opbatch                    = 1024;
int      opt_opqueue                    = 16;
int      opt_optrace                    = 0;
int      opt_oppoll                     = 0;
int      opt_rt_repack                  = 0;
int      opt_fuse_wnorm                 = 1;
uint64_t opt_opfusion                   = 1;

const char * htp_session_name(const ggml_hexagon_session * sess) { return sess->name; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * sess) { return sess->mdev_count; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * sess) { return sess->vtcm_size; }
bool         htp_session_has_capability(const ggml_hexagon_session *, uint32_t) { return true; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor *) { return false; }

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor * t) { return t && t->extra != nullptr; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}

static std::unordered_map<const ggml_tensor *, ggml_hexagon_slab_meta> g_slab_meta;

bool ggml_hexagon_slab_meta_get(const ggml_tensor * t, ggml_hexagon_slab_meta * out) {
    auto it = g_slab_meta.find(t);
    if (it == g_slab_meta.end()) return false;
    *out = it->second;
    return true;
}
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_COMPUTE; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "mock-htp"; }
void ggml_backend_tensor_memset(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    std::memset((uint8_t *) t->data + offset, value, size);
}
void ggml_backend_tensor_set(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy((uint8_t *) t->data + offset, data, size);
}
}

static void * mock_get_base(ggml_backend_buffer_t buf) {
    return buf->context;
}

static ggml_backend_buffer make_mock_buf(void * base, size_t size) {
    ggml_backend_buffer b {};
    b.iface.get_base = mock_get_base;
    b.context        = base;
    b.size           = size;
    b.usage          = GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    return b;
}

static int g_pass = 0;
static int g_fail = 0;
#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { std::fprintf(stderr, "FAIL: " fmt "\n", ##__VA_ARGS__); g_fail++; } \
} while (0)

static ggml_tensor make_tensor(ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2,
                               void * data, ggml_backend_buffer * buf, uint64_t extra_flags) {
    ggml_tensor t {};
    t.type   = type;
    t.ne[0]  = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = 1;
    t.nb[0]  = ggml_type_size(type);
    t.nb[1]  = ggml_row_size(type, ne0);
    t.nb[2]  = t.nb[1] * (size_t) ne1;
    t.nb[3]  = t.nb[2] * (size_t) ne2;
    t.data   = data;
    t.buffer = buf;
    t.extra  = (void *) (uintptr_t) extra_flags;
    return t;
}

static htp_opnode make_glu_op(ggml_tensor * glu, ggml_tensor * gate, ggml_tensor * up) {
    glu->op = GGML_OP_GLU;
    glu->src[0] = gate;
    glu->src[1] = up;
    glu->op_params[0] = GGML_GLU_OP_SWIGLU;
    ggml_hexagon_tensor_set_flags(glu, HTP_TENSOR_FUSEABLE);

    htp_opnode op(HTP_OP_GLU_SWIGLU);
    op.node = glu;
    op.inputs.push_back(gate);
    if (up) op.inputs.push_back(up);
    op.outputs = { glu };
    std::memcpy(op.params, glu->op_params, sizeof(op.params));
    return op;
}

static htp_opnode make_slab_n_down_op(
        ggml_tensor * down,
        const std::vector<ggml_tensor *> & group,
        ggml_tensor * act,
        ggml_tensor * ids,
        const ggml_hexagon_session * sess,
        int32_t op_param0) {
    down->op           = GGML_OP_MUL_MAT_ID;
    down->src[0]       = group[0];
    down->src[1]       = act;
    down->src[2]       = ids;
    down->op_params[0] = op_param0;

    htp_opnode op(HTP_OP_MUL_MAT_ID_SLAB_N);
    op.node   = down;
    op.inputs = { group[0], act, ids };
    for (size_t i = 1; i < group.size(); ++i) {
        op.inputs.push_back(group[i] ? group[i] : group[0]);
    }
    op.outputs   = { down };
    op.params[0] = op_param0;

    htp_mm_kernel_params kp {};
    htp_kparams_solve_mmidnx(sess, group[0], act, down, 1, &kp);
    uint32_t inact = 0;
    for (size_t i = 1; i < group.size(); ++i) {
        if (!group[i]) inact |= 1u << i;
    }
    kp.slab_n_slots    = (uint32_t) (group.size() * (size_t) group[0]->ne[2]);
    kp.slab_n_local0   = (uint32_t) group[0]->ne[2];
    kp.slab_n_local0_1 = inact;
    kp.slab_n_weights  = (uint32_t) group.size();
    op.set_kparams(kp);
    return op;
}

static void test_k8_swiglu_slab_n_positive(
        const ggml_hexagon_session * sess,
        ggml_type wt,
        bool compact,
        int64_t n_ff,
        int64_t n_embd,
        int64_t B,
        bool up_before_gate,
        int32_t op_param0,
        bool overlap_dst,
        const char * label) {
    const size_t K_chunks = 8;
    const int64_t per = 16;
    const uint64_t wflags = (uint64_t) HTP_TENSOR_TILED | (compact ? (uint64_t) HTP_TENSOR_Q3K_COMPACT : 0ULL);

    std::vector<ggml_backend_buffer> wbufs(K_chunks);
    std::vector<ggml_tensor> ws(K_chunks);
    std::vector<ggml_tensor *> gw(K_chunks);
    for (size_t c = 0; c < K_chunks; ++c) {
        void * base = (void *) (uintptr_t) (0x20000000ULL + c * 0x08000000ULL);
        wbufs[c] = make_mock_buf(base, 32u * 1024u * 1024u);
        ws[c] = make_tensor(wt, n_ff, n_embd, per, base, &wbufs[c], wflags);
        gw[c] = &ws[c];
    }

    ggml_backend_buffer cbuf = make_mock_buf((void *) 0x10000000ULL, 16u * 1024u * 1024u);
    const size_t act_bytes = (size_t) n_ff * 8u * (size_t) B * sizeof(float);
    uint8_t * p_ids  = (uint8_t *) cbuf.context + 0x1000u;
    uint8_t * p0     = (uint8_t *) cbuf.context + 0x10000u;
    uint8_t * p1     = p0 + act_bytes + 4096u;
    uint8_t * p_gate = up_before_gate ? p1 : p0;
    uint8_t * p_up   = up_before_gate ? p0 : p1;
    uint8_t * p_glu  = p1 + act_bytes + 4096u;
    uint8_t * p_dst  = overlap_dst ? p0 : (p_glu + act_bytes + 4096u);

    ggml_tensor gate = make_tensor(GGML_TYPE_F32, n_ff, 8, B, p_gate, &cbuf, 0);
    ggml_tensor up   = make_tensor(GGML_TYPE_F32, n_ff, 8, B, p_up,   &cbuf, 0);
    ggml_tensor glu  = make_tensor(GGML_TYPE_F32, n_ff, 8, B, p_glu,  &cbuf, 0);
    ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, B, 1,    p_ids,  &cbuf, 0);
    ggml_tensor down = make_tensor(GGML_TYPE_F32, n_embd, 8, B, p_dst, &cbuf, 0);

    htp_opnode prev = make_glu_op(&glu, &gate, &up);
    htp_opnode cur  = make_slab_n_down_op(&down, gw, &glu, &ids, sess, op_param0);

    const bool ok = htp_fusion_try_fuse(sess, prev, cur);
    CHECK(ok, "%s: expected K=8 SWIGLU+SLAB_N fusion", label);
    CHECK(prev.opcode == HTP_OP_MUL_MAT_ID_SLAB_N, "%s: opcode SLAB_N", label);
    CHECK(prev.params[15] == HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED, "%s: variant SWIGLU_MMID_COLOCATED", label);
    CHECK(prev.name() == "SWIGLU+MUL_MAT_ID_SLAB_N", "%s: colocated fusion name", label);
    CHECK(prev.params[0] == op_param0, "%s: params[0] preserved", label);
    CHECK(prev.params[6] == 0, "%s: params[6] zeroed on host", label);
    CHECK(prev.inputs.size() == 10u, "%s: inputs.size == 10 == HTP_OP_MAX_INPUTS", label);
    CHECK(prev.inputs[0] == gw[0] && prev.inputs[1] == &gate && prev.inputs[2] == &ids,
          "%s: src[0..2] = {w0, gate, ids}", label);
    for (size_t c = 1; c < K_chunks; ++c) {
        CHECK(prev.inputs[2 + c] == gw[c], "%s: src[%zu] == w[%zu]", label, 2 + c, c);
    }
    const int64_t expected_delta = (int64_t) ((uintptr_t) p_up - (uintptr_t) p_gate);
    CHECK(htp_mm_unpack_i64_params(prev.params, 4u) == expected_delta,
          "%s: up_delta %lld == %lld", label,
          (long long) htp_mm_unpack_i64_params(prev.params, 4u), (long long) expected_delta);
    const auto * kp = prev.kparams<htp_mm_kernel_params>();
    CHECK(kp->slab_n_weights == 8u && kp->slab_n_slots == 128u && kp->vtcm_size > 0,
          "%s: slab kparams preserved + vtcm_size=%d", label, kp->vtcm_size);
}

static void test_k7_preserves_legacy_and_negative_guards(const ggml_hexagon_session * sess) {
    // 1. K=7 (9 inputs + 1 = 10 <= HTP_OP_MAX_INPUTS) keeps legacy HTP_MM_VARIANT_SWIGLU_MMID
    {
        const size_t K_chunks = 7;
        std::vector<ggml_backend_buffer> wbufs(K_chunks);
        std::vector<ggml_tensor> ws(K_chunks);
        std::vector<ggml_tensor *> gw(K_chunks);
        for (size_t c = 0; c < K_chunks; ++c) {
            void * base = (void *) (uintptr_t) (0x20000000ULL + c * 0x08000000ULL);
            wbufs[c] = make_mock_buf(base, 32u * 1024u * 1024u);
            ws[c] = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 16, base, &wbufs[c], HTP_TENSOR_TILED);
            gw[c] = &ws[c];
        }
        // Disjoint buffers for gate and up: K=7 legacy does NOT require colocation!
        ggml_backend_buffer bg = make_mock_buf((void *) 0x10000000ULL, 4u * 1024u * 1024u);
        ggml_backend_buffer bu = make_mock_buf((void *) 0x14000000ULL, 4u * 1024u * 1024u);
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 6, bg.context, &bg, 0);
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 6, bu.context, &bu, 0);
        ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 8, 6, (uint8_t *) bg.context + 0x200000u, &bg, 0);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 6, 1,   (uint8_t *) bg.context + 0x240000u, &bg, 0);
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 6,(uint8_t *) bg.context + 0x280000u, &bg, 0);

        htp_opnode prev = make_glu_op(&glu, &gate, &up);
        htp_opnode cur  = make_slab_n_down_op(&down, gw, &glu, &ids, sess, 0);
        CHECK(htp_fusion_try_fuse(sess, prev, cur), "K=7 disjoint buffers still fuses");
        CHECK(prev.params[15] == HTP_MM_VARIANT_SWIGLU_MMID, "K=7 keeps legacy SWIGLU_MMID");
        CHECK(prev.inputs.size() == 10u && prev.inputs[3] == &up && prev.inputs[4] == gw[1],
              "K=7 layout {w0, gate, ids, up, w1..w6}");
    }

    // 2. Paired single-input GLU with K=8 SLAB_N -> colocated succeeds
    for (int swapped = 0; swapped <= 1; ++swapped) {
        const size_t K_chunks = 8;
        std::vector<ggml_backend_buffer> wbufs(K_chunks);
        std::vector<ggml_tensor> ws(K_chunks);
        std::vector<ggml_tensor *> gw(K_chunks);
        for (size_t c = 0; c < K_chunks; ++c) {
            void * base = (void *) (uintptr_t) (0x20000000ULL + c * 0x08000000ULL);
            wbufs[c] = make_mock_buf(base, 32u * 1024u * 1024u);
            ws[c] = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 16, base, &wbufs[c], HTP_TENSOR_TILED);
            gw[c] = &ws[c];
        }
        ggml_backend_buffer cbuf = make_mock_buf((void *) 0x10000000ULL, 8u * 1024u * 1024u);
        ggml_tensor gate_up = make_tensor(GGML_TYPE_F32, 1024, 8, 6, (uint8_t *) cbuf.context + 0x10000u, &cbuf, 0);
        ggml_tensor glu     = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (uint8_t *) cbuf.context + 0x80000u, &cbuf, 0);
        ggml_tensor ids     = make_tensor(GGML_TYPE_I32, 8, 6, 1,    (uint8_t *) cbuf.context + 0xC0000u, &cbuf, 0);
        ggml_tensor down    = make_tensor(GGML_TYPE_F32, 2048, 8, 6, (uint8_t *) cbuf.context + 0x100000u, &cbuf, 0);
        glu.op_params[1]    = swapped;

        htp_opnode prev = make_glu_op(&glu, &gate_up, nullptr);
        htp_opnode cur  = make_slab_n_down_op(&down, gw, &glu, &ids, sess, 0);
        CHECK(htp_fusion_try_fuse(sess, prev, cur), "K=8 paired GLU (swapped=%d) fuses", swapped);
        CHECK(prev.params[15] == HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED, "K=8 paired variant COLOCATED");
        const int64_t exp_d = swapped ? -(int64_t) (512u * 4u) : (int64_t) (512u * 4u);
        CHECK(htp_mm_unpack_i64_params(prev.params, 4u) == exp_d, "K=8 paired delta=%lld", (long long) exp_d);
    }

    // 3. Negative guards on K=8 colocated SWIGLU+SLAB_N
    auto run_neg = [&](const char * label, auto mutate) {
        const size_t K_chunks = 8;
        std::vector<ggml_backend_buffer> wbufs(K_chunks);
        std::vector<ggml_tensor> ws(K_chunks);
        std::vector<ggml_tensor *> gw(K_chunks);
        for (size_t c = 0; c < K_chunks; ++c) {
            void * base = (void *) (uintptr_t) (0x20000000ULL + c * 0x08000000ULL);
            wbufs[c] = make_mock_buf(base, 32u * 1024u * 1024u);
            ws[c] = make_tensor(GGML_TYPE_Q2_K, 512, 2048, 16, base, &wbufs[c], HTP_TENSOR_TILED);
            gw[c] = &ws[c];
        }
        ggml_backend_buffer cbuf = make_mock_buf((void *) 0x10000000ULL, 8u * 1024u * 1024u);
        ggml_backend_buffer alt  = make_mock_buf((void *) 0x18000000ULL, 8u * 1024u * 1024u);
        ggml_tensor gate = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (uint8_t *) cbuf.context + 0x10000u, &cbuf, 0);
        ggml_tensor up   = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (uint8_t *) cbuf.context + 0x40000u, &cbuf, 0);
        ggml_tensor glu  = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (uint8_t *) cbuf.context + 0x80000u, &cbuf, 0);
        ggml_tensor ids  = make_tensor(GGML_TYPE_I32, 8, 6, 1,    (uint8_t *) cbuf.context + 0xC0000u, &cbuf, 0);
        ggml_tensor down = make_tensor(GGML_TYPE_F32, 2048, 8, 6, (uint8_t *) cbuf.context + 0x100000u, &cbuf, 0);

        mutate(cbuf, alt, ws, gate, up, glu, down);

        htp_opnode prev = make_glu_op(&glu, &gate, &up);
        htp_opnode cur  = make_slab_n_down_op(&down, gw, &glu, &ids, sess, 0);
        CHECK(!htp_fusion_try_fuse(sess, prev, cur), "negative guard rejected: %s", label);
    };

    run_neg("disjoint gate/up buffers", [&](auto &, auto & alt, auto &, auto &, auto & up, auto &, auto &) {
        up.buffer = &alt;
        up.data   = alt.context;
    });
    run_neg("mismatched gate/up nb[1] stride", [&](auto &, auto &, auto &, auto &, auto & up, auto &, auto &) {
        up.nb[1] += 128u;
    });
    run_neg("up out of buffer bounds", [&](auto & cbuf, auto &, auto &, auto &, auto & up, auto &, auto &) {
        up.data = (uint8_t *) cbuf.context + cbuf.size - 16u;
    });
    run_neg("missing get_base on compute buf", [&](auto & cbuf, auto &, auto &, auto &, auto &, auto &, auto &) {
        cbuf.iface.get_base = nullptr;
    });
    run_neg("dst overlaps extra weight w[5]", [&](auto &, auto &, auto & ws, auto &, auto &, auto &, auto & down) {
        down.data = ws[5].data;
    });

    // 4. PR #399 P2 hardening: non-tiled stride mismatch & weight/dst overlap in fuse_mul_mat_id_slab_nx
    {
        g_slab_meta.clear();
        const size_t K_chunks = 8;
        std::vector<ggml_backend_buffer> bufs(K_chunks);
        std::vector<ggml_tensor> wa(K_chunks), wb(K_chunks);
        std::vector<ggml_tensor *> ga(K_chunks), gb(K_chunks);
        for (size_t c = 0; c < K_chunks; ++c) {
            void * base = (void *) (uintptr_t) (0x30000000ULL + c * 0x08000000ULL);
            bufs[c] = make_mock_buf(base, 32u * 1024u * 1024u);
            wa[c] = make_tensor(GGML_TYPE_Q2_K, 2048, 512, 16, base, &bufs[c], HTP_TENSOR_TILED);
            wb[c] = make_tensor(GGML_TYPE_Q2_K, 2048, 512, 16, (uint8_t *) base + 0x01000000u, &bufs[c], HTP_TENSOR_TILED);
            ga[c] = &wa[c]; gb[c] = &wb[c];
        }
        ggml_hexagon_slab_meta ma {}, mb {};
        ma.group = ga; ma.n_local0 = 16; ma.n_slots = 128;
        mb.group = gb; mb.n_local0 = 16; mb.n_slots = 128;
        g_slab_meta[ga[0]] = ma; g_slab_meta[gb[0]] = mb;

        ggml_tensor x   = make_tensor(GGML_TYPE_F32, 2048, 1, 6, (void *) 0x90000000ULL, nullptr, 0);
        ggml_tensor ids = make_tensor(GGML_TYPE_I32, 8, 6, 1,    (void *) 0x91000000ULL, nullptr, 0);
        // Intentionally overlap dst_0 with chunk 4 weight!
        ggml_tensor d0  = make_tensor(GGML_TYPE_F32, 512, 8, 6,  wb[4].data, nullptr, 0);
        ggml_tensor d1  = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (void *) 0x93000000ULL, nullptr, 0);
        htp_opnode prev = make_slab_n_down_op(&d0, ga, &x, &ids, sess, 0);
        htp_opnode cur  = make_slab_n_down_op(&d1, gb, &x, &ids, sess, 0);
        CHECK(!htp_fusion_try_fuse(sess, prev, cur), "PR #399 P2 guard: rejects SLAB_NX when dst overlaps chunk weight");
    }
}

static htp_op_desc make_mm_desc(
        uint32_t opcode,
        std::initializer_list<uint16_t> srcs,
        std::initializer_list<uint16_t> dsts,
        int32_t vtcm_need,
        int32_t variant = HTP_MM_VARIANT_NONE,
        int64_t coloc_delta = 0) {
    htp_op_desc d {};
    d.opcode = opcode;
    for (int i = 0; i < HTP_OP_MAX_INPUTS; ++i) d.src[i] = 0xffffu;
    for (int i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) d.dst[i] = 0xffffu;
    int idx = 0;
    for (uint16_t s : srcs) d.src[idx++] = s;
    idx = 0;
    for (uint16_t dst : dsts) d.dst[idx++] = dst;
    d.params[15] = variant;
    if (variant == HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED) {
        htp_mm_pack_i64_params(d.params, 4u, coloc_delta);
        d.params[6] = 0;
    }
    htp_mm_kernel_params kp {};
    kp.vtcm_size = vtcm_need;
    std::memcpy(d.kernel_params, &kp, sizeof(kp));
    return d;
}

static void test_vtcm_pin_slab_nx_to_coloc_swiglu() {
    const uintptr_t vtcm_base = 0x90000000u;
    const size_t    vtcm_8m   = 8u * 1024u * 1024u;
    const size_t    vtcm_4m   = 4u * 1024u * 1024u;

    // Production Qwen4 B=6 K=8 sequence:
    //   op0: MUL_MAT_ID_SLAB_NX (colocated) -> dst[0]=up (t2, 96 KiB), dst[1]=gate (t3, 96 KiB)
    //   op1: MUL_MAT_ID_SLAB_N (SWIGLU_MMID_COLOCATED, K=8, 10 inputs) -> src[1]=gate (t3), coloc_up=t2, dst[0]=down (t4, 384 KiB)
    //   op2: ADD (WEIGHTED_SUM_SHEXP) -> src[0]=down (t4), dst[0]=out (t5, 48 KiB)
    htp_tensor tens[12] {};
    // t0 = w0 (weight), t1 = x_in, t6 = ids, t7..t11 = extra weights
    tens[0]  = { 0x20000000, 1024 * 1024, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED, HTP_TYPE_Q2_K, 0, 0, {512, 2048, 16, 1}, {84, 168, 344064, 5505024} };
    tens[1]  = { 0x10000000, 48 * 1024,   0,                   HTP_TYPE_F32, 0, 1, {2048, 1, 6, 1}, {4, 8192, 8192, 49152} };
    tens[2]  = { 0x10020000, 96 * 1024,   HTP_TENSOR_FUSEABLE, HTP_TYPE_F32, 0, 2, {512,  8, 6, 1}, {4, 2048, 16384, 98304} }; // up
    tens[3]  = { 0x10040000, 96 * 1024,   HTP_TENSOR_FUSEABLE, HTP_TYPE_F32, 0, 3, {512,  8, 6, 1}, {4, 2048, 16384, 98304} }; // gate
    tens[4]  = { 0x10080000, 384 * 1024,  HTP_TENSOR_FUSEABLE, HTP_TYPE_F32, 0, 4, {2048, 8, 6, 1}, {4, 8192, 65536, 393216} }; // down
    tens[5]  = { 0x10100000, 48 * 1024,   0,                   HTP_TYPE_F32, 0, 5, {2048, 6, 1, 1}, {4, 8192, 49152, 49152} };
    tens[6]  = { 0x10120000, 192,         0,                   HTP_TYPE_I32, 0, 6, {8,    6, 1, 1}, {4, 32, 192, 192} };
    for (int w = 7; w <= 11; ++w) {
        tens[w] = tens[0];
        tens[w].data = 0x20000000u + (uint64_t) (w - 6) * 0x01000000u;
        tens[w].ti   = (uint16_t) w;
    }

    const int64_t up_minus_gate = (int64_t) tens[2].data - (int64_t) tens[3].data; // -128 KiB (negative!)
    htp_op_desc ops[3];
    ops[0] = make_mm_desc(HTP_OP_MUL_MAT_ID_SLAB_NX, {0, 1, 6, 7, 8, 9, 10, 11, 7, 8}, {2, 3}, 1536 * 1024, HTP_MM_VARIANT_SLAB_NX_COLOCATED);
    ops[1] = make_mm_desc(HTP_OP_MUL_MAT_ID_SLAB_N,  {0, 3, 6, 7, 8, 9, 10, 11, 7, 8}, {4},    1536 * 1024, HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED, up_minus_gate);
    ops[2] = make_mm_desc(HTP_OP_ADD,                {4, 5},                           {5},     512 * 1024);
    {
        htp_binary_kernel_params bkp {};
        bkp.vtcm_size = 512 * 1024;
        std::memcpy(ops[2].kernel_params, &bkp, sizeof(bkp));
    }

    // 1. 8 MiB VTCM (v81/v85): pins BOTH up (slot 0, src_slot=0xFE) AND gate (slot 1, src_slot=1)!
    htp_vtcm_pin_bank empty_8m {}, out_8m {};
    empty_8m.low_offset = empty_8m.high_offset = vtcm_8m;
    htp_vtcm_pin_plan_pair(ops, 3, 0, tens, 12, vtcm_base, vtcm_8m, &empty_8m, &out_8m);
    CHECK(out_8m.count == 2u && out_8m.total_bytes == 192u * 1024u,
          "8 MiB VTCM pins BOTH up + gate (count=%u bytes=%zu)", out_8m.count, out_8m.total_bytes);
    CHECK(out_8m.slots[0].ti == 2 && out_8m.slots[0].dst_slot == 0 && out_8m.slots[0].src_slot == HTP_VTCM_PIN_SRC_COLOC_UP,
          "slot 0 binds up -> HTP_VTCM_PIN_SRC_COLOC_UP");
    CHECK(out_8m.slots[1].ti == 3 && out_8m.slots[1].dst_slot == 1 && out_8m.slots[1].src_slot == 1,
          "slot 1 binds gate -> src[1]");
    CHECK(out_8m.slots[0].tens.data != out_8m.slots[1].tens.data, "disjoint VTCM addresses");

    // Verify htp_vtcm_pin_apply_coloc_up computes exact VTCM delta and skips dcache flush!
    {
        int32_t local_params[HTP_OP_MAX_PARAMS];
        std::memcpy(local_params, ops[1].params, sizeof(local_params));
        htp_tensor unpinned_up {};
        const auto up_status = htp_vtcm_pin_apply_coloc_up(
            &ops[1], tens, 12, &out_8m.slots[1].tens, &out_8m, local_params, &unpinned_up);
        CHECK(up_status == HTP_COLOC_UP_SKIP, "both VTCM-pinned -> zero coloc_up dcache flush");
        CHECK(local_params[6] == 1, "local_params[6] == 1 signals VTCM-pinned up");
        uint64_t resolved_up = 0u;
        CHECK(htp_mm_apply_va32_delta(out_8m.slots[1].tens.data, htp_mm_unpack_i64_params(local_params, 4u), &resolved_up),
              "resolved VTCM up VA valid");
        CHECK(resolved_up == out_8m.slots[0].tens.data,
              "resolved VTCM up VA matches pinned up slot exactly");
        // Verify original ops[1].params was NOT mutated!
        CHECK(htp_mm_unpack_i64_params(ops[1].params, 4u) == up_minus_gate && ops[1].params[6] == 0,
              "wire ops[1].params remains unmutated");
    }

    // 2. 4 MiB VTCM (v79) Qwen4 B=6 (2x96 KiB == 192 KiB == HTP_VTCM_PIN_MAX_BYTES_4M): BOTH pin!
    htp_vtcm_pin_bank empty_4m {}, out_4m {};
    empty_4m.low_offset = empty_4m.high_offset = vtcm_4m;
    htp_vtcm_pin_plan_pair(ops, 3, 0, tens, 12, vtcm_base, vtcm_4m, &empty_4m, &out_4m);
    CHECK(out_4m.count == 2u && out_4m.total_bytes == 192u * 1024u,
          "4 MiB VTCM Qwen4 B=6 pins BOTH up + gate (count=%u)", out_4m.count);

    // 3. 4 MiB VTCM MiniCPM5 B=6 (2x144 KiB = 288 KiB > 192 KiB): pins 1 slot (up in VTCM, gate in DDR)!
    {
        htp_tensor mc_tens[12];
        std::memcpy(mc_tens, tens, sizeof(tens));
        mc_tens[2].size = 144u * 1024u; mc_tens[2].ne[0] = 768; mc_tens[2].nb[1] = 3072; mc_tens[2].nb[2] = 24576; mc_tens[2].nb[3] = 147456;
        mc_tens[3].size = 144u * 1024u; mc_tens[3].ne[0] = 768; mc_tens[3].nb[1] = 3072; mc_tens[3].nb[2] = 24576; mc_tens[3].nb[3] = 147456;
        mc_tens[2].data = 0x10020000u;
        mc_tens[3].data = 0x10050000u;
        htp_op_desc mc_ops[3] = { ops[0], ops[1], ops[2] };
        htp_mm_pack_i64_params(mc_ops[1].params, 4u, (int64_t) mc_tens[2].data - (int64_t) mc_tens[3].data);

        htp_vtcm_pin_bank out_mc {};
        htp_vtcm_pin_plan_pair(mc_ops, 3, 0, mc_tens, 12, vtcm_base, vtcm_4m, &empty_4m, &out_mc);
        CHECK(out_mc.count == 1u && out_mc.slots[0].ti == 2 && out_mc.slots[0].src_slot == HTP_VTCM_PIN_SRC_COLOC_UP,
              "4 MiB MiniCPM5 B=6 pins 1 slot (up in VTCM, gate in DDR)");

        int32_t local_params[HTP_OP_MAX_PARAMS];
        std::memcpy(local_params, mc_ops[1].params, sizeof(local_params));
        htp_tensor unpinned_up {};
        // gate stays in DDR (&mc_tens[3]), up is in VTCM (out_mc.slots[0].tens)
        const auto up_status = htp_vtcm_pin_apply_coloc_up(
            &mc_ops[1], mc_tens, 12, &mc_tens[3], &out_mc, local_params, &unpinned_up);
        CHECK(up_status == HTP_COLOC_UP_SKIP && local_params[6] == 1, "up-only VTCM pin skips coloc_up flush and sets flag=1");
        uint64_t resolved_up = 0u;
        CHECK(htp_mm_apply_va32_delta(mc_tens[3].data, htp_mm_unpack_i64_params(local_params, 4u), &resolved_up) &&
              resolved_up == out_mc.slots[0].tens.data,
              "64-bit delta bridges DDR gate -> VTCM up cleanly");

        // 8 MiB VTCM MiniCPM5 B=6 (288 KiB <= 384 KiB): pins BOTH up + gate!
        htp_vtcm_pin_bank out_mc8 {};
        htp_vtcm_pin_plan_pair(mc_ops, 3, 0, mc_tens, 12, vtcm_base, vtcm_8m, &empty_8m, &out_mc8);
        CHECK(out_mc8.count == 2u && out_mc8.total_bytes == 288u * 1024u,
              "8 MiB MiniCPM5 B=6 pins BOTH up + gate (288 KiB)");
    }

    // 4. Gate-only VTCM pin (up in DDR) + Neither pinned (both DDR) -> explicit coloc_up dcache flush!
    {
        htp_vtcm_pin_bank gate_only {};
        gate_only.count = 1;
        gate_only.slots[0] = out_8m.slots[1]; // gate in VTCM, no coloc_up slot
        int32_t local_params[HTP_OP_MAX_PARAMS];
        std::memcpy(local_params, ops[1].params, sizeof(local_params));
        htp_tensor unpinned_up {};
        const auto up_status = htp_vtcm_pin_apply_coloc_up(
            &ops[1], tens, 12, &gate_only.slots[0].tens, &gate_only, local_params, &unpinned_up);
        CHECK(up_status == HTP_COLOC_UP_FLUSH && local_params[6] == 0, "gate-only VTCM pin flushes unpinned DDR up and clears flag");
        CHECK(unpinned_up.data == tens[2].data && (unpinned_up.flags & HTP_TENSOR_VTCM_PINNED) == 0,
              "unpinned_up descriptor points to exact DDR up address");
        uint32_t ds = 0, de = 0;
        CHECK(htp_dcache_tensor_range(&unpinned_up, &ds, &de), "unpinned DDR up is dcache-tracked");
        uint64_t resolved_up = 0u;
        CHECK(htp_mm_apply_va32_delta(gate_only.slots[0].tens.data, htp_mm_unpack_i64_params(local_params, 4u), &resolved_up) &&
              resolved_up == tens[2].data,
              "64-bit delta bridges VTCM gate -> DDR up cleanly");

        // Neither pinned: pin_in = NULL
        std::memcpy(local_params, ops[1].params, sizeof(local_params));
        const auto up_status_none = htp_vtcm_pin_apply_coloc_up(
            &ops[1], tens, 12, &tens[3], nullptr, local_params, &unpinned_up);
        CHECK(up_status_none == HTP_COLOC_UP_FLUSH && local_params[6] == 0 && unpinned_up.data == tens[2].data,
              "neither pinned flushes DDR up and preserves orig delta");
    }

    {
        htp_op_desc malformed = ops[1];
        malformed.params[6] = 1;
        int32_t local_params[HTP_OP_MAX_PARAMS];
        std::memcpy(local_params, malformed.params, sizeof(local_params));
        htp_tensor unpinned_up {};
        CHECK(htp_vtcm_pin_apply_coloc_up(&malformed, tens, 12, &tens[3], nullptr,
                                         local_params, &unpinned_up) == HTP_COLOC_UP_INVALID,
              "wire cannot supply the DSP-local pin flag");
    }

    // 5. gallocr aliasing: down (t4, 384 KiB) completely covers BOTH up (t2) and gate (t3) in DDR!
    //    Because SLAB_NX writes up+gate to VTCM and SWIGLU+SLAB_N writes down to DDR, pinning BOTH
    //    up+gate in VTCM is strictly safe and physically disjoint!
    {
        htp_tensor aliased[12];
        std::memcpy(aliased, tens, sizeof(tens));
        aliased[4].data = 0x10020000u; // covers [0x10020000, 0x10080000) -> completely covers t2 & t3!
        htp_vtcm_pin_bank out_alias {};
        htp_vtcm_pin_plan_pair(ops, 3, 0, aliased, 12, vtcm_base, vtcm_8m, &empty_8m, &out_alias);
        CHECK(out_alias.count == 2u, "gallocr full down-over-gate/up alias STILL pins BOTH up + gate in VTCM");

        htp_op_desc guarded[] = {ops[0], ops[1]};
        htp_mm_kernel_params kp {};
        std::memcpy(&kp, guarded[1].kernel_params, sizeof(kp));
        kp.n_hmx = 1;
        std::memcpy(guarded[1].kernel_params, &kp, sizeof(kp));
        htp_vtcm_pin_plan_pair(guarded, 2, 0, aliased, 12, vtcm_base, vtcm_8m, &empty_8m, &out_alias);
        CHECK(out_alias.count == 0u, "HMX cannot use the HVX alias exception");
        guarded[1] = ops[1];
        guarded[1].src[3] = 2;
        htp_mm_pack_i64_params(guarded[1].params, 4u, 0x80000);
        htp_vtcm_pin_plan_pair(guarded, 2, 0, aliased, 12, vtcm_base, vtcm_8m, &empty_8m, &out_alias);
        CHECK(out_alias.count == 1u && out_alias.slots[0].ti == 3, "colocated slot 3 is not an activation");

        // Partial overlap of down with t2 (does NOT cover all of t2) -> fail-closed for t2!
        aliased[4].data = 0x10030000u; // starts halfway into t2 [0x10020000, 0x10038000)
        htp_vtcm_pin_plan_pair(ops, 3, 0, aliased, 12, vtcm_base, vtcm_8m, &empty_8m, &out_alias);
        CHECK(out_alias.count == 1u && out_alias.slots[0].ti == 3,
              "partial down overlap rejects partially-covered t2, pins fully-covered t3");
    }

    // 6. Later op k >= p+2 implicitly reading coloc_up overlapping t2 -> MUST reject pinning t2!
    {
        htp_op_desc ops_late[3];
        ops_late[0] = make_mm_desc(HTP_OP_MUL_MAT, {0, 1}, {2}, 1024 * 1024);
        ops_late[1] = make_mm_desc(HTP_OP_ADD, {2, 5}, {5}, 512 * 1024);
        {
            htp_binary_kernel_params bkp {};
            bkp.vtcm_size = 512 * 1024;
            std::memcpy(ops_late[1].kernel_params, &bkp, sizeof(bkp));
        }
        // op2 implicitly reads t2 via coloc_up!
        ops_late[2] = ops[1];
        htp_vtcm_pin_bank out_late {};
        htp_vtcm_pin_plan_pair(ops_late, 3, 0, tens, 12, vtcm_base, vtcm_8m, &empty_8m, &out_late);
        CHECK(out_late.count == 0u, "k>=p+2 implicit coloc_up reader blocks VTCM pinning of t2");
    }

    // 7. Malformed colocated op (params[6] != 0 or delta overflow) -> fail closed (0 pins)
    {
        htp_op_desc bad_ops[3] = { ops[0], ops[1], ops[2] };
        bad_ops[1].params[6] = 1;
        htp_vtcm_pin_bank out_bad {};
        htp_vtcm_pin_plan_pair(bad_ops, 3, 0, tens, 12, vtcm_base, vtcm_8m, &empty_8m, &out_bad);
        CHECK(out_bad.count == 0u, "malformed coloc op (params[6]!=0) fails closed");

        bad_ops[1].params[6] = 0;
        htp_mm_pack_i64_params(bad_ops[1].params, 4u, (int64_t) 0xFFFFFFFFLL);
        htp_vtcm_pin_plan_pair(bad_ops, 3, 0, tens, 12, vtcm_base, vtcm_8m, &empty_8m, &out_bad);
        CHECK(out_bad.count == 0u, "malformed coloc op (VA32 overflow) fails closed");
    }
}

int main() {
    const ggml_hexagon_session sess_v79 { "HTP0-v79", 6, 1, 4u * 1024u * 1024u, 1 };
    const ggml_hexagon_session sess_v81 { "HTP0-v81", 8, 1, 8u * 1024u * 1024u, 1 };
    const ggml_hexagon_session sess_v85 { "HTP0-v85", 8, 1, 12u * 1024u * 1024u, 1 };

    unsetenv("GGML_HEXAGON_FUSE_SWIGLU_MMID_HMX");

    test_k8_swiglu_slab_n_positive(&sess_v79, GGML_TYPE_Q2_K, false, 512, 2048, 1, true,  1, false, "v79 Qwen4 Q2_K B=1");
    test_k8_swiglu_slab_n_positive(&sess_v79, GGML_TYPE_Q2_K, false, 512, 2048, 6, true,  1, true,  "v79 Qwen4 Q2_K B=6 dst-ov");
    test_k8_swiglu_slab_n_positive(&sess_v81, GGML_TYPE_Q3_K, false, 512, 2048, 6, false, 0, false, "v81 Qwen4 Q3_K B=6 pos-delta");
    test_k8_swiglu_slab_n_positive(&sess_v85, GGML_TYPE_Q4_0, false, 512, 2048, 6, true,  1, true,  "v85 Qwen4 Q4_0 B=6");
    test_k8_swiglu_slab_n_positive(&sess_v81, GGML_TYPE_Q3_K, true,  768, 2560, 1, true,  0, false, "v81 MiniCPM5 Q3_K_COMPACT B=1");
    test_k8_swiglu_slab_n_positive(&sess_v85, GGML_TYPE_Q3_K, true,  768, 2560, 6, true,  1, true,  "v85 MiniCPM5 Q3_K_COMPACT B=6");

    test_k7_preserves_legacy_and_negative_guards(&sess_v85);
    test_vtcm_pin_slab_nx_to_coloc_swiglu();

    std::printf("test-k8-swiglu-mmid-fusion: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
