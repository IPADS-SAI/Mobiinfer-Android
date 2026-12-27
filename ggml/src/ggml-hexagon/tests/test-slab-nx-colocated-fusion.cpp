// Host-only unit test for colocated K=5..8 HTP_OP_MUL_MAT_ID_SLAB_NX fusion
// (and K=2..4 legacy non-colocated SLAB_NX preservation + fail-closed guards).
// Compiles and links real htp-fusion.cpp, htp-kparams.cpp, and htp-opnode.cpp.

#include "ggml.h"
#include "ggml-backend-impl.h"
#include "ggml-hexagon-config.h"
#include "ggml-hexagon-elastic.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp/matmul-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

// ---- Minimal Hexagon runtime stubs ----
struct ggml_hexagon_session {
    const char * name;
    uint32_t     n_hvx;
    uint32_t     n_hmx;
    size_t       vtcm_size;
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
uint64_t opt_opfusion                   = HTP_FUSE_MUL_MAT_ID_NX;

const char * htp_session_name(const ggml_hexagon_session * sess) { return sess->name; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session *) { return 1; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * sess) { return sess->vtcm_size; }
bool         htp_session_has_capability(const ggml_hexagon_session *, uint32_t) { return true; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor *) { return false; }

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor * t) { return t && t->extra != nullptr; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}

static std::unordered_map<const ggml_tensor *, ggml_hexagon_slab_meta> g_slab_meta;
static uint64_t g_nx_count = 0;

bool ggml_hexagon_slab_meta_get(const ggml_tensor * t, ggml_hexagon_slab_meta * out) {
    auto it = g_slab_meta.find(t);
    if (it == g_slab_meta.end()) return false;
    *out = it->second;
    return true;
}
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) { g_nx_count++; }

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_WEIGHTS; }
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
    b.usage          = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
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

static htp_opnode make_slab_n_op(ggml_tensor * node, const std::vector<ggml_tensor *> & group,
                                 ggml_tensor * x, ggml_tensor * ids,
                                 const ggml_hexagon_session * sess, int32_t op_param0) {
    node->op     = GGML_OP_MUL_MAT_ID;
    node->src[0] = group[0];
    node->src[1] = x;
    node->src[2] = ids;
    node->op_params[0] = op_param0;

    htp_opnode op;
    op.node   = node;
    op.opcode = HTP_OP_MUL_MAT_ID_SLAB_N;
    op.inputs = { group[0], x, ids };
    for (size_t i = 1; i < group.size(); ++i) {
        op.inputs.push_back(group[i] ? group[i] : group[0]);
    }
    op.outputs = { node };
    op.params[0] = op_param0;

    htp_mm_kernel_params kp {};
    htp_kparams_solve_mmidnx(sess, group[0], x, node, 1, &kp);
    kp.slab_n_slots   = (uint32_t) (group.size() * (size_t) group[0]->ne[2]);
    kp.slab_n_local0  = (uint32_t) group[0]->ne[2];
    kp.slab_n_weights = (uint32_t) group.size();
    op.set_kparams(kp);
    return op;
}

static void test_k8_colocated_positive(const ggml_hexagon_session * sess, ggml_type wt,
                                       bool compact, int64_t K, int64_t N, int64_t B,
                                       uint32_t inact_mask, bool neg_offset, int32_t p0,
                                       const char * label) {
    g_slab_meta.clear();
    const size_t K_chunks = 8;
    const int64_t per = 16;
    const size_t row_sz = compact ? htp_q3k_compact_slab_size((uint32_t) K) / 32u
                                  : htp_tiled_row_size(wt, hex_round_up(K, 32));
    const size_t fam_bytes = hex_round_up(row_sz * (size_t) hex_round_up(N, 32) * (size_t) per, 128u);

    std::vector<ggml_backend_buffer> bufs(K_chunks);
    std::vector<ggml_tensor> wa(K_chunks), wb(K_chunks);
    std::vector<ggml_tensor *> ga(K_chunks, nullptr), gb(K_chunks, nullptr);
    int32_t expected_deltas[8] = {0};

    const uint64_t flags = (uint64_t) HTP_TENSOR_TILED | (compact ? (uint64_t) HTP_TENSOR_Q3K_COMPACT : 0ULL);
    for (size_t c = 0; c < K_chunks; ++c) {
        if (inact_mask & (1u << c)) continue;
        const size_t gap = 256u * (c + 1u);
        const size_t buf_sz = 2u * fam_bytes + gap + 4096u;
        void * base = (void *) (uintptr_t) (0x10000000ULL + c * 0x10000000ULL);
        bufs[c] = make_mock_buf(base, buf_sz);
        uint8_t * pa = (uint8_t *) base + (neg_offset ? (fam_bytes + gap) : 0u);
        uint8_t * pb = (uint8_t *) base + (neg_offset ? 0u : (fam_bytes + gap));
        expected_deltas[c] = (int32_t) ((intptr_t) pb - (intptr_t) pa);
        wa[c] = make_tensor(wt, K, N, per, pa, &bufs[c], flags);
        wb[c] = make_tensor(wt, K, N, per, pb, &bufs[c], flags);
        ga[c] = &wa[c];
        gb[c] = &wb[c];
    }

    ggml_hexagon_slab_meta ma {}, mb {};
    ma.group = ga; ma.n_local0 = (uint32_t) per; ma.n_slots = (uint32_t) (K_chunks * per);
    mb.group = gb; mb.n_local0 = (uint32_t) per; mb.n_slots = (uint32_t) (K_chunks * per);
    g_slab_meta[ga[0]] = ma;
    g_slab_meta[gb[0]] = mb;

    ggml_tensor x   = make_tensor(GGML_TYPE_F32, K, 1, B, (void *) 0x90000000ULL, nullptr, 0);
    ggml_tensor ids = make_tensor(GGML_TYPE_I32, 8, B, 1, (void *) 0x91000000ULL, nullptr, 0);
    ggml_tensor d0  = make_tensor(GGML_TYPE_F32, N, 8, B, (void *) 0x92000000ULL, nullptr, 0);
    ggml_tensor d1  = make_tensor(GGML_TYPE_F32, N, 8, B, (void *) 0x93000000ULL, nullptr, 0);

    htp_opnode prev = make_slab_n_op(&d0, ga, &x, &ids, sess, p0);
    htp_opnode cur  = make_slab_n_op(&d1, gb, &x, &ids, sess, p0);

    const bool ok = htp_fusion_try_fuse(sess, prev, cur);
    CHECK(ok, "%s: expected colocated SLAB_NX fusion", label);
    CHECK(prev.opcode == HTP_OP_MUL_MAT_ID_SLAB_NX, "%s: opcode is SLAB_NX", label);
    CHECK(prev.params[15] == HTP_MM_VARIANT_SLAB_NX_COLOCATED, "%s: variant is COLOCATED", label);
    CHECK(prev.params[0] == p0, "%s: params[0] preserved", label);
    CHECK(prev.inputs.size() == 10u, "%s: inputs.size == 10 (fits HTP_OP_MAX_INPUTS)", label);
    CHECK(prev.inputs[0] == ga[0] && prev.inputs[1] == &x && prev.inputs[2] == &ids,
          "%s: src[0..2] = {w0_a, x, ids}", label);
    CHECK(prev.outputs.size() == 2u && prev.outputs[0] == &d0 && prev.outputs[1] == &d1,
          "%s: outputs = {d0, d1}", label);
    const auto * kp = prev.kparams<htp_mm_kernel_params>();
    CHECK(kp->n_weights == 2 && kp->slab_n_weights == 8 && kp->slab_n_slots == 128 &&
          kp->slab_n_local0 == inact_mask && kp->slab_n_local0_1 == inact_mask,
          "%s: kparams metadata", label);
    const bool expect_hmx = (B > 32);
    CHECK((kp->n_hmx != 0) == expect_hmx, "%s: n_hmx=%u matches B=%lld", label, kp->n_hmx, (long long) B);
    for (size_t c = 0; c < K_chunks; ++c) {
        CHECK(prev.params[4 + c] == expected_deltas[c],
              "%s: delta[%zu] %d == %d", label, c, prev.params[4 + c], expected_deltas[c]);
    }
}

static void test_k4_preserves_legacy(const ggml_hexagon_session * sess) {
    g_slab_meta.clear();
    const size_t K_chunks = 4;
    const int64_t per = 16;
    const uint64_t flags = HTP_TENSOR_TILED;

    // Disjoint buffers per family — legacy K=4 path must STILL fuse without colocated mode!
    std::vector<ggml_backend_buffer> ba(K_chunks), bb(K_chunks);
    std::vector<ggml_tensor> wa(K_chunks), wb(K_chunks);
    std::vector<ggml_tensor *> ga(K_chunks), gb(K_chunks);
    for (size_t c = 0; c < K_chunks; ++c) {
        ba[c] = make_mock_buf((void *) (uintptr_t) (0x10000000ULL + c * 0x10000000ULL), 64u * 1024u * 1024u);
        bb[c] = make_mock_buf((void *) (uintptr_t) (0x50000000ULL + c * 0x10000000ULL), 64u * 1024u * 1024u);
        wa[c] = make_tensor(GGML_TYPE_Q2_K, 2048, 512, per, ba[c].context, &ba[c], flags);
        wb[c] = make_tensor(GGML_TYPE_Q2_K, 2048, 512, per, bb[c].context, &bb[c], flags);
        ga[c] = &wa[c]; gb[c] = &wb[c];
    }
    ggml_hexagon_slab_meta ma {}, mb {};
    ma.group = ga; ma.n_local0 = per; ma.n_slots = K_chunks * per;
    mb.group = gb; mb.n_local0 = per; mb.n_slots = K_chunks * per;
    g_slab_meta[ga[0]] = ma; g_slab_meta[gb[0]] = mb;

    ggml_tensor x   = make_tensor(GGML_TYPE_F32, 2048, 1, 6, (void *) 0x90000000ULL, nullptr, 0);
    ggml_tensor ids = make_tensor(GGML_TYPE_I32, 8, 6, 1,    (void *) 0x91000000ULL, nullptr, 0);
    ggml_tensor d0  = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (void *) 0x92000000ULL, nullptr, 0);
    ggml_tensor d1  = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (void *) 0x93000000ULL, nullptr, 0);

    htp_opnode prev = make_slab_n_op(&d0, ga, &x, &ids, sess, 0);
    htp_opnode cur  = make_slab_n_op(&d1, gb, &x, &ids, sess, 0);

    CHECK(htp_fusion_try_fuse(sess, prev, cur), "K=4 disjoint still fuses");
    CHECK(prev.opcode == HTP_OP_MUL_MAT_ID_SLAB_NX, "K=4 opcode SLAB_NX");
    CHECK(prev.params[15] == HTP_MM_VARIANT_NONE, "K=4 keeps legacy HTP_MM_VARIANT_NONE");
    CHECK(prev.inputs.size() == 10u, "K=4 legacy inputs.size == 2*4+2 == 10");
}

static void test_k8_negative_guards(const ggml_hexagon_session * sess) {
    const size_t K_chunks = 8;
    const int64_t per = 16;
    const uint64_t flags = HTP_TENSOR_TILED;
    const size_t row_sz = htp_tiled_row_size(GGML_TYPE_Q2_K, 2048);
    const size_t fam_bytes = hex_round_up(row_sz * 512u * (size_t) per, 128u);

    auto run_mutated = [&](const char * label, auto mutate) {
        g_slab_meta.clear();
        std::vector<ggml_backend_buffer> bufs(K_chunks);
        ggml_backend_buffer alt_buf = make_mock_buf((void *) 0x80000000ULL, 64u * 1024u * 1024u);
        std::vector<ggml_tensor> wa(K_chunks), wb(K_chunks);
        std::vector<ggml_tensor *> ga(K_chunks), gb(K_chunks);
        for (size_t c = 0; c < K_chunks; ++c) {
            void * base = (void *) (uintptr_t) (0x10000000ULL + c * 0x10000000ULL);
            bufs[c] = make_mock_buf(base, 2u * fam_bytes + 4096u);
            wa[c] = make_tensor(GGML_TYPE_Q2_K, 2048, 512, per, base, &bufs[c], flags);
            wb[c] = make_tensor(GGML_TYPE_Q2_K, 2048, 512, per, (uint8_t *) base + fam_bytes, &bufs[c], flags);
            ga[c] = &wa[c]; gb[c] = &wb[c];
        }
        ggml_tensor x   = make_tensor(GGML_TYPE_F32, 2048, 1, 6, (void *) 0x90000000ULL, nullptr, 0);
        ggml_tensor ids = make_tensor(GGML_TYPE_I32, 8, 6, 1,    (void *) 0x91000000ULL, nullptr, 0);
        ggml_tensor d0  = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (void *) 0x92000000ULL, nullptr, 0);
        ggml_tensor d1  = make_tensor(GGML_TYPE_F32, 512, 8, 6,  (void *) 0x93000000ULL, nullptr, 0);

        mutate(bufs, alt_buf, wa, wb, ga, gb, d0, d1);

        ggml_hexagon_slab_meta ma {}, mb {};
        ma.group = ga; ma.n_local0 = per; ma.n_slots = K_chunks * per;
        mb.group = gb; mb.n_local0 = per; mb.n_slots = K_chunks * per;
        g_slab_meta[ga[0]] = ma; g_slab_meta[gb[0]] = mb;

        htp_opnode prev = make_slab_n_op(&d0, ga, &x, &ids, sess, 0);
        htp_opnode cur  = make_slab_n_op(&d1, gb, &x, &ids, sess, 0);
        const bool ok = htp_fusion_try_fuse(sess, prev, cur);
        CHECK(!ok, "negative guard rejected: %s", label);
    };

    run_mutated("disjoint chunk 3 buffer", [&](auto &, auto & alt, auto &, auto & wb, auto &, auto &, auto &, auto &) {
        wb[3].buffer = &alt;
        wb[3].data   = alt.context;
    });
    run_mutated("mismatched inactive mask", [&](auto &, auto &, auto &, auto &, auto & ga, auto &, auto &, auto &) {
        ga[7] = nullptr;
    });
    run_mutated("tb out of buffer bounds", [&](auto & bufs, auto &, auto &, auto & wb, auto &, auto &, auto &, auto &) {
        wb[2].data = (uint8_t *) bufs[2].context + bufs[2].size - 16u;
    });
    run_mutated("diff > INT32_MAX", [&](auto & bufs, auto &, auto &, auto & wb, auto &, auto &, auto &, auto &) {
        bufs[1].size = (size_t) INT32_MAX + 2u * fam_bytes + 4096u;
        wb[1].data   = (uint8_t *) bufs[1].context + (size_t) INT32_MAX + 128u;
    });
    run_mutated("overlapping outputs dst0==dst1", [&](auto &, auto &, auto &, auto &, auto &, auto &, auto & d0, auto & d1) {
        d1.data = d0.data;
    });
    run_mutated("mismatched compact flag on peer 4", [&](auto &, auto &, auto & wa, auto & wb, auto &, auto &, auto &, auto &) {
        for (size_t c = 0; c < K_chunks; ++c) {
            wa[c].type = GGML_TYPE_Q3_K;
            wb[c].type = GGML_TYPE_Q3_K;
        }
        wb[4].extra = (void *) (uintptr_t) (HTP_TENSOR_TILED | HTP_TENSOR_Q3K_COMPACT);
    });
    run_mutated("missing get_base iface", [&](auto & bufs, auto &, auto &, auto &, auto &, auto &, auto &, auto &) {
        bufs[0].iface.get_base = nullptr;
    });
}

static void test_int_hmx_slot_count(const ggml_hexagon_session * sess) {
    g_slab_meta.clear();
    auto w = make_tensor(GGML_TYPE_IQ3_NL_G16, 1536, 512, 8, (void *) 0x10000000ULL, nullptr, HTP_TENSOR_TILED);
    auto x = make_tensor(GGML_TYPE_F32, 1536, 1, 1024, (void *) 0x20000000ULL, nullptr, 0);
    auto ids = make_tensor(GGML_TYPE_I32, 2, 1024, 1, (void *) 0x30000000ULL, nullptr, 0);
    auto y = make_tensor(GGML_TYPE_F32, 512, 2, 1024, (void *) 0x40000000ULL, nullptr, 0);
    y.op = GGML_OP_MUL_MAT_ID;
    y.src[0] = &w;
    y.src[1] = &x;
    y.src[2] = &ids;
    const auto saved = opt_int_hmx;
    opt_int_hmx.group_tiles = 64;
    opt_int_hmx.projections = ggml_hexagon_int_hmx_config::scope::experts;
    opt_int_hmx.automatic = true;

    auto check_int = [&](bool expect, const char * label) {
        htp_mm_kernel_params kp {};
        CHECK(htp_kparams_solve_mmidnx(sess, &w, &x, &y, 2, &kp) && kp.n_hmx, "%s HMX plan", label);
        CHECK((kp.w8a8_group_tiles != 0) == expect, "%s integer selection", label);
    };
    check_int(true, "eight local experts");
    y.op_params[0] = 1;
    check_int(true, "split prefill preserves skipped rows");
    y.op_params[3] = GGML_PREC_F32;
    check_int(false, "routed precision override");
    y.op_params[3] = GGML_PREC_DEFAULT;
    auto & meta = g_slab_meta[&w];
    meta.n_local0 = 8;
    meta.n_slots = 16;
    check_int(true, "two slabs at the top-2 limit");
    meta.n_slots = 64;
    check_int(false, "slabs exceed top-2 limit");
    meta.chunk_routes = &ids;
    check_int(false, "routed chunks exceed top-2 limit");
    meta.n_slots = 8;
    meta.registry_slots = 64;
    check_int(false, "registry exceeds top-2 limit");
    opt_int_hmx.automatic = false;
    check_int(true, "fixed group override with registry");
    opt_int_hmx = saved;
    g_slab_meta.clear();
}

int main() {
    const ggml_hexagon_session sess_v79 { "HTP0-v79", 6, 1, 8u * 1024u * 1024u };
    const ggml_hexagon_session sess_v85 { "HTP0-v85", 8, 1, 12u * 1024u * 1024u };

    test_int_hmx_slot_count(&sess_v79);
    test_int_hmx_slot_count(&sess_v85);
    test_k8_colocated_positive(&sess_v79, GGML_TYPE_Q2_K, false, 2048, 512, 1,  0xE0u, false, 0, "v79 Q2_K B=1");
    test_k8_colocated_positive(&sess_v79, GGML_TYPE_Q2_K, false, 2048, 512, 6,  0xC0u, false, 1, "v79 Q2_K B=6 split");
    test_k8_colocated_positive(&sess_v79, GGML_TYPE_Q3_K, true,  2048, 512, 6,  0x80u, true,  1, "v79 Q3_K_COMPACT B=6 neg");
    test_k8_colocated_positive(&sess_v85, GGML_TYPE_Q4_0, false, 2048, 512, 6,  0x00u, false, 1, "v85 Q4_0 B=6 full-8");
    test_k8_colocated_positive(&sess_v85, GGML_TYPE_Q3_K, false, 2560, 768, 6,  0xC0u, true,  0, "v85 MiniCPM5 Q3_K B=6");
    test_k8_colocated_positive(&sess_v85, GGML_TYPE_Q2_K, false, 2048, 512, 64, 0xC0u, false, 0, "v85 Q2_K B=64 HMX");
    test_k4_preserves_legacy(&sess_v85);
    test_k8_negative_guards(&sess_v85);

    std::printf("test-slab-nx-colocated-fusion: %d passed, %d failed (nx_count=%llu)\n",
                g_pass, g_fail, (unsigned long long) g_nx_count);
    return g_fail == 0 ? 0 : 1;
}
