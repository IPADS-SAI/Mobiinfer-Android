// Host-only C++17 unit test for Full-Attention Output Gate (CONT+SIGMOID+MUL -> 1),
// RMS_NORM_MUL + ROPE, and [RMS_NORM_MUL +] ROPE(K) + SET_ROWS(K -> cache_k) fusions.
// Links real htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp, ggml.c, ggml-quants.c.
// Run via: ggml/src/ggml-hexagon/tests/run-attn-gate-norm-rope-fusion-test.sh

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/get-rows-ops.h"
#include "htp/glu-ops.h"
#include "htp/htp-dcache.h"
#include "htp/htp-vtcm-pin.h"
#include "htp/rope-ops.h"
#include "htp/set-rows-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
int    opt_mm_select                  = 3;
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
uint64_t opt_opfusion                 = 1;
int    opt_vtcm_pin                   = 1;
int    opt_rt_repack                  = 0;
int    opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char *        name            = "HTP0-mock";
    size_t              vtcm_size       = 4u * 1024u * 1024u; // conservative 4 MiB default
    uint32_t            n_hvx           = 6;
    uint32_t            n_hmx           = 1;
    uint32_t            mdev_count      = 0; // single-HTP on real devices reports 0
    uint32_t            caps            = 0xffffffffu;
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
#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

struct test_arena {
    std::vector<uint8_t> mem;
    ggml_context *       ctx = nullptr;
    uintptr_t            next_va = 0x10000000u;

    test_arena() : mem(16u * 1024u * 1024u, 0) {
        ggml_init_params p{};
        p.mem_size   = mem.size();
        p.mem_buffer = mem.data();
        p.no_alloc   = true;
        ctx = ggml_init(p);
    }
    ~test_arena() {
        if (ctx) ggml_free(ctx);
    }

    void assign_data(ggml_tensor * t) {
        if (!t || t->data) return;
        if (t->view_src) {
            assign_data(t->view_src);
            t->data = (uint8_t *) t->view_src->data + t->view_offs;
            return;
        }
        size_t sz = (ggml_nbytes(t) + 255u) & ~size_t(255u);
        if (sz < 256u) sz = 256u;
        t->data = (void *) next_va;
        next_va += sz + 4096u; // guaranteed non-overlapping unless explicitly aliased
    }

    void assign_graph(ggml_cgraph * gf) {
        for (int i = 0; i < gf->n_leafs; ++i) assign_data(gf->leafs[i]);
        for (int i = 0; i < gf->n_nodes; ++i) assign_data(gf->nodes[i]);
    }
};

// Simulate op_batch enqueue + fusion exactly like ggml-hexagon.cpp
static std::vector<htp_opnode> run_batch(const ggml_hexagon_session * sess, ggml_cgraph * gf,
                                         const std::vector<uint32_t> * custom_flags = nullptr) {
    htp_fusion_tag_graph(gf);
    std::vector<htp_opnode> batch;
    std::vector<uint32_t>   flags;

    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * node = gf->nodes[i];
        if (ggml_op_is_empty(node->op)) continue;
        htp_op_code opc = htp_op_remap(node);
        if (opc == HTP_OP_INVALID) continue;

        htp_opnode op(opc, node);
        if (!htp_kparams_solve(sess, op)) {
            continue;
        }
        const uint32_t fl = (custom_flags && (size_t) i < custom_flags->size()) ? (*custom_flags)[i] : 0u;

        if (opt_opfusion && !batch.empty() && flags.back() == 0u && fl == 0u &&
            htp_fusion_try_fuse(sess, batch.back(), op)) {
            if (batch.back().opcode == HTP_OP_GLU_SIGMOID && batch.size() >= 2) {
                unsigned int rm_idx = 0;
                if (htp_fusion_try_fuse_cont_glu_sigmoid(sess, batch.data(), (unsigned int) batch.size(), flags.data(), rm_idx)) {
                    batch.erase(batch.begin() + rm_idx);
                    flags.erase(flags.begin() + rm_idx);
                }
                if (batch.size() >= 2 &&
                    htp_fusion_try_fuse_hadamard_glu_sigmoid(sess, batch.data(), (unsigned int) batch.size(), flags.data(), rm_idx)) {
                    batch.erase(batch.begin() + rm_idx);
                    flags.erase(flags.begin() + rm_idx);
                }
            }
            continue;
        }

        batch.push_back(std::move(op));
        flags.push_back(fl);

        if (opt_opfusion && batch.back().opcode == HTP_OP_GLU_SIGMOID && batch.size() >= 2) {
            unsigned int rm_idx = 0;
            if (htp_fusion_try_fuse_cont_glu_sigmoid(sess, batch.data(), (unsigned int) batch.size(), flags.data(), rm_idx)) {
                batch.erase(batch.begin() + rm_idx);
                flags.erase(flags.begin() + rm_idx);
            }
            if (batch.size() >= 2 &&
                htp_fusion_try_fuse_hadamard_glu_sigmoid(sess, batch.data(), (unsigned int) batch.size(), flags.data(), rm_idx)) {
                batch.erase(batch.begin() + rm_idx);
                flags.erase(flags.begin() + rm_idx);
            }
        }
    }
    return batch;
}

// ---------------------------------------------------------------------------
// Part A tests: Full-Attn Output Gate CONT(strided view) + SIGMOID + MUL -> 1
// ---------------------------------------------------------------------------
static void test_part_a_fusions() {
    ggml_hexagon_session sess;
    const int64_t D = 256, H = 16, T = 6;

    // A1: Positive — Qwen4 / Qwen3.5 interleaved [q | gate] uniform-stride 3D view (3 ops -> 1 op)
    {
        test_arena a;
        ggml_tensor * qcur_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * attn_pregate = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D * H, T);
        ggml_tensor * gate_view    = ggml_view_3d(a.ctx, qcur_full, D, H, T,
                                                  sizeof(float) * 2 * D,
                                                  sizeof(float) * 2 * D * H,
                                                  sizeof(float) * D);
        ggml_tensor * gate         = ggml_cont_2d(a.ctx, gate_view, D * H, T);
        ggml_tensor * gate_sig     = ggml_sigmoid(a.ctx, gate);
        ggml_tensor * out          = ggml_mul(a.ctx, attn_pregate, gate_sig);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, out);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "A1: expected 1 fused op, got %zu", ops.size());
        if (ops.size() == 1) {
            CHECK(ops[0].opcode == HTP_OP_GLU_SIGMOID, "A1: expected HTP_OP_GLU_SIGMOID");
            CHECK(ops[0].params[15] == HTP_GLU_VARIANT_NONE, "A1: expected uniform 2D variant NONE");
            CHECK(ops[0].inputs[0]->data == gate_view->data, "A1: src0 must point directly to gate_view");
            CHECK(ops[0].inputs[0]->ne[0] == D && ops[0].inputs[0]->ne[1] == H * T, "A1: collapsed shape [D, H*T]");
            CHECK(ops[0].inputs[0]->nb[1] == sizeof(float) * 2 * D, "A1: strided nb[1] preserved");
            CHECK(ops[0].outputs[0]->data == out->data, "A1: dst matches attn_gated");
            CHECK((ggml_hexagon_tensor_get_flags(ops[0].inputs[0]) & (HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE)) == 0,
                  "A1: strided src0 must never carry FUSEABLE/HOST_PINNABLE");
            CHECK((ggml_hexagon_tensor_get_flags(ops[0].outputs[0]) & (HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_PINNABLE)) == 0,
                  "A1: fused dst dummy must not carry FUSEABLE/HOST_PINNABLE");
        }
    }

    // A2: Positive — General 3D strided view (nb[2] > ne[1]*nb[1]) -> HTP_GLU_VARIANT_STRIDED_3D
    {
        test_arena a;
        const int64_t D3 = 128, H3 = 4, T3 = 3;
        ggml_tensor * backing      = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D3 * (H3 + 2), T3);
        ggml_tensor * attn_pregate = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D3 * H3, T3);
        ggml_tensor * gate_view    = ggml_view_3d(a.ctx, backing, D3, H3, T3,
                                                  sizeof(float) * 2 * D3,
                                                  sizeof(float) * 2 * D3 * (H3 + 2),
                                                  sizeof(float) * D3);
        ggml_tensor * gate         = ggml_cont_2d(a.ctx, gate_view, D3 * H3, T3);
        ggml_tensor * gate_sig     = ggml_sigmoid(a.ctx, gate);
        ggml_tensor * out          = ggml_mul(a.ctx, attn_pregate, gate_sig);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, out);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "A2: expected 1 fused op, got %zu", ops.size());
        if (ops.size() == 1) {
            CHECK(ops[0].opcode == HTP_OP_GLU_SIGMOID, "A2: expected HTP_OP_GLU_SIGMOID");
            CHECK(ops[0].params[15] == HTP_GLU_VARIANT_STRIDED_3D, "A2: expected HTP_GLU_VARIANT_STRIDED_3D");
            CHECK(ops[0].inputs[0]->ne[0] == D3 && ops[0].inputs[0]->ne[1] == H3 && ops[0].inputs[0]->ne[2] == T3, "A2: 3D shape preserved");
            CHECK(ops[0].inputs[0]->nb[2] == sizeof(float) * 2 * D3 * (H3 + 2), "A2: 3D nb[2] preserved");
            htp_op_desc desc{};
            desc.opcode = ops[0].opcode;
            memcpy(desc.params, ops[0].params, sizeof(desc.params));
            memcpy(desc.kernel_params, ops[0].kernel_params, sizeof(desc.kernel_params));
            CHECK(htp_vtcm_pin_op_vtcm_need(&desc) == SIZE_MAX,
                  "A2: HTP_GLU_VARIANT_STRIDED_3D must conservatively decline VTCM pinning (SIZE_MAX)");
        }
    }

    // A3: Negative — multi-consumer gate (CONT output used twice) must NOT elide CONT
    {
        test_arena a;
        ggml_tensor * qcur_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * attn_pregate = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D * H, T);
        ggml_tensor * gate_view    = ggml_view_3d(a.ctx, qcur_full, D, H, T,
                                                  sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, sizeof(float) * D);
        ggml_tensor * gate         = ggml_cont_2d(a.ctx, gate_view, D * H, T);
        ggml_tensor * gate_sig     = ggml_sigmoid(a.ctx, gate);
        ggml_tensor * out          = ggml_mul(a.ctx, attn_pregate, gate_sig);
        ggml_tensor * extra        = ggml_add(a.ctx, out, gate); // 2nd consumer of gate!

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, extra);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 3, "A3: multi-consumer gate must keep CONT (expected 3 ops: CONT, GLU_SIGMOID, ADD; got %zu)", ops.size());
        CHECK(ops[0].opcode == HTP_OP_CPY, "A3: CONT must remain");
    }

    // A4: Negative — non-contiguous attn_pregate must NOT fuse CONT
    {
        test_arena a;
        ggml_tensor * qcur_full = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * big_attn  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * attn_nc   = ggml_view_2d(a.ctx, big_attn, D * H, T, sizeof(float) * 2 * D * H, 0);
        ggml_tensor * gate_view = ggml_view_3d(a.ctx, qcur_full, D, H, T,
                                               sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, sizeof(float) * D);
        ggml_tensor * gate      = ggml_cont_2d(a.ctx, gate_view, D * H, T);
        ggml_tensor * gate_sig  = ggml_sigmoid(a.ctx, gate);
        ggml_tensor * out       = ggml_mul(a.ctx, attn_nc, gate_sig);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, out);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        bool cont_kept = false;
        for (const auto & o : ops) if (o.opcode == HTP_OP_CPY) cont_kept = true;
        CHECK(cont_kept, "A4: non-contiguous attn_out must NOT elide CONT");
    }

    // A5: Negative — opt_fuse_attn_rope=0 bisection disables CONT elision
    {
        opt_fuse_attn_rope = 0;
        test_arena a;
        ggml_tensor * qcur_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * attn_pregate = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D * H, T);
        ggml_tensor * gate_view    = ggml_view_3d(a.ctx, qcur_full, D, H, T,
                                                  sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, sizeof(float) * D);
        ggml_tensor * gate         = ggml_cont_2d(a.ctx, gate_view, D * H, T);
        ggml_tensor * gate_sig     = ggml_sigmoid(a.ctx, gate);
        ggml_tensor * out          = ggml_mul(a.ctx, attn_pregate, gate_sig);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, out);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        opt_fuse_attn_rope = 1;
        CHECK(ops.size() == 2, "A5: opt_fuse_attn_rope=0 must leave CONT+GLU_SIGMOID (got %zu)", ops.size());
    }

    // A6: Negative — intervening write into Qcur_full prevents non-adjacent CONT elision
    {
        test_arena a;
        ggml_tensor * qcur_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * attn_pregate = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D * H, T);
        ggml_tensor * gate_view    = ggml_view_3d(a.ctx, qcur_full, D, H, T,
                                                  sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, sizeof(float) * D);
        ggml_tensor * gate         = ggml_cont_2d(a.ctx, gate_view, D * H, T);
        ggml_tensor * dummy_add    = ggml_add(a.ctx, qcur_full, qcur_full);
        ggml_tensor * gate_sig     = ggml_sigmoid(a.ctx, gate);
        ggml_tensor * out          = ggml_mul(a.ctx, attn_pregate, gate_sig);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, gate);
        ggml_build_forward_expand(gf, dummy_add);
        ggml_build_forward_expand(gf, out);
        a.assign_graph(gf);
        // Alias dummy_add output onto qcur_full to simulate intervening overwrite hazard
        dummy_add->data = qcur_full->data;

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 3, "A6: intervening overwrite of gate_view must block CONT elision (got %zu)", ops.size());
    }

    // A7: Negative — /q4_nf name guard blocks fusion
    {
        test_arena a;
        ggml_tensor * qcur_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * attn_pregate = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D * H, T);
        ggml_tensor * gate_view    = ggml_view_3d(a.ctx, qcur_full, D, H, T,
                                                  sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, sizeof(float) * D);
        ggml_tensor * gate         = ggml_cont_2d(a.ctx, gate_view, D * H, T);
        ggml_set_name(gate, "gate/q4_nf");
        ggml_tensor * gate_sig     = ggml_sigmoid(a.ctx, gate);
        ggml_tensor * out          = ggml_mul(a.ctx, attn_pregate, gate_sig);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, out);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 2, "A7: /q4_nf CONT must not be elided (got %zu)", ops.size());
    }

    std::printf("Part A host tests: OK\n");
}

// ---------------------------------------------------------------------------
// Part B & C tests: RMS_NORM_MUL + ROPE & [RMS_NORM_MUL +] ROPE + SET_ROWS
// ---------------------------------------------------------------------------
static void test_part_bc_fusions() {
    ggml_hexagon_session sess;
    const int64_t D = 256, H = 16, H_kv = 2, T = 6, KV_ROWS = 128;
    int sections[4] = { 11, 11, 10, 0 };

    // B1: Positive — Strided Qcur_view -> RMS_NORM -> MUL(q_norm) -> IMRoPE (3 ops -> 1 op)
    {
        test_arena a;
        ggml_tensor * qcur_full = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * q_view    = ggml_view_3d(a.ctx, qcur_full, D, H, T,
                                               sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, 0);
        ggml_tensor * q_gamma   = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos       = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * q_norm    = ggml_rms_norm(a.ctx, q_view, 1e-6f);
        ggml_tensor * q_scaled  = ggml_mul(a.ctx, q_norm, q_gamma);
        ggml_tensor * q_rope    = ggml_rope_multi(a.ctx, q_scaled, pos, nullptr,
                                                  64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                  1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, q_rope);
        a.assign_graph(gf);

        // Verify htp_fusion_max packs RMS_NORM + MUL + ROPE together against reordering!
        int idx_rms = -1;
        for (int ni = 0; ni < gf->n_nodes; ++ni) {
            if (gf->nodes[ni] == q_norm) { idx_rms = ni; break; }
        }
        CHECK(idx_rms >= 0, "B1: q_norm not found in graph");
        int fmax = (idx_rms >= 0) ? htp_fusion_max(gf, idx_rms) : 0;
        CHECK(fmax == 3, "B1: expected htp_fusion_max(RMS_NORM+MUL+ROPE)==3, got %d", fmax);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "B1: expected 1 fused op, got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_rope_kernel_params>();
            CHECK(ops[0].opcode == HTP_OP_ROPE, "B1: expected HTP_OP_ROPE");
            CHECK(kp->fuse_flags == HTP_ROPE_FUSE_RMS_NORM_MUL, "B1: fuse_flags=0x%x", kp->fuse_flags);
            CHECK(kp->rms_weight_slot == 2, "B1: rms_weight_slot=%u", kp->rms_weight_slot);
            CHECK(fabsf(kp->rms_eps - 1e-6f) < 1e-12f, "B1: rms_eps mismatch");
            CHECK(ops[0].inputs.size() == 3 && ops[0].inputs[0] == q_view && ops[0].inputs[2] == q_gamma, "B1: inputs mismatch");
            CHECK(ops[0].outputs[0] == q_rope, "B1: output mismatch");
            CHECK(kp->vtcm_size <= sess.vtcm_size, "B1: 4 MiB VTCM safety");
        }
    }

    // B2: Negative — RMS_NORM_MUL -> multi-use VIEW -> ROPE must NOT elide RMS_NORM_MUL
    {
        test_arena a;
        ggml_tensor * q_raw    = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H, T);
        ggml_tensor * q_gamma  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos      = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * q_norm   = ggml_rms_norm(a.ctx, q_raw, 1e-6f);
        ggml_tensor * q_scaled = ggml_mul(a.ctx, q_norm, q_gamma);
        ggml_tensor * q_view   = ggml_view_3d(a.ctx, q_scaled, D, H, T,
                                              q_scaled->nb[1], q_scaled->nb[2], 0);
        ggml_tensor * q_rope   = ggml_rope_multi(a.ctx, q_view, pos, nullptr,
                                                 64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * q_extra  = ggml_add(a.ctx, q_rope, q_view); // 2nd consumer on q_view!

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, q_extra);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 3, "B2: RMS_NORM_MUL -> multi-use VIEW -> ROPE must NOT fuse (got %zu ops)", ops.size());
        if (ops.size() == 3) {
            CHECK(ops[0].opcode == HTP_OP_RMS_NORM_MUL, "B2: RMS_NORM_MUL must remain separate");
            CHECK(ops[1].opcode == HTP_OP_ROPE && ops[1].kparams<htp_rope_kernel_params>()->fuse_flags == 0u,
                  "B2: ROPE must remain unfused");
        }
    }

    // B3: Negative — RMS_NORM_MUL -> OUTPUT-flagged VIEW -> ROPE must NOT elide RMS_NORM_MUL
    {
        test_arena a;
        ggml_tensor * q_raw    = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H, T);
        ggml_tensor * q_gamma  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos      = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * q_norm   = ggml_rms_norm(a.ctx, q_raw, 1e-6f);
        ggml_tensor * q_scaled = ggml_mul(a.ctx, q_norm, q_gamma);
        ggml_tensor * q_view   = ggml_view_3d(a.ctx, q_scaled, D, H, T,
                                              q_scaled->nb[1], q_scaled->nb[2], 0);
        ggml_set_output(q_view);
        ggml_tensor * q_rope   = ggml_rope_multi(a.ctx, q_view, pos, nullptr,
                                                 64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, q_rope);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 2, "B3: RMS_NORM_MUL -> OUTPUT VIEW -> ROPE must NOT fuse (got %zu ops)", ops.size());
        if (ops.size() == 2) {
            CHECK(ops[0].opcode == HTP_OP_RMS_NORM_MUL, "B3: RMS_NORM_MUL must remain separate");
            CHECK(ops[1].opcode == HTP_OP_ROPE && ops[1].kparams<htp_rope_kernel_params>()->fuse_flags == 0u,
                  "B3: ROPE must remain unfused");
        }
    }

    // C1: Positive — Full 4->1 chain: RMS_NORM + MUL(k_norm) + IMRoPE + SET_ROWS(K -> cache_k) for F16 and Q8_0
    for (ggml_type kv_type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * k_gamma = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, kv_type, D * H_kv, KV_ROWS);

        ggml_tensor * k_norm  = ggml_rms_norm(a.ctx, k_raw, 1e-6f);
        ggml_tensor * k_mul   = ggml_mul(a.ctx, k_norm, k_gamma);
        ggml_tensor * k_rope  = ggml_rope_multi(a.ctx, k_mul, pos, nullptr,
                                                64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, D * H_kv, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "C1(%s): expected 1 fused op (4->1), got %zu", ggml_type_name(kv_type), ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_rope_kernel_params>();
            CHECK(ops[0].opcode == HTP_OP_ROPE, "C1: expected HTP_OP_ROPE");
            CHECK(kp->fuse_flags == (HTP_ROPE_FUSE_RMS_NORM_MUL | HTP_ROPE_FUSE_SET_ROWS), "C1: flags=0x%x", kp->fuse_flags);
            CHECK(kp->rms_weight_slot == 2 && kp->row_idx_slot == 3, "C1: slots mismatch");
            CHECK(ops[0].inputs.size() == 4 && ops[0].inputs[3] == k_idxs, "C1: inputs mismatch");
            CHECK(ops[0].outputs[0] == k_set && ops[0].outputs[0]->type == kv_type, "C1: output mismatch");
            CHECK(kp->vtcm_size <= sess.vtcm_size, "C1: 4 MiB VTCM safety");
        }
    }

    // C2: Positive — Standalone ROPE(with freq_factors) + SET_ROWS (2->1)
    {
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, 128, 4, T);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
        ggml_tensor * ff      = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, 64);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128 * 4, KV_ROWS);
        ggml_tensor * k_rope  = ggml_rope_ext(a.ctx, k_raw, pos, ff, 128, GGML_ROPE_TYPE_NEOX, 32768,
                                              1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, 128 * 4, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "C2: expected 1 fused op, got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_rope_kernel_params>();
            CHECK(kp->fuse_flags == (HTP_ROPE_FUSE_SET_ROWS | HTP_ROPE_FUSE_HAS_FF), "C2: HAS_FF must be set");
            CHECK(kp->row_idx_slot == 3 && ops[0].inputs[2] == ff && ops[0].inputs[3] == k_idxs, "C2: ff/idx slots");
        }
    }

    // C3: Negative — multi-consumer K (k_rope used by both SET_ROWS and another op) must NOT fuse SET_ROWS
    {
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, D * H_kv, KV_ROWS);
        ggml_tensor * k_rope  = ggml_rope_multi(a.ctx, k_raw, pos, nullptr,
                                                64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, D * H_kv, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);
        ggml_tensor * k_use2  = ggml_add(a.ctx, k_rope, k_rope); // 2nd consumer!

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        ggml_build_forward_expand(gf, k_use2);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 3, "C3: multi-consumer K must NOT fuse SET_ROWS (got %zu ops)", ops.size());
    }

    // C4: Negative — Q8_0 unaligned head_dim (e.g. D=48, not multiple of 32) must NOT fuse SET_ROWS
    {
        test_arena a;
        const int64_t D_bad = 48;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D_bad, 2, T);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_Q8_0, D_bad * 2, KV_ROWS);
        ggml_tensor * k_rope  = ggml_rope_ext(a.ctx, k_raw, pos, nullptr, 32, GGML_ROPE_TYPE_NEOX, 32768,
                                              1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, D_bad * 2, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 2, "C4: unaligned Q8_0 head_dim=48 must NOT fuse SET_ROWS (got %zu)", ops.size());
    }

    // C5: Negative — extended (DMA64) row_idx must NOT fuse SET_ROWS
    {
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, D * H_kv, KV_ROWS);
        ggml_tensor * k_rope  = ggml_rope_multi(a.ctx, k_raw, pos, nullptr,
                                                64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, D * H_kv, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        sess.extended_tensor = k_idxs;
        htp_opnode set_op(HTP_OP_SET_ROWS, k_set);
        CHECK(!htp_kparams_solve(&sess, set_op),
              "C5: extended row_idx must reject standalone SET_ROWS kparams for clean CPU fallback");
        auto ops = run_batch(&sess, gf);
        sess.extended_tensor = nullptr;
        CHECK(ops.size() == 1 && ops[0].opcode == HTP_OP_ROPE &&
              ops[0].kparams<htp_rope_kernel_params>()->fuse_flags == 0u,
              "C5: extended row_idx must NOT fuse SET_ROWS and must fall back SET_ROWS cleanly (got %zu ops)", ops.size());
    }

    // C6: Negative — tight VTCM budget rejects fusion cleanly without crash
    {
        ggml_hexagon_session tiny_sess = sess;
        tiny_sess.vtcm_size = 8u * 1024u; // too small for ROPE+SET_ROWS (needs > 16 KiB)
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, D * H_kv, KV_ROWS);
        ggml_tensor * k_rope  = ggml_rope_multi(a.ctx, k_raw, pos, nullptr,
                                                64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, D * H_kv, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        auto ops = run_batch(&tiny_sess, gf);
        bool sr_fused = false;
        for (const auto & o : ops) {
            if (o.opcode == HTP_OP_ROPE && (o.kparams<htp_rope_kernel_params>()->fuse_flags & HTP_ROPE_FUSE_SET_ROWS)) {
                sr_fused = true;
            }
        }
        CHECK(!sr_fused, "C6: tiny VTCM budget must reject ROPE+SET_ROWS fusion");
    }

    // C7: Negative — multi-HTP (mdev_count > 1) must NOT fuse SET_ROWS
    {
        ggml_hexagon_session multi_sess = sess;
        multi_sess.mdev_count = 2;
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, D * H_kv, KV_ROWS);
        ggml_tensor * k_rope  = ggml_rope_multi(a.ctx, k_raw, pos, nullptr,
                                                64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, D * H_kv, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        auto ops = run_batch(&multi_sess, gf);
        CHECK(ops.size() == 2, "C7: multi-HTP must NOT fuse ROPE+SET_ROWS (got %zu)", ops.size());
    }

    // C8: Negative — opt_fuse_attn_rope=0 disables both Part B and Part C cleanly
    {
        opt_fuse_attn_rope = 0;
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * k_gamma = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T * 4);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, D * H_kv, KV_ROWS);

        ggml_tensor * k_norm  = ggml_rms_norm(a.ctx, k_raw, 1e-6f);
        ggml_tensor * k_mul   = ggml_mul(a.ctx, k_norm, k_gamma);
        ggml_tensor * k_rope  = ggml_rope_multi(a.ctx, k_mul, pos, nullptr,
                                                64, sections, GGML_ROPE_TYPE_IMROPE, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_2d    = ggml_view_2d(a.ctx, k_rope, D * H_kv, T, k_rope->nb[2], 0);
        ggml_tensor * k_set   = ggml_set_rows(a.ctx, cache_k, k_2d, k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        opt_fuse_attn_rope = 1;
        CHECK(ops.size() == 3, "C8: opt_fuse_attn_rope=0 must keep RMS_NORM_MUL, ROPE, SET_ROWS (got %zu)", ops.size());
    }

    // C9: Verify htp_dcache_scope_set_rows_dst narrows fused ROPE+SET_ROWS KV range accurately
    {
        struct htp_tensor fake_src0{};
        fake_src0.data  = 0x20000000u;
        fake_src0.type  = HTP_TYPE_F32;
        fake_src0.ne[0] = (uint32_t) (D * H_kv);
        fake_src0.ne[1] = (uint32_t) T;
        fake_src0.ne[2] = 1;
        fake_src0.ne[3] = 1;
        fake_src0.size  = (uint32_t) (D * H_kv * T * 4);

        int64_t idx_vals[6] = { 100, 101, 102, 103, 104, 105 };
        struct htp_tensor idx_t{};
        idx_t.data  = 0x20100000u;
        idx_t.type  = HTP_TYPE_I64;
        idx_t.ne[0] = (uint32_t) T;
        idx_t.ne[1] = idx_t.ne[2] = idx_t.ne[3] = 1;
        idx_t.nb[0] = sizeof(int64_t);
        idx_t.size  = sizeof(idx_vals);

        const uint32_t row_bytes = (uint32_t) ((D * H_kv / 32) * 34); // Q8_0 = 544 B
        struct htp_tensor dst_t{};
        dst_t.data  = 0x30000000u;
        dst_t.type  = HTP_TYPE_Q8_0;
        dst_t.ne[0] = (uint32_t) (D * H_kv);
        dst_t.ne[1] = 4096;
        dst_t.ne[2] = 1;
        dst_t.ne[3] = 1;
        dst_t.nb[1] = row_bytes;
        dst_t.size  = 4096u * row_bytes;

        struct htp_tensor scoped{};
        int rc = htp_dcache_scope_set_rows_dst(&fake_src0, &idx_t, idx_vals, &dst_t, &scoped);
        CHECK(rc == 1, "C9: dcache scope should narrow Q8_0 KV write (rc=%d)", rc);
        CHECK(scoped.data == dst_t.data + 100u * row_bytes, "C9: scoped start addr mismatch");
        CHECK(scoped.size == 6u * row_bytes, "C9: scoped size=%u expected %u", scoped.size, 6u * row_bytes);
    }

    std::printf("Part B & C host tests: OK\n");
}

// ---------------------------------------------------------------------------
// Part D tests: ROPE + POST_SCALE + HADAMARD (+ PERMUTE_F16 / SET_ROWS),
//               HADAMARD + CPY(F16), and HADAMARD + CONT + GLU_SIGMOID
// ---------------------------------------------------------------------------
static ggml_tensor * make_hadamard_node(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    const int64_t n = rot->ne[0];
    ggml_tensor * res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur) / n);
    res = ggml_mul_mat(ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

static void test_part_d_hadamard_fusions() {
    ggml_hexagon_session sess;
    const int64_t D = 256, H = 16, H_kv = 2, T = 7, KV_ROWS = 64;

    // D1: Positive — RMS_NORM_MUL + ROPE + MUL(qsa_q_scale [D, H]) + HADAMARD(256) -> 1 op
    {
        test_arena a;
        ggml_tensor * q_full  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * q_raw   = ggml_view_3d(a.ctx, q_full, D, H, T, sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, 0);
        ggml_tensor * gamma   = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
        ggml_tensor * q_scale = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D, H);
        ggml_tensor * rot_k   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 256, 256);

        ggml_tensor * q = ggml_mul(a.ctx, ggml_rms_norm(a.ctx, q_raw, 1e-6f), gamma);
        q = ggml_rope_ext(a.ctx, q, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                          1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        q = ggml_mul(a.ctx, q, q_scale);
        q = make_hadamard_node(a.ctx, q, rot_k);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, q);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "D1: expected 1 fused op (5->1), got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_rope_kernel_params>();
            const uint32_t want = HTP_ROPE_FUSE_RMS_NORM_MUL | HTP_ROPE_FUSE_POST_SCALE | HTP_ROPE_FUSE_HADAMARD;
            CHECK(ops[0].opcode == HTP_OP_ROPE && kp->fuse_flags == want, "D1: flags=0x%x want 0x%x", kp->fuse_flags, want);
            CHECK(kp->hadamard_n == 256u && kp->post_scale_slot == 3 && ops[0].inputs[3] == q_scale, "D1: params mismatch");
        }
    }

    // D2: Positive — RMS_NORM_MUL + ROPE + HADAMARD(256) + PERMUTE(0,2,1,3) + CPY(F16) -> 1 op
    {
        test_arena a;
        ggml_tensor * k_raw  = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * gamma  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos    = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
        ggml_tensor * rot_k  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 256, 256);

        ggml_tensor * k = ggml_mul(a.ctx, ggml_rms_norm(a.ctx, k_raw, 1e-6f), gamma);
        k = ggml_rope_ext(a.ctx, k, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                          1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = make_hadamard_node(a.ctx, k, rot_k);
        ggml_tensor * k_f16 = ggml_cast(a.ctx, ggml_permute(a.ctx, k, 0, 2, 1, 3), GGML_TYPE_F16);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_f16);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "D2: expected 1 fused op (5->1), got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_rope_kernel_params>();
            const uint32_t want = HTP_ROPE_FUSE_RMS_NORM_MUL | HTP_ROPE_FUSE_HADAMARD | HTP_ROPE_FUSE_PERMUTE_F16;
            CHECK(ops[0].opcode == HTP_OP_ROPE && kp->fuse_flags == want && kp->hadamard_n == 256u,
                  "D2: flags=0x%x had=%u", kp->fuse_flags, kp->hadamard_n);
            CHECK(ops[0].outputs[0] == k_f16 && ops[0].outputs[0]->type == GGML_TYPE_F16, "D2: output mismatch");
        }
    }

    // D3: Positive — RMS_NORM_MUL + ROPE + HADAMARD(256) + SET_ROWS(Q8_0) -> 1 op (Qwen4 target K)
    {
        test_arena a;
        ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * gamma   = ggml_new_tensor_1d(a.ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
        ggml_tensor * rot_k   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 256, 256);
        ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
        ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_Q8_0, D * H_kv, KV_ROWS);

        ggml_tensor * k = ggml_mul(a.ctx, ggml_rms_norm(a.ctx, k_raw, 1e-6f), gamma);
        k = ggml_rope_ext(a.ctx, k, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                          1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = make_hadamard_node(a.ctx, k, rot_k);
        ggml_tensor * k_set = ggml_set_rows(a.ctx, cache_k, ggml_reshape_2d(a.ctx, k, D * H_kv, T), k_idxs);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, k_set);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "D3: expected 1 fused op (5->1), got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_rope_kernel_params>();
            const uint32_t want = HTP_ROPE_FUSE_RMS_NORM_MUL | HTP_ROPE_FUSE_HADAMARD | HTP_ROPE_FUSE_SET_ROWS;
            CHECK(ops[0].opcode == HTP_OP_ROPE && kp->fuse_flags == want && kp->hadamard_n == 256u,
                  "D3: flags=0x%x had=%u", kp->fuse_flags, kp->hadamard_n);
        }
    }

    // D4: Positive — HADAMARD(64) + PERMUTE(0,2,1,3) + CPY(F16) -> 1 op (DSpine V_blk)
    {
        test_arena a;
        ggml_tensor * v_raw = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * rot_v = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * v_rot = make_hadamard_node(a.ctx, v_raw, rot_v);
        ggml_tensor * v_f16 = ggml_cast(a.ctx, ggml_permute(a.ctx, v_rot, 0, 2, 1, 3), GGML_TYPE_F16);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, v_f16);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "D4: expected 1 fused op (2->1), got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_copy_kernel_params>();
            CHECK(ops[0].opcode == HTP_OP_CPY && kp->u.convert.hadamard_n == 64u,
                  "D4: opc=%d had=%u", (int) ops[0].opcode, kp->u.convert.hadamard_n);
        }
    }

    // D5: Positive — HADAMARD(64) + CONT(gate_view) + SIGMOID + MUL -> 1 op (DSpine & Qwen4 O)
    {
        test_arena a;
        ggml_tensor * q_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
        ggml_tensor * o_raw     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D * H, T);
        ggml_tensor * rot_v     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * o_rot     = make_hadamard_node(a.ctx, o_raw, rot_v);
        ggml_tensor * gate_view = ggml_view_3d(a.ctx, q_full, D, H, T,
                                               sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, sizeof(float) * D);
        ggml_tensor * gate      = ggml_cont_2d(a.ctx, gate_view, D * H, T);
        ggml_tensor * out       = ggml_mul(a.ctx, o_rot, ggml_sigmoid(a.ctx, gate));

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, out);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "D5: expected 1 fused op (4->1), got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_glu_kernel_params>();
            CHECK(ops[0].opcode == HTP_OP_GLU_SIGMOID && kp->src1_hadamard_n == 64u,
                  "D5: opc=%d had=%u", (int) ops[0].opcode, kp->src1_hadamard_n);
            CHECK(ops[0].inputs[1]->data == o_raw->data, "D5: src1 must point directly to o_raw");
        }
    }

    // D6: Negative — multi-use HADAMARD must NOT fuse into CPY(F16)
    {
        test_arena a;
        ggml_tensor * v_raw = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
        ggml_tensor * rot_v = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * v_rot = make_hadamard_node(a.ctx, v_raw, rot_v);
        ggml_tensor * v_f16 = ggml_cast(a.ctx, ggml_permute(a.ctx, v_rot, 0, 2, 1, 3), GGML_TYPE_F16);
        ggml_tensor * v_dup = ggml_add(a.ctx, v_rot, v_rot);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, v_f16);
        ggml_build_forward_expand(gf, v_dup);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 3, "D6: multi-use HADAMARD must NOT fuse (got %zu ops)", ops.size());
    }

    // D7: Positive — direct same-shape HADAMARD(64) -> CPY(F16) reuses had_in directly (zero dummy)
    {
        test_arena a;
        ggml_tensor * x     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 16);
        ggml_tensor * rot   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * h_out = ggml_mul_mat(a.ctx, rot, x);
        ggml_mul_mat_set_hint(h_out, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_tensor * y_f16 = ggml_cast(a.ctx, h_out, GGML_TYPE_F16);

        ggml_cgraph * gf = ggml_new_graph(a.ctx);
        ggml_build_forward_expand(gf, y_f16);
        a.assign_graph(gf);

        auto ops = run_batch(&sess, gf);
        CHECK(ops.size() == 1, "D7: direct HADAMARD->CPY(F16) expected 1 op, got %zu", ops.size());
        if (ops.size() == 1) {
            const auto * kp = ops[0].kparams<htp_copy_kernel_params>();
            CHECK(ops[0].opcode == HTP_OP_CPY && kp->u.convert.hadamard_n == 64u, "D7: had=%u", kp->u.convert.hadamard_n);
            CHECK(ops[0].inputs[0] == x && ops[0].dummy.empty(), "D7: direct reuse must avoid dummy tensor");
        }
    }

    // D8: Negative — fuse_hadamard_cpy_f16 rejects unaligned nb[1], ne[0] % had_n != 0, and view_offs != 0
    {
        // D8a: non-had_n-aligned nb[1] view (had_n=64 -> 256B, nb[1]=96*4=384B, valid CPY stride >= 256B)
        {
            test_arena a;
            ggml_tensor * x     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 16);
            ggml_tensor * rot   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
            ggml_tensor * h_out = ggml_mul_mat(a.ctx, rot, x);
            ggml_mul_mat_set_hint(h_out, GGML_HINT_SRC0_IS_HADAMARD);
            ggml_tensor * v_bad = ggml_view_2d(a.ctx, h_out, 64, 16, 96 * sizeof(float), 0);
            ggml_tensor * y_f16 = ggml_cast(a.ctx, v_bad, GGML_TYPE_F16);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, y_f16);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2 && ops[0].opcode == HTP_OP_HADAMARD && ops[1].opcode == HTP_OP_CPY,
                  "D8a: unaligned nb[1] view must NOT fuse (got %zu ops)", ops.size());
        }
        // D8b: ne[0] % had_n != 0 (had_n=64, reshaped ne[0]=32)
        {
            test_arena a;
            ggml_tensor * x     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 16);
            ggml_tensor * rot   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
            ggml_tensor * h_out = ggml_mul_mat(a.ctx, rot, x);
            ggml_mul_mat_set_hint(h_out, GGML_HINT_SRC0_IS_HADAMARD);
            ggml_tensor * r_bad = ggml_reshape_2d(a.ctx, h_out, 32, 32);
            ggml_tensor * y_f16 = ggml_cast(a.ctx, r_bad, GGML_TYPE_F16);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, y_f16);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2, "D8b: ne[0] %% had_n != 0 must NOT fuse (got %zu ops)", ops.size());
        }
        // D8c: view_offs != 0
        {
            test_arena a;
            ggml_tensor * x     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 16);
            ggml_tensor * rot   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
            ggml_tensor * h_out = ggml_mul_mat(a.ctx, rot, x);
            ggml_mul_mat_set_hint(h_out, GGML_HINT_SRC0_IS_HADAMARD);
            ggml_tensor * v_off = ggml_view_2d(a.ctx, h_out, 64, 8, 64 * sizeof(float), 64 * sizeof(float));
            ggml_tensor * y_f16 = ggml_cast(a.ctx, v_off, GGML_TYPE_F16);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, y_f16);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2, "D8c: view_offs != 0 must NOT fuse (got %zu ops)", ops.size());
        }
    }

    // D9: Negative — fuse_rope_post_scale guards: broadcast [D, 1], mutual exclusion w/ PERMUTE_F16 & SET_ROWS, multi-use ROPE
    {
        // D9a: broadcast [D, 1] scale must NOT fuse into POST_SCALE (requires [D, H])
        {
            test_arena a;
            ggml_tensor * q_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H, T);
            ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
            ggml_tensor * scale1d = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D, 1);
            ggml_tensor * q       = ggml_rope_ext(a.ctx, q_raw, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                                  1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * q_mul   = ggml_mul(a.ctx, q, scale1d);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, q_mul);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2, "D9a: broadcast [D,1] scale must NOT fuse POST_SCALE (got %zu ops)", ops.size());
        }
        // D9b: POST_SCALE + PERMUTE_F16 mutual exclusion (POST_SCALE fuses, CPY stays separate)
        {
            test_arena a;
            ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
            ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
            ggml_tensor * k_scale = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D, H_kv);
            ggml_tensor * k       = ggml_rope_ext(a.ctx, k_raw, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                                  1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_mul(a.ctx, k, k_scale);
            ggml_tensor * k_f16 = ggml_cast(a.ctx, ggml_permute(a.ctx, k, 0, 2, 1, 3), GGML_TYPE_F16);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, k_f16);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2, "D9b: POST_SCALE+PERMUTE_F16 must not co-fuse (got %zu ops)", ops.size());
            if (ops.size() == 2) {
                const auto * kp = ops[0].kparams<htp_rope_kernel_params>();
                CHECK((kp->fuse_flags & HTP_ROPE_FUSE_POST_SCALE) != 0u &&
                      (kp->fuse_flags & HTP_ROPE_FUSE_PERMUTE_F16) == 0u, "D9b: flags=0x%x", kp->fuse_flags);
            }
        }
        // D9c: POST_SCALE + SET_ROWS mutual exclusion (POST_SCALE fuses, SET_ROWS stays separate)
        {
            test_arena a;
            ggml_tensor * k_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
            ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
            ggml_tensor * k_scale = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D, H_kv);
            ggml_tensor * k_idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, T);
            ggml_tensor * cache_k = ggml_new_tensor_2d(a.ctx, GGML_TYPE_Q8_0, D * H_kv, KV_ROWS);
            ggml_tensor * k       = ggml_rope_ext(a.ctx, k_raw, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                                  1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_mul(a.ctx, k, k_scale);
            ggml_tensor * k_set = ggml_set_rows(a.ctx, cache_k, ggml_reshape_2d(a.ctx, k, D * H_kv, T), k_idxs);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, k_set);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2, "D9c: POST_SCALE+SET_ROWS must not co-fuse (got %zu ops)", ops.size());
        }
        // D9d: multi-use ROPE must NOT fuse POST_SCALE
        {
            test_arena a;
            ggml_tensor * q_raw   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H, T);
            ggml_tensor * pos     = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
            ggml_tensor * q_scale = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D, H);
            ggml_tensor * q       = ggml_rope_ext(a.ctx, q_raw, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                                  1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * q_mul   = ggml_mul(a.ctx, q, q_scale);
            ggml_tensor * q_dup   = ggml_add(a.ctx, q, q);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, q_mul);
            ggml_build_forward_expand(gf, q_dup);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 3, "D9d: multi-use ROPE must NOT fuse POST_SCALE (got %zu ops)", ops.size());
        }
    }

    // D10: Negative — fuse_rope_hadamard guards: cross-head had_n > D, multi-use/OUTPUT intermediate
    {
        // D10a: cross-head had_n=256 > D=128 must NOT fuse
        {
            test_arena a;
            ggml_tensor * k_raw = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, 128, 2, T);
            ggml_tensor * pos   = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
            ggml_tensor * rot   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 256, 256);
            ggml_tensor * k     = ggml_rope_ext(a.ctx, k_raw, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * k_h   = make_hadamard_node(a.ctx, k, rot);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, k_h);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2, "D10a: cross-head had_n=256 > D=128 must NOT fuse (got %zu ops)", ops.size());
        }
        // D10b: OUTPUT-flagged ROPE intermediate must NOT fuse HADAMARD
        {
            test_arena a;
            ggml_tensor * k_raw = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
            ggml_tensor * pos   = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
            ggml_tensor * rot   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 256, 256);
            ggml_tensor * k     = ggml_rope_ext(a.ctx, k_raw, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_set_output(k);
            ggml_tensor * k_h   = make_hadamard_node(a.ctx, k, rot);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, k_h);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 2, "D10b: OUTPUT-flagged ROPE must NOT fuse HADAMARD (got %zu ops)", ops.size());
        }
        // D10c: multi-use RESHAPE intermediate must NOT fuse HADAMARD
        {
            test_arena a;
            ggml_tensor * k_raw = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, D, H_kv, T);
            ggml_tensor * pos   = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, T);
            ggml_tensor * rot   = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 256, 256);
            ggml_tensor * k     = ggml_rope_ext(a.ctx, k_raw, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                                1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * k_r   = ggml_reshape_2d(a.ctx, k, 256, H_kv * T);
            ggml_tensor * k_h   = ggml_mul_mat(a.ctx, rot, k_r);
            ggml_mul_mat_set_hint(k_h, GGML_HINT_SRC0_IS_HADAMARD);
            ggml_tensor * k_dup = ggml_add(a.ctx, k_r, k_r);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, k_h);
            ggml_build_forward_expand(gf, k_dup);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            CHECK(ops.size() == 3, "D10c: multi-use RESHAPE must NOT fuse HADAMARD (got %zu ops)", ops.size());
        }
    }

    // D11: Negative — hadamard_glu_sigmoid guards: multi-use HADAMARD and D % had_n != 0
    {
        // D11a: multi-use HADAMARD must NOT fuse into GLU_SIGMOID
        {
            test_arena a;
            ggml_tensor * q_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D * H, T);
            ggml_tensor * o_raw     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D * H, T);
            ggml_tensor * rot_v     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 64);
            ggml_tensor * o_rot     = make_hadamard_node(a.ctx, o_raw, rot_v);
            ggml_tensor * gate_view = ggml_view_3d(a.ctx, q_full, D, H, T,
                                                   sizeof(float) * 2 * D, sizeof(float) * 2 * D * H, sizeof(float) * D);
            ggml_tensor * gate      = ggml_cont_2d(a.ctx, gate_view, D * H, T);
            ggml_tensor * out       = ggml_mul(a.ctx, o_rot, ggml_sigmoid(a.ctx, gate));
            ggml_tensor * o_dup     = ggml_add(a.ctx, o_rot, o_rot);

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, out);
            ggml_build_forward_expand(gf, o_dup);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            bool has_had_glu = false;
            for (const auto & op : ops) {
                if (op.opcode == HTP_OP_GLU_SIGMOID && op.kparams<htp_glu_kernel_params>()->src1_hadamard_n != 0u) {
                    has_had_glu = true;
                }
            }
            CHECK(!has_had_glu, "D11a: multi-use HADAMARD must NOT fuse into GLU_SIGMOID");
        }
        // D11b: D % had_n != 0 (D=128, had_n=256) must NOT fuse HADAMARD into collapsed CONT+GLU_SIGMOID
        {
            test_arena a;
            const int64_t D2 = 128, H2 = 4;
            ggml_tensor * q_full    = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 2 * D2 * H2, T);
            ggml_tensor * o_raw     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, D2 * H2, T);
            ggml_tensor * rot_v     = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 256, 256);
            ggml_tensor * o_rot     = make_hadamard_node(a.ctx, o_raw, rot_v);
            ggml_tensor * gate_view = ggml_view_3d(a.ctx, q_full, D2, H2, T,
                                                   sizeof(float) * 2 * D2, sizeof(float) * 2 * D2 * H2, sizeof(float) * D2);
            ggml_tensor * gate      = ggml_cont_2d(a.ctx, gate_view, D2 * H2, T);
            ggml_tensor * out       = ggml_mul(a.ctx, o_rot, ggml_sigmoid(a.ctx, gate));

            ggml_cgraph * gf = ggml_new_graph(a.ctx);
            ggml_build_forward_expand(gf, out);
            a.assign_graph(gf);

            auto ops = run_batch(&sess, gf);
            bool has_bad_glu = false;
            for (const auto & op : ops) {
                if (op.opcode == HTP_OP_GLU_SIGMOID && op.kparams<htp_glu_kernel_params>()->src1_hadamard_n != 0u &&
                    (op.inputs[1]->ne[0] % (int64_t) op.kparams<htp_glu_kernel_params>()->src1_hadamard_n) != 0) {
                    has_bad_glu = true;
                }
            }
            CHECK(!has_bad_glu && ops.size() == 2, "D11b: D=128 %% had_n=256 != 0 must NOT fuse (got %zu ops)", ops.size());
        }
    }

    std::printf("Part D Hadamard/post-scale host tests: OK\n");
}

// ---------------------------------------------------------------------------
// Part E tests: VTCM layout builder row_size==0 all-zero symmetry &
//               SET_ROWS / ROPE Host kparams contract guards
// ---------------------------------------------------------------------------
template <typename T>
static bool is_all_zero(const T & v) {
    const auto * p = reinterpret_cast<const uint8_t *>(&v);
    for (size_t i = 0; i < sizeof(T); ++i) {
        if (p[i] != 0u) return false;
    }
    return true;
}

static void test_part_e_layout_and_kparams_guards() {
    ggml_hexagon_session sess;

    // E1: htp_set_rows_vtcm_layout_build — unaligned / zero / unknown inputs yield all-zero layout
    {
        const struct { int type; uint32_t ne00; uint32_t n_hvx; const char * label; } bad_cases[] = {
            { HTP_TYPE_Q8_0,  48,  4, "Q8_0 ne00=48" },
            { HTP_TYPE_Q4_0,  16,  4, "Q4_0 ne00=16" },
            { HTP_TYPE_TQ4_0, 32,  4, "TQ4_0 ne00=32" },
            { HTP_TYPE_TQ3_0, 32,  4, "TQ3_0 ne00=32" },
            { HTP_TYPE_F16,    0,  4, "F16 ne00=0" },
            { HTP_TYPE_F16,  128,  0, "F16 n_hvx=0" },
            { 9999,          128,  4, "unknown type" },
        };
        for (const auto & tc : bad_cases) {
            htp_set_rows_vtcm_layout L;
            std::memset(&L, 0xAA, sizeof(L));
            htp_set_rows_vtcm_layout_build(&L, tc.type, tc.ne00, tc.n_hvx);
            CHECK(is_all_zero(L), "E1: set_rows layout must be all-zero for %s", tc.label);
        }

        htp_set_rows_vtcm_layout L_ok;
        std::memset(&L_ok, 0xAA, sizeof(L_ok));
        htp_set_rows_vtcm_layout_build(&L_ok, HTP_TYPE_Q8_0, 256, 4);
        CHECK(L_ok.total_bytes > 0u && L_ok.src0_bytes_per_hvx > 0u && L_ok.dst_bytes_per_hvx > 0u,
              "E1: valid Q8_0 set_rows layout must succeed");
    }

    // E2: htp_rope_set_rows_vtcm_layout_build — unaligned / zero inputs yield all-zero layout
    {
        const struct { uint32_t ne00; uint32_t ne01; int type; uint32_t n_hvx; const char * label; } bad_cases[] = {
            { 48,  2, HTP_TYPE_Q8_0,  4, "Q8_0 ne00=48" },
            { 32,  2, HTP_TYPE_TQ4_0, 4, "TQ4_0 ne00=32" },
            { 32,  2, HTP_TYPE_TQ3_0, 4, "TQ3_0 ne00=32" },
            { 0,   2, HTP_TYPE_F16,   4, "F16 ne00=0" },
            { 128, 0, HTP_TYPE_F16,   4, "F16 ne01=0" },
            { 128, 2, HTP_TYPE_F16,   0, "F16 n_hvx=0" },
        };
        for (const auto & tc : bad_cases) {
            htp_rope_set_rows_vtcm_layout L;
            std::memset(&L, 0xAA, sizeof(L));
            htp_rope_set_rows_vtcm_layout_build(&L, tc.ne00, tc.ne01, tc.type, tc.n_hvx, 64, true);
            CHECK(is_all_zero(L), "E2: rope_set_rows layout must be all-zero for %s", tc.label);
        }

        htp_rope_set_rows_vtcm_layout L_ok;
        std::memset(&L_ok, 0xAA, sizeof(L_ok));
        htp_rope_set_rows_vtcm_layout_build(&L_ok, 128, 2, HTP_TYPE_F16, 4, 64, true);
        CHECK(L_ok.total_bytes > 0u && L_ok.head_dst_bytes == 256u && L_ok.dst_row_bytes == 512u,
              "E2: valid F16 rope_set_rows layout must succeed");
    }

    // E3: htp_get_rows_vtcm_layout_build — early return leaves src1_bytes and all fields zero
    {
        const struct { int type; uint32_t ne00; const char * label; } bad_cases[] = {
            { HTP_TYPE_Q4_K,  128, "Q4_K ne00=128" },
            { HTP_TYPE_TQ4_0,  32, "TQ4_0 ne00=32" },
            { HTP_TYPE_Q8_0,   48, "Q8_0 ne00=48" },
        };
        for (const auto & tc : bad_cases) {
            htp_get_rows_vtcm_layout L;
            std::memset(&L, 0xAA, sizeof(L));
            htp_get_rows_vtcm_layout_build(&L, HTP_GET_ROWS_KERNEL_FLAT, tc.type, tc.ne00, 16, HTP_TYPE_I64, 4);
            CHECK(is_all_zero(L), "E3: get_rows layout must be all-zero (incl. src1_bytes) for %s", tc.label);
        }

        htp_get_rows_vtcm_layout L_ok;
        std::memset(&L_ok, 0xAA, sizeof(L_ok));
        htp_get_rows_vtcm_layout_build(&L_ok, HTP_GET_ROWS_KERNEL_FLAT, HTP_TYPE_Q8_0, 256, 16, HTP_TYPE_I64, 4);
        CHECK(L_ok.total_bytes > 0u && L_ok.src1_bytes > 0u,
              "E3: valid Q8_0 get_rows layout must populate src1_bytes and total_bytes");
    }

    // E4: htp_kparams_solve(HTP_OP_SET_ROWS) — positive + invalid/unaligned/extended guards
    {
        for (ggml_type dst_t : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0 }) {
            test_arena a;
            const int64_t ne00 = 256, nr = 4, kv_rows = 32;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, ne00, nr);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, nr);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, dst_t, ne00, kv_rows);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);

            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(htp_kparams_solve(&sess, op), "E4: valid SET_ROWS(%s) must solve", ggml_type_name(dst_t));
        }

        // E4a: src0->ne[0] <= 0
        {
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            src0->ne[0] = 0;
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&sess, op), "E4a: src0->ne[0] == 0 must fail");
        }

        // E4b: nr == 0 (src0->ne[1] == 0)
        {
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            src0->ne[1] = 0;
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&sess, op), "E4b: nr == 0 must fail");
        }

        // E4c: dst->ne[0] != src0->ne[0]
        {
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            cache->ne[0] = 64;
            node->ne[0]  = 64;
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&sess, op), "E4c: dst->ne[0] != src0->ne[0] must fail");
        }

        // E4d: dst->nb[1] < dst_row_size
        {
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            cache->nb[1] = 128; // < 128 * 2 = 256
            node->nb[1]  = 128;
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&sess, op), "E4d: dst->nb[1] < dst_row_size must fail");
        }

        // E4e: non-contiguous src0 rows (nb[0] != sizeof(float))
        {
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            src0->nb[0] = sizeof(float) * 2;
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&sess, op), "E4e: non-contiguous src0 rows must fail");
        }

        // E4f: unaligned Q8_0 row (ne00 = 48, not multiple of 32)
        {
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 64, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_Q8_0, 64, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            src0->ne[0]  = 48;
            cache->ne[0] = 48;
            node->ne[0]  = 48;
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&sess, op), "E4f: unaligned Q8_0 ne00=48 must fail");
        }

        // E4g: extended (DMA64) src1 row_idx rejected
        {
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            sess.extended_tensor = idxs;
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&sess, op), "E4g: extended src1 must fail SET_ROWS kparams");
            sess.extended_tensor = nullptr;
        }

        // E4h: session with n_hvx == 0 rejected
        {
            ggml_hexagon_session zero_hvx_sess = sess;
            zero_hvx_sess.n_hvx = 0;
            test_arena a;
            ggml_tensor * src0  = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * idxs  = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I64, 4);
            ggml_tensor * cache = ggml_new_tensor_2d(a.ctx, GGML_TYPE_F16, 128, 32);
            ggml_tensor * node  = ggml_set_rows(a.ctx, cache, src0, idxs);
            a.assign_data(src0); a.assign_data(idxs); a.assign_data(cache); a.assign_data(node);
            htp_opnode op(HTP_OP_SET_ROWS, node);
            CHECK(!htp_kparams_solve(&zero_hvx_sess, op), "E4h: n_hvx == 0 must fail SET_ROWS kparams");
        }
    }

    // E5: htp_kparams_solve(HTP_OP_ROPE) — extended (DMA64) src1 pos tensor rejected for clean CPU fallback
    {
        test_arena a;
        ggml_tensor * x   = ggml_new_tensor_3d(a.ctx, GGML_TYPE_F32, 128, 4, 6);
        ggml_tensor * pos = ggml_new_tensor_1d(a.ctx, GGML_TYPE_I32, 6);
        ggml_tensor * y   = ggml_rope_ext(a.ctx, x, pos, nullptr, 64, GGML_ROPE_TYPE_NEOX, 32768,
                                          1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        a.assign_data(x); a.assign_data(pos); a.assign_data(y);

        htp_opnode op_ok(HTP_OP_ROPE, y);
        CHECK(htp_kparams_solve(&sess, op_ok), "E5: normal ROPE must solve");

        sess.extended_tensor = pos;
        htp_opnode op_ext(HTP_OP_ROPE, y);
        CHECK(!htp_kparams_solve(&sess, op_ext), "E5: extended src1 pos must fail ROPE kparams");
        sess.extended_tensor = nullptr;
    }

    std::printf("Part E layout & kparams guard host tests: OK\n");
}

int main() {
    test_part_a_fusions();
    test_part_bc_fusions();
    test_part_d_hadamard_fusions();
    test_part_e_layout_and_kparams_guards();
    if (g_failures == 0) {
        std::printf("PASS: test-attn-gate-norm-rope-fusion (all positive & negative guards verified)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test-attn-gate-norm-rope-fusion (%d failures)\n", g_failures);
    return 1;
}
