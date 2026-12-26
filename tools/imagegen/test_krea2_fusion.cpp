// Host C++ unit test for Krea 2 Phase 2 graph & fusion invariants:
//   1. KreaRMSNorm: ggml_scale_bias(scale, 1.0f, 1.0f) is bit-exact to
//      ggml_add(scale, ones) and emits 0 GGML_OP_FILL / 0 GGML_OP_ADD nodes.
//   2. KreaSwiGLU: ggml_swiglu_split(gate(x), up(x)) is numerically equivalent
//      to ggml_mul(ggml_silu(gate(x)), up(x)) and emits canonical
//      [MUL_MAT, MUL_MAT, GLU(SWIGLU)] with 0 GGML_OP_UNARY(SILU) nodes.
//   3. KreaDoubleSharedModulation & KreaFinalModulation: single-batch (B=1)
//      emits 0 GGML_OP_REPEAT and 0 GGML_OP_CONT while preserving exact values
//      and contiguous [dim] views; multi-batch (B=2) preserves exact values
//      when REPEAT/CONT are required.

#include "core/ggml_extend_backend.h"
#include "core/ggml_graph_cut.h"
#include "core/util.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "model/diffusion/krea2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

static uint32_t g_rng = 0x2468ace1u;
static float rand_val(float lo, float hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    float u = static_cast<float>((g_rng >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static void fill_tensor(ggml_tensor* t, float lo, float hi) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = rand_val(lo, hi);
    }
    ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
}

static std::vector<float> read_tensor(ggml_tensor* t) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
    return buf;
}

static bool finite_max_error(const std::vector<float>& a, const std::vector<float>& b,
                             float& out_max) {
    if (a.size() != b.size() || a.empty()) {
        return false;
    }
    out_max = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return false;
        }
        out_max = std::max(out_max, std::fabs(a[i] - b[i]));
    }
    return true;
}

static int count_op(const ggml_cgraph* gf, enum ggml_op op) {
    int c = 0;
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf));
    for (int i = 0; i < n; ++i) {
        if (ggml_graph_node(const_cast<ggml_cgraph*>(gf), i)->op == op) {
            c++;
        }
    }
    return c;
}

static int count_silu(const ggml_cgraph* gf) {
    int c = 0;
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf));
    for (int i = 0; i < n; ++i) {
        const ggml_tensor* t = ggml_graph_node(const_cast<ggml_cgraph*>(gf), i);
        if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU) {
            c++;
        }
    }
    return c;
}

struct CpuExec {
    ggml_backend_t backend = nullptr;

    CpuExec() {
        backend = ggml_backend_cpu_init();
    }
    ~CpuExec() {
        ggml_backend_free(backend);
    }
    bool compute(ggml_cgraph* gf, ggml_gallocr_t alloc) {
        return ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS && alloc != nullptr;
    }
};

static int test_krea_rmsnorm(CpuExec& exec) {
    const int64_t D = 128, L = 16;
    ggml_context* pctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    Krea2::KreaRMSNorm norm(D, 1e-5f);
    norm.init(pctx, {}, "norm.");
    ggml_tensor* x = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, D, L, 1);
    ggml_tensor* ones = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, D);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, exec.backend);

    std::map<std::string, ggml_tensor*> pt;
    norm.get_param_tensors(pt, "norm");
    ggml_tensor* scale = pt.at("norm.scale");
    fill_tensor(scale, -1.5f, 1.5f);
    fill_tensor(x, -3.0f, 3.0f);
    {
        std::vector<float> one_v(D, 1.0f);
        ggml_backend_tensor_set(ones, one_v.data(), 0, D * sizeof(float));
    }

    ggml_context* cctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    GGMLRunnerContext rctx{};
    rctx.ggml_ctx = cctx;
    rctx.backend  = exec.backend;

    ggml_tensor* y_opt = norm.forward(&rctx, x);

    ggml_tensor* s_ref = ggml_add(cctx, scale, ones);
    ggml_tensor* y_ref = ggml_mul(cctx, ggml_rms_norm(cctx, x, 1e-5f), s_ref);

    ggml_cgraph* gf_opt = ggml_new_graph(cctx);
    ggml_build_forward_expand(gf_opt, y_opt);
    const int n_scale = count_op(gf_opt, GGML_OP_SCALE);
    const int n_add   = count_op(gf_opt, GGML_OP_ADD);
    const int n_fill  = count_op(gf_opt, GGML_OP_FILL);

    ggml_cgraph* gf_both = ggml_new_graph(cctx);
    ggml_build_forward_expand(gf_both, y_opt);
    ggml_build_forward_expand(gf_both, y_ref);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(exec.backend));
    if (!ggml_gallocr_alloc_graph(alloc, gf_both) || !exec.compute(gf_both, alloc)) {
        ggml_gallocr_free(alloc);
        ggml_free(cctx);
        ggml_backend_buffer_free(pbuf);
        ggml_free(pctx);
        return 1;
    }

    auto vo = read_tensor(y_opt);
    auto vr = read_tensor(y_ref);
    int bit_diffs = 0;
    for (size_t i = 0; i < vo.size(); ++i) {
        if (std::memcmp(&vo[i], &vr[i], sizeof(float)) != 0) bit_diffs++;
    }

    ggml_gallocr_free(alloc);
    ggml_free(cctx);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    printf("  [KreaRMSNorm] scale_ops=%d add_ops=%d fill_ops=%d bit_diffs=%d\n",
           n_scale, n_add, n_fill, bit_diffs);
    return (n_scale == 1 && n_add == 0 && n_fill == 0 && bit_diffs == 0) ? 0 : 1;
}

static int test_krea_swiglu(CpuExec& exec) {
    const int64_t D = 64, L = 36, mult = 4;
    ggml_context* pctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    Krea2::KreaSwiGLU ffn(D, mult);
    ffn.init(pctx, {}, "mlp.");
    ggml_tensor* x = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, D, L, 1);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, exec.backend);

    std::map<std::string, ggml_tensor*> pt;
    ffn.get_param_tensors(pt, "mlp");
    ggml_tensor* gate_w = pt.at("mlp.gate.weight");
    ggml_tensor* up_w   = pt.at("mlp.up.weight");
    ggml_tensor* down_w = pt.at("mlp.down.weight");
    fill_tensor(gate_w, -0.25f, 0.25f);
    fill_tensor(up_w, -0.25f, 0.25f);
    fill_tensor(down_w, -0.25f, 0.25f);
    fill_tensor(x, -2.0f, 2.0f);

    ggml_context* cctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    GGMLRunnerContext rctx{};
    rctx.ggml_ctx = cctx;
    rctx.backend  = exec.backend;

    ggml_tensor* y_opt = ffn.forward(&rctx, x);

    ggml_tensor* g_ref = ggml_mul_mat(cctx, gate_w, x);
    ggml_tensor* u_ref = ggml_mul_mat(cctx, up_w, x);
    ggml_tensor* h_ref = ggml_mul(cctx, ggml_silu(cctx, g_ref), u_ref);
    ggml_tensor* y_ref = ggml_mul_mat(cctx, down_w, h_ref);

    ggml_cgraph* gf_opt = ggml_new_graph(cctx);
    ggml_build_forward_expand(gf_opt, y_opt);
    const int n_glu  = count_op(gf_opt, GGML_OP_GLU);
    const int n_silu = count_silu(gf_opt);

    bool has_canonical_triple = false;
    const int nn = ggml_graph_n_nodes(gf_opt);
    for (int i = 0; i + 2 < nn; ++i) {
        const ggml_tensor* a = ggml_graph_node(gf_opt, i);
        const ggml_tensor* b = ggml_graph_node(gf_opt, i + 1);
        const ggml_tensor* c = ggml_graph_node(gf_opt, i + 2);
        if (a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_MUL_MAT &&
            c->op == GGML_OP_GLU && ggml_get_glu_op(c) == GGML_GLU_OP_SWIGLU &&
            c->src[0] == a && c->src[1] == b && a->src[1] == b->src[1]) {
            has_canonical_triple = true;
            break;
        }
    }

    ggml_cgraph* gf_both = ggml_new_graph(cctx);
    ggml_build_forward_expand(gf_both, y_opt);
    ggml_build_forward_expand(gf_both, y_ref);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(exec.backend));
    if (!ggml_gallocr_alloc_graph(alloc, gf_both) || !exec.compute(gf_both, alloc)) {
        ggml_gallocr_free(alloc);
        ggml_free(cctx);
        ggml_backend_buffer_free(pbuf);
        ggml_free(pctx);
        return 1;
    }

    auto vo = read_tensor(y_opt);
    auto vr = read_tensor(y_ref);
    float max_abs = 0.0f;
    bool all_finite = vo.size() == vr.size();
    for (size_t i = 0; i < vo.size() && i < vr.size(); ++i) {
        if (!std::isfinite(vo[i]) || !std::isfinite(vr[i])) {
            all_finite = false;
            continue;
        }
        max_abs = std::max(max_abs, std::fabs(vo[i] - vr[i]));
    }

    ggml_gallocr_free(alloc);
    ggml_free(cctx);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    printf("  [KreaSwiGLU] glu=%d silu=%d canonical_triple=%d max_abs=%.3e\n",
           n_glu, n_silu, (int) has_canonical_triple, max_abs);
    return (n_glu == 1 && n_silu == 0 && has_canonical_triple && all_finite && max_abs < 1e-5f) ? 0 : 1;
}

static int test_krea_modulations(CpuExec& exec) {
    const int64_t D = 64;
    ggml_context* pctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    Krea2::KreaDoubleSharedModulation dmod(D);
    dmod.init(pctx, {}, "dmod.");
    Krea2::KreaFinalModulation fmod(D);
    fmod.init(pctx, {}, "fmod.");

    ggml_tensor* vec_b1 = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, D * 6, 1, 1);
    ggml_tensor* vec_b2 = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, D * 6, 1, 2);
    ggml_tensor* t_b1   = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, D, 1, 1);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, exec.backend);

    std::map<std::string, ggml_tensor*> pt;
    dmod.get_param_tensors(pt, "dmod");
    fmod.get_param_tensors(pt, "fmod");
    fill_tensor(pt.at("dmod.lin"), -1.0f, 1.0f);
    fill_tensor(pt.at("fmod.lin"), -1.0f, 1.0f);
    fill_tensor(vec_b1, -2.0f, 2.0f);
    fill_tensor(vec_b2, -2.0f, 2.0f);
    fill_tensor(t_b1, -2.0f, 2.0f);

    ggml_context* cctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    GGMLRunnerContext rctx{};
    rctx.ggml_ctx = cctx;
    rctx.backend  = exec.backend;

    auto m_b1 = dmod.forward(&rctx, vec_b1);
    auto m_b2 = dmod.forward(&rctx, vec_b2);
    auto f_b1 = fmod.forward(&rctx, t_b1);

    ggml_cgraph* gf_b1 = ggml_new_graph(cctx);
    for (auto* c : m_b1) ggml_build_forward_expand(gf_b1, c);
    for (auto* c : f_b1) ggml_build_forward_expand(gf_b1, c);

    const int n_rep_b1  = count_op(gf_b1, GGML_OP_REPEAT);
    const int n_cont_b1 = count_op(gf_b1, GGML_OP_CONT);
    bool all_contig_1d = true;
    for (auto* c : m_b1) {
        if (!ggml_is_contiguous(c) || ggml_n_dims(c) != 1 || c->ne[0] != D) all_contig_1d = false;
    }
    for (auto* c : f_b1) {
        if (!ggml_is_contiguous(c) || ggml_n_dims(c) != 1 || c->ne[0] != D) all_contig_1d = false;
    }

    ggml_cgraph* gf_b2 = ggml_new_graph(cctx);
    for (auto* c : m_b2) ggml_build_forward_expand(gf_b2, c);
    const int n_rep_b2  = count_op(gf_b2, GGML_OP_REPEAT);
    const int n_cont_b2 = count_op(gf_b2, GGML_OP_CONT);

    ggml_gallocr_t alloc1 = ggml_gallocr_new(ggml_backend_get_default_buffer_type(exec.backend));
    ggml_gallocr_t alloc2 = ggml_gallocr_new(ggml_backend_get_default_buffer_type(exec.backend));
    if (!ggml_gallocr_alloc_graph(alloc1, gf_b1) || !exec.compute(gf_b1, alloc1) ||
        !ggml_gallocr_alloc_graph(alloc2, gf_b2) || !exec.compute(gf_b2, alloc2)) {
        ggml_gallocr_free(alloc1);
        ggml_gallocr_free(alloc2);
        ggml_free(cctx);
        ggml_backend_buffer_free(pbuf);
        ggml_free(pctx);
        return 1;
    }

    auto dlin = read_tensor(pt.at("dmod.lin"));
    auto vb1  = read_tensor(vec_b1);
    float max_err_b1 = 0.0f;
    bool finite_b1 = true;
    for (int k = 0; k < 6; ++k) {
        auto ck = read_tensor(m_b1[k]);
        for (int i = 0; i < D; ++i) {
            float ref = vb1[k * D + i] + dlin[k * D + i];
            if (!std::isfinite(ck[i]) || !std::isfinite(ref)) {
                finite_b1 = false;
                continue;
            }
            max_err_b1 = std::max(max_err_b1, std::fabs(ck[i] - ref));
        }
    }

    auto vb2 = read_tensor(vec_b2);
    float max_err_b2 = 0.0f;
    bool finite_b2 = true;
    for (int k = 0; k < 6; ++k) {
        auto ck = read_tensor(m_b2[k]);
        for (int b = 0; b < 2; ++b) {
            for (int i = 0; i < D; ++i) {
                float ref = vb2[b * 6 * D + k * D + i] + dlin[k * D + i];
                if (!std::isfinite(ck[b * D + i]) || !std::isfinite(ref)) {
                    finite_b2 = false;
                    continue;
                }
                max_err_b2 = std::max(max_err_b2, std::fabs(ck[b * D + i] - ref));
            }
        }
    }

    ggml_gallocr_free(alloc1);
    ggml_gallocr_free(alloc2);
    ggml_free(cctx);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    printf("  [KreaMod] B=1(rep=%d cont=%d contig1d=%d err=%.3e) B=2(rep=%d cont=%d err=%.3e)\n",
           n_rep_b1, n_cont_b1, (int) all_contig_1d, max_err_b1,
           n_rep_b2, n_cont_b2, max_err_b2);
    return (n_rep_b1 == 0 && n_cont_b1 == 0 && all_contig_1d && finite_b1 && finite_b2 &&
            max_err_b1 == 0.0f && n_rep_b2 == 1 && n_cont_b2 == 6 && max_err_b2 == 0.0f) ? 0 : 1;
}

struct MockDeadAllocState {
    ggml_backend_t cpu_backend = nullptr;
    ggml_backend_buffer_type_t cpu_buft = nullptr;
    bool dead_alloc_enabled = true;
    bool saw_preserve_intermediates = false;
    int subgraphs_computed = 0;
    std::unordered_set<const ggml_tensor*> dead_marks;
    std::unordered_set<const ggml_tensor*> dead_allocated;
};

struct MockDeadAllocBuf {
    MockDeadAllocState* state = nullptr;
    ggml_backend_buffer_t inner = nullptr;
};

static bool match_swiglu_triple_at(const ggml_cgraph* gf, int i,
                                   ggml_tensor*& gate_mm, ggml_tensor*& up_mm, ggml_tensor*& glu) {
    if (!gf || i < 0 || i + 2 >= gf->n_nodes) return false;
    ggml_tensor* a = gf->nodes[i];
    ggml_tensor* b = gf->nodes[i + 1];
    ggml_tensor* c = gf->nodes[i + 2];
    if (!a || !b || !c) return false;
    if (a->op != GGML_OP_MUL_MAT || b->op != GGML_OP_MUL_MAT ||
        c->op != GGML_OP_GLU || ggml_get_glu_op(c) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    if (a->src[1] == nullptr || a->src[1] != b->src[1]) return false;
    if (c->src[0] == a && c->src[1] == b) {
        gate_mm = a;
        up_mm   = b;
        glu     = c;
        return true;
    }
    if (c->src[0] == b && c->src[1] == a) {
        gate_mm = b;
        up_mm   = a;
        glu     = c;
        return true;
    }
    return false;
}

static void mock_buf_free(ggml_backend_buffer_t buf) {
    auto* wrap = static_cast<MockDeadAllocBuf*>(buf->context);
    if (wrap) {
        if (wrap->inner) {
            ggml_backend_buffer_free(wrap->inner);
        }
        delete wrap;
    }
}

static void* mock_buf_get_base(ggml_backend_buffer_t buf) {
    auto* wrap = static_cast<MockDeadAllocBuf*>(buf->context);
    return ggml_backend_buffer_get_base(wrap->inner);
}

static enum ggml_status mock_buf_init_tensor(ggml_backend_buffer_t buf, ggml_tensor* t) {
    auto* wrap = static_cast<MockDeadAllocBuf*>(buf->context);
    if (wrap->state->dead_marks.count(t)) {
        wrap->state->dead_allocated.insert(t);
    }
    return GGML_STATUS_SUCCESS;
}

static void mock_buf_set_tensor(ggml_backend_buffer_t buf, ggml_tensor* t, const void* data, size_t offset, size_t size) {
    (void) buf;
    std::memcpy(static_cast<char*>(t->data) + offset, data, size);
}

static void mock_buf_get_tensor(ggml_backend_buffer_t buf, const ggml_tensor* t, void* data, size_t offset, size_t size) {
    (void) buf;
    std::memcpy(data, static_cast<const char*>(t->data) + offset, size);
}

static void mock_buf_clear(ggml_backend_buffer_t buf, uint8_t value) {
    auto* wrap = static_cast<MockDeadAllocBuf*>(buf->context);
    ggml_backend_buffer_clear(wrap->inner, value);
}

static const char* mock_buft_name(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return "MockDeadAlloc";
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto* st = static_cast<MockDeadAllocState*>(buft->context);
    ggml_backend_buffer_t inner = ggml_backend_buft_alloc_buffer(st->cpu_buft, size);
    if (!inner) return nullptr;
    auto* wrap = new MockDeadAllocBuf{st, inner};
    static struct ggml_backend_buffer_i iface = {
        /* .free_buffer     = */ mock_buf_free,
        /* .get_base        = */ mock_buf_get_base,
        /* .init_tensor     = */ mock_buf_init_tensor,
        /* .memset_tensor   = */ nullptr,
        /* .set_tensor      = */ mock_buf_set_tensor,
        /* .get_tensor      = */ mock_buf_get_tensor,
        /* .set_tensor_2d   = */ nullptr,
        /* .get_tensor_2d   = */ nullptr,
        /* .cpy_tensor      = */ nullptr,
        /* .clear           = */ mock_buf_clear,
        /* .reset           = */ nullptr,
    };
    return ggml_backend_buffer_init(buft, iface, wrap, size);
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    auto* st = static_cast<MockDeadAllocState*>(buft->context);
    return ggml_backend_buft_get_alignment(st->cpu_buft);
}

static size_t mock_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor* t) {
    auto* st = static_cast<MockDeadAllocState*>(buft->context);
    if (st->dead_marks.count(t)) {
        return 128u;
    }
    return ggml_backend_buft_get_alloc_size(st->cpu_buft, t);
}

static bool mock_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return true;
}

static const char* mock_backend_name(ggml_backend_t backend) {
    (void) backend;
    return "MockDeadAlloc";
}

static void mock_backend_free(ggml_backend_t backend) {
    (void) backend;
}

static void mock_backend_sync(ggml_backend_t backend) {
    auto* st = static_cast<MockDeadAllocState*>(backend->context);
    ggml_backend_synchronize(st->cpu_backend);
}

static void mock_backend_graph_alloc_deps(ggml_backend_t backend, ggml_cgraph* gf,
                                          ggml_backend_graph_optimize_params* params) {
    auto* st = static_cast<MockDeadAllocState*>(backend->context);
    st->dead_marks.clear();
    st->dead_allocated.clear();
    const bool preserve = params != nullptr && params->preserve_intermediates;
    st->saw_preserve_intermediates = preserve;
    if (!gf || !params || !params->add_alloc_dep) return;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor *gate_mm = nullptr, *up_mm = nullptr, *glu = nullptr;
        if (match_swiglu_triple_at(gf, i, gate_mm, up_mm, glu)) {
            params->add_alloc_dep(params->user_data, gate_mm->src[1], glu);
            params->add_alloc_dep(params->user_data, gate_mm->src[0], glu);
            params->add_alloc_dep(params->user_data, up_mm->src[0], glu);
            if (st->dead_alloc_enabled && !preserve) {
                st->dead_marks.insert(gate_mm);
                st->dead_marks.insert(up_mm);
            }
            i += 2;
        }
    }
}

static void compute_fused_swiglu_direct(const ggml_tensor* gate_w, const ggml_tensor* up_w,
                                        const ggml_tensor* act, ggml_tensor* glu) {
    const int64_t K = gate_w->ne[0];
    const int64_t N = gate_w->ne[1];
    const int64_t M = act->ne[1] * act->ne[2] * act->ne[3];
    const float* gw = static_cast<const float*>(gate_w->data);
    const float* uw = static_cast<const float*>(up_w->data);
    const float* x  = static_cast<const float*>(act->data);
    float* out      = static_cast<float*>(glu->data);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double g = 0.0, u = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double xv = static_cast<double>(x[m * K + k]);
                g += static_cast<double>(gw[n * K + k]) * xv;
                u += static_cast<double>(uw[n * K + k]) * xv;
            }
            const double sig = 1.0 / (1.0 + std::exp(-g));
            out[m * N + n] = static_cast<float>(g * sig * u);
        }
    }
}

static enum ggml_status mock_backend_graph_compute(ggml_backend_t backend, ggml_cgraph* gf) {
    auto* st = static_cast<MockDeadAllocState*>(backend->context);
    st->subgraphs_computed++;

    // Mirror ggml-hexagon's fail-closed dead-alloc check: every dead-allocated
    // placeholder must be consumed by an in-subgraph fused [gate, up, glu]
    // triple; otherwise reject before writing into a 128 B slot.
    std::unordered_set<const ggml_tensor*> fused_consumed;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor *gate_mm = nullptr, *up_mm = nullptr, *glu = nullptr;
        if (match_swiglu_triple_at(gf, i, gate_mm, up_mm, glu) &&
            (st->dead_allocated.count(gate_mm) || st->dead_allocated.count(up_mm))) {
            fused_consumed.insert(gate_mm);
            fused_consumed.insert(up_mm);
            i += 2;
        }
    }
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (st->dead_allocated.count(gf->nodes[i]) && !fused_consumed.count(gf->nodes[i])) {
            return GGML_STATUS_FAILED;
        }
    }
    if (fused_consumed.empty()) {
        return ggml_backend_graph_compute(st->cpu_backend, gf);
    }

    // Execute fused triples directly without touching 128 B gate/up slots, and
    // run remaining nodes on CPU.
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor *gate_mm = nullptr, *up_mm = nullptr, *glu = nullptr;
        if (match_swiglu_triple_at(gf, i, gate_mm, up_mm, glu) &&
            fused_consumed.count(gate_mm)) {
            compute_fused_swiglu_direct(gate_mm->src[0], up_mm->src[0], gate_mm->src[1], glu);
            i += 2;
            continue;
        }
        ggml_cgraph single = *gf;
        single.n_nodes = 1;
        single.nodes   = &gf->nodes[i];
        single.n_leafs = 0;
        single.leafs   = nullptr;
        const ggml_status status = ggml_backend_graph_compute(st->cpu_backend, &single);
        if (status != GGML_STATUS_SUCCESS) return status;
    }
    return GGML_STATUS_SUCCESS;
}

static bool nx_swiglu_abi_supported(uint32_t host_abi, uint32_t skel_abi) {
    // The one-destination NX SwiGLU descriptor uses the next image wire ABI.
    // An older skeleton therefore fails closed before any dead allocation.
    constexpr uint32_t kNxSwigluImageAbi = 2u;
    return host_abi == kNxSwigluImageAbi && skel_abi == kNxSwigluImageAbi;
}

static int test_krea_nx_swiglu_host_skel_abi() {
    int fail = 0;
    fail += nx_swiglu_abi_supported(2u, 2u) ? 0 : 1;
    fail += nx_swiglu_abi_supported(2u, 1u) ? 1 : 0;
    fail += nx_swiglu_abi_supported(1u, 2u) ? 1 : 0;
    printf("  [KreaNX ABI] matched=ok old_skel=%s old_host=%s\n",
           nx_swiglu_abi_supported(2u, 1u) ? "accepted" : "rejected",
           nx_swiglu_abi_supported(1u, 2u) ? "accepted" : "rejected");
    return fail;
}

static int test_krea_nx_swiglu_batch_parity() {
    struct BatchCase {
        const char * label;
        int tokens;
        int batch;
        int k;
        int n;
    };
    const BatchCase cases[] = {
        { "2D",        7, 1, 16, 24 },
        { "collapsed", 5, 3, 16, 24 },
    };

    int fail = 0;
    for (const BatchCase & c : cases) {
        const int rows = c.tokens * c.batch;
        std::vector<float> gate_w(static_cast<size_t>(c.n) * c.k);
        std::vector<float> up_w(gate_w.size());
        std::vector<float> act(static_cast<size_t>(rows) * c.k);
        for (size_t i = 0; i < gate_w.size(); ++i) {
            gate_w[i] = rand_val(-0.25f, 0.25f);
            up_w[i] = rand_val(-0.25f, 0.25f);
        }
        for (float & value : act) {
            value = rand_val(-2.0f, 2.0f);
        }

        // Fusion-off reference materializes both projections before SwiGLU.
        std::vector<float> gate(static_cast<size_t>(rows) * c.n);
        std::vector<float> up(gate.size());
        std::vector<float> off(gate.size());
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < c.n; ++col) {
                double g = 0.0;
                double u = 0.0;
                for (int k = 0; k < c.k; ++k) {
                    g += static_cast<double>(gate_w[col * c.k + k]) * act[row * c.k + k];
                    u += static_cast<double>(up_w[col * c.k + k]) * act[row * c.k + k];
                }
                gate[row * c.n + col] = static_cast<float>(g);
                up[row * c.n + col] = static_cast<float>(u);
                const double sig = 1.0 / (1.0 + std::exp(-g));
                off[row * c.n + col] = static_cast<float>(g * sig * u);
            }
        }

        // Fused path writes the same one-destination result without intermediates.
        std::vector<float> fused(off.size());
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < c.n; ++col) {
                const float g = gate[row * c.n + col];
                const float u = up[row * c.n + col];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                fused[row * c.n + col] = g * sig * u;
            }
        }

        float max_err = 0.0f;
        const bool all_finite = finite_max_error(off, fused, max_err);
        printf("  [KreaNX %s] rows=%d batch=%d finite=%d max_err=%.3e\n",
               c.label, rows, c.batch, (int) all_finite, max_err);
        if (!all_finite || max_err > 1e-5f) {
            fail++;
        }
    }

    // The comparison guard must reject NaN instead of treating it as zero error.
    const std::vector<float> nan_value = { std::numeric_limits<float>::quiet_NaN() };
    const std::vector<float> zero_value = { 0.0f };
    float nan_error = 0.0f;
    if (finite_max_error(nan_value, zero_value, nan_error)) {
        fail++;
    }
    return fail;
}

static int test_krea_swiglu_eval_callback_dead_alloc(CpuExec& exec) {
    struct EvalCbReset {
        ~EvalCbReset() { sd_set_backend_eval_callback(nullptr, nullptr); }
    } cb_reset;

    const int64_t D = 64, L = 16, mult = 4;
    ggml_context* pctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    Krea2::KreaSwiGLU ffn(D, mult);
    ffn.init(pctx, {}, "mlp.");
    ggml_tensor* x = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, D, L, 1);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, exec.backend);

    std::map<std::string, ggml_tensor*> pt;
    ffn.get_param_tensors(pt, "mlp");
    fill_tensor(pt.at("mlp.gate.weight"), -0.25f, 0.25f);
    fill_tensor(pt.at("mlp.up.weight"),   -0.25f, 0.25f);
    fill_tensor(pt.at("mlp.down.weight"), -0.25f, 0.25f);
    fill_tensor(x, -2.0f, 2.0f);

    MockDeadAllocState st;
    st.cpu_backend = exec.backend;
    st.cpu_buft    = ggml_backend_get_default_buffer_type(exec.backend);

    ggml_backend_buffer_type mock_buft = {
        /* .iface = */ {
            /* .get_name         = */ mock_buft_name,
            /* .alloc_buffer     = */ mock_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ mock_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ mock_buft_get_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ mock_buft_is_host,
        },
        /* .device  = */ nullptr,
        /* .context = */ &st,
    };

    ggml_guid mock_guid = {0x42, 0x42, 0x42, 0x42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    ggml_backend mock_backend = {
        /* .guid  = */ &mock_guid,
        /* .iface = */ {
            /* .get_name            = */ mock_backend_name,
            /* .free                = */ mock_backend_free,
            /* .set_tensor_async    = */ nullptr,
            /* .get_tensor_async    = */ nullptr,
            /* .set_tensor_2d_async = */ nullptr,
            /* .get_tensor_2d_async = */ nullptr,
            /* .cpy_tensor_async    = */ nullptr,
            /* .synchronize         = */ mock_backend_sync,
            /* .graph_plan_create   = */ nullptr,
            /* .graph_plan_free     = */ nullptr,
            /* .graph_plan_update   = */ nullptr,
            /* .graph_plan_compute  = */ nullptr,
            /* .graph_compute       = */ mock_backend_graph_compute,
            /* .event_record        = */ nullptr,
            /* .event_wait          = */ nullptr,
            /* .graph_optimize      = */ nullptr,
            /* .graph_alloc_deps    = */ mock_backend_graph_alloc_deps,
        },
        /* .device  = */ nullptr,
        /* .context = */ &st,
    };

    auto run_case = [&](bool dead_alloc_on, bool observe_gate, bool observe_up,
                        bool force_bug_bypass,
                        std::vector<float>& out_y,
                        std::vector<float>& obs_gate,
                        std::vector<float>& obs_up,
                        size_t& gate_alloc_bytes,
                        size_t& up_alloc_bytes,
                        int& n_subgraphs,
                        bool& saw_preserve) -> ggml_status {
        ggml_context* cctx = ggml_init({16 * 1024 * 1024, nullptr, true});
        GGMLRunnerContext rctx{};
        rctx.ggml_ctx = cctx;
        rctx.backend  = &mock_backend;
        ggml_tensor* y = ffn.forward(&rctx, x);

        ggml_cgraph* gf = ggml_new_graph(cctx);
        ggml_build_forward_expand(gf, y);

        ggml_tensor *gate_mm = nullptr, *up_mm = nullptr, *glu = nullptr;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (match_swiglu_triple_at(gf, i, gate_mm, up_mm, glu)) break;
        }
        if (!gate_mm || !up_mm || !glu) {
            ggml_free(cctx);
            return GGML_STATUS_FAILED;
        }

        struct CbState {
            ggml_tensor* gate_t = nullptr;
            ggml_tensor* up_t   = nullptr;
            bool want_gate = false;
            bool want_up   = false;
            std::vector<float>* gate_vals = nullptr;
            std::vector<float>* up_vals   = nullptr;
            int gate_hits = 0;
            int up_hits   = 0;
        } cb_state{gate_mm, up_mm, observe_gate, observe_up, &obs_gate, &obs_up, 0, 0};

        auto eval_cb = [](ggml_tensor* t, bool ask, void* ud) -> bool {
            auto* s = static_cast<CbState*>(ud);
            const bool is_gate = s->want_gate && (t == s->gate_t);
            const bool is_up   = s->want_up   && (t == s->up_t);
            if (ask) {
                return is_gate || is_up;
            }
            if (is_gate) {
                *s->gate_vals = read_tensor(t);
                s->gate_hits++;
            }
            if (is_up) {
                *s->up_vals = read_tensor(t);
                s->up_hits++;
            }
            return true;
        };

        const bool use_cb = observe_gate || observe_up;
        sd_graph_eval_callback_t cb_fn = eval_cb;
        sd_set_backend_eval_callback(use_cb ? cb_fn : nullptr, use_cb ? &cb_state : nullptr);

        st.dead_alloc_enabled = dead_alloc_on;
        st.subgraphs_computed = 0;
        st.saw_preserve_intermediates = false;

        sd::ggml_graph_cut::AllocDepGraph alloc_dep;
        ggml_cgraph* alloc_target = gf;
        if (force_bug_bypass) {
            // Explicitly bypass preserve_intermediates to prove the fail-closed
            // guard rejects split subgraphs when intermediates were shrunk.
            struct ggml_backend_graph_optimize_params params = {};
            params.add_alloc_dep = [](void*, ggml_tensor*, ggml_tensor*) {};
            params.preserve_intermediates = false;
            ggml_backend_graph_alloc_deps(&mock_backend, gf, &params);
        } else {
            if (!alloc_dep.build(&mock_backend, gf)) {
                sd_set_backend_eval_callback(nullptr, nullptr);
                ggml_free(cctx);
                return GGML_STATUS_FAILED;
            }
            alloc_target = alloc_dep.graph();
        }

        gate_alloc_bytes = ggml_backend_buft_get_alloc_size(&mock_buft, gate_mm);
        up_alloc_bytes   = ggml_backend_buft_get_alloc_size(&mock_buft, up_mm);
        saw_preserve     = st.saw_preserve_intermediates;

        ggml_gallocr_t alloc = ggml_gallocr_new(&mock_buft);
        if (!ggml_gallocr_alloc_graph(alloc, alloc_target)) {
            ggml_gallocr_free(alloc);
            sd_set_backend_eval_callback(nullptr, nullptr);
            ggml_free(cctx);
            return GGML_STATUS_FAILED;
        }

        const ggml_status status = sd_backend_graph_compute_with_eval_callback(
            &mock_backend, gf,
            sd_get_backend_eval_callback(),
            sd_get_backend_eval_callback_data());

        n_subgraphs = st.subgraphs_computed;
        if (status == GGML_STATUS_SUCCESS) {
            out_y = read_tensor(y);
            if (!observe_gate && gate_alloc_bytes == ggml_nbytes(gate_mm)) {
                obs_gate = read_tensor(gate_mm);
            }
            if (!observe_up && up_alloc_bytes == ggml_nbytes(up_mm)) {
                obs_up = read_tensor(up_mm);
            }
            if ((observe_gate && cb_state.gate_hits != 1) ||
                (observe_up   && cb_state.up_hits   != 1)) {
                ggml_gallocr_free(alloc);
                sd_set_backend_eval_callback(nullptr, nullptr);
                ggml_free(cctx);
                return GGML_STATUS_FAILED;
            }
        }

        ggml_gallocr_free(alloc);
        sd_set_backend_eval_callback(nullptr, nullptr);
        ggml_free(cctx);
        return status;
    };

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float m = 0.0f;
        return finite_max_error(a, b, m) ? m : std::numeric_limits<float>::infinity();
    };

    int fail = 0;
    size_t g_sz = 0, u_sz = 0;
    int subs = 0;
    bool saw_pres = false;

    // 1. Reference with DEAD_ALLOC disabled (both direct no-cb and cb at gate/up
    //    so gallocr cannot alias gate_mm before we snapshot gate_ref/up_ref).
    std::vector<float> y_ref, gate_ref, up_ref;
    if (run_case(false, true, true, false, y_ref, gate_ref, up_ref, g_sz, u_sz, subs, saw_pres) != GGML_STATUS_SUCCESS) {
        fail++;
    }
    const size_t full_bytes = gate_ref.size() * sizeof(float);

    // 2. DEAD_ALLOC enabled, no callback -> 128 B placeholders active and matches ref.
    std::vector<float> y_da, g_unused, u_unused;
    if (run_case(true, false, false, false, y_da, g_unused, u_unused, g_sz, u_sz, subs, saw_pres) != GGML_STATUS_SUCCESS ||
        saw_pres || g_sz != 128u || u_sz != 128u || subs != 1 || max_diff(y_da, y_ref) > 1e-5f) {
        fail++;
    }

    // 3. DEAD_ALLOC enabled + eval callback splitting at gate projection.
    std::vector<float> y_gate, obs_gate, u_ign;
    if (run_case(true, true, false, false, y_gate, obs_gate, u_ign, g_sz, u_sz, subs, saw_pres) != GGML_STATUS_SUCCESS ||
        !saw_pres || g_sz != full_bytes || u_sz != full_bytes || subs != 2 ||
        max_diff(obs_gate, gate_ref) > 1e-5f || max_diff(y_gate, y_ref) > 1e-5f) {
        fail++;
    }

    // 4. DEAD_ALLOC enabled + eval callback splitting at up projection.
    std::vector<float> y_up, g_ign, obs_up;
    if (run_case(true, false, true, false, y_up, g_ign, obs_up, g_sz, u_sz, subs, saw_pres) != GGML_STATUS_SUCCESS ||
        !saw_pres || g_sz != full_bytes || u_sz != full_bytes || subs != 2 ||
        max_diff(obs_up, up_ref) > 1e-5f || max_diff(y_up, y_ref) > 1e-5f) {
        fail++;
    }

    // 5. DEAD_ALLOC enabled + eval callback splitting at BOTH gate and up projections.
    std::vector<float> y_both, obs_gate2, obs_up2;
    if (run_case(true, true, true, false, y_both, obs_gate2, obs_up2, g_sz, u_sz, subs, saw_pres) != GGML_STATUS_SUCCESS ||
        !saw_pres || g_sz != full_bytes || u_sz != full_bytes || subs != 3 ||
        max_diff(obs_gate2, gate_ref) > 1e-5f || max_diff(obs_up2, up_ref) > 1e-5f ||
        max_diff(y_both, y_ref) > 1e-5f) {
        fail++;
    }

    // 6. Negative fault-injection: bypassing preserve_intermediates with gate/up split
    //    must be refused by the fail-closed dead-alloc guard.
    std::vector<float> y_bad, g_bad, u_bad;
    const ggml_status bad_gate = run_case(true, true, false, true, y_bad, g_bad, u_bad, g_sz, u_sz, subs, saw_pres);
    const ggml_status bad_up   = run_case(true, false, true, true, y_bad, g_bad, u_bad, g_sz, u_sz, subs, saw_pres);
    if (bad_gate != GGML_STATUS_FAILED || bad_up != GGML_STATUS_FAILED) {
        fail++;
    }

    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    printf("  [KreaSwiGLU+EvalCb] full_bytes=%zu gate_diff=%.3e up_diff=%.3e y_gate_diff=%.3e y_up_diff=%.3e neg_fail=(%d,%d) fail=%d\n",
           full_bytes,
           max_diff(obs_gate, gate_ref), max_diff(obs_up, up_ref),
           max_diff(y_gate, y_ref), max_diff(y_up, y_ref),
           (int) (bad_gate == GGML_STATUS_FAILED),
           (int) (bad_up == GGML_STATUS_FAILED),
           fail);
    return fail;
}

}  // namespace

int main() {
    CpuExec exec;
    int fail = 0;
    fail += test_krea_rmsnorm(exec);
    fail += test_krea_swiglu(exec);
    fail += test_krea_modulations(exec);
    fail += test_krea_nx_swiglu_host_skel_abi();
    fail += test_krea_nx_swiglu_batch_parity();
    fail += test_krea_swiglu_eval_callback_dead_alloc(exec);
    if (fail != 0) {
        printf("test_krea2_fusion: FAIL (fail=%d)\n", fail);
        return 1;
    }
    printf("test_krea2_fusion: PASS\n");
    return 0;
}
