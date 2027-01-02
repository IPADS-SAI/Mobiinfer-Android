// L0 offline regression test for MiniMax-H3 DiT MLP token-chunking,
// multi-axis ggml_repeat broadcast (guarding #995 audio/video conditioning),
// and video/audio output validation contracts.
//
// Zero external model files required; links only against ggml so it builds and
// runs identically under both root CMake (tests/CMakeLists.txt, Host ASan+UBSan,
// Android ARM64) and standalone tools/imagegen/CMakeLists.txt.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

// Deterministic LCG PRNG for reproducible test tensors.
struct Rng {
    uint32_t state = 0x51a7c3d9u;
    float next(float lo, float hi) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

static void fill_f32(ggml_tensor* t, Rng& rng, float lo, float hi) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = rng.next(lo, hi);
    }
    ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
}

static void fill_f16(ggml_tensor* t, Rng& rng, float lo, float hi) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<ggml_fp16_t> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = ggml_fp32_to_fp16(rng.next(lo, hi));
    }
    ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(ggml_fp16_t));
}

static std::vector<float> read_f32(ggml_tensor* t) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
    return buf;
}

static std::vector<ggml_fp16_t> read_f16(ggml_tensor* t) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    std::vector<ggml_fp16_t> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(ggml_fp16_t));
    return buf;
}

static int count_op(const ggml_cgraph* gf, enum ggml_op op) {
    int count = 0;
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf));
    for (int i = 0; i < n; ++i) {
        if (ggml_graph_node(const_cast<ggml_cgraph*>(gf), i)->op == op) {
            ++count;
        }
    }
    return count;
}

static bool finite_max_abs_diff(const std::vector<float>& a,
                                const std::vector<float>& b,
                                float& max_diff) {
    if (a.size() != b.size() || a.empty()) {
        return false;
    }
    max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return false;
        }
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    return true;
}

// Mirrors h3_htp_mlp_token_chunk() parsing verbatim in
// patches/sdcpp/models/minimax-h3/minimax-h3-htp-mlp-token-chunk.patch.
static int64_t parse_h3_mlp_token_chunk(const char* raw) {
    if (raw == nullptr) {
        return 0;
    }
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    return end != raw && *end == '\0' && v > 0 && v <= (1LL << 60)
               ? static_cast<int64_t>((v + 31) / 32 * 32)
               : int64_t(0);
}

static bool should_chunk_h3_mlp(int64_t token_chunk, const ggml_tensor* x) {
    if (x == nullptr) {
        return false;
    }
    const int64_t rows = x->ne[1];
    return !(token_chunk <= 0 || rows <= token_chunk || x->ne[2] != 1 || x->ne[3] != 1 ||
             !ggml_is_contiguous(x));
}

static ggml_tensor* slice_rows_dim1(ggml_context* ctx,
                                    ggml_tensor* x,
                                    int64_t r0,
                                    int64_t r1) {
    const size_t offset = static_cast<size_t>(r0) * x->nb[1];
    return ggml_view_2d(ctx, x, x->ne[0], r1 - r0, x->nb[1], offset);
}

enum class MlpAct {
    SwiGLU,
    GELU,
};

static ggml_tensor* build_mlp_rows(ggml_context* ctx,
                                   ggml_tensor* x,
                                   ggml_tensor* w1,
                                   ggml_tensor* w2,
                                   MlpAct act) {
    ggml_tensor* fc1 = ggml_mul_mat(ctx, w1, x);
    ggml_tensor* mid = nullptr;
    if (act == MlpAct::SwiGLU) {
        mid = ggml_swiglu(ctx, fc1);
    } else {
        mid = ggml_gelu(ctx, fc1);
    }
    return ggml_mul_mat(ctx, w2, mid);
}

static ggml_tensor* build_h3_mlp(ggml_context* ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* w1,
                                 ggml_tensor* w2,
                                 int64_t token_chunk,
                                 MlpAct act) {
    if (!should_chunk_h3_mlp(token_chunk, x)) {
        return build_mlp_rows(ctx, x, w1, w2, act);
    }
    const int64_t rows = x->ne[1];
    ggml_tensor* out = nullptr;
    for (int64_t r0 = 0; r0 < rows; r0 += token_chunk) {
        const int64_t r1 = std::min<int64_t>(rows, r0 + token_chunk);
        ggml_tensor* slice = slice_rows_dim1(ctx, x, r0, r1);
        ggml_tensor* part = build_mlp_rows(ctx, slice, w1, w2, act);
        out = (out == nullptr) ? part : ggml_concat(ctx, out, part, 1);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Test 1: SD_H3_MLP_TOKEN_CHUNK parser & gating edge cases
// ---------------------------------------------------------------------------
static int test_chunk_parser_and_gating() {
    struct Case {
        const char* input;
        int64_t expected;
    };
    const Case cases[] = {
        {nullptr, 0},
        {"", 0},
        {"   ", 0},
        {"0", 0},
        {"-1", 0},
        {"-64", 0},
        {"abc", 0},
        {"2048x", 0},
        {"64 ", 0},
        {" 64", 64},
        {"\t33", 64},
        {"9999999999999999999", 0},
        {"1", 32},
        {"31", 32},
        {"32", 32},
        {"33", 64},
        {"64", 64},
        {"150", 160},
        {"2048", 2048},
        {"2049", 2080},
    };
    for (const auto& c : cases) {
        const int64_t got = parse_h3_mlp_token_chunk(c.input);
        if (got != c.expected) {
            std::fprintf(stderr,
                         "[FAIL] parse_h3_mlp_token_chunk(%s): got=%lld expected=%lld\n",
                         c.input ? c.input : "null",
                         static_cast<long long>(got),
                         static_cast<long long>(c.expected));
            return 1;
        }
    }

    // Verify non-contiguous tensor disables chunking cleanly.
    ggml_context* ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    ggml_tensor* base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 128);
    ggml_tensor* transposed = ggml_transpose(ctx, base);
    const bool ok_contig = should_chunk_h3_mlp(64, base);
    const bool ok_noncontig = !should_chunk_h3_mlp(64, transposed);
    const bool ok_small = !should_chunk_h3_mlp(128, base);
    const bool ok_zero = !should_chunk_h3_mlp(0, base);
    const bool ok_neg = !should_chunk_h3_mlp(-32, base);
    ggml_free(ctx);

    if (!ok_contig || !ok_noncontig || !ok_small || !ok_zero || !ok_neg) {
        std::fprintf(stderr, "[FAIL] should_chunk_h3_mlp gating failed\n");
        return 1;
    }
    std::printf("[PASS] test_chunk_parser_and_gating\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Test 2: H3 DiT MLP token-chunk equivalence (SwiGLU & GELU)
// ---------------------------------------------------------------------------
static int run_mlp_chunk_case(ggml_backend_t backend,
                              const char* label,
                              int64_t hidden_dim,
                              int64_t ffn_dim,
                              int64_t rows,
                              int64_t batch,
                              int64_t token_chunk,
                              MlpAct act,
                              int expected_concats,
                              float tol) {
    Rng rng;
    rng.state ^= static_cast<uint32_t>(rows * 2654435761u ^ (token_chunk + 17));

    ggml_context* pctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    const int64_t fc1_out_dim = (act == MlpAct::SwiGLU) ? (2 * ffn_dim) : ffn_dim;
    ggml_tensor* x = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, hidden_dim, rows, batch);
    ggml_tensor* w1 = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, hidden_dim, fc1_out_dim);
    ggml_tensor* w2 = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, ffn_dim, hidden_dim);

    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, backend);
    if (pbuf == nullptr) {
        std::fprintf(stderr, "[FAIL] %s: failed to allocate parameter buffer\n", label);
        ggml_free(pctx);
        return 1;
    }

    fill_f32(x, rng, -1.5f, 1.5f);
    fill_f32(w1, rng, -0.25f, 0.25f);
    fill_f32(w2, rng, -0.25f, 0.25f);

    const size_t graph_mem = 64 * 1024 * 1024;
    ggml_context* cctx = ggml_init({graph_mem, nullptr, true});
    ggml_tensor* y_ref = build_mlp_rows(cctx, x, w1, w2, act);
    ggml_tensor* y_chk = build_h3_mlp(cctx, x, w1, w2, token_chunk, act);

    // Check graph topology of chunked path independently.
    const size_t max_nodes = 4096;
    ggml_cgraph* gf_chk = ggml_new_graph_custom(cctx, max_nodes, false);
    ggml_build_forward_expand(gf_chk, y_chk);
    const int got_concats = count_op(gf_chk, GGML_OP_CONCAT);

    ggml_cgraph* gf_both = ggml_new_graph_custom(cctx, max_nodes, false);
    ggml_build_forward_expand(gf_both, y_ref);
    ggml_build_forward_expand(gf_both, y_chk);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    const bool alloc_ok = ggml_gallocr_alloc_graph(alloc, gf_both);
    const bool run_ok = alloc_ok && (ggml_backend_graph_compute(backend, gf_both) == GGML_STATUS_SUCCESS);

    int rc = 0;
    float max_diff = -1.0f;
    if (!run_ok) {
        std::fprintf(stderr, "[FAIL] %s: graph alloc/compute failed\n", label);
        rc = 1;
    } else if (got_concats != expected_concats) {
        std::fprintf(stderr,
                     "[FAIL] %s: concat count mismatch got=%d expected=%d\n",
                     label, got_concats, expected_concats);
        rc = 1;
    } else {
        const auto v_ref = read_f32(y_ref);
        const auto v_chk = read_f32(y_chk);
        if (!finite_max_abs_diff(v_ref, v_chk, max_diff) || max_diff > tol) {
            std::fprintf(stderr,
                         "[FAIL] %s: max_abs_diff=%.8g > tol=%.8g\n",
                         label, max_diff, tol);
            rc = 1;
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(cctx);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    if (rc == 0) {
        std::printf("[PASS] mlp_chunk %-32s rows=%-4lld chunk=%-4lld concats=%-2d max_err=%.3e\n",
                    label,
                    static_cast<long long>(rows),
                    static_cast<long long>(token_chunk),
                    got_concats,
                    max_diff);
    }
    return rc;
}

static int test_h3_mlp_swiglu_split_parity(ggml_backend_t backend) {
    // Also verify fused ggml_swiglu(fc1_out) matches explicit split
    // ggml_mul(ggml_silu(gate), up) used as the CPU fallback in minimax_h3.hpp.
    Rng rng;
    const int64_t hidden = 32;
    const int64_t ffn = 48;
    const int64_t rows = 150;

    ggml_context* pctx = ggml_init({8 * 1024 * 1024, nullptr, true});
    ggml_tensor* x = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, hidden, rows);
    ggml_tensor* w1 = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, hidden, 2 * ffn);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, backend);
    if (pbuf == nullptr) {
        std::fprintf(stderr, "[FAIL] test_h3_mlp_swiglu_split_parity: failed to allocate parameter buffer\n");
        ggml_free(pctx);
        return 1;
    }
    fill_f32(x, rng, -1.5f, 1.5f);
    fill_f32(w1, rng, -0.3f, 0.3f);

    ggml_context* cctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* fc1 = ggml_mul_mat(cctx, w1, x);
    ggml_tensor* fused = ggml_swiglu(cctx, fc1);
    ggml_tensor* gate = ggml_view_2d(cctx, fc1, ffn, rows, fc1->nb[1], 0);
    ggml_tensor* up = ggml_view_2d(cctx, fc1, ffn, rows, fc1->nb[1], static_cast<size_t>(ffn) * fc1->nb[0]);
    ggml_tensor* ref = ggml_mul(cctx, ggml_silu(cctx, ggml_cont(cctx, gate)), ggml_cont(cctx, up));

    ggml_cgraph* gf = ggml_new_graph(cctx);
    ggml_build_forward_expand(gf, fused);
    ggml_build_forward_expand(gf, ref);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    int rc = 0;
    float max_diff = -1.0f;
    if (!ggml_gallocr_alloc_graph(alloc, gf) ||
        ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[FAIL] test_h3_mlp_swiglu_split_parity: graph compute failed\n");
        rc = 1;
    } else {
        const auto vf = read_f32(fused);
        const auto vr = read_f32(ref);
        if (!finite_max_abs_diff(vf, vr, max_diff) || max_diff > 1e-5f) {
            std::fprintf(stderr, "[FAIL] test_h3_mlp_swiglu_split_parity: max_diff=%.8g\n", max_diff);
            rc = 1;
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(cctx);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);
    if (rc == 0) {
        std::printf("[PASS] test_h3_mlp_swiglu_split_parity max_err=%.3e\n", max_diff);
    }
    return rc;
}

static int test_h3_mlp_token_chunk_suite(ggml_backend_t backend) {
    int fail = 0;
    // Tail-unaligned H3 73f-scale sequence (3455 = 2048 + 1407)
    fail += run_mlp_chunk_case(backend, "swiglu_3455_c2048", 32, 64, 3455, 1, 2048, MlpAct::SwiGLU, 1, 1e-5f);
    // Fine-grained chunking on 3455 rows (54 chunks = 53 concats, tail 63)
    fail += run_mlp_chunk_case(backend, "swiglu_3455_c64", 16, 32, 3455, 1, 64, MlpAct::SwiGLU, 53, 1e-5f);
    // Small unaligned sequence (150 = 64 + 64 + 22)
    fail += run_mlp_chunk_case(backend, "swiglu_150_c64", 32, 64, 150, 1, 64, MlpAct::SwiGLU, 2, 1e-5f);
    // Edge case: rows <= chunk -> unchunked path (0 concats)
    fail += run_mlp_chunk_case(backend, "swiglu_150_c2048_noop", 32, 64, 150, 1, 2048, MlpAct::SwiGLU, 0, 1e-5f);
    // Edge case: chunk <= 0 -> unchunked path (0 concats)
    fail += run_mlp_chunk_case(backend, "swiglu_150_c0_disabled", 32, 64, 150, 1, 0, MlpAct::SwiGLU, 0, 1e-5f);
    fail += run_mlp_chunk_case(backend, "swiglu_150_cneg_disabled", 32, 64, 150, 1, -32, MlpAct::SwiGLU, 0, 1e-5f);
    // Edge case: batched input (ne2 == 2) -> stays on dense path (0 concats)
    fail += run_mlp_chunk_case(backend, "swiglu_128_b2_dense", 32, 64, 128, 2, 64, MlpAct::SwiGLU, 0, 1e-5f);
    // GELU MLP token-chunk equivalence
    fail += run_mlp_chunk_case(backend, "gelu_150_c64", 32, 64, 150, 1, 64, MlpAct::GELU, 2, 1e-5f);
    // Fused SwiGLU vs explicit silu(gate)*up parity
    fail += test_h3_mlp_swiglu_split_parity(backend);
    return fail;
}

// ---------------------------------------------------------------------------
// Test 3: H3 ggml_repeat / broadcast regression (guarding #995 P0 audio path)
// ---------------------------------------------------------------------------
struct RepeatCase {
    const char* name;
    ggml_type type;
    int64_t sne[4];
    int64_t dne[4];
};

static int run_repeat_case(ggml_backend_t backend, const RepeatCase& c) {
    Rng rng;
    rng.state ^= static_cast<uint32_t>(c.dne[0] * 31 + c.dne[1] * 131 + c.dne[2] * 1009 + c.dne[3] * 8191);

    ggml_context* pctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* src = ggml_new_tensor_4d(pctx, c.type, c.sne[0], c.sne[1], c.sne[2], c.sne[3]);
    ggml_tensor* tmpl = ggml_new_tensor_4d(pctx, c.type, c.dne[0], c.dne[1], c.dne[2], c.dne[3]);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, backend);
    if (pbuf == nullptr) {
        std::fprintf(stderr, "[FAIL] repeat %-28s: failed to allocate parameter buffer\n", c.name);
        ggml_free(pctx);
        return 1;
    }

    if (c.type == GGML_TYPE_F32) {
        fill_f32(src, rng, -2.0f, 2.0f);
    } else {
        fill_f16(src, rng, -2.0f, 2.0f);
    }

    ggml_context* cctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    ggml_tensor* dst = ggml_repeat(cctx, src, tmpl);
    ggml_cgraph* gf = ggml_new_graph(cctx);
    ggml_build_forward_expand(gf, dst);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    int rc = 0;
    uint64_t bad = 0;
    float max_err = 0.0f;
    if (!ggml_gallocr_alloc_graph(alloc, gf) ||
        ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[FAIL] repeat %-28s: graph compute failed\n", c.name);
        rc = 1;
    } else if (c.type == GGML_TYPE_F32) {
        const auto s = read_f32(src);
        const auto d = read_f32(dst);
        for (int64_t i3 = 0; i3 < c.dne[3]; ++i3) {
            const int64_t s3 = i3 % c.sne[3];
            for (int64_t i2 = 0; i2 < c.dne[2]; ++i2) {
                const int64_t s2 = i2 % c.sne[2];
                for (int64_t i1 = 0; i1 < c.dne[1]; ++i1) {
                    const int64_t s1 = i1 % c.sne[1];
                    for (int64_t i0 = 0; i0 < c.dne[0]; ++i0) {
                        const int64_t s0 = i0 % c.sne[0];
                        const size_t si = static_cast<size_t>(((s3 * c.sne[2] + s2) * c.sne[1] + s1) * c.sne[0] + s0);
                        const size_t di = static_cast<size_t>(((i3 * c.dne[2] + i2) * c.dne[1] + i1) * c.dne[0] + i0);
                        const float gv = d[di];
                        const float ev = s[si];
                        if (!std::isfinite(gv) || gv != ev) {
                            ++bad;
                            max_err = std::max(max_err, std::fabs(gv - ev));
                        }
                    }
                }
            }
        }
        if (bad > 0) {
            std::fprintf(stderr, "[FAIL] repeat %-28s: %llu mismatches (max_err=%.6g)\n",
                         c.name, static_cast<unsigned long long>(bad), max_err);
            rc = 1;
        }
    } else {
        const auto s = read_f16(src);
        const auto d = read_f16(dst);
        for (int64_t i3 = 0; i3 < c.dne[3]; ++i3) {
            const int64_t s3 = i3 % c.sne[3];
            for (int64_t i2 = 0; i2 < c.dne[2]; ++i2) {
                const int64_t s2 = i2 % c.sne[2];
                for (int64_t i1 = 0; i1 < c.dne[1]; ++i1) {
                    const int64_t s1 = i1 % c.sne[1];
                    for (int64_t i0 = 0; i0 < c.dne[0]; ++i0) {
                        const int64_t s0 = i0 % c.sne[0];
                        const size_t si = static_cast<size_t>(((s3 * c.sne[2] + s2) * c.sne[1] + s1) * c.sne[0] + s0);
                        const size_t di = static_cast<size_t>(((i3 * c.dne[2] + i2) * c.dne[1] + i1) * c.dne[0] + i0);
                        const float gv = ggml_fp16_to_fp32(d[di]);
                        if (!std::isfinite(gv) || d[di] != s[si]) {
                            ++bad;
                        }
                    }
                }
            }
        }
        if (bad > 0) {
            std::fprintf(stderr, "[FAIL] repeat %-28s: %llu F16 mismatches\n",
                         c.name, static_cast<unsigned long long>(bad));
            rc = 1;
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(cctx);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    if (rc == 0) {
        std::printf("[PASS] repeat %-28s [%lld,%lld,%lld,%lld] -> [%lld,%lld,%lld,%lld]\n",
                    c.name,
                    static_cast<long long>(c.sne[0]), static_cast<long long>(c.sne[1]),
                    static_cast<long long>(c.sne[2]), static_cast<long long>(c.sne[3]),
                    static_cast<long long>(c.dne[0]), static_cast<long long>(c.dne[1]),
                    static_cast<long long>(c.dne[2]), static_cast<long long>(c.dne[3]));
    }
    return rc;
}

static int test_h3_repeat_broadcast_suite(ggml_backend_t backend) {
    const RepeatCase cases[] = {
        // Audio VAE replicate_pad_1d shapes (guarding #995 DMA repeat path)
        {"audio_pad1d_f32_c192", GGML_TYPE_F32, {1, 192, 1, 1}, {5, 192, 1, 1}},
        {"audio_pad1d_f32_unaligned", GGML_TYPE_F32, {1, 97, 2, 1}, {7, 97, 2, 1}},
        {"audio_pad1d_f16_c384", GGML_TYPE_F16, {1, 384, 1, 1}, {3, 384, 1, 1}},
        // DiT AdaLN / modulation 1-token dim-1 broadcast (non-power-of-two inner dim)
        {"dit_mod_dim1_f32_384x150", GGML_TYPE_F32, {384, 1, 1, 1}, {384, 150, 1, 1}},
        {"dit_mod_dim1_f32_odd131", GGML_TYPE_F32, {131, 1, 1, 1}, {131, 73, 1, 1}},
        // 3D temporal / channel conditioning repeat
        {"video_cond_3d_f32", GGML_TYPE_F32, {24, 10, 1, 1}, {24, 10, 7, 1}},
        // 4D simultaneous multi-axis repeat with odd/prime factors
        {"multi_axis_4d_f32_odd", GGML_TYPE_F32, {17, 1, 5, 1}, {51, 7, 15, 2}},
        {"multi_axis_4d_f16_odd", GGML_TYPE_F16, {19, 13, 1, 1}, {19, 13, 5, 3}},
    };
    int fail = 0;
    for (const auto& c : cases) {
        fail += run_repeat_case(backend, c);
    }
    return fail;
}

// ---------------------------------------------------------------------------
// Test 4: H3 Video/Audio output contract & validation helpers
// ---------------------------------------------------------------------------
static int h3_video_frames_to_latent_frames(int frames) {
    return frames <= 5 ? 2 : ((frames - 5) / 17) * 5 + 2;
}

struct RgbStats {
    bool valid = false;
    double mean = 0.0;
    double stddev = 0.0;
};

static RgbStats validate_rgb24(const uint8_t* rgb,
                               size_t byte_len,
                               int frames,
                               int width,
                               int height) {
    RgbStats s{};
    if (rgb == nullptr || frames <= 0 || width <= 0 || height <= 0) {
        return s;
    }
    const size_t expected = static_cast<size_t>(frames) * static_cast<size_t>(width) *
                            static_cast<size_t>(height) * 3u;
    if (byte_len != expected) {
        return s;
    }
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < byte_len; ++i) {
        const double v = static_cast<double>(rgb[i]);
        sum += v;
        sum_sq += v * v;
    }
    const double n = static_cast<double>(byte_len);
    s.mean = sum / n;
    const double var = std::max(0.0, sum_sq / n - s.mean * s.mean);
    s.stddev = std::sqrt(var);
    s.valid = (s.stddev > 1.0) && (s.mean > 1.0) && (s.mean < 254.0);
    return s;
}

static double rgb24_psnr_db(const uint8_t* a, const uint8_t* b, size_t byte_len, int& max_delta) {
    max_delta = 0;
    if (a == nullptr || b == nullptr || byte_len == 0) {
        return 0.0;
    }
    double sq_err = 0.0;
    for (size_t i = 0; i < byte_len; ++i) {
        const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        if (d > max_delta) {
            max_delta = d;
        }
        sq_err += static_cast<double>(d * d);
    }
    if (sq_err == 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    const double mse = sq_err / static_cast<double>(byte_len);
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

struct PcmStats {
    bool valid = false;
    uint64_t nan_count = 0;
    uint64_t inf_count = 0;
    double rms = 0.0;
    double peak = 0.0;
};

static PcmStats validate_pcm_f32(const float* pcm,
                                 uint64_t sample_count,
                                 uint32_t channels,
                                 uint32_t sample_rate) {
    PcmStats s{};
    if (pcm == nullptr || sample_count == 0 || channels == 0 || sample_rate == 0) {
        return s;
    }
    const size_t total = static_cast<size_t>(sample_count) * static_cast<size_t>(channels);
    double sq = 0.0;
    for (size_t i = 0; i < total; ++i) {
        const float v = pcm[i];
        if (std::isnan(v)) {
            ++s.nan_count;
            continue;
        }
        if (std::isinf(v)) {
            ++s.inf_count;
            continue;
        }
        const double dv = static_cast<double>(v);
        sq += dv * dv;
        s.peak = std::max(s.peak, std::fabs(dv));
    }
    s.rms = std::sqrt(sq / static_cast<double>(total));
    s.valid = (s.nan_count == 0 && s.inf_count == 0 && s.rms >= 1e-4 && s.peak <= 1.0);
    return s;
}

static double pcm_pearson_corr(const float* a, const float* b, size_t n, double& max_abs_diff) {
    max_abs_diff = 0.0;
    if (a == nullptr || b == nullptr || n == 0) {
        return 0.0;
    }
    double ma = 0.0;
    double mb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 0.0;
        }
        ma += a[i];
        mb += b[i];
        max_abs_diff = std::max(max_abs_diff, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    ma /= static_cast<double>(n);
    mb /= static_cast<double>(n);
    double num = 0.0;
    double da = 0.0;
    double db = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double xa = a[i] - ma;
        const double xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    if (da <= 0.0 || db <= 0.0) {
        return 0.0;
    }
    return num / std::sqrt(da * db);
}

static int test_h3_video_audio_contract_helpers() {
    // 1. MiniMax-H3 17*k + 5 temporal latent frame grid
    const int frame_grid[][2] = {
        {5, 2}, {22, 7}, {39, 12}, {56, 17}, {73, 22}, {107, 32}, {158, 47},
    };
    for (const auto& pair : frame_grid) {
        if (h3_video_frames_to_latent_frames(pair[0]) != pair[1]) {
            std::fprintf(stderr, "[FAIL] latent frame mapping for %d frames\n", pair[0]);
            return 1;
        }
    }

    // 2. RGB24 validation (valid gradient vs black vs white vs wrong length)
    const int F = 4, W = 16, H = 8;
    const size_t nbytes = static_cast<size_t>(F * W * H * 3);
    std::vector<uint8_t> rgb_ok(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        rgb_ok[i] = static_cast<uint8_t>((i * 37u + 19u) % 220u + 16u);
    }
    const RgbStats st_ok = validate_rgb24(rgb_ok.data(), rgb_ok.size(), F, W, H);
    if (!st_ok.valid) {
        std::fprintf(stderr, "[FAIL] valid RGB24 rejected (mean=%.2f std=%.2f)\n", st_ok.mean, st_ok.stddev);
        return 1;
    }
    std::vector<uint8_t> rgb_black(nbytes, 0u);
    if (validate_rgb24(rgb_black.data(), rgb_black.size(), F, W, H).valid) {
        std::fprintf(stderr, "[FAIL] all-black RGB24 should fail\n");
        return 1;
    }
    std::vector<uint8_t> rgb_white(nbytes, 255u);
    if (validate_rgb24(rgb_white.data(), rgb_white.size(), F, W, H).valid) {
        std::fprintf(stderr, "[FAIL] all-white RGB24 should fail\n");
        return 1;
    }
    if (validate_rgb24(rgb_ok.data(), rgb_ok.size() - 3, F, W, H).valid) {
        std::fprintf(stderr, "[FAIL] truncated RGB24 should fail\n");
        return 1;
    }

    int max_delta = -1;
    const double psnr_exact = rgb24_psnr_db(rgb_ok.data(), rgb_ok.data(), nbytes, max_delta);
    if (!std::isinf(psnr_exact) || max_delta != 0) {
        std::fprintf(stderr, "[FAIL] exact RGB24 PSNR should be inf (got %.3f delta=%d)\n", psnr_exact, max_delta);
        return 1;
    }
    std::vector<uint8_t> rgb_noisy = rgb_ok;
    rgb_noisy[0] = static_cast<uint8_t>(rgb_noisy[0] ^ 1u);
    const double psnr_small = rgb24_psnr_db(rgb_ok.data(), rgb_noisy.data(), nbytes, max_delta);
    if (!(psnr_small > 40.0) || max_delta != 1) {
        std::fprintf(stderr, "[FAIL] 1-LSB RGB24 PSNR unexpected (got %.3f delta=%d)\n", psnr_small, max_delta);
        return 1;
    }

    // 3. 32 kHz Stereo PCM validation (valid sine vs NaN/Inf/silent/clipped/corrupted)
    const uint64_t nsamp = 1024;
    const uint32_t ch = 2;
    const uint32_t sr = 32000;
    std::vector<float> pcm_ok(static_cast<size_t>(nsamp * ch));
    for (uint64_t i = 0; i < nsamp; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sr);
        pcm_ok[i * 2 + 0] = static_cast<float>(0.45 * std::sin(2.0 * 3.141592653589793 * 440.0 * t));
        pcm_ok[i * 2 + 1] = static_cast<float>(0.35 * std::cos(2.0 * 3.141592653589793 * 880.0 * t));
    }
    const PcmStats pst_ok = validate_pcm_f32(pcm_ok.data(), nsamp, ch, sr);
    if (!pst_ok.valid) {
        std::fprintf(stderr, "[FAIL] valid PCM rejected (rms=%.6f peak=%.4f)\n", pst_ok.rms, pst_ok.peak);
        return 1;
    }

    std::vector<float> pcm_nan = pcm_ok;
    pcm_nan[17] = std::numeric_limits<float>::quiet_NaN();
    const PcmStats pst_nan = validate_pcm_f32(pcm_nan.data(), nsamp, ch, sr);
    if (pst_nan.valid || pst_nan.nan_count != 1) {
        std::fprintf(stderr, "[FAIL] NaN PCM not caught\n");
        return 1;
    }

    std::vector<float> pcm_inf = pcm_ok;
    pcm_inf[31] = std::numeric_limits<float>::infinity();
    const PcmStats pst_inf = validate_pcm_f32(pcm_inf.data(), nsamp, ch, sr);
    if (pst_inf.valid || pst_inf.inf_count != 1) {
        std::fprintf(stderr, "[FAIL] Inf PCM not caught\n");
        return 1;
    }

    std::vector<float> pcm_silent(pcm_ok.size(), 0.0f);
    if (validate_pcm_f32(pcm_silent.data(), nsamp, ch, sr).valid) {
        std::fprintf(stderr, "[FAIL] silent PCM not caught\n");
        return 1;
    }

    std::vector<float> pcm_clipped = pcm_ok;
    pcm_clipped[5] = 1.25f;
    if (validate_pcm_f32(pcm_clipped.data(), nsamp, ch, sr).valid) {
        std::fprintf(stderr, "[FAIL] clipped PCM not caught\n");
        return 1;
    }

    double max_abs_diff = 0.0;
    const double corr_same = pcm_pearson_corr(pcm_ok.data(), pcm_ok.data(), pcm_ok.size(), max_abs_diff);
    if (corr_same < 0.999999 || max_abs_diff != 0.0) {
        std::fprintf(stderr, "[FAIL] identical PCM correlation failed (corr=%.8f)\n", corr_same);
        return 1;
    }

    std::vector<float> pcm_corrupt = pcm_ok;
    for (size_t i = 0; i < pcm_corrupt.size(); ++i) {
        pcm_corrupt[i] = -pcm_corrupt[i];
    }
    const double corr_bad = pcm_pearson_corr(pcm_ok.data(), pcm_corrupt.data(), pcm_ok.size(), max_abs_diff);
    if (corr_bad >= 0.999) {
        std::fprintf(stderr, "[FAIL] inverted PCM correlation not caught (corr=%.8f)\n", corr_bad);
        return 1;
    }

    std::printf("[PASS] test_h3_video_audio_contract_helpers\n");
    return 0;
}

} // namespace

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == nullptr) {
        std::fprintf(stderr, "ERROR: ggml_backend_cpu_init failed\n");
        return 1;
    }

    int fail = 0;
    fail += test_chunk_parser_and_gating();
    fail += test_h3_mlp_token_chunk_suite(backend);
    fail += test_h3_repeat_broadcast_suite(backend);
    fail += test_h3_video_audio_contract_helpers();

    ggml_backend_free(backend);
    if (fail > 0) {
        std::fprintf(stderr, "test_minimax_h3_regression: FAIL (fail=%d)\n", fail);
        return 1;
    }
    std::printf("test_minimax_h3_regression: PASS\n");
    return 0;
}
