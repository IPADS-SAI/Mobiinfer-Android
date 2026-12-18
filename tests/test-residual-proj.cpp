#include "llama.h"
#include "llama-residual-proj.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct st_tensor_in {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_safetensors(const std::string & path, const std::vector<st_tensor_in> & tensors) {
    nlohmann::json hdr = nlohmann::json::object();
    size_t offset = 0;
    for (const auto & t : tensors) {
        hdr[t.name] = {
            {"dtype",        t.dtype},
            {"shape",        t.shape},
            {"data_offsets", {offset, offset + t.bytes.size()}},
        };
        offset += t.bytes.size();
    }
    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = hdr_str.size();

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    check(f.is_open(), "failed to open temp safetensors for writing");
    f.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
    f.write(hdr_str.data(), (std::streamsize) hdr_str.size());
    for (const auto & t : tensors) {
        f.write(reinterpret_cast<const char *>(t.bytes.data()), (std::streamsize) t.bytes.size());
    }
    check(f.good(), "failed to write temp safetensors");
}

static std::vector<uint8_t> f32_bytes(const std::vector<float> & v) {
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

static std::vector<uint8_t> f16_bytes(const std::vector<float> & v) {
    std::vector<uint8_t> out(v.size() * sizeof(ggml_fp16_t));
    auto * dst = reinterpret_cast<ggml_fp16_t *>(out.data());
    for (size_t i = 0; i < v.size(); ++i) {
        dst[i] = ggml_fp32_to_fp16(v[i]);
    }
    return out;
}

static std::vector<uint8_t> bf16_bytes(const std::vector<float> & v) {
    std::vector<uint8_t> out(v.size() * sizeof(ggml_bf16_t));
    for (size_t i = 0; i < v.size(); ++i) {
        const ggml_bf16_t b = ggml_fp32_to_bf16(v[i]);
        std::memcpy(out.data() + i * sizeof(ggml_bf16_t), &b, sizeof(ggml_bf16_t));
    }
    return out;
}

// Gram-Schmidt orthonormalize [D, K] row-major matrix
static std::vector<float> make_orthonormal_basis(int D, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> B((size_t) D * (size_t) K);
    for (int c = 0; c < K; ++c) {
        for (int i = 0; i < D; ++i) {
            B[(size_t) i * K + c] = nd(rng);
        }
        for (int prev = 0; prev < c; ++prev) {
            double dot = 0.0;
            for (int i = 0; i < D; ++i) {
                dot += (double) B[(size_t) i * K + c] * (double) B[(size_t) i * K + prev];
            }
            for (int i = 0; i < D; ++i) {
                B[(size_t) i * K + c] -= (float) dot * B[(size_t) i * K + prev];
            }
        }
        double norm2 = 0.0;
        for (int i = 0; i < D; ++i) {
            const double v = B[(size_t) i * K + c];
            norm2 += v * v;
        }
        const float inv_norm = (float) (1.0 / std::sqrt(norm2));
        for (int i = 0; i < D; ++i) {
            B[(size_t) i * K + c] *= inv_norm;
        }
    }
    return B;
}

// Compute y_out = proj.apply(y_in) via real ggml CPU backend graph execution
static std::vector<float> run_ggml_proj(
        const llama_residual_proj & proj,
        const std::vector<float> &  y_in, // [T, D] row-major (ggml [D, T])
        int                         D,
        int                         T,
        int                         il,
        bool                        is_ffn) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    check(backend != nullptr, "ggml_backend_cpu_init failed");

    ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    check(ctx != nullptr, "ggml_init failed");

    ggml_tensor * t_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor * t_out = is_ffn ? proj.apply_ffn(ctx, t_in, il) : proj.apply_attn(ctx, t_in, il);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");

    ggml_backend_tensor_set(t_in, y_in.data(), 0, y_in.size() * sizeof(float));
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute failed");

    std::vector<float> out((size_t) D * (size_t) T);
    ggml_backend_tensor_get(t_out, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return out;
}

// Compute offline weight edit W' = (I - s * B @ B^T) @ W for W of shape [D, in_dim]
static std::vector<float> offline_edit_weight(
        const std::vector<float> & W, // [D, in_dim]
        const std::vector<float> & B, // [D, K]
        int                        D,
        int                        in_dim,
        int                        K,
        float                      s) {
    // M = B^T @ W -> [K, in_dim]
    std::vector<double> M((size_t) K * (size_t) in_dim, 0.0);
    for (int c = 0; c < K; ++c) {
        for (int j = 0; j < in_dim; ++j) {
            double acc = 0.0;
            for (int i = 0; i < D; ++i) {
                acc += (double) B[(size_t) i * K + c] * (double) W[(size_t) i * in_dim + j];
            }
            M[(size_t) c * in_dim + j] = acc;
        }
    }
    std::vector<float> Wp((size_t) D * (size_t) in_dim);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < in_dim; ++j) {
            double corr = 0.0;
            for (int c = 0; c < K; ++c) {
                corr += (double) B[(size_t) i * K + c] * M[(size_t) c * in_dim + j];
            }
            Wp[(size_t) i * in_dim + j] = (float) ((double) W[(size_t) i * in_dim + j] - (double) s * corr);
        }
    }
    return Wp;
}

static std::vector<float> matmul_W_x(
        const std::vector<float> & W, // [D, in_dim]
        const std::vector<float> & X, // [T, in_dim]
        int                        D,
        int                        in_dim,
        int                        T) {
    std::vector<float> Y((size_t) T * (size_t) D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) {
            double acc = 0.0;
            for (int j = 0; j < in_dim; ++j) {
                acc += (double) W[(size_t) i * in_dim + j] * (double) X[(size_t) t * in_dim + j];
            }
            Y[(size_t) t * D + i] = (float) acc;
        }
    }
    return Y;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size(), "size mismatch in max_abs_diff");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void test_synthetic_dense_and_moe() {
    const int n_layer = 4;
    const int D       = 256;
    const int in_dim  = 128;
    const int K       = 2;
    const float s     = 1.5f;

    const auto B_l1 = make_orthonormal_basis(D, K, 101);
    const auto B_l2 = make_orthonormal_basis(D, K, 202);
    const std::vector<float> s_vec = {s};

    const std::string path = "/tmp/test_residual_proj_synth.safetensors";
    write_safetensors(path, {
        // Layer 1: Qwen4 naming (identical B across attn + moe + shexp -> deduplicates to 1 pair)
        {"model.language_model.layers.1.linear_attn.out_proj.weight.B",        "F32", {D, K}, f32_bytes(B_l1)},
        {"model.language_model.layers.1.linear_attn.out_proj.weight.s",        "F32", {1},    f32_bytes(s_vec)},
        {"model.language_model.layers.1.mlp.experts.down_proj.B",              "F32", {D, K}, f32_bytes(B_l1)},
        {"model.language_model.layers.1.mlp.experts.down_proj.s",              "F32", {1},    f32_bytes(s_vec)},
        {"model.language_model.layers.1.mlp.shared_expert.down_proj.weight.B", "F32", {D, K}, f32_bytes(B_l1)},
        {"model.language_model.layers.1.mlp.shared_expert.down_proj.weight.s", "F32", {1},    f32_bytes(s_vec)},
        // Layer 2: MiniCPM5 / standard HF naming, F16 dtype
        {"model.layers.2.self_attn.o_proj.weight.B",                           "F16", {D, K}, f16_bytes(B_l2)},
        {"model.layers.2.self_attn.o_proj.weight.s",                           "F32", {1},    f32_bytes(s_vec)},
        {"model.layers.2.mlp.down_proj.weight.B",                              "F16", {D, K}, f16_bytes(B_l2)},
        {"model.layers.2.mlp.down_proj.weight.s",                              "F32", {1},    f32_bytes(s_vec)},
    });

    llama_residual_proj proj;
    auto cpu_buft = [](int32_t) { return ggml_backend_cpu_buffer_type(); };
    check(proj.load_safetensors(path, n_layer, D, 1.0f, cpu_buft), "load_safetensors failed");
    check(proj.n_layers_active() == 2, "expected 2 active layers");
    check(proj.max_rank() == 2, "expected max_rank == 2");
    check(proj.n_unique_pairs() == 2, "expected deduplication to 2 unique pairs");
    check(proj.layer(1)->ffn_shared, "expected layer 1 ffn_shared");

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Dense output projection equivalence for T=1 (decode) and T=16 (prefill)
    for (int T : {1, 16}) {
        std::vector<float> W((size_t) D * in_dim);
        std::vector<float> X((size_t) T * in_dim);
        for (float & v : W) v = nd(rng);
        for (float & v : X) v = nd(rng);

        const auto Wp     = offline_edit_weight(W, B_l1, D, in_dim, K, s);
        const auto y_ref  = matmul_W_x(Wp, X, D, in_dim, T);
        const auto y_base = matmul_W_x(W,  X, D, in_dim, T);
        const auto y_opt  = run_ggml_proj(proj, y_base, D, T, 1, /*is_ffn=*/false);

        const float diff      = max_abs_diff(y_ref, y_opt);
        const float edit_mag  = max_abs_diff(y_base, y_ref);
        std::printf("[PASS] dense T=%2d: max_abs_diff=%.3e (edit_mag=%.3e)\n", T, diff, edit_mag);
        check(edit_mag > 1e-2f, "edit had negligible effect");
        check(diff < 1e-5f, "dense equivalence error >= 1e-5");
    }

    // 2. 8-expert MoE weighted sum + gated shared expert equivalence (T=1 and T=8)
    for (int T : {1, 8}) {
        const int n_exp = 8;
        std::vector<float> y_ref((size_t) T * D, 0.0f);
        std::vector<float> y_base((size_t) T * D, 0.0f);

        for (int e = 0; e < n_exp; ++e) {
            std::vector<float> We((size_t) D * in_dim);
            std::vector<float> He((size_t) T * in_dim);
            for (float & v : We) v = nd(rng);
            for (float & v : He) v = nd(rng);
            const auto Wep = offline_edit_weight(We, B_l1, D, in_dim, K, s);

            const auto ye_base = matmul_W_x(We,  He, D, in_dim, T);
            const auto ye_ref  = matmul_W_x(Wep, He, D, in_dim, T);
            const float prob = 0.05f + 0.02f * (float) e;
            for (size_t i = 0; i < y_base.size(); ++i) {
                y_base[i] += prob * ye_base[i];
                y_ref[i]  += prob * ye_ref[i];
            }
        }
        // Add sigmoid-gated shared expert
        {
            std::vector<float> Wsh((size_t) D * in_dim);
            std::vector<float> Hsh((size_t) T * in_dim);
            for (float & v : Wsh) v = nd(rng);
            for (float & v : Hsh) v = nd(rng);
            const auto Wshp = offline_edit_weight(Wsh, B_l1, D, in_dim, K, s);

            const auto ysh_base = matmul_W_x(Wsh,  Hsh, D, in_dim, T);
            const auto ysh_ref  = matmul_W_x(Wshp, Hsh, D, in_dim, T);
            const float gate = 0.73f;
            for (size_t i = 0; i < y_base.size(); ++i) {
                y_base[i] += gate * ysh_base[i];
                y_ref[i]  += gate * ysh_ref[i];
            }
        }

        const auto y_opt = run_ggml_proj(proj, y_base, D, T, 1, /*is_ffn=*/true);
        const float diff = max_abs_diff(y_ref, y_opt);
        const float edit_mag = max_abs_diff(y_base, y_ref);
        std::printf("[PASS] 8-expert MoE + shexp T=%2d: max_abs_diff=%.3e (edit_mag=%.3e)\n", T, diff, edit_mag);
        check(edit_mag > 1e-2f, "MoE edit had negligible effect");
        check(diff < 1e-5f, "MoE + shexp equivalence error >= 1e-5");
    }

    // 3. Scale = 0.0 returns exact input pointer (0 graph ops) & scale = 0.5 matches 0.5*s
    {
        proj.set_scale(0.0f);
        ggml_init_params p = {ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 4);
        check(proj.apply_attn(ctx, x, 1) == x, "scale=0 apply_attn must return cur");
        check(proj.apply_ffn(ctx, x, 1) == x,  "scale=0 apply_ffn must return cur");
        // Unedited layer 0 also returns cur even when scale=1.0
        proj.set_scale(1.0f);
        check(proj.apply_attn(ctx, x, 0) == x, "unedited layer 0 must return cur");
        ggml_free(ctx);

        proj.set_scale(0.5f);
        std::vector<float> W((size_t) D * in_dim), X((size_t) 4 * in_dim);
        for (float & v : W) v = nd(rng);
        for (float & v : X) v = nd(rng);
        const auto Wp     = offline_edit_weight(W, B_l1, D, in_dim, K, 0.5f * s);
        const auto y_ref  = matmul_W_x(Wp, X, D, in_dim, 4);
        const auto y_base = matmul_W_x(W,  X, D, in_dim, 4);
        const auto y_opt  = run_ggml_proj(proj, y_base, D, 4, 1, false);
        const float diff  = max_abs_diff(y_ref, y_opt);
        std::printf("[PASS] runtime scale=0.5: max_abs_diff=%.3e\n", diff);
        check(diff < 1e-5f, "scale=0.5 equivalence error >= 1e-5");
    }

    std::remove(path.c_str());
}

static void test_error_handling_and_c_api() {
    auto cpu_buft = [](int32_t) { return ggml_backend_cpu_buffer_type(); };

    // 1. Missing file throws
    {
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors("/tmp/does_not_exist_rproj_xyz.safetensors", 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "missing file must throw");
    }

    // 2. Truncated / malformed file throws
    {
        const std::string bad_path = "/tmp/test_residual_proj_bad.safetensors";
        {
            std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
            const uint64_t bogus_len = 1024 * 1024;
            f.write(reinterpret_cast<const char *>(&bogus_len), sizeof(bogus_len));
            f.write("{}", 2);
        }
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors(bad_path, 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(bad_path.c_str());
        check(threw, "truncated safetensors must throw");
    }

    // 3. Non-finite tensor value (NaN) throws
    {
        const std::string nan_path = "/tmp/test_residual_proj_nan.safetensors";
        std::vector<float> B(64 * 2, 0.0f);
        B[7] = std::nanf("");
        write_safetensors(nan_path, {
            {"model.layers.0.self_attn.o_proj.weight.B", "F32", {64, 2}, f32_bytes(B)},
            {"model.layers.0.self_attn.o_proj.weight.s", "F32", {1},     f32_bytes({1.5f})},
        });
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors(nan_path, 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(nan_path.c_str());
        check(threw, "NaN tensor value must throw");
    }

    // 4. Non-finite scale throws
    {
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors("/tmp/unused.safetensors", 4, 64, std::nanf(""), cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "non-finite scale must throw");
    }

    // 5. Public C API null safety
    check(llama_model_load_residual_proj(nullptr, "/tmp/x.safetensors", 1.0f) != 0, "null model load must fail");
    check(llama_model_set_residual_proj_scale(nullptr, 1.0f) != 0, "null model set_scale must fail");
    check(!llama_model_has_residual_proj(nullptr), "null model has_residual_proj must be false");
    check(llama_model_get_residual_proj_scale(nullptr) == 0.0f, "null model get_scale must be 0.0");

    // 6. Default llama_model_params fields
    const llama_model_params mp = llama_model_default_params();
    check(mp.residual_proj_path == nullptr, "default residual_proj_path must be nullptr");
    check(mp.residual_proj_scale == 1.0f,   "default residual_proj_scale must be 1.0");

    // 7. P0-3: Overflowing .B rank (> min(n_embd, 1024)) and negative/zero .s dims must throw
    {
        const std::string p_rank = "/tmp/test_residual_proj_bigrank.safetensors";
        write_safetensors(p_rank, {
            {"model.layers.0.self_attn.o_proj.weight.B", "F32", {64, 1025}, f32_bytes({0.0f})},
        });
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors(p_rank, 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(p_rank.c_str());
        check(threw, "excessive .B rank must throw");
    }
    {
        const std::string p_sneg = "/tmp/test_residual_proj_sneg.safetensors";
        std::vector<float> B(64 * 2, 0.0f);
        write_safetensors(p_sneg, {
            {"model.layers.0.self_attn.o_proj.weight.B", "F32", {64, 2},   f32_bytes(B)},
            {"model.layers.0.self_attn.o_proj.weight.s", "F32", {-1, -1},  f32_bytes({1.5f})},
        });
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors(p_sneg, 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(p_sneg.c_str());
        check(threw, "negative .s dimensions must throw");
    }

    // 8. P1-2: Distinct ffn_moe and ffn_shexp bases in the same layer must be rejected
    {
        const std::string p_dist = "/tmp/test_residual_proj_distinct_ffn.safetensors";
        const auto B1 = make_orthonormal_basis(64, 2, 11);
        const auto B2 = make_orthonormal_basis(64, 2, 22);
        write_safetensors(p_dist, {
            {"model.language_model.layers.1.mlp.experts.down_proj.B",              "F32", {64, 2}, f32_bytes(B1)},
            {"model.language_model.layers.1.mlp.experts.down_proj.s",              "F32", {1},     f32_bytes({1.5f})},
            {"model.language_model.layers.1.mlp.shared_expert.down_proj.weight.B", "F32", {64, 2}, f32_bytes(B2)},
            {"model.language_model.layers.1.mlp.shared_expert.down_proj.weight.s", "F32", {1},     f32_bytes({1.5f})},
        });
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors(p_dist, 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(p_dist.c_str());
        check(threw, "distinct ffn_moe and ffn_shexp bases must throw");
    }

    // 9. P1-3: .s-only safetensors (no .B tensors) must throw
    {
        const std::string p_sonly = "/tmp/test_residual_proj_sonly.safetensors";
        write_safetensors(p_sonly, {
            {"model.layers.0.self_attn.o_proj.weight.s", "F32", {1}, f32_bytes({1.5f})},
        });
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors(p_sonly, 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(p_sonly.c_str());
        check(threw, ".s-only file without .B must throw");
    }

    // 10. P1-4: Huge layer index (> 9 digits) must be safely ignored without std::out_of_range
    {
        const std::string p_huge = "/tmp/test_residual_proj_hugelayer.safetensors";
        const auto B1 = make_orthonormal_basis(64, 2, 33);
        write_safetensors(p_huge, {
            {"model.layers.99999999999999999999.self_attn.o_proj.weight.B", "BF16", {64, 2}, bf16_bytes(B1)},
            {"model.layers.0.self_attn.o_proj.weight.B",                    "BF16", {64, 2}, bf16_bytes(B1)},
            {"model.layers.0.self_attn.o_proj.weight.s",                    "F32",  {1},     f32_bytes({1.0f})},
        });
        llama_residual_proj p;
        check(p.load_safetensors(p_huge, 4, 64, 1.0f, cpu_buft), "BF16 + ignored huge-layer key should succeed");
        check(p.n_layers_active() == 1, "only layer 0 should be active");
        // P2-4: Re-loading on the same instance cleanly releases prior state
        check(p.load_safetensors(p_huge, 4, 64, 0.5f, cpu_buft), "re-load on same instance should succeed");
        check(std::fabs(p.scale() - 0.5f) < 1e-6f, "re-loaded scale must be 0.5");
        std::remove(p_huge.c_str());
    }

    // 11. P2-2: Negative data_offsets must throw
    {
        const std::string p_neg = "/tmp/test_residual_proj_negoffs.safetensors";
        const nlohmann::json hdr = {
            {"model.layers.0.self_attn.o_proj.weight.B", {
                {"dtype", "F32"},
                {"shape", {64, 2}},
                {"data_offsets", {-4, 512}},
            }},
        };
        const std::string hdr_str = hdr.dump();
        const uint64_t hdr_len = hdr_str.size();
        std::ofstream f(p_neg, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(&hdr_len), sizeof(hdr_len));
        f.write(hdr_str.data(), (std::streamsize) hdr_str.size());
        std::vector<uint8_t> pad(512, 0);
        f.write(reinterpret_cast<const char *>(pad.data()), (std::streamsize) pad.size());
        f.close();
        bool threw = false;
        try {
            llama_residual_proj p;
            p.load_safetensors(p_neg, 4, 64, 1.0f, cpu_buft);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(p_neg.c_str());
        check(threw, "negative data_offsets must throw");
    }

    std::printf("[PASS] error handling, overflow/NaN/distinct-FFN/s-only/huge-layer guards, BF16, reload & C API checks\n");
}

static void test_real_edit_safetensors(const std::string & path) {
    const int n_layer = 40;
    const int D       = 2048;
    const int in_dim  = 64;

    llama_residual_proj proj;
    auto cpu_buft = [](int32_t) { return ggml_backend_cpu_buffer_type(); };
    check(proj.load_safetensors(path, n_layer, D, 1.0f, cpu_buft), "failed to load real edit.safetensors");
    check(proj.n_layers_active() == 26, "expected 26 active layers in edit.safetensors");
    check(proj.max_rank() == 2, "expected max_rank=2 in edit.safetensors");
    check(proj.n_unique_pairs() == 26, "expected 26 deduplicated pairs in edit.safetensors");

    for (int il = 0; il < n_layer; ++il) {
        const auto * lp = proj.layer(il);
        check(lp != nullptr, "layer ptr null");
        const bool expected = (il >= 8 && il <= 33);
        check((lp->attn.B != nullptr) == expected, "unexpected attn active layer mask");
        check((lp->ffn_moe.B != nullptr) == expected, "unexpected ffn_moe active layer mask");
        check((lp->ffn_shexp.B != nullptr) == expected, "unexpected ffn_shexp active layer mask");
        if (expected) {
            check(lp->ffn_shared, "expected ffn_shared=true in edit.safetensors");
            check(lp->attn.B == lp->ffn_moe.B && lp->attn.B == lp->ffn_shexp.B,
                  "expected within-layer dedup across attn/moe/shexp");
            check(std::fabs(lp->attn.strength - 1.5f) < 1e-6f, "expected strength=1.5");
        }
    }

    // Verify exact equivalence against offline weight edit using real layer 8, 15, 33 bases
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    for (int il : {8, 15, 33}) {
        const auto * lp = proj.layer(il);
        const int K = lp->attn.rank;
        std::vector<float> B_t_raw((size_t) D * K);
        ggml_backend_tensor_get(lp->attn.B_t, B_t_raw.data(), 0, B_t_raw.size() * sizeof(float));

        // Check orthonormality B^T B == I_2
        for (int a = 0; a < K; ++a) {
            for (int b = 0; b < K; ++b) {
                double dot = 0.0;
                for (int i = 0; i < D; ++i) {
                    dot += (double) B_t_raw[(size_t) i * K + a] * (double) B_t_raw[(size_t) i * K + b];
                }
                const double target = (a == b) ? 1.0 : 0.0;
                check(std::fabs(dot - target) < 1e-5, "real edit.safetensors basis not orthonormal");
            }
        }

        const int T = 6;
        std::vector<float> W((size_t) D * in_dim), X((size_t) T * in_dim);
        for (float & v : W) v = nd(rng);
        for (float & v : X) v = nd(rng);
        const auto Wp     = offline_edit_weight(W, B_t_raw, D, in_dim, K, lp->attn.strength);
        const auto y_ref  = matmul_W_x(Wp, X, D, in_dim, T);
        const auto y_base = matmul_W_x(W,  X, D, in_dim, T);
        const auto y_opt  = run_ggml_proj(proj, y_base, D, T, il, /*is_ffn=*/true);
        const float diff  = max_abs_diff(y_ref, y_opt);
        std::printf("[PASS] real edit.safetensors L%d T=%d: max_abs_diff=%.3e\n", il, T, diff);
        check(diff < 1e-5f, "real edit.safetensors equivalence error >= 1e-5");
    }
}

} // namespace

int main(int argc, char ** argv) {
    test_synthetic_dense_and_moe();
    test_error_handling_and_c_api();
    if (argc > 1 && argv[1][0] != '\0') {
        test_real_edit_safetensors(argv[1]);
    } else if (const char * p = std::getenv("LLAMA_TEST_EDIT_SAFETENSORS"); p && p[0] != '\0') {
        test_real_edit_safetensors(p);
    }
    std::printf("ALL test-residual-proj CHECKS PASSED\n");
    return 0;
}
