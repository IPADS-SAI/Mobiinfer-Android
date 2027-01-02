#include "token2wav/token2wav-impl.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr); \
        return 1; \
    } \
} while (false)

using omni::vocoder::hifigan2::hg2_gguf_model_loader;
using omni::vocoder::hifigan2::hg2_hift_generator;

namespace {

static int test_upsample_case(ggml_backend_t backend,
                              const char *   label,
                              int64_t        T,
                              int64_t        Cin,
                              int64_t        Cout,
                              int64_t        B,
                              int            s,
                              int64_t        K,
                              ggml_type      wtype,
                              bool           use_cpu_custom_ops,
                              bool           promote_f32,
                              double         max_abs_tol,
                              double         rel_l2_tol) {
    std::mt19937 rng(static_cast<uint32_t>(1009 + T * 7 + Cin * 13 + Cout * 17 + s * 31 + K * 37));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> h_x((size_t) (T * Cin * B));
    std::vector<float> h_w((size_t) (K * Cin * Cout));
    std::vector<float> h_b((size_t) Cout);
    for (float & v : h_x) v = dist(rng);
    for (float & v : h_w) v = dist(rng);
    for (float & v : h_b) v = dist(rng);

    std::vector<ggml_fp16_t> h_w_f16;
    if (wtype == GGML_TYPE_F16) {
        h_w_f16.resize(h_w.size());
        for (size_t i = 0; i < h_w.size(); ++i) {
            h_w_f16[i] = ggml_fp32_to_fp16(h_w[i]);
            h_w[i]     = ggml_fp16_to_fp32(h_w_f16[i]);
        }
    }

    std::vector<float> h_wf_f32;
    const int64_t K_eff = hg2_hift_generator::fold_causal_upsample_weight_f32(
        h_w.data(), K, Cin, Cout, s, h_wf_f32);
    const int64_t expected_keff = (K - 1 + s - 1) / s + 1;
    CHECK(K_eff == expected_keff);
    CHECK((int64_t) h_wf_f32.size() == K_eff * Cin * (int64_t) s * Cout);

    std::vector<ggml_fp16_t> h_wf_f16;
    if (wtype == GGML_TYPE_F16) {
        h_wf_f16.resize(h_wf_f32.size());
        for (size_t i = 0; i < h_wf_f32.size(); ++i) {
            h_wf_f16[i] = ggml_fp32_to_fp16(h_wf_f32[i]);
        }
    }

    auto run = [&](bool use_folded, std::vector<float> & out) -> int {
        ggml_init_params p{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * wctx = ggml_init(p);
        CHECK(wctx != nullptr);
        ggml_tensor * tx  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, T, Cin, B);
        ggml_tensor * tw  = ggml_new_tensor_3d(wctx, wtype, K, Cin, Cout);
        ggml_tensor * tb  = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, Cout);
        ggml_tensor * twf = use_folded ? ggml_new_tensor_3d(wctx, wtype, K_eff, Cin, (int64_t) s * Cout) : nullptr;

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        CHECK(wbuf != nullptr);
        ggml_backend_tensor_set(tx, h_x.data(), 0, h_x.size() * sizeof(float));
        ggml_backend_tensor_set(tb, h_b.data(), 0, h_b.size() * sizeof(float));
        if (wtype == GGML_TYPE_F16) {
            ggml_backend_tensor_set(tw, h_w_f16.data(), 0, h_w_f16.size() * sizeof(ggml_fp16_t));
            if (twf) {
                ggml_backend_tensor_set(twf, h_wf_f16.data(), 0, h_wf_f16.size() * sizeof(ggml_fp16_t));
            }
        } else {
            ggml_backend_tensor_set(tw, h_w.data(), 0, h_w.size() * sizeof(float));
            if (twf) {
                ggml_backend_tensor_set(twf, h_wf_f32.data(), 0, h_wf_f32.size() * sizeof(float));
            }
        }

        ggml_context * gctx = ggml_init(p);
        CHECK(gctx != nullptr);
        ggml_tensor * y = hg2_hift_generator::build_causal_upsample1d_graph(
            gctx, tx, tw, tb, s, use_cpu_custom_ops, promote_f32, twf);
        CHECK(y != nullptr);
        CHECK(y->ne[0] == T * s && y->ne[1] == Cout && y->ne[2] == B);

        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, y);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        CHECK(ga != nullptr);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        out.resize((size_t) (T * s * Cout * B));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return 0;
    };

    std::vector<float> y_ref, y_fold;
    if (B == 1) {
        CHECK(run(false, y_ref) == 0);
    } else {
        // Direct scalar reference for B > 1 (legacy hg_build_conv1d_1d assumes B == 1).
        const int64_t Ts = T * s;
        y_ref.assign((size_t) (Ts * Cout * B), 0.0f);
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t co = 0; co < Cout; ++co) {
                for (int64_t u = 0; u < Ts; ++u) {
                    double acc = (double) h_b[(size_t) co];
                    for (int64_t c = 0; c < Cin; ++c) {
                        for (int64_t k = 0; k < K; ++k) {
                            const int64_t m = u - (K - 1) + k;
                            if (m < 0) continue;
                            const int64_t t_in = m / s;
                            const size_t x_idx = (size_t) t_in + (size_t) T * ((size_t) c + (size_t) Cin * (size_t) b);
                            const size_t w_idx = (size_t) k + (size_t) K * ((size_t) c + (size_t) Cin * (size_t) co);
                            acc += (double) h_x[x_idx] * (double) h_w[w_idx];
                        }
                    }
                    const size_t y_idx = (size_t) u + (size_t) Ts * ((size_t) co + (size_t) Cout * (size_t) b);
                    y_ref[y_idx] = (float) acc;
                }
            }
        }
    }
    CHECK(run(true, y_fold) == 0);
    CHECK(y_ref.size() == y_fold.size());

    double max_abs = 0.0;
    double sum_err = 0.0;
    double sum_ref = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double d = std::fabs((double) y_ref[i] - (double) y_fold[i]);
        if (d > max_abs) max_abs = d;
        sum_err += d * d;
        sum_ref += (double) y_ref[i] * (double) y_ref[i];
    }
    const double rel_l2 = std::sqrt(sum_err / (sum_ref + 1e-30));
    if (max_abs > max_abs_tol || rel_l2 > rel_l2_tol) {
        std::fprintf(stderr, "FAIL %s: max_abs=%.3e (tol=%.3e) rel_l2=%.3e (tol=%.3e)\n",
                     label, max_abs, max_abs_tol, rel_l2, rel_l2_tol);
        return 1;
    }
    return 0;
}

static bool write_synthetic_hift_gguf(const std::string & path, bool causal) {
    gguf_context * gctx = gguf_init_empty();
    if (!gctx) return false;
    gguf_set_val_bool(gctx, "hift.causal", causal);

    ggml_init_params p{ 4 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }

    auto add_tensor = [&](const char * name, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        ggml_set_name(t, name);
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gctx, t);
    };

    // Tiny shapes with realistic kernel sizes & causal/legacy layout.
    if (causal) {
        add_tensor("conv_pre.weight", GGML_TYPE_F16, 5, 4, 8);
        add_tensor("ups.0.weight", GGML_TYPE_F16, 16, 8, 4);
        add_tensor("ups.1.weight", GGML_TYPE_F16, 10, 4, 2);
        add_tensor("ups.2.weight", GGML_TYPE_F16, 6, 2, 2);
    } else {
        add_tensor("conv_pre.weight", GGML_TYPE_F16, 7, 4, 8);
        add_tensor("ups.0.weight", GGML_TYPE_F16, 16, 4, 8);
        add_tensor("ups.1.weight", GGML_TYPE_F16, 10, 2, 4);
        add_tensor("ups.2.weight", GGML_TYPE_F16, 6, 2, 2);
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gctx);
    return ok;
}

static std::filesystem::path resolve_temp_dir() {
    std::error_code ec;
    if (const char * env_tmp = std::getenv("TMPDIR"); env_tmp && *env_tmp) {
        std::filesystem::path p(env_tmp);
        if (std::filesystem::is_directory(p, ec)) {
            return p;
        }
    }
    ec.clear();
    std::filesystem::path p = std::filesystem::temp_directory_path(ec);
    if (!ec && !p.empty() && std::filesystem::is_directory(p, ec)) {
        return p;
    }
#if defined(__ANDROID__)
    ec.clear();
    std::filesystem::path android_tmp("/data/local/tmp");
    if (std::filesystem::is_directory(android_tmp, ec)) {
        return android_tmp;
    }
#endif
    return std::filesystem::path(".");
}

static int test_loader_integration(ggml_backend_t backend) {
#ifdef _WIN32
    const long long pid = static_cast<long long>(_getpid());
#else
    const long long pid = static_cast<long long>(getpid());
#endif
    const long long ts = static_cast<long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string suffix = std::to_string(pid) + "_" + std::to_string(ts);
    const std::filesystem::path tmp_dir = resolve_temp_dir();
    const std::string causal_path = (tmp_dir / ("test_omni_hift_upsample_fold_causal_" + suffix + ".gguf")).string();
    const std::string legacy_path = (tmp_dir / ("test_omni_hift_upsample_fold_legacy_" + suffix + ".gguf")).string();

    struct Cleanup {
        std::string causal;
        std::string legacy;
        bool        had_env = false;
        std::string prev_env;
        ~Cleanup() {
            if (had_env) {
                setenv("OMNI_T2W_FOLD_CAUSAL_UPSAMPLE", prev_env.c_str(), 1);
            } else {
                unsetenv("OMNI_T2W_FOLD_CAUSAL_UPSAMPLE");
            }
            std::error_code ec;
            if (!causal.empty()) {
                std::filesystem::remove(causal, ec);
            }
            if (!legacy.empty()) {
                std::filesystem::remove(legacy, ec);
            }
        }
    } cleanup{ causal_path, legacy_path, false, {} };
    if (const char * prev = std::getenv("OMNI_T2W_FOLD_CAUSAL_UPSAMPLE")) {
        cleanup.had_env  = true;
        cleanup.prev_env = prev;
    }

    CHECK(write_synthetic_hift_gguf(causal_path, true));
    CHECK(write_synthetic_hift_gguf(legacy_path, false));

    // 1. Causal GGUF with default env (folding ON) -> folded tensors present with expected [3, Cin, s*Cout].
    unsetenv("OMNI_T2W_FOLD_CAUSAL_UPSAMPLE");
    {
        hg2_gguf_model_loader loader;
        CHECK(loader.hg_gguf_model_loader_load_from_file(causal_path, backend));
        ggml_tensor * f0 = loader.hg_gguf_model_loader_get_folded_up("ups.0.weight");
        ggml_tensor * f1 = loader.hg_gguf_model_loader_get_folded_up("ups.1.weight");
        ggml_tensor * f2 = loader.hg_gguf_model_loader_get_folded_up("ups.2.weight");
        CHECK(f0 != nullptr && f0->type == GGML_TYPE_F16 && f0->ne[0] == 3 && f0->ne[1] == 8 && f0->ne[2] == 8 * 4);
        CHECK(f1 != nullptr && f1->type == GGML_TYPE_F16 && f1->ne[0] == 3 && f1->ne[1] == 4 && f1->ne[2] == 5 * 2);
        CHECK(f2 != nullptr && f2->type == GGML_TYPE_F16 && f2->ne[0] == 3 && f2->ne[1] == 2 && f2->ne[2] == 3 * 2);
    }

    // 2. Causal GGUF with OMNI_T2W_FOLD_CAUSAL_UPSAMPLE=0 -> folding disabled cleanly.
    setenv("OMNI_T2W_FOLD_CAUSAL_UPSAMPLE", "0", 1);
    {
        hg2_gguf_model_loader loader;
        CHECK(loader.hg_gguf_model_loader_load_from_file(causal_path, backend));
        CHECK(loader.hg_gguf_model_loader_get_folded_up("ups.0.weight") == nullptr);
        CHECK(loader.hg_gguf_model_loader_get_folded_up("ups.1.weight") == nullptr);
        CHECK(loader.hg_gguf_model_loader_get_folded_up("ups.2.weight") == nullptr);
    }
    unsetenv("OMNI_T2W_FOLD_CAUSAL_UPSAMPLE");

    // 3. Legacy non-causal GGUF -> must NOT fold upsample weights.
    {
        hg2_gguf_model_loader loader;
        CHECK(loader.hg_gguf_model_loader_load_from_file(legacy_path, backend));
        CHECK(loader.hg_gguf_model_loader_get_folded_up("ups.0.weight") == nullptr);
        CHECK(loader.hg_gguf_model_loader_get_folded_up("ups.1.weight") == nullptr);
        CHECK(loader.hg_gguf_model_loader_get_folded_up("ups.2.weight") == nullptr);
    }

    return 0;
}

}  // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(backend != nullptr);
    ggml_backend_cpu_set_n_threads(backend, 2);

    // Edge guard on pure helper.
    {
        std::vector<float> dst;
        const float dummy = 1.0f;
        CHECK(hg2_hift_generator::fold_causal_upsample_weight_f32(nullptr, 16, 4, 4, 8, dst) == 0);
        CHECK(hg2_hift_generator::fold_causal_upsample_weight_f32(&dummy, 16, 4, 4, 1, dst) == 0);
        CHECK(hg2_hift_generator::fold_causal_upsample_weight_f32(&dummy, 0, 4, 4, 8, dst) == 0);
    }

    // F32 exact parity across production & edge shapes, both custom CPU im2col and generic ggml_im2col.
    for (bool custom_ops : { true, false }) {
        CHECK(test_upsample_case(backend, "up0_f32",      7,  32, 16, 1, 8, 16, GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
        CHECK(test_upsample_case(backend, "up1_f32",      9,  24, 12, 1, 5, 10, GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
        CHECK(test_upsample_case(backend, "up2_f32",      11, 16, 8,  1, 3, 6,  GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
        CHECK(test_upsample_case(backend, "T1_f32",       1,  16, 8,  1, 8, 16, GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
        CHECK(test_upsample_case(backend, "B2_f32",       5,  16, 8,  2, 5, 10, GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
        CHECK(test_upsample_case(backend, "K1_f32",       6,  8,  4,  1, 4, 1,  GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
        CHECK(test_upsample_case(backend, "KeqS_f32",     6,  8,  4,  1, 5, 5,  GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
        CHECK(test_upsample_case(backend, "Knonmult_f32", 6,  8,  4,  1, 3, 7,  GGML_TYPE_F32, custom_ops, false, 1e-4, 1e-5) == 0);
    }

    // F16 weight parity on both custom CPU im2col and generic path (with promote_f32).
    for (bool custom_ops : { true, false }) {
        CHECK(test_upsample_case(backend, "up0_f16", 7,  32, 16, 1, 8, 16, GGML_TYPE_F16, custom_ops, !custom_ops, 5e-3, 2e-3) == 0);
        CHECK(test_upsample_case(backend, "up1_f16", 9,  24, 12, 1, 5, 10, GGML_TYPE_F16, custom_ops, !custom_ops, 5e-3, 2e-3) == 0);
        CHECK(test_upsample_case(backend, "up2_f16", 11, 16, 8,  1, 3, 6,  GGML_TYPE_F16, custom_ops, !custom_ops, 5e-3, 2e-3) == 0);
        CHECK(test_upsample_case(backend, "B2_f16",  5,  16, 8,  2, 5, 10, GGML_TYPE_F16, custom_ops, !custom_ops, 5e-3, 2e-3) == 0);
    }

    // GGUF loader integration + env kill-switch + legacy non-causal guard.
    CHECK(test_loader_integration(backend) == 0);

    ggml_backend_free(backend);
    std::printf("test-omni-hift-upsample-fold: ALL PASSED\n");
    return 0;
}
