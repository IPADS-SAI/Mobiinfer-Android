// Standalone Android arm64-v8a coexistence probe for dual Hexagon HTP sessions:
//   - Image side: libstable-diffusion.so (uses libggml-htp-img-v*.so)
//   - Main side:  libggml-base.so + libggml-hexagon.so (uses libggml-htp-v*.so)
//
// Zero model weights required. Tests both load orders (order=img-first and
// order=main-first) in a single process, verifies tiny F32 ggml_add graphs on
// both HTP0 backends, exercises a cross-side invocation while the first side
// stays live, and re-verifies the first side before tearing both down.
//
// Build on Linux with Android NDK clang++ (no ggml headers needed):
//   aarch64-linux-android29-clang++ -std=c++17 -O2 -Wall -Wextra \
//     tools/imagegen/test_dual_htp.cpp -ldl -o test_dual_htp

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

struct ggml_init_params_abi {
    size_t mem_size;
    void * mem_buffer;
    bool   no_alloc;
};

struct ggml_api {
    const char * label = nullptr;
    void * handle = nullptr;
    void * reg_handle = nullptr;

    void *      (*init)(ggml_init_params_abi) = nullptr;
    void        (*free_ctx)(void *) = nullptr;
    void *      (*new_tensor_2d)(void *, int, int64_t, int64_t) = nullptr;
    void *      (*add)(void *, void *, void *) = nullptr;
    void *      (*new_graph)(void *) = nullptr;
    void        (*build_forward_expand)(void *, void *) = nullptr;

    void *      (*hexagon_reg)(void) = nullptr;
    void        (*hexagon_set_arch)(const char *) = nullptr;
    size_t      (*reg_dev_count)(void *) = nullptr;
    void *      (*reg_dev_get)(void *, size_t) = nullptr;
    const char* (*dev_name)(void *) = nullptr;
    void *      (*dev_init)(void *, const char *) = nullptr;
    void *      (*alloc_ctx_tensors)(void *, void *) = nullptr;
    void        (*tensor_set)(void *, const void *, size_t, size_t) = nullptr;
    void        (*tensor_get)(const void *, void *, size_t, size_t) = nullptr;
    int         (*graph_compute)(void *, void *) = nullptr;
    void        (*buffer_free)(void *) = nullptr;
    void        (*backend_free)(void *) = nullptr;

    void * backend = nullptr;
    std::string active_dev_name;
};

template <typename T>
static bool load_sym(void * h, const char * name, T * out, bool required = true) {
    dlerror();
    void * p = dlsym(h, name);
    const char * err = dlerror();
    if (!p || err) {
        if (required) {
            std::fprintf(stderr, "FAIL: dlsym(%s) failed: %s\n", name, err ? err : "null");
        }
        *out = nullptr;
        return !required;
    }
    *out = reinterpret_cast<T>(p);
    return true;
}

static std::string basename_of(const char * path) {
    if (!path) return {};
    const char * slash = std::strrchr(path, '/');
    return slash ? std::string(slash + 1) : std::string(path);
}

static bool verify_sym_origin(const char * label, const char * sym_name, const void * sym_ptr, const char * expected_lib_path) {
    Dl_info info{};
    if (!sym_ptr || dladdr(sym_ptr, &info) == 0 || !info.dli_fname) {
        std::fprintf(stderr, "[%s] FAIL: dladdr(%s) failed\n", label, sym_name);
        return false;
    }
    const std::string actual_base = basename_of(info.dli_fname);
    const std::string expected_base = basename_of(expected_lib_path);
    bool match = (actual_base == expected_base);

    char * actual_real = realpath(info.dli_fname, nullptr);
    char * expected_real = realpath(expected_lib_path, nullptr);
    if (actual_real && expected_real) {
        match = (std::strcmp(actual_real, expected_real) == 0);
    }
    const std::string actual_str = actual_real ? actual_real : info.dli_fname;
    const std::string expected_str = expected_real ? expected_real : expected_lib_path;
    std::free(actual_real);
    std::free(expected_real);

    if (!match) {
        std::fprintf(stderr,
                     "[%s] FAIL: symbol %s resolved to unexpected DSO '%s' (expected '%s')\n",
                     label, sym_name, actual_str.c_str(), expected_str.c_str());
        return false;
    }
    std::printf("[%s] dladdr(%s) -> %s\n", label, sym_name, actual_str.c_str());
    return true;
}

static bool load_api(ggml_api & api, const char * label, const char * base_lib, const char * reg_lib, const char * arch) {
    api.label = label;
    const int flags = RTLD_NOW | RTLD_LOCAL;
    api.handle = dlopen(base_lib, flags);
    if (!api.handle) {
        std::fprintf(stderr, "[%s] FAIL: dlopen(%s): %s\n", label, base_lib, dlerror());
        return false;
    }
    if (std::strcmp(base_lib, reg_lib) == 0) {
        api.reg_handle = api.handle;
    } else {
        api.reg_handle = dlopen(reg_lib, flags);
        if (!api.reg_handle) {
            std::fprintf(stderr, "[%s] FAIL: dlopen(%s): %s\n", label, reg_lib, dlerror());
            return false;
        }
    }

    bool ok = true;
    ok &= load_sym(api.handle, "ggml_init", &api.init);
    ok &= load_sym(api.handle, "ggml_free", &api.free_ctx);
    ok &= load_sym(api.handle, "ggml_new_tensor_2d", &api.new_tensor_2d);
    ok &= load_sym(api.handle, "ggml_add", &api.add);
    ok &= load_sym(api.handle, "ggml_new_graph", &api.new_graph);
    ok &= load_sym(api.handle, "ggml_build_forward_expand", &api.build_forward_expand);
    ok &= load_sym(api.reg_handle, "ggml_backend_hexagon_reg", &api.hexagon_reg);
    load_sym(api.reg_handle, "ggml_backend_hexagon_set_arch", &api.hexagon_set_arch, /*required=*/false);
    ok &= load_sym(api.handle, "ggml_backend_reg_dev_count", &api.reg_dev_count);
    ok &= load_sym(api.handle, "ggml_backend_reg_dev_get", &api.reg_dev_get);
    ok &= load_sym(api.handle, "ggml_backend_dev_name", &api.dev_name);
    ok &= load_sym(api.handle, "ggml_backend_dev_init", &api.dev_init);
    ok &= load_sym(api.handle, "ggml_backend_alloc_ctx_tensors", &api.alloc_ctx_tensors);
    ok &= load_sym(api.handle, "ggml_backend_tensor_set", &api.tensor_set);
    ok &= load_sym(api.handle, "ggml_backend_tensor_get", &api.tensor_get);
    ok &= load_sym(api.handle, "ggml_backend_graph_compute", &api.graph_compute);
    ok &= load_sym(api.handle, "ggml_backend_buffer_free", &api.buffer_free);
    ok &= load_sym(api.handle, "ggml_backend_free", &api.backend_free);
    if (!ok) {
        return false;
    }

    ok &= verify_sym_origin(label, "ggml_init", reinterpret_cast<const void *>(api.init), base_lib);
    ok &= verify_sym_origin(label, "ggml_add", reinterpret_cast<const void *>(api.add), base_lib);
    ok &= verify_sym_origin(label, "ggml_backend_graph_compute", reinterpret_cast<const void *>(api.graph_compute), base_lib);
    ok &= verify_sym_origin(label, "ggml_backend_hexagon_reg", reinterpret_cast<const void *>(api.hexagon_reg), reg_lib);
    if (!ok) {
        return false;
    }

    if (api.hexagon_set_arch && arch && arch[0] != '\0') {
        api.hexagon_set_arch(arch);
    }
    void * reg = api.hexagon_reg();
    if (!reg) {
        std::fprintf(stderr, "[%s] FAIL: ggml_backend_hexagon_reg() returned null\n", label);
        return false;
    }
    const size_t n_dev = api.reg_dev_count(reg);
    std::printf("[%s] hexagon reg=%p dev_count=%zu\n", label, reg, n_dev);
    if (n_dev == 0) {
        std::fprintf(stderr, "[%s] FAIL: no Hexagon devices reported\n", label);
        return false;
    }
    void * dev = api.reg_dev_get(reg, 0);
    if (!dev) {
        std::fprintf(stderr, "[%s] FAIL: dev 0 is null\n", label);
        return false;
    }
    const char * dname = api.dev_name(dev);
    api.active_dev_name = dname ? dname : "(null)";
    api.backend = api.dev_init(dev, nullptr);
    if (!api.backend) {
        std::fprintf(stderr, "[%s] FAIL: dev_init(%s) returned null\n", label, api.active_dev_name.c_str());
        return false;
    }
    std::printf("[%s] initialized backend=%p dev=%s\n", label, api.backend, api.active_dev_name.c_str());
    return true;
}

static bool run_add_test(ggml_api & api, const char * tag, float bias) {
    constexpr int64_t N = 256;
    const size_t nbytes = static_cast<size_t>(N * N) * sizeof(float);
    std::vector<float> a(N * N), b(N * N), out(N * N, -999.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(i % 97) * 0.25f + bias;
        b[i] = static_cast<float>(i % 53) * 0.5f - bias * 0.5f;
    }

    ggml_init_params_abi p{ 1024 * 1024, nullptr, true };
    void * ctx = api.init(p);
    if (!ctx) {
        std::fprintf(stderr, "[%s:%s] FAIL: ggml_init null\n", api.label, tag);
        return false;
    }
    // GGML_TYPE_F32 == 0 on both ggml builds.
    void * ta = api.new_tensor_2d(ctx, 0, N, N);
    void * tb = api.new_tensor_2d(ctx, 0, N, N);
    void * tc = api.add(ctx, ta, tb);
    void * buf = api.alloc_ctx_tensors(ctx, api.backend);
    if (!buf) {
        std::fprintf(stderr, "[%s:%s] FAIL: alloc_ctx_tensors null\n", api.label, tag);
        api.free_ctx(ctx);
        return false;
    }
    api.tensor_set(ta, a.data(), 0, nbytes);
    api.tensor_set(tb, b.data(), 0, nbytes);

    ggml_init_params_abi gp{ 4 * 1024 * 1024, nullptr, true };
    void * gctx = api.init(gp);
    void * gf = api.new_graph(gctx);
    api.build_forward_expand(gf, tc);
    const int rc = api.graph_compute(api.backend, gf);
    if (rc != 0) {
        std::fprintf(stderr, "[%s:%s] FAIL: graph_compute rc=%d\n", api.label, tag, rc);
        api.free_ctx(gctx);
        api.buffer_free(buf);
        api.free_ctx(ctx);
        return false;
    }
    api.tensor_get(tc, out.data(), 0, nbytes);

    float max_abs = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) {
        const float actual   = out[i];
        const float expected = a[i] + b[i];
        const float err      = std::fabs(actual - expected);
        if (!std::isfinite(actual) || !std::isfinite(expected) || !std::isfinite(err)) {
            std::fprintf(stderr,
                         "[%s:%s] FAIL: non-finite value at i=%zu actual=%g expected=%g err=%g\n",
                         api.label, tag, i, actual, expected, err);
            api.free_ctx(gctx);
            api.buffer_free(buf);
            api.free_ctx(ctx);
            return false;
        }
        if (err > max_abs) max_abs = err;
    }
    api.free_ctx(gctx);
    api.buffer_free(buf);
    api.free_ctx(ctx);

    const bool ok = std::isfinite(max_abs) && max_abs <= 1e-4f;
    std::printf("[%s:%s] %s max_abs=%.6g\n", api.label, tag, ok ? "PASS" : "FAIL", max_abs);
    return ok;
}

static void teardown(ggml_api & api) {
    if (api.backend && api.backend_free) {
        api.backend_free(api.backend);
        api.backend = nullptr;
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <img-first|main-first> <lib_dir> [htp_arch]\n", argv[0]);
        return 2;
    }
    const std::string order = argv[1];
    const std::string dir   = argv[2];
    const char * arch = argc >= 4 ? argv[3] : "v81";

    const std::string sd_lib       = dir + "/libstable-diffusion.so";
    const std::string main_base    = dir + "/libggml-base.so";
    const std::string main_hex     = dir + "/libggml-hexagon.so";

    std::printf("=== dual-htp coexistence probe: order=%s arch=%s dir=%s ===\n", order.c_str(), arch, dir.c_str());

    ggml_api img, main_api;
    bool ok = true;
    if (order == "img-first") {
        ok &= load_api(img, "IMG", sd_lib.c_str(), sd_lib.c_str(), arch);
        if (ok) ok &= run_add_test(img, "solo-before", 1.0f);
        if (ok) ok &= load_api(main_api, "MAIN", main_base.c_str(), main_hex.c_str(), arch);
        if (ok && (img.init == main_api.init || img.hexagon_reg == main_api.hexagon_reg || img.backend == main_api.backend)) {
            std::fprintf(stderr, "FAIL: IMG and MAIN resolved overlapping symbols or backend handle\n");
            ok = false;
        }
        if (ok) ok &= run_add_test(main_api, "coexist-1", 2.0f);
        if (ok) ok &= run_add_test(img, "coexist-return", 3.0f);
        if (ok) ok &= run_add_test(main_api, "coexist-2", 4.0f);
    } else if (order == "main-first") {
        ok &= load_api(main_api, "MAIN", main_base.c_str(), main_hex.c_str(), arch);
        if (ok) ok &= run_add_test(main_api, "solo-before", 1.0f);
        if (ok) ok &= load_api(img, "IMG", sd_lib.c_str(), sd_lib.c_str(), arch);
        if (ok && (img.init == main_api.init || img.hexagon_reg == main_api.hexagon_reg || img.backend == main_api.backend)) {
            std::fprintf(stderr, "FAIL: MAIN and IMG resolved overlapping symbols or backend handle\n");
            ok = false;
        }
        if (ok) ok &= run_add_test(img, "coexist-1", 2.0f);
        if (ok) ok &= run_add_test(main_api, "coexist-return", 3.0f);
        if (ok) ok &= run_add_test(img, "coexist-2", 4.0f);
    } else {
        std::fprintf(stderr, "invalid order: %s\n", order.c_str());
        return 2;
    }

    teardown(img);
    teardown(main_api);
    std::printf("RESULT(%s): %s\n", order.c_str(), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
