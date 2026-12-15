/*
 * Load-mode parameter round-trip test (C02, C10, C16): compares common/arg.cpp
 * parsing, common_model_params_to_llama() in common/common.cpp, and
 * llama_load_mode string/enum round-trip. Parsing/conversion mismatches fail.
 *
 * From repository root, with configured build directory BUILD (binaries in $BUILD/bin):
 *   BUILD=${BUILD:-../build}
 *   c++ -std=c++17 -Wall -Wextra -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DLLAMA_SHARED \
 *     -Icommon -Ivendor -Iinclude -Iggml/include tests/test-load-mode-params.cpp \
 *     -o "$BUILD/bin/test-load-mode-params" -Wl,-rpath,"$(realpath "$BUILD/bin")/" -L"$BUILD/bin" \
 *     -lllama-common -lllama -lggml -lggml-cpu -lggml-base -lssl -lcrypto -lpthread -ldl -lm
 *   "$BUILD/bin/test-load-mode-params"
 */
#include "arg.h"
#include "common.h"
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

struct mode_spec {
    const char * name;
    enum llama_load_mode value;
};

static const mode_spec g_modes[] = {
    { "auto",       LLAMA_LOAD_MODE_AUTO       },
    { "none",       LLAMA_LOAD_MODE_NONE       },
    { "mmap",       LLAMA_LOAD_MODE_MMAP       },
    { "mlock",      LLAMA_LOAD_MODE_MLOCK      },
    { "mmap+mlock", LLAMA_LOAD_MODE_MMAP_MLOCK },
    { "dio",        LLAMA_LOAD_MODE_DIRECT_IO  },
};

static int g_checks = 0, g_failures = 0;

static std::string mode_label(enum llama_load_mode mode) {
    const char * name = llama_load_mode_name(mode);
    return std::to_string((int) mode) + "(" + (name ? name : "<null>") + ")";
}

static void check(bool ok, const std::string & label,
                  const std::string & actual, const std::string & expected) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        printf("FAIL %s: actual=%s expected=%s\n", label.c_str(), actual.c_str(), expected.c_str());
    }
}

static bool run_parse(const char * env, std::vector<std::string> args, common_params & params) {
#ifndef _WIN32
    if (env) {
        setenv("LLAMA_ARG_LOAD_MODE", env, 1);
    } else {
        unsetenv("LLAMA_ARG_LOAD_MODE");
    }
#else
    (void) env;
#endif
    std::vector<char *> argv;
    for (auto & arg : args) argv.push_back(arg.data());
    return common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_COMMON);
}

static void run_valid(const char * label, const char * env,
                      std::vector<std::string> args, enum llama_load_mode expected) {
    common_params params;
    bool ok = run_parse(env, args, params);
    llama_model_params mparams = common_model_params_to_llama(params);
    printf("%-28s parse_ok=%s parsed=%s final=%s expected=%s\n", label, ok ? "true" : "false",
           mode_label(params.load_mode).c_str(), mode_label(mparams.load_mode).c_str(),
           mode_label(expected).c_str());
    check(ok, std::string(label) + " parse_ok", ok ? "true" : "false", "true");
    check(params.load_mode == expected, std::string(label) + " common_params.load_mode",
          mode_label(params.load_mode), mode_label(expected));
    check(mparams.load_mode == expected, std::string(label) + " llama_model_params.load_mode",
          mode_label(mparams.load_mode), mode_label(expected));
}

static void run_invalid(const char * label, const char * env,
                        std::vector<std::string> args) {
    common_params params;
    params.load_mode = LLAMA_LOAD_MODE_MLOCK; // sentinel: failed parse must restore it
    bool ok = run_parse(env, args, params);
    printf("%-28s parse_ok=%s parsed=%s expected=reject+%s\n", label, ok ? "true" : "false",
           mode_label(params.load_mode).c_str(), mode_label(LLAMA_LOAD_MODE_MLOCK).c_str());
    check(!ok, std::string(label) + " rejected", ok ? "true" : "false", "false");
    check(params.load_mode == LLAMA_LOAD_MODE_MLOCK, std::string(label) + " reset load_mode",
          mode_label(params.load_mode), mode_label(LLAMA_LOAD_MODE_MLOCK));
}

int main() {
    printf("== llama_load_mode string/enum round-trip ==\n");
    for (const auto & m : g_modes) {
        enum llama_load_mode parsed = LLAMA_LOAD_MODE_NONE;
        std::string error;
        try {
            parsed = llama_load_mode_from_str(m.name);
        } catch (const std::exception & e) {
            error = e.what();
        }
        const char * name = llama_load_mode_name(m.value);
        std::string parsed_s = error.empty() ? mode_label(parsed) : "throw:" + error;
        std::string name_s = name ? name : "<null>";
        printf("%-10s enum=%s from_str=%s name=%s\n", m.name,
               mode_label(m.value).c_str(), parsed_s.c_str(), name_s.c_str());
        check(error.empty() && parsed == m.value, std::string("from_str ") + m.name,
              parsed_s, mode_label(m.value));
        check(name_s == m.name, std::string("name ") + m.name, name_s, m.name);
    }
    bool invalid_threw = false;
    try { (void) llama_load_mode_from_str("bogus"); } catch (const std::exception &) { invalid_threw = true; }
    check(invalid_threw, "from_str bogus", invalid_threw ? "throw" : "no-throw", "throw");

    printf("\n== CLI/env parse and conversion ==\n");
    run_valid("no-args-default", nullptr, {"binary_name", "-m", "model_file.gguf"}, LLAMA_LOAD_MODE_AUTO);
    for (const auto & m : g_modes) {
        std::string label = std::string("cli-") + m.name;
        run_valid(label.c_str(), nullptr,
                  {"binary_name", "-m", "model_file.gguf", "--load-mode", m.name}, m.value);
    }
    run_valid("cli-alias-lm-dio", nullptr,
              {"binary_name", "-m", "model_file.gguf", "-lm", "dio"}, LLAMA_LOAD_MODE_DIRECT_IO);
    run_invalid("invalid-cli-value", nullptr,
                {"binary_name", "-m", "model_file.gguf", "--load-mode", "mmap", "--load-mode", "bogus"});
    run_invalid("invalid-cli-empty", nullptr,
                {"binary_name", "-m", "model_file.gguf", "--load-mode", "mmap", "--load-mode", ""});
    run_invalid("invalid-cli-missing", nullptr,
                {"binary_name", "-m", "model_file.gguf", "--load-mode", "mmap", "--load-mode"});
#ifndef _WIN32
    run_valid("env-mmap", "mmap", {"binary_name", "-m", "model_file.gguf"}, LLAMA_LOAD_MODE_MMAP);
    run_invalid("env-invalid", "bogus", {"binary_name", "-m", "model_file.gguf"});
    run_invalid("env-empty", "", {"binary_name", "-m", "model_file.gguf"});
    run_valid("conflict-env-mmap-cli-dio", "mmap",
              {"binary_name", "-m", "model_file.gguf", "--load-mode", "dio"}, LLAMA_LOAD_MODE_DIRECT_IO);
    run_valid("conflict-env-dio-cli-mmap", "dio",
              {"binary_name", "-m", "model_file.gguf", "-lm", "mmap"}, LLAMA_LOAD_MODE_MMAP);
    run_valid("conflict-env-mmap-cli-auto", "mmap",
              {"binary_name", "-m", "model_file.gguf", "--load-mode", "auto"}, LLAMA_LOAD_MODE_AUTO);
#endif

    printf("\nSUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
