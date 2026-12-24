#include "arg.h"
#include "common.h"
#include "log.h"
#include "server-android-config.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond) do { \
    if (cond) { \
        ++g_passed; \
    } else { \
        ++g_failed; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

bool parse_argv(const std::vector<std::string> & args, common_params & params) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    std::vector<std::string> storage = args;
    for (std::string & s : storage) {
        argv.push_back(s.data());
    }
    return common_params_parse(static_cast<int>(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SERVER);
}

std::string read_file_text(const std::filesystem::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::filesystem::path make_temp_log_path(const char * suffix) {
#if defined(__unix__) || defined(__APPLE__)
    const long pid = static_cast<long>(getpid());
#else
    const long pid = 0;
#endif
    return std::filesystem::temp_directory_path() /
           ("test-server-android-config-" + std::to_string(pid) + "-" + suffix + ".log");
}

void test_pre_parse_backend_registration_info_emitted() {
    const std::filesystem::path log_path = make_temp_log_path("preparse");
    std::error_code ec;
    std::filesystem::remove(log_path, ec);

    // Simulate cold process startup threshold (LOG_DEFAULT_LLAMA == 3).
    common_log_set_verbosity_thold(LOG_DEFAULT_LLAMA);
    CHECK(common_log_get_verbosity_thold() == LOG_DEFAULT_LLAMA);

    common_params params;
    server_android::init_default_params(params);
    server_android::init_logging(params);
    common_log_set_file(common_log_main(), log_path.string().c_str());

    // Threshold must already be LOG_LEVEL_TRACE BEFORE common_params_parse()
    // so backend registration summaries (e.g. [hexagon-cfg]) are not dropped.
    CHECK(common_log_get_verbosity_thold() == LOG_LEVEL_TRACE);
    common_log_default_callback(GGML_LOG_LEVEL_INFO, "[hexagon-cfg] pre-parse-visible\n", nullptr);
    common_log_default_callback(GGML_LOG_LEVEL_DEBUG, "[hexagon-cfg] pre-parse-debug-hidden\n", nullptr);
    common_log_flush(common_log_main());
    common_log_set_file(common_log_main(), nullptr);

    const std::string log_text = read_file_text(log_path);
    std::filesystem::remove(log_path, ec);

    CHECK(log_text.find("[hexagon-cfg] pre-parse-visible") != std::string::npos);
    CHECK(log_text.find("[hexagon-cfg] pre-parse-debug-hidden") == std::string::npos);

    // Explicit -lv 3 during parse must still lower verbosity afterward.
    CHECK(parse_argv({"llama-server", "-m", "dummy.gguf", "-lv", "3"}, params));
    CHECK(common_log_get_verbosity_thold() == LOG_LEVEL_INFO);
}

void test_default_verbosity_allows_ggml_info_summaries() {
    const std::filesystem::path log_path = make_temp_log_path("default");
    std::error_code ec;
    std::filesystem::remove(log_path, ec);

    common_params params;
    server_android::init_default_params(params);
    CHECK(params.verbosity == LOG_LEVEL_TRACE);
    CHECK(params.hostname == "127.0.0.1");
    CHECK(params.n_ctx == 4096);

    server_android::init_logging(params);
    CHECK(parse_argv(
        {"llama-server", "-m", "dummy.gguf", "--no-log-prefix", "--no-log-timestamps", "--log-file", log_path.string()},
        params));
    // GGML_LOG_LEVEL_INFO maps to LOG_LEVEL_TRACE (4) inside common_log_default_callback.
    CHECK(common_log_get_verbosity_thold() == LOG_LEVEL_TRACE);
    CHECK(common_log_get_verbosity_thold() < LOG_LEVEL_DEBUG);

    common_log_default_callback(GGML_LOG_LEVEL_INFO, "[hexagon-cfg] probe-visible\n", nullptr);
    common_log_default_callback(GGML_LOG_LEVEL_INFO, "[kv-cfg] probe-visible\n", nullptr);
    common_log_default_callback(GGML_LOG_LEVEL_DEBUG, "[hexagon-cfg] probe-debug-hidden\n", nullptr);
    common_log_flush(common_log_main());
    common_log_set_file(common_log_main(), nullptr);

    const std::string log_text = read_file_text(log_path);
    std::filesystem::remove(log_path, ec);

    CHECK(log_text.find("[hexagon-cfg] probe-visible") != std::string::npos);
    CHECK(log_text.find("[kv-cfg] probe-visible") != std::string::npos);
    CHECK(log_text.find("[hexagon-cfg] probe-debug-hidden") == std::string::npos);

    const auto res = server_android::validate_and_normalize_params(params);
    CHECK(res.ok);
    CHECK(res.error.empty());
    CHECK(res.warning.empty());
}

void test_explicit_verbosity_flags_override_default() {
    const std::filesystem::path log_path = make_temp_log_path("lv3");
    std::error_code ec;
    std::filesystem::remove(log_path, ec);

    common_params quiet;
    server_android::init_default_params(quiet);
    server_android::init_logging(quiet);
    CHECK(parse_argv(
        {"llama-server", "-m", "dummy.gguf", "-lv", "3", "--log-file", log_path.string()},
        quiet));
    CHECK(quiet.verbosity == LOG_LEVEL_INFO);
    CHECK(common_log_get_verbosity_thold() == LOG_LEVEL_INFO);

    common_log_default_callback(GGML_LOG_LEVEL_INFO, "[hexagon-cfg] probe-lv3-hidden\n", nullptr);
    common_log_default_callback(GGML_LOG_LEVEL_WARN, "[hexagon-cfg] probe-warn-visible\n", nullptr);
    common_log_flush(common_log_main());
    common_log_set_file(common_log_main(), nullptr);

    const std::string log_text = read_file_text(log_path);
    std::filesystem::remove(log_path, ec);

    CHECK(log_text.find("[hexagon-cfg] probe-lv3-hidden") == std::string::npos);
    CHECK(log_text.find("[hexagon-cfg] probe-warn-visible") != std::string::npos);

    common_params verbose;
    server_android::init_default_params(verbose);
    server_android::init_logging(verbose);
    CHECK(parse_argv({"llama-server", "-m", "dummy.gguf", "-v"}, verbose));
    CHECK(common_log_get_verbosity_thold() >= LOG_LEVEL_DEBUG);
}

void test_loopback_and_explicit_non_loopback_host() {
    CHECK(server_android::is_loopback_host("127.0.0.1"));
    CHECK(server_android::is_loopback_host("localhost"));
    CHECK(server_android::is_loopback_host("::1"));
    CHECK(server_android::is_loopback_host("[::1]"));
    CHECK(server_android::is_loopback_host("/data/local/tmp/llama.sock"));

    CHECK(!server_android::is_loopback_host("0.0.0.0"));
    CHECK(!server_android::is_loopback_host("::"));
    CHECK(!server_android::is_loopback_host("203.0.113.10"));
    CHECK(!server_android::is_loopback_host("127.example.invalid"));

    // Explicit --host 0.0.0.0 is allowed with a clear non-loopback warning.
    common_params lan;
    server_android::init_default_params(lan);
    common_init();
    CHECK(parse_argv({"llama-server", "-m", "dummy.gguf", "--host", "0.0.0.0"}, lan));
    CHECK(lan.hostname == "0.0.0.0");
    const auto lan_res = server_android::validate_and_normalize_params(lan);
    CHECK(lan_res.ok);
    CHECK(lan_res.error.empty());
    CHECK(lan_res.warning.find("0.0.0.0") != std::string::npos);
    CHECK(lan_res.warning.find("non-loopback") != std::string::npos);

    // Empty host normalizes back to safe 127.0.0.1 loopback without warning.
    common_params empty_host;
    server_android::init_default_params(empty_host);
    empty_host.model.path = "dummy.gguf";
    empty_host.hostname.clear();
    const auto empty_res = server_android::validate_and_normalize_params(empty_host);
    CHECK(empty_res.ok);
    CHECK(empty_host.hostname == "127.0.0.1");
    CHECK(empty_res.warning.empty());
}

void test_validation_rejects_missing_model_and_bad_ctx() {
    common_params no_model;
    server_android::init_default_params(no_model);
    const auto res_no_model = server_android::validate_and_normalize_params(no_model);
    CHECK(!res_no_model.ok);
    CHECK(res_no_model.error.find("--model") != std::string::npos);

    common_params too_large = no_model;
    too_large.model.path = "dummy.gguf";
    too_large.n_ctx = server_android::k_max_context_size + 1;
    const auto res_ctx = server_android::validate_and_normalize_params(too_large);
    CHECK(!res_ctx.ok);
    CHECK(res_ctx.error.find("--ctx-size") != std::string::npos);
}

} // namespace

int main() {
    test_pre_parse_backend_registration_info_emitted();
    test_default_verbosity_allows_ggml_info_summaries();
    test_explicit_verbosity_flags_override_default();
    test_loopback_and_explicit_non_loopback_host();
    test_validation_rejects_missing_model_and_bad_ctx();
    common_log_flush(common_log_main());

    std::printf("test-server-android-config: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
