#include "arg.h"
#include "common.h"
#include "download.h"

#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

int main(void) {
    common_params params;

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    // negated arg
    argv = {"binary_name", "--no-mmap"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));


    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_MMAP", "0", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.use_mmap == false);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);

    printf("test-arg-parser: test paged KV CLI flags and env vars\n\n");
    unsetenv("LLAMA_KV_PAGED");
    unsetenv("LLAMA_KV_PAGED_BLOCK_SIZE");
    unsetenv("LLAMA_KV_PAGED_INIT_PAGES");
    {
        common_params p_kv;
        argv = {"binary_name", "--kv-paged", "--kv-page-size", "512", "--kv-paged-init-pages", "2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_kv, LLAMA_EXAMPLE_SERVER));
        assert(p_kv.kv_paged == true);
        assert(p_kv.kv_page_size == 512u);
        assert(p_kv.kv_paged_init_pages == 2u);
        auto cparams = common_context_params_to_llama(p_kv);
        assert(cparams.kv_paged == true);
        assert(cparams.kv_page_size == 512u);
        assert(cparams.kv_paged_init_pages == 2u);
    }
    {
        common_params p_kv;
        setenv("LLAMA_KV_PAGED", "1", true);
        setenv("LLAMA_KV_PAGED_BLOCK_SIZE", "256", true);
        setenv("LLAMA_KV_PAGED_INIT_PAGES", "3", true);
        argv = {"binary_name"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_kv, LLAMA_EXAMPLE_SERVER));
        assert(p_kv.kv_paged == true);
        assert(p_kv.kv_page_size == 256u);
        assert(p_kv.kv_paged_init_pages == 3u);

        common_params p_kv_off;
        argv = {"binary_name", "--no-kv-paged"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_kv_off, LLAMA_EXAMPLE_SERVER));
        assert(p_kv_off.kv_paged == false);

        unsetenv("LLAMA_KV_PAGED");
        unsetenv("LLAMA_KV_PAGED_BLOCK_SIZE");
        unsetenv("LLAMA_KV_PAGED_INIT_PAGES");
    }
    {
        common_params p_kv_bad;
        argv = {"binary_name", "--kv-page-size", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_kv_bad, LLAMA_EXAMPLE_SERVER));
        argv = {"binary_name", "--kv-paged-init-pages", "-2"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_kv_bad, LLAMA_EXAMPLE_SERVER));
    }

    printf("test-arg-parser: test modular domain registration order and cross-domain parity\n\n");
    {
        // Clean env vars set earlier in this test before verifying defaults & cross-domain parsing.
        unsetenv("LLAMA_ARG_MODEL");
        unsetenv("LLAMA_ARG_THREADS");
        unsetenv("LLAMA_ARG_MMAP");
        unsetenv("LLAMA_ARG_NO_PERF");

        common_params p_srv;
        auto ctx_srv = common_params_parser_init(p_srv, LLAMA_EXAMPLE_SERVER);
        auto find_opt_idx = [&](const std::string & flag) -> size_t {
            for (size_t i = 0; i < ctx_srv.options.size(); ++i) {
                for (const auto & a : ctx_srv.options[i].get_args()) {
                    if (a == flag) {
                        return i;
                    }
                }
            }
            return ctx_srv.options.size();
        };
        const size_t idx_ctx     = find_opt_idx("--ctx-size");
        const size_t idx_temp    = find_opt_idx("--temp");
        const size_t idx_rope    = find_opt_idx("--rope-scaling");
        const size_t idx_moe     = find_opt_idx("--moe-experts");
        const size_t idx_host    = find_opt_idx("--host");
        const size_t idx_spec    = find_opt_idx("--spec-type");
        const size_t idx_preset  = find_opt_idx("--spec-default");
        assert(idx_ctx    < ctx_srv.options.size());
        assert(idx_temp   < ctx_srv.options.size());
        assert(idx_rope   < ctx_srv.options.size());
        assert(idx_moe    < ctx_srv.options.size());
        assert(idx_host   < ctx_srv.options.size());
        assert(idx_spec   < ctx_srv.options.size());
        assert(idx_preset < ctx_srv.options.size());
        // Preserve exact upstream registration order across all split registrars.
        assert(idx_ctx < idx_temp && idx_temp < idx_rope && idx_rope < idx_moe &&
               idx_moe < idx_host && idx_host < idx_spec && idx_spec < idx_preset);

        // Parse flags spanning every split domain in a single CLI invocation.
        common_params p_all;
        argv = {
            "binary_name",
            "--temp", "0.45",
            "--moe-experts", "/tmp/moe-experts",
            "--moe-slot-bank", "48",
            "--host", "127.0.0.1",
            "--port", "8081",
            "--reasoning", "off",
            "--spec-draft-n-max", "6",
            "--spec-default",
        };
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_all, LLAMA_EXAMPLE_SERVER));
        assert(p_all.sampling.temp > 0.44f && p_all.sampling.temp < 0.46f);
        assert(p_all.moe_experts == "/tmp/moe-experts");
        assert(p_all.moe_slot_bank == 48);
        assert(p_all.hostname == "127.0.0.1");
        assert(p_all.port == 8081);
        assert(p_all.enable_reasoning == 0);
        assert(p_all.speculative.draft.n_max == 6);
        assert(!p_all.speculative.types.empty());

        // Verify preset-only options are registered by arg-presets.cpp.
        std::vector<common_arg> preset_only;
        common_params_add_preset_options(preset_only);
        assert(preset_only.size() == 2);
        assert(preset_only[0].is_preset_only && preset_only[1].is_preset_only);
    }

    printf("test-arg-parser: test common.cpp env convergence (cache dir, model endpoint, tty colors)\n\n");
    {
        auto save_env = [](const char * name) -> std::pair<bool, std::string> {
            const char * v = common_runtime_config::raw_env(name);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        auto restore_env = [](const char * name, const std::pair<bool, std::string> & saved) {
            if (saved.first) {
                setenv(name, saved.second.c_str(), 1);
            } else {
                unsetenv(name);
            }
        };

        const auto prev_llama_cache = save_env("LLAMA_CACHE");
        const auto prev_xdg_cache   = save_env("XDG_CACHE_HOME");
        const auto prev_home        = save_env("HOME");
        const auto prev_model_ep    = save_env("MODEL_ENDPOINT");
        const auto prev_hf_ep       = save_env("HF_ENDPOINT");
        const auto prev_no_color    = save_env("NO_COLOR");
        const auto prev_term        = save_env("TERM");

        setenv("LLAMA_CACHE", "/tmp/test-llama-cache", 1);
        assert(fs_get_cache_directory() == "/tmp/test-llama-cache/");

#if defined(__linux__) || defined(__FreeBSD__) || defined(_AIX) || \
        defined(__OpenBSD__) || defined(__NetBSD__)
        unsetenv("LLAMA_CACHE");
        setenv("XDG_CACHE_HOME", "/tmp/test-xdg", 1);
        assert(fs_get_cache_directory() == "/tmp/test-xdg/llama.cpp/");

        unsetenv("XDG_CACHE_HOME");
        setenv("HOME", "/tmp/test-home", 1);
        assert(fs_get_cache_directory() == "/tmp/test-home/.cache/llama.cpp/");
#endif

        unsetenv("MODEL_ENDPOINT");
        unsetenv("HF_ENDPOINT");
        assert(common_get_model_endpoint() == "https://huggingface.co/");
        setenv("HF_ENDPOINT", "https://hf-mirror.com", 1);
        assert(common_get_model_endpoint() == "https://hf-mirror.com/");
        setenv("MODEL_ENDPOINT", "https://custom.example.org/", 1);
        assert(common_get_model_endpoint() == "https://custom.example.org/");

        setenv("NO_COLOR", "1", 1);
        assert(tty_can_use_colors() == false);
        unsetenv("NO_COLOR");
        setenv("TERM", "dumb", 1);
        assert(tty_can_use_colors() == false);

        restore_env("LLAMA_CACHE", prev_llama_cache);
        restore_env("XDG_CACHE_HOME", prev_xdg_cache);
        restore_env("HOME", prev_home);
        restore_env("MODEL_ENDPOINT", prev_model_ep);
        restore_env("HF_ENDPOINT", prev_hf_ep);
        restore_env("NO_COLOR", prev_no_color);
        restore_env("TERM", prev_term);
    }
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}
