// Focused host C++ test for:
//   1. CLI flags (--kv-paged / --no-kv-paged, --kv-page-size, --kv-paged-init-pages)
//      and env vars (LLAMA_KV_PAGED, LLAMA_KV_PAGED_BLOCK_SIZE, LLAMA_KV_PAGED_INIT_PAGES),
//      plus forwarding through common_context_params_to_llama().
//   2. Real multi-slot server_context paged KV allocation, growth across page boundaries,
//      prompt-cache preservation across idle turns, and automatic llama_memory_trim()
//      reclamation on slot erase & all-slots-idle.

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "server-context.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#undef NDEBUG
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static size_t get_kv_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [buft, data] : llama_get_memory_breakdown(ctx)) {
        (void) buft;
        total += data.context;
    }
    return total;
}

static void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen((uint32_t) (hasher(tensor->name) + *(const size_t *) userdata));
    std::normal_distribution<float> dis(0.0f, 0.05f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[(size_t) i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

static bool silent_progress(float, void *) {
    return true;
}

static std::string write_synthetic_gguf(uint32_t n_ctx_train) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  (uint32_t) 64);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            (uint32_t) 64);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 (uint32_t) 2);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         (uint32_t) 128);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        (uint32_t) 4);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     (uint32_t) 2);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID,            (uint32_t) 1);
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID,            (uint32_t) 2);
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID,            (uint32_t) 0);

    std::vector<std::string> tok_strs(64);
    std::vector<const char *> tok_ptrs(64);
    std::vector<float> tok_scores(64, 0.0f);
    std::vector<int32_t> tok_types(64, 1); // LLAMA_TOKEN_TYPE_NORMAL
    tok_strs[0] = "<unk>"; tok_types[0] = 2; // UNKNOWN
    tok_strs[1] = "<s>";   tok_types[1] = 3; // CONTROL
    tok_strs[2] = "</s>";  tok_types[2] = 3; // CONTROL
    for (size_t i = 3; i < 64; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
    }
    for (size_t i = 0; i < 64; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(dev);
            break;
        }
    }
    devs.push_back(nullptr);
    mparams.devices = devs.data();

    size_t seed = 42;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mparams));
    assert(model != nullptr);

    std::string path = "/tmp/test-server-paged-kv-";
#ifndef _WIN32
    path += std::to_string((long long) getpid());
#else
    path += "win";
#endif
    path += ".gguf";
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

static std::vector<char *> to_argv(std::vector<std::string> & args) {
    std::vector<char *> out;
    out.reserve(args.size());
    for (auto & s : args) {
        out.push_back(s.data());
    }
    return out;
}

static void test_cli_flags_and_env() {
    printf("[Test 1] Testing --kv-paged / --kv-page-size / --kv-paged-init-pages CLI & env vars...\n");

#ifndef _WIN32
    unsetenv("LLAMA_KV_PAGED");
    unsetenv("LLAMA_KV_PAGED_BLOCK_SIZE");
    unsetenv("LLAMA_KV_PAGED_INIT_PAGES");
#endif

    // Default off
    {
        common_params p;
        std::vector<std::string> argv = {"llama-server"};
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
        assert(p.kv_paged == false);
        assert(p.kv_page_size == 0u);
        assert(p.kv_paged_init_pages == 0u);
        auto cp = common_context_params_to_llama(p);
        assert(cp.kv_paged == false);
        assert(cp.kv_page_size == 0u);
        assert(cp.kv_paged_init_pages == 0u);
    }

    // Explicit CLI flags
    {
        common_params p;
        std::vector<std::string> argv = {
            "llama-server", "--kv-paged", "--kv-page-size", "512", "--kv-paged-init-pages", "2"
        };
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
        assert(p.kv_paged == true);
        assert(p.kv_page_size == 512u);
        assert(p.kv_paged_init_pages == 2u);
        auto cp = common_context_params_to_llama(p);
        assert(cp.kv_paged == true);
        assert(cp.kv_page_size == 512u);
        assert(cp.kv_paged_init_pages == 2u);
    }

    // Also accepted by llama-cli
    {
        common_params p;
        std::vector<std::string> argv = {"llama-cli", "-m", "dummy.gguf", "--kv-paged", "--kv-page-size", "256"};
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_CLI));
        assert(p.kv_paged == true);
        assert(p.kv_page_size == 256u);
    }

    // Invalid negative values rejected
    {
        common_params p;
        std::vector<std::string> argv1 = {"llama-server", "--kv-page-size", "-1"};
        assert(!common_params_parse((int) argv1.size(), to_argv(argv1).data(), p, LLAMA_EXAMPLE_SERVER));
        std::vector<std::string> argv2 = {"llama-server", "--kv-paged-init-pages", "-5"};
        assert(!common_params_parse((int) argv2.size(), to_argv(argv2).data(), p, LLAMA_EXAMPLE_SERVER));
    }

#ifndef _WIN32
    // Env vars + CLI override
    {
        setenv("LLAMA_KV_PAGED", "1", 1);
        setenv("LLAMA_KV_PAGED_BLOCK_SIZE", "512", 1);
        setenv("LLAMA_KV_PAGED_INIT_PAGES", "3", 1);

        common_params p_env;
        std::vector<std::string> argv = {"llama-server"};
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p_env, LLAMA_EXAMPLE_SERVER));
        assert(p_env.kv_paged == true);
        assert(p_env.kv_page_size == 512u);
        assert(p_env.kv_paged_init_pages == 3u);

        common_params p_override;
        std::vector<std::string> argv_off = {"llama-server", "--no-kv-paged"};
        assert(common_params_parse((int) argv_off.size(), to_argv(argv_off).data(), p_override, LLAMA_EXAMPLE_SERVER));
        assert(p_override.kv_paged == false);

        unsetenv("LLAMA_KV_PAGED");
        unsetenv("LLAMA_KV_PAGED_BLOCK_SIZE");
        unsetenv("LLAMA_KV_PAGED_INIT_PAGES");
    }
#endif

    printf("  PASS: CLI flags and env vars parsed & forwarded cleanly\n");
}

struct completion_outcome {
    llama_tokens tokens;
    int32_t n_prompt_tokens_cache = 0;
    int32_t n_decoded = 0;
};

static completion_outcome run_completion_ex(server_context & ctx_server, int id_slot, const std::vector<llama_token> & prompt_tokens, int n_predict) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id                   = rd.get_new_id();
    task.id_slot              = id_slot;
    task.params.n_predict     = n_predict;
    task.params.cache_prompt  = true;
    task.params.stream        = false;
    task.params.sampling.temp = 0.0f;
    task.tokens.insert(prompt_tokens);

    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    assert(res != nullptr);
    assert(!res->is_error());
    auto * cmpl = dynamic_cast<server_task_result_cmpl_final *>(res.get());
    assert(cmpl != nullptr);
    assert(cmpl->n_decoded > 0);
    return { cmpl->tokens, cmpl->n_prompt_tokens_cache, cmpl->n_decoded };
}

static void run_completion(server_context & ctx_server, int id_slot, const std::vector<llama_token> & prompt_tokens, int n_predict) {
    (void) run_completion_ex(ctx_server, id_slot, prompt_tokens, n_predict);
}

static size_t run_slot_erase(server_context & ctx_server, int id_slot) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
    task.id                  = rd.get_new_id();
    task.slot_action.id_slot = id_slot;

    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    assert(res != nullptr);
    assert(!res->is_error());
    auto * erased = dynamic_cast<server_task_result_slot_erase *>(res.get());
    assert(erased != nullptr);
    return erased->n_erased;
}

static void sync_server_idle(server_context & ctx_server) {
    // Round-trip a METRICS task through the worker loop so any pending slot release
    // and idle update_slots() (including maybe_trim_kv_memory()) has finished before
    // the main thread inspects llama_context state.
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_METRICS);
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    assert(res != nullptr);
    assert(!res->is_error());
    auto * metrics = dynamic_cast<server_task_result_metrics *>(res.get());
    assert(metrics != nullptr);
    assert(metrics->n_processing_slots == 0);
}

static void test_server_context_paged_kv_and_auto_trim() {
    printf("[Test 2] Testing multi-slot server_context paged KV growth, prompt-cache preservation, and idle/erase auto-trim...\n");

    const std::string gguf_path = write_synthetic_gguf(2048);

    struct FileCleanup {
        std::string path;
        ~FileCleanup() {
            if (!path.empty()) {
                std::remove(path.c_str());
            }
        }
    } cleanup{gguf_path};

    // Baseline non-paged full 2048-token KV size for comparison
    size_t full_kv_bytes = 0;
    {
        common_params p_full;
        std::vector<std::string> argv = {
            "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "2",
            "--kv-unified", "--no-warmup", "-ngl", "0", "-t", "2", "--no-kv-paged"
        };
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p_full, LLAMA_EXAMPLE_SERVER));
        p_full.fit_params = false;
        server_context s_full;
        assert(s_full.load_model(p_full));
        full_kv_bytes = get_kv_bytes(s_full.get_llama_context());
        assert(full_kv_bytes > 0);
    }

    // Paged KV server: page_size=256, init_pages=1, n_ctx=2048, 2 unified slots
    common_params p;
    std::vector<std::string> argv = {
        "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "2",
        "--kv-unified", "--no-cache-idle-slots", "--no-warmup", "-ngl", "0", "-t", "2",
        "--kv-paged", "--kv-page-size", "256", "--kv-paged-init-pages", "1"
    };
    assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
    p.fit_params = false;

    server_context ctx_server;
    assert(ctx_server.load_model(p));

    llama_context * lctx = ctx_server.get_llama_context();
    assert(lctx != nullptr);
    const size_t kv_init = get_kv_bytes(lctx);
    printf("  init KV: %zu bytes vs full non-paged: %zu bytes\n", kv_init, full_kv_bytes);
    assert(kv_init > 0);
    assert(kv_init * 4 <= full_kv_bytes); // 1 page (256) vs 8 pages (2048)

    std::thread worker([&]() {
        ctx_server.start_loop();
    });

    auto stop_worker = [&]() {
        ctx_server.terminate();
        if (worker.joinable()) {
            worker.join();
        }
    };

    try {
        std::vector<llama_token> prompt0(520);
        std::vector<llama_token> prompt1(520);
        for (size_t i = 0; i < prompt0.size(); ++i) {
            prompt0[i] = (llama_token) (3 + (i % 60));
            prompt1[i] = (llama_token) (3 + ((i * 7 + 3) % 60));
        }

        // Turn 1: slot 0 grows KV on demand; prompt cache preserved after idle
        run_completion(ctx_server, 0, prompt0, 4);
        sync_server_idle(ctx_server);
        const size_t kv_after_slot0 = get_kv_bytes(lctx);
        const llama_pos s0_pos = llama_memory_seq_pos_max(llama_get_memory(lctx), 0);
        printf("  after slot 0: KV=%zu bytes, slot0 pos_max=%d\n", kv_after_slot0, (int) s0_pos);
        assert(kv_after_slot0 > kv_init);
        assert(s0_pos >= 520);

        // Turn 2: slot 1 grows KV further
        run_completion(ctx_server, 1, prompt1, 4);
        sync_server_idle(ctx_server);
        const size_t kv_peak = get_kv_bytes(lctx);
        const llama_pos s1_pos = llama_memory_seq_pos_max(llama_get_memory(lctx), 1);
        printf("  after slot 1 (peak): KV=%zu bytes, slot1 pos_max=%d\n", kv_peak, (int) s1_pos);
        assert(kv_peak > kv_after_slot0);
        assert(s1_pos >= 520);

        // Erase slot 0 -> server auto-trims interior free pages while preserving slot 1's cached prefix!
        const size_t n_erased0 = run_slot_erase(ctx_server, 0);
        sync_server_idle(ctx_server);
        const size_t kv_after_erase0 = get_kv_bytes(lctx);
        const llama_pos s0_after = llama_memory_seq_pos_max(llama_get_memory(lctx), 0);
        const llama_pos s1_after = llama_memory_seq_pos_max(llama_get_memory(lctx), 1);
        printf("  after erase slot 0 (n_erased=%zu): KV=%zu bytes, slot0 pos=%d, slot1 pos=%d\n",
               n_erased0, kv_after_erase0, (int) s0_after, (int) s1_after);
        assert(n_erased0 >= 520);
        assert(s0_after < 0);
        assert(s1_after >= 520); // slot 1 cached prefix MUST remain intact!
        assert(kv_after_erase0 < kv_peak); // freed pages compacted and reclaimed!

        // Erase slot 1 -> all slots empty -> server auto-trims all the way back to init_pages (1 page)
        const size_t n_erased1 = run_slot_erase(ctx_server, 1);
        sync_server_idle(ctx_server);
        const size_t kv_after_erase1 = get_kv_bytes(lctx);
        printf("  after erase slot 1 (n_erased=%zu): KV=%zu bytes (init=%zu)\n",
               n_erased1, kv_after_erase1, kv_init);
        assert(n_erased1 >= 520);
        assert(kv_after_erase1 == kv_init);

        // Follow-up completion on slot 0 works cleanly after full trim
        std::vector<llama_token> short_prompt = {3, 4, 5, 6, 7, 8, 9, 10};
        run_completion(ctx_server, 0, short_prompt, 4);
        sync_server_idle(ctx_server);
        assert(llama_memory_seq_pos_max(llama_get_memory(lctx), 0) >= 8);
    } catch (...) {
        stop_worker();
        throw;
    }

    stop_worker();
    printf("  PASS: server_context paged KV grew on demand, preserved live slot cache, and auto-trimmed on erase/idle\n");

#ifndef _WIN32
    printf("[Test 3] Testing runtime CLI precedence over LLAMA_KV_PAGED* env vars on real context creation...\n");
    {
        // Case A: LLAMA_KV_PAGED=1 + CLI --no-kv-paged must allocate full non-paged KV
        setenv("LLAMA_KV_PAGED", "1", 1);
        setenv("LLAMA_KV_PAGED_BLOCK_SIZE", "256", 1);
        setenv("LLAMA_KV_PAGED_INIT_PAGES", "1", 1);
        common_params p_off;
        std::vector<std::string> argv_off = {
            "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "2",
            "--kv-unified", "--no-warmup", "-ngl", "0", "-t", "2", "--no-kv-paged"
        };
        assert(common_params_parse((int) argv_off.size(), to_argv(argv_off).data(), p_off, LLAMA_EXAMPLE_SERVER));
        assert(p_off.kv_paged == false && p_off.kv_paged_explicit == true);
        p_off.fit_params = false;
        server_context s_off;
        assert(s_off.load_model(p_off));
        const size_t kv_off = get_kv_bytes(s_off.get_llama_context());
        printf("  LLAMA_KV_PAGED=1 + --no-kv-paged -> KV=%zu bytes (expected full=%zu)\n", kv_off, full_kv_bytes);
        assert(kv_off == full_kv_bytes);

        // Case B: LLAMA_KV_PAGED=0 + CLI --kv-paged must allocate 1-page paged KV
        setenv("LLAMA_KV_PAGED", "0", 1);
        common_params p_on;
        std::vector<std::string> argv_on = {
            "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "2",
            "--kv-unified", "--no-warmup", "-ngl", "0", "-t", "2",
            "--kv-paged", "--kv-page-size", "256", "--kv-paged-init-pages", "1"
        };
        assert(common_params_parse((int) argv_on.size(), to_argv(argv_on).data(), p_on, LLAMA_EXAMPLE_SERVER));
        assert(p_on.kv_paged == true && p_on.kv_paged_explicit == true);
        p_on.fit_params = false;
        server_context s_on;
        assert(s_on.load_model(p_on));
        const size_t kv_on = get_kv_bytes(s_on.get_llama_context());
        printf("  LLAMA_KV_PAGED=0 + --kv-paged -> KV=%zu bytes (expected 1-page=%zu)\n", kv_on, kv_init);
        assert(kv_on == kv_init);

        // Case C: LLAMA_KV_PAGED=1 + env BLOCK_SIZE=512/INIT_PAGES=3 + CLI --kv-page-size 256 --kv-paged-init-pages 1
        setenv("LLAMA_KV_PAGED", "1", 1);
        setenv("LLAMA_KV_PAGED_BLOCK_SIZE", "512", 1);
        setenv("LLAMA_KV_PAGED_INIT_PAGES", "3", 1);
        common_params p_geom;
        std::vector<std::string> argv_geom = {
            "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "2",
            "--kv-unified", "--no-warmup", "-ngl", "0", "-t", "2",
            "--kv-page-size", "256", "--kv-paged-init-pages", "1"
        };
        assert(common_params_parse((int) argv_geom.size(), to_argv(argv_geom).data(), p_geom, LLAMA_EXAMPLE_SERVER));
        p_geom.fit_params = false;
        server_context s_geom;
        assert(s_geom.load_model(p_geom));
        const size_t kv_geom = get_kv_bytes(s_geom.get_llama_context());
        printf("  env 512x3 + CLI 256x1 -> KV=%zu bytes (expected 256x1=%zu)\n", kv_geom, kv_init);
        assert(kv_geom == kv_init);

        unsetenv("LLAMA_KV_PAGED");
        unsetenv("LLAMA_KV_PAGED_BLOCK_SIZE");
        unsetenv("LLAMA_KV_PAGED_INIT_PAGES");
    }
    printf("  PASS: CLI --kv-paged / --no-kv-paged / geometry flags take runtime precedence over LLAMA_KV_PAGED* env vars\n");
#endif
}

#ifndef _WIN32
static std::string find_idle_offload_file(const std::string & dir) {
    DIR * d = ::opendir(dir.c_str());
    if (!d) return "";
    std::string found;
    while (struct dirent * ent = ::readdir(d)) {
        if (std::strncmp(ent->d_name, "llama_kv_idle_", 14) == 0) {
            found = dir + "/" + ent->d_name;
            break;
        }
    }
    ::closedir(d);
    return found;
}

static int count_idle_offload_files(const std::string & dir) {
    DIR * d = ::opendir(dir.c_str());
    if (!d) return 0;
    int n = 0;
    while (struct dirent * ent = ::readdir(d)) {
        if (std::strncmp(ent->d_name, "llama_kv_idle_", 14) == 0) {
            ++n;
        }
    }
    ::closedir(d);
    return n;
}

static void test_server_context_idle_evict_resume_and_recovery() {
    printf("[Test 4] Testing server_context IDLE_EVICT multi-turn auto-restore, failure degradation, and slot erase...\n");

    const std::string gguf_path = write_synthetic_gguf(2048);
    const std::string offload_dir = "/tmp/test-server-idle-evict-" + std::to_string((long long) getpid());
    ::mkdir(offload_dir.c_str(), 0700);

    struct Cleanup {
        std::string gguf;
        std::string dir;
        ~Cleanup() {
            if (!gguf.empty()) std::remove(gguf.c_str());
            if (!dir.empty()) {
                DIR * d = ::opendir(dir.c_str());
                if (d) {
                    while (struct dirent * ent = ::readdir(d)) {
                        if (ent->d_name[0] != '.') {
                            std::remove((dir + "/" + ent->d_name).c_str());
                        }
                    }
                    ::closedir(d);
                }
                ::rmdir(dir.c_str());
            }
        }
    } cleanup{gguf_path, offload_dir};

    // Build deterministic multi-turn prompts for slot 0 and slot 1
    std::vector<llama_token> s0_turn1(120);
    std::vector<llama_token> s1_turn1(100);
    for (size_t i = 0; i < s0_turn1.size(); ++i) s0_turn1[i] = (llama_token) (3 + ((i * 5 + 1) % 60));
    for (size_t i = 0; i < s1_turn1.size(); ++i) s1_turn1[i] = (llama_token) (3 + ((i * 11 + 7) % 60));

    std::vector<llama_token> s0_turn2 = s0_turn1;
    for (size_t i = 0; i < 24; ++i) s0_turn2.push_back((llama_token) (3 + ((i * 13 + 2) % 60)));
    std::vector<llama_token> s1_turn2 = s1_turn1;
    for (size_t i = 0; i < 20; ++i) s1_turn2.push_back((llama_token) (3 + ((i * 17 + 4) % 60)));

    // Reference baseline server (never idle-evicted)
    completion_outcome ref_s0_t2;
    completion_outcome ref_s1_t2;
    {
        common_params p;
        std::vector<std::string> argv = {
            "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "2",
            "--kv-unified", "--no-cache-idle-slots", "--no-warmup", "-ngl", "0", "-t", "1",
            "--kv-paged", "--kv-page-size", "256", "--kv-paged-init-pages", "1"
        };
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
        p.fit_params = false;
        server_context s_ref;
        assert(s_ref.load_model(p));
        std::thread w([&]() { s_ref.start_loop(); });
        try {
            (void) run_completion_ex(s_ref, 0, s0_turn1, 4);
            (void) run_completion_ex(s_ref, 1, s1_turn1, 4);
            sync_server_idle(s_ref);
            ref_s0_t2 = run_completion_ex(s_ref, 0, s0_turn2, 6);
            ref_s1_t2 = run_completion_ex(s_ref, 1, s1_turn2, 6);
        } catch (...) {
            s_ref.terminate();
            if (w.joinable()) w.join();
            throw;
        }
        s_ref.terminate();
        if (w.joinable()) w.join();
        assert(ref_s0_t2.n_prompt_tokens_cache == (int32_t) s0_turn1.size());
        assert(ref_s1_t2.n_prompt_tokens_cache == (int32_t) s1_turn1.size());
    }

    // Subject server: exercise normal IDLE_EVICT auto-restore, deleted/corrupted file recovery, and slot erase
    common_params p;
    std::vector<std::string> argv = {
        "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "2",
        "--kv-unified", "--no-cache-idle-slots", "--no-warmup", "-ngl", "0", "-t", "1",
        "--kv-paged", "--kv-page-size", "256", "--kv-paged-init-pages", "1"
    };
    assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
    p.fit_params = false;

    server_context ctx_server;
    assert(ctx_server.load_model(p));
    llama_context * lctx = ctx_server.get_llama_context();
    assert(lctx != nullptr);
    llama_context_set_kv_offload_dir(lctx, offload_dir.c_str());

    std::thread worker([&]() { ctx_server.start_loop(); });
    auto stop_worker = [&]() {
        ctx_server.terminate();
        if (worker.joinable()) worker.join();
    };

    try {
        // --- Case 4A: Normal multi-turn resume after IDLE_EVICT (pos_min == -1 abort regression) ---
        (void) run_completion_ex(ctx_server, 0, s0_turn1, 4);
        (void) run_completion_ex(ctx_server, 1, s1_turn1, 4);
        sync_server_idle(ctx_server);

        const size_t freed_a = ctx_server.kv_flash_offload(/*idle_full_evict=*/true);
        assert(freed_a > 0);
        assert(llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(llama_memory_seq_pos_min(llama_get_memory(lctx), 0) == -1);
        assert(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT);

        // Turn 2 on slot 0: update_slots() must auto-restore instead of aborting on pos_min == -1!
        const auto got_s0_t2 = run_completion_ex(ctx_server, 0, s0_turn2, 6);
        sync_server_idle(ctx_server);
        assert(!llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);
        assert(llama_memory_seq_pos_min(llama_get_memory(lctx), 0) == 0);
        assert(llama_memory_seq_pos_max(llama_get_memory(lctx), 0) >= (llama_pos) s0_turn2.size());
        assert(got_s0_t2.n_prompt_tokens_cache == (int32_t) s0_turn1.size());
        assert(got_s0_t2.tokens == ref_s0_t2.tokens);

        // Sibling slot 1 must ALSO still be intact after slot 0 triggered restore!
        const auto got_s1_t2 = run_completion_ex(ctx_server, 1, s1_turn2, 6);
        sync_server_idle(ctx_server);
        assert(got_s1_t2.n_prompt_tokens_cache == (int32_t) s1_turn1.size());
        assert(got_s1_t2.tokens == ref_s1_t2.tokens);
        printf("  PASS 4A: IDLE_EVICT multi-turn auto-restore preserved both slots & exact tokens\n");

        // --- Case 4B: Deleted backing file -> graceful cache reset & full re-prefill (0 crash) ---
        assert(ctx_server.kv_flash_offload(/*idle_full_evict=*/true) > 0);
        assert(llama_memory_is_evicted(llama_get_memory(lctx)));
        const std::string idle_file_del = find_idle_offload_file(offload_dir);
        assert(!idle_file_del.empty());
        assert(std::remove(idle_file_del.c_str()) == 0);

        const auto got_del = run_completion_ex(ctx_server, 0, s0_turn2, 6);
        sync_server_idle(ctx_server);
        assert(!llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);
        assert(got_del.n_prompt_tokens_cache == 0); // gracefully cleared & re-prefilled
        assert(got_del.tokens == ref_s0_t2.tokens);

        // Slot 1 was also cleared safely so it re-prefills cleanly without aborting
        const auto got_del_s1 = run_completion_ex(ctx_server, 1, s1_turn2, 6);
        sync_server_idle(ctx_server);
        assert(got_del_s1.n_prompt_tokens_cache == 0);
        assert(got_del_s1.tokens == ref_s1_t2.tokens);
        printf("  PASS 4B: Missing IDLE_EVICT backing file degraded gracefully to clean re-prefill\n");

        // --- Case 4C: Truncated/corrupted backing file -> graceful reset & full re-prefill ---
        assert(ctx_server.kv_flash_offload(/*idle_full_evict=*/true) > 0);
        const std::string idle_file_corrupt = find_idle_offload_file(offload_dir);
        assert(!idle_file_corrupt.empty());
        struct stat st_c{};
        assert(::stat(idle_file_corrupt.c_str(), &st_c) == 0 && st_c.st_size > 256);
        assert(::truncate(idle_file_corrupt.c_str(), st_c.st_size / 2) == 0);

        const auto got_corrupt = run_completion_ex(ctx_server, 0, s0_turn2, 6);
        sync_server_idle(ctx_server);
        assert(!llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);
        assert(got_corrupt.n_prompt_tokens_cache == 0);
        assert(got_corrupt.tokens == ref_s0_t2.tokens);
        printf("  PASS 4C: Truncated IDLE_EVICT backing file degraded gracefully to clean re-prefill\n");

        // --- Case 4D: Multi-slot SLOT_ERASE preserves sibling; last-slot SLOT_ERASE drops snapshot lazily ---
        (void) run_completion_ex(ctx_server, 1, s1_turn1, 4);
        sync_server_idle(ctx_server);
        assert(ctx_server.kv_flash_offload(/*idle_full_evict=*/true) > 0);
        assert(llama_memory_is_evicted(llama_get_memory(lctx)));

        // Erase slot 0 while slot 1 has cache -> must restore first and keep slot 1 intact!
        assert(run_slot_erase(ctx_server, 0) >= s0_turn2.size());
        sync_server_idle(ctx_server);
        assert(!llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(llama_memory_seq_pos_min(llama_get_memory(lctx), 0) == -1);
        assert(llama_memory_seq_pos_max(llama_get_memory(lctx), 1) >= (llama_pos) s1_turn1.size());

        // Now only slot 1 has cache -> IDLE_EVICT -> erase slot 1 -> drops snapshot WITHOUT reallocating!
        assert(ctx_server.kv_flash_offload(/*idle_full_evict=*/true) > 0);
        assert(llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(run_slot_erase(ctx_server, 1) >= s1_turn1.size());
        sync_server_idle(ctx_server);
        assert(llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);
        assert(count_idle_offload_files(offload_dir) == 0);

        // Next fresh turn works cleanly after lazy erase
        const auto got_fresh = run_completion_ex(ctx_server, 0, s0_turn2, 6);
        sync_server_idle(ctx_server);
        assert(!llama_memory_is_evicted(llama_get_memory(lctx)));
        assert(got_fresh.tokens == ref_s0_t2.tokens);
        printf("  PASS 4D: Multi-slot & last-slot SLOT_ERASE under IDLE_EVICT behaved cleanly\n");
    } catch (...) {
        stop_worker();
        throw;
    }

    stop_worker();
    assert(count_idle_offload_files(offload_dir) == 0);
}
#endif

static void test_server_context_prefill_upfront_reserve() {
    printf("[Test 5] Testing server_context upfront paged-KV reserve on 14K-token prompt (1 resize, 0 copy bytes, +0 excess on 200-tok)...\n");

    const std::string gguf_path = write_synthetic_gguf(16384);

    struct FileCleanup {
        std::string path;
        ~FileCleanup() {
            if (!path.empty()) {
                std::remove(path.c_str());
            }
        }
    } cleanup{gguf_path};

    // Case 5A: Short 200-token prompt with init_pages=1 -> 0 resizes, exact 256 cells (+0 excess RAM!)
    {
        common_params p;
        std::vector<std::string> argv = {
            "llama-server", "-m", gguf_path, "-c", "16384", "-b", "256", "-ub", "256",
            "--parallel", "1", "--kv-unified", "--no-cache-idle-slots", "--no-warmup",
            "-ngl", "0", "-t", "2",
            "--kv-paged", "--kv-page-size", "256", "--kv-paged-init-pages", "1"
        };
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
        p.fit_params = false;

        server_context srv;
        assert(srv.load_model(p));
        llama_context * lctx = srv.get_llama_context();
        auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(lctx));
        assert(kv != nullptr);
        assert(kv->get_alloc_size() == 256u);

        std::thread worker([&]() { srv.start_loop(); });
        try {
            std::vector<llama_token> short_prompt(200);
            for (size_t i = 0; i < short_prompt.size(); ++i) short_prompt[i] = (llama_token) (3 + (i % 60));
            run_completion(srv, 0, short_prompt, 4);
            sync_server_idle(srv);
            printf("  200-tok prompt: alloc=%u cells, grows=%llu, copy_bytes=%llu\n",
                   kv->get_alloc_size(),
                   (unsigned long long) kv->get_stat_grow_count(),
                   (unsigned long long) kv->get_stat_resize_copy_bytes());
            assert(kv->get_alloc_size() == 256u);
            assert(kv->get_stat_grow_count() == 0u);
            assert(kv->get_stat_resize_copy_bytes() == 0u);
        } catch (...) {
            srv.terminate();
            if (worker.joinable()) worker.join();
            throw;
        }
        srv.terminate();
        if (worker.joinable()) worker.join();
    }

    // Case 5B: 14,000-token prompt with n_batch=256, page_size=256, init_pages=2 ->
    //   Must allocate 14,080 cells in 1 SINGLE resize (vs 53 linear resizes) with 0 CPU KV copy bytes!
    {
        common_params p;
        std::vector<std::string> argv = {
            "llama-server", "-m", gguf_path, "-c", "16384", "-b", "256", "-ub", "256",
            "--parallel", "1", "--kv-unified", "--no-cache-idle-slots", "--no-warmup",
            "-ngl", "0", "-t", "2",
            "--kv-paged", "--kv-page-size", "256", "--kv-paged-init-pages", "2"
        };
        assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
        p.fit_params = false;

        server_context srv;
        assert(srv.load_model(p));
        llama_context * lctx = srv.get_llama_context();
        auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(lctx));
        assert(kv != nullptr);
        assert(kv->get_alloc_size() == 512u);

        std::thread worker([&]() { srv.start_loop(); });
        try {
            std::vector<llama_token> long_prompt(14000);
            for (size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = (llama_token) (3 + ((i * 7 + 1) % 60));
            run_completion(srv, 0, long_prompt, 4);
            sync_server_idle(srv);
            printf("  14,000-tok prompt (b=256): alloc=%u cells, grows=%llu (vs 53 linear), copy_bytes=%llu\n",
                   kv->get_alloc_size(),
                   (unsigned long long) kv->get_stat_grow_count(),
                   (unsigned long long) kv->get_stat_resize_copy_bytes());
            assert(kv->get_alloc_size() == 14080u);
            assert(kv->get_stat_grow_count() == 1u);
            assert(kv->get_stat_resize_copy_bytes() == 0u);
        } catch (...) {
            srv.terminate();
            if (worker.joinable()) worker.join();
            throw;
        }
        srv.terminate();
        if (worker.joinable()) worker.join();
    }

    printf("  PASS: server_context upfront paged-KV reserve eliminated 53->1 resize storm with 0 copy bytes!\n");
}

static void test_server_context_reset_conversation() {
    printf("[Test 6] Testing server_context::reset_conversation() clears KV/checkpoints/prompt-cache, trims paged KV, and keeps model hot...\n");

    const std::string gguf_path = write_synthetic_gguf(2048);
    struct FileCleanup {
        std::string path;
        ~FileCleanup() {
            if (!path.empty()) {
                std::remove(path.c_str());
            }
        }
    } cleanup{gguf_path};

    common_params p;
    std::vector<std::string> argv = {
        "llama-server", "-m", gguf_path, "-c", "2048", "--parallel", "1",
        "--kv-unified", "--no-warmup", "-ngl", "0", "-t", "2",
        "--kv-paged", "--kv-page-size", "256", "--kv-paged-init-pages", "1",
        "--cache-ram", "32"
    };
    assert(common_params_parse((int) argv.size(), to_argv(argv).data(), p, LLAMA_EXAMPLE_SERVER));
    p.fit_params = false;
    p.n_ctx_checkpoints = 2;

    server_context srv;
    assert(srv.load_model(p));
    int mmproj_load_count = 0;
    int mmproj_unload_count = 0;
    server_deferred_mmproj_config def_mmproj{};
    def_mmproj.allow_image = true;
    def_mmproj.custom_loader = [&](llama_context *, const std::string &, bool) {
        ++mmproj_load_count;
        server_deferred_mmproj_config::custom_load_result r{};
        r.ok          = true;
        r.allow_image = true;
        return r;
    };
    def_mmproj.on_unloaded = [&]() {
        ++mmproj_unload_count;
    };
    srv.set_deferred_mmproj(std::move(def_mmproj));
    llama_context * lctx = srv.get_llama_context();
    assert(lctx != nullptr);
    const size_t kv_init = get_kv_bytes(lctx);
    assert(kv_init > 0);

    std::thread worker([&]() { srv.start_loop(); });
    auto stop_worker = [&]() {
        srv.terminate();
        if (worker.joinable()) {
            worker.join();
        }
    };

    auto trigger_ensure_mmproj = [&]() {
        auto rd = srv.get_response_reader();
        server_task t(SERVER_TASK_TYPE_ENSURE_MMPROJ);
        t.id = rd.get_new_id();
        rd.post_task(std::move(t));
        auto r = rd.next([]() { return false; });
        assert(r != nullptr && !r->is_error());
        auto * er = dynamic_cast<server_task_result_ensure_mmproj *>(r.get());
        assert(er != nullptr && er->ok);
    };

    try {
        // Conversation 1: 600-token prompt grows paged KV beyond 1 initial 256-cell page.
        std::vector<llama_token> prompt(600);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = (llama_token) (3 + ((i * 5 + 1) % 60));
        }
        const auto turn1 = run_completion_ex(srv, 0, prompt, 4);
        sync_server_idle(srv);

        const size_t kv_after_turn1 = get_kv_bytes(lctx);
        assert(kv_after_turn1 > kv_init);
        assert(llama_memory_seq_pos_max(llama_get_memory(lctx), 0) >= 599);

        // Reset conversation: clears conversation state + trims paged KV back to init size.
        const auto reset1 = srv.reset_conversation(/*reclaim_moe_low_mb=*/0, /*unload_mmproj_low_mb=*/0, /*wait_if_busy=*/true);
        assert(reset1.ok);
        assert(!reset1.skipped_busy);
        assert(!reset1.mmproj_unloaded);
        assert(reset1.erased_tokens >= prompt.size());
        assert(reset1.kv_trimmed_bytes > 0);
        assert(get_kv_bytes(lctx) == kv_init);
        assert(llama_memory_seq_pos_max(llama_get_memory(lctx), 0) < 0);

        // Second reset on already-empty server is a clean idempotent no-op.
        const auto reset2 = srv.reset_conversation(/*reclaim_moe_low_mb=*/0, /*unload_mmproj_low_mb=*/0, /*wait_if_busy=*/false);
        assert(reset2.ok);
        assert(!reset2.skipped_busy);
        assert(reset2.erased_tokens == 0);
        assert(reset2.kv_trimmed_bytes == 0);

        // Conversation 2 starts cleanly from pos 0 (zero stale KV reuse) with identical greedy output.
        const auto turn2 = run_completion_ex(srv, 0, prompt, 4);
        assert(turn2.n_prompt_tokens_cache == 0);
        assert(turn2.tokens == turn1.tokens);

#ifndef _WIN32
        // Verify reset_conversation(reclaim_moe_low_mb > 0) discards stale IDLE_EVICT snapshots
        // AND never re-triggers Tier-2 Flash KV offload (shrink-only MoE growth reclaim only).
        {
            const std::string offload_dir = "/tmp/llama_reset_offload_test_" + std::to_string((unsigned long long) getpid());
            struct DirCleanup {
                std::string dir;
                ~DirCleanup() {
                    std::error_code ec;
                    std::filesystem::remove_all(dir, ec);
                }
            } dir_cleanup{offload_dir};
            llama_context_set_kv_offload_dir(lctx, offload_dir.c_str());
            (void) srv.kv_flash_offload(/*idle_full_evict=*/true);
            sync_server_idle(srv);

            const auto reset_after_evict = srv.reset_conversation(
                    /*reclaim_moe_low_mb=*/(1 << 28),
                    /*unload_mmproj_low_mb=*/0,
                    /*wait_if_busy=*/true);
            assert(reset_after_evict.ok);
            assert(!reset_after_evict.skipped_busy);
            const auto pstats_after = llama_context_get_pressure_stats(lctx);
            assert(pstats_after.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);

            const auto turn3 = run_completion_ex(srv, 0, prompt, 4);
            assert(turn3.n_prompt_tokens_cache == 0);
            assert(turn3.tokens == turn1.tokens);
            sync_server_idle(srv);
        }
#endif

        // Water-level deferred mmproj reclaim: kept when RAM plentiful (1 MiB floor),
        // unloaded back to deferred mode when RAM is below watermark, then lazy-reloaded on demand.
        trigger_ensure_mmproj();
        assert(srv.is_mmproj_loaded());
        assert(mmproj_load_count == 1);
        assert(mmproj_unload_count == 0);

        const auto keep_mmproj = srv.reset_conversation(/*reclaim_moe_low_mb=*/0, /*unload_mmproj_low_mb=*/1, /*wait_if_busy=*/true);
        assert(keep_mmproj.ok);
        assert(!keep_mmproj.mmproj_unloaded);
        assert(srv.is_mmproj_loaded());
        assert(mmproj_unload_count == 0);

#if defined(__linux__)
        const auto drop_mmproj = srv.reset_conversation(/*reclaim_moe_low_mb=*/0, /*unload_mmproj_low_mb=*/(1 << 28), /*wait_if_busy=*/true);
        assert(drop_mmproj.ok);
        assert(drop_mmproj.mmproj_unloaded);
        assert(!srv.is_mmproj_loaded());
        assert(srv.has_deferred_mmproj());
        assert(mmproj_unload_count == 1);

        trigger_ensure_mmproj();
        assert(srv.is_mmproj_loaded());
        assert(mmproj_load_count == 2);
#endif
    } catch (...) {
        stop_worker();
        throw;
    }

    stop_worker();
    printf("  PASS: server_context::reset_conversation() reclaimed paged KV/checkpoints/prompt-cache cleanly\n");
}

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    test_cli_flags_and_env();
    test_server_context_paged_kv_and_auto_trim();
#ifndef _WIN32
    test_server_context_idle_evict_resume_and_recovery();
#endif
    test_server_context_prefill_upfront_reserve();
    test_server_context_reset_conversation();

    llama_backend_free();
    printf("test-server-paged-kv: ALL TESTS PASSED\n");
    return 0;
}
