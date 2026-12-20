// Server-level end-to-end regression suite for LRU session KV disk snapshots
// (server_context + llama_kv_snapshot_store on a synthetic Qwen4 Hybrid model:
// Full-Attn + GDN recurrent + QSA Indexer-K).
//
// Zero external model files required: synthesizes tiny (< 2 MiB) Qwen4 Hybrid
// and 1-layer Llama draft GGUF fixtures in a temporary directory cleaned via RAII.
//
// Coverage:
//   1. Cold long prompt -> auto-SAVED to llama_kv_snapshot_store (entry_count == 1, total_bytes > 0).
//   2. Cold reopened conversation (cache_prompt = false) with same prefix + new question ->
//      disk snapshot HIT, prefix skipped in prefill, 0-diff bit-exact greedy generation.
//   3. Follow-up turn in same conversation -> hits live RAM KV cache (no redundant disk read).
//   4. Speculative decoding (ctx_dft attached) -> clean ctx_dft clear/resync on snapshot restore,
//      zero crash, bit-exact greedy generation, and clean cold save under speculative mode.
//   5. Multimodal-to-text slot transition: input_tokens.has_mtmd safely skips disk snapshot
//      restore/save, while a subsequent text-only long-doc turn on the same slot hits disk
//      snapshot cleanly (both cache_prompt=false and cache_prompt=true).
//   6. Runtime set_kv_snapshot_enabled(false/true) and clear_kv_snapshots() work cleanly
//      with zero crash or UAF.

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
#include "../src/llama-model-saver.h"

#include <chrono>
#include <cstdint>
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

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char * expr, const std::string & detail, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s%s%s\n",
                     line, expr, detail.empty() ? "" : " -- ", detail.c_str());
        std::fflush(stderr);
    }
}

#define CHECK(cond) check_cond((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_cond((cond), #cond, (msg), __LINE__)
#define REQUIRE(cond, msg)                                                     \
    do {                                                                       \
        const bool _ok = (cond);                                               \
        check_cond(_ok, #cond, (msg), __LINE__);                               \
        if (!_ok) {                                                            \
            throw std::runtime_error(std::string("REQUIRE failed: ") + (msg)); \
        }                                                                      \
    } while (0)

struct temp_dir_guard {
    std::filesystem::path path;

    explicit temp_dir_guard(const char * tag) {
        std::error_code ec;
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path(ec) /
               (std::string("test_server_kv_snapshot_") + tag + "_" + std::to_string((long long) now_ns));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~temp_dir_guard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen(static_cast<uint32_t>(hasher(tensor->name) + *static_cast<const size_t *>(userdata)));
    std::normal_distribution<float> dis(0.0f, 0.15f);

    const int64_t ne = ggml_nelements(tensor);
    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = is_norm ? (1.0f + 0.05f * dis(gen)) : dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            const float v = is_norm ? (1.0f + 0.05f * dis(gen)) : dis(gen);
            tmp[static_cast<size_t>(i)] = ggml_fp32_to_fp16(v);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

void populate_vocab(gguf_context * gguf, llama_model_saver & ms) {
    constexpr size_t kVocabSize = 128;

    ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(kVocabSize));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));

    std::vector<std::string> tok_strs(kVocabSize);
    std::vector<const char *> tok_ptrs(kVocabSize);
    std::vector<float> tok_scores(kVocabSize, 0.0f);
    std::vector<int32_t> tok_types(kVocabSize, 1);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    for (size_t i = 3; i < kVocabSize; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
    }
    for (size_t i = 0; i < kVocabSize; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }

    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
}

llama_model_ptr init_cpu_model(gguf_context * gguf, size_t seed) {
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
    return llama_model_ptr(llama_model_init_from_user(gguf, set_tensor_data_det, &seed, mparams));
}

std::string write_synthetic_qwen4_hybrid_gguf(const std::string & path, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());

    const uint32_t n_layer     = 4; // 3 GDN recurrent + 1 Full-Attn + QSA Indexer-K
    const uint32_t n_embd      = 64;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_ff        = 64;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({4, 4, 4, 4}));
    populate_vocab(gguf.get(), ms);

    // Hyper-connections & QSA Lightning Indexer
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      static_cast<uint32_t>(8));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));

    // Tiny MoE
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 static_cast<uint32_t>(1));

    // Tiny GDN linear attention
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    static_cast<uint32_t>(2));

    llama_model_ptr model = init_cpu_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic Qwen4 Hybrid model init failed");
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

std::string write_synthetic_llama_draft_gguf(const std::string & path, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    populate_vocab(gguf.get(), ms);

    llama_model_ptr model = init_cpu_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic Llama draft model init failed");
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

std::vector<char *> to_argv(std::vector<std::string> & args) {
    std::vector<char *> out;
    out.reserve(args.size());
    for (auto & s : args) {
        out.push_back(s.data());
    }
    return out;
}

struct server_harness {
    server_context ctx;
    std::thread    worker;
    bool           running = false;

    bool start(std::vector<std::string> argv) {
        common_params params;
        if (!common_params_parse(static_cast<int>(argv.size()), to_argv(argv).data(), params, LLAMA_EXAMPLE_SERVER)) {
            return false;
        }
        params.fit_params = false;
        if (!ctx.load_model(params)) {
            return false;
        }
        worker = std::thread([this]() { ctx.start_loop(); });
        running = true;
        return true;
    }

    void stop() {
        if (running) {
            ctx.terminate();
            if (worker.joinable()) {
                worker.join();
            }
            running = false;
        }
    }

    ~server_harness() {
        stop();
    }
};

struct completion_outcome {
    llama_tokens tokens;
    int32_t      n_prompt_tokens_cache = 0;
    int32_t      n_decoded             = 0;
    int32_t      n_drafted             = 0;
    int32_t      n_drafted_accepted    = 0;
};

completion_outcome run_completion(
        server_context & ctx_server,
        const std::vector<llama_token> & prompt_tokens,
        int n_predict,
        bool cache_prompt,
        bool mark_input_mtmd = false) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id                     = rd.get_new_id();
    task.id_slot                = 0;
    task.params.n_predict           = n_predict;
    task.params.cache_prompt        = cache_prompt;
    task.params.stream              = false;
    task.params.return_tokens       = true;
    task.params.sampling.ignore_eos = true;
    task.params.sampling.logit_bias.push_back({ 2, -INFINITY }); // EOS token id = 2 in populate_vocab()
    task.params.sampling.temp       = 0.0f;
    task.params.sampling.seed       = 42;
    task.tokens.has_mtmd            = mark_input_mtmd;
    task.tokens.insert(prompt_tokens);

    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    REQUIRE(res != nullptr, "completion response was null");
    REQUIRE(!res->is_error(), "completion response returned error");
    auto * cmpl = dynamic_cast<server_task_result_cmpl_final *>(res.get());
    REQUIRE(cmpl != nullptr, "unexpected response type");
    REQUIRE(cmpl->n_decoded == n_predict, "unexpected n_decoded count");
    return {
        cmpl->tokens,
        cmpl->n_prompt_tokens_cache,
        cmpl->n_decoded,
        cmpl->timings.draft_n,
        cmpl->timings.draft_n_accepted,
    };
}

void sync_server_idle(server_context & ctx_server) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_METRICS);
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    REQUIRE(res != nullptr && !res->is_error(), "metrics sync failed");
    auto * metrics = dynamic_cast<server_task_result_metrics *>(res.get());
    REQUIRE(metrics != nullptr && metrics->n_processing_slots == 0, "slot still processing after metrics sync");
}

std::vector<llama_token> make_prompt(size_t n, uint32_t salt) {
    std::vector<llama_token> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<llama_token>(3 + ((i * 29u + salt * 17u + 5u) % 120u));
    }
    return out;
}

std::vector<llama_token> concat_tokens(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    std::vector<llama_token> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    temp_dir_guard tmp("e2e");
    const std::string qwen4_gguf = write_synthetic_qwen4_hybrid_gguf(
        (tmp.path / "tiny-qwen4-hybrid.gguf").string(), /*n_ctx_train=*/512, /*seed=*/2026);
    const std::string draft_gguf = write_synthetic_llama_draft_gguf(
        (tmp.path / "tiny-llama-draft.gguf").string(), /*n_ctx_train=*/512, /*seed=*/77);
    const std::string snap_dir = (tmp.path / "kv_snapshots").string();

    const std::vector<llama_token> doc_prefix  = make_prompt(96, 1);
    const std::vector<llama_token> doc2_prefix = make_prompt(104, 2);
    const std::vector<llama_token> doc3_prefix = make_prompt(96, 3);
    const std::vector<llama_token> doc4_prefix = make_prompt(96, 4);
    const std::vector<llama_token> q2_suffix   = make_prompt(16, 11);
    const std::vector<llama_token> q3_suffix   = make_prompt(12, 23);
    const std::vector<llama_token> other_turn  = make_prompt(48, 37);

    const std::vector<llama_token> doc_plus_q2  = concat_tokens(doc_prefix, q2_suffix);
    const std::vector<llama_token> doc2_plus_q2 = concat_tokens(doc2_prefix, q2_suffix);
    const std::vector<llama_token> doc4_plus_q2 = concat_tokens(doc4_prefix, q2_suffix);
    constexpr int kPredict = 8;

    try {
        // ── Baseline reference (no snapshot store) ───────────────────────────
        llama_tokens ref_q2_tokens;
        llama_tokens ref_doc2_q2_tokens;
        llama_tokens ref_doc4_q2_tokens;
        {
            server_harness ref_srv;
            REQUIRE(ref_srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "reference server start failed");

            const auto r1 = run_completion(ref_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
            const auto r2 = run_completion(ref_srv.ctx, doc2_plus_q2, kPredict, /*cache_prompt=*/false);
            const auto r4 = run_completion(ref_srv.ctx, doc4_plus_q2, kPredict, /*cache_prompt=*/false);
            ref_q2_tokens      = r1.tokens;
            ref_doc2_q2_tokens = r2.tokens;
            ref_doc4_q2_tokens = r4.tokens;
            REQUIRE((int) ref_q2_tokens.size() == kPredict, "ref_q2 token count");
            REQUIRE((int) ref_doc2_q2_tokens.size() == kPredict, "ref_doc2_q2 token count");
            REQUIRE((int) ref_doc4_q2_tokens.size() == kPredict, "ref_doc4_q2 token count");
            ref_srv.stop();
        }

        // ── Scenarios 1, 2, 3, 5, 6 on Qwen4 Hybrid server_context ───────────
        {
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "subject server start failed");

            srv.ctx.configure_kv_snapshot_store(
                snap_dir,
                /*enabled=*/true,
                /*max_bytes=*/64ull * 1024ull * 1024ull,
                /*max_entries=*/8u,
                /*min_tokens=*/64u);

            // Scenario 1: Cold long prompt -> auto-SAVED to llama_kv_snapshot_store
            {
                const auto r1 = run_completion(srv.ctx, doc_prefix, 4, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                CHECK(r1.n_prompt_tokens_cache == 0);
                const auto st = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st.entry_count == 1u, "expected 1 saved snapshot after cold long prompt");
                CHECK_MSG(st.saves == 1u, "expected 1 snapshot save recorded");
                CHECK_MSG(st.total_bytes > 0u, "expected non-zero saved snapshot bytes");
                CHECK_MSG(st.hits == 0u, "expected 0 disk hits on cold save");
                std::printf("[Scenario 1] PASS: cold 96-tok Qwen4 Hybrid prompt auto-saved (%llu bytes)\n",
                            (unsigned long long) st.total_bytes);
            }

            // Scenario 2: Cold reopened conversation (cache_prompt = false, simulating MoeRuntime::restore())
            completion_outcome r_reopen;
            {
                r_reopen = run_completion(srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                const auto st = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st.hits == 1u, "expected disk snapshot HIT on reopened cache_prompt=false turn");
                CHECK_MSG(r_reopen.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "expected all 96 prefix tokens skipped in prefill");
                CHECK_MSG(r_reopen.tokens == ref_q2_tokens,
                          "expected bit-exact greedy generation after disk snapshot restore");
                std::printf("[Scenario 2] PASS: reopened cache_prompt=false HIT (cached=%d/%zu, bit-exact greedy)\n",
                            r_reopen.n_prompt_tokens_cache, doc_plus_q2.size());
            }

            // Scenario 3: Follow-up turn in same conversation hits live RAM KV cache (no redundant disk read)
            {
                const auto turn3_prompt = concat_tokens(concat_tokens(doc_plus_q2, r_reopen.tokens), q3_suffix);
                const auto r3 = run_completion(srv.ctx, turn3_prompt, 4, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                const auto st = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(r3.n_prompt_tokens_cache >= (int32_t) doc_plus_q2.size(),
                          "expected follow-up turn to hit live RAM KV cache");
                CHECK_MSG(st.hits == 1u, "expected no redundant disk snapshot read when RAM KV hits");
                std::printf("[Scenario 3] PASS: follow-up turn hit live RAM KV (cached=%d, disk hits still %llu)\n",
                            r3.n_prompt_tokens_cache, (unsigned long long) st.hits);
            }

            // Scenario 5: VLM pure-text (has_mtmd=true, has_media=false) MUST save & hit cleanly
            // without GGML_ASSERT(!has_mtmd); actual media (has_media=true / LLAMA_TOKEN_NULL)
            // MUST skip disk snapshot restore & save; subsequent text-only turn hits cleanly.
            {
                const auto st_before = srv.ctx.get_kv_snapshot_stats();

                // 5A: Pure-text prompt with has_mtmd=true, has_media()=false (simulates VLM with
                //     mctx != nullptr and empty cli_files) -> auto-SAVES cleanly!
                const auto r_vlm_save = run_completion(
                    srv.ctx, doc4_prefix, 4, /*cache_prompt=*/false, /*mark_input_mtmd=*/true);
                sync_server_idle(srv.ctx);
                const auto st_after_vlm_save = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(r_vlm_save.n_prompt_tokens_cache == 0,
                          "cold VLM pure-text prompt should prefill from scratch");
                CHECK_MSG(st_after_vlm_save.entry_count == st_before.entry_count + 1u,
                          "pure-text prompt with has_mtmd=true & has_media=false must auto-SAVE");
                CHECK_MSG(st_after_vlm_save.saves == st_before.saves + 1u,
                          "pure-text prompt with has_mtmd=true & has_media=false must increment saves");

                // 5B: Reopened pure-text prompt with has_mtmd=true, has_media()=false -> HITS disk snapshot
                //     bit-exact without hitting GGML_ASSERT(!has_mtmd)!
                const auto r_vlm_hit = run_completion(
                    srv.ctx, doc4_plus_q2, kPredict, /*cache_prompt=*/false, /*mark_input_mtmd=*/true);
                sync_server_idle(srv.ctx);
                const auto st_after_vlm_hit = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_after_vlm_hit.hits == st_before.hits + 1u,
                          "pure-text prompt with has_mtmd=true & has_media=false must HIT disk snapshot");
                CHECK_MSG(r_vlm_hit.n_prompt_tokens_cache == (int32_t) doc4_prefix.size(),
                          "VLM pure-text snapshot restore must skip full 96-tok prefix");
                CHECK_MSG(r_vlm_hit.tokens == ref_doc4_q2_tokens,
                          "VLM pure-text snapshot restore must match reference greedy tokens");

                // 5C: Prompt containing media sentinel token (LLAMA_TOKEN_NULL after matching
                //     doc_prefix) must NOT hit or save disk snapshots and must leave slot healthy.
                {
                    auto rd = srv.ctx.get_response_reader();
                    server_task media_task(SERVER_TASK_TYPE_COMPLETION);
                    media_task.id                     = rd.get_new_id();
                    media_task.id_slot                = 0;
                    media_task.params.n_predict       = 4;
                    media_task.params.cache_prompt    = false;
                    media_task.params.stream          = false;
                    media_task.params.return_tokens   = true;
                    media_task.params.sampling.temp   = 0.0f;
                    media_task.tokens.has_mtmd        = true;
                    media_task.tokens.insert(doc_prefix);
                    media_task.tokens.insert(llama_tokens{ LLAMA_TOKEN_NULL });
                    CHECK(media_task.tokens.get_text_tokens().size() == doc_prefix.size());
                    CHECK(media_task.tokens.size() == doc_prefix.size() + 1u);

                    rd.post_task(std::move(media_task));
                    auto media_res = rd.next([]() { return false; });
                    REQUIRE(media_res != nullptr, "media task response was null");
                    CHECK_MSG(media_res->is_error(), "unmapped media sentinel prompt must be rejected cleanly");
                    sync_server_idle(srv.ctx);

                    const auto st_after_media = srv.ctx.get_kv_snapshot_stats();
                    CHECK_MSG(st_after_media.hits == st_after_vlm_hit.hits,
                              "prompt with LLAMA_TOKEN_NULL must NOT hit disk snapshot");
                    CHECK_MSG(st_after_media.saves == st_after_vlm_hit.saves,
                              "prompt with LLAMA_TOKEN_NULL must NOT save disk snapshot");
                    CHECK_MSG(st_after_media.entry_count == st_after_vlm_hit.entry_count,
                              "prompt with LLAMA_TOKEN_NULL must leave entry_count unchanged");
                }

                // 5D: Immediately switch to text-only doc_plus_q2 (both cache_prompt=false & true) -> HIT!
                const auto r_text_after_media = run_completion(
                    srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false, /*mark_input_mtmd=*/false);
                sync_server_idle(srv.ctx);
                const auto st_after_text = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_after_text.hits == st_after_vlm_hit.hits + 1u,
                          "text-only prompt after media turn must hit disk snapshot");
                CHECK_MSG(r_text_after_media.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "text-only prompt after media turn must restore full prefix");
                CHECK_MSG(r_text_after_media.tokens == ref_q2_tokens,
                          "text-only prompt after media turn must match reference greedy tokens");

                (void) run_completion(srv.ctx, other_turn, 2, /*cache_prompt=*/false, /*mark_input_mtmd=*/true);
                sync_server_idle(srv.ctx);
                const auto r_text_cached = run_completion(
                    srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/true, /*mark_input_mtmd=*/false);
                sync_server_idle(srv.ctx);
                const auto st_after_cached = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_after_cached.hits == st_after_vlm_hit.hits + 2u,
                          "text-only cache_prompt=true turn after different has_mtmd turn must hit disk snapshot");
                CHECK_MSG(r_text_cached.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "restored prefix length mismatch on has_mtmd->text cache_prompt=true transition");
                CHECK_MSG(r_text_cached.tokens == ref_q2_tokens,
                          "greedy tokens mismatch on has_mtmd->text cache_prompt=true transition");
                std::printf("[Scenario 5] PASS: VLM pure-text (has_mtmd=true, has_media=false) SAVED & HIT; has_media()=true skipped; transition HIT bit-exact\n");
            }

            // Scenario 6: Runtime set_kv_snapshot_enabled(false/true) and clear_kv_snapshots()
            {
                const auto st0 = srv.ctx.get_kv_snapshot_stats();
                srv.ctx.set_kv_snapshot_enabled(false);

                // While disabled: neither restore nor save should trigger.
                const auto r_dis = run_completion(srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(r_dis.n_prompt_tokens_cache == 0, "disabled snapshot store must not restore");
                CHECK_MSG(r_dis.tokens == ref_q2_tokens, "disabled snapshot generation must remain exact");
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().hits == st0.hits, "disabled snapshot must not count hit");

                (void) run_completion(srv.ctx, doc3_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().entry_count == st0.entry_count,
                          "disabled snapshot store must not save new entries");
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().saves == st0.saves,
                          "disabled snapshot store must not increment saves");

                // Re-enable and clear_kv_snapshots().
                srv.ctx.set_kv_snapshot_enabled(true);
                srv.ctx.clear_kv_snapshots();
                const auto st_cleared = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_cleared.entry_count == 0u, "clear_kv_snapshots must reset entry_count to 0");
                CHECK_MSG(st_cleared.total_bytes == 0u, "clear_kv_snapshots must reset total_bytes to 0");

                // Re-populate doc_prefix cleanly after clear for Scenario 4 (speculative).
                (void) run_completion(srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "re-save after clear_kv_snapshots succeeded");
                std::printf("[Scenario 6] PASS: set_kv_snapshot_enabled(false/true) and clear_kv_snapshots() clean\n");
            }

            // Scenario 7: Cumulative multi-turn crossing of kv_snapshot_min_tokens
            // Turn 1 (60 tok < min_tokens=80) -> not saved.
            // Turn 2 (+30 tok -> 90 tok >= 80, cache=60 > 0, processed=30 < 2048) -> MUST save!
            // Turn 3 (+20 tok -> 110 tok < 90 + 2048) -> MUST NOT redundantly re-save!
            {
                srv.ctx.clear_kv_snapshots();
                const auto mt_t1 = make_prompt(60, 701);
                const auto mt_t2 = concat_tokens(mt_t1, make_prompt(30, 702));
                const auto mt_t3 = concat_tokens(mt_t2, make_prompt(20, 703));

                const auto st0 = srv.ctx.get_kv_snapshot_stats();
                (void) run_completion(srv.ctx, mt_t1, 2, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().saves == st0.saves,
                          "Scenario 7 Turn 1 (< min_tokens) must not save");

                (void) run_completion(srv.ctx, mt_t2, 2, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                const auto st2 = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st2.saves == st0.saves + 1u && st2.entry_count == 1u,
                          "Scenario 7 Turn 2 crossing min_tokens with cache>0 & small delta must auto-SAVE");

                (void) run_completion(srv.ctx, mt_t3, 2, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().saves == st2.saves,
                          "Scenario 7 Turn 3 small delta after save must skip redundant re-save");

                // Restore doc_prefix snapshot for Scenario 4 (speculative) below
                srv.ctx.clear_kv_snapshots();
                (void) run_completion(srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "re-save doc_prefix after Scenario 7 succeeded");
                std::printf("[Scenario 7] PASS: cumulative multi-turn crossing of min_tokens auto-saves once and skips tiny follow-up delta\n");
            }

            srv.stop();
        }

        // ── Scenario 4: Speculative decoding (ctx_dft attached) ──────────────
        {
            server_harness spec_srv;
            REQUIRE(spec_srv.start({
                "llama-server", "-m", qwen4_gguf,
                "--spec-draft-model", draft_gguf,
                "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "speculative server start failed");

            spec_srv.ctx.configure_kv_snapshot_store(
                snap_dir,
                /*enabled=*/true,
                /*max_bytes=*/64ull * 1024ull * 1024ull,
                /*max_entries=*/8u,
                /*min_tokens=*/64u);

            // 4A: Restore existing doc_prefix snapshot with ctx_dft attached -> clean ctx_dft resync & exact match
            const auto r_spec_hit = run_completion(spec_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
            sync_server_idle(spec_srv.ctx);
            const auto st_spec_hit = spec_srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(st_spec_hit.hits == 1u, "speculative server must HIT pre-saved disk snapshot");
            CHECK_MSG(r_spec_hit.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                      "speculative server must skip restored prefix");
            CHECK_MSG(r_spec_hit.n_drafted > 0, "speculative server must actively draft after snapshot restore");
            CHECK_MSG(r_spec_hit.tokens == ref_q2_tokens,
                      "speculative generation after snapshot restore must be bit-exact greedy");

            // 4B: Cold save under speculative mode (doc2_prefix) + restore hit on doc2_plus_q2
            (void) run_completion(spec_srv.ctx, doc2_prefix, 4, /*cache_prompt=*/false);
            sync_server_idle(spec_srv.ctx);
            CHECK_MSG(spec_srv.ctx.get_kv_snapshot_stats().entry_count == 2u,
                      "speculative server must auto-save new long prefix");

            const auto r_spec_hit2 = run_completion(spec_srv.ctx, doc2_plus_q2, kPredict, /*cache_prompt=*/false);
            sync_server_idle(spec_srv.ctx);
            CHECK_MSG(spec_srv.ctx.get_kv_snapshot_stats().hits == 2u,
                      "speculative server must HIT newly saved doc2 snapshot");
            CHECK_MSG(r_spec_hit2.n_prompt_tokens_cache == (int32_t) doc2_prefix.size(),
                      "speculative server must skip doc2 prefix");
            CHECK_MSG(r_spec_hit2.n_drafted > 0, "speculative server must draft on doc2 restore");
            CHECK_MSG(r_spec_hit2.tokens == ref_doc2_q2_tokens,
                      "speculative doc2 restore must match reference greedy tokens");

            std::printf("[Scenario 4] PASS: speculative ctx_dft clear/resync on snapshot restore (drafted=%d/%d, bit-exact)\n",
                        r_spec_hit.n_drafted, r_spec_hit2.n_drafted);
            spec_srv.stop();
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();
    std::printf("test-server-kv-snapshot: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
