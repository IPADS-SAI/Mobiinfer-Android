// Server-level end-to-end regression suite for multi-turn Hybrid GDN+FA prompt
// cache reuse under <think>-stripping (Qwen4 Hybrid: Full-Attn + GDN + QSA Indexer-K).
//
// Zero external model files required: synthesizes tiny (< 2 MiB) Qwen4 Hybrid
// and 1-layer Llama GGUF fixtures in a temporary directory cleaned via RAII.
//
// Coverage:
//   1. n_ctx_checkpoints = 1 (single-slot mobile default): multi-turn Turn 1 ->
//      Turn 2 -> Turn 3 under <think>-stripping (plus short <= n_batch prompt) ->
//      100% prefix reuse (n_prompt_tokens_cache == P) & bit-exact greedy parity.
//   2. n_ctx_checkpoints = 2: preserves both n_before_user (edit/regenerate hit)
//      and exact prompt-end checkpoint (<think>-stripped Turn 2 100% hit).
//   3. n_ctx_checkpoints = 0 (low-RAM slimming) + disk KV snapshot store: Turn 2
//      under <think>-stripping detects effective_ram_prefix == 0 and restores the
//      exact Turn-1 disk snapshot instead of falling back to n_past = 0 full re-prefill.
//   4. Identical prompt re-submission (n_past == task.n_tokens()): honors
//      [TAG_PROMPT_LOGITS] (evaluates >= 1 token) with bit-exact greedy match.
//   5. Speculative decoding (ctx_dft attached) multi-turn <think>-stripping:
//      draft stays aligned across prompt-end checkpoint rewind, 100% prefix hit,
//      bit-exact greedy parity vs target-only reference.
//   6. Pure Full-Attention model (COMMON_CONTEXT_SEQ_RM_TYPE_PART): retains direct
//      in-RAM KV reuse with zero unnecessary disk snapshot reads.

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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef LLAMA_TEST_PROMPT_RESTORE
// Only the worker reads from the optional history. Speculative rollback
// always uses the regular state API, including when a failure is pending.
struct restore_fault {
    llama_context * ctx;
    bool            fail_alloc;
};
static std::atomic<const restore_fault *> pending_restore_fault{nullptr};

static size_t read_prompt_history(llama_context * ctx, const uint8_t * src, size_t size,
                                  llama_seq_id seq_id, llama_state_seq_flags flags) {
    const auto * fault = pending_restore_fault.load();
    if (fault && flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY && ctx == fault->ctx) {
        pending_restore_fault.store(nullptr);
        if (fault->fail_alloc) {
            throw std::bad_alloc(); // target already restored, draft reader allocation fails
        }
        GGML_ASSERT(size > 1);
        --size; // let the real reader partially consume the target state
    }
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, flags);
}
#endif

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
               (std::string("test_server_hybrid_multiturn_") + tag + "_" + std::to_string((long long) now_ns));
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

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      static_cast<uint32_t>(8));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 static_cast<uint32_t>(1));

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

std::string write_synthetic_llama_gguf(const std::string & path, uint32_t n_ctx_train, size_t seed) {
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
    REQUIRE(model != nullptr, "synthetic Llama model init failed");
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
        worker = std::thread([this]() {
#ifdef LLAMA_TEST_PROMPT_RESTORE
            common_test_set_prompt_reader(read_prompt_history);
#endif
            ctx.start_loop();
        });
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
};

completion_outcome run_completion(
        server_context & ctx_server,
        const std::vector<llama_token> & prompt_tokens,
        int n_predict,
        bool cache_prompt,
        int32_t n_before_user = -1,
        int id_slot = 0) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id                         = rd.get_new_id();
    task.id_slot                    = id_slot;
    task.params.n_predict           = n_predict;
    task.params.cache_prompt        = cache_prompt;
    task.params.n_before_user       = n_before_user;
    task.params.stream              = false;
    task.params.return_tokens       = true;
    task.params.sampling.ignore_eos = true;
    task.params.sampling.logit_bias.push_back({ 2, -INFINITY });
    task.params.sampling.temp       = 0.0f;
    task.params.sampling.seed       = 42;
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
    };
}

void sync_server_idle(server_context & ctx_server) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_METRICS);
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    REQUIRE(res != nullptr && !res->is_error(), "metrics sync failed");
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
    const std::string llama_gguf = write_synthetic_llama_gguf(
        (tmp.path / "tiny-llama.gguf").string(), /*n_ctx_train=*/512, /*seed=*/77);

    // Deterministic multi-turn prompts simulating <think>-stripping:
    // Turn 1: sys (16) + doc_user1 (192) = 208 (> n_batch=128)
    // Turn 2: Turn 1 (208) + stripped_ans1 (20) + user2 (24) = 252  (LCP with Turn 1 + generated <think> = 208)
    // Turn 3: Turn 2 (252) + stripped_ans2 (18) + user3 (20) = 290  (LCP with Turn 2 + generated <think> = 252)
    // Edited Turn 1: sys (16) + edited_user1 (48) = 64              (LCP with Turn 1 = 16 == n_before_user)
    const auto sys_toks      = make_prompt(16, 1);
    const auto doc_user1     = make_prompt(192, 2);
    const auto stripped_ans1 = make_prompt(20, 3);
    const auto user2         = make_prompt(24, 4);
    const auto stripped_ans2 = make_prompt(18, 5);
    const auto user3         = make_prompt(20, 6);
    const auto edited_user1  = make_prompt(48, 7);

    const auto turn1_prompt  = concat_tokens(sys_toks, doc_user1);                                  // 208
    const auto turn2_prefix  = concat_tokens(turn1_prompt, stripped_ans1);                          // 228
    const auto turn2_prompt  = concat_tokens(turn2_prefix, user2);                                  // 252
    const auto turn3_prefix  = concat_tokens(turn2_prompt, stripped_ans2);                          // 270
    const auto turn3_prompt  = concat_tokens(turn3_prefix, user3);                                  // 290
    const auto edited_prompt = concat_tokens(sys_toks, edited_user1);                               // 64

    const auto short_turn1   = make_prompt(80, 11);                                                 // <= n_batch=128
    const auto short_turn2   = concat_tokens(short_turn1, make_prompt(24, 12));                     // 104

    constexpr int kThinkGen = 12; // > RS rollback depth so recurrent seq_rm alone cannot rewind
    constexpr int kPredict  = 8;

    try {
        // ── Ground-truth greedy references (cache_prompt = false) ────────────
        llama_tokens ref_turn1, ref_turn2, ref_turn3, ref_edited, ref_short2;
        {
            server_harness ref_srv;
            REQUIRE(ref_srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", "0",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "reference server start failed");

            ref_turn1  = run_completion(ref_srv.ctx, turn1_prompt,  kPredict, false).tokens;
            ref_turn2  = run_completion(ref_srv.ctx, turn2_prompt,  kPredict, false).tokens;
            ref_turn3  = run_completion(ref_srv.ctx, turn3_prompt,  kPredict, false).tokens;
            ref_edited = run_completion(ref_srv.ctx, edited_prompt, kPredict, false).tokens;
            ref_short2 = run_completion(ref_srv.ctx, short_turn2,   kPredict, false).tokens;
            ref_srv.stop();
        }

        // ── Scenario 1: n_ctx_checkpoints = 1 multi-turn <think>-stripping ───
        {
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", "1", "--checkpoint-min-step", "256",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "scenario 1 server start failed");

            // Multi-chunk prompt (> n_batch=128): Turn 1 -> Turn 2 -> Turn 3
            const auto r1 = run_completion(srv.ctx, turn1_prompt, kThinkGen, true, /*n_before_user=*/16);
            sync_server_idle(srv.ctx);
            CHECK(r1.n_prompt_tokens_cache == 0);

            const auto r2 = run_completion(srv.ctx, turn2_prompt, kThinkGen, true, /*n_before_user=*/228);
            sync_server_idle(srv.ctx);
            CHECK_MSG(r2.n_prompt_tokens_cache == (int32_t) turn1_prompt.size(),
                      "Scenario 1 Turn 2 expected 100% cache hit at 208, got " + std::to_string(r2.n_prompt_tokens_cache));
            CHECK_MSG(llama_tokens(r2.tokens.begin(), r2.tokens.begin() + kPredict) == ref_turn2,
                      "Scenario 1 Turn 2 greedy mismatch");

            const auto r3 = run_completion(srv.ctx, turn3_prompt, kPredict, true, /*n_before_user=*/270);
            sync_server_idle(srv.ctx);
            CHECK_MSG(r3.n_prompt_tokens_cache == (int32_t) turn2_prompt.size(),
                      "Scenario 1 Turn 3 expected 100% cache hit at 252, got " + std::to_string(r3.n_prompt_tokens_cache));
            CHECK_MSG(r3.tokens == ref_turn3, "Scenario 1 Turn 3 greedy mismatch");

            // Single-batch short prompt (<= n_batch=128) without n_before_user
            const auto rs1 = run_completion(srv.ctx, short_turn1, kThinkGen, true, /*n_before_user=*/-1);
            sync_server_idle(srv.ctx);
            (void) rs1;
            const auto rs2 = run_completion(srv.ctx, short_turn2, kPredict, true, /*n_before_user=*/-1);
            sync_server_idle(srv.ctx);
            CHECK_MSG(rs2.n_prompt_tokens_cache == (int32_t) short_turn1.size(),
                      "Scenario 1 short Turn 2 expected 100% cache hit at 80, got " + std::to_string(rs2.n_prompt_tokens_cache));
            CHECK_MSG(rs2.tokens == ref_short2, "Scenario 1 short Turn 2 greedy mismatch");

            std::printf("[Scenario 1] PASS: n_ctx_checkpoints=1 multi-turn <think>-strip (T2=%d/208, T3=%d/252, short=%d/80, bit-exact)\n",
                        r2.n_prompt_tokens_cache, r3.n_prompt_tokens_cache, rs2.n_prompt_tokens_cache);
            srv.stop();
        }

        // Optional history snapshots are disposable. A denial or a failed
        // allocation must not poison the current request or the next turn.
        for (const bool fail_allocation : { false, true }) {
            std::atomic<int> probes{0};
            server_harness srv;
            srv.ctx.set_checkpoint_budget_cb([&]() -> size_t {
                if (++probes == 1) {
                    if (fail_allocation) {
                        throw std::bad_alloc();
                    }
                    return 1; // smaller than even a single state header
                }
                return SIZE_MAX;
            });
            REQUIRE(srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", "1", "--checkpoint-min-step", "256",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "checkpoint pressure server start failed");

            const auto r1 = run_completion(srv.ctx, turn1_prompt, kThinkGen, true, 16);
            sync_server_idle(srv.ctx);
            CHECK(probes == 1);
            CHECK(r1.tokens.size() >= kPredict && llama_tokens(r1.tokens.begin(), r1.tokens.begin() + kPredict) == ref_turn1);
            const auto r2 = run_completion(srv.ctx, turn2_prompt, kThinkGen, true, 228);
            sync_server_idle(srv.ctx);
            CHECK(r2.n_prompt_tokens_cache == 0);
            CHECK(r2.tokens.size() >= kPredict && llama_tokens(r2.tokens.begin(), r2.tokens.begin() + kPredict) == ref_turn2);
            const auto r3 = run_completion(srv.ctx, turn3_prompt, kPredict, true, 270);
            sync_server_idle(srv.ctx);
            CHECK(r3.n_prompt_tokens_cache == (int32_t) turn2_prompt.size());
            CHECK(r3.tokens == ref_turn3);
            srv.stop();

            // After joining the sole worker, serialize the same state twice to
            // exercise the two-buffer limit without a separate draft fixture.
            auto * ctx = srv.ctx.get_llama_context();
            REQUIRE(ctx != nullptr, "missing checkpoint test context");
            const size_t bytes = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            REQUIRE(bytes > 0 && bytes <= SIZE_MAX / 2, "invalid checkpoint size");
            common_prompt_checkpoint ckpt{};
            CHECK(!ckpt.try_save_prompt(ctx, ctx, 0, 2 * bytes - 1));
            CHECK(ckpt.empty() && !ckpt.has_dft);
            CHECK(ckpt.try_save_prompt(ctx, ctx, 0, 2 * bytes));
            CHECK(ckpt.has_dft && ckpt.size() == 2 * bytes);
            CHECK(ckpt.try_save_prompt(ctx, nullptr, 0, bytes));
            CHECK(!ckpt.has_dft && ckpt.size() == bytes);
            CHECK(ckpt.try_load_prompt(ctx, nullptr, 0));

            // A partial read on either side must invalidate the whole checkpoint.
            REQUIRE(ckpt.try_save_prompt(ctx, ctx, 0, 2 * bytes), "failed to save paired checkpoint");
            CHECK(ckpt.try_load_prompt(ctx, ctx, 0));
            ckpt.data_dft.pop_back();
            CHECK(!ckpt.try_load_prompt(ctx, ctx, 0));
            ckpt.data_tgt.pop_back();
            CHECK(!ckpt.try_load_prompt(ctx, nullptr, 0));
        }

#ifdef LLAMA_TEST_PROMPT_RESTORE
        // A partial target read or a draft allocation failure after restoring
        // the target must replay this prompt and allow fresh reuse next turn.
        for (const bool draft : { true, false }) {
            restore_fault fault{nullptr, draft};
            server_harness srv;
            std::vector<std::string> args = {
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", draft ? "1" : "5", "--checkpoint-min-step", "256",
                "--no-warmup", "-ngl", "0", "-t", "1",
            };
            if (draft) {
                args.insert(args.end(), {"--spec-draft-model", llama_gguf, "--spec-draft-n-max", "4",
                                         "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0"});
            }
            REQUIRE(srv.start(args), "checkpoint restore server start failed");
            (void) run_completion(srv.ctx, turn1_prompt, kThinkGen, true, 16);
            sync_server_idle(srv.ctx);
            fault.ctx = draft ? srv.ctx.get_draft_context() : srv.ctx.get_llama_context();
            REQUIRE(fault.ctx, "missing checkpoint context");
            pending_restore_fault.store(&fault);
            const auto r2 = run_completion(srv.ctx, turn2_prompt, kThinkGen, true, 228);
            sync_server_idle(srv.ctx);
            CHECK(pending_restore_fault.exchange(nullptr) == nullptr);
            const auto diag = srv.ctx.get_last_request_diagnostics();
            CHECK(diag.slot_reset_forced && diag.slot_reset_reason == "ram_ckpt_failed");
            CHECK(r2.n_prompt_tokens_cache == 0);
            CHECK(r2.tokens.size() >= kPredict && llama_tokens(r2.tokens.begin(), r2.tokens.begin() + kPredict) == ref_turn2);
            const auto r3 = run_completion(srv.ctx, turn3_prompt, kPredict, true, 270);
            sync_server_idle(srv.ctx);
            CHECK(r3.n_prompt_tokens_cache == (int32_t) turn2_prompt.size());
            CHECK(r3.tokens == ref_turn3);
            if (!draft) {
                // Enough history slots to retain the old 16-token checkpoint
                // unless the failed restore discarded all stale entries.
                const auto edited = run_completion(srv.ctx, edited_prompt, kPredict, true, 16);
                sync_server_idle(srv.ctx);
                CHECK(edited.n_prompt_tokens_cache == 0);
                CHECK(edited.tokens == ref_edited);
            }
            srv.stop();
        }
#endif

        // ── Scenario 2: n_ctx_checkpoints = 2 (edit/regenerate + <think>-strip) ─
        {
            // Branch A: Edit last user message -> hits n_before_user (16)
            {
                server_harness srv;
                REQUIRE(srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "2", "--checkpoint-min-step", "256",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 2A server start failed");

                (void) run_completion(srv.ctx, turn1_prompt, kThinkGen, true, /*n_before_user=*/16);
                sync_server_idle(srv.ctx);

                const auto re = run_completion(srv.ctx, edited_prompt, kPredict, true, /*n_before_user=*/16);
                sync_server_idle(srv.ctx);
                CHECK_MSG(re.n_prompt_tokens_cache == (int32_t) sys_toks.size(),
                          "Scenario 2A edit expected hit at n_before_user=16, got " + std::to_string(re.n_prompt_tokens_cache));
                CHECK_MSG(re.tokens == ref_edited, "Scenario 2A edited greedy mismatch");
                srv.stop();
            }

            // Branch B: <think>-stripped Turn 2 -> hits exact prompt-end (208)
            {
                server_harness srv;
                REQUIRE(srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "2", "--checkpoint-min-step", "256",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 2B server start failed");

                (void) run_completion(srv.ctx, turn1_prompt, kThinkGen, true, /*n_before_user=*/16);
                sync_server_idle(srv.ctx);

                const auto r2 = run_completion(srv.ctx, turn2_prompt, kPredict, true, /*n_before_user=*/228);
                sync_server_idle(srv.ctx);
                CHECK_MSG(r2.n_prompt_tokens_cache == (int32_t) turn1_prompt.size(),
                          "Scenario 2B Turn 2 expected 100% cache hit at 208, got " + std::to_string(r2.n_prompt_tokens_cache));
                CHECK_MSG(r2.tokens == ref_turn2, "Scenario 2B Turn 2 greedy mismatch");
                srv.stop();
            }
            std::printf("[Scenario 2] PASS: n_ctx_checkpoints=2 preserves both n_before_user (16/16) and prompt-end (208/208)\n");
        }

        // ── Scenario 3: n_ctx_checkpoints = 0 + Disk KV Snapshot fallback ────
        {
            const std::string snap_dir = (tmp.path / "snaps_s3").string();
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", "0",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "scenario 3 server start failed");

            srv.ctx.configure_kv_snapshot_store(
                snap_dir, /*enabled=*/true, /*max_bytes=*/64ull * 1024ull * 1024ull,
                /*max_entries=*/4u, /*min_tokens=*/64u);

            (void) run_completion(srv.ctx, turn1_prompt, kThinkGen, true, /*n_before_user=*/16);
            sync_server_idle(srv.ctx);
            const auto st1 = srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(st1.saves == 1u && st1.entry_count == 1u, "Scenario 3 Turn 1 should save disk snapshot");

            // Turn 2 with cache_prompt=true after <think>-stripping: RAM has 0 usable checkpoints,
            // so try_restore_kv_snapshot() must recognize effective_ram_prefix==0 and hit disk!
            const auto r2 = run_completion(srv.ctx, turn2_prompt, kPredict, true, /*n_before_user=*/228);
            sync_server_idle(srv.ctx);
            const auto st2 = srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(st2.hits == 1u,
                      "Scenario 3 Turn 2 expected disk snapshot HIT, got hits=" + std::to_string(st2.hits));
            CHECK_MSG(r2.n_prompt_tokens_cache == (int32_t) turn1_prompt.size(),
                      "Scenario 3 Turn 2 expected 100% cache hit via disk snapshot (208), got " + std::to_string(r2.n_prompt_tokens_cache));
            CHECK_MSG(r2.tokens == ref_turn2, "Scenario 3 Turn 2 greedy mismatch");
            std::printf("[Scenario 3] PASS: n_ctx_checkpoints=0 + disk snapshot HIT on <think>-strip Turn 2 (%d/208, bit-exact)\n",
                        r2.n_prompt_tokens_cache);
            srv.stop();
        }

        // ── Scenario 4: Identical prompt re-submission ([TAG_PROMPT_LOGITS]) ─
        {
            for (int n_ckpt : { 1, 2 }) {
                server_harness srv;
                REQUIRE(srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", std::to_string(n_ckpt), "--checkpoint-min-step", "256",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 4 server start failed");

                const auto r1 = run_completion(srv.ctx, turn1_prompt, kPredict, true, /*n_before_user=*/16);
                sync_server_idle(srv.ctx);
                CHECK(r1.tokens == ref_turn1);

                // Re-submit identical Turn 1 prompt: must still decode >= 1 token for logits!
                const auto r1_dup = run_completion(srv.ctx, turn1_prompt, kPredict, true, /*n_before_user=*/16);
                sync_server_idle(srv.ctx);
                CHECK_MSG(r1_dup.n_prompt_tokens_cache < (int32_t) turn1_prompt.size(),
                          "Scenario 4 identical re-submit must decode >= 1 token");
                if (n_ckpt == 2) {
                    CHECK_MSG(r1_dup.n_prompt_tokens_cache == (int32_t) sys_toks.size(),
                              "Scenario 4 (n_ckpt=2) should reuse n_before_user=16, got " + std::to_string(r1_dup.n_prompt_tokens_cache));
                }
                CHECK_MSG(r1_dup.tokens == ref_turn1, "Scenario 4 identical re-submit greedy mismatch");
                srv.stop();
            }
            std::printf("[Scenario 4] PASS: identical prompt re-submission honors [TAG_PROMPT_LOGITS] (n_ckpt=1,2)\n");
        }

        // ── Scenario 5: Speculative decoding (ctx_dft) + <think>-stripping ───
        {
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", qwen4_gguf,
                "--spec-draft-model", llama_gguf,
                "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", "1", "--checkpoint-min-step", "256",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "scenario 5 speculative server start failed");

            (void) run_completion(srv.ctx, turn1_prompt, kThinkGen, true, /*n_before_user=*/16);
            sync_server_idle(srv.ctx);

            const auto r2 = run_completion(srv.ctx, turn2_prompt, kPredict, true, /*n_before_user=*/228);
            sync_server_idle(srv.ctx);
            CHECK_MSG(r2.n_prompt_tokens_cache == (int32_t) turn1_prompt.size(),
                      "Scenario 5 speculative Turn 2 expected 100% cache hit at 208, got " + std::to_string(r2.n_prompt_tokens_cache));
            CHECK_MSG(r2.tokens == ref_turn2, "Scenario 5 speculative Turn 2 greedy mismatch");
            std::printf("[Scenario 5] PASS: speculative ctx_dft multi-turn <think>-strip (%d/208, bit-exact)\n",
                        r2.n_prompt_tokens_cache);
            srv.stop();
        }

        // ── Scenario 6: Pure Full-Attention model (PARTIAL seq_rm) ───────────
        {
            const std::string snap_dir = (tmp.path / "snaps_s6").string();
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", llama_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", "0",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "scenario 6 pure-FA server start failed");

            const auto fa_ref2 = run_completion(srv.ctx, turn2_prompt, kPredict, false).tokens;
            sync_server_idle(srv.ctx);

            srv.ctx.configure_kv_snapshot_store(
                snap_dir, /*enabled=*/true, /*max_bytes=*/64ull * 1024ull * 1024ull,
                /*max_entries=*/4u, /*min_tokens=*/64u);

            (void) run_completion(srv.ctx, turn1_prompt, kThinkGen, true);
            sync_server_idle(srv.ctx);
            const auto r2 = run_completion(srv.ctx, turn2_prompt, kPredict, true);
            sync_server_idle(srv.ctx);
            const auto st = srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(st.hits == 0u, "Scenario 6 pure-FA should hit live RAM KV, not disk snapshot");
            CHECK_MSG(r2.n_prompt_tokens_cache == (int32_t) turn1_prompt.size(),
                      "Scenario 6 pure-FA Turn 2 expected 208 cached, got " + std::to_string(r2.n_prompt_tokens_cache));
            CHECK_MSG(r2.tokens == fa_ref2, "Scenario 6 pure-FA Turn 2 greedy mismatch");
            std::printf("[Scenario 6] PASS: pure Full-Attention model keeps direct RAM KV hit (disk_hits=0, %d/208)\n",
                        r2.n_prompt_tokens_cache);
            srv.stop();
        }

        // ── Scenario 7: 1-token edit invalidates stale cur.pos_max == pos_next ─
        {
            // Sub-case 7A: P = 1 single-token prompt edit ([A0] -> [B0] -> [B0, C1, D2])
            {
                const llama_tokens p_a = { 7 };
                const llama_tokens p_b = { 23 };
                const llama_tokens p_bcd = { 23, 41, 59, 83, 107, 113 };

                server_harness ref_srv;
                REQUIRE(ref_srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "0",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 7A ref server start failed");
                const auto ref_bcd = run_completion(ref_srv.ctx, p_bcd, kPredict, false).tokens;
                sync_server_idle(ref_srv.ctx);
                ref_srv.stop();

                server_harness srv;
                REQUIRE(srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "1",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 7A server start failed");

                (void) run_completion(srv.ctx, p_a, kThinkGen, true);
                sync_server_idle(srv.ctx);
                (void) run_completion(srv.ctx, p_b, kThinkGen, true);
                sync_server_idle(srv.ctx);
                const auto r3 = run_completion(srv.ctx, p_bcd, kPredict, true);
                sync_server_idle(srv.ctx);
                CHECK_MSG(r3.n_prompt_tokens_cache == 1,
                          "Scenario 7A expected cache hit on [B0]=1, got " + std::to_string(r3.n_prompt_tokens_cache));
                CHECK_MSG(r3.tokens == ref_bcd, "Scenario 7A stale pos_max==0 checkpoint corrupted GDN state!");
                srv.stop();
            }

            // Sub-case 7B: n_ctx_checkpoints = 2, P = n_before_user + 1
            // ([sys, A_K] -> [sys, B_K] -> [sys, B_K, ...])
            {
                llama_tokens p_sys_a = sys_toks;
                p_sys_a.push_back(11);
                llama_tokens p_sys_b = sys_toks;
                p_sys_b.push_back(29);
                llama_tokens p_sys_b_ext = p_sys_b;
                const auto ext_tail = make_prompt(24, 151);
                p_sys_b_ext.insert(p_sys_b_ext.end(), ext_tail.begin(), ext_tail.end());

                server_harness ref_srv;
                REQUIRE(ref_srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "0",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 7B ref server start failed");
                const auto ref_b_ext = run_completion(ref_srv.ctx, p_sys_b_ext, kPredict, false).tokens;
                sync_server_idle(ref_srv.ctx);
                ref_srv.stop();

                server_harness srv;
                REQUIRE(srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "2", "--checkpoint-min-step", "256",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 7B server start failed");

                const int32_t k_sys = (int32_t) sys_toks.size();
                (void) run_completion(srv.ctx, p_sys_a, kThinkGen, true, /*n_before_user=*/k_sys);
                sync_server_idle(srv.ctx);
                const auto r2 = run_completion(srv.ctx, p_sys_b, kThinkGen, true, /*n_before_user=*/k_sys);
                sync_server_idle(srv.ctx);
                CHECK_MSG(r2.n_prompt_tokens_cache == k_sys,
                          "Scenario 7B Turn 2 expected hit at n_before_user=16, got " + std::to_string(r2.n_prompt_tokens_cache));

                const auto r3 = run_completion(srv.ctx, p_sys_b_ext, kPredict, true, /*n_before_user=*/k_sys + 1);
                sync_server_idle(srv.ctx);
                CHECK_MSG(r3.n_prompt_tokens_cache == (int32_t) p_sys_b.size(),
                          "Scenario 7B Turn 3 expected hit at [sys, B_K]=17, got " + std::to_string(r3.n_prompt_tokens_cache));
                CHECK_MSG(r3.tokens == ref_b_ext, "Scenario 7B stale cur.pos_max==pos_next checkpoint corrupted GDN state!");
                srv.stop();
            }
            std::printf("[Scenario 7] PASS: 1-token edit (P=1 and P=n_before_user+1) erases stale cur.pos_max==pos_next checkpoint (bit-exact)\n");
        }

        // ── Scenario 8: Speculative ctx_dft suspended above safe_ctx ─────────
        // When a coding-agent / long-doc prompt exceeds the draft model's safe_ctx
        // (n_ctx_train=128 < prompt=208), draft suspends (ctx_dft pos_max == -1).
        // Target must STILL create its post-prefill checkpoint (with has_dft=false)
        // so Turn 2 (<think>-stripped) gets 100% target prefix cache reuse!
        {
            const std::string small_draft_gguf = write_synthetic_llama_gguf(
                (tmp.path / "tiny_llama_draft_128.gguf").string(), /*n_ctx_train=*/128, /*seed=*/303);

            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", qwen4_gguf,
                "--spec-draft-model", small_draft_gguf,
                "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--ctx-checkpoints", "1", "--checkpoint-min-step", "256",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "scenario 8 suspended-draft server start failed");

            (void) run_completion(srv.ctx, turn1_prompt, kThinkGen, true, /*n_before_user=*/16);
            sync_server_idle(srv.ctx);

            const auto r2 = run_completion(srv.ctx, turn2_prompt, kPredict, true, /*n_before_user=*/228);
            sync_server_idle(srv.ctx);
            CHECK_MSG(r2.n_prompt_tokens_cache == (int32_t) turn1_prompt.size(),
                      "Scenario 8 suspended-draft Turn 2 expected 100% cache hit at 208, got " +
                      std::to_string(r2.n_prompt_tokens_cache));
            CHECK_MSG(r2.tokens == ref_turn2, "Scenario 8 suspended-draft Turn 2 greedy mismatch");
            std::printf("[Scenario 8] PASS: suspended ctx_dft (>safe_ctx) preserves target post-prefill checkpoint (%d/208, bit-exact)\n",
                        r2.n_prompt_tokens_cache);
            srv.stop();
        }

        // ── Scenario 9: Cross-session [system + tools] prefix disk snapshot ──
        // Session 1 has [sys_tools (128t) + user_A (80t)] with n_before_user=128.
        // Session 2 (fresh server / new task) has [sys_tools (128t) + user_B (80t)].
        // Server saves a reusable prefix snapshot at n_before_user=128 so Session 2
        // gets an instant disk snapshot HIT on the entire [system + tools] prefix!
        {
            const auto sys_tools_toks = make_prompt(128, 401);
            const auto user_a_toks    = make_prompt(80,  402);
            const auto user_b_toks    = make_prompt(80,  403);
            const auto session_a      = concat_tokens(sys_tools_toks, user_a_toks);
            const auto session_b      = concat_tokens(sys_tools_toks, user_b_toks);
            const std::string snap_dir = (tmp.path / "snaps_s9").string();

            llama_tokens ref_session_b;
            {
                server_harness ref_srv;
                REQUIRE(ref_srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "0",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 9 ref server start failed");
                ref_session_b = run_completion(ref_srv.ctx, session_b, kPredict, false).tokens;
                sync_server_idle(ref_srv.ctx);
                ref_srv.stop();
            }

            // Session 1: saves [sys_tools] prefix snapshot at n_before_user=128
            {
                server_harness srv1;
                REQUIRE(srv1.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "1", "--checkpoint-min-step", "256",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 9 srv1 start failed");
                srv1.ctx.configure_kv_snapshot_store(
                    snap_dir, /*enabled=*/true, /*max_bytes=*/64ull * 1024ull * 1024ull,
                    /*max_entries=*/4u, /*min_tokens=*/64u);

                (void) run_completion(srv1.ctx, session_a, kPredict, true, /*n_before_user=*/128);
                sync_server_idle(srv1.ctx);
                const auto st1 = srv1.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st1.saves == 1u && st1.entry_count == 1u,
                          "Scenario 9 Session 1 should save only the [system + tools] prefix snapshot");
                srv1.stop();
            }

            // Session 2 (fresh server instance, different user query): hits [sys_tools] snapshot!
            {
                server_harness srv2;
                REQUIRE(srv2.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "1", "--checkpoint-min-step", "256",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "scenario 9 srv2 start failed");
                srv2.ctx.configure_kv_snapshot_store(
                    snap_dir, /*enabled=*/true, /*max_bytes=*/64ull * 1024ull * 1024ull,
                    /*max_entries=*/4u, /*min_tokens=*/64u);

                const auto r_b = run_completion(srv2.ctx, session_b, kPredict, true, /*n_before_user=*/128);
                sync_server_idle(srv2.ctx);
                const auto st2 = srv2.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st2.hits == 1u,
                          "Scenario 9 Session 2 expected [system + tools] disk snapshot HIT, got hits=" +
                          std::to_string(st2.hits));
                CHECK_MSG(r_b.n_prompt_tokens_cache == (int32_t) sys_tools_toks.size(),
                          "Scenario 9 Session 2 expected 128 cached tokens, got " +
                          std::to_string(r_b.n_prompt_tokens_cache));
                CHECK_MSG(r_b.tokens == ref_session_b,
                          "Scenario 9 Session 2 prefix disk snapshot restore greedy mismatch");
                std::printf("[Scenario 9] PASS: cross-session [system + tools] disk snapshot HIT (%d/128, bit-exact)\n",
                            r_b.n_prompt_tokens_cache);
                srv2.stop();
            }
        }

        // A small follow-up must not evict another conversation by saving both
        // the pre-user boundary and the end of the same short prompt.
        {
            const std::string snap_dir = (tmp.path / "snaps_two_chats").string();
            const auto doc_a = make_prompt(128, 411);
            const auto doc_b = make_prompt(128, 412);
            const auto suffix = make_prompt(32, 413);
            auto restart = [&](const llama_tokens & doc, bool followup, size_t expected_entries) {
                server_harness srv;
                REQUIRE(srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--ctx-checkpoints", "1", "--checkpoint-min-step", "256",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "two-chat server start failed");
                srv.ctx.configure_kv_snapshot_store(
                    snap_dir, true, 64ull * 1024ull * 1024ull, /*max_entries=*/2u, /*min_tokens=*/64u);
                const auto prompt = followup ? concat_tokens(doc, suffix) : doc;
                const auto result = run_completion(srv.ctx, prompt, kPredict, true,
                    /*n_before_user=*/followup ? 140 : -1);
                sync_server_idle(srv.ctx);
                const auto stats = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(stats.entry_count == expected_entries, "short continuation wrote redundant snapshots");
                CHECK_MSG(result.n_prompt_tokens_cache == (followup ? 128 : 0), "unexpected prefix reuse after restart");
                CHECK_MSG(stats.saves == (followup ? 0u : 1u), "unexpected disk writes on restart");
                srv.stop();
                return result.tokens;
            };
            restart(doc_a, false, 1);
            const auto a = restart(doc_a, true, 1);
            restart(doc_b, false, 2);
            restart(doc_b, true, 2);
            CHECK_MSG(restart(doc_a, true, 2) == a, "returning to the first chat changed greedy tokens");
        }

        // A clear while the slot stays hot must allow the next small turn to save.
        // The delta is cumulative, including a new turn at exactly 2048 tokens.
        {
            const auto long_gguf = write_synthetic_llama_gguf(
                (tmp.path / "tiny-llama-long.gguf").string(), /*n_ctx_train=*/3072, /*seed=*/77);
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", long_gguf,
                "-c", "3072", "--parallel", "1",
                "-b", "256", "-ub", "256", "-fa", "on",
                "--ctx-checkpoints", "0", "--no-warmup", "-ngl", "0", "-t", "1",
            }), "snapshot delta server start failed");
            srv.ctx.configure_kv_snapshot_store(
                (tmp.path / "snaps_delta").string(), true, 64ull * 1024ull * 1024ull, 8u, 64u);
            auto turn = [&](const llama_tokens & prompt, int32_t n_before_user, size_t expected_saves) {
                const auto before = srv.ctx.get_kv_snapshot_stats();
                (void) run_completion(srv.ctx, prompt, 1, true, n_before_user);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().saves == before.saves + expected_saves,
                          "unexpected resave count at " + std::to_string(prompt.size()) + " tokens");
            };
            const auto initial = make_prompt(128, 414);
            const auto next    = concat_tokens(initial, make_prompt(32, 415));
            const auto almost  = concat_tokens(next, make_prompt(2047, 416));
            const auto exact   = concat_tokens(almost, make_prompt(1, 417));
            turn(initial, -1, 1);
            srv.ctx.clear_kv_snapshots();
            turn(next, -1, 1);
            turn(almost, 172, 0);
            turn(exact, 2207, 1);
            turn(make_prompt(192, 418), 128, 1);
            srv.stop();
        }

        {
            const llama_tokens prompt = make_prompt(96, 703);
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", llama_gguf, "--spec-draft-model", llama_gguf,
                "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                "-c", "512", "--parallel", "1", "-b", "128", "-ub", "128", "-fa", "on",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "RAM prompt restore server start failed");
            (void) run_completion(srv.ctx, prompt, 1, true, -1);
            sync_server_idle(srv.ctx);
            srv.stop();

            auto * main = srv.ctx.get_llama_context();
            auto * draft = srv.ctx.get_draft_context();
            REQUIRE(main && draft, "missing paired contexts");
            auto capture = [](llama_context * ctx) {
                const size_t size = llama_state_seq_get_size(ctx, 0);
                REQUIRE(size > 1, "invalid state size");
                std::vector<uint8_t> bytes(size);
                REQUIRE(llama_state_seq_get_data(ctx, bytes.data(), size, 0) == size, "state write failed");
                return bytes;
            };
            server_prompt valid{server_tokens(prompt, false), {capture(main), capture(draft)}, {}};
            const server_tokens request(prompt, false);
            {
                const size_t m = valid.data.main.size();
                const size_t d = valid.data.drft.size();
                server_prompt_cache cache(64, 1024);
                server_prompt prefix;
                prefix.tokens.insert(llama_tokens(prompt.begin(), prompt.begin() + 40));
                CHECK(!cache.save(server_prompt{}, main, draft, 0, m, d));
                CHECK(cache.states.empty());
                REQUIRE(llama_memory_seq_rm(llama_get_memory(main), 0, 40, -1), "could not shorten target");
                REQUIRE(llama_memory_seq_rm(llama_get_memory(draft), 0, 40, -1), "could not shorten draft");
                REQUIRE(cache.save(prefix, main, draft, 0, m, d), "shorter RAM prefix");
                const auto saved_main = capture(main);
                const auto saved_draft = capture(draft);
                REQUIRE(llama_state_seq_set_data(main, valid.data.main.data(), m, 0) == m, "reset target");
                REQUIRE(llama_state_seq_set_data(draft, valid.data.drft.data(), d, 0) == d, "reset draft");

                CHECK(!cache.save(valid, main, draft, 0, m - 1, d));
                CHECK(!cache.save(valid, main, draft, 0, m, d - 1));
                CHECK(!cache.save(valid, main, draft, 0, 0, d));
                CHECK(!cache.save(valid, main, draft, 0, m, 0));
                REQUIRE(cache.states.size() == 1, "failed writes lost a shorter prefix");
                CHECK(cache.states.front().tokens.size() == 40);
                CHECK(cache.states.front().data.main == saved_main);
                CHECK(cache.states.front().data.drft == saved_draft);
                REQUIRE(cache.save(valid, main, draft, 0, m + 64, d + 64), "RAM prompt save retry");
                REQUIRE(cache.states.size() == 1, "shorter prefix was not superseded");
                CHECK(cache.states.front().data.main == valid.data.main);
                CHECK(cache.states.front().data.drft == valid.data.drft);
            }
            using ram_load = server_prompt_cache::load_result;
            for (int failure = 0; failure < 4; ++failure) {
                server_prompt_cache cache(64, 1024);
                auto bad = valid.clone();
                if (failure == 0) bad.data.main.pop_back();
                if (failure == 1) bad.data.drft.pop_back();
                if (failure == 2) bad.data.main.clear();
                if (failure == 3) bad.data.drft.clear();
                cache.states.emplace_back(std::move(bad));
                server_prompt current;
                const auto what = "RAM prompt failure " + std::to_string(failure);
                CHECK_MSG(cache.load(current, request, main, draft, 0) == ram_load::failed,
                          what + " was accepted");
                CHECK_MSG(cache.states.empty(), what + " left an unusable cache entry");
                CHECK_MSG(current.tokens.size() == 0, what + " published unverified tokens");

                // Simulate the slot's cold fallback. The next valid entry for the
                // same prefix must be selectable even after a failed draft read.
                llama_memory_clear(llama_get_memory(main), true);
                llama_memory_clear(llama_get_memory(draft), true);
                cache.states.emplace_back(valid.clone());
                server_prompt retry;
                CHECK_MSG(cache.load(retry, request, main, draft, 0) == ram_load::restored,
                          what + " blocked a retry");
                CHECK_MSG(retry.tokens.size() == prompt.size() && cache.states.empty(), what + " left a bad prefix");
                CHECK_MSG(llama_memory_seq_pos_max(llama_get_memory(main), 0) == (llama_pos) prompt.size() - 1,
                          what + " retry lost target state");
                CHECK_MSG(llama_memory_seq_pos_max(llama_get_memory(draft), 0) == (llama_pos) prompt.size() - 1,
                          what + " retry lost draft state");
            }
        }

        // ── Scenario 10: server_prompt_cache respects cache_prompt=false ────
        // Even when --cache-ram > 0 is explicitly enabled, a slot whose last
        // task passed cache_prompt=false MUST NOT be serialized into
        // server_prompt_cache on slot switch, while cache_prompt=true tasks
        // continue to save and reload normally.
        {
            const llama_tokens prompt_a = make_prompt(64, 501);
            const llama_tokens prompt_b = make_prompt(64, 502);

            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", llama_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--cache-ram", "64", "--slot-prompt-similarity", "0",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "scenario 10 server start failed");

            // 1. Run prompt_a with cache_prompt=false, then switch slot to prompt_b (id_slot=-1 -> get_available_slot).
            (void) run_completion(srv.ctx, prompt_a, 2, /*cache_prompt=*/false, -1, /*id_slot=*/-1);
            sync_server_idle(srv.ctx);
            (void) run_completion(srv.ctx, prompt_b, 2, /*cache_prompt=*/false, -1, /*id_slot=*/-1);
            sync_server_idle(srv.ctx);

            // 2. Resubmit prompt_a with cache_prompt=true: must NOT hit prompt_cache
            //    because Run 1 had cache_prompt=false!
            const auto r_nocache_check = run_completion(srv.ctx, prompt_a, 2, /*cache_prompt=*/true, -1, /*id_slot=*/-1);
            sync_server_idle(srv.ctx);
            CHECK_MSG(r_nocache_check.n_prompt_tokens_cache == 0,
                      "Scenario 10: cache_prompt=false slot must NOT be saved to prompt_cache, got cached=" +
                      std::to_string(r_nocache_check.n_prompt_tokens_cache));

            // 3. Control: Run 2 above ran prompt_a with cache_prompt=true. Switching
            //    to prompt_b now MUST save prompt_a into prompt_cache, so resubmitting
            //    prompt_a with cache_prompt=true gets a RAM cache HIT!
            (void) run_completion(srv.ctx, prompt_b, 2, /*cache_prompt=*/true, -1, /*id_slot=*/-1);
            sync_server_idle(srv.ctx);
            const auto r_cached_hit = run_completion(srv.ctx, prompt_a, 2, /*cache_prompt=*/true, -1, /*id_slot=*/-1);
            sync_server_idle(srv.ctx);
            CHECK_MSG(r_cached_hit.n_prompt_tokens_cache > 0,
                      "Scenario 10 control: cache_prompt=true slot must save & reload from prompt_cache, got cached=" +
                      std::to_string(r_cached_hit.n_prompt_tokens_cache));

            CHECK_MSG(srv.ctx.get_last_request_diagnostics().prefix_cache_source == "ram_prompt_cache",
                      "recovered prompt should report its RAM cache entry");
            const auto live = run_completion(srv.ctx, prompt_a, 2, true, -1, -1);
            sync_server_idle(srv.ctx);
            CHECK_MSG(live.n_prompt_tokens_cache > 0 && live.tokens == r_cached_hit.tokens,
                      "a lookup miss must preserve live slot KV");
            CHECK_MSG(srv.ctx.get_last_request_diagnostics().prefix_cache_source == "ram_slot",
                      "a lookup that kept the current slot is not a RAM cache restore");

            // 4. Request with cache_prompt=false must NOT load from prompt_cache either.
            const auto r_nocache_load = run_completion(srv.ctx, prompt_b, 2, /*cache_prompt=*/false, -1, /*id_slot=*/-1);
            sync_server_idle(srv.ctx);
            CHECK_MSG(r_nocache_load.n_prompt_tokens_cache == 0,
                      "Scenario 10: cache_prompt=false request must not reuse cached tokens, got cached=" +
                      std::to_string(r_nocache_load.n_prompt_tokens_cache));

            std::printf("[Scenario 10] PASS: server_prompt_cache respects cache_prompt=false (nocache=%d, control_hit=%d)\n",
                        r_nocache_check.n_prompt_tokens_cache, r_cached_hit.n_prompt_tokens_cache);

            // The RAM cache can move A back into a slot that last served B.
            srv.ctx.configure_kv_snapshot_store(
                (tmp.path / "snaps_ram").string(), true, 64ull * 1024ull * 1024ull, 2u, 64u);
            const auto doc_a = make_prompt(128, 503);
            const auto doc_b = make_prompt(128, 504);
            (void) run_completion(srv.ctx, doc_a, 1, true, -1, -1);
            sync_server_idle(srv.ctx);
            (void) run_completion(srv.ctx, doc_b, 1, true, -1, -1);
            sync_server_idle(srv.ctx);
            const auto before = srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(before.entry_count == 2u, "expected both A and B on disk");
            const auto again = run_completion(srv.ctx, concat_tokens(doc_a, make_prompt(32, 505)), 1, true, 140, -1);
            sync_server_idle(srv.ctx);
            const auto after = srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(again.n_prompt_tokens_cache == 128 && after.hits == before.hits, "expected A from RAM");
            CHECK_MSG(after.saves == before.saves, "a RAM hit wrote a redundant snapshot");
            srv.stop();
        }

        // Four sampled tokens leave zero, one, four or twelve verification
        // rows. Share scarce rows in turns, even with a two-token minimum.
        for (int n_batch : { 4, 5, 8, 16 }) {
            constexpr int n_slots = 4;
            constexpr int predict = 12;
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", llama_gguf, "--spec-draft-model", llama_gguf,
                "--spec-draft-n-max", "3", "--spec-draft-n-min", n_batch == 8 ? "2" : "0", "--spec-draft-p-min", "0.0",
                "-c", "2048", "--parallel", "4", "-b", std::to_string(n_batch), "-ub", "1", "--kv-unified",
                "-fa", "on", "--no-warmup", "-ngl", "0", "-t", "1",
            }), "parallel speculative server start failed");
            auto rd = srv.ctx.get_response_reader();
            std::vector<server_task> tasks;
            std::vector<int> ids;
            for (int i = 0; i < n_slots; ++i) {
                auto & t = tasks.emplace_back(SERVER_TASK_TYPE_COMPLETION);
                t.id = rd.get_new_id();
                ids.push_back(t.id);
                t.id_slot = i;
                t.params.n_predict = predict;
                t.params.cache_prompt = false;
                t.params.stream = false;
                t.params.return_tokens = true;
                t.params.sampling.ignore_eos = true;
                t.params.sampling.logit_bias.push_back({ 2, -INFINITY });
                t.params.sampling.temp = 0.0f;
                t.params.sampling.seed = 42;
                t.tokens.insert(make_prompt(1, 801 + i));
            }
            rd.post_tasks(std::move(tasks));
            std::vector<llama_tokens> outputs(n_slots);
            for (int i = 0; i < n_slots; ++i) {
                auto res = rd.next([]() { return false; }, 10);
                REQUIRE(res && !res->is_error(), "parallel speculative request failed");
                auto * cmpl = dynamic_cast<server_task_result_cmpl_final *>(res.get());
                REQUIRE(cmpl && cmpl->n_decoded == predict, "parallel speculative length mismatch");
                const auto it = std::find(ids.begin(), ids.end(), cmpl->id);
                REQUIRE(it != ids.end(), "unexpected speculative response id");
                outputs[it - ids.begin()] = cmpl->tokens;
                CHECK_MSG((cmpl->timings.draft_n > 0) == (n_batch > n_slots),
                          "unexpected draft participation for verification batch " + std::to_string(n_batch));
            }
            srv.stop();

            server_harness ref;
            REQUIRE(ref.start({
                "llama-server", "-m", llama_gguf, "-c", "512", "--parallel", "1",
                "-b", "8", "-ub", "1", "-fa", "on", "--no-warmup", "-ngl", "0", "-t", "1",
            }), "parallel target reference start failed");
            for (int i = 0; i < n_slots; ++i) {
                const auto expected = run_completion(ref.ctx, make_prompt(1, 801 + i), predict, false);
                CHECK_MSG(outputs[i] == expected.tokens, "speculative output differs from target");
            }
        }

        // Child slots share the parent's prefill. A short suffix must not trigger
        // another save when generating multiple completions from one prompt.
        {
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", llama_gguf, "-c", "1024", "--parallel", "2",
                "-b", "128", "-ub", "128", "-fa", "on", "--no-warmup", "-ngl", "0", "-t", "1",
            }), "multi-completion snapshot server start failed");
            srv.ctx.configure_kv_snapshot_store(
                (tmp.path / "snaps_multi").string(), true, 64ull * 1024ull * 1024ull, 2u, 64u);
            auto rd = srv.ctx.get_response_reader();
            std::vector<server_task> tasks;
            auto & task = tasks.emplace_back(SERVER_TASK_TYPE_COMPLETION);
            task.id = rd.get_new_id();
            task.params.n_cmpl = 2;
            task.params.n_predict = 1;
            task.params.cache_prompt = true;
            task.params.n_before_user = 128;
            task.params.stream = false;
            task.params.sampling.ignore_eos = true;
            task.params.sampling.temp = 0.0f;
            task.tokens.insert(make_prompt(160, 506));
            task.add_child(task.id, rd.get_new_id());
            rd.post_tasks(std::move(tasks));
            for (int i = 0; i < 2; ++i) {
                const auto res = rd.next([]() { return false; }, 10);
                REQUIRE(res && !res->is_error(), "multi-completion request failed");
            }
            sync_server_idle(srv.ctx);
            const auto stats = srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(stats.saves == 1u && stats.entry_count == 1u, "child saved a redundant snapshot");
            srv.stop();
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
