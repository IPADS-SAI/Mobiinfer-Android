// Host C++ unit tests verifying that internal mid-decode backend drains
// (sync_backends_no_perf) do NOT prematurely flush n_queued_tokens or zero
// t_compute_start_us before graph compute completes:
//   1. output_reserve() reallocation mid-decode
//   2. sched_reserve() triggered mid-decode (sched_need_reserve == true)
//   3. elastic_compute_grow on wide prefill and shrink_elastic_compute on 1-tok decode
//   4. ensure_kv_resident_from_idle_offload() -> kv_flash_restore() -> state_seq_load_file()
//   5. Direct sync_backends_no_perf() contract (preserves pending perf counters;
//      subsequent llama_synchronize() flushes full elapsed time once without double-counting)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"
#include "../tools/server/server-prompt-progress.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fail;                                                                           \
        } else {                                                                                \
            ++g_pass;                                                                           \
        }                                                                                       \
    } while (0)

static bool silent_progress(float, void *) { return true; }

static std::vector<ggml_backend_dev_t> cpu_only_devs() {
    std::vector<ggml_backend_dev_t> devs;
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        devs.push_back(cpu);
    }
    devs.push_back(nullptr);
    return devs;
}

static void set_tensor_data_det(ggml_tensor * t, void * ud) {
    size_t & seed = *static_cast<size_t *>(ud);
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> buf(nbytes, 0);
    if (t->type == GGML_TYPE_F32) {
        const size_t n = nbytes / sizeof(float);
        float * f = reinterpret_cast<float *>(buf.data());
        const bool is_norm = std::strstr(t->name, "norm") != nullptr;
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            const float r = (float) ((int32_t) (seed >> 33) % 1000) / 1000.0f;
            f[i] = is_norm ? (1.0f + 0.02f * r) : (0.04f * r);
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
}

static gguf_context_ptr build_tiny_llama_gguf() {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, ret.get());

    const uint32_t n_vocab     = 64;
    const uint32_t n_layer     = 1;
    const uint32_t n_embd      = 32;
    const uint32_t n_head      = 2;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_ff        = 64;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(256));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,        n_embd_head);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

    return ret;
}

struct eval_delay_state {
    int  delay_ms = 0;
    bool fired    = false;
};

static bool delay_eval_cb(ggml_tensor * /*t*/, bool ask, void * user_data) {
    auto * st = static_cast<eval_delay_state *>(user_data);
    if (!st || st->delay_ms <= 0) {
        return true;
    }
    if (ask) {
        // Ask once per decode call so we inject a deterministic compute duration
        // without sleeping on every node in the graph.
        return !st->fired;
    }
    if (!st->fired) {
        st->fired = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(st->delay_ms));
    }
    return true;
}

struct scoped_env_var {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;

    scoped_env_var(const char * key, const char * val) : name(key) {
        if (const char * cur = std::getenv(key)) {
            had_prev = true;
            prev_val = cur;
        }
        set_raw(val);
    }

    ~scoped_env_var() {
        if (had_prev) {
            set_raw(prev_val.c_str());
        } else {
            unset_raw();
        }
    }

    void set_raw(const char * val) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        ::setenv(name.c_str(), val ? val : "", 1);
#endif
    }

    void unset_raw() const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), "");
#else
        ::unsetenv(name.c_str());
#endif
    }
};

struct temp_dir_guard {
    std::filesystem::path path;
    explicit temp_dir_guard(const char * tag) {
        std::error_code ec;
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path(ec) /
               (std::string("llama_perf_sync_test_") + tag + "_" + std::to_string((long long) now_ns));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~temp_dir_guard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

static llama_context_ptr make_ctx(llama_model * model, eval_delay_state & delay_st) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 64;
    cp.n_ubatch        = 32;
    cp.n_seq_max       = 1;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.no_perf         = false;
    cp.cb_eval         = delay_eval_cb;
    cp.cb_eval_user_data = &delay_st;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

static int run_decode(llama_context * ctx, int n_tokens, int pos0, bool all_logits, eval_delay_state & delay_st, int delay_ms,
                      llama_decode_progress_callback progress = nullptr, void * data = nullptr) {
    delay_st.delay_ms = delay_ms;
    delay_st.fired    = false;

    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    for (int i = 0; i < n_tokens; ++i) {
        batch.token[i]     = (llama_token) ((pos0 + i) % 64);
        batch.pos[i]       = pos0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (all_logits || i + 1 == n_tokens) ? 1 : 0;
    }
    batch.n_tokens = n_tokens;

    const int rc = progress ? llama_decode_with_progress(ctx, batch, progress, data) : llama_decode(ctx, batch);
    llama_batch_free(batch);
    delay_st.delay_ms = 0;
    return rc;
}

static void test_decode_progress(llama_model * model) {
    eval_delay_state delay{};
    auto plain = make_ctx(model, delay);
    auto reporting = make_ctx(model, delay);
    CHECK(plain && reporting, "create contexts for microbatch progress");
    if (!plain || !reporting) return;

    std::vector<int32_t> rows;
    auto collect = [](int32_t n, void * data) {
        static_cast<std::vector<int32_t> *>(data)->push_back(n);
    };
    llama_batch empty = llama_batch_init(1, 0, 1);
    empty.n_tokens = 0;
    CHECK(llama_decode_with_progress(reporting.get(), empty, collect, &rows) != 0, "reject empty batch");
    llama_batch_free(empty);
    CHECK(rows.empty(), "failed decode must not report progress");
    CHECK(run_decode(plain.get(), 63, 0, false, delay, 0) == 0, "baseline decode");
    llama_synchronize(plain.get());
    CHECK(run_decode(reporting.get(), 63, 0, false, delay, 0, collect, &rows) == 0, "progress decode");
    llama_synchronize(reporting.get());
    CHECK(rows == std::vector<int32_t>({32, 63}), "expected cumulative counts after both microbatches");
    CHECK(llama_perf_context(reporting.get()).n_p_eval == 63, "progress changed prompt accounting");
    const auto * expected = llama_get_logits_ith(plain.get(), -1);
    const auto * actual = llama_get_logits_ith(reporting.get(), -1);
    CHECK(expected && actual, "expected final logits");
    if (expected && actual) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        for (int i = 0; i < n_vocab; ++i) {
            CHECK(std::fabs(expected[i] - actual[i]) < 1e-5f, "progress changed logit %d", i);
        }
    }

    server_prompt_progress progress{128, 63, 1000};
    CHECK(progress.intermediate(16, 250999) == -1, "throttle early progress");
    CHECK(progress.intermediate(32, 251000) == 160, "include tokens already in the prompt");
    CHECK(progress.intermediate(48, 251001) == -1, "throttle subsequent progress");
    CHECK(progress.intermediate(63, 501000) == -1, "leave final count to normal slot update");
}

static void test_output_reserve_mid_decode(llama_model * model) {
    std::printf("[Test 1] output_reserve() reallocation mid-decode preserves t_p_eval_ms...\n");
    eval_delay_state delay_st;
    auto ctx = make_ctx(model, delay_st);
    CHECK(ctx != nullptr, "create context");
    if (!ctx) return;

    llama_perf_context_reset(ctx.get());
    // Context constructor reserved buf_output for n_seq_max=1 output; requesting
    // logits for all 32 tokens forces output_reserve() reallocation mid-decode.
    const int rc = run_decode(ctx.get(), 32, 0, /*all_logits=*/true, delay_st, 20);
    CHECK(rc == 0, "decode 32 tokens with all_logits returned %d", rc);
    CHECK(delay_st.fired, "eval delay callback fired");

    llama_synchronize(ctx.get());
    const auto perf = llama_perf_context(ctx.get());
    CHECK(perf.n_p_eval == 32, "expected n_p_eval=32, got %d", perf.n_p_eval);
    CHECK(perf.t_p_eval_ms >= 18.0, "expected t_p_eval_ms >= 18.0 ms (got %.3f ms)", perf.t_p_eval_ms);
}

static void test_sched_reserve_mid_decode(llama_model * model) {
    std::printf("[Test 2] sched_reserve() triggered mid-decode preserves t_p_eval_ms...\n");
    eval_delay_state delay_st;
    auto ctx = make_ctx(model, delay_st);
    CHECK(ctx != nullptr, "create context");
    if (!ctx) return;

    // Toggle causal_attn to arm sched_need_reserve = true so decode_prepare_memory()
    // invokes sched_reserve() after t_compute_start_us and n_queued_tokens are armed.
    llama_set_causal_attn(ctx.get(), false);
    llama_set_causal_attn(ctx.get(), true);

    llama_perf_context_reset(ctx.get());
    const int rc = run_decode(ctx.get(), 16, 0, /*all_logits=*/false, delay_st, 20);
    CHECK(rc == 0, "decode 16 tokens after sched_need_reserve returned %d", rc);
    CHECK(delay_st.fired, "eval delay callback fired");

    llama_synchronize(ctx.get());
    const auto perf = llama_perf_context(ctx.get());
    CHECK(perf.n_p_eval == 16, "expected n_p_eval=16, got %d", perf.n_p_eval);
    CHECK(perf.t_p_eval_ms >= 18.0, "expected t_p_eval_ms >= 18.0 ms (got %.3f ms)", perf.t_p_eval_ms);
}

static void test_elastic_compute_grow_and_shrink_mid_decode(llama_model * model) {
    std::printf("[Test 3] elastic_compute_grow & shrink_elastic_compute preserve t_p_eval_ms & t_eval_ms...\n");
    scoped_env_var env_ec("LLAMA_ELASTIC_COMPUTE_UBATCH", "16");

    eval_delay_state delay_st;
    auto ctx = make_ctx(model, delay_st);
    CHECK(ctx != nullptr, "create context");
    if (!ctx) return;

    // Wide ubatch (32 > cap=16) triggers elastic_compute_grow inside process_ubatch().
    llama_perf_context_reset(ctx.get());
    const int rc_pf = run_decode(ctx.get(), 32, 0, /*all_logits=*/false, delay_st, 20);
    CHECK(rc_pf == 0, "wide prefill 32 tokens returned %d", rc_pf);
    CHECK(delay_st.fired, "wide prefill eval delay fired");

    llama_synchronize(ctx.get());
    const auto perf_pf = llama_perf_context(ctx.get());
    CHECK(perf_pf.n_p_eval == 32, "expected n_p_eval=32, got %d", perf_pf.n_p_eval);
    CHECK(perf_pf.t_p_eval_ms >= 18.0, "expected t_p_eval_ms >= 18.0 ms after elastic grow (got %.3f ms)", perf_pf.t_p_eval_ms);

    // Next 1-token decode (< 64 tokens, !wide_compute) triggers shrink_elastic_compute("decode/short")
    // inside process_ubatch() before computing the decode token.
    llama_perf_context_reset(ctx.get());
    const int rc_dec = run_decode(ctx.get(), 1, 32, /*all_logits=*/false, delay_st, 20);
    CHECK(rc_dec == 0, "1-token decode after elastic grow returned %d", rc_dec);
    CHECK(delay_st.fired, "1-token decode eval delay fired");

    llama_synchronize(ctx.get());
    const auto perf_dec = llama_perf_context(ctx.get());
    CHECK(perf_dec.n_eval == 1, "expected n_eval=1, got %d", perf_dec.n_eval);
    CHECK(perf_dec.t_eval_ms >= 18.0, "expected t_eval_ms >= 18.0 ms after elastic shrink (got %.3f ms)", perf_dec.t_eval_ms);
}

static void test_idle_kv_restore_mid_decode(llama_model * model) {
    std::printf("[Test 4] idle-evict KV restore (kv_flash_restore + state_seq_load_file) mid-decode preserves t_p_eval_ms...\n");
    temp_dir_guard tmp("kv_offload");
    eval_delay_state delay_st;
    auto ctx = make_ctx(model, delay_st);
    CHECK(ctx != nullptr, "create context");
    if (!ctx) return;

    llama_context_set_kv_offload_dir(ctx.get(), tmp.path.string().c_str());

    // Populate KV cache, synchronize, then idle-evict KV to flash.
    const int rc0 = run_decode(ctx.get(), 8, 0, /*all_logits=*/false, delay_st, 0);
    CHECK(rc0 == 0, "initial 8-token decode returned %d", rc0);
    llama_synchronize(ctx.get());

    const size_t evicted = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/true);
    CHECK(evicted > 0, "expected idle_full_evict > 0 bytes, got %zu", evicted);

    // Next decode triggers ensure_kv_resident_from_idle_offload() -> kv_flash_restore() -> state_seq_load_file()
    // after t_compute_start_us & n_queued_tokens have been armed.
    llama_perf_context_reset(ctx.get());
    const int rc1 = run_decode(ctx.get(), 8, 8, /*all_logits=*/false, delay_st, 20);
    CHECK(rc1 == 0, "post-evict 8-token decode returned %d", rc1);
    CHECK(delay_st.fired, "post-evict eval delay fired");

    llama_synchronize(ctx.get());
    const auto perf = llama_perf_context(ctx.get());
    CHECK(perf.n_p_eval == 8, "expected n_p_eval=8, got %d", perf.n_p_eval);
    CHECK(perf.t_p_eval_ms >= 18.0, "expected t_p_eval_ms >= 18.0 ms after idle KV restore (got %.3f ms)", perf.t_p_eval_ms);
}

static void test_direct_sync_backends_no_perf_contract(llama_model * model) {
    std::printf("[Test 5] direct sync_backends_no_perf() leaves pending perf counters intact until synchronize()...\n");
    eval_delay_state delay_st;
    auto ctx = make_ctx(model, delay_st);
    CHECK(ctx != nullptr, "create context");
    if (!ctx) return;

    llama_perf_context_reset(ctx.get());
    const int rc = run_decode(ctx.get(), 12, 0, /*all_logits=*/false, delay_st, 20);
    CHECK(rc == 0, "decode 12 tokens returned %d", rc);
    CHECK(delay_st.fired, "eval delay fired");

    // Repeated backend-only drains must not flush n_queued_tokens or t_p_eval_us.
    CHECK(ctx->sync_backends_no_perf(), "sync_backends_no_perf #1 returned true");
    CHECK(ctx->sync_backends_no_perf(), "sync_backends_no_perf #2 returned true");
    const auto perf_before = llama_perf_context(ctx.get());
    CHECK(perf_before.t_p_eval_ms == 0.0, "expected t_p_eval_ms == 0.0 before synchronize(), got %.3f ms", perf_before.t_p_eval_ms);

    // Real synchronize() flushes the full elapsed duration once.
    llama_synchronize(ctx.get());
    const auto perf_after = llama_perf_context(ctx.get());
    CHECK(perf_after.n_p_eval == 12, "expected n_p_eval=12, got %d", perf_after.n_p_eval);
    CHECK(perf_after.t_p_eval_ms >= 18.0, "expected t_p_eval_ms >= 18.0 ms (got %.3f ms)", perf_after.t_p_eval_ms);

    // Second synchronize() must be a no-op on perf counters (no double-counting).
    llama_synchronize(ctx.get());
    const auto perf_second = llama_perf_context(ctx.get());
    CHECK(perf_second.n_p_eval == perf_after.n_p_eval, "n_p_eval changed on second synchronize()");
    CHECK(perf_second.t_p_eval_ms == perf_after.t_p_eval_ms, "t_p_eval_ms changed on second synchronize()");
}

} // namespace

int main() {
    llama_backend_init();

    auto gguf = build_tiny_llama_gguf();
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices           = devs.data();

    size_t seed = 20261217;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "init synthetic tiny LLaMA model");

    if (model) {
        test_decode_progress(model.get());
        test_output_reserve_mid_decode(model.get());
        test_sched_reserve_mid_decode(model.get());
        test_elastic_compute_grow_and_shrink_mid_decode(model.get());
        test_idle_kv_restore_mid_decode(model.get());
        test_direct_sync_backends_no_perf_contract(model.get());
    }

    llama_backend_free();

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d failed, %d passed\n", g_fail, g_pass);
        return 1;
    }
    std::printf("ALL PASSED: test-perf-timer-mid-decode-sync (%d checks passed)\n", g_pass);
    return 0;
}
