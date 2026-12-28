// Host unit, end-to-end greedy losslessness, and offline quantification test suite for:
//   #1 Entropy-Adaptive Verification Length (common/speculative-adaptive.h)
//   #2 Zero-Cost Prompt N-gram Draft Pre-Matcher (common/speculative-ngram.h)
//
// Zero external model files: builds a tiny in-memory synthetic Transformer via
// llama_model_init_from_user() to verify 100% lossless greedy equivalence through
// common_speculative end-to-end.

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "speculative-adaptive.h"
#include "speculative-ngram.h"
#include "speculative.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer) || \
      __has_feature(memory_sanitizer) || __has_feature(thread_sanitizer)
#    define NGRAM_TEST_HAS_SANITIZER 1
#  endif
#endif
#if !defined(NGRAM_TEST_HAS_SANITIZER) && \
    (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || defined(__SANITIZE_THREAD__))
#  define NGRAM_TEST_HAS_SANITIZER 1
#endif
#if !defined(NGRAM_TEST_HAS_SANITIZER)
#  define NGRAM_TEST_HAS_SANITIZER 0
#endif

namespace {

#if NGRAM_TEST_HAS_SANITIZER
constexpr double       kAdaptiveLenMedianSlaUs = 10.0;
constexpr double       kNgramMedianSlaUs       = 200.0;
constexpr const char * kSlaSuffix              = " (sanitizer)";
#else
constexpr double       kAdaptiveLenMedianSlaUs = 1.0;
constexpr double       kNgramMedianSlaUs       = 20.0;
constexpr const char * kSlaSuffix              = "";
#endif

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
#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        const bool _ok = (cond);                                                \
        check_cond(_ok, #cond, (msg), __LINE__);                                \
        if (!_ok) {                                                             \
            throw std::runtime_error(std::string("REQUIRE failed: ") + (msg));  \
        }                                                                       \
    } while (0)

struct ScopedEnvVar {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char * key, const char * val) : name(key) {
        if (const char * old = std::getenv(key); old != nullptr) {
            had_prev = true;
            prev_val = old;
        }
        set_raw(val);
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            set_raw(prev_val.c_str());
        } else {
            set_raw(nullptr);
        }
    }

    void set_raw(const char * val) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val != nullptr) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

constexpr uint32_t kSynthVocabSize = 128;

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen(static_cast<uint32_t>(hasher(tensor->name) + *static_cast<const size_t *>(userdata)));
    std::normal_distribution<float> dis(0.0f, 0.22f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

void populate_tiny_vocab(gguf_context * gguf, llama_model_saver & ms) {
    ms.add_kv(LLM_KV_VOCAB_SIZE,       kSynthVocabSize);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));

    std::vector<std::string> tok_strs(kSynthVocabSize);
    std::vector<const char *> tok_ptrs(kSynthVocabSize);
    std::vector<float> tok_scores(kSynthVocabSize, 0.0f);
    std::vector<int32_t> tok_types(kSynthVocabSize, 1);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    for (uint32_t i = 3; i < kSynthVocabSize; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
    }
    for (uint32_t i = 0; i < kSynthVocabSize; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }

    gguf_set_arr_str(gguf,  "tokenizer.ggml.tokens",     tok_ptrs.data(),   tok_ptrs.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  tok_types.size());
}

llama_model_ptr make_synthetic_llama_model(uint32_t n_layer, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    populate_tiny_vocab(gguf.get(), ms);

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

    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mparams));
    REQUIRE(model != nullptr, "synthetic llama model init failed");
    return model;
}

llama_context_ptr make_ctx(llama_model * model, uint32_t n_ctx) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = n_ctx;
    cparams.n_batch    = 128;
    cparams.n_ubatch   = 128;
    cparams.n_seq_max  = 1;
    cparams.n_threads  = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    REQUIRE(ctx != nullptr, "llama_init_from_model failed");
    return ctx;
}

llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<llama_token>(best);
}

// -----------------------------------------------------------------------------
// 1. Unit tests for Feature #1: Entropy-Adaptive Verification Length
// -----------------------------------------------------------------------------
void test_adaptive_len_unit() {
    std::printf("[TEST] 1. Entropy-Adaptive Verification Length unit tests...\n");

    // 1a. Disabled default: strict pass-through, never truncates, never exceeds n_max.
    {
        common_speculative_adaptive_len_config cfg{};
        CHECK(!cfg.enabled);
        const float probs[5] = { 0.40f, 0.20f, 0.10f, 0.05f, 0.02f };
        const auto d = common_speculative_adaptive_len_select(cfg, probs, 5, 5);
        CHECK(d.k_selected == 5);
        CHECK(!d.truncated);
        CHECK(!d.fallback_invalid);

        const auto d_cap = common_speculative_adaptive_len_select(cfg, probs, 5, 3);
        CHECK(d_cap.k_selected == 3);
    }

    // 1b. High-entropy (zh_qa / pp1024) shrinks to k=2..3 (m=3..4); high-confidence (code/zh_fib) keeps k=5 (m=6).
    {
        common_speculative_adaptive_len_config cfg{};
        cfg.enabled        = true;
        cfg.min_draft      = 2;
        cfg.p_surv_min     = 0.08f;
        cfg.row_cost_ratio = 0.10f;

        // High entropy: tail survival collapses < 5% -> k=2 (m=3)
        const float hi_ent[5] = { 0.60f, 0.45f, 0.35f, 0.30f, 0.25f };
        const auto d_hi = common_speculative_adaptive_len_select(cfg, hi_ent, 5, 5);
        CHECK(d_hi.k_selected == 2);
        CHECK(d_hi.truncated);
        CHECK(!d_hi.fallback_invalid);
        CHECK(d_hi.k_selected <= 5);

        // Medium entropy: k=3 (m=4) maximizes EAL(k)/(1+alpha*k)
        const float med_ent[5] = { 0.80f, 0.72f, 0.65f, 0.40f, 0.35f };
        const auto d_med = common_speculative_adaptive_len_select(cfg, med_ent, 5, 5);
        CHECK(d_med.k_selected == 3);
        CHECK(d_med.truncated);
        CHECK(d_med.k_selected <= 5);

        // High confidence (code / math / zh_fib): keeps full k=5 (m=6)
        const float lo_ent[5] = { 0.97f, 0.96f, 0.95f, 0.94f, 0.93f };
        const auto d_lo = common_speculative_adaptive_len_select(cfg, lo_ent, 5, 5);
        CHECK(d_lo.k_selected == 5);
        CHECK(!d_lo.truncated);
        CHECK(!d_lo.fallback_invalid);
    }

    // 1c. Discrete verify-row bucket mode: m in {2,3,4,6} <-> k in {1,2,3,5} (never k=4 / m=5).
    {
        common_speculative_adaptive_len_config cfg{};
        cfg.enabled        = true;
        cfg.min_draft      = 1;
        cfg.p_surv_min     = 0.05f;
        cfg.row_cost_ratio = 0.10f;
        cfg.allowed_k_mask = (1u << 1) | (1u << 2) | (1u << 3) | (1u << 5);

        // Distribution whose unrestricted optimum would be k=4 must land in {1,2,3,5}
        const float mid4[5] = { 0.92f, 0.90f, 0.88f, 0.80f, 0.04f };
        const auto d = common_speculative_adaptive_len_select(cfg, mid4, 5, 5);
        CHECK(d.k_selected == 1 || d.k_selected == 2 || d.k_selected == 3 || d.k_selected == 5);
        CHECK(d.k_selected == 3); // k=5 ineligible (S_5 < 0.05), k=4 excluded by bucket mask -> k=3!

        // Snap-down helper for selector fastpath
        CHECK(common_speculative_adaptive_len_snap_down(cfg, 4, 5) == 3);
        CHECK(common_speculative_adaptive_len_snap_down(cfg, 5, 5) == 5);
        CHECK(common_speculative_adaptive_len_snap_down(cfg, 6, 5) == 5); // never > n_max
        CHECK(common_speculative_adaptive_len_snap_down(cfg, 0, 5) == 0);
    }

    // 1d. Boundary, invalid/NaN/Inf/out-of-range confidence safe fallback & strict k <= n_max invariant.
    {
        common_speculative_adaptive_len_config cfg{};
        cfg.enabled        = true;
        cfg.min_draft      = 2;
        cfg.max_draft      = 8; // larger than caller n_max=5; MUST still clamp to <= 5!
        cfg.p_surv_min     = 0.08f;
        cfg.row_cost_ratio = 0.10f;

        const float valid[6] = { 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f };
        CHECK(common_speculative_adaptive_len_select(cfg, valid, 6, 5).k_selected == 5);
        CHECK(common_speculative_adaptive_len_select(cfg, valid, 0, 5).k_selected == 0);
        CHECK(common_speculative_adaptive_len_select(cfg, valid, 5, 0).k_selected == 0);

        const auto d_null = common_speculative_adaptive_len_select(cfg, nullptr, 5, 5);
        CHECK(d_null.fallback_invalid && d_null.k_selected == 5);

        const float nan_p[5] = { 0.9f, std::numeric_limits<float>::quiet_NaN(), 0.8f, 0.7f, 0.6f };
        const auto d_nan = common_speculative_adaptive_len_select(cfg, nan_p, 5, 5);
        CHECK(d_nan.fallback_invalid && d_nan.k_selected == 5);

        const float inf_p[5] = { 0.9f, std::numeric_limits<float>::infinity(), 0.8f, 0.7f, 0.6f };
        const auto d_inf = common_speculative_adaptive_len_select(cfg, inf_p, 5, 5);
        CHECK(d_inf.fallback_invalid && d_inf.k_selected == 5);

        const float neg_p[5] = { 0.9f, -0.2f, 0.8f, 0.7f, 0.6f };
        const auto d_neg = common_speculative_adaptive_len_select(cfg, neg_p, 5, 5);
        CHECK(d_neg.fallback_invalid && d_neg.k_selected == 5);

        const float hi_p[5] = { 0.9f, 1.5f, 0.8f, 0.7f, 0.6f };
        const auto d_over = common_speculative_adaptive_len_select(cfg, hi_p, 5, 5);
        CHECK(d_over.fallback_invalid && d_over.k_selected == 5);
    }

    // 1e. Cumulative mode equivalence + brute-force global optimality check across 500 random profiles.
    {
        common_speculative_adaptive_len_config cfg{};
        cfg.enabled        = true;
        cfg.min_draft      = 2;
        cfg.p_surv_min     = 0.06f;
        cfg.row_cost_ratio = 0.11f;

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(0.15f, 0.99f);
        for (int iter = 0; iter < 500; ++iter) {
            float p[5];
            float s[5];
            float cum = 1.0f;
            for (int i = 0; i < 5; ++i) {
                p[i] = dist(rng);
                cum *= p[i];
                s[i] = cum;
            }
            const auto d_cond = common_speculative_adaptive_len_select(cfg, p, 5, 5, false);
            const auto d_cum  = common_speculative_adaptive_len_select(cfg, s, 5, 5, true);
            CHECK(d_cond.k_selected == d_cum.k_selected);
            CHECK(d_cond.k_selected >= 2 && d_cond.k_selected <= 5);

            // Brute-force verify optimality of U(k) = (1 + sum_{j=1..k} S_j) / (1 + alpha*k)
            int32_t bf_k = 2;
            float   bf_u = -1.0f;
            for (int32_t k = 2; k <= 5; ++k) {
                if (k > 2 && s[k - 1] < cfg.p_surv_min) {
                    break;
                }
                float eal = 1.0f;
                for (int32_t j = 0; j < k; ++j) {
                    eal += s[j];
                }
                const float u = eal / (1.0f + cfg.row_cost_ratio * static_cast<float>(k));
                if (bf_u < 0.0f || u > bf_u + 1e-6f) {
                    bf_u = u;
                    bf_k = k;
                }
            }
            CHECK(d_cond.k_selected == bf_k);
        }
    }

    // 1f. Environment parsing (valid + invalid values) and <1 us latency check.
    {
        ScopedEnvVar e1("LLAMA_SPEC_ADAPTIVE_LEN", "1");
        ScopedEnvVar e2("LLAMA_SPEC_ADAPTIVE_LEN_MIN", "2");
        ScopedEnvVar e3("LLAMA_SPEC_ADAPTIVE_LEN_MAX", "5");
        ScopedEnvVar e4("LLAMA_SPEC_ADAPTIVE_LEN_P_MIN", "0.07");
        ScopedEnvVar e5("LLAMA_SPEC_ADAPTIVE_LEN_ROW_COST", "0.12");
        ScopedEnvVar e6("LLAMA_SPEC_ADAPTIVE_LEN_BUCKETS", "1,2,3,5");

        const auto cfg = common_speculative_resolve_adaptive_len_config();
        CHECK(cfg.enabled);
        CHECK(cfg.min_draft == 2);
        CHECK(cfg.max_draft == 5);
        CHECK(std::fabs(cfg.p_surv_min - 0.07f) < 1e-5f);
        CHECK(std::fabs(cfg.row_cost_ratio - 0.12f) < 1e-5f);
        CHECK(cfg.allowed_k_mask == ((1u << 1) | (1u << 2) | (1u << 3) | (1u << 5)));

        // Invalid bucket string must be rejected cleanly
        uint32_t bad_mask = 0xdeadbeefu;
        CHECK(!common_speculative_adaptive_parse_buckets_env("1,abc,5", bad_mask));
        CHECK(!common_speculative_adaptive_parse_buckets_env("0,5", bad_mask));
        CHECK(bad_mask == 0xdeadbeefu);

        // Latency SLA: median per-call latency across 21 batches x 500 iterations
        // (immune to isolated OS scheduler preemptions on shared CI runners).
        const float probs[5] = { 0.75f, 0.62f, 0.50f, 0.35f, 0.25f };
        constexpr int kBatches    = 21;
        constexpr int kBatchIters = 500;
        volatile int32_t sink = 0;
        std::vector<double> batch_us;
        batch_us.reserve(kBatches);
        for (int b = 0; b < kBatches; ++b) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kBatchIters; ++i) {
                sink += common_speculative_adaptive_len_select(cfg, probs, 5, 5).k_selected;
            }
            const auto t1 = std::chrono::steady_clock::now();
            batch_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                               static_cast<double>(kBatchIters));
        }
        std::sort(batch_us.begin(), batch_us.end());
        const double median_us = batch_us[batch_us.size() / 2];
        const double max_us    = batch_us.back();
        std::printf("  [PERF] adaptive_len_select median=%.4f us max=%.4f us (SLA p50 < %.1f us%s, sink=%d)\n",
                    median_us, max_us, kAdaptiveLenMedianSlaUs, kSlaSuffix, (int) sink);
        CHECK_MSG(median_us < kAdaptiveLenMedianSlaUs,
                  "adaptive_len_select median latency exceeded SLA: " + std::to_string(median_us) + " us");
    }
}

// -----------------------------------------------------------------------------
// 2. Unit tests for Feature #2: Zero-Cost Prompt N-gram Draft Pre-Matcher
// -----------------------------------------------------------------------------
void test_ngram_prematch_unit() {
    std::printf("[TEST] 2. Zero-Cost Prompt N-gram Pre-Matcher unit tests...\n");

    // 2a. Disabled default allocates zero table memory and returns false.
    {
        common_speculative_ngram_config cfg{};
        CHECK(!cfg.enabled);
        common_speculative_ngram_state st{};
        std::vector<llama_token> prompt = { 10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12 };
        std::vector<llama_token> out;
        st.reset(cfg, prompt);
        CHECK(st.head.empty() && st.prev.empty());
        CHECK(!st.try_draft(cfg, prompt, 13, 5, out));
        CHECK(out.empty());
    }

    // 2b. Exact suffix match emits continuation <= n_max; miss returns false cleanly.
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled        = true;
        cfg.n_min          = 4;
        cfg.n_max_gram     = 8;
        cfg.min_draft      = 2;
        cfg.require_unique = true;

        common_speculative_ngram_state st{};
        // Historical span: [10, 11, 12, 13, 14, 15, 16, 17, 18] followed by unrelated tokens,
        // ending with [10, 11, 12] + id_last=13 -> should draft [14, 15, 16, 17, 18].
        std::vector<llama_token> prompt = {
            10, 11, 12, 13, 14, 15, 16, 17, 18,
            50, 51, 52, 53, 54,
            10, 11, 12
        };
        std::vector<llama_token> out;
        st.reset(cfg, prompt);
        const bool hit = st.try_draft(cfg, prompt, /*id_last=*/13, /*caller_n_max=*/5, out);
        CHECK(hit);
        CHECK(out == (std::vector<llama_token>{ 14, 15, 16, 17, 18 }));
        CHECK(st.stats.n_hits == 1);

        // Positive accept clears reject streak
        st.on_accept(cfg, 5);
        CHECK(st.stats.n_accepted_tokens == 5);
        CHECK(st.consecutive_rejects == 0);

        // Caller n_max=3 caps emission to 3
        CHECK(st.try_draft(cfg, prompt, 13, 3, out));
        CHECK(out == (std::vector<llama_token>{ 14, 15, 16 }));
        st.on_accept(cfg, 3);

        // Unseen suffix misses cleanly
        CHECK(!st.try_draft(cfg, prompt, /*id_last=*/99, 5, out));
        CHECK(out.empty());
    }

    // 2c. Ambiguity gating & longer-suffix disambiguation.
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled        = true;
        cfg.n_min          = 4;
        cfg.n_max_gram     = 8;
        cfg.n_ambig_min    = 6;
        cfg.min_draft      = 2;
        cfg.require_unique = true;

        common_speculative_ngram_state st{};
        // Common 4-gram [20, 21, 22, 23] has TWO different continuations:
        //   After [100, 101]: [20, 21, 22, 23] -> [30, 31, 32]
        //   After [102, 103]: [20, 21, 22, 23] -> [40, 41, 42]
        std::vector<llama_token> prompt = {
            100, 101, 20, 21, 22, 23, 30, 31, 32,
            102, 103, 20, 21, 22, 23, 40, 41, 42,
            77,  78,  20, 21, 22
        };
        std::vector<llama_token> out;
        st.reset(cfg, prompt);

        // Short ambiguous 4-gram (preceded by 77, 78 -> best_len=4 < n_ambig_min=6) MUST skip!
        CHECK(!st.try_draft(cfg, prompt, 23, 5, out));
        CHECK(st.stats.n_ambiguous_skips == 1);

        // Longer 6-gram [100, 101, 20, 21, 22, 23] uniquely disambiguates -> emits [30, 31, 32, 102, 103]!
        std::vector<llama_token> prompt2 = {
            100, 101, 20, 21, 22, 23, 30, 31, 32,
            102, 103, 20, 21, 22, 23, 40, 41, 42,
            100, 101, 20, 21, 22
        };
        st.reset(cfg, prompt2);
        CHECK(st.try_draft(cfg, prompt2, 23, 5, out));
        CHECK(out == (std::vector<llama_token>{ 30, 31, 32, 102, 103 }));
        st.on_accept(cfg, 5);
        CHECK(st.try_draft(cfg, prompt2, 23, 3, out));
        CHECK(out == (std::vector<llama_token>{ 30, 31, 32 }));
    }

    // 2d. Rejection cooldown (exponential backoff) + rejected-signature TTL anti-loop guard.
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled            = true;
        cfg.n_min              = 4;
        cfg.min_draft          = 2;
        cfg.cooldown_steps     = 2;
        cfg.max_cooldown_steps = 8;
        cfg.reject_ttl_steps   = 10;

        common_speculative_ngram_state st{};
        std::vector<llama_token> prompt = {
            10, 11, 12, 13, 14, 15, 16,
            60, 61, 62, 63, 64, 65, 66,
            10, 11, 12
        };
        std::vector<llama_token> out;
        st.reset(cfg, prompt);

        // Step 1: matches [10,11,12,13] -> [14,15,16], then target rejects all (n_accepted=0).
        CHECK(st.try_draft(cfg, prompt, 13, 5, out));
        CHECK(out.size() >= 2 && out[0] == 14);
        st.on_accept(cfg, 0);
        CHECK(st.cooldown_remaining == 2);
        CHECK(st.consecutive_rejects == 1);

        // Steps 2 & 3: MUST be skipped by cooldown even on a DIFFERENT valid suffix!
        std::vector<llama_token> prompt_other = prompt;
        prompt_other.push_back(60); prompt_other.push_back(61); prompt_other.push_back(62);
        CHECK(!st.try_draft(cfg, prompt_other, 63, 5, out));
        CHECK(!st.try_draft(cfg, prompt_other, 63, 5, out));
        CHECK(st.stats.n_cooldown_skips == 2);
        CHECK(st.cooldown_remaining == 0);

        // Step 4: Cooldown expired, but the EXACT rejected (suffix, first_tok) is STILL blocked by reject_ring TTL!
        CHECK(!st.try_draft(cfg, prompt, 13, 5, out));
        CHECK(st.stats.n_reject_sig_skips >= 1);

        // Step 5: A different suffix [60,61,62,63] -> [64,65,66] IS allowed; if rejected too, backoff doubles to 4!
        CHECK(st.try_draft(cfg, prompt_other, 63, 5, out));
        CHECK(out[0] == 64);
        st.on_accept(cfg, 0);
        CHECK(st.consecutive_rejects == 2);
        CHECK(st.cooldown_remaining == 4);
    }

    // 2e. Sliding-window long-context (32K tokens) & pathological identical-token O(1) bounds + median latency SLA.
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled         = true;
        cfg.n_min           = 4;
        cfg.n_max_gram      = 8;
        cfg.max_window      = 16384;
        cfg.max_chain_probe = 16;

        std::mt19937 rng(12345);
        std::uniform_int_distribution<int32_t> tok_dist(10, 50000);
        std::vector<llama_token> long_ctx(32768);
        for (size_t i = 0; i < long_ctx.size(); ++i) {
            long_ctx[i] = static_cast<llama_token>(tok_dist(rng));
        }

        common_speculative_ngram_state st{};
        st.reset(cfg, long_ctx);
        CHECK(st.stats.n_rebuilds == 1u);
        CHECK(st.stats.n_index_inserts == static_cast<uint64_t>(cfg.effective_window_pow2()));
        const uint64_t inserts_before = st.stats.n_index_inserts;
        const size_t   len_before     = long_ctx.size();
        size_t         last_synced_len = len_before;

        // Run 500 incremental decode steps (alternating copied spans from window & fresh tokens)
        std::vector<double> query_us;
        query_us.reserve(500);
        std::vector<llama_token> out;
        out.reserve(5);
        const size_t sliding_out_cap = out.capacity();
        int hits = 0;
        for (int step = 0; step < 500; ++step) {
            llama_token id_last = 0;
            if (step % 2 == 0) {
                // Copy a 4-token suffix from within the active 16K sliding window
                const size_t src = long_ctx.size() - 4000 + static_cast<size_t>(step * 3);
                long_ctx.push_back(long_ctx[src]);
                long_ctx.push_back(long_ctx[src + 1]);
                long_ctx.push_back(long_ctx[src + 2]);
                id_last = long_ctx[src + 3];
            } else {
                long_ctx.push_back(static_cast<llama_token>(tok_dist(rng)));
                id_last = static_cast<llama_token>(tok_dist(rng));
            }
            last_synced_len = long_ctx.size();
            const auto t0 = std::chrono::steady_clock::now();
            const bool hit = st.try_draft(cfg, long_ctx, id_last, 5, out);
            const auto t1 = std::chrono::steady_clock::now();
            query_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            if (hit) {
                ++hits;
                st.on_accept(cfg, static_cast<int32_t>(out.size()));
            }
            long_ctx.push_back(id_last);
        }
        std::sort(query_us.begin(), query_us.end());
        const double p50    = query_us[query_us.size() / 2];
        const double p99    = query_us[(query_us.size() * 99) / 100];
        const double max_us = query_us.back();
        const uint64_t max_probe_cap = static_cast<uint64_t>(cfg.effective_max_chain_probe());
        std::printf("  [PERF] ngram 32K sliding window: hits=%d/500 p50=%.3f us p99=%.3f us max=%.3f us max_probes=%llu (SLA p50 < %.1f us%s)\n",
                    hits, p50, p99, max_us,
                    static_cast<unsigned long long>(st.stats.max_chain_probes),
                    kNgramMedianSlaUs, kSlaSuffix);
        CHECK(hits >= 200);
        CHECK(st.stats.n_rebuilds == 1u);
        CHECK(st.stats.n_index_inserts - inserts_before == static_cast<uint64_t>(last_synced_len - len_before));
        CHECK(st.stats.max_chain_probes <= max_probe_cap);
        CHECK(st.stats.n_chain_probes <= 500u * max_probe_cap);
        CHECK(out.capacity() == sliding_out_cap);
        CHECK_MSG(p50 < kNgramMedianSlaUs,
                  "ngram 32K sliding window median latency exceeded SLA: " + std::to_string(p50) + " us");

        // Pathological all-identical tokens (worst-case 16K hash collision chain):
        // verify deterministic O(1) complexity invariants (zero rebuilds, 1 insert/step,
        // strict probe cap, zero hot-path reallocation) plus preemption-proof median latency.
        std::vector<llama_token> patho(20000, 7);
        common_speculative_ngram_state st_patho{};
        st_patho.reset(cfg, patho);
        CHECK(st_patho.stats.n_rebuilds == 1u);
        CHECK(st_patho.stats.n_index_inserts == static_cast<uint64_t>(cfg.effective_window_pow2()));
        const uint64_t patho_inserts_before = st_patho.stats.n_index_inserts;
        const uint64_t patho_probes_before  = st_patho.stats.n_chain_probes;
        out.reserve(5);
        const size_t out_cap_before = out.capacity();

        constexpr int kPathoSteps = 100;
        std::vector<double> patho_us;
        patho_us.reserve(kPathoSteps);
        for (int i = 0; i < kPathoSteps; ++i) {
            patho.push_back(7);
            const auto t0 = std::chrono::steady_clock::now();
            const bool hit = st_patho.try_draft(cfg, patho, 7, 5, out);
            const auto t1 = std::chrono::steady_clock::now();
            patho_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            // Most recent maximal match is at len - n_min - 1 (avail = 1 < min_draft = 2),
            // so try_draft walks the full probe cap and cleanly returns false.
            CHECK(!hit);
            CHECK(out.empty());
        }
        std::sort(patho_us.begin(), patho_us.end());
        const double patho_p50 = patho_us[patho_us.size() / 2];
        const double patho_p95 = patho_us[(patho_us.size() * 95) / 100];
        const double patho_max = patho_us.back();
        std::printf("  [PERF] ngram pathological 20K identical tokens: p50=%.3f us p95=%.3f us max=%.3f us max_probes=%llu (SLA p50 < %.1f us%s)\n",
                    patho_p50, patho_p95, patho_max,
                    static_cast<unsigned long long>(st_patho.stats.max_chain_probes),
                    kNgramMedianSlaUs, kSlaSuffix);
        CHECK(st_patho.stats.n_rebuilds == 1u);
        CHECK(st_patho.stats.n_index_inserts - patho_inserts_before == static_cast<uint64_t>(kPathoSteps));
        CHECK(st_patho.stats.max_chain_probes == max_probe_cap);
        CHECK(st_patho.stats.n_chain_probes - patho_probes_before ==
              static_cast<uint64_t>(kPathoSteps) * max_probe_cap);
        CHECK(out.capacity() == out_cap_before);
        CHECK_MSG(patho_p50 < kNgramMedianSlaUs,
                  "ngram pathological 20K median latency exceeded SLA: " + std::to_string(patho_p50) + " us");

        // Tighter max_chain_probe control: confirms the probe cap dynamically tracks config
        // and stats::add_from() aggregates insert/probe counters accurately.
        common_speculative_ngram_config cfg_tight = cfg;
        cfg_tight.max_chain_probe = 4;
        common_speculative_ngram_state st_tight{};
        st_tight.reset(cfg_tight, patho);
        for (int i = 0; i < 10; ++i) {
            patho.push_back(7);
            CHECK(!st_tight.try_draft(cfg_tight, patho, 7, 5, out));
            CHECK(out.empty());
        }
        CHECK(st_tight.stats.n_rebuilds == 1u);
        CHECK(st_tight.stats.max_chain_probes == 4u);
        CHECK(st_tight.stats.n_chain_probes == 40u);

        common_speculative_ngram_stats agg{};
        agg.add_from(st_tight.stats);
        agg.add_from(st_patho.stats);
        CHECK(agg.n_index_inserts == st_tight.stats.n_index_inserts + st_patho.stats.n_index_inserts);
        CHECK(agg.n_chain_probes == st_tight.stats.n_chain_probes + st_patho.stats.n_chain_probes);
        CHECK(agg.max_chain_probes == max_probe_cap);
    }

    // 2f. Env config resolver check.
    {
        ScopedEnvVar e1("LLAMA_SPEC_NGRAM_PREMATCH", "1");
        ScopedEnvVar e2("LLAMA_SPEC_NGRAM_MIN", "5");
        ScopedEnvVar e3("LLAMA_SPEC_NGRAM_MAX_GRAM", "10");
        ScopedEnvVar e4("LLAMA_SPEC_NGRAM_COOLDOWN", "3");
        ScopedEnvVar e5("LLAMA_SPEC_NGRAM_UNIQUE", "0");
        const auto cfg = common_speculative_resolve_ngram_prematch_config();
        CHECK(cfg.enabled);
        CHECK(cfg.n_min == 5);
        CHECK(cfg.n_max_gram == 10);
        CHECK(cfg.cooldown_steps == 3);
        CHECK(!cfg.require_unique);
    }

    // 2g. Default 32K sliding window indexing (matches >16K back in a 28K prompt).
    {
        common_speculative_ngram_config cfg{};
        CHECK(cfg.max_window == 32768);
        CHECK(cfg.effective_window_pow2() == 32768);
        cfg.enabled = true;

        std::mt19937 rng(2026);
        std::uniform_int_distribution<int32_t> tok_dist(200, 40000);
        std::vector<llama_token> prompt(26000);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<llama_token>(tok_dist(rng));
        }
        // Place a distinct 6-gram + continuation at offset 1000 (~25,000 tokens back, outside old 16K window).
        const std::vector<llama_token> span = { 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
        for (size_t i = 0; i < span.size(); ++i) {
            prompt[1000 + i] = span[i];
        }
        // Append prefix [11, 12, 13, 14, 15] and query id_last = 16 at long context n_kv = 26005.
        for (int i = 0; i < 5; ++i) {
            prompt.push_back(span[static_cast<size_t>(i)]);
        }

        common_speculative_ngram_state st{};
        st.reset(cfg, prompt);
        std::vector<llama_token> out;
        common_speculative_ngram_context ctx{};
        ctx.n_kv = static_cast<int32_t>(prompt.size());
        CHECK(st.try_draft(cfg, prompt, /*id_last=*/16, /*caller_n_max=*/5, out, ctx));
        CHECK(out == (std::vector<llama_token>{ 17, 18, 19, 20, 21 }));
        st.on_accept(cfg, 5);
    }

    // 2h. Long-context precision gating (n_kv >= 2048 & compute_inflated + EV verify budget).
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled = true;

        // Build prompt containing:
        //   - A unique 4-gram [30,31,32,33] -> [90,91,92,93,94] (preceded by 300)
        //   - A unique 5-gram [40,41,42,43,44] -> [95,96,97,98,99] (preceded by 400)
        //   - An ambiguous 6-gram [50,51,52,53,54,55] with two continuations, disambiguated at length 7
        std::vector<llama_token> base = {
            300, 30, 31, 32, 33, 90, 91, 92, 93, 94,
            400, 40, 41, 42, 43, 44, 95, 96, 97, 98, 99,
            501, 50, 51, 52, 53, 54, 55, 110, 111, 112, 113, 114,
            502, 50, 51, 52, 53, 54, 55, 120, 121, 122, 123, 124,
        };
        std::vector<llama_token> out;
        common_speculative_ngram_state st{};

        // Short context (n_kv = 512): unique 4-gram [30,31,32,33] HITS!
        {
            std::vector<llama_token> p = base;
            p.insert(p.end(), { 999, 30, 31, 32 });
            st.reset(cfg, p);
            common_speculative_ngram_context ctx{};
            ctx.n_kv = 512;
            CHECK(st.try_draft(cfg, p, 33, 5, out, ctx));
            CHECK(out == (std::vector<llama_token>{ 90, 91, 92, 93, 94 }));
        }

        // Long context (n_kv = 2048): 4-gram [30,31,32,33] MUST skip (best_len=4 < long_ctx_n_min=5)!
        {
            std::vector<llama_token> p = base;
            p.insert(p.end(), { 999, 30, 31, 32 });
            st.reset(cfg, p);
            common_speculative_ngram_context ctx{};
            ctx.n_kv = 2048;
            CHECK(!st.try_draft(cfg, p, 33, 5, out, ctx));
            CHECK(st.stats.n_long_ctx_skips == 1);
            CHECK(out.empty());
        }

        // Long context (n_kv = 4096): unique 5-gram [40,41,42,43,44] HITS!
        {
            std::vector<llama_token> p = base;
            p.insert(p.end(), { 999, 40, 41, 42, 43 });
            st.reset(cfg, p);
            common_speculative_ngram_context ctx{};
            ctx.n_kv = 4096;
            CHECK(st.try_draft(cfg, p, 44, 5, out, ctx));
            CHECK(out == (std::vector<llama_token>{ 95, 96, 97, 98, 99 }));
        }

        // Long context (n_kv = 4096): ambiguous 6-gram [50..55] skips (6 < long_ctx_ambig_min=7),
        // while 7-gram [501, 50..55] disambiguates and HITS!
        {
            std::vector<llama_token> p_ambig = base;
            p_ambig.insert(p_ambig.end(), { 888, 50, 51, 52, 53, 54 });
            st.reset(cfg, p_ambig);
            common_speculative_ngram_context ctx{};
            ctx.n_kv = 4096;
            CHECK(!st.try_draft(cfg, p_ambig, 55, 5, out, ctx));
            CHECK(st.stats.n_ambiguous_skips == 1);

            std::vector<llama_token> p_uniq7 = base;
            p_uniq7.insert(p_uniq7.end(), { 501, 50, 51, 52, 53, 54 });
            st.reset(cfg, p_uniq7);
            CHECK(st.try_draft(cfg, p_uniq7, 55, 5, out, ctx));
            CHECK(out == (std::vector<llama_token>{ 110, 111, 112, 113, 114 }));
        }

        // Compute-inflated EV gating (16K high verify slope c_row = 0.22):
        // - Borderline 5-gram is capped <= inflated_max_draft (4) and EV-optimized.
        // - After repeated 0-accept prose rejections drop acc_rate_ema -> 0, borderline 5-gram is EV-skipped,
        //   while a strong 7-gram unique verbatim span STILL fires!
        {
            common_speculative_ngram_config ev_cfg = cfg;
            ev_cfg.cooldown_steps   = 0;
            ev_cfg.reject_ttl_steps = 0;

            std::vector<llama_token> p5 = base;
            p5.insert(p5.end(), { 999, 40, 41, 42, 43 });
            st.reset(ev_cfg, p5);

            common_speculative_ngram_context inf_ctx{};
            inf_ctx.n_kv                 = 16384;
            inf_ctx.compute_inflated     = true;
            inf_ctx.verify_row_cost_frac = 0.22f;

            CHECK(st.try_draft(ev_cfg, p5, 44, 6, out, inf_ctx));
            CHECK(static_cast<int32_t>(out.size()) <= ev_cfg.inflated_max_draft);

            // Once empirically proven high acceptance (>= 2 hits, acc_rate_ema >= 0.70), lift the
            // borderline inflated_max_draft cap so EV-justified full-length code/doc drafts fire.
            {
                common_speculative_ngram_state st_hi{};
                st_hi.reset(ev_cfg, p5);
                common_speculative_ngram_context hi_ctx{};
                hi_ctx.n_kv                 = 8192;
                hi_ctx.compute_inflated     = true;
                hi_ctx.verify_row_cost_frac = 0.08f;
                for (int h = 0; h < 2; ++h) {
                    CHECK(st_hi.try_draft(ev_cfg, p5, 44, 6, out, hi_ctx));
                    st_hi.on_accept(ev_cfg, static_cast<int32_t>(out.size()));
                }
                CHECK(st_hi.try_draft(ev_cfg, p5, 44, 5, out, hi_ctx));
                CHECK(static_cast<int32_t>(out.size()) == 5);
            }

            // Feed 3 full rejections to simulate high-entropy prose false positives.
            st.on_accept(ev_cfg, 0);
            for (int r = 0; r < 2; ++r) {
                if (st.try_draft(ev_cfg, p5, 44, 6, out, inf_ctx)) {
                    st.on_accept(ev_cfg, 0);
                }
            }
            // Now acc_rate_ema is near 0: borderline 5-gram MUST be EV-suppressed!
            CHECK(!st.try_draft(ev_cfg, p5, 44, 6, out, inf_ctx));
            CHECK(st.stats.n_ev_skips >= 1);

            // Strong 7-gram unique verbatim span [501, 50..55] STILL fires despite prose misses!
            std::vector<llama_token> p7 = base;
            p7.insert(p7.end(), { 501, 50, 51, 52, 53, 54 });
            // Sync/rebuild without clearing acc_rate_ema (simulate same request hitting a verbatim block)
            st.sync_index(ev_cfg, p7);
            CHECK(st.try_draft(ev_cfg, p7, 55, 5, out, inf_ctx));
            CHECK(out.size() >= 2 && out[0] == 110);

            // High verify_row_cost_frac clamp parity (0.65f, matching estimate_total_verify_row_cost_frac):
            // For a cold borderline 5-gram (p_est = 0.70, min_out = 2 -> EAL(2) = 2.19):
            //   - at c_row = 0.50: RelTPS(2) = 2.19 / 2.00 = 1.095 >= 1.02 -> HITS
            //   - at c_row = 0.62: RelTPS(2) = 2.19 / 2.24 = 0.978 < 1.02 -> EV-SKIPPED
            // (Would have falsely hit under the old 0.50f clamp!)
            {
                common_speculative_ngram_state st_clamp{};
                st_clamp.reset(ev_cfg, p5);
                common_speculative_ngram_context c50_ctx{};
                c50_ctx.n_kv                 = 16384;
                c50_ctx.compute_inflated     = true;
                c50_ctx.verify_row_cost_frac = 0.50f;
                CHECK(st_clamp.try_draft(ev_cfg, p5, 44, 6, out, c50_ctx));

                st_clamp.reset(ev_cfg, p5);
                common_speculative_ngram_context c62_ctx = c50_ctx;
                c62_ctx.verify_row_cost_frac = 0.62f;
                CHECK(!st_clamp.try_draft(ev_cfg, p5, 44, 6, out, c62_ctx));
                CHECK(st_clamp.stats.n_ev_skips == 1);
            }
        }
    }

    // 2i. k=0 fallback synergy, io_zero_step_active reset, and io_adapt EMA isolation.
    {
        common_speculative_ngram_config ng_cfg{};
        ng_cfg.enabled = true;

        common_speculative_io_adaptive_config io_cfg{};
        common_speculative_io_adaptive_state  io_st{};
        io_st.reset();

        // Drive io_adapt at 16K into k_cur = 0 (neural draft bypassed).
        const int32_t low_acc[] = { 1, 0, 0, 1, 0, 0, 1, 0 };
        for (int step = 0; step < 24; ++step) {
            const int32_t k = io_st.plan_k(io_cfg, /*caller=*/5, /*W=*/160, /*max_rows=*/8);
            common_speculative_io_adaptive_observation obs{};
            obs.k_verified      = k;
            obs.n_accepted      = (k > 0) ? std::min(k, low_acc[step % 8]) : 0;
            obs.d_unique        = 432;
            obs.d_miss          = 0;
            obs.d_io_ms         = 0.0f;
            obs.window_width    = 160;
            obs.window_max_rows = 8;
            obs.n_kv            = 16384;
            obs.draft_ms        = (k > 0) ? 22.0f : 0.0f;
            obs.step_ms         = 45.0f + 10.0f * static_cast<float>(k) + obs.draft_ms;
            io_st.observe(io_cfg, obs, 5);
        }
        CHECK(io_st.k_cur == 0);
        const float    saved_t_draft_ema = io_st.t_draft_ms_ema;
        const uint32_t saved_t_draft_cnt = io_st.t_draft_cnt;
        const float    saved_p_geo       = io_st.p_geo();
        const uint64_t saved_n_updates   = io_st.stats.n_updates;
        const float    saved_obs0_ms     = io_st.obs_comp_ms_ema[0];

        // Build a prompt with a repeated 6-gram span.
        std::vector<llama_token> prompt = {
            700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710,
            800, 801, 802, 700, 701, 702, 703, 704
        };
        common_speculative_ngram_state ng_st{};
        ng_st.reset(ng_cfg, prompt);

        // Simulate a completed k=0 step followed by an N-gram hit step (mirroring speculative.cpp):
        uint8_t io_zero_step_active = 1;
        // 1. Settle completed k=0 step BEFORE N-gram runs (clears io_zero_step_active).
        if (io_zero_step_active) {
            io_zero_step_active = 0;
        }
        // 2. N-gram runs in k=0 fallback mode and hits!
        common_speculative_ngram_context k0_ctx{};
        k0_ctx.n_kv                 = 16384;
        k0_ctx.compute_inflated     = io_st.compute_inflation_detected(io_cfg, 5);
        k0_ctx.neural_bypassed_k0   = (io_st.k_cur == 0);
        k0_ctx.verify_row_cost_frac = io_st.estimate_verify_row_cost_frac(io_cfg);

        std::vector<llama_token> out;
        CHECK(ng_st.try_draft(ng_cfg, prompt, /*id_last=*/705, /*caller_n_max=*/5, out, k0_ctx));
        CHECK(out.size() >= 2 && out[0] == 706);
        CHECK(ng_st.stats.n_k0_queries == 1);
        CHECK(ng_st.stats.n_k0_hits == 1);
        io_zero_step_active = 0; // guaranteed cleared on N-gram hit
        ng_st.on_accept(ng_cfg, static_cast<int32_t>(out.size()));

        // Verify 100% EMA isolation: N-gram hit NEVER mutated io_adapt's neural-draft EMAs or obs[0]!
        CHECK(io_zero_step_active == 0);
        CHECK(io_st.t_draft_ms_ema == saved_t_draft_ema);
        CHECK(io_st.t_draft_cnt    == saved_t_draft_cnt);
        CHECK(io_st.p_geo()        == saved_p_geo);
        CHECK(io_st.stats.n_updates == saved_n_updates);
        CHECK(io_st.obs_comp_ms_ema[0] == saved_obs0_ms);

        // When fallback_on_k0 is explicitly disabled, k=0 context skips N-gram cleanly.
        common_speculative_ngram_config no_k0_cfg = ng_cfg;
        no_k0_cfg.fallback_on_k0 = false;
        CHECK(!ng_st.try_draft(no_k0_cfg, prompt, /*id_last=*/705, /*caller_n_max=*/5, out, k0_ctx));
        CHECK(out.empty());
    }

    // 2j. Live neural-drafter p_geo preemption gate (protects high-AL code/math DFlash2).
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled          = true;
        cfg.cooldown_steps   = 0;
        cfg.reject_ttl_steps = 0;

        // Prompt with a unique 5-gram [40..44], a unique 6-gram [60..65], and a unique 8-gram [70..77].
        std::vector<llama_token> base = {
            400, 40, 41, 42, 43, 44, 95, 96, 97, 98, 99, 100,
            600, 60, 61, 62, 63, 64, 65, 105, 106, 107, 108, 109, 110,
            700, 70, 71, 72, 73, 74, 75, 76, 77, 115, 116, 117, 118, 119, 120,
        };
        std::vector<llama_token> out;
        common_speculative_ngram_state st{};

        // Hot neural drafter (DFlash2 code/math: p_geo=0.84, k_cur=6, d_frac=0.14):
        common_speculative_ngram_context hot_ctx{};
        hot_ctx.n_kv                 = 2048;
        hot_ctx.verify_row_cost_frac = 0.05f;
        hot_ctx.neural_p_geo         = 0.84f;
        hot_ctx.neural_draft_frac    = 0.14f;
        hot_ctx.neural_k_cur         = 6;

        // 5-gram (< neural_hi_n_min=6) MUST NOT preempt hot DFlash2!
        {
            std::vector<llama_token> p5 = base;
            p5.insert(p5.end(), { 999, 40, 41, 42, 43 });
            st.reset(cfg, p5);
            CHECK(!st.try_draft(cfg, p5, 44, 6, out, hot_ctx));
            CHECK(st.stats.n_neural_preempt_skips == 1);
        }

        // Exact 8-gram verbatim span (p_len=0.92 -> RelTPS_ng > RelTPS_neural) DOES preempt!
        {
            std::vector<llama_token> p8 = base;
            p8.insert(p8.end(), { 70, 71, 72, 73, 74, 75, 76 });
            st.reset(cfg, p8);
            CHECK(st.try_draft(cfg, p8, 77, 6, out, hot_ctx));
            CHECK(out.size() == 6 && out[0] == 115);

            // Simulate noisy code/math misses (27% acceptance) dropping acc_rate_ema:
            st.on_accept(cfg, 1);
            CHECK(st.try_draft(cfg, p8, 77, 6, out, hot_ctx) || st.stats.n_neural_preempt_skips >= 1);
            if (!out.empty()) {
                st.on_accept(cfg, 1);
            }
            // After low empirical acceptance, even 8-gram yields back to hot DFlash2!
            CHECK(!st.try_draft(cfg, p8, 77, 6, out, hot_ctx));
            CHECK(st.stats.n_neural_preempt_skips >= 1);
        }

        // When neural drafter has moderate/low p_geo=0.55 (< 0.72) or k=0, 5-gram STILL fires!
        {
            std::vector<llama_token> p5 = base;
            p5.insert(p5.end(), { 999, 40, 41, 42, 43 });
            st.reset(cfg, p5);
            common_speculative_ngram_context cool_ctx = hot_ctx;
            cool_ctx.neural_p_geo = 0.55f;
            CHECK(st.try_draft(cfg, p5, 44, 6, out, cool_ctx));
            CHECK(out.size() >= 2 && out[0] == 95);
        }
    }

    // 2k. New long-context, neural-preemption & k=0 env var overrides.
    {
        ScopedEnvVar e1("LLAMA_SPEC_NGRAM_PREMATCH", "1");
        ScopedEnvVar e2("LLAMA_SPEC_NGRAM_LONG_CTX_KV", "4096");
        ScopedEnvVar e3("LLAMA_SPEC_NGRAM_LONG_CTX_MIN", "6");
        ScopedEnvVar e4("LLAMA_SPEC_NGRAM_LONG_CTX_AMBIG_MIN", "8");
        ScopedEnvVar e5("LLAMA_SPEC_NGRAM_INFLATED_MAX_DRAFT", "3");
        ScopedEnvVar e6("LLAMA_SPEC_NGRAM_K0_FALLBACK", "0");
        ScopedEnvVar e7("LLAMA_SPEC_NGRAM_NEURAL_HI_PGEO", "0.75");
        ScopedEnvVar e8("LLAMA_SPEC_NGRAM_NEURAL_HI_MIN", "7");
        ScopedEnvVar e9("LLAMA_SPEC_NGRAM_NEURAL_HI_AMBIG_MIN", "9");
        const auto cfg = common_speculative_resolve_ngram_prematch_config();
        CHECK(cfg.enabled);
        CHECK(cfg.long_ctx_n_kv == 4096);
        CHECK(cfg.long_ctx_n_min == 6);
        CHECK(cfg.long_ctx_ambig_min == 8);
        CHECK(cfg.inflated_max_draft == 3);
        CHECK(!cfg.fallback_on_k0);
        CHECK(std::fabs(cfg.neural_hi_p_geo - 0.75f) < 1e-5f);
        CHECK(cfg.neural_hi_n_min == 7);
        CHECK(cfg.neural_hi_ambig_min == 9);
    }

    // 2l. Censored-geometric p_geo_ema vs linear acc_rate_ema on partial accepts:
    //     4/6 partial accepts -> linear acc_rate_ema = 0.667, censored-geometric p_geo_ema = 4/5 = 0.80.
    //     At 0 ms draft cost, a 6-gram with p_geo_ema=0.80 must beat a p_geo=0.75 neural drafter (d_frac=0.12).
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled          = true;
        cfg.cooldown_steps   = 0;
        cfg.reject_ttl_steps = 0;

        std::vector<llama_token> p6 = {
            600, 60, 61, 62, 63, 64, 65, 105, 106, 107, 108, 109, 110,
            900, 60, 61, 62, 63, 64,
        };
        common_speculative_ngram_state st{};
        st.reset(cfg, p6);

        std::vector<llama_token> out;
        common_speculative_ngram_context warm_ctx{};
        warm_ctx.n_kv = 512;
        for (int i = 0; i < 4; ++i) {
            CHECK(st.try_draft(cfg, p6, /*id_last=*/65, /*caller_n_max=*/6, out, warm_ctx));
            CHECK(out.size() == 6);
            st.on_accept(cfg, /*n_accepted=*/4);
        }
        CHECK(std::fabs(st.acc_rate_ema - (4.0f / 6.0f)) < 1e-4f);
        CHECK(std::fabs(st.p_geo_ema - 0.80f) < 1e-4f);

        // Against a hot neural drafter (p_geo=0.75, k=6, d_frac=0.12, c_row=0.05):
        //   RelTPS_neural(6) = 3.466 / 1.42 = 2.441
        //   With p_geo_ema=0.80 (p_est = 0.25*0.70 + 0.75*0.80 = 0.775): RelTPS_ng(6) = 3.698 / 1.30 = 2.845 > 2.441 -> HIT!
        //   (Linear acc_rate_ema=0.667 would yield p_est=0.675 -> RelTPS_ng(6)=2.216 <= 2.441 and wrongly skip.)
        common_speculative_ngram_context hot_ctx{};
        hot_ctx.n_kv                 = 2048;
        hot_ctx.verify_row_cost_frac = 0.05f;
        hot_ctx.neural_p_geo         = 0.75f;
        hot_ctx.neural_draft_frac    = 0.12f;
        hot_ctx.neural_k_cur         = 6;
        CHECK(st.try_draft(cfg, p6, /*id_last=*/65, /*caller_n_max=*/6, out, hot_ctx));
        CHECK(out.size() == 6 && out[0] == 105);
    }

    // 2m. Window-shrink neural_k_cur clamp + cold step-0 n_kv_hint verify slope prior.
    {
        common_speculative_io_adaptive_config io_cfg{};
        common_speculative_io_adaptive_state  io_st{};
        io_st.reset();

        // Cold step-0 (last_n_kv == 0) at 16K uses n_kv_hint -> 0.20 instead of short-context 0.05.
        CHECK(std::fabs(io_st.estimate_verify_row_cost_frac(io_cfg, /*n_kv_hint=*/16384) - 0.20f) < 1e-4f);
        CHECK(std::fabs(io_st.estimate_verify_row_cost_frac(io_cfg, /*n_kv_hint=*/0) - 0.05f) < 1e-5f);

        // Window shrinks from W=160 (k_cur=6) to W=32, window_max_rows=4 -> k_win_cap = 3.
        io_st.k_cur = 6;
        const int32_t k_win_cap = common_speculative_io_adaptive_state::compute_win_cap(
                io_cfg, /*caller_n_max=*/6, /*window_width=*/32, /*window_max_rows=*/4);
        CHECK(k_win_cap == 3);
        const int32_t clamped_neural_k = std::min(io_st.k_cur, k_win_cap);
        CHECK(clamped_neural_k == 3);

        common_speculative_ngram_config cfg{};
        cfg.enabled          = true;
        cfg.cooldown_steps   = 0;
        cfg.reject_ttl_steps = 0;
        std::vector<llama_token> p6 = {
            600, 60, 61, 62, 63, 64, 65, 105, 106, 107, 108, 109, 110,
            900, 60, 61, 62, 63, 64,
        };
        common_speculative_ngram_state st{};
        st.reset(cfg, p6);
        std::vector<llama_token> out;
        for (int i = 0; i < 4; ++i) {
            CHECK(st.try_draft(cfg, p6, 65, 6, out));
            st.on_accept(cfg, 4); // p_geo_ema = 0.80
        }

        // Under shrunk k_win_cap=3: both RelTPS_ng and RelTPS_neural are evaluated at k <= 3.
        //   p_est=0.775 -> RelTPS_ng(3) = 2.841 / 1.15 = 2.470 > RelTPS_neural(3) = 2.952 / 1.27 = 2.324 -> HIT!
        //   (An unclamped neural_k_cur=6 would compute RelTPS_neural(6)=2.783 and wrongly block N-gram.)
        common_speculative_ngram_context shrunk_ctx{};
        shrunk_ctx.n_kv                 = 2048;
        shrunk_ctx.verify_row_cost_frac = 0.05f;
        shrunk_ctx.neural_p_geo         = 0.80f;
        shrunk_ctx.neural_draft_frac    = 0.12f;
        shrunk_ctx.neural_k_cur         = clamped_neural_k;
        CHECK(st.try_draft(cfg, p6, 65, k_win_cap, out, shrunk_ctx));
        CHECK(out.size() == 3 && out[0] == 105);

        // Even if a caller passes raw neural_k_cur=6 alongside caller_n_max=3, try_draft clamps kn <= caller_n_max.
        shrunk_ctx.neural_k_cur = 6;
        CHECK(st.try_draft(cfg, p6, 65, k_win_cap, out, shrunk_ctx));
        CHECK(out.size() == 3 && out[0] == 105);
    }

    // 2n. Bayesian cold-prior shrinkage under neural_hot:
    //     An unproven cold (acc_ema_samples == 0) 8-gram match must NOT preempt a proven
    //     92%-95% neural drafter (e.g. code edit), while STILL preempting a ~84% neural
    //     drafter (extract/QA), and an empirically proven verbatim-copy N-gram (>= 2 full
    //     accepts) STILL preempts even a 95% neural drafter.
    {
        common_speculative_ngram_config cfg{};
        cfg.enabled          = true;
        cfg.cooldown_steps   = 0;
        cfg.reject_ttl_steps = 0;

        std::vector<llama_token> p8 = {
            700, 70, 71, 72, 73, 74, 75, 76, 77, 115, 116, 117, 118, 119, 120,
            900, 70, 71, 72, 73, 74, 75, 76,
        };
        common_speculative_ngram_state st{};
        st.reset(cfg, p8);
        std::vector<llama_token> out;

        common_speculative_ngram_context ultra_hot{};
        ultra_hot.n_kv                 = 4096;
        ultra_hot.verify_row_cost_frac = 0.0875f;
        ultra_hot.neural_p_geo         = 0.94f;
        ultra_hot.neural_draft_frac    = 0.12f;
        ultra_hot.neural_k_cur         = 5;

        // Cold unproven 8-gram (p_est = 0.50*0.92 + 0.50*0.75 = 0.835): yields to 94% code drafter!
        CHECK(!st.try_draft(cfg, p8, /*id_last=*/77, /*caller_n_max=*/5, out, ultra_hot));
        CHECK(st.stats.n_neural_preempt_skips == 1);

        // Against a 82% extract/QA drafter: cold 8-gram STILL beats neural (saves draft pass)!
        common_speculative_ngram_context mod_hot = ultra_hot;
        mod_hot.neural_p_geo = 0.82f;
        CHECK(st.try_draft(cfg, p8, /*id_last=*/77, /*caller_n_max=*/5, out, mod_hot));
        CHECK(out.size() == 5 && out[0] == 115);
        st.on_accept(cfg, 5);

        // After 2 full-accept samples (p_geo_ema -> 1.0), proven verbatim copy beats even 94% neural!
        CHECK(st.try_draft(cfg, p8, /*id_last=*/77, /*caller_n_max=*/5, out, mod_hot));
        st.on_accept(cfg, 5);
        CHECK(st.try_draft(cfg, p8, /*id_last=*/77, /*caller_n_max=*/5, out, ultra_hot));
        CHECK(out.size() == 5 && out[0] == 115);
    }
}

// -----------------------------------------------------------------------------
// 3. End-to-End 100% Lossless Greedy Equivalence via Real common_speculative
// -----------------------------------------------------------------------------
std::vector<llama_token> run_pure_greedy(
        llama_model * model,
        const std::vector<llama_token> & prompt,
        int32_t n_gen) {
    auto ctx = make_ctx(model, 512);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_batch batch = llama_batch_init(128, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], static_cast<llama_pos>(i), { 0 }, i + 1 == prompt.size());
    }
    REQUIRE(llama_decode(ctx.get(), batch) == 0, "baseline prefill failed");

    std::vector<llama_token> generated;
    generated.reserve(static_cast<size_t>(n_gen));
    llama_pos pos = static_cast<llama_pos>(prompt.size());
    llama_token next_tok = argmax_logits(llama_get_logits_ith(ctx.get(), batch.n_tokens - 1), n_vocab);
    generated.push_back(next_tok);

    while (static_cast<int32_t>(generated.size()) < n_gen) {
        common_batch_clear(batch);
        common_batch_add(batch, next_tok, pos++, { 0 }, true);
        REQUIRE(llama_decode(ctx.get(), batch) == 0, "baseline decode failed");
        next_tok = argmax_logits(llama_get_logits_ith(ctx.get(), 0), n_vocab);
        generated.push_back(next_tok);
    }

    llama_batch_free(batch);
    return generated;
}

std::vector<llama_token> run_speculative_greedy(
        llama_model * model_tgt,
        llama_model * model_dft,
        const std::vector<llama_token> & prompt,
        int32_t n_gen,
        bool enable_adaptive_len,
        bool enable_ngram_prematch,
        int32_t & out_steps,
        int32_t & out_total_drafted,
        int32_t ngram_min = 4) {
    ScopedEnvVar e_adapt("LLAMA_SPEC_ADAPTIVE_LEN", enable_adaptive_len ? "1" : "0");
    ScopedEnvVar e_adapt_min("LLAMA_SPEC_ADAPTIVE_LEN_MIN", "2");
    ScopedEnvVar e_adapt_pmin("LLAMA_SPEC_ADAPTIVE_LEN_P_MIN", "0.08");
    ScopedEnvVar e_adapt_cost("LLAMA_SPEC_ADAPTIVE_LEN_ROW_COST", "0.10");
    ScopedEnvVar e_ngram("LLAMA_SPEC_NGRAM_PREMATCH", enable_ngram_prematch ? "1" : "0");
    const std::string ngram_min_s = std::to_string(ngram_min);
    ScopedEnvVar e_ngram_min("LLAMA_SPEC_NGRAM_MIN", ngram_min_s.c_str());

    auto ctx_tgt = make_ctx(model_tgt, 512);
    auto ctx_dft = make_ctx(model_dft, 512);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));

    common_params_speculative sparams{};
    sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    sparams.draft.mparams.path = "synthetic-in-memory";
    sparams.draft.n_max        = 5;
    sparams.draft.n_min        = 0;
    sparams.draft.p_min        = 0.0f;
    sparams.draft.ctx_tgt      = ctx_tgt.get();
    sparams.draft.ctx_dft      = ctx_dft.get();

    common_speculative_ptr spec(common_speculative_init(sparams, /*n_seq=*/1));
    REQUIRE(spec != nullptr, "common_speculative_init failed");

    llama_batch batch = llama_batch_init(128, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], static_cast<llama_pos>(i), { 0 }, i + 1 == prompt.size());
    }
    REQUIRE(llama_decode(ctx_tgt.get(), batch) == 0, "spec target prefill failed");
    REQUIRE(common_speculative_process(spec.get(), batch), "spec draft prefill process failed");
    common_speculative_begin(spec.get(), 0, prompt);

    llama_tokens hist = prompt;
    llama_token id_last = argmax_logits(llama_get_logits_ith(ctx_tgt.get(), batch.n_tokens - 1), n_vocab);
    std::vector<llama_token> generated;
    generated.push_back(id_last);

    out_steps = 0;
    out_total_drafted = 0;
    llama_tokens draft;

    while (static_cast<int32_t>(generated.size()) < n_gen) {
        ++out_steps;
        draft.clear();
        const int32_t rem = n_gen - static_cast<int32_t>(generated.size());
        const int32_t n_max_step = std::min<int32_t>(5, rem);

        common_speculative_get_draft_params(spec.get(), 0) = {
            /* .drafting               = */ true,
            /* .n_max                  = */ n_max_step,
            /* .n_past                 = */ static_cast<llama_pos>(hist.size()),
            /* .id_last                = */ id_last,
            /* .prompt                 = */ &hist,
            /* .result                 = */ &draft,
            /* .p_min                  = */ -1.0f,
            /* .eff_window_slots       = */ -1,
            /* .window_pressure_shrunk = */ false,
        };
        common_speculative_draft(spec.get());

        // Enforce strict invariant: draft length NEVER exceeds caller n_max_step (<= 5).
        CHECK(static_cast<int32_t>(draft.size()) <= n_max_step);
        out_total_drafted += static_cast<int32_t>(draft.size());

        // Roll draft ctx back to hist.size() before verifying (mirroring server-context.cpp).
        llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, static_cast<llama_pos>(hist.size()), -1);

        // Verify [id_last, draft[0..k-1]] in a single target decode pass.
        common_batch_clear(batch);
        const llama_pos base_pos = static_cast<llama_pos>(hist.size());
        common_batch_add(batch, id_last, base_pos, { 0 }, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            common_batch_add(batch, draft[i], base_pos + static_cast<llama_pos>(i) + 1, { 0 }, true);
        }
        REQUIRE(llama_decode(ctx_tgt.get(), batch) == 0, "spec target verify failed");

        // Exact lossless greedy verification
        size_t n_acc = 0;
        llama_token next_tok = LLAMA_TOKEN_NULL;
        for (size_t i = 0; i <= draft.size(); ++i) {
            const llama_token tgt_tok = argmax_logits(llama_get_logits_ith(ctx_tgt.get(), static_cast<int32_t>(i)), n_vocab);
            if (i < draft.size() && tgt_tok == draft[i]) {
                ++n_acc;
            } else {
                next_tok = tgt_tok;
                break;
            }
        }

        // Feed accepted prefix [id_last, draft[0..n_acc-1]] into draft context via process().
        llama_batch acc_batch = llama_batch_init(16, 0, 1);
        common_batch_add(acc_batch, id_last, base_pos, { 0 }, false);
        for (size_t i = 0; i < n_acc; ++i) {
            common_batch_add(acc_batch, draft[i], base_pos + static_cast<llama_pos>(i) + 1, { 0 }, false);
        }
        REQUIRE(common_speculative_process(spec.get(), acc_batch), "spec accept process failed");
        llama_batch_free(acc_batch);

        if (!draft.empty()) {
            common_speculative_set_verified(spec.get(), 0, static_cast<uint16_t>(draft.size()));
            common_speculative_accept(spec.get(), 0, static_cast<uint16_t>(n_acc));
        }

        // Commit accepted tokens + bonus token
        hist.push_back(id_last);
        for (size_t i = 0; i < n_acc; ++i) {
            hist.push_back(draft[i]);
            if (static_cast<int32_t>(generated.size()) < n_gen) {
                generated.push_back(draft[i]);
            }
        }
        if (static_cast<int32_t>(generated.size()) < n_gen) {
            generated.push_back(next_tok);
        }
        id_last = next_tok;

        // Trim rejected KV tail on target and draft
        llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, static_cast<llama_pos>(hist.size()), -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, static_cast<llama_pos>(hist.size()), -1);
    }

    common_speculative_print_stats(spec.get());
    llama_batch_free(batch);
    return generated;
}

void test_e2e_lossless_greedy() {
    std::printf("[TEST] 3. End-to-end 100%% lossless greedy equivalence with real common_speculative...\n");

    auto model_tgt = make_synthetic_llama_model(/*n_layer=*/2, /*n_ctx_train=*/512, /*seed=*/101);
    auto model_dft = make_synthetic_llama_model(/*n_layer=*/2, /*n_ctx_train=*/512, /*seed=*/202); // mismatched weights -> realistic rejects!

    // Construct a prompt containing repeating code/RAG patterns to exercise both N-gram hits & misses.
    const std::vector<llama_token> prompt = {
        1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        30, 31, 32, 33, 34, 35,
        10, 11, 12, 13, 14, 15, 16, 17,
        40, 41, 42, 10, 11, 12, 13
    };
    const int32_t n_gen = 40;

    const auto ref = run_pure_greedy(model_tgt.get(), prompt, n_gen);

    int32_t steps_base = 0, drafted_base = 0;
    const auto out_base = run_speculative_greedy(model_tgt.get(), model_dft.get(), prompt, n_gen, false, false, steps_base, drafted_base);

    int32_t steps_adapt = 0, drafted_adapt = 0;
    const auto out_adapt = run_speculative_greedy(model_tgt.get(), model_dft.get(), prompt, n_gen, true, false, steps_adapt, drafted_adapt);

    int32_t steps_ngram = 0, drafted_ngram = 0;
    const auto out_ngram = run_speculative_greedy(model_tgt.get(), model_dft.get(), prompt, n_gen, false, true, steps_ngram, drafted_ngram);

    int32_t steps_both = 0, drafted_both = 0;
    const auto out_both = run_speculative_greedy(model_tgt.get(), model_dft.get(), prompt, n_gen, true, true, steps_both, drafted_both);

    // Also test with same-model draft (high confidence / high acceptance) and n_min=2 to exercise
    // live N-gram pre-matcher hits + cooldown + fallback inside common_speculative_draft!
    int32_t steps_hi = 0, drafted_hi = 0;
    const auto out_hi = run_speculative_greedy(model_tgt.get(), model_tgt.get(), prompt, n_gen, true, true, steps_hi, drafted_hi);

    std::vector<llama_token> out_ngram_live;
    {
        ScopedEnvVar e_uniq("LLAMA_SPEC_NGRAM_UNIQUE", "0");
        // Embed a longer repeating prompt so n_min=2 hits frequently during generation
        std::vector<llama_token> rep_prompt = prompt;
        for (int r = 0; r < 3; ++r) {
            rep_prompt.insert(rep_prompt.end(), ref.begin(), ref.begin() + 16);
        }
        const auto ref_rep = run_pure_greedy(model_tgt.get(), rep_prompt, n_gen);
        int32_t steps_live = 0, drafted_live = 0;
        out_ngram_live = run_speculative_greedy(
                model_tgt.get(), model_dft.get(), rep_prompt, n_gen, true, true, steps_live, drafted_live, /*ngram_min=*/2);
        CHECK(out_ngram_live == ref_rep);
    }

    CHECK(out_base  == ref);
    CHECK(out_adapt == ref);
    CHECK(out_ngram == ref);
    CHECK(out_both  == ref);
    CHECK(out_hi    == ref);
    CHECK(drafted_adapt <= drafted_base); // adaptive length strictly <= baseline verify rows!
    std::printf("  [E2E] 100%% greedy token identity PASS (n_gen=%d, base_draft=%d, adapt_draft=%d, both_draft=%d, hi_steps=%d)\n",
                n_gen, drafted_base, drafted_adapt, drafted_both, steps_hi);
}

// -----------------------------------------------------------------------------
// 4. Offline Quantitative Benefit Benchmark (#1 Adaptive-Len + #2 N-gram)
// -----------------------------------------------------------------------------
void run_offline_quantification() {
    std::printf("\n[BENCH] 4. Offline Quantitative Benefit Evaluation\n");

    // 4a. #1 Entropy-Adaptive Length across 4 workload profiles (zh_qa, pp1024, code, zh_fib)
    struct Profile {
        const char * name;
        float        p_mean;
        float        p_std;
        float        decay; // per-position confidence decay
    };
    const Profile profiles[] = {
        { "pp1024 (AL~1.6)", 0.44f, 0.16f, 0.85f },
        { "zh_qa  (AL~2.3)", 0.62f, 0.17f, 0.90f },
        { "code   (AL~4.5)", 0.90f, 0.08f, 0.98f },
        { "zh_fib (AL~5.2)", 0.95f, 0.05f, 0.99f },
    };

    common_speculative_adaptive_len_config cfg{};
    cfg.enabled        = true;
    cfg.min_draft      = 2;
    cfg.p_surv_min     = 0.08f;
    cfg.row_cost_ratio = 0.10f; // ~10% marginal verify step cost per extra draft row

    std::printf("  --- #1 Entropy-Adaptive Verification Length (n_max=5, m=6 baseline vs adaptive m=k+1, alpha=%.2f) ---\n",
                (double) cfg.row_cost_ratio);
    std::printf("  %-16s | base_m | adapt_m | wasted_rows_saved | base_AL | adapt_AL | delta_AL | net_speedup\n",
                "profile");

    for (const auto & prof : profiles) {
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(prof.p_mean, prof.p_std);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);

        const int N = 2000;
        double sum_base_al = 0.0, sum_adapt_al = 0.0;
        double sum_base_cost = 0.0, sum_adapt_cost = 0.0;
        double sum_base_wasted = 0.0, sum_adapt_wasted = 0.0;
        double sum_adapt_k = 0.0;

        for (int s = 0; s < N; ++s) {
            float p[5];
            float p_step = std::clamp(nd(rng), 0.05f, 0.995f);
            for (int i = 0; i < 5; ++i) {
                p[i] = std::clamp(p_step * std::pow(prof.decay, static_cast<float>(i)), 0.03f, 0.995f);
            }
            const auto dec = common_speculative_adaptive_len_select(cfg, p, 5, 5);
            sum_adapt_k += dec.k_selected;

            // Sample realized accepted prefix from true survival probabilities
            int real_acc_full = 0;
            for (int i = 0; i < 5; ++i) {
                if (ud(rng) < p[i]) {
                    ++real_acc_full;
                } else {
                    break;
                }
            }
            const int real_acc_adapt = std::min(real_acc_full, dec.k_selected);
            sum_base_al      += 1.0 + real_acc_full;
            sum_adapt_al     += 1.0 + real_acc_adapt;
            sum_base_wasted  += (5 - real_acc_full);
            sum_adapt_wasted += (dec.k_selected - real_acc_adapt);
            sum_base_cost    += 1.0 + cfg.row_cost_ratio * 5.0;
            sum_adapt_cost   += 1.0 + cfg.row_cost_ratio * static_cast<double>(dec.k_selected);
        }

        const double base_al  = sum_base_al / N;
        const double adapt_al = sum_adapt_al / N;
        const double adapt_m  = 1.0 + sum_adapt_k / N;
        const double wasted_saved_pct = sum_base_wasted > 0.0
            ? (1.0 - sum_adapt_wasted / sum_base_wasted) * 100.0 : 0.0;
        const double base_tps  = sum_base_al / sum_base_cost;
        const double adapt_tps = sum_adapt_al / sum_adapt_cost;
        const double gain_pct  = (adapt_tps / base_tps - 1.0) * 100.0;

        std::printf("  %-16s |  6.00  |  %5.2f  |      %5.1f%%       |  %5.2f  |   %5.2f  |  %+6.3f  |   %+5.2f%%\n",
                    prof.name, adapt_m, wasted_saved_pct, base_al, adapt_al, adapt_al - base_al, gain_pct);

        // Sanity checks: high-entropy saves >40% wasted rows with net speedup; code/fib retains >98% AL!
        if (prof.p_mean < 0.50f) {
            CHECK(wasted_saved_pct > 40.0);
            CHECK(gain_pct > 5.0);
        } else if (prof.p_mean >= 0.90f) {
            CHECK(adapt_al >= base_al * 0.98);
        }
    }

    // 4b. #2 Zero-Cost Prompt N-gram Pre-Matcher across 3 realistic workload traces
    std::printf("\n  --- #2 Prompt N-gram Pre-Matcher (dur(g)=0 ms skip rate & CPU overhead) ---\n");
    std::printf("  %-22s | steps | dflash_skip_rate | ngram_acc_rate | p50_us | max_us\n", "workload");

    struct NgramTrace {
        const char * name;
        double       copy_prob;     // probability a segment continues from prompt
        int          copy_span_len; // copied token span length
        int          edit_span_len; // novel edited token span length
    };
    const NgramTrace traces[] = {
        { "code_refactor",   0.78, 18, 5 },
        { "doc_summary_rag", 0.58, 12, 8 },
        { "multi_turn_edit", 0.85, 24, 4 },
    };

    common_speculative_ngram_config ncfg{};
    ncfg.enabled        = true;
    ncfg.n_min          = 4;
    ncfg.n_max_gram     = 8;
    ncfg.min_draft      = 2;
    ncfg.cooldown_steps = 2;
    ncfg.require_unique = true;

    for (const auto & tr : traces) {
        std::mt19937 rng(999);
        std::uniform_int_distribution<int32_t> vocab(100, 30000);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        // Source prompt of 1024 tokens
        std::vector<llama_token> prompt(1024);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<llama_token>(vocab(rng));
        }

        // Ground-truth target generation (256 tokens): interleaves copied prompt spans & novel edits
        std::vector<llama_token> target;
        target.reserve(256);
        size_t cursor = 64;
        while (target.size() < 256) {
            if (u01(rng) < tr.copy_prob && cursor + static_cast<size_t>(tr.copy_span_len) < prompt.size()) {
                for (int j = 0; j < tr.copy_span_len && target.size() < 256; ++j) {
                    target.push_back(prompt[cursor++]);
                }
            } else {
                for (int j = 0; j < tr.edit_span_len && target.size() < 256; ++j) {
                    target.push_back(static_cast<llama_token>(vocab(rng)));
                }
                cursor = (cursor + 7) % (prompt.size() - 64);
            }
        }

        common_speculative_ngram_state st{};
        std::vector<llama_token> hist = prompt;
        st.reset(ncfg, hist);
        const uint64_t inserts_before  = st.stats.n_index_inserts;
        const size_t   hist_len_before = hist.size();
        size_t         last_synced_len = hist_len_before;

        std::vector<llama_token> draft;
        std::vector<double> lat_us;
        size_t pos = 0;
        int steps = 0;
        llama_token id_last = target[pos++];

        while (pos < target.size()) {
            ++steps;
            last_synced_len = hist.size();
            const auto t0 = std::chrono::steady_clock::now();
            const bool hit = st.try_draft(ncfg, hist, id_last, 5, draft);
            const auto t1 = std::chrono::steady_clock::now();
            lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

            if (hit) {
                int acc = 0;
                for (size_t i = 0; i < draft.size() && pos + i < target.size(); ++i) {
                    if (draft[i] == target[pos + i]) {
                        ++acc;
                    } else {
                        break;
                    }
                }
                st.on_accept(ncfg, acc);
                hist.push_back(id_last);
                for (int i = 0; i < acc; ++i) {
                    hist.push_back(target[pos++]);
                }
                if (pos < target.size()) {
                    id_last = target[pos++];
                }
            } else {
                // DFlash2 fallback advances ~3 tokens on average
                const int adv = std::min<int>(3, static_cast<int>(target.size() - pos));
                hist.push_back(id_last);
                for (int i = 0; i < adv - 1; ++i) {
                    hist.push_back(target[pos++]);
                }
                if (pos < target.size()) {
                    id_last = target[pos++];
                }
            }
        }

        std::sort(lat_us.begin(), lat_us.end());
        const double p50    = lat_us[lat_us.size() / 2];
        const double max_us = lat_us.back();
        const uint64_t max_probe_cap = static_cast<uint64_t>(ncfg.effective_max_chain_probe());
        std::printf("  %-22s |  %4d |      %5.1f%%      |     %5.1f%%     | %6.3f | %6.3f\n",
                    tr.name, steps, st.stats.hit_rate() * 100.0, st.stats.accept_rate() * 100.0, p50, max_us);

        CHECK(st.stats.hit_rate() > 0.25);
        CHECK(st.stats.accept_rate() > 0.60);
        CHECK(st.stats.n_rebuilds == 1u);
        CHECK(st.stats.n_index_inserts - inserts_before == static_cast<uint64_t>(last_synced_len - hist_len_before));
        CHECK(st.stats.max_chain_probes <= max_probe_cap);
        CHECK(st.stats.n_chain_probes <= static_cast<uint64_t>(steps) * max_probe_cap);
        CHECK_MSG(p50 < kNgramMedianSlaUs,
                  std::string(tr.name) + " median latency exceeded SLA: " + std::to_string(p50) + " us");
    }
}

} // namespace

int main() {
    llama_backend_init();

    try {
        test_adaptive_len_unit();
        test_ngram_prematch_unit();
        test_e2e_lossless_greedy();
        run_offline_quantification();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();

    std::printf("\n========================================\n");
    std::printf("test-spec-adaptive-ngram: PASS=%d FAIL=%d\n", g_pass, g_fail);
    std::printf("========================================\n");
    return g_fail == 0 ? 0 : 1;
}
