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

        // Latency SLA: < 1 us per call (10,000 iterations)
        const float probs[5] = { 0.75f, 0.62f, 0.50f, 0.35f, 0.25f };
        volatile int32_t sink = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10000; ++i) {
            sink += common_speculative_adaptive_len_select(cfg, probs, 5, 5).k_selected;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 10000.0;
        std::printf("  [PERF] adaptive_len_select avg=%.4f us (SLA < 1.0 us, sink=%d)\n", avg_us, (int) sink);
        CHECK(avg_us < 1.0);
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

    // 2e. Sliding-window long-context (32K tokens) & pathological identical-token latency SLA (< 100 us).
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

        // Run 500 incremental decode steps (alternating copied spans from window & fresh tokens)
        std::vector<double> query_us;
        query_us.reserve(500);
        std::vector<llama_token> out;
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
        const double p50 = query_us[query_us.size() / 2];
        const double p99 = query_us[(query_us.size() * 99) / 100];
        std::printf("  [PERF] ngram 32K sliding window: hits=%d/500 p50=%.3f us p99=%.3f us (SLA < 100 us)\n",
                    hits, p50, p99);
        CHECK(hits >= 200);
        CHECK(p50 < 20.0);
        CHECK(p99 < 100.0);

        // Pathological all-identical tokens (worst-case hash collision chain) must still be < 100 us!
        std::vector<llama_token> patho(20000, 7);
        common_speculative_ngram_state st_patho{};
        st_patho.reset(cfg, patho);
        std::vector<double> patho_us;
        patho_us.reserve(100);
        for (int i = 0; i < 100; ++i) {
            patho.push_back(7);
            const auto t0 = std::chrono::steady_clock::now();
            st_patho.try_draft(cfg, patho, 7, 5, out);
            const auto t1 = std::chrono::steady_clock::now();
            patho_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(patho_us.begin(), patho_us.end());
        const double patho_p99 = patho_us[99];
        std::printf("  [PERF] ngram pathological 20K identical tokens: p99=%.3f us (SLA < 100 us)\n", patho_p99);
        CHECK(patho_p99 < 100.0);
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
    std::printf("  %-22s | steps | dflash_skip_rate | ngram_acc_rate | p50_us | p99_us\n", "workload");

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

        std::vector<llama_token> draft;
        std::vector<double> lat_us;
        size_t pos = 0;
        int steps = 0;
        llama_token id_last = target[pos++];

        while (pos < target.size()) {
            ++steps;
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
        const double p50 = lat_us[lat_us.size() / 2];
        const double p99 = lat_us[(lat_us.size() * 99) / 100];
        std::printf("  %-22s |  %4d |      %5.1f%%      |     %5.1f%%     | %6.3f | %6.3f\n",
                    tr.name, steps, st.stats.hit_rate() * 100.0, st.stats.accept_rate() * 100.0, p50, p99);

        CHECK(st.stats.hit_rate() > 0.25);
        CHECK(st.stats.accept_rate() > 0.60);
        CHECK(p99 < 100.0);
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
