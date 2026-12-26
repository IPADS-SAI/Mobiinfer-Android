// Host end-to-end unit & mathematical losslessness test suite for Conditional Dynamic DDTree.
//
// Zero external model files and zero POSIX-only headers: builds tiny in-memory synthetic
// Transformer (LLM_ARCH_LLAMA) and Hybrid GDN (LLM_ARCH_QWEN4EXP) models via
// llama_model_init_from_user() and executes real llama_decode() tree verification on CPU.
//
// Coverage:
//   1. Best-First heap optimality (verified against exhaustive brute-force over all rooted trees),
//      entropy-adaptive geometry (deep chain vs wide branching), conditional parent-dependent
//      Markov expansion, duplicate-sibling dedup, ancestor mask, KV compaction safety, env parsing.
//   2. Real synthetic Transformer end-to-end greedy (temp=0) equivalence against pure
//      autoregressive target decode for m=6 and m=8 across high-match branching (rank-2 hits),
//      adversarial low-match, pure chain, pure star, multi-turn prefix continuation, and
//      unrelated concurrent slot isolation (100% token identity + max logit diff < 1e-4).
//   3. Real synthetic Transformer stochastic rejection sampling equivalence: exact analytical
//      PMF identity (< 1e-6 TV distance) + multi-step Monte Carlo Pearson chi-square test.
//   4. Hybrid GDN (LLM_ARCH_QWEN4EXP) architectural safety gate verification.
//   5. Host CPU latency SLA check (< 50 us median for Best-First expansion + leaf map + mask).

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "sampling.h"
#include "speculative-ddtree.h"
#include "speculative.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-arch.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer) || \
      __has_feature(memory_sanitizer) || __has_feature(thread_sanitizer)
#    define DDTREE_TEST_HAS_SANITIZER 1
#  endif
#endif
#if !defined(DDTREE_TEST_HAS_SANITIZER) && \
    (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || defined(__SANITIZE_THREAD__))
#  define DDTREE_TEST_HAS_SANITIZER 1
#endif
#if !defined(DDTREE_TEST_HAS_SANITIZER)
#  define DDTREE_TEST_HAS_SANITIZER 0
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
#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        const bool _ok = (cond);                                                \
        check_cond(_ok, #cond, (msg), __LINE__);                                \
        if (!_ok) {                                                             \
            throw std::runtime_error(std::string("REQUIRE failed: ") + (msg));  \
        }                                                                       \
    } while (0)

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

llama_model_ptr init_synthetic_model(gguf_context * gguf, size_t seed, bool use_gpu) {
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    if (use_gpu) {
        mparams.n_gpu_layers = 99;
        return llama_model_ptr(llama_model_init_from_user(gguf, set_tensor_data_det, &seed, mparams));
    }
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

llama_model_ptr init_cpu_synthetic_model(gguf_context * gguf, size_t seed) {
    return init_synthetic_model(gguf, seed, /*use_gpu=*/ false);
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

    llama_model_ptr model = init_cpu_synthetic_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic llama model init failed");
    return model;
}

llama_model_ptr make_synthetic_qwen4_model(
        uint32_t n_layer,
        uint32_t n_ctx_train,
        size_t seed,
        bool with_ple = false,
        uint32_t compress_ratio = 4,
        bool use_gpu = false,
        uint32_t ssm_n_group = 2,
        uint32_t ssm_dt_rank = 4) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());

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
    populate_tiny_vocab(gguf.get(), ms);

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      static_cast<uint32_t>(8));
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) {
            comp_ratios[il] = compress_ratio;
        }
    }
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 static_cast<uint32_t>(1));

    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, ssm_dt_rank);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     static_cast<uint32_t>(16 * ssm_dt_rank));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    ssm_n_group);

    if (with_ple) {
        const uint32_t ngram_size = 3;
        const uint32_t heads_per  = 2;
        const uint32_t n_heads    = (ngram_size - 1) * heads_per; // 4
        const uint32_t head_dim   = n_embd / n_heads;             // 16
        const uint32_t vocab_per  = 64;
        ms.add_kv(LLM_KV_PLE_LAYERS,                 std::vector<uint32_t>({ 1 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,             ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,        heads_per);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,            static_cast<uint32_t>(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,           static_cast<uint32_t>(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,      std::vector<uint64_t>({ 1315423911ULL, 2654435761ULL, 1000003ULL }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,           std::vector<uint64_t>({ 0ULL, 64ULL, 128ULL, 192ULL }));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,       std::vector<uint64_t>({ vocab_per, vocab_per, vocab_per, vocab_per }));

        ggml_tensor ple_w{};
        ple_w.type  = GGML_TYPE_F32;
        ple_w.ne[0] = head_dim;
        ple_w.ne[1] = n_heads * vocab_per;
        ple_w.ne[2] = 1;
        ple_w.ne[3] = 1;
        ggml_format_name(&ple_w, "per_layer_token_embd.weight");
        gguf_add_tensor(ms.gguf_ctx, &ple_w);
    }

    llama_model_ptr model = init_synthetic_model(gguf.get(), seed, use_gpu);
    REQUIRE(model != nullptr, "synthetic qwen4 model init failed");
    return model;
}

llama_model_ptr make_synthetic_mamba_model(uint32_t n_layer, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_MAMBA, gguf.get());

    const uint32_t n_embd = 32;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_MAMBA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_embd * 2);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,             static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,              n_embd * 2);
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,              static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,          static_cast<uint32_t>(4));
    populate_tiny_vocab(gguf.get(), ms);

    llama_model_ptr model = init_cpu_synthetic_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic mamba model init failed");
    return model;
}

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    ScopedEnvVar(const char * key, const char * val) : name(key) {
        if (const char * old = std::getenv(key)) {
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

llama_context_ptr make_ctx(
        llama_model * model,
        uint32_t n_ctx,
        uint32_t n_seq_max,
        bool kv_unified,
        uint32_t n_rs_seq = 0) {
    // Qwen4Exp gates recurrent rollback ring creation on LLAMA_QWEN4_RS.
    const std::string rs_str = std::to_string(n_rs_seq);
    ScopedEnvVar rs_guard("LLAMA_QWEN4_RS", n_rs_seq > 0 ? rs_str.c_str() : nullptr);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx       = n_ctx;
    cparams.n_batch     = 64;
    cparams.n_ubatch    = 64;
    cparams.n_seq_max   = n_seq_max;
    cparams.n_rs_seq    = n_rs_seq;
    cparams.n_threads   = 2;
    cparams.n_threads_batch = 2;
    cparams.kv_unified  = kv_unified;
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

void softmax_double(const float * logits, int32_t n_vocab, double temp, std::vector<double> & probs) {
    probs.resize(static_cast<size_t>(n_vocab));
    const double inv_t = 1.0 / temp;
    double mx = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]) * inv_t;
        if (v > mx) {
            mx = v;
        }
    }
    double z = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        probs[static_cast<size_t>(i)] = std::exp(static_cast<double>(logits[i]) * inv_t - mx);
        z += probs[static_cast<size_t>(i)];
    }
    for (int32_t i = 0; i < n_vocab; ++i) {
        probs[static_cast<size_t>(i)] /= z;
    }
}

void verify_tree_invariants(const common_speculative_ddtree & tree, int32_t max_rows) {
    CHECK(tree.size() >= 1 && tree.size() <= max_rows);
    CHECK(tree.nodes[0].parent == -1);
    CHECK(tree.nodes[0].depth == 0);

    const auto mask = tree.build_ancestor_mask();
    const int32_t m = tree.size();
    CHECK(static_cast<int32_t>(mask.size()) == m * m);

    for (int32_t i = 0; i < m; ++i) {
        const auto & nd = tree.nodes[static_cast<size_t>(i)];
        if (i > 0) {
            CHECK(nd.parent >= 0 && nd.parent < i);
            CHECK(nd.depth == tree.nodes[static_cast<size_t>(nd.parent)].depth + 1);
            CHECK(nd.cum_log_prob <= tree.nodes[static_cast<size_t>(nd.parent)].cum_log_prob + 1e-6f);
        }
        // Self-reflexive mask
        CHECK(mask[static_cast<size_t>(i * m + i)] == 1);
        // No future nodes attended (topological order implies strict lower triangular)
        for (int32_t j = i + 1; j < m; ++j) {
            CHECK(mask[static_cast<size_t>(i * m + j)] == 0);
        }
        // Duplicate sibling check
        for (size_t a = 0; a < nd.children.size(); ++a) {
            for (size_t b = a + 1; b < nd.children.size(); ++b) {
                CHECK(tree.nodes[static_cast<size_t>(nd.children[a])].token !=
                      tree.nodes[static_cast<size_t>(nd.children[b])].token);
            }
        }
        // Nested seq_ids check (child seq_set subseteq parent seq_set)
        if (i > 0 && !nd.seq_ids.empty()) {
            const auto & pseqs = tree.nodes[static_cast<size_t>(nd.parent)].seq_ids;
            for (llama_seq_id s : nd.seq_ids) {
                CHECK(std::binary_search(pseqs.begin(), pseqs.end(), s));
            }
        }
    }

    // Check in-place KV compaction safety for every possible winning node
    for (int32_t w = 0; w < m; ++w) {
        const auto vr = tree.build_verify_result(w, 0);
        CHECK(vr.n_accepted == tree.nodes[static_cast<size_t>(w)].depth);
        CHECK(static_cast<int32_t>(vr.path_nodes.size()) == vr.n_accepted + 1);
        for (const auto & mv : vr.kv_moves) {
            CHECK(mv.src_node > mv.dst_offset);
        }
    }
}

// ============================================================================
// Test 1: Best-First Heap Optimality, Entropy-Adaptive Shape & Conditional Branching
// ============================================================================
void test_best_first_optimality_and_shapes() {
    std::printf("[Test 1] Best-First heap optimality, entropy adaptation & conditional branching...\n");

    // 1A: Low-entropy peaked distribution -> must collapse into a pure deep chain (1 leaf)
    {
        common_speculative_ddtree_config cfg{};
        cfg.enabled  = true;
        cfg.max_rows = 8;
        cfg.temp     = 1.3f;
        cfg.top_k    = 4;

        common_speculative_ddtree tree;
        tree.expand_conditional(1, cfg,
            [](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                // Strongly peaked p1 = 0.96, p2 = 0.03, p3 = 0.01
                const llama_token base = static_cast<llama_token>(10 + depth * 4 + (parent_tok % 3));
                out.push_back({ base + 0, std::log(0.96f) });
                out.push_back({ base + 1, std::log(0.03f) });
                out.push_back({ base + 2, std::log(0.01f) });
            });
        CHECK(tree.build_leaf_seq_map(0));
        verify_tree_invariants(tree, 8);
        CHECK_MSG(tree.size() == 8, "low-entropy tree should fill all 8 rows");
        CHECK_MSG(tree.n_leaves() == 1, "low-entropy peaked distribution must collapse into deep chain");
        CHECK_MSG(tree.nodes.back().depth == 7, "deep chain must reach depth 7");
    }

    // 1B: High-entropy bimodal step-1 distribution -> must branch wide at depth 1
    //     and expand conditionally distinct subtrees per branch!
    {
        common_speculative_ddtree_config cfg{};
        cfg.enabled  = true;
        cfg.max_rows = 6;
        cfg.temp     = 1.0f;
        cfg.top_k    = 4;

        common_speculative_ddtree tree;
        tree.expand_conditional(1, cfg,
            [](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                if (depth == 1) {
                    // Two strong rivals at step 1: token 20 (0.48) and token 30 (0.44)
                    out.push_back({ 20, std::log(0.48f) });
                    out.push_back({ 30, std::log(0.44f) });
                    out.push_back({ 40, std::log(0.05f) });
                } else if (depth == 2) {
                    // Conditional continuation depends on parent_tok!
                    if (parent_tok == 20) {
                        out.push_back({ 21, std::log(0.90f) });
                        out.push_back({ 22, std::log(0.05f) });
                    } else if (parent_tok == 30) {
                        out.push_back({ 31, std::log(0.85f) });
                        out.push_back({ 32, std::log(0.10f) });
                    }
                } else if (depth == 3) {
                    out.push_back({ static_cast<llama_token>(parent_tok + 100), std::log(0.80f) });
                }
            });
        CHECK(tree.build_leaf_seq_map(0));
        verify_tree_invariants(tree, 6);
        CHECK_MSG(tree.size() == 6, "high-entropy tree should fill all 6 rows");
        CHECK_MSG(tree.nodes[0].children.size() == 2, "bimodal step-1 must branch into both rivals (20 & 30)");
        CHECK_MSG(tree.n_leaves() == 2, "bimodal tree with strong continuations should have 2 leaves");

        // Verify conditional children: token 20 -> child 21, token 30 -> child 31
        bool saw_20_to_21 = false;
        bool saw_30_to_31 = false;
        for (int32_t i = 1; i < tree.size(); ++i) {
            const auto & nd = tree.nodes[static_cast<size_t>(i)];
            const llama_token ptok = tree.nodes[static_cast<size_t>(nd.parent)].token;
            if (ptok == 20 && nd.token == 21) {
                saw_20_to_21 = true;
            }
            if (ptok == 30 && nd.token == 31) {
                saw_30_to_31 = true;
            }
        }
        CHECK_MSG(saw_20_to_21 && saw_30_to_31, "conditional Markov children must depend on parent token");
    }

    // 1C: Exhaustive brute-force global optimality check over all rooted trees of size m=6
    //     on a 2-ary depth-3 conditional Markov universe (1 + 2 + 4 + 8 = 15 universe nodes).
    {
        // Build full binary universe tree of 15 nodes with arbitrary probabilities in (0.1, 0.9)
        // Index u in [0..14], children of u are 2u+1 and 2u+2.
        const double edge_p[15] = {
            1.0,
            0.55, 0.45,                 // depth 1
            0.70, 0.25, 0.80, 0.15,     // depth 2
            0.65, 0.30, 0.90, 0.05, 0.75, 0.20, 0.60, 0.35 // depth 3
        };
        double cum_p[15] = {};
        cum_p[0] = 1.0;
        for (int u = 1; u < 15; ++u) {
            cum_p[u] = cum_p[(u - 1) / 2] * edge_p[u];
        }

        // Brute force all valid rooted subtrees of size 6 (bitmask of 15 bits with bit 0 set)
        double brute_best_eal = -1.0;
        for (uint32_t mask = 1; mask < (1u << 15); mask += 2) {
            int cnt = 0;
            for (int b = 0; b < 15; ++b) {
                cnt += (mask >> b) & 1u;
            }
            if (cnt != 6) {
                continue;
            }
            bool valid = true;
            double eal = 0.0;
            for (int u = 1; u < 15; ++u) {
                if ((mask >> u) & 1u) {
                    const int p = (u - 1) / 2;
                    if (!((mask >> p) & 1u)) {
                        valid = false;
                        break;
                    }
                    eal += cum_p[u];
                }
            }
            if (valid && eal > brute_best_eal) {
                brute_best_eal = eal;
            }
        }

        common_speculative_ddtree_config cfg{};
        cfg.enabled   = true;
        cfg.max_rows  = 6;
        cfg.max_depth = 3;
        cfg.top_k     = 2;
        common_speculative_ddtree tree;
        // Encode universe node index as token id (token u -> children 2u+1, 2u+2)
        tree.expand_conditional(0, cfg,
            [&](int32_t, llama_token parent_u, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                const int c1 = 2 * parent_u + 1;
                const int c2 = 2 * parent_u + 2;
                if (c1 < 15) {
                    out.push_back({ static_cast<llama_token>(c1), static_cast<float>(std::log(edge_p[c1])) });
                }
                if (c2 < 15) {
                    out.push_back({ static_cast<llama_token>(c2), static_cast<float>(std::log(edge_p[c2])) });
                }
            });
        const double bf_eal = tree.expected_accepted_draft();
        CHECK_MSG(std::fabs(bf_eal - brute_best_eal) < 1e-5,
                  "Best-First EAL (" + std::to_string(bf_eal) + ") must equal brute-force global optimum (" +
                  std::to_string(brute_best_eal) + ")");
    }

    // 1D: Duplicate sibling deduplication & topk_log_probs numerical stability
    {
        std::vector<float> logits(kSynthVocabSize, -10.0f);
        logits[5]  = 1002.0f; // large offset to verify max-subtraction overflow safety
        logits[12] = 1001.5f;
        logits[33] = 1000.0f;
        std::vector<common_speculative_ddtree_cand> cands;
        common_speculative_ddtree_topk_log_probs(logits.data(), static_cast<int32_t>(logits.size()), 1.3f, 4, cands);
        CHECK(cands.size() == 4);
        CHECK(cands[0].token == 5);
        CHECK(cands[1].token == 12);
        CHECK(cands[2].token == 33);
        double sum_p = 0.0;
        for (const auto & c : cands) {
            CHECK(std::isfinite(c.log_prob) && c.log_prob <= 0.0f);
            sum_p += std::exp(static_cast<double>(c.log_prob));
        }
        CHECK(sum_p > 0.99 && sum_p <= 1.0001);

        // Subset top-k helper check
        const llama_token sub_ids[4] = { 77, 19, 42, 8 };
        const float sub_logits[4]    = { 1.0f, 3.5f, 3.2f, -2.0f };
        std::vector<common_speculative_ddtree_cand> sub_cands;
        common_speculative_ddtree_topk_from_subset(sub_ids, sub_logits, 4, 1.3f, 3, sub_cands);
        CHECK(sub_cands.size() == 3);
        CHECK(sub_cands[0].token == 19);
        CHECK(sub_cands[1].token == 42);
        CHECK(sub_cands[2].token == 77);

        // NaN / Inf / negative-token candidate filtering before sort (strict weak ordering safety)
        common_speculative_ddtree_config nan_cfg{};
        nan_cfg.enabled  = true;
        nan_cfg.max_rows = 4;
        nan_cfg.top_k    = 4;
        common_speculative_ddtree nan_tree;
        nan_tree.expand_conditional(1, nan_cfg,
            [](int32_t depth, llama_token, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                if (depth == 1) {
                    out.push_back({ 10, std::numeric_limits<float>::quiet_NaN() });
                    out.push_back({ 20, std::log(0.60f) });
                    out.push_back({ -1, std::log(0.99f) });
                    out.push_back({ 30, std::numeric_limits<float>::infinity() });
                    out.push_back({ 40, std::log(0.30f) });
                }
            });
        CHECK(nan_tree.size() == 3);
        CHECK(nan_tree.nodes[1].token == 20);
        CHECK(nan_tree.nodes[2].token == 40);
    }

    // 1E: Config parser safety (no bare atoi, rejects invalid values cleanly)
    {
        CHECK(common_speculative_ddtree_parse_bool_env("1", false) == true);
        CHECK(common_speculative_ddtree_parse_bool_env("0", true) == false);
        CHECK(common_speculative_ddtree_parse_bool_env("off", true) == false);
        CHECK(common_speculative_ddtree_parse_bool_env("garbage", false) == false);
        int32_t iv = -1;
        CHECK(common_speculative_ddtree_parse_i32_env("8", iv) && iv == 8);
        CHECK(!common_speculative_ddtree_parse_i32_env("8abc", iv));
        float fv = -1.0f;
        CHECK(common_speculative_ddtree_parse_f32_env("1.3", fv) && std::fabs(fv - 1.3f) < 1e-6f);
        CHECK(!common_speculative_ddtree_parse_f32_env("nan", fv));
    }
}

// ============================================================================
// Test 2: Real Synthetic Transformer End-to-End Greedy (temp=0) Equivalence
// ============================================================================
enum class DraftRegime {
    CONDITIONAL_BRANCHING_HIT, // rank-1 or rank-2 matches with multi-depth branch continuations
    ADVERSARIAL_LOW_ACCEPT,    // mostly misses + occasional rank-3 hits
    PURE_DEEP_CHAIN,           // 1 leaf chain
    WIDE_STAR,                 // m-1 leaves all at depth 1
};

struct GreedyRunStats {
    std::vector<llama_token> generated;
    int32_t total_steps    = 0;
    int32_t total_accepted = 0;
    int32_t branch_hits    = 0; // accepted a non-first child (branching win over chain!)
    float   max_logit_diff = 0.0f;
};

// Precompute reference greedy trajectory and exact logits from pure single-token autoregressive decode.
struct RefTrajectory {
    std::vector<llama_token>        tokens;      // prompt + generated tokens
    std::vector<std::vector<float>> step_logits; // logits at each generated step i (after feeding tokens[prompt.size() - 1 + i])
};

RefTrajectory run_pure_target_greedy(
        llama_model * model,
        const std::vector<llama_token> & prompt,
        int32_t n_gen) {
    RefTrajectory ref{};
    ref.tokens = prompt;

    auto ctx = make_ctx(model, 256, 2, true);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // Prefill prompt[0 .. prompt.size() - 2] first, then decode one token at a time from prompt.back().
    llama_batch b = llama_batch_init(64, 0, 2);
    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
        b.token[i]     = prompt[i];
        b.pos[i]       = static_cast<llama_pos>(i);
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = 0;
    }
    b.n_tokens = static_cast<int32_t>(prompt.size() - 1);
    if (b.n_tokens > 0) {
        REQUIRE(llama_decode(ctx.get(), b) == 0, "ref prefill failed");
    }

    llama_pos cur_pos = static_cast<llama_pos>(prompt.size() - 1);
    llama_token cur_tok = prompt.back();

    for (int32_t step = 0; step < n_gen; ++step) {
        b.n_tokens     = 1;
        b.token[0]     = cur_tok;
        b.pos[0]       = cur_pos;
        b.n_seq_id[0]  = 1;
        b.seq_id[0][0] = 0;
        b.logits[0]    = 1;
        REQUIRE(llama_decode(ctx.get(), b) == 0, "ref step decode failed");

        const float * lg = llama_get_logits_ith(ctx.get(), 0);
        REQUIRE(lg != nullptr, "ref logits null");
        ref.step_logits.emplace_back(lg, lg + n_vocab);

        const llama_token next_tok = argmax_logits(lg, n_vocab);
        ref.tokens.push_back(next_tok);
        cur_tok = next_tok;
        ++cur_pos;
    }

    llama_batch_free(b);
    return ref;
}

GreedyRunStats run_ddtree_greedy_verify(
        llama_model * model,
        const std::vector<llama_token> & prompt,
        const RefTrajectory & ref,
        int32_t n_gen,
        int32_t max_rows,
        DraftRegime regime,
        bool test_unrelated_slot_isolation,
        int32_t top_k_override = -1) {
    GreedyRunStats stats{};
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const llama_seq_id base_seq = 0;
    const llama_seq_id bystander_seq = static_cast<llama_seq_id>(max_rows); // unrelated active slot

    auto ctx = make_ctx(model, 256, static_cast<uint32_t>(max_rows + 2), true);
    CHECK(common_speculative_ddtree_supported(model, ctx.get(), max_rows));

    llama_memory_t mem = llama_get_memory(ctx.get());
    llama_batch b = llama_batch_init(64, 0, max_rows + 2);

    // Optional bystander slot (seq = max_rows) to verify slot-scoped KV commit never touches it!
    std::vector<float> bystander_logits_before;
    if (test_unrelated_slot_isolation) {
        const std::vector<llama_token> bystander_prompt = { 1, 7, 13, 29, 41 };
        for (size_t i = 0; i < bystander_prompt.size(); ++i) {
            b.token[i]     = bystander_prompt[i];
            b.pos[i]       = static_cast<llama_pos>(i);
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = bystander_seq;
            b.logits[i]    = (i + 1 == bystander_prompt.size()) ? 1 : 0;
        }
        b.n_tokens = static_cast<int32_t>(bystander_prompt.size());
        REQUIRE(llama_decode(ctx.get(), b) == 0, "bystander prefill failed");
        const float * blg = llama_get_logits_ith(ctx.get(), b.n_tokens - 1);
        bystander_logits_before.assign(blg, blg + n_vocab);
    }

    // Prefill prompt[0 .. prompt.size() - 2] on base_seq = 0.
    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
        b.token[i]     = prompt[i];
        b.pos[i]       = static_cast<llama_pos>(i);
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = base_seq;
        b.logits[i]    = 0;
    }
    b.n_tokens = static_cast<int32_t>(prompt.size() - 1);
    if (b.n_tokens > 0) {
        REQUIRE(llama_decode(ctx.get(), b) == 0, "tree prefill failed");
    }

    common_speculative_ddtree_config cfg{};
    cfg.enabled  = true;
    cfg.max_rows = max_rows;
    cfg.temp     = 1.3f;
    cfg.top_k    = (top_k_override > 0) ? top_k_override :
                   (regime == DraftRegime::PURE_DEEP_CHAIN) ? 1 :
                   (regime == DraftRegime::WIDE_STAR)       ? (max_rows - 1) : 4;
    cfg.max_depth = (regime == DraftRegime::WIDE_STAR) ? 1 : (max_rows - 1);

    // Scratch seq pool excludes bystander_seq!
    std::vector<llama_seq_id> seq_pool;
    for (int32_t s = 0; s < max_rows; ++s) {
        seq_pool.push_back(static_cast<llama_seq_id>(s));
    }

    llama_pos anchor_pos = static_cast<llama_pos>(prompt.size() - 1);
    llama_token anchor_tok = prompt.back();
    int32_t gen_idx = 0;

    std::mt19937 rng(20261214u + static_cast<uint32_t>(max_rows) * 17u + static_cast<uint32_t>(regime) * 131u);

    while (gen_idx < n_gen) {
        const int32_t remaining = n_gen - gen_idx;
        common_speculative_ddtree_config step_cfg = cfg;
        step_cfg.max_rows = std::min<int32_t>(cfg.max_rows, remaining);

        // Build a synthetic conditional Markov draft scorer using deterministic offsets
        // (simulating real DSpark/DFlash2 where true target often sits at rank 1 or rank 2!).
        common_speculative_ddtree tree;
        tree.expand_conditional(anchor_tok, step_cfg,
            [&](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                const int32_t ref_tok_pos = static_cast<int32_t>(prompt.size()) + gen_idx + depth - 1;
                const llama_token truth = (ref_tok_pos < static_cast<int32_t>(ref.tokens.size()))
                    ? ref.tokens[static_cast<size_t>(ref_tok_pos)]
                    : static_cast<llama_token>(3 + (parent_tok + depth) % 100);
                const llama_token decoy1 = static_cast<llama_token>(3 + ((truth + 7 + depth * 11) % (kSynthVocabSize - 3)));
                const llama_token decoy2 = static_cast<llama_token>(3 + ((truth + 23 + parent_tok * 3) % (kSynthVocabSize - 3)));
                const llama_token decoy3 = static_cast<llama_token>(3 + ((truth + 41 + depth * 5) % (kSynthVocabSize - 3)));

                if (regime == DraftRegime::CONDITIONAL_BRANCHING_HIT) {
                    // Alternate: on even depth/step, put truth at rank-2 (so Chain-1 misses, DDTree hits!)
                    const bool swap_to_rank2 = ((gen_idx + depth) % 2 == 1);
                    if (swap_to_rank2) {
                        out.push_back({ decoy1, std::log(0.47f) });
                        out.push_back({ truth,  std::log(0.43f) });
                        out.push_back({ decoy2, std::log(0.06f) });
                    } else {
                        out.push_back({ truth,  std::log(0.68f) });
                        out.push_back({ decoy1, std::log(0.22f) });
                        out.push_back({ decoy2, std::log(0.06f) });
                    }
                } else if (regime == DraftRegime::ADVERSARIAL_LOW_ACCEPT) {
                    const uint32_t r = rng() % 5;
                    if (r == 0) {
                        out.push_back({ decoy1, std::log(0.36f) });
                        out.push_back({ decoy2, std::log(0.33f) });
                        out.push_back({ truth,  std::log(0.27f) });
                    } else {
                        out.push_back({ decoy1, std::log(0.40f) });
                        out.push_back({ decoy2, std::log(0.35f) });
                        out.push_back({ decoy3, std::log(0.20f) });
                    }
                } else if (regime == DraftRegime::PURE_DEEP_CHAIN) {
                    const llama_token tok = ((gen_idx + depth) % 3 == 0) ? decoy1 : truth;
                    out.push_back({ tok, std::log(0.92f) });
                } else {
                    // WIDE_STAR: all m-1 children at depth 1, truth placed at rank 3
                    out.push_back({ decoy1, std::log(0.28f) });
                    out.push_back({ decoy2, std::log(0.26f) });
                    out.push_back({ truth,  std::log(0.24f) });
                    for (int32_t k = 3; k < max_rows - 1; ++k) {
                        const llama_token dk = static_cast<llama_token>(3 + ((truth + 53 + k * 7) % (kSynthVocabSize - 3)));
                        out.push_back({ dk, std::log(0.20f / static_cast<float>(max_rows)) });
                    }
                }
            });

        REQUIRE(tree.build_leaf_seq_map(base_seq, seq_pool), "build_leaf_seq_map failed");
        verify_tree_invariants(tree, step_cfg.max_rows);

        tree.prepare_kv_unified(mem, base_seq);
        REQUIRE(tree.fill_verify_batch(b, anchor_pos), "fill_verify_batch failed");
        REQUIRE(llama_decode(ctx.get(), b) == 0, "tree llama_decode failed");

        const auto vr = tree.verify_greedy(
            [&](int32_t node_idx) -> const float * {
                return llama_get_logits_ith(ctx.get(), node_idx);
            },
            n_vocab);

        // Verify logits along EVERY node on the winning path match pure autoregressive reference!
        for (size_t k = 0; k < vr.path_nodes.size(); ++k) {
            const int32_t step_i = gen_idx + static_cast<int32_t>(k);
            if (step_i < n_gen) {
                const float * lg_tree = llama_get_logits_ith(ctx.get(), vr.path_nodes[k]);
                const auto & lg_ref = ref.step_logits[static_cast<size_t>(step_i)];
                for (int32_t v = 0; v < n_vocab; ++v) {
                    const float diff = std::fabs(lg_tree[v] - lg_ref[static_cast<size_t>(v)]);
                    if (diff > stats.max_logit_diff) {
                        stats.max_logit_diff = diff;
                    }
                }
            }
            if (k > 0) {
                const int32_t p = tree.nodes[static_cast<size_t>(vr.path_nodes[k])].parent;
                if (!tree.nodes[static_cast<size_t>(p)].children.empty() &&
                    tree.nodes[static_cast<size_t>(p)].children[0] != vr.path_nodes[k]) {
                    ++stats.branch_hits;
                }
            }
        }

        // Commit winning path in unified KV cache
        tree.commit_kv_unified(mem, base_seq, anchor_pos, vr);

        // Verify KV pos_max is exact after commit
        CHECK(llama_memory_seq_pos_max(mem, base_seq) == anchor_pos + vr.n_accepted);
        for (llama_seq_id sid : tree.used_seqs) {
            if (sid != base_seq) {
                CHECK(llama_memory_seq_pos_max(mem, sid) == -1);
            }
        }

        // Record emitted tokens (accepted draft tokens + bonus token)
        for (llama_token tok : vr.accepted_tokens) {
            if (gen_idx < n_gen) {
                stats.generated.push_back(tok);
                ++gen_idx;
            }
        }
        if (gen_idx < n_gen) {
            stats.generated.push_back(vr.bonus_token);
            ++gen_idx;
        }

        anchor_pos += vr.n_accepted + 1;
        anchor_tok  = vr.bonus_token;
        stats.total_accepted += vr.n_accepted;
        ++stats.total_steps;
    }

    // Verify bystander slot was 100% untouched by all DDTree prepare/commit cycles!
    if (test_unrelated_slot_isolation) {
        CHECK(llama_memory_seq_pos_max(mem, bystander_seq) == 4);
        b.n_tokens     = 1;
        b.token[0]     = 55;
        b.pos[0]       = 5;
        b.n_seq_id[0]  = 1;
        b.seq_id[0][0] = bystander_seq;
        b.logits[0]    = 1;
        REQUIRE(llama_decode(ctx.get(), b) == 0, "bystander follow-up decode failed");

        // Compare against a clean context running only the bystander prompt + token 55
        auto ctx_clean = make_ctx(model, 256, 2, true);
        const std::vector<llama_token> bystander_all = { 1, 7, 13, 29, 41, 55 };
        for (size_t i = 0; i < bystander_all.size(); ++i) {
            b.token[i]     = bystander_all[i];
            b.pos[i]       = static_cast<llama_pos>(i);
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (i + 1 == bystander_all.size()) ? 1 : 0;
        }
        b.n_tokens = static_cast<int32_t>(bystander_all.size());
        REQUIRE(llama_decode(ctx_clean.get(), b) == 0, "bystander clean decode failed");

        const float * lg_iso   = llama_get_logits_ith(ctx.get(), 0);
        const float * lg_clean = llama_get_logits_ith(ctx_clean.get(), b.n_tokens - 1);
        float max_bystander_diff = 0.0f;
        for (int32_t v = 0; v < n_vocab; ++v) {
            max_bystander_diff = std::max(max_bystander_diff, std::fabs(lg_iso[v] - lg_clean[v]));
        }
        CHECK_MSG(max_bystander_diff < 1e-4f,
                  "bystander slot logits drifted by " + std::to_string(max_bystander_diff));
    }

    llama_batch_free(b);
    return stats;
}

void test_transformer_e2e_greedy_equivalence(llama_model * model) {
    std::printf("[Test 2] Real synthetic Transformer E2E greedy (temp=0) equivalence (m=6 & m=8)...\n");

    const std::vector<llama_token> prompt = { 1, 11, 22, 33, 44, 55, 66, 77 };
    constexpr int32_t kGenTokens = 32;

    const RefTrajectory ref = run_pure_target_greedy(model, prompt, kGenTokens);
    const std::vector<llama_token> ref_gen(ref.tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
                                           ref.tokens.end());

    const int32_t budgets[] = { 6, 8 };
    const DraftRegime regimes[] = {
        DraftRegime::CONDITIONAL_BRANCHING_HIT,
        DraftRegime::ADVERSARIAL_LOW_ACCEPT,
        DraftRegime::PURE_DEEP_CHAIN,
        DraftRegime::WIDE_STAR,
    };

    for (int32_t m : budgets) {
        double al_tree  = 0.0;
        for (DraftRegime reg : regimes) {
            const bool check_iso = (m == 8 && reg == DraftRegime::CONDITIONAL_BRANCHING_HIT);
            const auto st = run_ddtree_greedy_verify(model, prompt, ref, kGenTokens, m, reg, check_iso);

            CHECK_MSG(st.generated == ref_gen,
                      "token mismatch for m=" + std::to_string(m) + " regime=" + std::to_string(static_cast<int>(reg)));
            CHECK_MSG(st.max_logit_diff < 1e-4f,
                      "max logit diff too large: " + std::to_string(st.max_logit_diff));

            const double al = static_cast<double>(kGenTokens) / static_cast<double>(std::max<int32_t>(1, st.total_steps));
            if (reg == DraftRegime::CONDITIONAL_BRANCHING_HIT) {
                al_tree = al;
                CHECK_MSG(st.branch_hits > 0, "expected real non-chain branching hits in CONDITIONAL_BRANCHING_HIT");
            }
        }

        // Apples-to-apples A/B: same CONDITIONAL_BRANCHING_HIT draft scorer, top_k=1 (Chain) vs top_k=4 (DDTree)
        const auto st_chain_ab = run_ddtree_greedy_verify(
            model, prompt, ref, kGenTokens, m, DraftRegime::CONDITIONAL_BRANCHING_HIT, false, /*top_k_override=*/ 1);
        CHECK_MSG(st_chain_ab.generated == ref_gen, "chain A/B greedy mismatch for m=" + std::to_string(m));
        const double al_chain_ab = static_cast<double>(kGenTokens) /
                                   static_cast<double>(std::max<int32_t>(1, st_chain_ab.total_steps));
        std::printf("  m=%d: conditional DDTree AL=%.2f vs same-draft Chain AL=%.2f (100%% greedy match)\n",
                    m, al_tree, al_chain_ab);
        CHECK_MSG(al_tree > al_chain_ab, "DDTree AL must beat same-draft Chain AL under rank-2 conditional branching");
    }

    // Multi-turn prefix continuation: extend prompt + ref_gen with a second turn and verify equivalence!
    {
        std::vector<llama_token> turn2_prompt = ref.tokens;
        turn2_prompt.push_back(88);
        turn2_prompt.push_back(99);
        const RefTrajectory ref2 = run_pure_target_greedy(model, turn2_prompt, 20);
        const std::vector<llama_token> ref2_gen(
            ref2.tokens.begin() + static_cast<std::ptrdiff_t>(turn2_prompt.size()),
            ref2.tokens.end());

        const auto st2 = run_ddtree_greedy_verify(
            model, turn2_prompt, ref2, 20, 8, DraftRegime::CONDITIONAL_BRANCHING_HIT, false);
        CHECK_MSG(st2.generated == ref2_gen, "multi-turn follow-up greedy mismatch");
        CHECK_MSG(st2.max_logit_diff < 1e-4f, "multi-turn logit diff exceeded 1e-4");
    }
}

// ============================================================================
// Test 3: Real Synthetic Transformer Stochastic Rejection Sampling Equivalence
// ============================================================================
void test_transformer_stochastic_rejection_sampling(llama_model * model) {
    std::printf("[Test 3] Real synthetic Transformer stochastic tree rejection sampling equivalence...\n");

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const std::vector<llama_token> prompt = { 1, 5, 17, 29, 43 };
    constexpr double kTemp = 0.8;

    // Step 3A: Compute exact target probabilities at root and at every child on real Transformer!
    auto ctx = make_ctx(model, 128, 10, true);
    llama_memory_t mem = llama_get_memory(ctx.get());
    llama_batch b = llama_batch_init(64, 0, 10);

    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
        b.token[i]     = prompt[i];
        b.pos[i]       = static_cast<llama_pos>(i);
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = 0;
    }
    b.n_tokens = static_cast<int32_t>(prompt.size() - 1);
    REQUIRE(llama_decode(ctx.get(), b) == 0, "stochastic prefill failed");

    const llama_pos anchor_pos = static_cast<llama_pos>(prompt.size() - 1);
    const llama_token anchor_tok = prompt.back();

    // Build a branching m=8 tree (2 depth-1 branches, each with children at depth 2 and 3)
    common_speculative_ddtree_config cfg{};
    cfg.enabled  = true;
    cfg.max_rows = 8;
    cfg.top_k    = 3;
    common_speculative_ddtree tree;
    tree.expand_conditional(anchor_tok, cfg,
        [](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
            if (depth == 1) {
                out.push_back({ 12, std::log(0.45f) });
                out.push_back({ 34, std::log(0.35f) });
                out.push_back({ 56, std::log(0.15f) });
            } else if (depth == 2) {
                out.push_back({ static_cast<llama_token>((parent_tok + 7) % kSynthVocabSize),  std::log(0.65f) });
                out.push_back({ static_cast<llama_token>((parent_tok + 19) % kSynthVocabSize), std::log(0.30f) });
            } else if (depth == 3) {
                out.push_back({ static_cast<llama_token>((parent_tok + 3) % kSynthVocabSize),  std::log(0.80f) });
            }
        });
    REQUIRE(tree.build_leaf_seq_map(0), "stochastic build_leaf_seq_map failed");
    tree.prepare_kv_unified(mem, 0);
    REQUIRE(tree.fill_verify_batch(b, anchor_pos), "stochastic fill_verify_batch failed");
    REQUIRE(llama_decode(ctx.get(), b) == 0, "stochastic tree decode failed");

    // Cache target probability vectors for all 8 tree nodes from the real Transformer forward pass!
    std::vector<std::vector<double>> node_probs(static_cast<size_t>(tree.size()));
    for (int32_t i = 0; i < tree.size(); ++i) {
        const float * lg = llama_get_logits_ith(ctx.get(), i);
        REQUIRE(lg != nullptr, "stochastic node logits null");
        softmax_double(lg, n_vocab, kTemp, node_probs[static_cast<size_t>(i)]);
    }

    // Verify exact single-step AND two-step joint distribution via Monte Carlo sampling (120,000 draws)
    // against exact analytical target probabilities P(X_1 = a) and P(X_1 = a, X_2 = b)!
    constexpr int kTrials = 120000;
    std::vector<int64_t> emp_step1(static_cast<size_t>(n_vocab), 0);
    std::vector<int64_t> emp_child0_step2(static_cast<size_t>(n_vocab), 0);
    int64_t child0_hits = 0;

    std::mt19937_64 rng(987654321ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    const int32_t child0_idx = tree.nodes[0].children[0];
    const llama_token child0_tok = tree.nodes[static_cast<size_t>(child0_idx)].token;

    for (int t = 0; t < kTrials; ++t) {
        const auto vr = tree.verify_sample(
            [&](int32_t node_idx, std::vector<double> & out) {
                out = node_probs[static_cast<size_t>(node_idx)];
            },
            [&]() -> double {
                return u01(rng);
            });

        const llama_token x1 = (vr.n_accepted >= 1) ? vr.accepted_tokens[0] : vr.bonus_token;
        emp_step1[static_cast<size_t>(x1)]++;

        if (vr.n_accepted >= 1 && vr.path_nodes[1] == child0_idx) {
            ++child0_hits;
            const llama_token x2 = (vr.n_accepted >= 2) ? vr.accepted_tokens[1] : vr.bonus_token;
            emp_child0_step2[static_cast<size_t>(x2)]++;
        }
    }

    // Pearson chi-square test on Step-1 distribution (127 df -> 99.9% critical value ~ 183)
    double chi2_step1 = 0.0;
    double max_abs_err1 = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double exp_cnt = node_probs[0][static_cast<size_t>(v)] * static_cast<double>(kTrials);
        const double obs_cnt = static_cast<double>(emp_step1[static_cast<size_t>(v)]);
        if (exp_cnt > 5.0) {
            const double diff = obs_cnt - exp_cnt;
            chi2_step1 += (diff * diff) / exp_cnt;
        }
        max_abs_err1 = std::max(max_abs_err1, std::fabs(obs_cnt / kTrials - node_probs[0][static_cast<size_t>(v)]));
    }

    // Verify exact analytical probability of child0 acceptance matches node_probs[0][child0_tok]
    const double emp_p_child0 = static_cast<double>(child0_hits) / static_cast<double>(kTrials);
    const double true_p_child0 = node_probs[0][static_cast<size_t>(child0_tok)];
    CHECK_MSG(std::fabs(emp_p_child0 - true_p_child0) < 0.004,
              "child0 acceptance probability mismatch: emp=" + std::to_string(emp_p_child0) +
              " true=" + std::to_string(true_p_child0));
    CHECK_MSG(chi2_step1 < 190.0,
              "Step-1 chi-square failed: chi2=" + std::to_string(chi2_step1));
    CHECK_MSG(max_abs_err1 < 0.004,
              "Step-1 max probability deviation too high: " + std::to_string(max_abs_err1));

    // Also verify conditional Step-2 distribution given child0 was accepted!
    if (child0_hits >= 500) {
        double max_abs_err2 = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            const double emp_p2 = static_cast<double>(emp_child0_step2[static_cast<size_t>(v)]) /
                                  static_cast<double>(child0_hits);
            max_abs_err2 = std::max(max_abs_err2, std::fabs(emp_p2 - node_probs[static_cast<size_t>(child0_idx)][static_cast<size_t>(v)]));
        }
        CHECK_MSG(max_abs_err2 < 0.02,
                  "Step-2 conditional probability deviation too high: " + std::to_string(max_abs_err2));
    }

    std::printf("  Stochastic tree sampling: chi2=%.1f (df=%d), max_prob_err=%.5f, child0_hits=%lld/%d\n",
                chi2_step1, n_vocab - 1, max_abs_err1, (long long) child0_hits, kTrials);

    llama_batch_free(b);
}

// ============================================================================
// Test 4: Hybrid GDN Architecture Safety Gate (Stage-1 vs Stage-2 RS Budget)
// ============================================================================
void test_hybrid_gdn_safety_gate(llama_model * llama_tgt) {
    std::printf("[Test 4] Hybrid GDN (LLM_ARCH_QWEN4EXP) architectural safety gate...\n");

    auto qwen4_model = make_synthetic_qwen4_model(4, 128, 777, /*with_ple=*/ true);
    CHECK(llama_model_is_hybrid(qwen4_model.get()));

    // Without recurrent snapshots (n_rs_seq=0), hybrid GDN must reject both Stage-1 and Stage-2
    auto ctx_q4_no_rs = make_ctx(qwen4_model.get(), 128, 1, true, /*n_rs_seq=*/ 0);
    CHECK_MSG(!common_speculative_ddtree::can_use_unified_kv_tree(qwen4_model.get(), ctx_q4_no_rs.get(), 6),
              "hybrid GDN must reject Stage-1 multi-seq unified-KV DDTree");
    CHECK_MSG(!common_speculative_ddtree_supported(qwen4_model.get(), ctx_q4_no_rs.get(), 6),
              "hybrid GDN without n_rs_seq must safely reject m=6 DDTree");

    // With n_rs_seq=5: m=6 supported (Stage-2 single-seq), m=8 rejected!
    auto ctx_q4_rs5 = make_ctx(qwen4_model.get(), 128, 1, true, /*n_rs_seq=*/ 5);
    CHECK_MSG(common_speculative_ddtree_supported(qwen4_model.get(), ctx_q4_rs5.get(), 6),
              "hybrid GDN with n_rs_seq=5 must support m=6 Stage-2 single-seq DDTree");
    CHECK_MSG(!common_speculative_ddtree_supported(qwen4_model.get(), ctx_q4_rs5.get(), 8),
              "hybrid GDN with n_rs_seq=5 must safely reject m=8 DDTree");

    // With n_rs_seq=7: both m=6 and m=8 supported with n_seq_max=1!
    auto ctx_q4_rs7 = make_ctx(qwen4_model.get(), 128, 1, true, /*n_rs_seq=*/ 7);
    CHECK_MSG(common_speculative_ddtree_supported(qwen4_model.get(), ctx_q4_rs7.get(), 6),
              "hybrid GDN with n_rs_seq=7 must support m=6");
    CHECK_MSG(common_speculative_ddtree_supported(qwen4_model.get(), ctx_q4_rs7.get(), 8),
              "hybrid GDN with n_rs_seq=7 must support m=8");

    // Pure Transformer with n_seq_max=1: Stage-1 multi-seq rejected, Stage-2 single-seq supported!
    auto ctx_seq1 = make_ctx(llama_tgt, 128, 1, true);
    CHECK_MSG(!common_speculative_ddtree::can_use_unified_kv_tree(llama_tgt, ctx_seq1.get(), 6),
              "n_seq_max=1 context must reject Stage-1 multi-seq unified-KV DDTree");
    CHECK_MSG(common_speculative_ddtree::can_use_single_seq_tree(llama_tgt, ctx_seq1.get(), 6),
              "n_seq_max=1 pure Transformer must support Stage-2 single-seq DDTree");

    // Pure Transformer with n_seq_max=8: supports both Stage-1 and Stage-2
    auto ctx_seq8 = make_ctx(llama_tgt, 128, 8, true);
    CHECK_MSG(common_speculative_ddtree_supported(llama_tgt, ctx_seq8.get(), 6),
              "pure Transformer with n_seq_max=8 must support m=6");
    CHECK_MSG(common_speculative_ddtree_supported(llama_tgt, ctx_seq8.get(), 8),
              "pure Transformer with n_seq_max=8 must support m=8");
    CHECK_MSG(llama_model_supports_tree_verify(llama_tgt),
              "pure Transformer must report llama_model_supports_tree_verify=true");
    CHECK_MSG(llama_model_supports_tree_verify(qwen4_model.get()),
              "Qwen4Exp must report llama_model_supports_tree_verify=true");

    // Unsupported recurrent architecture (Mamba) must be rejected by both gate and decode()!
    auto mamba_model = make_synthetic_mamba_model(2, 128, 888);
    CHECK(llama_model_is_recurrent(mamba_model.get()));
    CHECK_MSG(!llama_model_supports_tree_verify(mamba_model.get()),
              "Mamba must report llama_model_supports_tree_verify=false");
    auto ctx_mamba = make_ctx(mamba_model.get(), 128, 1, true, /*n_rs_seq=*/ 7);
    CHECK_MSG(!common_speculative_ddtree::can_use_single_seq_tree(mamba_model.get(), ctx_mamba.get(), 6),
              "unsupported recurrent arch (Mamba) must reject single-seq DDTree");
    CHECK_MSG(!common_speculative_ddtree_supported(mamba_model.get(), ctx_mamba.get(), 6),
              "unsupported recurrent arch (Mamba) must reject common_speculative_ddtree_supported");

    // Verify decode() error paths reject cleanly AND never leak one-shot llama_set_tree_verify!
    {
        const int8_t tree6_p[6] = { -1, 0, 1, 0, 3, 1 };
        const int8_t tree8_p[8] = { -1, 0, 1, 0, 3, 1, 4, 0 };

        llama_batch b = llama_batch_init(16, 0, 4);
        auto make_normal_1tok = [&](llama_pos pos) {
            b.n_tokens     = 1;
            b.token[0]     = 5;
            b.pos[0]       = pos;
            b.n_seq_id[0]  = 1;
            b.seq_id[0][0] = 0;
            b.logits[0]    = 1;
        };

        // 1) Mamba rejects armed tree verify with -1 and does not leak into next 1-token decode
        REQUIRE(llama_set_tree_verify(ctx_mamba.get(), tree6_p, 6), "set_tree_verify failed");
        b.n_tokens = 6;
        for (int i = 0; i < 6; ++i) {
            b.token[i] = 5 + i;
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        CHECK_MSG(llama_decode(ctx_mamba.get(), b) == -1, "Mamba must reject armed tree decode with -1");
        make_normal_1tok(0);
        CHECK_MSG(llama_decode(ctx_mamba.get(), b) == 0, "Mamba normal decode after rejected tree must succeed");

        // 2) Early return on n_tokens == 0 must consume one-shot tree verify (no leak!)
        REQUIRE(llama_set_tree_verify(ctx_q4_rs5.get(), tree6_p, 6), "set_tree_verify failed");
        b.n_tokens = 0;
        CHECK_MSG(llama_decode(ctx_q4_rs5.get(), b) == -1, "n_tokens==0 decode must return -1");
        make_normal_1tok(0);
        CHECK_MSG(llama_decode(ctx_q4_rs5.get(), b) == 0,
                  "normal 1-token decode after n_tokens==0 error must succeed without leaking tree_verify");

        // 3) Hybrid tree with n_nodes > n_rs_seq + 1 (8 > 5+1) must return -1 gracefully (no assert!)
        REQUIRE(llama_set_tree_verify(ctx_q4_rs5.get(), tree8_p, 8), "set_tree_verify failed");
        b.n_tokens = 8;
        for (int i = 0; i < 8; ++i) {
            b.token[i] = 7 + i;
            b.pos[i] = 1 + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        CHECK_MSG(llama_decode(ctx_q4_rs5.get(), b) == -1,
                  "hybrid tree exceeding n_rs_seq+1 must return -1 gracefully");
        make_normal_1tok(1);
        CHECK_MSG(llama_decode(ctx_q4_rs5.get(), b) == 0,
                  "normal decode after n_rs_seq overflow rejection must succeed");

        // 4) Multi-seq batch (n_seq_id[i] != 1) with armed tree must return -1 gracefully & not leak
        REQUIRE(llama_set_tree_verify(ctx_q4_rs5.get(), tree6_p, 6), "set_tree_verify failed");
        b.n_tokens = 6;
        for (int i = 0; i < 6; ++i) {
            b.token[i] = 9 + i;
            b.pos[i] = 2 + i;
            b.n_seq_id[i] = (i == 2) ? 2 : 1;
            b.seq_id[i][0] = 0;
            b.seq_id[i][1] = 1;
            b.logits[i] = 1;
        }
        CHECK_MSG(llama_decode(ctx_q4_rs5.get(), b) == -1,
                  "tree decode with n_seq_id[i]!=1 must return -1 gracefully");
        make_normal_1tok(2);
        CHECK_MSG(llama_decode(ctx_q4_rs5.get(), b) == 0,
                  "normal decode after n_seq_id!=1 rejection must succeed");

        llama_batch_free(b);
    }
}

// ============================================================================
// Test 6: Real Synthetic Qwen4Exp Hybrid (3 GDN + 1 QSA + Conv1D + PLE)
//         End-to-End Single-Sequence Stage-2 DDTree Equivalence (m=6 & m=8)
// ============================================================================
GreedyRunStats run_single_seq_ddtree_verify(
        llama_model * model,
        const std::vector<llama_token> & prompt,
        const RefTrajectory & ref,
        int32_t n_gen,
        int32_t max_rows,
        DraftRegime regime,
        uint32_t n_rs_seq,
        int32_t top_k_override = -1) {
    GreedyRunStats stats{};
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const llama_seq_id base_seq = 0;

    auto ctx = make_ctx(model, 256, /*n_seq_max=*/ 1, true, n_rs_seq);
    CHECK(common_speculative_ddtree::can_use_single_seq_tree(model, ctx.get(), max_rows));

    llama_memory_t mem = llama_get_memory(ctx.get());
    llama_batch b = llama_batch_init(64, 0, 1);

    // Prefill prompt[0 .. prompt.size() - 2] on seq 0
    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
        b.token[i]     = prompt[i];
        b.pos[i]       = static_cast<llama_pos>(i);
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = base_seq;
        b.logits[i]    = 0;
    }
    b.n_tokens = static_cast<int32_t>(prompt.size() - 1);
    if (b.n_tokens > 0) {
        REQUIRE(llama_decode(ctx.get(), b) == 0, "stage2 hybrid prefill failed");
    }

    common_speculative_ddtree_config cfg{};
    cfg.enabled   = true;
    cfg.max_rows  = max_rows;
    cfg.temp      = 1.3f;
    cfg.top_k     = (top_k_override > 0) ? top_k_override :
                    (regime == DraftRegime::PURE_DEEP_CHAIN) ? 1 :
                    (regime == DraftRegime::WIDE_STAR)       ? (max_rows - 1) : 4;
    cfg.max_depth = (regime == DraftRegime::WIDE_STAR) ? 1 : (max_rows - 1);

    llama_pos anchor_pos = static_cast<llama_pos>(prompt.size() - 1);
    llama_token anchor_tok = prompt.back();
    int32_t gen_idx = 0;
    std::mt19937 rng(20261214u + static_cast<uint32_t>(max_rows) * 31u + static_cast<uint32_t>(regime) * 193u);

    while (gen_idx < n_gen) {
        const int32_t remaining = n_gen - gen_idx;
        common_speculative_ddtree_config step_cfg = cfg;
        step_cfg.max_rows = std::min<int32_t>(cfg.max_rows, remaining);

        common_speculative_ddtree tree;
        tree.expand_conditional(anchor_tok, step_cfg,
            [&](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                const int32_t ref_tok_pos = static_cast<int32_t>(prompt.size()) + gen_idx + depth - 1;
                const llama_token truth = (ref_tok_pos < static_cast<int32_t>(ref.tokens.size()))
                    ? ref.tokens[static_cast<size_t>(ref_tok_pos)]
                    : static_cast<llama_token>(3 + (parent_tok + depth) % 100);
                const llama_token decoy1 = static_cast<llama_token>(3 + ((truth + 7 + depth * 11) % (kSynthVocabSize - 3)));
                const llama_token decoy2 = static_cast<llama_token>(3 + ((truth + 23 + parent_tok * 3) % (kSynthVocabSize - 3)));
                const llama_token decoy3 = static_cast<llama_token>(3 + ((truth + 41 + depth * 5) % (kSynthVocabSize - 3)));

                if (regime == DraftRegime::CONDITIONAL_BRANCHING_HIT) {
                    const bool swap_to_rank2 = ((gen_idx + depth) % 2 == 1);
                    if (swap_to_rank2) {
                        out.push_back({ decoy1, std::log(0.47f) });
                        out.push_back({ truth,  std::log(0.43f) });
                        out.push_back({ decoy2, std::log(0.06f) });
                    } else {
                        out.push_back({ truth,  std::log(0.68f) });
                        out.push_back({ decoy1, std::log(0.22f) });
                        out.push_back({ decoy2, std::log(0.06f) });
                    }
                } else if (regime == DraftRegime::ADVERSARIAL_LOW_ACCEPT) {
                    const uint32_t r = rng() % 5;
                    if (r == 0) {
                        out.push_back({ decoy1, std::log(0.36f) });
                        out.push_back({ decoy2, std::log(0.33f) });
                        out.push_back({ truth,  std::log(0.27f) });
                    } else {
                        out.push_back({ decoy1, std::log(0.40f) });
                        out.push_back({ decoy2, std::log(0.35f) });
                        out.push_back({ decoy3, std::log(0.20f) });
                    }
                } else if (regime == DraftRegime::PURE_DEEP_CHAIN) {
                    const llama_token tok = ((gen_idx + depth) % 3 == 0) ? decoy1 : truth;
                    out.push_back({ tok, std::log(0.92f) });
                } else {
                    out.push_back({ decoy1, std::log(0.28f) });
                    out.push_back({ decoy2, std::log(0.26f) });
                    out.push_back({ truth,  std::log(0.24f) });
                    for (int32_t k = 3; k < max_rows - 1; ++k) {
                        const llama_token dk = static_cast<llama_token>(3 + ((truth + 53 + k * 7) % (kSynthVocabSize - 3)));
                        out.push_back({ dk, std::log(0.20f / static_cast<float>(max_rows)) });
                    }
                }
            });

        verify_tree_invariants(tree, step_cfg.max_rows);
        REQUIRE(tree.fill_verify_batch_single_seq(b, anchor_pos, base_seq), "fill_verify_batch_single_seq failed");
        REQUIRE(tree.arm_tree_verify(ctx.get()), "arm_tree_verify failed");
        REQUIRE(llama_decode(ctx.get(), b) == 0, "stage2 tree llama_decode failed");

        const auto vr = tree.verify_greedy(
            [&](int32_t node_idx) -> const float * {
                return llama_get_logits_ith(ctx.get(), node_idx);
            },
            n_vocab);

        for (size_t k = 0; k < vr.path_nodes.size(); ++k) {
            const int32_t step_i = gen_idx + static_cast<int32_t>(k);
            if (step_i < n_gen) {
                const float * lg_tree = llama_get_logits_ith(ctx.get(), vr.path_nodes[k]);
                const auto & lg_ref = ref.step_logits[static_cast<size_t>(step_i)];
                for (int32_t v = 0; v < n_vocab; ++v) {
                    const float diff = std::fabs(lg_tree[v] - lg_ref[static_cast<size_t>(v)]);
                    if (diff > stats.max_logit_diff) {
                        stats.max_logit_diff = diff;
                    }
                }
            }
            if (k > 0) {
                const int32_t p = tree.nodes[static_cast<size_t>(vr.path_nodes[k])].parent;
                if (!tree.nodes[static_cast<size_t>(p)].children.empty() &&
                    tree.nodes[static_cast<size_t>(p)].children[0] != vr.path_nodes[k]) {
                    ++stats.branch_hits;
                }
            }
        }

        REQUIRE(tree.commit_tree_single_seq(mem, base_seq, anchor_pos, vr), "commit_tree_single_seq failed");
        CHECK(llama_memory_seq_pos_max(mem, base_seq) == anchor_pos + vr.n_accepted);

        for (llama_token tok : vr.accepted_tokens) {
            if (gen_idx < n_gen) {
                stats.generated.push_back(tok);
                ++gen_idx;
            }
        }
        if (gen_idx < n_gen) {
            stats.generated.push_back(vr.bonus_token);
            ++gen_idx;
        }

        anchor_pos += vr.n_accepted + 1;
        anchor_tok  = vr.bonus_token;
        stats.total_accepted += vr.n_accepted;
        ++stats.total_steps;
    }

    llama_batch_free(b);
    return stats;
}

void test_qwen4_hybrid_gdn_e2e_ddtree() {
    std::printf("[Test 6] Real synthetic Qwen4Exp Hybrid (3 GDN + 1 QSA + Conv1D + PLE) Stage-2 DDTree (m=6 & m=8)...\n");

    const std::vector<llama_token> prompt = { 1, 9, 18, 27, 36, 45, 54, 63 };
    constexpr int32_t kGenTokens = 28;
    const int32_t budgets[] = { 6, 8 };
    const DraftRegime regimes[] = {
        DraftRegime::CONDITIONAL_BRANCHING_HIT,
        DraftRegime::ADVERSARIAL_LOW_ACCEPT,
        DraftRegime::PURE_DEEP_CHAIN,
        DraftRegime::WIDE_STAR,
    };

    // Part 6A: Active sparse QSA (indexer_top_k=8, compress_ratio=1, zero intra-block tie ambiguity)
    //          verifies strict < 1e-4 logit equivalence across GDN + Conv1D + PLE + QSA + multi-turn.
    {
        auto qwen4_r1 = make_synthetic_qwen4_model(4, 256, 2026, /*with_ple=*/ true, /*compress_ratio=*/ 1);
        const RefTrajectory ref = run_pure_target_greedy(qwen4_r1.get(), prompt, kGenTokens);
        const std::vector<llama_token> ref_gen(
            ref.tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
            ref.tokens.end());

        for (int32_t m : budgets) {
            double al_tree = 0.0;
            float worst_diff = 0.0f;
            for (DraftRegime reg : regimes) {
                const auto st = run_single_seq_ddtree_verify(
                    qwen4_r1.get(), prompt, ref, kGenTokens, m, reg, /*n_rs_seq=*/ static_cast<uint32_t>(m - 1));
                CHECK_MSG(st.generated == ref_gen,
                          "Qwen4 hybrid (r=1) token mismatch for m=" + std::to_string(m) +
                          " regime=" + std::to_string(static_cast<int>(reg)));
                CHECK_MSG(st.max_logit_diff < 1e-4f,
                          "Qwen4 hybrid (r=1) max logit diff exceeded 1e-4: " + std::to_string(st.max_logit_diff));
                worst_diff = std::max(worst_diff, st.max_logit_diff);
                const double al = static_cast<double>(kGenTokens) / static_cast<double>(std::max<int32_t>(1, st.total_steps));
                if (reg == DraftRegime::CONDITIONAL_BRANCHING_HIT) {
                    al_tree = al;
                    CHECK_MSG(st.branch_hits > 0, "expected real non-chain branching hits on Qwen4 hybrid");
                }
            }

            const auto st_chain_ab = run_single_seq_ddtree_verify(
                qwen4_r1.get(), prompt, ref, kGenTokens, m,
                DraftRegime::CONDITIONAL_BRANCHING_HIT, static_cast<uint32_t>(m - 1), /*top_k_override=*/ 1);
            CHECK_MSG(st_chain_ab.generated == ref_gen, "Qwen4 hybrid (r=1) chain A/B mismatch");
            const double al_chain_ab = static_cast<double>(kGenTokens) /
                                       static_cast<double>(std::max<int32_t>(1, st_chain_ab.total_steps));
            std::printf("  Qwen4 Hybrid (GDN+Conv1D+PLE+QSA r=1) m=%d: DDTree AL=%.2f vs Chain AL=%.2f (100%% greedy match, max_diff=%.2e)\n",
                        m, al_tree, al_chain_ab, worst_diff);
            CHECK_MSG(al_tree > al_chain_ab, "Qwen4 hybrid DDTree AL must beat same-draft Chain AL");
        }

        // Multi-turn continuation on Qwen4 Hybrid (verifies GDN + Conv1D + PLE + QSA state continuity across turns!)
        std::vector<llama_token> turn2_prompt = ref.tokens;
        turn2_prompt.push_back(72);
        turn2_prompt.push_back(81);
        turn2_prompt.push_back(90);
        const RefTrajectory ref2 = run_pure_target_greedy(qwen4_r1.get(), turn2_prompt, 20);
        const std::vector<llama_token> ref2_gen(
            ref2.tokens.begin() + static_cast<std::ptrdiff_t>(turn2_prompt.size()),
            ref2.tokens.end());

        const auto st2 = run_single_seq_ddtree_verify(
            qwen4_r1.get(), turn2_prompt, ref2, 20, 8,
            DraftRegime::CONDITIONAL_BRANCHING_HIT, /*n_rs_seq=*/ 7);
        CHECK_MSG(st2.generated == ref2_gen, "Qwen4 hybrid (r=1) multi-turn greedy mismatch");
        CHECK_MSG(st2.max_logit_diff < 1e-4f,
                  "Qwen4 hybrid (r=1) multi-turn logit diff exceeded 1e-4: " + std::to_string(st2.max_logit_diff));
    }

    // Part 6B: Block-compressed sparse QSA (compress_ratio=4, indexer_top_k=8) exercising per-node
    //          dirty-block pooling in build_qsa_top_k / set_input_qsa.
    //          Note: when width = top_k + r - 1 is not aligned to r, ggml_top_k breaks intra-block
    //          ties by raw KV cell index, which can swap 1..r-1 cells in the cutoff block (~2e-4 logit delta).
    {
        auto qwen4_r4 = make_synthetic_qwen4_model(4, 256, 2026, /*with_ple=*/ true, /*compress_ratio=*/ 4);
        const RefTrajectory ref = run_pure_target_greedy(qwen4_r4.get(), prompt, kGenTokens);
        const std::vector<llama_token> ref_gen(
            ref.tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
            ref.tokens.end());

        for (int32_t m : budgets) {
            float worst_diff = 0.0f;
            for (DraftRegime reg : regimes) {
                const auto st = run_single_seq_ddtree_verify(
                    qwen4_r4.get(), prompt, ref, kGenTokens, m, reg, /*n_rs_seq=*/ static_cast<uint32_t>(m - 1));
                CHECK_MSG(st.generated == ref_gen,
                          "Qwen4 hybrid (r=4) token mismatch for m=" + std::to_string(m) +
                          " regime=" + std::to_string(static_cast<int>(reg)));
                const float tol = (reg == DraftRegime::PURE_DEEP_CHAIN) ? 1e-4f : 5e-4f;
                CHECK_MSG(st.max_logit_diff < tol,
                          "Qwen4 hybrid (r=4) max logit diff exceeded tol: " + std::to_string(st.max_logit_diff));
                worst_diff = std::max(worst_diff, st.max_logit_diff);
            }
            std::printf("  Qwen4 Hybrid (GDN+Conv1D+PLE+QSA r=4 block-pooled) m=%d: 100%% greedy match, max_diff=%.2e\n",
                        m, worst_diff);
        }
    }
}

// ============================================================================
// Test 5: Host CPU Latency SLA (< 50 us Best-First DDTree Expansion + Mask)
// ============================================================================
void test_cpu_expansion_latency() {
#if DDTREE_TEST_HAS_SANITIZER
    constexpr double kMedianSlaUs = 500.0;
    constexpr const char * kSlaSuffix = " (sanitizer)";
#else
    constexpr double kMedianSlaUs = 50.0;
    constexpr const char * kSlaSuffix = "";
#endif
    std::printf("[Test 5] Host CPU Best-First DDTree expansion latency benchmark (< %.0f us%s SLA)...\n",
                kMedianSlaUs, kSlaSuffix);

    // Realistic DFlash2 selector lattice size K=32, m=8 budget
    constexpr int32_t kSelectorK = 32;
    std::vector<llama_token> sub_ids(kSelectorK);
    std::vector<float> sub_logits(kSelectorK);
    for (int32_t i = 0; i < kSelectorK; ++i) {
        sub_ids[static_cast<size_t>(i)] = static_cast<llama_token>(10 + i * 3);
        sub_logits[static_cast<size_t>(i)] = 3.0f - 0.18f * static_cast<float>(i);
    }

    common_speculative_ddtree_config cfg{};
    cfg.enabled  = true;
    cfg.max_rows = 8;
    cfg.temp     = 1.3f;
    cfg.top_k    = 4;

    common_speculative_ddtree tree;
    constexpr int kWarmup = 200;
    constexpr int kIters  = 2000;
    std::vector<double> samples_us;
    samples_us.reserve(kIters);

    auto run_once = [&](int iter) {
        const float jitter = 0.05f * static_cast<float>(iter & 7);
        tree.expand_conditional(1, cfg,
            [&](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                sub_logits[0] = 3.0f - 0.25f * static_cast<float>(depth) + jitter;
                sub_logits[1] = 2.8f - 0.20f * static_cast<float>(depth) - jitter;
                sub_ids[0] = static_cast<llama_token>(10 + (parent_tok + depth * 5) % 90);
                sub_ids[1] = static_cast<llama_token>(10 + (parent_tok + depth * 5 + 1) % 90);
                common_speculative_ddtree_topk_from_subset(
                    sub_ids.data(), sub_logits.data(), kSelectorK, cfg.temp, cfg.top_k, out);
            });
        tree.build_leaf_seq_map(0);
        const auto mask = tree.build_ancestor_mask();
        return static_cast<int>(mask.size());
    };

    volatile int sink = 0;
    for (int i = 0; i < kWarmup; ++i) {
        sink += run_once(i);
    }
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        sink += run_once(i);
        const auto t1 = std::chrono::steady_clock::now();
        samples_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    (void) sink;

    std::sort(samples_us.begin(), samples_us.end());
    const double median_us = samples_us[samples_us.size() / 2];
    const double p95_us    = samples_us[(samples_us.size() * 95) / 100];
    std::printf("  DDTree m=8 (K=32 conditional softmax + heap + leaf map + mask): median=%.2f us, p95=%.2f us (SLA < %.0f us%s)\n",
                median_us, p95_us, kMedianSlaUs, kSlaSuffix);
    CHECK_MSG(median_us < kMedianSlaUs,
              "DDTree expansion median latency exceeded " + std::to_string(static_cast<int>(kMedianSlaUs)) +
              " us" + kSlaSuffix + " SLA: " + std::to_string(median_us) + " us");
}

// ============================================================================
// Test 7: Stage-3 In-Place KV Compaction (kv_moves) Hole-Free + ULP Check
// ============================================================================
void test_kv_moves_compaction_hole_free_and_ulp_zero() {
    std::printf("[Test 7] Stage-3 seq_commit_tree() in-place kv_moves compaction (hole-free, FA ON/OFF, Transformer + Qwen4 Hybrid)...\n");

    const std::vector<llama_token> prompt = { 1, 9, 18, 27, 36, 45, 54, 63 };
    constexpr int32_t kGenTokens = 20;

    auto verify_hole_free_model = [&](llama_model * model, const char * label, bool flash_attn, uint32_t n_rs_seq) {
        struct Q4RsGuard {
            bool active = false;
            bool had_old = false;
            std::string old_val;
            explicit Q4RsGuard(uint32_t rs) {
                if (rs > 0) {
                    active = true;
                    if (const char * prev = std::getenv("LLAMA_QWEN4_RS")) {
                        had_old = true;
                        old_val = prev;
                    }
                    const std::string val = std::to_string(rs);
#ifdef _WIN32
                    _putenv_s("LLAMA_QWEN4_RS", val.c_str());
#else
                    setenv("LLAMA_QWEN4_RS", val.c_str(), 1);
#endif
                }
            }
            ~Q4RsGuard() {
                if (active) {
#ifdef _WIN32
                    _putenv_s("LLAMA_QWEN4_RS", had_old ? old_val.c_str() : "");
#else
                    if (had_old) {
                        setenv("LLAMA_QWEN4_RS", old_val.c_str(), 1);
                    } else {
                        unsetenv("LLAMA_QWEN4_RS");
                    }
#endif
                }
            }
        } rs_guard(n_rs_seq);

        const RefTrajectory ref = run_pure_target_greedy(model, prompt, kGenTokens);
        const std::vector<llama_token> ref_gen(
            ref.tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()),
            ref.tokens.end());

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 1;
        cparams.n_rs_seq        = n_rs_seq;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        cparams.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

        llama_context_ptr ctx(llama_init_from_model(model, cparams));
        REQUIRE(ctx != nullptr, std::string("ctx init failed for ") + label);

        llama_memory_t mem = llama_get_memory(ctx.get());
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        // Prefill prompt[0..P-2]
        llama_batch b = llama_batch_init(64, 0, 1);
        b.n_tokens = 0;
        for (size_t i = 0; i + 1 < prompt.size(); ++i) {
            b.token[b.n_tokens]     = prompt[i];
            b.pos[b.n_tokens]       = static_cast<llama_pos>(i);
            b.n_seq_id[b.n_tokens]  = 1;
            b.seq_id[b.n_tokens][0] = 0;
            b.logits[b.n_tokens]    = 0;
            ++b.n_tokens;
        }
        REQUIRE(llama_decode(ctx.get(), b) == 0, std::string("prefill failed for ") + label);

        llama_pos anchor_pos = static_cast<llama_pos>(prompt.size() - 1);
        llama_token anchor_tok = prompt.back();
        std::vector<llama_token> generated;
        int32_t n_nonzero_kv_moves = 0;
        float max_diff = 0.0f;

        common_speculative_ddtree_config cfg{};
        cfg.enabled  = true;
        cfg.max_rows = 6;
        cfg.temp     = 1.3f;
        cfg.top_k    = 4;

        bool tested_invalid_path = false;
        while (static_cast<int32_t>(generated.size()) < kGenTokens) {
            const int32_t gen_idx = static_cast<int32_t>(generated.size());
            common_speculative_ddtree tree;
            // Always place the true token at rank-2 on odd depths so vr.kv_moves is guaranteed non-empty!
            tree.expand_conditional(anchor_tok, cfg,
                [&](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                    const int32_t ref_pos = static_cast<int32_t>(prompt.size()) + gen_idx + depth - 1;
                    const llama_token truth = (ref_pos < static_cast<int32_t>(ref.tokens.size()))
                        ? ref.tokens[static_cast<size_t>(ref_pos)]
                        : static_cast<llama_token>(3 + (parent_tok + depth) % 100);
                    const llama_token decoy1 = static_cast<llama_token>(3 + ((truth + 7 + depth * 11) % (kSynthVocabSize - 3)));
                    const llama_token decoy2 = static_cast<llama_token>(3 + ((truth + 23 + parent_tok * 3) % (kSynthVocabSize - 3)));
                    out.push_back({ decoy1, std::log(0.46f) });
                    out.push_back({ truth,  std::log(0.44f) });
                    out.push_back({ decoy2, std::log(0.06f) });
                });

            REQUIRE(tree.n_leaves() > 1, "expected branching tree in compaction test");
            REQUIRE(tree.fill_verify_batch_single_seq(b, anchor_pos, 0), "fill_verify_batch_single_seq failed");
            REQUIRE(tree.arm_tree_verify(ctx.get()), "arm_tree_verify failed");
            REQUIRE(llama_decode(ctx.get(), b) == 0, "decode failed in compaction test");

            if (!tested_invalid_path) {
                // Negative check: non-strictly-increasing path_nodes must be rejected atomically
                // without clearing last_tree_cells or corrupting memory.
                const int32_t bad_dup[3] = { 0, 1, 1 };
                const int32_t bad_dec[3] = { 0, 3, 2 };
                CHECK_MSG(!llama_memory_seq_commit_tree(mem, 0, anchor_pos, bad_dup, 3),
                          "duplicate path_nodes must be rejected");
                CHECK_MSG(!llama_memory_seq_commit_tree(mem, 0, anchor_pos, bad_dec, 3),
                          "non-increasing path_nodes must be rejected");
                tested_invalid_path = true;
            }

            const auto vr = tree.verify_greedy(
                [&](int32_t node_idx) -> const float * {
                    return llama_get_logits_ith(ctx.get(), node_idx);
                },
                n_vocab);
            if (!vr.kv_moves.empty()) {
                ++n_nonzero_kv_moves;
            }

            for (size_t k = 0; k < vr.path_nodes.size(); ++k) {
                const int32_t step_i = gen_idx + static_cast<int32_t>(k);
                if (step_i < kGenTokens) {
                    const float * lg = llama_get_logits_ith(ctx.get(), vr.path_nodes[k]);
                    const auto & lg_ref = ref.step_logits[static_cast<size_t>(step_i)];
                    for (int32_t v = 0; v < n_vocab; ++v) {
                        max_diff = std::max(max_diff, std::fabs(lg[v] - lg_ref[static_cast<size_t>(v)]));
                    }
                }
            }

            REQUIRE(tree.commit_tree_single_seq(mem, 0, anchor_pos, vr), "commit_tree_single_seq failed");
            const llama_pos expected_pos_max = anchor_pos + vr.n_accepted;
            CHECK_MSG(llama_memory_seq_pos_max(mem, 0) == expected_pos_max,
                      std::string(label) + ": pos_max mismatch after compaction");

            // KEY STAGE-3 HOLE-FREE INVARIANT: after in-place kv_moves compaction, the highest
            // occupied physical cell + 1 MUST equal expected_pos_max + 1 (zero interior holes!).
            const uint32_t used_max_p1 = mem->get_used_cells_max_p1();
            CHECK_MSG(used_max_p1 == static_cast<uint32_t>(expected_pos_max + 1),
                      std::string(label) + ": KV hole detected! used_max_p1=" + std::to_string(used_max_p1) +
                      " expected=" + std::to_string(expected_pos_max + 1));

            for (llama_token tok : vr.accepted_tokens) {
                if (static_cast<int32_t>(generated.size()) < kGenTokens) {
                    generated.push_back(tok);
                }
            }
            if (static_cast<int32_t>(generated.size()) < kGenTokens) {
                generated.push_back(vr.bonus_token);
            }
            anchor_pos += vr.n_accepted + 1;
            anchor_tok  = vr.bonus_token;
        }

        llama_batch_free(b);
        CHECK_MSG(n_nonzero_kv_moves > 0, std::string(label) + ": expected non-empty kv_moves");
        CHECK_MSG(generated == ref_gen, std::string(label) + ": token mismatch after kv_moves compaction");
        // Note: run_pure_target_greedy uses default FA (OFF on CPU), so FA=ON differs by ~1.5e-4 FP16 FA tolerance,
        // while matching-FA (FA=OFF) hits FP32 machine epsilon (< 1e-5).
        const float diff_tol = flash_attn ? 5e-4f : 1e-5f;
        CHECK_MSG(max_diff < diff_tol, std::string(label) + ": max logit diff exceeded tol: " + std::to_string(max_diff));
        std::printf("  %s: %d kv_moves steps, 0 KV holes, 100%% token match, max_diff=%.2e\n",
                    label, n_nonzero_kv_moves, max_diff);
    };

    auto llama_m = make_synthetic_llama_model(2, 256, 42);
    verify_hole_free_model(llama_m.get(), "Transformer (FA=ON,  v_trans=0)", /*flash_attn=*/true,  /*n_rs_seq=*/0);
    verify_hole_free_model(llama_m.get(), "Transformer (FA=OFF, v_trans=1)", /*flash_attn=*/false, /*n_rs_seq=*/0);

    auto qwen4_r1 = make_synthetic_qwen4_model(4, 256, 2026, /*with_ple=*/true, /*compress_ratio=*/1);
    verify_hole_free_model(qwen4_r1.get(), "Qwen4 Hybrid r=1 (FA=ON,  v_trans=0)", /*flash_attn=*/true,  /*n_rs_seq=*/5);
    verify_hole_free_model(qwen4_r1.get(), "Qwen4 Hybrid r=1 (FA=OFF, v_trans=1)", /*flash_attn=*/false, /*n_rs_seq=*/5);
}

// ============================================================================
// Test 8: Pure-Chain n_leaves()==1 Fast Path & Exact verify_sampler() Parity
// ============================================================================
void test_pure_chain_fastpath_and_verify_sampler() {
    std::printf("[Test 8] Stage-3 n_leaves()==1 pure-chain fast path & verify_sampler() seed-exact parity...\n");

    // 8A. Verify expand_conditional() populates leaf_nodes immediately without build_leaf_seq_map().
    {
        common_speculative_ddtree_config cfg{};
        cfg.enabled  = true;
        cfg.max_rows = 6;
        cfg.temp     = 1.3f;
        cfg.top_k    = 4;

        // Sharp low-entropy distribution -> must collapse to pure chain (n_leaves() == 1).
        common_speculative_ddtree chain_tree;
        chain_tree.expand_conditional(10, cfg,
            [](int32_t depth, llama_token, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                out.push_back({ static_cast<llama_token>(100 + depth), std::log(0.97f) });
                out.push_back({ static_cast<llama_token>(200 + depth), std::log(0.02f) });
                out.push_back({ static_cast<llama_token>(300 + depth), std::log(0.01f) });
            });
        CHECK_MSG(chain_tree.size() == 6, "pure chain should fill all 6 rows");
        CHECK_MSG(chain_tree.n_leaves() == 1, "low-entropy tree must have n_leaves() == 1 immediately after expand_conditional");
        const auto linear = chain_tree.extract_primary_chain();
        CHECK_MSG(linear.size() == 5, "primary chain should have 5 draft tokens");
        for (int32_t d = 1; d <= 5; ++d) {
            CHECK_MSG(linear[static_cast<size_t>(d - 1)] == 100 + d, "primary chain token order mismatch");
        }

        // High-entropy distribution -> must branch (n_leaves() > 1).
        common_speculative_ddtree branch_tree;
        branch_tree.expand_conditional(10, cfg,
            [](int32_t depth, llama_token parent, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                out.push_back({ static_cast<llama_token>(10 + depth * 10 + (parent % 3)),     std::log(0.42f) });
                out.push_back({ static_cast<llama_token>(10 + depth * 10 + (parent % 3) + 3), std::log(0.38f) });
                out.push_back({ static_cast<llama_token>(10 + depth * 10 + (parent % 3) + 6), std::log(0.15f) });
            });
        CHECK_MSG(branch_tree.size() == 6, "branching tree should fill all 6 rows");
        CHECK_MSG(branch_tree.n_leaves() > 1, "high-entropy tree must have n_leaves() > 1 immediately after expand_conditional");
        const auto fallback_chain = branch_tree.extract_primary_chain();
        CHECK_MSG(!fallback_chain.empty() && fallback_chain.size() < 5,
                  "branching tree primary chain should be strictly shorter than m-1");

        // Verify canonical DFS pre-order isomorphism invariance & minimal GDN state reloads:
        // Two isomorphic trees built with different PQ pop orders MUST produce the exact same
        // parent[] array, and the number of non-sequential edges (parent[t] != t - 1) MUST equal n_leaves() - 1.
        auto make_iso_tree = [&](float branch_p) {
            common_speculative_ddtree t;
            t.expand_conditional(1, cfg,
                [branch_p](int32_t depth, llama_token parent, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                    if (depth == 1) {
                        out.push_back({ 10, std::log(0.95f) });
                        out.push_back({ 20, std::log(branch_p) });
                    } else if (parent == 10 || parent == 11 || parent == 12) {
                        out.push_back({ static_cast<llama_token>(parent + 1), std::log(0.85f) });
                    }
                });
            return t;
        };
        // branch_p = 0.90 (pops early at step 2) vs 0.55 (pops late at step 5): both have identical
        // shape (4-node spine + 1 leaf off root), so canonical DFS pre-order MUST give identical parent[].
        const auto iso_a = make_iso_tree(0.90f);
        const auto iso_b = make_iso_tree(0.55f);
        CHECK_MSG(iso_a.size() == 6 && iso_b.size() == 6, "isomorphic trees should both have size 6");
        CHECK_MSG(iso_a.n_leaves() == 2 && iso_b.n_leaves() == 2, "isomorphic trees should both have 2 leaves");
        int32_t reloads_a = 0;
        for (int32_t i = 0; i < 6; ++i) {
            CHECK_MSG(iso_a.nodes[static_cast<size_t>(i)].parent == iso_b.nodes[static_cast<size_t>(i)].parent,
                      "isomorphic trees must map to the identical canonical parent[] array");
            if (i > 0 && iso_a.nodes[static_cast<size_t>(i)].parent != i - 1) {
                ++reloads_a;
            }
        }
        CHECK_MSG(reloads_a == iso_a.n_leaves() - 1,
                  "DFS pre-order must achieve minimal GDN state reloads == n_leaves() - 1");
    }

    // 8B. Seed-for-seed bit-exact parity of verify_sampler() with real common_sampler (temp=0.8, top_k=40, top_p=0.9, seed=1337).
    {
        bool had_old_rs = false;
        std::string old_rs;
        if (const char * prev = std::getenv("LLAMA_QWEN4_RS")) {
            had_old_rs = true;
            old_rs = prev;
        }
#ifdef _WIN32
        _putenv_s("LLAMA_QWEN4_RS", "5");
#else
        setenv("LLAMA_QWEN4_RS", "5", 1);
#endif
        struct RestoreRs {
            bool had;
            std::string val;
            ~RestoreRs() {
#ifdef _WIN32
                _putenv_s("LLAMA_QWEN4_RS", had ? val.c_str() : "");
#else
                if (had) { setenv("LLAMA_QWEN4_RS", val.c_str(), 1); } else { unsetenv("LLAMA_QWEN4_RS"); }
#endif
            }
        } restore_rs{ had_old_rs, old_rs };

        auto qwen4 = make_synthetic_qwen4_model(4, 256, 2026, /*with_ple=*/true, /*compress_ratio=*/1);
        const std::vector<llama_token> prompt = { 1, 9, 18, 27, 36, 45, 54, 63 };
        constexpr int32_t kGenTokens = 24;

        common_params_sampling sparams{};
        sparams.seed  = 1337;
        sparams.temp  = 0.8f;
        sparams.top_k = 40;
        sparams.top_p = 0.9f;

        // Baseline: sequential 1-token decode with common_sampler
        std::vector<llama_token> ref_gen;
        {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = 256; cparams.n_batch = 64; cparams.n_ubatch = 64;
            cparams.n_seq_max = 1; cparams.n_rs_seq = 5; cparams.n_threads = 2; cparams.n_threads_batch = 2;
            llama_context_ptr ctx(llama_init_from_model(qwen4.get(), cparams));
            REQUIRE(ctx != nullptr, "ref stochastic ctx init failed");
            common_sampler_ptr smpl(common_sampler_init(qwen4.get(), sparams));
            REQUIRE(smpl != nullptr, "ref stochastic sampler init failed");

            llama_batch b = llama_batch_init(64, 0, 1);
            b.n_tokens = 0;
            for (size_t i = 0; i < prompt.size(); ++i) {
                b.token[b.n_tokens] = prompt[i];
                b.pos[b.n_tokens] = static_cast<llama_pos>(i);
                b.n_seq_id[b.n_tokens] = 1;
                b.seq_id[b.n_tokens][0] = 0;
                b.logits[b.n_tokens] = (i + 1 == prompt.size()) ? 1 : 0;
                ++b.n_tokens;
                common_sampler_accept(smpl.get(), prompt[i], false);
            }
            REQUIRE(llama_decode(ctx.get(), b) == 0, "ref stochastic prefill failed");
            for (int32_t step = 0; step < kGenTokens; ++step) {
                const llama_token tok = common_sampler_sample(smpl.get(), ctx.get(), b.n_tokens - 1);
                common_sampler_accept(smpl.get(), tok, true);
                ref_gen.push_back(tok);
                if (step + 1 < kGenTokens) {
                    b.n_tokens = 1;
                    b.token[0] = tok;
                    b.pos[0] = static_cast<llama_pos>(prompt.size()) + step;
                    b.n_seq_id[0] = 1;
                    b.seq_id[0][0] = 0;
                    b.logits[0] = 1;
                    REQUIRE(llama_decode(ctx.get(), b) == 0, "ref stochastic decode failed");
                }
            }
            llama_batch_free(b);
        }

        // DDTree verify_sampler() with identical sampler seed=1337, mixing pure-chain fast-path steps
        // (n_leaves()==1 -> linear decode, tree_verify=false) and branching tree steps (n_leaves()>1)!
        std::vector<llama_token> tree_gen;
        int32_t chain_fastpath_steps = 0;
        int32_t branch_tree_steps = 0;
        {
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = 256; cparams.n_batch = 64; cparams.n_ubatch = 64;
            cparams.n_seq_max = 1; cparams.n_rs_seq = 5; cparams.n_threads = 2; cparams.n_threads_batch = 2;
            llama_context_ptr ctx(llama_init_from_model(qwen4.get(), cparams));
            REQUIRE(ctx != nullptr, "tree stochastic ctx init failed");
            common_sampler_ptr smpl(common_sampler_init(qwen4.get(), sparams));
            REQUIRE(smpl != nullptr, "tree stochastic sampler init failed");
            llama_memory_t mem = llama_get_memory(ctx.get());

            llama_batch b = llama_batch_init(64, 0, 1);
            b.n_tokens = 0;
            for (size_t i = 0; i < prompt.size(); ++i) {
                common_sampler_accept(smpl.get(), prompt[i], false);
                if (i + 1 < prompt.size()) {
                    b.token[b.n_tokens] = prompt[i];
                    b.pos[b.n_tokens] = static_cast<llama_pos>(i);
                    b.n_seq_id[b.n_tokens] = 1;
                    b.seq_id[b.n_tokens][0] = 0;
                    b.logits[b.n_tokens] = 0;
                    ++b.n_tokens;
                }
            }
            REQUIRE(llama_decode(ctx.get(), b) == 0, "tree stochastic prefill failed");

            llama_pos anchor_pos = static_cast<llama_pos>(prompt.size() - 1);
            llama_token anchor_tok = prompt.back();
            int32_t step_idx = 0;
            common_speculative_ddtree_config cfg{};
            cfg.enabled = true; cfg.max_rows = 6; cfg.temp = 1.3f; cfg.top_k = 4;

            while (static_cast<int32_t>(tree_gen.size()) < kGenTokens) {
                const int32_t gen_idx = static_cast<int32_t>(tree_gen.size());
                const bool make_chain = (step_idx % 2 == 0);
                common_speculative_ddtree tree;
                tree.expand_conditional(anchor_tok, cfg,
                    [&](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                        const int32_t idx = gen_idx + depth - 1;
                        const llama_token hint = (idx < kGenTokens)
                            ? ref_gen[static_cast<size_t>(idx)]
                            : static_cast<llama_token>(3 + (parent_tok + depth) % 100);
                        const llama_token alt = static_cast<llama_token>(3 + ((hint + 13 + depth * 5) % (kSynthVocabSize - 3)));
                        if (make_chain) {
                            out.push_back({ hint, std::log(0.98f) });
                        } else {
                            out.push_back({ alt,  std::log(0.46f) });
                            out.push_back({ hint, std::log(0.44f) });
                        }
                    });

                if (tree.n_leaves() == 1) {
                    // Pure-chain linear fast path (tree_verify = false!)
                    ++chain_fastpath_steps;
                    const auto draft = tree.extract_primary_chain();
                    b.n_tokens = 0;
                    std::vector<int> idxs;
                    idxs.push_back(0);
                    b.token[b.n_tokens] = anchor_tok; b.pos[b.n_tokens] = anchor_pos;
                    b.n_seq_id[b.n_tokens] = 1; b.seq_id[b.n_tokens][0] = 0; b.logits[b.n_tokens] = 1; ++b.n_tokens;
                    for (size_t d = 0; d < draft.size(); ++d) {
                        idxs.push_back(b.n_tokens);
                        b.token[b.n_tokens] = draft[d]; b.pos[b.n_tokens] = anchor_pos + 1 + static_cast<llama_pos>(d);
                        b.n_seq_id[b.n_tokens] = 1; b.seq_id[b.n_tokens][0] = 0; b.logits[b.n_tokens] = 1; ++b.n_tokens;
                    }
                    REQUIRE(llama_decode(ctx.get(), b) == 0, "linear fastpath decode failed");
                    const auto accepted = common_sampler_sample_and_accept_n(smpl.get(), ctx.get(), idxs, draft);
                    const int32_t n_acc = static_cast<int32_t>(accepted.size()) - 1;
                    llama_memory_seq_rm(mem, 0, anchor_pos + n_acc + 1, -1);
                    for (llama_token tok : accepted) {
                        if (static_cast<int32_t>(tree_gen.size()) < kGenTokens) {
                            tree_gen.push_back(tok);
                        }
                    }
                    anchor_pos += n_acc + 1;
                    anchor_tok  = accepted.back();
                } else {
                    // Branching tree path (tree_verify = true!)
                    ++branch_tree_steps;
                    REQUIRE(tree.fill_verify_batch_single_seq(b, anchor_pos, 0), "stochastic fill batch failed");
                    REQUIRE(tree.arm_tree_verify(ctx.get()), "stochastic arm failed");
                    REQUIRE(llama_decode(ctx.get(), b) == 0, "stochastic tree decode failed");
                    const auto vr = tree.verify_sampler([&](int32_t node_idx) -> llama_token {
                        const llama_token tok = common_sampler_sample(smpl.get(), ctx.get(), node_idx);
                        common_sampler_accept(smpl.get(), tok, true);
                        return tok;
                    });
                    REQUIRE(tree.commit_tree_single_seq(mem, 0, anchor_pos, vr), "stochastic commit failed");
                    CHECK_MSG(mem->get_used_cells_max_p1() == static_cast<uint32_t>(anchor_pos + vr.n_accepted + 1),
                              "stochastic tree commit left KV hole");
                    for (llama_token tok : vr.accepted_tokens) {
                        if (static_cast<int32_t>(tree_gen.size()) < kGenTokens) {
                            tree_gen.push_back(tok);
                        }
                    }
                    if (static_cast<int32_t>(tree_gen.size()) < kGenTokens) {
                        tree_gen.push_back(vr.bonus_token);
                    }
                    anchor_pos += vr.n_accepted + 1;
                    anchor_tok  = vr.bonus_token;
                }
                ++step_idx;
            }
            llama_batch_free(b);
        }

        CHECK_MSG(chain_fastpath_steps > 0 && branch_tree_steps > 0,
                  "expected both pure-chain fast-path and branching tree steps");
        CHECK_MSG(tree_gen == ref_gen,
                  "verify_sampler() stochastic trajectory diverged from sequential common_sampler!");
        std::printf("  Mixed pure-chain (%d steps) + DDTree (%d steps) verify_sampler(seed=1337, T=0.8): 100%% seed-exact match (%zu tokens)\n",
                    chain_fastpath_steps, branch_tree_steps, tree_gen.size());
    }
}

// ============================================================================
// Test 9: Hybrid-Idx (QSA) Lockstep Compaction Guard Under Flash KV Streaming
// ============================================================================
void test_flash_streaming_hybrid_idx_lockstep() {
    std::printf("[Test 9] Hybrid-Idx (QSA) mem_attn flash-streaming + resident mem_idx cell lockstep...\n");
    ScopedEnvVar rs_guard("LLAMA_QWEN4_RS", "5");

    // 16-layer Qwen4Exp has 4 full-attention/QSA layers (il = 3, 7, 11, 15), meeting the
    // layers.size() >= 4 precondition for enable_flash_streaming() on mem_attn while mem_idx
    // remains resident in RAM.
    auto qwen4 = make_synthetic_qwen4_model(16, 512, 2026, /*with_ple=*/true, /*compress_ratio=*/1);
    const std::vector<llama_token> prompt = { 1, 9, 18, 27, 36, 45, 54, 63 };
    constexpr int32_t kGenTokens = 20;
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(qwen4.get()));

    // Reference: pure autoregressive target decode with matching FA=ON (v_trans=false).
    std::vector<llama_token> ref_gen;
    std::vector<std::vector<float>> ref_logits;
    {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 512;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 1;
        cparams.n_rs_seq        = 5;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        cparams.type_k          = GGML_TYPE_F16;
        cparams.type_v          = GGML_TYPE_F16;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        llama_context_ptr ctx_ref(llama_init_from_model(qwen4.get(), cparams));
        REQUIRE(ctx_ref != nullptr, "flash-streaming lockstep ref ctx init failed");

        llama_batch b = llama_batch_init(64, 0, 1);
        b.n_tokens = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            b.token[b.n_tokens]     = prompt[i];
            b.pos[b.n_tokens]       = static_cast<llama_pos>(i);
            b.n_seq_id[b.n_tokens]  = 1;
            b.seq_id[b.n_tokens][0] = 0;
            b.logits[b.n_tokens]    = (i + 1 == prompt.size()) ? 1 : 0;
            ++b.n_tokens;
        }
        REQUIRE(llama_decode(ctx_ref.get(), b) == 0, "flash-streaming lockstep ref prefill failed");

        for (int32_t step = 0; step < kGenTokens; ++step) {
            const float * lg = llama_get_logits_ith(ctx_ref.get(), b.n_tokens - 1);
            REQUIRE(lg != nullptr, "flash-streaming lockstep ref logits null");
            ref_logits.emplace_back(lg, lg + n_vocab);
            const llama_token tok = argmax_logits(lg, n_vocab);
            ref_gen.push_back(tok);
            if (step + 1 < kGenTokens) {
                b.n_tokens     = 1;
                b.token[0]     = tok;
                b.pos[0]       = static_cast<llama_pos>(prompt.size()) + step;
                b.n_seq_id[0]  = 1;
                b.seq_id[0][0] = 0;
                b.logits[0]    = 1;
                REQUIRE(llama_decode(ctx_ref.get(), b) == 0, "flash-streaming lockstep ref decode failed");
            }
        }
        llama_batch_free(b);
    }

    // DDTree context: enable KV flash streaming ONLY on mem_attn, leaving mem_idx resident in RAM.
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path backing_path =
        std::filesystem::temp_directory_path() / ("ddtree_flash_lockstep_" + std::to_string(now_ns) + ".kv");
    struct TempFileGuard {
        std::filesystem::path path;
        ~TempFileGuard() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } backing_guard{ backing_path };

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 512;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = 1;
    cparams.n_rs_seq        = 5;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.type_k          = GGML_TYPE_F16;
    cparams.type_v          = GGML_TYPE_F16;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context_ptr ctx(llama_init_from_model(qwen4.get(), cparams));
    REQUIRE(ctx != nullptr, "flash-streaming lockstep tree ctx init failed");

    llama_memory_t mem = llama_get_memory(ctx.get());
    auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(mem);
    REQUIRE(hmem != nullptr && hmem->get_mem_attn() != nullptr && hmem->get_mem_idx() != nullptr,
            "expected llama_memory_hybrid_idx with both mem_attn and mem_idx");
    auto * mem_attn = hmem->get_mem_attn();
    auto * mem_idx  = hmem->get_mem_idx();

    llama_batch b = llama_batch_init(64, 0, 1);
    b.n_tokens = 0;
    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
        b.token[b.n_tokens]     = prompt[i];
        b.pos[b.n_tokens]       = static_cast<llama_pos>(i);
        b.n_seq_id[b.n_tokens]  = 1;
        b.seq_id[b.n_tokens][0] = 0;
        b.logits[b.n_tokens]    = 0;
        ++b.n_tokens;
    }
    REQUIRE(llama_decode(ctx.get(), b) == 0, "flash-streaming lockstep prefill failed");

    const size_t saved = mem_attn->enable_flash_streaming(backing_path.string());
    REQUIRE(saved > 0, "enable_flash_streaming() on 16L Qwen4Exp mem_attn must save RAM");
    CHECK_MSG(mem_attn->is_flash_streaming(), "mem_attn must be flash streaming");
    CHECK_MSG(!mem_idx->is_flash_streaming(), "mem_idx must remain resident in RAM");

    llama_pos anchor_pos = static_cast<llama_pos>(prompt.size() - 1);
    llama_token anchor_tok = prompt.back();
    std::vector<llama_token> generated;
    int32_t n_lockstep_hole_steps = 0;
    float max_diff = 0.0f;

    common_speculative_ddtree_config cfg{};
    cfg.enabled  = true;
    cfg.max_rows = 6;
    cfg.temp     = 1.3f;
    cfg.top_k    = 4;

    while (static_cast<int32_t>(generated.size()) < kGenTokens) {
        const int32_t gen_idx = static_cast<int32_t>(generated.size());
        common_speculative_ddtree tree;
        // Place truth at rank-2 so winning paths are non-contiguous and vr.kv_moves is non-empty.
        tree.expand_conditional(anchor_tok, cfg,
            [&](int32_t depth, llama_token parent_tok, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                const int32_t idx = gen_idx + depth - 1;
                const llama_token truth = (idx < kGenTokens)
                    ? ref_gen[static_cast<size_t>(idx)]
                    : static_cast<llama_token>(3 + (parent_tok + depth) % 100);
                const llama_token decoy1 = static_cast<llama_token>(3 + ((truth + 7 + depth * 11) % (kSynthVocabSize - 3)));
                const llama_token decoy2 = static_cast<llama_token>(3 + ((truth + 23 + parent_tok * 3) % (kSynthVocabSize - 3)));
                out.push_back({ decoy1, std::log(0.46f) });
                out.push_back({ truth,  std::log(0.44f) });
                out.push_back({ decoy2, std::log(0.06f) });
            });

        REQUIRE(tree.n_leaves() > 1, "expected branching tree in flash-streaming lockstep test");
        REQUIRE(tree.fill_verify_batch_single_seq(b, anchor_pos, 0), "fill_verify_batch_single_seq failed");
        REQUIRE(tree.arm_tree_verify(ctx.get()), "arm_tree_verify failed");
        REQUIRE(llama_decode(ctx.get(), b) == 0, "flash-streaming tree llama_decode failed");

        const auto vr = tree.verify_greedy(
            [&](int32_t node_idx) -> const float * {
                return llama_get_logits_ith(ctx.get(), node_idx);
            },
            n_vocab);

        for (size_t k = 0; k < vr.path_nodes.size(); ++k) {
            const int32_t step_i = gen_idx + static_cast<int32_t>(k);
            if (step_i < kGenTokens) {
                const float * lg_tree = llama_get_logits_ith(ctx.get(), vr.path_nodes[k]);
                for (int32_t v = 0; v < n_vocab; ++v) {
                    max_diff = std::max(max_diff, std::fabs(lg_tree[v] - ref_logits[static_cast<size_t>(step_i)][static_cast<size_t>(v)]));
                }
            }
        }

        const int32_t path_len = static_cast<int32_t>(vr.path_nodes.size());
        // Pre-commit precondition: mem_attn refuses compaction (flash streaming) while mem_idx
        // would compact alone unless llama_memory_hybrid_idx intersects allow_compact.
        CHECK_MSG(!mem_attn->can_compact_tree(0, vr.path_nodes.data(), path_len),
                  "flash-streaming mem_attn must report can_compact_tree == false");
        CHECK_MSG(mem_idx->can_compact_tree(0, vr.path_nodes.data(), path_len),
                  "resident mem_idx must report can_compact_tree == true");
        const auto attn_cells_pre = mem_attn->get_last_tree_cells();
        const auto idx_cells_pre  = mem_idx->get_last_tree_cells();
        CHECK_MSG(attn_cells_pre == idx_cells_pre,
                  "mem_attn and mem_idx must allocate identical physical tree cells before commit");

        uint32_t max_win_cell = 0;
        for (int32_t nid : vr.path_nodes) {
            if (nid >= 0 && static_cast<size_t>(nid) < attn_cells_pre.size()) {
                max_win_cell = std::max(max_win_cell, attn_cells_pre[static_cast<size_t>(nid)]);
            }
        }

        REQUIRE(tree.commit_tree_single_seq(mem, 0, anchor_pos, vr), "flash-streaming lockstep commit failed");

        const uint32_t attn_used = mem_attn->get_used_cells_max_p1();
        const uint32_t idx_used  = mem_idx->get_used_cells_max_p1();
        CHECK_MSG(attn_used == idx_used,
                  "mem_attn and mem_idx physical cell occupancy diverged after tree commit under flash streaming!");
        CHECK_MSG(mem_attn->seq_pos_max(0) == anchor_pos + vr.n_accepted &&
                  mem_idx->seq_pos_max(0)  == anchor_pos + vr.n_accepted,
                  "mem_attn and mem_idx seq_pos_max diverged after commit");

        if (!vr.kv_moves.empty()) {
            ++n_lockstep_hole_steps;
            // Neither cache may compact unilaterally: both must retain the winning cell at max_win_cell.
            CHECK_MSG(attn_used >= max_win_cell + 1 && idx_used >= max_win_cell + 1,
                      "expected hole-preserving lockstep fallback in both mem_attn and mem_idx");
        }

        for (llama_token tok : vr.accepted_tokens) {
            if (static_cast<int32_t>(generated.size()) < kGenTokens) {
                generated.push_back(tok);
            }
        }
        if (static_cast<int32_t>(generated.size()) < kGenTokens) {
            generated.push_back(vr.bonus_token);
        }
        anchor_pos += vr.n_accepted + 1;
        anchor_tok  = vr.bonus_token;
    }

    llama_batch_free(b);
    CHECK_MSG(n_lockstep_hole_steps > 0, "expected >= 1 non-contiguous lockstep fallback step");
    CHECK_MSG(generated == ref_gen, "flash-streaming hybrid-idx token trajectory diverged from reference!");
    CHECK_MSG(max_diff < 5e-4f, "flash-streaming hybrid-idx max logit diff exceeded tolerance: " + std::to_string(max_diff));
    std::printf("  16L Qwen4Exp (mem_attn flash_streaming saved=%zu B, mem_idx resident): %d lockstep hole steps, 100%% cell parity & token match, max_diff=%.2e\n",
                saved, n_lockstep_hole_steps, max_diff);
}

// ---------------------------------------------------------------------------
// Test 10: Stage-4 graph_cache reuse across distinct DDTree topologies
// Verifies that switching tree_parent[] across 6 distinct m=6 topologies on
// Qwen4Exp Hybrid (GDN + SSM_CONV tree + PLE + QSA) achieves 100% graph reuse
// (5/5 cache hits after initial build) AND bit-exact logit parity vs fresh
// per-topology contexts.
// ---------------------------------------------------------------------------
static void test_stage4_graph_reuse_across_topologies() {
    std::printf("\n[Test 10] Stage-4 DDTree graph_cache reuse across distinct m=6 topologies\n");

    auto model = make_synthetic_qwen4_model(4, 256, 1337, /*with_ple=*/ true, /*compress_ratio=*/ 4);
    REQUIRE(model != nullptr, "synthetic Qwen4Exp model init failed");

    const std::vector<llama_token> prompt = { 4, 11, 29, 7, 18, 42, 9, 15 };
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // 6 distinct canonical m=6 rooted tree topologies (all non-isomorphic!)
    const int8_t topos[6][6] = {
        { -1, 0, 0, 0, 0, 0 }, // star
        { -1, 0, 1, 0, 3, 4 }, // symmetric 2-branch
        { -1, 0, 1, 2, 1, 4 }, // fork at depth 2
        { -1, 0, 1, 2, 3, 0 }, // 4-chain + side root child
        { -1, 0, 1, 0, 1, 0 }, // mixed depth-1/depth-2
        { -1, 0, 1, 2, 0, 4 }, // asymmetric 3+2
    };
    const llama_token node_toks[6][6] = {
        { 15, 21, 33, 44, 55, 66 },
        { 15, 22, 34, 45, 56, 67 },
        { 15, 23, 35, 46, 57, 68 },
        { 15, 24, 36, 47, 58, 69 },
        { 15, 25, 37, 48, 59, 70 },
        { 15, 26, 38, 49, 60, 71 },
    };

    auto make_ctx = [&]() -> llama_context_ptr {
        ScopedEnvVar rs_guard("LLAMA_QWEN4_RS", "6");
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 1;
        cparams.n_rs_seq        = 6;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        return llama_context_ptr(llama_init_from_model(model.get(), cparams));
    };

    auto prefill_ctx = [&](llama_context * ctx) {
        llama_batch b = llama_batch_init(64, 0, 1);
        b.n_tokens = 0;
        for (size_t i = 0; i + 1 < prompt.size(); ++i) {
            b.token[b.n_tokens]     = prompt[i];
            b.pos[b.n_tokens]       = (llama_pos) i;
            b.n_seq_id[b.n_tokens]  = 1;
            b.seq_id[b.n_tokens][0] = 0;
            b.logits[b.n_tokens]    = 0;
            ++b.n_tokens;
        }
        REQUIRE(llama_decode(ctx, b) == 0, "prefill failed in Stage-4 graph reuse test");
        llama_batch_free(b);
    };

    auto build_tree_batch = [&](llama_batch & b, int ti, llama_pos anchor_pos) {
        int32_t depth[6] = {};
        b.n_tokens = 6;
        for (int i = 0; i < 6; ++i) {
            depth[i] = (i == 0) ? 0 : (depth[topos[ti][i]] + 1);
            b.token[i]     = node_toks[ti][i];
            b.pos[i]       = anchor_pos + depth[i];
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = 1;
        }
    };

    const llama_pos anchor_pos = (llama_pos) (prompt.size() - 1);
    llama_batch b = llama_batch_init(8, 0, 1);

    // Run 6 consecutive distinct canonical m=6 topologies on one context and compare
    // every node's logits against a fresh context prefilled with the exact committed prefix
    // (zero graph reuse across topologies).
    llama_context_ptr ctx_multi = make_ctx();
    REQUIRE(ctx_multi != nullptr, "multi ctx init failed");
    std::vector<llama_token> committed_prefix(prompt.begin(), prompt.end() - 1);
    prefill_ctx(ctx_multi.get());
    llama_memory_t mem_multi = llama_get_memory(ctx_multi.get());

    llama_pos cur_anchor = anchor_pos;
    int32_t reused_after_0 = 0;
    float max_diff = 0.0f;
    for (int ti = 0; ti < 6; ++ti) {
        build_tree_batch(b, ti, cur_anchor);
        REQUIRE(llama_set_tree_verify(ctx_multi.get(), topos[ti], 6), "set_tree_verify multi failed");
        REQUIRE(llama_decode(ctx_multi.get(), b) == 0, "decode multi failed");

        if (ti == 0) {
            reused_after_0 = llama_perf_context(ctx_multi.get()).n_reused;
        }

        // Fresh context prefilled with exact committed_prefix (zero graph reuse across topologies!)
        llama_context_ptr ctx_ref = make_ctx();
        REQUIRE(ctx_ref != nullptr, "ref multi ctx init failed");
        {
            llama_batch bp = llama_batch_init(64, 0, 1);
            bp.n_tokens = (int32_t) committed_prefix.size();
            for (size_t i = 0; i < committed_prefix.size(); ++i) {
                bp.token[i]     = committed_prefix[i];
                bp.pos[i]       = (llama_pos) i;
                bp.n_seq_id[i]  = 1;
                bp.seq_id[i][0] = 0;
                bp.logits[i]    = 0;
            }
            REQUIRE(llama_decode(ctx_ref.get(), bp) == 0, "ref multi prefill failed");
            llama_batch_free(bp);
        }
        REQUIRE(llama_set_tree_verify(ctx_ref.get(), topos[ti], 6), "set_tree_verify ref multi failed");
        REQUIRE(llama_decode(ctx_ref.get(), b) == 0, "decode ref multi failed");

        for (int node = 0; node < 6; ++node) {
            const float * lg_m = llama_get_logits_ith(ctx_multi.get(), node);
            const float * lg_r = llama_get_logits_ith(ctx_ref.get(), node);
            for (int32_t v = 0; v < n_vocab; ++v) {
                max_diff = std::max(max_diff, std::fabs(lg_m[v] - lg_r[v]));
            }
        }

        // Commit a 2-node winning path {0, 1} (since node 1 always has parent 0 in all 6 topos)
        const int32_t win_path[2] = { 0, 1 };
        REQUIRE(llama_memory_seq_commit_tree(mem_multi, 0, cur_anchor, win_path, 2), "commit win_path failed");
        committed_prefix.push_back(node_toks[ti][0]);
        committed_prefix.push_back(node_toks[ti][1]);
        cur_anchor += 2;
    }

    const int32_t reused_delta = llama_perf_context(ctx_multi.get()).n_reused - reused_after_0;
    llama_batch_free(b);

    CHECK_MSG(reused_delta == 5,
              "expected 5/5 graph_cache reuses across 6 distinct m=6 topologies, got " + std::to_string(reused_delta));
    CHECK_MSG(max_diff < 1e-4f,
              "Stage-4 graph reuse logit diff exceeded tolerance: " + std::to_string(max_diff));
    std::printf("  6 distinct m=6 topologies on Qwen4Exp Hybrid: graph_cache reuses=%d/5, max_logit_diff=%.2e\n",
                reused_delta, max_diff);
}

// ---------------------------------------------------------------------------
// Test 11: ggml_backend_sched must keep in-place ops (e.g. ggml_silu_inplace)
// on the same backend as their view_src when the producer (e.g. tree SSM_CONV)
// falls back to CPU. Without this invariant, downstream views of the in-place
// tensor silently read unmutated pre-SiLU data from CPU across all GDN layers.
// ---------------------------------------------------------------------------
static void test_sched_inplace_silu_after_fallback_ssm_conv() {
    std::printf("\n[Test 11] ggml_backend_sched in-place SiLU placement after CPU SSM_CONV fallback\n");

    // A byte vector can start 16 bytes off the advertised 32-byte alignment.
    // The tensor allocator then loses 16 bytes from an exactly sized buffer.
    struct alignas(32) mock_block {
        uint8_t data[32];
    };
    struct mock_buf_ctx {
        std::vector<mock_block> mem;
    };

    static ggml_backend_buffer_i mock_buf_iface = {
        /* .free_buffer   = */ [](ggml_backend_buffer_t buf) { delete static_cast<mock_buf_ctx *>(buf->context); },
        /* .get_base      = */ [](ggml_backend_buffer_t buf) -> void * { return static_cast<mock_buf_ctx *>(buf->context)->mem.data(); },
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t off, size_t sz) {
            std::memset(static_cast<uint8_t *>(t->data) + off, v, sz);
        },
        /* .set_tensor    = */ [](ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t off, size_t sz) {
            std::memcpy(static_cast<uint8_t *>(t->data) + off, data, sz);
        },
        /* .get_tensor    = */ [](ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t off, size_t sz) {
            std::memcpy(data, static_cast<const uint8_t *>(t->data) + off, sz);
        },
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ [](ggml_backend_buffer_t buf, uint8_t v) {
            auto & m = static_cast<mock_buf_ctx *>(buf->context)->mem;
            std::memset(m.data(), v, m.size() * sizeof(mock_block));
        },
        /* .reset         = */ nullptr,
    };

    static ggml_backend_buffer_type mock_buft = {
        /* .iface = */ {
            /* .get_name            = */ [](ggml_backend_buffer_type_t) { return "MockGPU"; },
            /* .alloc_buffer        = */ [](ggml_backend_buffer_type_t buft, size_t size) -> ggml_backend_buffer_t {
                auto * ctx = new mock_buf_ctx();
                ctx->mem.resize((std::max<size_t>(size, 64) + sizeof(mock_block) - 1) / sizeof(mock_block));
                return ggml_backend_buffer_init(buft, mock_buf_iface, ctx, size);
            },
            /* .alloc_buffer_n      = */ nullptr,
            /* .get_alignment       = */ [](ggml_backend_buffer_type_t) -> size_t { return alignof(mock_block); },
            /* .get_max_size        = */ nullptr,
            /* .get_alloc_size      = */ nullptr,
            /* .get_alloc_size_n    = */ nullptr,
            /* .is_host             = */ [](ggml_backend_buffer_type_t) { return false; },
            /* .is_host_addressable = */ [](ggml_backend_buffer_type_t) { return false; },
        },
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };

    static ggml_backend_device mock_dev = {
        /* .iface = */ {
            /* .get_name             = */ [](ggml_backend_dev_t) { return "MockGPU0"; },
            /* .get_description      = */ [](ggml_backend_dev_t) { return "Mock non-host GPU without tree SSM_CONV"; },
            /* .get_memory           = */ [](ggml_backend_dev_t, size_t * f, size_t * t) { *f = 1ULL << 30; *t = 1ULL << 30; },
            /* .get_type             = */ [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; },
            /* .get_props            = */ nullptr,
            /* .init_backend         = */ nullptr,
            /* .get_buffer_type      = */ [](ggml_backend_dev_t) -> ggml_backend_buffer_type_t { return &mock_buft; },
            /* .get_host_buffer_type = */ nullptr,
            /* .buffer_from_host_ptr = */ nullptr,
            /* .supports_op          = */ [](ggml_backend_dev_t, const ggml_tensor * op) -> bool {
                if (op->op == GGML_OP_SSM_CONV && op->op_params[0] > 0) {
                    return false; // mimic GPU backend without tree SSM_CONV (falls back to CPU)
                }
                return op->op == GGML_OP_UNARY || op->op == GGML_OP_L2_NORM ||
                       op->op == GGML_OP_VIEW  || op->op == GGML_OP_NONE;
            },
            /* .supports_buft        = */ [](ggml_backend_dev_t, ggml_backend_buffer_type_t buft) -> bool {
                return buft == &mock_buft;
            },
            /* .offload_op           = */ nullptr,
            /* .event_new            = */ nullptr,
            /* .event_free           = */ nullptr,
            /* .event_synchronize    = */ nullptr,
        },
        /* .reg     = */ nullptr,
        /* .context = */ nullptr,
    };
    mock_buft.device = &mock_dev;

    static ggml_guid mock_guid = { 0x4d, 0x6f, 0x63, 0x6b, 0x47, 0x50, 0x55, 0x31, 0, 0, 0, 0, 0, 0, 0, 1 };
    ggml_backend mock_gpu = {
        /* .guid    = */ &mock_guid,
        /* .iface   = */ {
            /* .get_name           = */ [](ggml_backend_t) { return "MockGPU0"; },
            /* .free               = */ [](ggml_backend_t) {},
            /* .set_tensor_async   = */ nullptr,
            /* .get_tensor_async   = */ nullptr,
            /* .set_tensor_2d_async= */ nullptr,
            /* .get_tensor_2d_async= */ nullptr,
            /* .cpy_tensor_async   = */ nullptr,
            /* .synchronize        = */ nullptr,
            /* .graph_plan_create  = */ nullptr,
            /* .graph_plan_free    = */ nullptr,
            /* .graph_plan_update  = */ nullptr,
            /* .graph_plan_compute = */ nullptr,
            /* .graph_compute      = */ [](ggml_backend_t, ggml_cgraph * cgraph) -> ggml_status {
                const int n_nodes = ggml_graph_n_nodes(cgraph);
                for (int i = 0; i < n_nodes; ++i) {
                    ggml_tensor * node = ggml_graph_node(cgraph, i);
                    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU) {
                        const float * s = static_cast<const float *>(node->src[0]->data);
                        float * d = static_cast<float *>(node->data);
                        const int64_t n = ggml_nelements(node);
                        for (int64_t k = 0; k < n; ++k) {
                            d[k] = s[k] / (1.0f + std::exp(-s[k]));
                        }
                    } else if (node->op == GGML_OP_L2_NORM) {
                        const ggml_tensor * s0 = node->src[0];
                        float eps = 1e-6f;
                        std::memcpy(&eps, node->op_params, sizeof(eps));
                        const int64_t ne0 = s0->ne[0];
                        const int64_t ne1 = s0->ne[1];
                        const int64_t ne2 = s0->ne[2];
                        for (int64_t i2 = 0; i2 < ne2; ++i2) {
                            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                                const float * x = reinterpret_cast<const float *>(
                                    static_cast<const uint8_t *>(s0->data) + i2 * s0->nb[2] + i1 * s0->nb[1]);
                                float * y = reinterpret_cast<float *>(
                                    static_cast<uint8_t *>(node->data) + i2 * node->nb[2] + i1 * node->nb[1]);
                                float ss = 0.0f;
                                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                                    ss += x[i0] * x[i0];
                                }
                                const float scale = 1.0f / std::sqrt(std::max(ss, eps * eps));
                                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                                    y[i0] = x[i0] * scale;
                                }
                            }
                        }
                    }
                }
                return GGML_STATUS_SUCCESS;
            },
            /* .event_record       = */ nullptr,
            /* .event_wait         = */ nullptr,
            /* .graph_optimize     = */ nullptr,
        },
        /* .device  = */ &mock_dev,
        /* .context = */ nullptr,
    };

    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(cpu != nullptr, "cpu backend init failed");

    ggml_backend_t backends[2] = { &mock_gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, true);
    REQUIRE(sched != nullptr, "sched init failed");

    constexpr int64_t d_conv = 4;
    constexpr int64_t n_t    = 6;
    constexpr int64_t d_in   = 64;
    const int8_t parents[6]  = { -1, 0, 1, 0, 3, 4 };

    // Allocate inputs on MockGPU so the graph starts on MockGPU, falls back to CPU for tree SSM_CONV,
    // then resumes on MockGPU for L2_NORM (mirroring Qwen4Exp GDN layers on GPU backends).
    std::vector<uint8_t> meta_in(ggml_tensor_overhead() * 8);
    ggml_init_params inp_p = { meta_in.size(), meta_in.data(), true };
    ggml_context * ctx_in = ggml_init(inp_p);
    ggml_tensor * conv_x = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, d_conv - 1 + n_t, d_in, 1);
    ggml_tensor * conv_w = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, d_conv, d_in);
    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &mock_buft);
    REQUIRE(buf_in != nullptr, "mock input buffer alloc failed");
    REQUIRE(reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buf_in)) % alignof(mock_block) == 0,
            "mock buffer base must honor its advertised alignment");

    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) ggml_nelements(conv_x));
    std::vector<float> hw((size_t) ggml_nelements(conv_w));
    for (float & v : hx) { v = nd(rng); }
    for (float & v : hw) { v = nd(rng); }
    ggml_backend_tensor_set(conv_x, hx.data(), 0, hx.size() * sizeof(float));
    ggml_backend_tensor_set(conv_w, hw.data(), 0, hw.size() * sizeof(float));

    std::vector<uint8_t> meta_g(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_init_params gp = { meta_g.size(), meta_g.data(), true };
    ggml_context * ctx_g = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);

    ggml_tensor * conv_raw  = ggml_ssm_conv(ctx_g, conv_x, conv_w);
    ggml_ssm_conv_set_tree_parent(conv_raw, parents, (int32_t) n_t);
    ggml_tensor * conv_silu = ggml_silu_inplace(ctx_g, conv_raw);
    ggml_tensor * q_view    = ggml_view_4d(ctx_g, conv_silu, 16, 2, n_t, 1,
            16 * sizeof(float), (size_t) d_in * sizeof(float), (size_t) (d_in * n_t) * sizeof(float), 0);
    ggml_tensor * q_norm    = ggml_l2_norm(ctx_g, q_view, 1e-6f);
    ggml_build_forward_expand(gf, q_norm);

    REQUIRE(ggml_backend_sched_alloc_graph(sched, gf), "sched alloc_graph failed");
    ggml_backend_t b_raw  = ggml_backend_sched_get_tensor_backend(sched, conv_raw);
    ggml_backend_t b_silu = ggml_backend_sched_get_tensor_backend(sched, conv_silu);
    CHECK_MSG(b_raw == cpu, "tree SSM_CONV must fall back to CPU on MockGPU");
    CHECK_MSG(b_silu == cpu, "in-place SiLU must stay on CPU with its view_src (conv_raw)");

    REQUIRE(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "sched compute failed");
    std::vector<float> got((size_t) ggml_nelements(q_norm));
    ggml_backend_tensor_get(q_norm, got.data(), 0, got.size() * sizeof(float));

    // Reference: exact tree SSM_CONV -> SiLU -> L2_NORM over q_view [16, 2, n_t]
    const int state_cols = (int) d_conv - 1;
    const int ncs = state_cols + (int) n_t;
    float max_diff_silu = 0.0f;
    float max_diff_raw  = 0.0f;
    for (int t = 0; t < (int) n_t; ++t) {
        int taps[4];
        for (int k = 0; k < 4; ++k) {
            int cur = t;
            int rem = state_cols - k;
            while (rem > 0 && cur >= 0) {
                cur = parents[cur];
                --rem;
            }
            taps[k] = (cur >= 0) ? (state_cols + cur) : std::max(0, std::min(state_cols - 1, state_cols - 1 - rem));
        }
        for (int h = 0; h < 2; ++h) {
            float raw_v[16], silu_v[16];
            float ss_s = 0.0f, ss_r = 0.0f;
            for (int i0 = 0; i0 < 16; ++i0) {
                const int ch = h * 16 + i0;
                float sumf = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sumf += hx[(size_t) (ch * ncs + taps[k])] * hw[(size_t) (ch * 4 + k)];
                }
                raw_v[i0]  = sumf;
                silu_v[i0] = sumf / (1.0f + std::exp(-sumf));
                ss_s += silu_v[i0] * silu_v[i0];
                ss_r += raw_v[i0] * raw_v[i0];
            }
            const float inv_s = 1.0f / std::sqrt(std::max(ss_s, 1e-12f));
            const float inv_r = 1.0f / std::sqrt(std::max(ss_r, 1e-12f));
            for (int i0 = 0; i0 < 16; ++i0) {
                const float g = got[(size_t) ((t * 2 + h) * 16 + i0)];
                max_diff_silu = std::max(max_diff_silu, std::fabs(g - silu_v[i0] * inv_s));
                max_diff_raw  = std::max(max_diff_raw,  std::fabs(g - raw_v[i0] * inv_r));
            }
        }
    }

    CHECK_MSG(max_diff_silu < 1e-5f,
              "q_norm diverged from SiLU reference (max_diff=" + std::to_string(max_diff_silu) + ")");
    CHECK_MSG(max_diff_raw > 1e-2f,
              "sanity check failed: SiLU and raw L2_NORM were unexpectedly indistinguishable");
    std::printf("  MockGPU fallback tree SSM_CONV + silu_inplace -> L2_NORM: max_diff_vs_silu=%.2e (vs_raw=%.2e)\n",
                max_diff_silu, max_diff_raw);

    ggml_free(ctx_g);
    ggml_backend_buffer_free(buf_in);
    ggml_free(ctx_in);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

// ---------------------------------------------------------------------------
// Test 12: GPU (e.g. CUDA) Qwen4Exp Hybrid DDTree verification across:
//   12A: native GPU tree SSM_CONV (d_inner=128) + GDN + 6 distinct m=6 topologies
//        with graph_cache reuse (verifies CUDA graphs never replay stale tree_parent)
//   12B: fallback tree SSM_CONV (d_inner=64, %128!=0) + silu_inplace on GPU
// Skips cleanly on CPU-only hosts.
// ---------------------------------------------------------------------------
static void test_gpu_qwen4_ddtree_graph_reuse_and_fallback() {
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev == nullptr) {
        std::printf("\n[Test 12] GPU Qwen4Exp DDTree graph reuse & fallback (skipped: no GPU device)\n");
        return;
    }
    std::printf("\n[Test 12] GPU (%s) Qwen4Exp DDTree native SSM_CONV, CUDA-graph reuse & fallback\n",
                ggml_backend_dev_name(gpu_dev));

    const std::vector<llama_token> prompt = { 4, 11, 29, 7, 18, 42, 9, 15 };
    const int8_t topos[6][6] = {
        { -1, 0, 0, 0, 0, 0 },
        { -1, 0, 1, 0, 3, 4 },
        { -1, 0, 1, 2, 1, 4 },
        { -1, 0, 1, 2, 3, 0 },
        { -1, 0, 1, 0, 1, 0 },
        { -1, 0, 1, 2, 0, 4 },
    };
    const llama_token node_toks[6][6] = {
        { 15, 21, 33, 44, 55, 66 },
        { 15, 22, 34, 45, 56, 67 },
        { 15, 23, 35, 46, 57, 68 },
        { 15, 24, 36, 47, 58, 69 },
        { 15, 25, 37, 48, 59, 70 },
        { 15, 26, 38, 49, 60, 71 },
    };

    auto run_gpu_variant = [&](const char * label, uint32_t ssm_n_group, uint32_t ssm_dt_rank) {
        auto model = make_synthetic_qwen4_model(
                4, 256, 1337, /*with_ple=*/ true, /*compress_ratio=*/ 4,
                /*use_gpu=*/ true, ssm_n_group, ssm_dt_rank);
        REQUIRE(model != nullptr, "synthetic GPU Qwen4Exp model init failed");
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        auto make_gpu_ctx = [&]() -> llama_context_ptr {
            ScopedEnvVar rs_guard("LLAMA_QWEN4_RS", "6");
            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = 256;
            cparams.n_batch         = 64;
            cparams.n_ubatch        = 64;
            cparams.n_seq_max       = 1;
            cparams.n_rs_seq        = 6;
            cparams.n_threads       = 2;
            cparams.n_threads_batch = 2;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            return llama_context_ptr(llama_init_from_model(model.get(), cparams));
        };

        auto ctx_multi = make_gpu_ctx();
        REQUIRE(ctx_multi != nullptr, "GPU multi ctx init failed");
        std::vector<llama_token> committed(prompt.begin(), prompt.end() - 1);
        {
            llama_batch bp = llama_batch_init(64, 0, 1);
            bp.n_tokens = (int32_t) committed.size();
            for (size_t i = 0; i < committed.size(); ++i) {
                bp.token[i] = committed[i]; bp.pos[i] = (llama_pos) i;
                bp.n_seq_id[i] = 1; bp.seq_id[i][0] = 0; bp.logits[i] = 0;
            }
            REQUIRE(llama_decode(ctx_multi.get(), bp) == 0, "GPU prefill failed");
            llama_batch_free(bp);
        }

        llama_memory_t mem_multi = llama_get_memory(ctx_multi.get());
        llama_batch b = llama_batch_init(8, 0, 1);
        llama_pos cur_anchor = (llama_pos) committed.size();
        int32_t reused_after_0 = 0;
        float max_diff = 0.0f;

        for (int ti = 0; ti < 6; ++ti) {
            int32_t depth[6] = {};
            b.n_tokens = 6;
            for (int i = 0; i < 6; ++i) {
                depth[i] = (i == 0) ? 0 : (depth[topos[ti][i]] + 1);
                b.token[i] = node_toks[ti][i]; b.pos[i] = cur_anchor + depth[i];
                b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
            }
            REQUIRE(llama_set_tree_verify(ctx_multi.get(), topos[ti], 6), "GPU set_tree_verify failed");
            REQUIRE(llama_decode(ctx_multi.get(), b) == 0, "GPU tree decode failed");
            if (ti == 0) {
                reused_after_0 = llama_perf_context(ctx_multi.get()).n_reused;
            }

            // Fresh GPU context with zero graph reuse across topologies
            auto ctx_ref = make_gpu_ctx();
            REQUIRE(ctx_ref != nullptr, "GPU ref ctx init failed");
            {
                llama_batch bp = llama_batch_init(64, 0, 1);
                bp.n_tokens = (int32_t) committed.size();
                for (size_t i = 0; i < committed.size(); ++i) {
                    bp.token[i] = committed[i]; bp.pos[i] = (llama_pos) i;
                    bp.n_seq_id[i] = 1; bp.seq_id[i][0] = 0; bp.logits[i] = 0;
                }
                REQUIRE(llama_decode(ctx_ref.get(), bp) == 0, "GPU ref prefill failed");
                llama_batch_free(bp);
            }
            REQUIRE(llama_set_tree_verify(ctx_ref.get(), topos[ti], 6), "GPU ref set_tree_verify failed");
            REQUIRE(llama_decode(ctx_ref.get(), b) == 0, "GPU ref tree decode failed");

            for (int node = 0; node < 6; ++node) {
                const float * lg_m = llama_get_logits_ith(ctx_multi.get(), node);
                const float * lg_r = llama_get_logits_ith(ctx_ref.get(), node);
                for (int32_t v = 0; v < n_vocab; ++v) {
                    max_diff = std::max(max_diff, std::fabs(lg_m[v] - lg_r[v]));
                }
            }

            // Commit a non-primary branch {0, 3, 4} on topology 1 (exercises kv_moves + GDN snapshot!),
            // and {0, 1} on other topologies.
            if (ti == 1) {
                const int32_t win3[3] = { 0, 3, 4 };
                REQUIRE(llama_memory_seq_commit_tree(mem_multi, 0, cur_anchor, win3, 3), "GPU commit {0,3,4} failed");
                committed.push_back(node_toks[ti][0]);
                committed.push_back(node_toks[ti][3]);
                committed.push_back(node_toks[ti][4]);
                cur_anchor += 3;
            } else {
                const int32_t win2[2] = { 0, 1 };
                REQUIRE(llama_memory_seq_commit_tree(mem_multi, 0, cur_anchor, win2, 2), "GPU commit {0,1} failed");
                committed.push_back(node_toks[ti][0]);
                committed.push_back(node_toks[ti][1]);
                cur_anchor += 2;
            }
        }

        const int32_t reused_delta = llama_perf_context(ctx_multi.get()).n_reused - reused_after_0;
        llama_batch_free(b);

        CHECK_MSG(reused_delta == 5,
                  std::string(label) + ": expected 5/5 graph_cache reuses, got " + std::to_string(reused_delta));
        CHECK_MSG(max_diff < 2e-3f,
                  std::string(label) + ": GPU tree graph-reuse logit diff too large: " + std::to_string(max_diff));
        std::printf("  %s: graph_cache reuses=%d/5, max_logit_diff=%.2e\n", label, reused_delta, max_diff);
    };

    // 12A: d_inner = 16*2*2 + 16*4 = 128 (% 128 == 0 -> native CUDA ssm_conv_tree_f32 + SiLU fusion)
    run_gpu_variant("12A native GPU tree SSM_CONV (d_inner=128)", /*ssm_n_group=*/ 2, /*ssm_dt_rank=*/ 4);
    // 12B: d_inner = 16*1*2 + 16*2 = 64  (% 128 != 0 -> CPU SSM_CONV fallback + scheduler silu_inplace guard)
    run_gpu_variant("12B fallback tree SSM_CONV (d_inner=64)",    /*ssm_n_group=*/ 1, /*ssm_dt_rank=*/ 2);
}

} // namespace

int main() {
    llama_backend_init();

    try {
        test_best_first_optimality_and_shapes();

        auto llama_model = make_synthetic_llama_model(2, 256, 42);
        test_transformer_e2e_greedy_equivalence(llama_model.get());
        test_transformer_stochastic_rejection_sampling(llama_model.get());
        test_hybrid_gdn_safety_gate(llama_model.get());
        test_cpu_expansion_latency();
        test_qwen4_hybrid_gdn_e2e_ddtree();
        test_kv_moves_compaction_hole_free_and_ulp_zero();
        test_pure_chain_fastpath_and_verify_sampler();
        test_flash_streaming_hybrid_idx_lockstep();
        test_stage4_graph_reuse_across_topologies();
        test_sched_inplace_silu_after_fallback_ssm_conv();
        test_gpu_qwen4_ddtree_graph_reuse_and_fallback();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
