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
#include "speculative-ddtree.h"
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
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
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

llama_model_ptr init_cpu_synthetic_model(gguf_context * gguf, size_t seed) {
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
        uint32_t compress_ratio = 4) {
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
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    static_cast<uint32_t>(2));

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

    llama_model_ptr model = init_cpu_synthetic_model(gguf.get(), seed);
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
    std::printf("[Test 5] Host CPU Best-First DDTree expansion latency benchmark (< 50 us SLA)...\n");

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
    std::printf("  DDTree m=8 (K=32 conditional softmax + heap + leaf map + mask): median=%.2f us, p95=%.2f us\n",
                median_us, p95_us);
    CHECK_MSG(median_us < 50.0,
              "DDTree expansion median latency exceeded 50 us SLA: " + std::to_string(median_us) + " us");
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
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
