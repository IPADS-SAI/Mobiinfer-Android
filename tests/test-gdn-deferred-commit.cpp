// Host unit & bit-exactness test suite for:
//   1. Single-slot deferred-commit GDN (LLAMA_GDN_DEFERRED_COMMIT=1):
//      Verifies memory reduction (1 FP32 S row + tiny replay tape vs n_rs_seq snapshot planes),
//      bit-exact FP32 logit equivalence vs standard RS=5 across every speculative rollback depth
//      (rollback = 0, 1, 2, 3, 4, 5), multi-step chains, fresh-sequence rs_zero, state_write /
//      state_read roundtrip while commit is pending, full seq_rm clear, and DDTree safety gate.
//   2. Smart paged-KV storage group consolidation (1-2 groups for small <=80 MiB caches instead
//      of 8 separate 2 MiB-aligned rpcmem allocations).

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "speculative-ddtree.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-io.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-memory-hybrid-iswa.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    }
}

#define CHECK(cond, msg) check_cond((cond), #cond, (msg), __LINE__)
#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        const bool _ok = (cond);                                                \
        check_cond(_ok, #cond, (msg), __LINE__);                                \
        if (!_ok) {                                                             \
            throw std::runtime_error(std::string("REQUIRE failed: ") + (msg));  \
        }                                                                       \
    } while (0)

constexpr uint32_t kSynthVocabSize = 128;

bool silent_progress(float, void *) { return true; }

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

llama_model_ptr make_synthetic_qwen4_model(uint32_t n_layer, uint32_t n_ctx_train, size_t seed, bool with_ple = true) {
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
            comp_ratios[il] = 4;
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
        const uint32_t n_heads    = (ngram_size - 1) * heads_per;
        const uint32_t head_dim   = n_embd / n_heads;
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
    REQUIRE(model != nullptr, "synthetic qwen4 model init failed");
    return model;
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string prev;
    ScopedEnv(const char * k, const char * v) : key(k) {
        if (const char * old = std::getenv(k)) {
            had = true;
            prev = old;
        }
        set(v);
    }
    ~ScopedEnv() {
        if (had) set(prev.c_str());
        else unset();
    }
    void set(const char * v) {
#ifdef _WIN32
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) setenv(key.c_str(), v, 1);
        else unsetenv(key.c_str());
#endif
    }
    void unset() {
#ifdef _WIN32
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }
};

std::vector<float> decode_and_get_logits(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    batch.n_tokens = (int32_t) toks.size();
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos0 + (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i + 1 == toks.size()) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    REQUIRE(rc == 0, "llama_decode failed");
    const float * logits = llama_get_logits_ith(ctx, (int32_t) toks.size() - 1);
    REQUIRE(logits != nullptr, "logits null");
    return std::vector<float>(logits, logits + kSynthVocabSize);
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    REQUIRE(!a.empty() && a.size() == b.size(), "empty logits or size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        REQUIRE(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logit");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

int argmax_tok(const std::vector<float> & v) {
    return (int) (std::max_element(v.begin(), v.end()) - v.begin());
}

llama_context_ptr make_ctx(llama_model * model, bool paged_kv = false, uint32_t n_seq_max = 1, uint32_t n_ubatch = 32) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 512;
    cparams.n_batch    = 64;
    cparams.n_ubatch   = n_ubatch;
    cparams.n_seq_max  = n_seq_max;
    cparams.kv_unified = n_seq_max > 1;
    cparams.n_threads  = 2;
    cparams.n_threads_batch = 2;
    cparams.kv_paged   = paged_kv;
    cparams.kv_paged_explicit = true;
    cparams.kv_page_size = 256;
    cparams.kv_paged_init_pages = 1;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    REQUIRE(ctx != nullptr, "llama_init_from_model failed");
    return ctx;
}

void test_ple_and_sampling_outputs() {
    auto model = make_synthetic_qwen4_model(/*n_layer=*/ 8, /*n_ctx_train=*/ 512, /*seed=*/ 20261216, /*with_ple=*/ true);
    llama_token tokens[] = { 1, 7 };

    // Independent PLE rows are valid even though a shared token is not.
    auto multi = make_ctx(model.get(), /*paged_kv=*/ false, /*n_seq_max=*/ 2);
    llama_seq_id ids[] = { 0, 1 };
    int32_t counts[] = { 1, 1 };
    llama_seq_id * rows[] = { &ids[0], &ids[1] };
    int8_t outputs[] = { 1, 1 };
    llama_batch independent = { 2, tokens, nullptr, nullptr, counts, rows, outputs };
    REQUIRE(llama_decode(multi.get(), independent) == 0, "independent PLE rows decode together");
    for (int i = 0; i < 2; ++i) {
        auto single = make_ctx(model.get());
        const auto expected = decode_and_get_logits(single.get(), { tokens[i] }, 0);
        const float * row = llama_get_logits_ith(multi.get(), i);
        REQUIRE(row != nullptr, "independent PLE row returned");
        CHECK(max_abs_diff(expected, std::vector<float>(row, row + kSynthVocabSize)) < 1e-5f,
              "independent PLE logits agree with separate decodes");
    }

    auto reference = make_ctx(model.get());
    const auto first = argmax_tok(decode_and_get_logits(reference.get(), { tokens[0] }, 0));
    // Synthetic weights depend on the standard library. Find a pair that
    // actually distinguishes the requested rows on this build.
    int expected = first;
    for (uint32_t i = 0; i < kSynthVocabSize && expected == first; ++i) {
        tokens[1] = (7 + i) % kSynthVocabSize;
        llama_memory_clear(llama_get_memory(reference.get()), true);
        expected = argmax_tok(decode_and_get_logits(reference.get(), { tokens[0], tokens[1] }, 0));
    }
    REQUIRE(first != expected, "fixture distinguishes the two sampling rows");
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    auto ctx = make_ctx(model.get());
    REQUIRE(llama_set_sampler(ctx.get(), 0, chain.get()), "enable backend sampling");
    llama_set_embeddings(ctx.get(), true);
    llama_batch batch = { 2, tokens, nullptr, nullptr, nullptr, nullptr, outputs };
    CHECK(llama_decode(ctx.get(), batch) == -1, "reject two explicit sampling outputs for one sequence");
    outputs[0] = 0;
    REQUIRE(llama_decode(ctx.get(), batch) == 0, "one sampling output with embeddings enabled");
    CHECK(llama_get_embeddings_ith(ctx.get(), 0) && llama_get_embeddings_ith(ctx.get(), 1),
          "both tokens produce embeddings");
    CHECK(llama_get_sampled_token_ith(ctx.get(), -1) == expected, "greedy sample agrees with last-token logits");
    CHECK(llama_get_sampled_token_ith(ctx.get(), 0) == LLAMA_TOKEN_NULL, "skip unrequested first row");

    auto check_rows = [&](int8_t a, int8_t b, bool implicit = false) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        outputs[0] = a;
        outputs[1] = b;
        batch.logits = implicit ? nullptr : outputs;
        REQUIRE(llama_decode(ctx.get(), batch) == 0, "decode with one or zero sample requests");
        CHECK(llama_get_embeddings_ith(ctx.get(), 0) && llama_get_embeddings_ith(ctx.get(), 1),
              "both embeddings remain available");
        CHECK(llama_get_sampled_token_ith(ctx.get(), 0) == (a ? first : LLAMA_TOKEN_NULL), "first row sample");
        CHECK(llama_get_sampled_token_ith(ctx.get(), 1) == (b ? expected : LLAMA_TOKEN_NULL), "last row sample");
    };
    check_rows(1, 0);
    check_rows(0, 0);
    check_rows(0, 1);
    check_rows(1, 0);
    check_rows(0, 1, /*implicit=*/ true);
    REQUIRE(llama_set_sampler(ctx.get(), 0, nullptr), "disable backend sampling");

    // Splitting can regroup interleaved tokens by sequence. Alternate which
    // row is selected in each, keeping all four embeddings in input order.
    for (uint32_t limit : { 2u, 4u }) {
        llama_sampler_ptr first_chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        llama_sampler_ptr second_chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        llama_sampler_chain_add(first_chain.get(), llama_sampler_init_greedy());
        llama_sampler_chain_add(second_chain.get(), llama_sampler_init_greedy());
        auto pair = make_ctx(model.get(), false, 2, limit);
        REQUIRE(llama_set_sampler(pair.get(), 0, first_chain.get()), "first sampler");
        REQUIRE(llama_set_sampler(pair.get(), 1, second_chain.get()), "second sampler");
        llama_set_embeddings(pair.get(), true);
        llama_token interleaved[] = { tokens[0], tokens[0], tokens[1], tokens[1] };
        int32_t n_seqs[] = { 1, 1, 1, 1 };
        llama_seq_id * seqs[] = { &ids[0], &ids[1], &ids[0], &ids[1] };
        int8_t mask[] = { 1, 0, 0, 1 };
        llama_batch mixed = { 4, interleaved, nullptr, nullptr, n_seqs, seqs, mask };
        for (int pass = 0; pass < 2; ++pass) {
            llama_memory_clear(llama_get_memory(pair.get()), true);
            REQUIRE(llama_decode(pair.get(), mixed) == 0, "interleaved sample requests");
            for (int i = 0; i < 4; ++i) {
                const auto wanted = mask[i] ? (i < 2 ? first : expected) : LLAMA_TOKEN_NULL;
                CHECK(llama_get_embeddings_ith(pair.get(), i) != nullptr, "interleaved embedding");
                CHECK(llama_get_sampled_token_ith(pair.get(), i) == wanted, "interleaved sample");
                CHECK(llama_get_sampled_logits_count_ith(pair.get(), i) == (mask[i] ? kSynthVocabSize : 0),
                      "interleaved sampler logits");
                mask[i] = !mask[i];
            }
        }
        REQUIRE(llama_set_sampler(pair.get(), 0, nullptr), "remove first sampler");
        REQUIRE(llama_set_sampler(pair.get(), 1, nullptr), "remove second sampler");
    }
}

void test_interrupted_hybrid_read() {
    // In an ordinary hybrid partial checkpoint the recurrent state comes
    // first. An iSWA hybrid also restores the sliding window on a partial read.
    struct byte_counter : llama_io_write_i {
        size_t bytes = 0;
        void write(const void *, size_t n) override { bytes += n; }
        void write_tensor(ggml_tensor *, size_t, size_t n) override { bytes += n; }
        size_t n_bytes() override { return bytes; }
    };
    for (bool swa : { false, true }) {
        gguf_context_ptr gguf(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_LFM2, gguf.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, llm_arch_name(LLM_ARCH_LFM2));
        populate_tiny_vocab(gguf.get(), ms);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH, 1024u);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH, 128u);
        ms.add_kv(LLM_KV_BLOCK_COUNT, 2u);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, 256u);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, 4u);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, std::vector<uint32_t>{0, 2});
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE, 3u);
        if (swa) {
            ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, 768u);
        }
        auto mp = llama_model_default_params();
        mp.progress_callback = silent_progress;
        mp.n_gpu_layers = 0;
        size_t seed = 521;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
        REQUIRE(model != nullptr, "synthetic LFM2 model");

        auto params = llama_context_default_params();
        params.n_ctx = 1024;
        params.n_batch = 768;
        params.n_ubatch = 128;
        params.n_threads = params.n_threads_batch = 2;
        params.n_seq_max = 2;
        params.kv_unified = true;
        params.kv_paged_explicit = params.kv_paged = true;
        params.kv_page_size = 256;
        params.kv_paged_init_pages = 1;
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        REQUIRE(ctx != nullptr, "synthetic LFM2 context");
        auto * mem = llama_get_memory(ctx.get());
        auto * plain = dynamic_cast<llama_memory_hybrid *>(mem);
        auto * window = dynamic_cast<llama_memory_hybrid_iswa *>(mem);
        REQUIRE(swa ? window != nullptr : plain != nullptr, "hybrid memory type");
        auto * recurrent = swa ? window->get_mem_recr() : plain->get_mem_recr();
        auto * attention = swa ? window->get_mem_attn()->get_swa() : plain->get_mem_attn();
        auto save = [&](llama_seq_id id, llama_state_seq_flags flags) {
            std::vector<uint8_t> data(llama_state_seq_get_size_ext(ctx.get(), id, flags));
            REQUIRE(!data.empty(), "save size");
            REQUIRE(llama_state_seq_get_data_ext(ctx.get(), data.data(), data.size(), id, flags) == data.size(), "save state");
            return data;
        };
        for (bool partial : { false, true }) {
            const auto flags = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
            llama_memory_clear(mem, true);
            decode_and_get_logits(ctx.get(), std::vector<llama_token>(600, 9), 0);
            auto replacement = save(0, flags);
            byte_counter counter;
            recurrent->state_write(counter, 0, flags);
            REQUIRE(replacement.size() > counter.bytes && counter.bytes > 0, "recurrent state present");

            llama_memory_clear(mem, true);
            decode_and_get_logits(ctx.get(), { 1, 3, 5, 7 }, 0);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            const auto peer = save(1, 0);
            const auto old = save(0, 0);

            // Simulate an interrupted read just before the recurrent count.
            const auto n = llama_state_seq_set_data_ext(ctx.get(), replacement.data(),
                    replacement.size() - counter.bytes, 0, flags);
            CHECK(n == 0, "interrupted restore fails");
            if (partial && !swa) {
                CHECK(save(0, 0) == old, "early partial failure preserves unchanged sequence");
            } else {
                CHECK(attention->seq_pos_max(0) == -1, "drop partially restored attention");
                CHECK(recurrent->seq_pos_max(0) == -1, "drop stale recurrent state");
            }
            CHECK(save(1, 0) == peer, "preserve other sequence");
            REQUIRE(llama_state_seq_set_data_ext(ctx.get(), replacement.data(), replacement.size(), 0, flags)
                    == replacement.size(), "a complete retry succeeds");
            CHECK(save(0, flags) == replacement, "retry restores the requested components");
            CHECK(save(1, 0) == peer, "retry preserves the peer");
        }
    }
}


void test_runtime_boundaries() {
    auto model = make_synthetic_qwen4_model(/*n_layer=*/ 8, /*n_ctx_train=*/ 512, /*seed=*/ 20261216, /*with_ple=*/ true);
    auto ctx = make_ctx(model.get(), /*paged_kv=*/ true);

    llama_token token = 1;
    llama_seq_id seq_id = 0;
    llama_seq_id * valid_seq_rows[] = { &seq_id };

    // A single sequence row remains valid when n_seq_id is omitted.
    llama_batch missing_n_seq_id = {
        1, &token, nullptr, nullptr, nullptr, valid_seq_rows, nullptr,
    };
    CHECK(llama_decode(ctx.get(), missing_n_seq_id) == 0,
          "decode accepts a valid single sequence row without n_seq_id");

    // A non-zero sequence count never permits a null row, through either public entry point.
    int32_t n_seq_id[] = { 1 };
    llama_seq_id * null_seq_rows[] = { nullptr };
    llama_batch null_seq_row = {
        1, &token, nullptr, nullptr, n_seq_id, null_seq_rows, nullptr,
    };
    CHECK(llama_decode(ctx.get(), null_seq_row) == -1,
          "decode rejects a null sequence row");
    CHECK(llama_encode(ctx.get(), null_seq_row) == -1,
          "encode rejects a null sequence row");

    llama_seq_id repeated_ids[] = { 0, 0 };
    llama_seq_id * rows[] = { repeated_ids };
    for (int32_t count : { -1, 0, 2 }) {
        llama_batch invalid_count = { 1, &token, nullptr, nullptr, &count, rows, nullptr };
        CHECK(llama_decode(ctx.get(), invalid_count) == -1, "reject count outside [1, n_seq_max]");
        invalid_count.seq_id = nullptr;
        CHECK(llama_decode(ctx.get(), invalid_count) == -1, "implicit sequence requires a count of one");
    }

    llama_memory_clear(ctx->get_memory(), true);
    const std::vector<llama_token> prompt = { 1, 7, 13 };
    REQUIRE(!decode_and_get_logits(ctx.get(), prompt, 0).empty(), "runtime boundary prompt decoded");

    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    REQUIRE(hybrid != nullptr, "expected hybrid memory");
    auto * recurrent = hybrid->get_mem_recr();
    REQUIRE(recurrent != nullptr, "expected recurrent memory");

    constexpr llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const size_t state_size = llama_state_seq_get_size_ext(ctx.get(), 0, flags);
    REQUIRE(state_size > sizeof(uint32_t) * 3, "recurrent sequence state has a cell count");
    std::vector<uint8_t> state(state_size);
    REQUIRE(llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, flags) == state_size,
            "recurrent sequence state saved");

    const llama_pos original_pos = llama_memory_seq_pos_max(ctx->get_memory(), 0);
    const size_t cell_count_offset = sizeof(uint32_t) * 2;
    auto check_rejected_count = [&](uint32_t cell_count, const char * description) {
        std::vector<uint8_t> corrupted = state;
        std::memcpy(corrupted.data() + cell_count_offset, &cell_count, sizeof(cell_count));
        CHECK(llama_state_seq_set_data_ext(ctx.get(), corrupted.data(), corrupted.size(), 0, flags) == 0,
              description);
        CHECK(llama_memory_seq_pos_max(ctx->get_memory(), 0) == original_pos,
              "rejected recurrent state preserves the existing sequence");
    };

    check_rejected_count(recurrent->size + 1, "state with one cell beyond the cache is rejected");
    check_rejected_count(UINT32_MAX, "state with an oversized cell count is rejected");

    auto multi = make_ctx(model.get(), /*paged_kv=*/ false, /*n_seq_max=*/ 2);
    int32_t shared_count = 2;
    llama_seq_id pair[] = { 0, 1 };
    llama_seq_id * pair_rows[] = { pair };
    llama_batch shared = { 1, &token, nullptr, nullptr, &shared_count, pair_rows, nullptr };
    CHECK(llama_decode(multi.get(), shared) == -1, "PLE rejects a token shared by two sequences");
    CHECK(llama_memory_seq_pos_max(multi->get_memory(), 0) == -1 &&
          llama_memory_seq_pos_max(multi->get_memory(), 1) == -1, "rejected batch leaves both sequences empty");
    REQUIRE(!decode_and_get_logits(multi.get(), prompt, 0).empty(), "multi-sequence prompt decoded");
    auto * multi_hybrid = dynamic_cast<llama_memory_hybrid_idx *>(multi->get_memory());
    REQUIRE(multi_hybrid && multi_hybrid->get_mem_recr()->size >= 2, "two recurrent slots available");

    // Each sequence still has one recurrent tail, even in a context with spare slots.
    std::vector<uint8_t> invalid = state;
    const uint32_t two = 2;
    std::memcpy(invalid.data() + cell_count_offset, &two, sizeof(two));
    CHECK(llama_state_seq_set_data_ext(multi.get(), invalid.data(), invalid.size(), 0, flags) == 0,
          "reject multiple recurrent tails for one sequence");
    CHECK(llama_memory_seq_pos_max(multi->get_memory(), 0) == original_pos, "spare slots do not change failure semantics");

    CHECK(llama_state_seq_set_data_ext(ctx.get(), state.data(), cell_count_offset, 0, flags) == 0,
          "missing cell count rejected");
    CHECK(llama_memory_seq_pos_max(ctx->get_memory(), 0) == original_pos, "missing cell count leaves original sequence intact");

    std::vector<uint8_t> after(state_size);
    CHECK(llama_state_seq_get_data_ext(ctx.get(), after.data(), after.size(), 0, flags) == state_size && after == state,
          "rejected preflight leaves recurrent state byte-identical");
    CHECK(llama_state_seq_set_data_ext(ctx.get(), state.data(), state.size(), 0, flags) == state_size,
          "valid state still restores after rejected preflight");

    // Once restoration has started, a late failure must still invalidate the partially updated caches.
    CHECK(llama_state_seq_set_data_ext(multi.get(), state.data(), state.size() - 1, 0, flags) == 0,
          "truncated tensor rejected");
    CHECK(multi_hybrid->get_mem_recr()->seq_pos_max(0) == -1 && multi_hybrid->get_mem_attn()->seq_pos_max(0) == -1,
          "late failure drops both recurrent and attention state");

    // A cleared recurrent tail alone can mask stale attention and indexer rows
    // because the hybrid position is the minimum across its components.
    REQUIRE(multi_hybrid->get_mem_idx(), "expected a mirrored indexer");
    REQUIRE(!decode_and_get_logits(multi.get(), prompt, 0).empty(), "refill hybrid slot");
    for (bool partial : { true, false }) {
        const auto mode = partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
        std::vector<uint8_t> empty(llama_state_seq_get_size_ext(multi.get(), 1, mode));
        REQUIRE(!empty.empty() && llama_state_seq_get_data_ext(multi.get(), empty.data(), empty.size(), 1, mode)
                == empty.size(), "save empty peer");
        REQUIRE(llama_state_seq_set_data_ext(multi.get(), empty.data(), empty.size(), 0, mode)
                == empty.size(), "restore empty peer into occupied slot");
        CHECK(multi_hybrid->get_mem_recr()->seq_pos_max(0) == -1, "empty restore clears recurrent tail");
        CHECK(multi_hybrid->get_mem_attn()->seq_pos_max(0) == (partial ? original_pos : -1),
              "only full restore clears attention");
        CHECK(multi_hybrid->get_mem_idx()->seq_pos_max(0) == (partial ? original_pos : -1),
              "only full restore clears the mirrored indexer");
    }

    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    REQUIRE(llama_set_sampler(ctx.get(), 0, chain.get()), "enable backend sampling");
    int8_t output = 1;
    null_seq_row.logits = &output;
    CHECK(llama_decode(ctx.get(), null_seq_row) == -1, "backend sampling rejects a null sequence row");
    missing_n_seq_id.logits = &output;
    seq_id = -1;
    CHECK(llama_decode(ctx.get(), missing_n_seq_id) == -1, "backend sampling rejects invalid sequence ids");
    seq_id = 1;
    CHECK(llama_decode(ctx.get(), missing_n_seq_id) == -1, "backend sampling rejects the first out-of-range id");
    seq_id = 0;
    CHECK(llama_decode(ctx.get(), missing_n_seq_id) == 0, "valid sampling input with implicit count");
    REQUIRE(llama_set_sampler(ctx.get(), 0, nullptr), "disable backend sampling");
}

// Logit-level companion of test-qwen35-q80-paged-kv Test 6: on this synthetic Qwen4 hybrid the
// recurrent rollback plane visibly changes the logits, so reading the wrong plane is detected
// directly. Every scenario must match a plain decode of the same tokens (up to rounding from
// the different batch splits; a wrong plane changes the logits by ~1e-1 here).
void test_rollback_index_follows_sequences() {
    auto model = make_synthetic_qwen4_model(/*n_layer=*/ 8, /*n_ctx_train=*/ 512, /*seed=*/ 20261231, /*with_ple=*/ false);
    ScopedEnv env_rs("LLAMA_QWEN4_RS", "4");

    auto decode = [](llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0,
                     std::vector<llama_seq_id> seqs) {
        llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, (int32_t) seqs.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.token[i]    = toks[i];
            batch.pos[i]      = pos0 + (llama_pos) i;
            batch.n_seq_id[i] = (int32_t) seqs.size();
            for (size_t j = 0; j < seqs.size(); ++j) {
                batch.seq_id[i][j] = seqs[j];
            }
            batch.logits[i] = i + 1 == toks.size();
        }
        batch.n_tokens = (int32_t) toks.size();
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        REQUIRE(rc == 0, "llama_decode failed");
        const float * logits = llama_get_logits_ith(ctx, -1);
        REQUIRE(logits != nullptr, "logits null");
        return std::vector<float>(logits, logits + kSynthVocabSize);
    };

    const float tol = 1e-4f;
    const std::vector<llama_token> accepted = { 1, 5, 9, 11, 13 }; // prompt + 2 accepted drafts
    const llama_token next = 23;

    auto ref = make_ctx(model.get());
    REQUIRE(llama_n_rs_seq(ref.get()) == 4, "rollback ring enabled");
    decode(ref.get(), accepted, 0, { 0 });
    const auto logits_accepted = decode(ref.get(), { next }, 5, { 0 });
    auto ref_fresh = make_ctx(model.get());
    const auto logits_fresh = decode(ref_fresh.get(), { 7, 3, 8 }, 0, { 0 });

    // verify positions 3..6 for `seq`, then keep [0, 5): rollback selects plane 2
    auto verify_and_rollback = [&](llama_context * ctx, llama_seq_id seq) {
        decode(ctx, { 1, 5, 9 }, 0, { seq });
        decode(ctx, { 11, 13, 17, 19 }, 3, { seq });
        REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx), seq, 5, -1), "rollback accepted");
    };

    // copy after rollback: the copy continues from the accepted state
    {
        auto ctx = make_ctx(model.get(), false, 2);
        verify_and_rollback(ctx.get(), 0);
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
        CHECK(max_abs_diff(logits_accepted, decode(ctx.get(), { next }, 5, { 1 })) <= tol, "copied sequence continues from the accepted state");
        CHECK(max_abs_diff(logits_accepted, decode(ctx.get(), { next }, 5, { 0 })) <= tol, "source continues from the accepted state");
    }

    // a sequence id reused after its rolled-back sequence was removed starts from the zero state
    for (int via_keep = 0; via_keep < 2; ++via_keep) {
        auto ctx = make_ctx(model.get(), false, 2);
        const llama_seq_id victim = via_keep ? 1 : 0;
        verify_and_rollback(ctx.get(), victim);
        if (via_keep) {
            llama_memory_seq_keep(llama_get_memory(ctx.get()), 0);
        } else {
            REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), victim, 0, 1000), "finite full removal");
        }
        CHECK(max_abs_diff(logits_fresh, decode(ctx.get(), { 7, 3, 8 }, 0, { victim })) <= tol, "reused sequence id starts fresh");
    }

    // seq 1 reached position 4 via rollback (plane 2), seq 0 via plain decode (plane 0): a token
    // for { 1, 0 } continues from seq 1's cell and must read seq 1's plane
    {
        auto ctx = make_ctx(model.get(), false, 2);
        verify_and_rollback(ctx.get(), 1);
        decode(ctx.get(), accepted, 0, { 0 });
        CHECK(max_abs_diff(logits_accepted, decode(ctx.get(), { next }, 5, { 1, 0 })) <= tol, "shared token reads the first sequence's plane");
    }

    // a rolled-back tail shared by seqs { 1, 2 } is not disturbed by a batch for other sequences
    {
        auto ctx = make_ctx(model.get(), false, 4);
        decode(ctx.get(), { 2, 4 }, 0, { 0 });
        verify_and_rollback(ctx.get(), 1);
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 1, 2, -1, -1);
        decode(ctx.get(), { 6, 8 }, 0, { 3 });

        llama_batch batch = llama_batch_init(2, 0, 1);
        const llama_seq_id seqs[2] = { 0, 3 };
        for (int k = 0; k < 2; ++k) {
            batch.token[k] = 10 + k; batch.pos[k] = 2; batch.n_seq_id[k] = 1; batch.seq_id[k][0] = seqs[k]; batch.logits[k] = 1;
        }
        batch.n_tokens = 2;
        REQUIRE(llama_decode(ctx.get(), batch) == 0, "batch for seqs 0 and 3");
        llama_batch_free(batch);

        CHECK(max_abs_diff(logits_accepted, decode(ctx.get(), { next }, 5, { 1 })) <= tol, "untouched shared tail keeps its plane (seq 1)");
        CHECK(max_abs_diff(logits_accepted, decode(ctx.get(), { next }, 5, { 2 })) <= tol, "untouched shared tail keeps its plane (seq 2)");
    }
}

void test_deferred_commit_exact_parity() {
    auto model = make_synthetic_qwen4_model(/*n_layer=*/ 8, /*n_ctx_train=*/ 512, /*seed=*/ 20261215, /*with_ple=*/ true);

    ScopedEnv env_rs("LLAMA_QWEN4_RS", "5");

    // Create reference context (normal RS=5, 6 FP32 S rows)
    llama_context_ptr ctx_ref;
    {
        ScopedEnv env_def("LLAMA_GDN_DEFERRED_COMMIT", "0");
        ctx_ref = make_ctx(model.get(), /*paged_kv=*/ true);
        CHECK(!llama_memory_is_deferred_gdn_commit(ctx_ref.get()), "reference context has deferred_gdn_commit=false");
        CHECK(common_speculative_ddtree::can_use_single_seq_tree(model.get(), ctx_ref.get(), 6),
              "reference context permits DDTree");
    }

    // Create deferred-commit context (1 FP32 S row + tiny replay tape)
    llama_context_ptr ctx_def;
    {
        ScopedEnv env_def("LLAMA_GDN_DEFERRED_COMMIT", "1");
        ctx_def = make_ctx(model.get(), /*paged_kv=*/ true);
        CHECK(llama_memory_is_deferred_gdn_commit(ctx_def.get()), "candidate context has deferred_gdn_commit=true");
        CHECK(!common_speculative_ddtree::can_use_single_seq_tree(model.get(), ctx_def.get(), 6),
              "deferred_gdn_commit cleanly gates off DDTree");
    }

    // Verify RS buffer is strictly smaller under deferred_gdn_commit
    auto * hyb_ref = dynamic_cast<llama_memory_hybrid *>(ctx_ref->get_memory());
    auto * hyb_def = dynamic_cast<llama_memory_hybrid *>(ctx_def->get_memory());
    REQUIRE(hyb_ref != nullptr && hyb_def != nullptr, "expected hybrid memory");
    size_t rs_ref_bytes = 0, rs_def_bytes = 0;
    for (const auto & [b, sz] : hyb_ref->get_mem_recr()->memory_breakdown()) rs_ref_bytes += sz;
    for (const auto & [b, sz] : hyb_def->get_mem_recr()->memory_breakdown()) rs_def_bytes += sz;
    CHECK(rs_def_bytes < rs_ref_bytes,
          "deferred RS bytes (" + std::to_string(rs_def_bytes) + ") < ref RS bytes (" + std::to_string(rs_ref_bytes) + ")");

    // Verify smart paged-KV group consolidation (synthetic 8-layer model has 2 attn layers -> 1 group!)
    CHECK(hyb_def->get_mem_attn()->get_storage_group_count() == 1,
          "small paged KV consolidates to 1 storage group (got " +
          std::to_string(hyb_def->get_mem_attn()->get_storage_group_count()) + ")");

    // Test every rollback depth rollback = 0, 1, 2, 3, 4, 5 after an 11-token prefill
    const std::vector<llama_token> prompt = { 1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 };
    const std::vector<llama_token> verify_toks = { 11, 22, 33, 44, 55, 66 };
    const std::vector<llama_token> next_verify = { 15, 25, 35, 45, 55, 65 };
    const std::vector<llama_token> probe_single = { 77 };

    // Inject a late rejection on the dedicated commit scheduler only. It
    // discovers the checked wait lazily, after the main scheduler was created.
    {
        ScopedEnv env_def("LLAMA_GDN_DEFERRED_COMMIT", "1");
        struct replay_probe {
            decltype(ggml_backend_i::graph_compute) compute;
            bool submitted = false;
            bool rejected = false;
        } probe{};
        ggml_backend_device device{};
        ggml_backend_reg registry{};
        auto ctx = make_ctx(model.get(), /*paged_kv=*/ true);
        // The synthetic model explicitly lists CPU first. Hook its replay backend,
        // leaving the shared device and registry intact.
        auto sched = ctx->get_sched();
        auto cpu = ggml_backend_sched_get_backend(sched, 0);
        auto original = cpu->device;
        device = *original;
        registry = *device.reg;
        registry.context = &probe;
        registry.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, "ggml_backend_synchronize_checked") != 0) {
                return nullptr;
            }
            const ggml_backend_synchronize_checked_t wait = [](ggml_backend_t backend) {
                ggml_backend_synchronize(backend);
                auto & state = *static_cast<replay_probe *>(backend->device->reg->context);
                state.rejected = state.submitted;
                return !state.rejected;
            };
            return reinterpret_cast<void *>(wait);
        };
        device.reg = &registry;
        cpu->device = &device;

        decode_and_get_logits(ctx.get(), prompt, 0);
        decode_and_get_logits(ctx.get(), verify_toks, (llama_pos) prompt.size());
        auto * hybrid = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
        REQUIRE(hybrid && hybrid->get_mem_recr()->has_pending_gdn_commit(), "expected pending replay");
        auto * recurrent = hybrid->get_mem_recr();
        const auto pending = recurrent->get_pending_gdn_commit_tokens();

        probe.compute = cpu->iface.graph_compute;
        cpu->iface.graph_compute = [](ggml_backend_t backend, ggml_cgraph * graph) {
            auto & state = *static_cast<replay_probe *>(backend->device->reg->context);
            const auto status = state.compute(backend, graph);
            state.submitted = status == GGML_STATUS_SUCCESS;
            return status;
        };
        const bool committed = ctx->flush_pending_gdn_commit();
        cpu->iface.graph_compute = probe.compute;
        cpu->device = original;
        CHECK(probe.submitted, "commit graph submission must succeed before rejection");
        CHECK(probe.rejected && !committed, "late backend rejection must fail the GDN commit");
        CHECK(recurrent->has_pending_gdn_commit() && recurrent->get_pending_gdn_commit_tokens() == pending,
              "failed replay must not acknowledge pending tokens");
    }

    for (int rb = 0; rb <= 5; ++rb) {
        llama_memory_clear(ctx_ref->get_memory(), true);
        llama_memory_clear(ctx_def->get_memory(), true);

        // 1. Prefill (> K)
        auto lg_p_ref = decode_and_get_logits(ctx_ref.get(), prompt, 0);
        auto lg_p_def = decode_and_get_logits(ctx_def.get(), prompt, 0);
        CHECK(max_abs_diff(lg_p_ref, lg_p_def) < 1e-6f,
              "prefill parity rb=" + std::to_string(rb));

        // 2. Speculative verify (M = 6 tokens)
        llama_pos pos = (llama_pos) prompt.size();
        auto lg_v_ref = decode_and_get_logits(ctx_ref.get(), verify_toks, pos);
        auto lg_v_def = decode_and_get_logits(ctx_def.get(), verify_toks, pos);
        CHECK(max_abs_diff(lg_v_ref, lg_v_def) < 1e-6f,
              "verify parity rb=" + std::to_string(rb));

        // 3. Partial rollback by rb (keep a = 6 - rb tokens)
        const int accepted = 6 - rb;
        if (rb > 0) {
            const llama_pos rm_from = pos + accepted;
            CHECK(llama_memory_seq_rm(ctx_ref->get_memory(), 0, rm_from, -1), "ref seq_rm");
            CHECK(llama_memory_seq_rm(ctx_def->get_memory(), 0, rm_from, -1), "def seq_rm");
        }
        pos += accepted;

        // 4. Subsequent verify step (triggers flush_pending_gdn_commit(a = 6 - rb)!)
        auto lg_n_ref = decode_and_get_logits(ctx_ref.get(), next_verify, pos);
        auto lg_n_def = decode_and_get_logits(ctx_def.get(), next_verify, pos);
        const float d1 = max_abs_diff(lg_n_ref, lg_n_def);
        CHECK(d1 < 1e-5f && argmax_tok(lg_n_ref) == argmax_tok(lg_n_def),
              "post-rollback verify parity rb=" + std::to_string(rb) + " max_diff=" + std::to_string(d1));

        // 5. Second chained rollback (rb2 = (rb + 2) % 6) + single-token decode
        const int rb2 = (rb + 2) % 6;
        const int acc2 = 6 - rb2;
        if (rb2 > 0) {
            CHECK(llama_memory_seq_rm(ctx_ref->get_memory(), 0, pos + acc2, -1), "ref seq_rm 2");
            CHECK(llama_memory_seq_rm(ctx_def->get_memory(), 0, pos + acc2, -1), "def seq_rm 2");
        }
        pos += acc2;

        auto lg_s_ref = decode_and_get_logits(ctx_ref.get(), probe_single, pos);
        auto lg_s_def = decode_and_get_logits(ctx_def.get(), probe_single, pos);
        const float d2 = max_abs_diff(lg_s_ref, lg_s_def);
        CHECK(d2 < 1e-5f && argmax_tok(lg_s_ref) == argmax_tok(lg_s_def),
              "chained rollback single-tok parity rb=" + std::to_string(rb) +
              " rb2=" + std::to_string(rb2) + " max_diff=" + std::to_string(d2));
    }

    // Test fresh-sequence small prompt (2 <= n_tokens <= K, rs_zero == 0!) + state_write/state_read while pending!
    {
        llama_memory_clear(ctx_ref->get_memory(), true);
        llama_memory_clear(ctx_def->get_memory(), true);

        const std::vector<llama_token> short_prompt = { 1, 7, 13, 19 };
        auto lg0_ref = decode_and_get_logits(ctx_ref.get(), short_prompt, 0);
        auto lg0_def = decode_and_get_logits(ctx_def.get(), short_prompt, 0);
        CHECK(max_abs_diff(lg0_ref, lg0_def) < 1e-6f, "short fresh prompt parity");

        // Rollback 1 token, then serialize state while pending commit is armed!
        CHECK(llama_memory_seq_rm(ctx_ref->get_memory(), 0, 3, -1), "ref short seq_rm");
        CHECK(llama_memory_seq_rm(ctx_def->get_memory(), 0, 3, -1), "def short seq_rm");

        const size_t sz_def = llama_state_seq_get_size(ctx_def.get(), 0);
        std::vector<uint8_t> blob(sz_def);
        const size_t wr_def = llama_state_seq_get_data(ctx_def.get(), blob.data(), blob.size(), 0);
        CHECK(wr_def == sz_def && wr_def > 0, "state_seq_get_data flushed pending commit cleanly");

        // Clear and restore into ctx_def, then compare next token against ctx_ref
        llama_memory_clear(ctx_def->get_memory(), true);
        const size_t rd_def = llama_state_seq_set_data(ctx_def.get(), blob.data(), blob.size(), 0);
        CHECK(rd_def == sz_def, "state_seq_set_data roundtrip succeeded");

        auto lg1_ref = decode_and_get_logits(ctx_ref.get(), probe_single, 3);
        auto lg1_def = decode_and_get_logits(ctx_def.get(), probe_single, 3);
        const float d_sr = max_abs_diff(lg1_ref, lg1_def);
        CHECK(d_sr < 1e-5f && argmax_tok(lg1_ref) == argmax_tok(lg1_def),
              "state_write/read roundtrip parity max_diff=" + std::to_string(d_sr));
    }
}

// llama_decode failure semantics for hybrid recurrent memory: a ubatch that fails must not
// stay in memory. Recurrent states are updated in place, so once the graph has started the
// pre-ubatch state of the affected sequence may be gone; it must then be removed entirely
// (detectable through seq_pos_max == -1), never left at advanced positions with stale state.
// Other sequences must be untouched.
struct abort_after_nodes {
    int calls     = 0;
    int threshold = -1;
};

bool abort_after_nodes_cb(void * data) {
    auto * a = static_cast<abort_after_nodes *>(data);
    return a->threshold >= 0 && a->calls++ >= a->threshold;
}

std::vector<uint8_t> seq_state_bytes(llama_context * ctx, llama_seq_id seq_id) {
    std::vector<uint8_t> buf(llama_state_seq_get_size(ctx, seq_id));
    buf.resize(llama_state_seq_get_data(ctx, buf.data(), buf.size(), seq_id));
    return buf;
}

int decode_seq_rc(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, llama_seq_id seq_id) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    batch.n_tokens = (int32_t) toks.size();
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos0 + (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = (i + 1 == toks.size()) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

std::vector<float> decode_seq_logits(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, llama_seq_id seq_id) {
    REQUIRE(decode_seq_rc(ctx, toks, pos0, seq_id) == 0, "llama_decode failed");
    const float * logits = llama_get_logits_ith(ctx, -1);
    REQUIRE(logits != nullptr, "logits null");
    return std::vector<float>(logits, logits + kSynthVocabSize);
}

void test_aborted_decode_rollback() {
    for (const bool ring : { false, true }) {
        ScopedEnv rs_env("LLAMA_QWEN4_RS", ring ? "4" : nullptr);
        auto model = make_synthetic_qwen4_model(/*n_layer=*/ 8, /*n_ctx_train=*/ 512, /*seed=*/ 20261231, /*with_ple=*/ false);

        struct scenario {
            uint32_t n_ubatch;
            std::vector<llama_token> failing;
            bool second_ubatch;
        };
        const scenario scenarios[] = {
            { 32, { 23 },                             false },
            { 32, { 23, 29, 31 },                     false },
            { 4,  { 23, 29, 31, 37, 41, 43, 47, 53 }, true  },
        };
        const std::vector<llama_token> prefix    = { 1, 5, 9, 11, 13, 17 };
        const std::vector<llama_token> bystander = { 7, 3, 44, 12, 90 };

        for (const auto & sc : scenarios) {
            abort_after_nodes ab;
            auto make = [&](abort_after_nodes * a) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = sc.n_ubatch;
                cp.n_seq_max = 2; cp.kv_unified = true;
                cp.n_threads = 2; cp.n_threads_batch = 2;
                cp.n_rs_seq = ring ? 4 : 0;
                cp.abort_callback = abort_after_nodes_cb; cp.abort_callback_data = a;
                llama_context_ptr c(llama_init_from_model(model.get(), cp));
                REQUIRE(c != nullptr, "llama_init_from_model failed");
                return c;
            };
            auto ctx = make(&ab);
            abort_after_nodes ab_ref;
            auto ref = make(&ab_ref);

            decode_seq_logits(ctx.get(), bystander, 0, 1);
            decode_seq_logits(ref.get(), bystander, 0, 1);
            decode_seq_logits(ctx.get(), prefix, 0, 0);
            decode_seq_logits(ref.get(), prefix, 0, 0);
            auto * mem = llama_get_memory(ctx.get());
            const llama_pos p = (llama_pos) prefix.size();
            const auto pre0 = seq_state_bytes(ctx.get(), 0);
            const auto pre1 = seq_state_bytes(ctx.get(), 1);

            int threshold = 40;
            if (sc.second_ubatch) {
                // count the graph nodes of one ubatch so the abort lands inside the second one
                abort_after_nodes probe;
                probe.threshold = 1 << 30;
                auto c = make(&probe);
                decode_seq_logits(c.get(), prefix, 0, 0);
                probe.calls = 0;
                decode_seq_logits(c.get(), std::vector<llama_token>(sc.failing.begin(), sc.failing.begin() + 4), p, 0);
                threshold = probe.calls + 40;
            }
            ab.calls = 0;
            ab.threshold = threshold;
            const int rc = decode_seq_rc(ctx.get(), sc.failing, p, 0);
            ab.threshold = -1;
            CHECK(rc == 2, "aborted decode must return 2");

            const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
            const bool exact   = pmax == p - 1 && seq_state_bytes(ctx.get(), 0) == pre0;
            const bool dropped = pmax == -1 && llama_memory_seq_pos_min(mem, 0) == -1;
            CHECK(exact || dropped, "failed ubatch left seq 0 at pos_max=" + std::to_string(pmax) +
                  " (expected " + std::to_string(p - 1) + " with pre-state, or -1)");

            // the bystander sequence is untouched and continues exactly
            CHECK(llama_memory_seq_pos_max(mem, 1) == (llama_pos) bystander.size() - 1, "bystander positions changed");
            CHECK(seq_state_bytes(ctx.get(), 1) == pre1, "bystander state changed");
            const float d1 = max_abs_diff(decode_seq_logits(ctx.get(), { 55 }, (llama_pos) bystander.size(), 1),
                                          decode_seq_logits(ref.get(), { 55 }, (llama_pos) bystander.size(), 1));
            CHECK(d1 <= 1e-4f, "bystander continuation diverged: " + std::to_string(d1));

            // seq 0 recovers: re-decode from the reported position and match the reference
            std::vector<llama_token> redo;
            llama_pos from = 0;
            if (dropped) {
                redo = prefix;
            } else {
                from = p;
            }
            redo.insert(redo.end(), sc.failing.begin(), sc.failing.end());
            const float d0 = max_abs_diff(decode_seq_logits(ctx.get(), redo, from, 0),
                                          decode_seq_logits(ref.get(), sc.failing, p, 0));
            CHECK(d0 <= 1e-4f, "seq 0 continuation after recovery diverged: " + std::to_string(d0));
        }
    }

    // A failed deferred GDN commit replay (run at the start of the next decode) may leave the
    // live row partially updated; the sequence must not be kept with the replay still pending.
    {
        ScopedEnv rs_env("LLAMA_QWEN4_RS", "4");
        ScopedEnv defer_env("LLAMA_GDN_DEFERRED_COMMIT", "1");
        auto model = make_synthetic_qwen4_model(/*n_layer=*/ 8, /*n_ctx_train=*/ 512, /*seed=*/ 12345, /*with_ple=*/ false);
        for (const int threshold : { 0, 5, 10, 20 }) {
            abort_after_nodes ab, ab_ref;
            auto make = [&](abort_after_nodes * a) {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 32; cp.n_seq_max = 1;
                cp.n_threads = 2; cp.n_threads_batch = 2; cp.n_rs_seq = 4;
                cp.abort_callback = abort_after_nodes_cb; cp.abort_callback_data = a;
                llama_context_ptr c(llama_init_from_model(model.get(), cp));
                REQUIRE(c != nullptr, "llama_init_from_model failed");
                return c;
            };
            auto ctx = make(&ab);
            auto ref = make(&ab_ref);
            const std::vector<llama_token> prefix = { 1, 5, 9, 11, 13, 17 };
            const std::vector<llama_token> verify = { 23, 29, 31 };
            for (auto * c : { ctx.get(), ref.get() }) {
                decode_seq_logits(c, prefix, 0, 0);
                decode_seq_logits(c, verify, 6, 0);
            }
            ab.calls = 0;
            ab.threshold = threshold;
            const int rc = decode_seq_rc(ctx.get(), { 37 }, 9, 0);
            ab.threshold = -1;
            CHECK(rc != 0, "aborted decode must fail");
            auto * mem = llama_get_memory(ctx.get());
            const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
            CHECK(pmax == 8 || pmax == -1, "unexpected pos_max after failed decode: " + std::to_string(pmax));
            std::vector<llama_token> redo;
            llama_pos from = 9;
            if (pmax == -1) {
                redo = prefix;
                redo.insert(redo.end(), verify.begin(), verify.end());
                from = 0;
            }
            redo.push_back(37);
            const float d = max_abs_diff(decode_seq_logits(ctx.get(), redo, from, 0),
                                         decode_seq_logits(ref.get(), { 37 }, 9, 0));
            CHECK(d <= 1e-4f, "continuation after failed deferred commit diverged (threshold " +
                  std::to_string(threshold) + "): " + std::to_string(d));
        }
    }
}

} // namespace

int main() {
    ggml_backend_load_all();
    test_ple_and_sampling_outputs();
    test_interrupted_hybrid_read();
    test_runtime_boundaries();
    test_deferred_commit_exact_parity();
    test_aborted_decode_rollback();
    test_rollback_index_follows_sequences();
    std::printf("test-gdn-deferred-commit: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
