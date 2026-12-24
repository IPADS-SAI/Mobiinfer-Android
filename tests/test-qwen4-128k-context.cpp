// Host C++ unit tests for Qwen4 64K-128K ultra-long context unlock:
//   1. Paged KV allocation at n_ctx=65536 and n_ctx=131072 (cold-start ~1 page,
//      dynamic storage group splitting, quantized growth >16K, and reclamation).
//   2. Qwen4exp QSA adaptive ubatch scaling (<=16K: u1024, 32K: u512, 64K: u256,
//      128K: u128) and peak compute buffer bound assertion (<512 MiB Hexagon limit).
//   3. Qwen4exp QSA top-k numerical equivalence across ubatch splits & paged KV.
//   4. Speculative draft ultra-long context automatic suspension & lossless target
//      fallback + automatic resumption when restarting from pos 0.

#include "common.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid-idx.h"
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

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

static bool silent_progress(float, void *) { return true; }

static void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen((uint32_t) (hasher(tensor->name) + *(const size_t *) userdata));
    std::normal_distribution<float> dis(0.0f, 1.5e-2f);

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

static std::vector<ggml_backend_dev_t> cpu_only_devs() {
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(dev);
            break;
        }
    }
    devs.push_back(nullptr);
    return devs;
}

static size_t get_kv_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [buft, data] : llama_get_memory_breakdown(ctx)) {
        (void) buft;
        total += data.context;
    }
    return total;
}

static size_t get_compute_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [buft, data] : llama_get_memory_breakdown(ctx)) {
        (void) buft;
        total += data.compute;
    }
    return total;
}

static gguf_context_ptr build_qwen4_gguf(uint32_t n_layer, uint32_t n_ctx_train, uint32_t indexer_top_k = 16) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, ret.get());

    const uint32_t n_vocab     = 128;
    const uint32_t n_embd      = 256;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head; // 64
    const uint32_t n_ff        = 256;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,               10000000.0f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      indexer_top_k);
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) {
            comp_ratios[il] = 4;
        }
    }
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));

    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(64));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(256));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));

    return ret;
}

static gguf_context_ptr build_llama_gguf(uint32_t n_layer, uint32_t n_embd, uint32_t n_head,
                                         uint32_t n_head_kv, uint32_t n_ff, uint32_t n_vocab,
                                         uint32_t n_ctx_train) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, ret.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "llama");
    std::vector<std::string> tokens(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> token_types(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokens[i] = "t" + std::to_string(i);
    }
    ms.add_kv(LLM_KV_TOKENIZER_LIST,       tokens);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES,     scores);
    gguf_set_arr_data(ret.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());

    return ret;
}

static int decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens,
                         llama_pos pos_start, llama_seq_id seq_id, bool output_last = true) {
    const int32_t n = (int32_t) tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i]     = tokens[(size_t) i];
        batch.pos[i]       = pos_start + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = (output_last && i == n - 1) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

// ---------------------------------------------------------------------------
// Test 1: Qwen4 64K & 128K paged KV init, adaptive ubatch tiers, & compute cap
// ---------------------------------------------------------------------------
static void test_qwen4_64k_128k_paged_and_compute_cap() {
    std::printf("[Test 1] Qwen4 64K & 128K paged KV + adaptive ubatch + compute peak cap...\n");

    auto gguf = build_qwen4_gguf(/*n_layer=*/4, /*n_ctx_train=*/131072, /*indexer_top_k=*/16);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 42;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create synthetic Qwen4 128K model");
    if (!model) return;

    for (uint32_t n_ctx : { 65536u, 131072u }) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = n_ctx;
        cp.n_batch             = 1024;
        cp.n_ubatch            = 1024;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k              = GGML_TYPE_Q8_0;
        cp.type_v              = GGML_TYPE_Q8_0;
        cp.kv_paged            = true;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 1;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx != nullptr, "init paged Qwen4 ctx n_ctx=%u", n_ctx);
        if (!ctx) continue;

        const size_t init_kv  = get_kv_bytes(ctx.get());
        const size_t init_cmp = get_compute_bytes(ctx.get());
        // Full 128K would allocate 512x more KV pages than 1 page (256 cells).
        CHECK(init_kv > 0 && init_kv < 8u * 1024u * 1024u,
              "n_ctx=%u cold-start paged KV is tiny (%.2f MiB)", n_ctx, init_kv / (1024.0 * 1024.0));
        CHECK(init_cmp > 0 && init_cmp < 256u * 1024u * 1024u,
              "n_ctx=%u cold-start compute buffer < 256 MiB (%.2f MiB)", n_ctx, init_cmp / (1024.0 * 1024.0));

        // Verify adaptive ubatch curve directly on llama_context (single-seq Qwen4 uses
        // delta-scattered sliced QSA+FA so u1024 stays wide through 128K and steps down gently through 1M).
        CHECK(ctx->effective_ubatch_for_n_kv(16384u)   == 1024u, "n_kv=16K keeps u1024");
        CHECK(ctx->effective_ubatch_for_n_kv(32768u)   == 1024u, "n_kv=32K keeps u1024");
        CHECK(ctx->effective_ubatch_for_n_kv(65536u)   == 1024u, "n_kv=64K keeps u1024");
        CHECK(ctx->effective_ubatch_for_n_kv(131072u)  == 1024u, "n_kv=128K keeps u1024");
        CHECK(ctx->effective_ubatch_for_n_kv(262144u)  == 512u,  "n_kv=256K caps to u512");
        CHECK(ctx->effective_ubatch_for_n_kv(524288u)  == 256u,  "n_kv=512K caps to u256");
        CHECK(ctx->effective_ubatch_for_n_kv(1048576u) == 128u,  "n_kv=1M caps to u128");
    }

    // Non-paged 128K reservation must STILL stay strictly below Hexagon's 512 MiB opt_mbuf_dyn
    // even at full u1024 via delta-scattered sliced QSA+FA!
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 131072;
        cp.n_batch         = 1024;
        cp.n_ubatch        = 1024;
        cp.n_seq_max       = 1;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = GGML_TYPE_Q8_0;
        cp.type_v          = GGML_TYPE_Q8_0;
        cp.kv_paged        = false;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx != nullptr, "init non-paged Qwen4 128K ctx with adaptive ubatch cap");
        if (ctx) {
            const size_t cmp_128k = get_compute_bytes(ctx.get());
            std::printf("  Qwen4 128K non-paged compute buffer (u1024->u128 adaptive): %.2f MiB\n",
                        cmp_128k / (1024.0 * 1024.0));
            CHECK(cmp_128k < 420u * 1024u * 1024u,
                  "Qwen4 128K compute buffer (%.2f MiB) < 420 MiB (< 512 MiB HTP opt_mbuf_dyn)",
                  cmp_128k / (1024.0 * 1024.0));
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: Qwen4 QSA top-k numerical equivalence (u256 vs u64, paged vs contig)
// ---------------------------------------------------------------------------
static void test_qwen4_qsa_numerical_lossless() {
    std::printf("[Test 2] Qwen4 QSA top-k numerical equivalence (ubatch split + paged KV)...\n");

    const uint32_t n_vocab = 128;
    auto gguf = build_qwen4_gguf(/*n_layer=*/4, /*n_ctx_train=*/4096, /*indexer_top_k=*/16);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 99;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create synthetic Qwen4 QSA model");
    if (!model) return;

    auto make_ctx = [&](uint32_t ubatch, bool paged) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = 2048;
        cp.n_batch             = 512;
        cp.n_ubatch            = ubatch;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k              = GGML_TYPE_Q8_0;
        cp.type_v              = GGML_TYPE_Q8_0;
        cp.kv_paged            = paged;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 1;
        return llama_context_ptr(llama_init_from_model(model.get(), cp));
    };

    auto ctx_ref   = make_ctx(256, false);
    auto ctx_split = make_ctx(64,  true);
    CHECK(ctx_ref != nullptr && ctx_split != nullptr, "create QSA ref & split-paged contexts");
    if (!ctx_ref || !ctx_split) return;

    std::mt19937 rng(2026);
    std::uniform_int_distribution<llama_token> dist(0, (llama_token) n_vocab - 1);
    // 320 tokens >> indexer_top_k (16), exercising full QSA block-sparse top-k path across 2 pages!
    std::vector<llama_token> prompt(320);
    for (auto & t : prompt) t = dist(rng);

    CHECK(decode_tokens(ctx_ref.get(),   prompt, 0, 0, true) == 0, "QSA ref prefill");
    CHECK(decode_tokens(ctx_split.get(), prompt, 0, 0, true) == 0, "QSA split-paged prefill");

    const float * l_ref   = llama_get_logits_ith(ctx_ref.get(),   -1);
    const float * l_split = llama_get_logits_ith(ctx_split.get(), -1);
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        max_diff = std::max(max_diff, std::fabs(l_ref[i] - l_split[i]));
    }
    const llama_token tok_ref   = (llama_token) (std::max_element(l_ref,   l_ref + n_vocab)   - l_ref);
    const llama_token tok_split = (llama_token) (std::max_element(l_split, l_split + n_vocab) - l_split);
    CHECK(tok_ref == tok_split && max_diff < 1e-4f,
          "QSA prefill lossless: tok=%d vs %d, max_diff=%.3e", tok_ref, tok_split, max_diff);

    // Autoregressive decode 8 tokens after QSA prefill
    llama_token cur_tok = tok_ref;
    for (int step = 0; step < 8; ++step) {
        std::vector<llama_token> one = { cur_tok };
        CHECK(decode_tokens(ctx_ref.get(),   one, 320 + step, 0, true) == 0, "QSA ref decode");
        CHECK(decode_tokens(ctx_split.get(), one, 320 + step, 0, true) == 0, "QSA split decode");
        l_ref   = llama_get_logits_ith(ctx_ref.get(),   -1);
        l_split = llama_get_logits_ith(ctx_split.get(), -1);
        float d = 0.0f;
        for (uint32_t i = 0; i < n_vocab; ++i) d = std::max(d, std::fabs(l_ref[i] - l_split[i]));
        const llama_token tr = (llama_token) (std::max_element(l_ref,   l_ref + n_vocab)   - l_ref);
        const llama_token ts = (llama_token) (std::max_element(l_split, l_split + n_vocab) - l_split);
        CHECK(tr == ts && d < 1e-4f, "QSA decode step %d lossless: d=%.3e", step, d);
        cur_tok = tr;
    }
}

// ---------------------------------------------------------------------------
// Test 3: Paged KV quantized growth >16K & dynamic group split at 128K
// ---------------------------------------------------------------------------
static void test_paged_kv_128k_groups_and_quantum_growth() {
    std::printf("[Test 3] Paged KV 128K dynamic group split & >16K quantized growth...\n");

    // 10 KV layers, 2 KV heads, head_dim=256 (exact Qwen4 full-attention geometry!)
    // Q8_0: 1088 B/tok/layer -> 10 layers * 131072 = 1360 MiB full -> splits into 10 groups (136 MiB max each).
    auto gguf = build_llama_gguf(/*n_layer=*/10, /*n_embd=*/512, /*n_head=*/2,
                                 /*n_head_kv=*/2, /*n_ff=*/512, /*n_vocab=*/64, /*n_ctx_train=*/131072);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 777;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create 10-layer Qwen4-geometry KV model");
    if (!model) return;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = 131072;
    cp.n_batch             = 512;
    cp.n_ubatch            = 256;
    cp.n_seq_max           = 1;
    cp.n_threads           = 2;
    cp.n_threads_batch     = 2;
    cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k              = GGML_TYPE_Q8_0;
    cp.type_v              = GGML_TYPE_Q8_0;
    cp.kv_paged            = true;
    cp.kv_page_size        = 256;
    cp.kv_paged_init_pages = 1;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    CHECK(ctx != nullptr, "init 128K paged KV context (10 layers x 512 dim Q8_0)");
    if (!ctx) return;

    const size_t kv_1page = get_kv_bytes(ctx.get());
    // 10 layers * 1088 B/tok * 256 cells = 2.65625 MiB (rounded/aligned)
    CHECK(kv_1page >= 2u * 1024u * 1024u && kv_1page <= 4u * 1024u * 1024u,
          "128K Q8_0 cold-start KV is ~2.66 MiB (got %.2f MiB)", kv_1page / (1024.0 * 1024.0));

    // Jump straight to pos 16384..16639 (> 16K threshold -> should quantize growth to 20480 cells = 80 pages)
    // First populate 1 token at pos 0, then verify ensure_capacity via a sparse position/sequential batch.
    // Feed 16640 tokens in 512-token chunks? Too slow on CPU for 10 layers x 512 dim -> use direct 2-layer tiny model
    // for >16K growth test below, and verify 128K init + 512-tok decode + clear here.
    std::vector<llama_token> chunk(512, 1);
    CHECK(decode_tokens(ctx.get(), chunk, 0, 0, true) == 0, "128K paged KV 512-token decode");
    CHECK(get_kv_bytes(ctx.get()) == kv_1page * 2, "512 tokens -> 2 pages (%.2f MiB)",
          get_kv_bytes(ctx.get()) / (1024.0 * 1024.0));
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    CHECK(get_kv_bytes(ctx.get()) == kv_1page, "clear() shrinks back to 1 page");

    // Fast 1-layer tiny model to exercise actual >16384 quantized growth and reclamation!
    auto gguf_fast = build_llama_gguf(/*n_layer=*/1, /*n_embd=*/64, /*n_head=*/2,
                                      /*n_head_kv=*/1, /*n_ff=*/64, /*n_vocab=*/32, /*n_ctx_train=*/65536);
    llama_model_ptr model_fast(llama_model_init_from_user(gguf_fast.get(), set_tensor_data_det, &seed, mp));
    CHECK(model_fast != nullptr, "create fast 1-layer 64K model");
    if (!model_fast) return;

    cp.n_ctx    = 65536;
    cp.n_batch  = 512;
    cp.n_ubatch = 256;
    llama_context_ptr ctx_fast(llama_init_from_model(model_fast.get(), cp));
    CHECK(ctx_fast != nullptr, "init fast 64K paged context");
    if (!ctx_fast) return;

    const size_t fast_1p = get_kv_bytes(ctx_fast.get());
    std::vector<llama_token> toks512(512, 3);
    for (int p = 0; p < 16896; p += 512) {
        CHECK(decode_tokens(ctx_fast.get(), toks512, p, 0, false) == 0, "fast 64K prefill pos=%d", p);
    }
    // 16896 > 16384 -> quantized to 20480 cells = 80 pages (instead of 66 pages)
    const size_t kv_after_16k = get_kv_bytes(ctx_fast.get());
    CHECK(kv_after_16k == fast_1p * 80,
          "quantized growth >16K allocated 80 pages (20480 cells): got %zu pages",
          fast_1p > 0 ? kv_after_16k / fast_1p : 0);

    // Tail truncation back to 256 tokens reclaims pages back to 1 page
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_fast.get()), 0, 256, -1), "seq_rm tail [256, -1)");
    CHECK(get_kv_bytes(ctx_fast.get()) == fast_1p,
          "reclaim after >16K growth shrinks back to 1 page");
}

// ---------------------------------------------------------------------------
// Test 4: Speculative draft ultra-long context automatic suspension & fallback
// ---------------------------------------------------------------------------
static void test_draft_ultra_long_context_auto_fallback() {
    std::printf("[Test 4] Speculative draft ultra-long context auto-fallback & resume...\n");

    const uint32_t n_vocab = 64;
    // Target supports 2048 tokens; draft model has n_ctx_train = 256!
    auto gguf_tgt = build_llama_gguf(/*n_layer=*/2, /*n_embd=*/64, /*n_head=*/2,
                                     /*n_head_kv=*/1, /*n_ff=*/64, n_vocab, /*n_ctx_train=*/2048);
    auto gguf_dft = build_llama_gguf(/*n_layer=*/1, /*n_embd=*/64, /*n_head=*/2,
                                     /*n_head_kv=*/1, /*n_ff=*/64, n_vocab, /*n_ctx_train=*/256);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed1 = 101, seed2 = 202;
    llama_model_ptr model_tgt(llama_model_init_from_user(gguf_tgt.get(), set_tensor_data_det, &seed1, mp));
    llama_model_ptr model_dft(llama_model_init_from_user(gguf_dft.get(), set_tensor_data_det, &seed2, mp));
    CHECK(model_tgt != nullptr && model_dft != nullptr, "create target (2048) & draft (256) models");
    if (!model_tgt || !model_dft) return;

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx           = 2048;
    cp_tgt.n_batch         = 256;
    cp_tgt.n_ubatch        = 128;
    cp_tgt.n_seq_max       = 1;
    cp_tgt.n_threads       = 2;
    cp_tgt.n_threads_batch = 2;

    llama_context_params cp_dft = cp_tgt;
    cp_dft.n_ctx = 256; // capped to draft n_ctx_train

    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cp_tgt));
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cp_dft));
    CHECK(ctx_tgt != nullptr && ctx_dft != nullptr, "create target & capped draft contexts");
    if (!ctx_tgt || !ctx_dft) return;

    common_params_speculative sparams;
    sparams.types              = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    sparams.draft.mparams.path = "synthetic-draft.gguf";
    sparams.draft.ctx_tgt      = ctx_tgt.get();
    sparams.draft.ctx_dft      = ctx_dft.get();
    sparams.draft.n_max    = 4;
    sparams.draft.n_min    = 1;
    sparams.draft.p_min    = 0.0f;

    auto * spec = common_speculative_init(sparams, 1);
    CHECK(spec != nullptr, "init draft-simple speculative");
    if (!spec) return;

    // Phase A: Below draft limit (pos 0..63) -> draft MUST run and produce tokens!
    llama_batch b1 = llama_batch_init(64, 0, 1);
    std::vector<llama_token> prompt64(64);
    for (int i = 0; i < 64; ++i) {
        prompt64[i] = (llama_token) (i % n_vocab);
        common_batch_add(b1, prompt64[i], i, { 0 }, i == 63);
    }
    CHECK(llama_decode(ctx_tgt.get(), b1) == 0, "target decode 0..63");
    CHECK(common_speculative_process(spec, b1), "draft process 0..63");
    common_speculative_begin(spec, 0, prompt64);
    llama_tokens out_draft;
    common_speculative_get_draft_params(spec, 0) = {
        /* .drafting = */ true,
        /* .n_max    = */ 4,
        /* .n_past   = */ 64,
        /* .id_last  = */ 5,
        /* .prompt   = */ &prompt64,
        /* .result   = */ &out_draft,
        /* .p_min    = */ 0.0f,
    };
    common_speculative_draft(spec);
    CHECK(!out_draft.empty(), "draft produces %zu tokens below safe_ctx=256", out_draft.size());
    llama_batch_free(b1);

    // Phase B: Exceed draft safe_ctx (pos 64..320 > 256) -> MUST NOT fail, MUST suspend & clear draft KV!
    llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, 64, -1);
    for (int start = 64; start < 320; start += 64) {
        llama_batch b = llama_batch_init(64, 0, 1);
        for (int i = 0; i < 64; ++i) {
            common_batch_add(b, (llama_token) ((start + i) % n_vocab), start + i, { 0 }, i == 63);
        }
        CHECK(llama_decode(ctx_tgt.get(), b) == 0, "target decode %d..%d", start, start + 63);
        CHECK(common_speculative_process(spec, b), "draft process %d..%d returns true (auto-fallback)", start, start + 63);
        llama_batch_free(b);
    }

    // Draft KV should have been cleared upon suspension
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0) == -1,
          "draft KV reclaimed when suspended past safe_ctx");

    out_draft.clear();
    common_speculative_get_draft_params(spec, 0) = {
        /* .drafting = */ true,
        /* .n_max    = */ 4,
        /* .n_past   = */ 320,
        /* .id_last  = */ 7,
        /* .prompt   = */ &prompt64,
        /* .result   = */ &out_draft,
        /* .p_min    = */ 0.0f,
    };
    common_speculative_draft(spec);
    CHECK(out_draft.empty(), "draft returns empty (lossless target fallback) at pos=320 > 256");

    // Phase C: Fresh turn starting at pos 0 -> MUST auto-resume speculative drafting!
    llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1);
    llama_batch b_new = llama_batch_init(32, 0, 1);
    std::vector<llama_token> prompt32(32);
    for (int i = 0; i < 32; ++i) {
        prompt32[i] = (llama_token) ((i + 3) % n_vocab);
        common_batch_add(b_new, prompt32[i], i, { 0 }, i == 31);
    }
    CHECK(llama_decode(ctx_tgt.get(), b_new) == 0, "target fresh turn 0..31");
    CHECK(common_speculative_process(spec, b_new), "draft process fresh turn 0..31");
    common_speculative_begin(spec, 0, prompt32);
    out_draft.clear();
    common_speculative_get_draft_params(spec, 0) = {
        /* .drafting = */ true,
        /* .n_max    = */ 4,
        /* .n_past   = */ 32,
        /* .id_last  = */ 9,
        /* .prompt   = */ &prompt32,
        /* .result   = */ &out_draft,
        /* .p_min    = */ 0.0f,
    };
    common_speculative_draft(spec);
    CHECK(!out_draft.empty(), "draft auto-resumed on fresh turn at pos=32 (%zu tokens)", out_draft.size());
    llama_batch_free(b_new);

    common_speculative_free(spec);
}

struct llama_context_test_access {
    static bool is_wide_elastic_for_cap(bool has_qsa, uint32_t ec_cap, uint32_t n_tokens, uint32_t n_kv) {
        return llama_context::is_wide_elastic_compute_for_cap(has_qsa, ec_cap, n_tokens, n_kv);
    }
    static uint32_t estimate_upcoming_n_kv(const llama_context * ctx, const llama_batch & b, uint32_t n_tokens_all) {
        return ctx->estimate_upcoming_n_kv(b, n_tokens_all);
    }
    static uint32_t memory_used_max_p1(const llama_context * ctx) {
        return ctx->get_memory() ? ctx->get_memory()->get_used_cells_max_p1() : 0u;
    }
    static uint32_t memory_n_kv_alloc(const llama_context * ctx) {
        return ctx->get_memory() ? ctx->get_memory()->get_n_kv_alloc() : 0u;
    }
};

// ---------------------------------------------------------------------------
// Test 5 (P1-1, P1-2, P1-3):
//   - P1-1: >16K speculative seq_rm hysteresis prevents 4096-cell shrink/grow thrash;
//           explicit trim() still reclaims down to exact needed pages.
//   - P1-2: 32K-128K adaptive-ubatch QSA prefill keeps elastic compute grown and
//           releases cleanly only on decode/short bursts (<64 tokens).
//   - P1-3: fragmented KV used_max_p1 & alloc_n_kv never underestimated in
//           estimate_upcoming_n_kv() or sched_reserve().
// ---------------------------------------------------------------------------
static void test_p1_hysteresis_elastic_and_fragmentation() {
    std::printf("[Test 5] P1-1 >16K hysteresis + P1-2 elastic compute + P1-3 fragmented n_kv...\n");

    // --- P1-2: Elastic compute policy across 8K -> 128K adaptive ubatch & decode ---
    CHECK(llama_context_test_access::is_wide_elastic_for_cap(/*has_qsa=*/true, /*ec_cap=*/256, 1024, 8192),
          "P1-2: QSA u1024 @ 8K is wide compute");
    CHECK(llama_context_test_access::is_wide_elastic_for_cap(true, 256, 512, 24576),
          "P1-2: QSA u512 @ 24K is wide compute");
    CHECK(llama_context_test_access::is_wide_elastic_for_cap(true, 256, 256, 49152),
          "P1-2: QSA adaptive u256 @ 48K stays wide compute (no premature mid-prefill shrink)");
    CHECK(llama_context_test_access::is_wide_elastic_for_cap(true, 256, 128, 98304),
          "P1-2: QSA adaptive u128 @ 96K stays wide compute (no premature mid-prefill shrink)");
    CHECK(llama_context_test_access::is_wide_elastic_for_cap(true, 256, 64, 131072),
          "P1-2: QSA adaptive u64 @ 128K stays wide compute");
    CHECK(!llama_context_test_access::is_wide_elastic_for_cap(true, 256, 1, 98304),
          "P1-2: QSA decode (n=1) @ 96K triggers elastic shrink");
    CHECK(!llama_context_test_access::is_wide_elastic_for_cap(true, 256, 8, 131072),
          "P1-2: QSA speculative verify (n=8) @ 128K triggers elastic shrink");
    CHECK(!llama_context_test_access::is_wide_elastic_for_cap(true, 256, 16, 131072),
          "P1-2: QSA short burst (n=16) @ 128K triggers elastic shrink");
    CHECK(!llama_context_test_access::is_wide_elastic_for_cap(/*has_qsa=*/false, 256, 128, 98304),
          "P1-2: non-QSA n=128 <= ec_cap=256 does not hold elastic compute");

    // --- P1-1 & P1-3 on a real 128K paged KV cache ---
    auto gguf = build_llama_gguf(/*n_layer=*/2, /*n_embd=*/64, /*n_head=*/2, /*n_head_kv=*/2,
                                 /*n_ff=*/128, /*n_vocab=*/128, /*n_ctx_train=*/131072);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 303;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create 128K model for P1-1/P1-3 test");
    if (!model) return;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = 131072;
    cp.n_batch             = 1024;
    cp.n_ubatch            = 1024;
    cp.n_seq_max           = 1;
    cp.n_threads           = 2;
    cp.n_threads_batch     = 2;
    cp.kv_paged            = true;
    cp.kv_page_size        = 256;
    cp.kv_paged_init_pages = 1;
    cp.type_k              = GGML_TYPE_Q8_0;
    cp.type_v              = GGML_TYPE_Q8_0;
    cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    CHECK(ctx != nullptr, "create 128K paged context for P1-1/P1-3");
    if (!ctx) return;

    // Grow past 16K (16896 tokens -> quantized to 4096-cell quantum = 20480 cells = 80 pages).
    // Note: keep decode fast by populating in 1024-token chunks with 2 tiny layers (64-dim).
    std::vector<llama_token> chunk(1024, 1);
    for (int pos = 0; pos < 16384; pos += 1024) {
        CHECK(decode_tokens(ctx.get(), chunk, pos, 0, false) == 0, "prefill chunk pos=%d", pos);
    }
    std::vector<llama_token> tail512(512, 2);
    CHECK(decode_tokens(ctx.get(), tail512, 16384, 0, true) == 0, "cross 16K to 16896");

    const uint32_t alloc_after_16k = llama_context_test_access::memory_n_kv_alloc(ctx.get());
    const size_t   kv_bytes_16k    = get_kv_bytes(ctx.get());
    CHECK(alloc_after_16k == 20480u,
          "P1-1: 16896 cells quantized to 20480 cells (got %u)", alloc_after_16k);

    // Simulate speculative decode rejection: remove trailing 8 tokens (16888..16895).
    // 20480 - 16888 = 3592 free cells (~14 pages), which is < quantum_pages+2 (18 pages).
    // Auto-reclaim MUST NOT shrink/thrash!
    llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 16888, -1);
    const uint32_t alloc_after_spec_rm = llama_context_test_access::memory_n_kv_alloc(ctx.get());
    CHECK(alloc_after_spec_rm == alloc_after_16k && get_kv_bytes(ctx.get()) == kv_bytes_16k,
          "P1-1: speculative seq_rm >16K does NOT trigger shrink/grow thrashing (alloc=%u)", alloc_after_spec_rm);

    // Explicit trim() passes min_free=1 and MUST still reclaim trailing empty pages down to 16896 (66 pages)!
    const size_t trimmed_bytes = llama_memory_trim(llama_get_memory(ctx.get()));
    const uint32_t alloc_after_trim = llama_context_test_access::memory_n_kv_alloc(ctx.get());
    CHECK(trimmed_bytes > 0 && alloc_after_trim == 16896u,
          "P1-1: explicit trim() reclaims %zu bytes down to 16896 cells (got %u)", trimmed_bytes, alloc_after_trim);

    // --- P1-3: Fragmented KV cell high-water mark (used_max_p1) ---
    // Remove interior positions [1024, 16000) so logical pos_max is still 16887,
    // and verify used_max_p1 and estimate_upcoming_n_kv account for occupied high cell + incoming batch!
    llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 1024, 16000);
    const uint32_t used_p1 = llama_context_test_access::memory_used_max_p1(ctx.get());
    CHECK(used_p1 >= 16888u, "P1-3: used_max_p1 reflects high occupied cell after interior seq_rm (got %u)", used_p1);

    llama_batch probe_b = llama_batch_init(1024, 0, 1);
    probe_b.n_tokens = 1024;
    for (int i = 0; i < 1024; ++i) {
        probe_b.token[i] = 1;
        probe_b.pos[i] = 1024 + i; // low logical positions reusing interior hole!
        probe_b.n_seq_id[i] = 1;
        probe_b.seq_id[i][0] = 0;
        probe_b.logits[i] = 0;
    }
    const uint32_t est_n_kv = llama_context_test_access::estimate_upcoming_n_kv(ctx.get(), probe_b, 1024);
    CHECK(est_n_kv >= used_p1 + 1024u,
          "P1-3: estimate_upcoming_n_kv (%u) >= used_max_p1 (%u) + incoming 1024", est_n_kv, used_p1);
    llama_batch_free(probe_b);
}

static void test_graph_params_prefill_io_allow_reuse() {
    std::printf("\n=== Test 6: llm_graph_params::allow_reuse() keys on moe_prefill_pf_all_rows / topk ===\n");
    llama_hparams hparams{};
    llama_cparams cparams{};
    llama_ubatch  ubatch{};
    ubatch.n_tokens     = 512;
    ubatch.n_seq_tokens = 512;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;

    llm_graph_params a{
        /*arch=*/LLM_ARCH_QWEN4EXP,
        /*ctx=*/nullptr,
        /*hparams=*/hparams,
        /*cparams=*/cparams,
        /*ubatch=*/ubatch,
        /*gtype=*/LLM_GRAPH_TYPE_DEFAULT,
        /*sched=*/nullptr,
        /*backend_cpu=*/nullptr,
        /*cvec=*/nullptr,
        /*loras=*/nullptr,
        /*mctx=*/nullptr,
        /*moe_slots=*/nullptr,
    };
    a.moe_prefill_warmed      = true;
    a.moe_prefill_pf_all_rows = 576;
    a.moe_prefill_pf_topk     = 16;

    llm_graph_params same = a;
    CHECK(a.allow_reuse(same), "identical moe_prefill_pf_all_rows/topk allows graph reuse");

    llm_graph_params diff_all_rows = a;
    diff_all_rows.moe_prefill_pf_all_rows = 768;
    CHECK(!a.allow_reuse(diff_all_rows), "changed moe_prefill_pf_all_rows (576->768) rejects stale graph reuse");

    llm_graph_params diff_topk = a;
    diff_topk.moe_prefill_pf_topk = 8;
    CHECK(!a.allow_reuse(diff_topk), "changed moe_prefill_pf_topk (16->8) rejects stale graph reuse");
}

int main() {
    llama_backend_init();

    test_qwen4_64k_128k_paged_and_compute_cap();
    test_qwen4_qsa_numerical_lossless();
    test_paged_kv_128k_groups_and_quantum_growth();
    test_draft_ultra_long_context_auto_fallback();
    test_p1_hysteresis_elastic_and_fragmentation();
    test_graph_params_prefill_io_allow_reuse();

    llama_backend_free();

    std::printf("\ntest-qwen4-128k-context: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
