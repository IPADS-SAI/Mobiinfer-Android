// Host C++ unit tests for 1M context QSA / ubatch scratch bounds & HTP >512K ceilings:
//   1. effective_ubatch_for_n_kv curve across 16K..2M (single-seq Qwen4 wide ubatch,
//      multi-seq Qwen4 monolithic fallback, non-QSA fallback, small base=64 step-down).
//   2. Real 40-layer Qwen4 compute buffer reservation up to 1M (1,048,576) with production
//      indexer dims (idx_dim=128, n_idx_h=8, r=4, top_k=2048): asserts <= 320 MiB dynamic
//      compute scratch and zero graph_max_nodes overflow across 64K/128K/256K/512K/1M + 1M decode.
//   3. Lossless numerical parity of delta-scattered compact sliced QSA+FA (>32M pairs) vs
//      standard monolithic QSA+FA (<=32M pairs) on real llama_decode forward passes.
//   4. Hexagon HTP flash-attn-ops.h & argsort-ops.h solver contracts up to 1M-2M on 4/8 MiB VTCM.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-batch.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model-saver.h"

#if !defined(__ARM_FP16_FORMAT_IEEE) && !defined(__HVX_ARCH__)
typedef uint16_t __fp16;
#endif
#include "flash-attn-ops.h"
#include "argsort-ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);  \
            g_failures++;                                                                        \
        }                                                                                        \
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

static size_t get_compute_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [buft, data] : llama_get_memory_breakdown(ctx)) {
        (void) buft;
        total += data.compute;
    }
    return total;
}

static gguf_context_ptr build_qwen4_gguf(
        uint32_t n_layer,
        uint32_t n_ctx_train,
        uint32_t idx_dim,
        uint32_t n_idx_h,
        uint32_t comp_ratio,
        uint32_t indexer_top_k,
        uint32_t n_embd = 64,
        uint32_t n_head = 2,
        uint32_t n_head_kv = 2) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, ret.get());

    const uint32_t n_vocab     = 64;
    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_ff        = 64;
    const uint32_t s_dim       = n_embd_head / 4;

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
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({s_dim, s_dim, s_dim, s_dim}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, n_idx_h);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, idx_dim);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      indexer_top_k);
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) {
            comp_ratios[il] = comp_ratio;
        }
    }
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));

    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(32));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(2));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(64));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));

    return ret;
}

static gguf_context_ptr build_llama_gguf(uint32_t n_ctx_train) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, ret.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    return ret;
}

static int decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, bool all_logits = false) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos0 + (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (all_logits || i + 1 == toks.size()) ? 1 : 0;
    }
    batch.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

// ---------------------------------------------------------------------------
// Test 1: effective_ubatch_for_n_kv ladders (single-seq Qwen4, multi-seq, non-QSA, base=64)
// ---------------------------------------------------------------------------
static void test_effective_ubatch_1m_ladders() {
    std::printf("[Test 1] effective_ubatch_for_n_kv ladders through 1M-2M...\n");

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();

    // 1a. Qwen4 single-seq (n_seq_max=1) vs multi-seq (n_seq_max=2) vs small base=64
    {
        auto gguf = build_qwen4_gguf(4, 1048576, 64, 4, 4, 2048);
        size_t seed = 11;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
        CHECK(model != nullptr, "init Qwen4 model for ubatch ladder");
        if (!model) return;

        // Single-seq wide ubatch curve (delta-scattered sliced QSA+FA)
        {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 4096; cp.n_batch = 1024; cp.n_ubatch = 1024; cp.n_seq_max = 1;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            CHECK(ctx != nullptr, "init Qwen4 n_seq_max=1 ctx");
            if (ctx) {
                CHECK(ctx->effective_ubatch_for_n_kv(16384u)   == 1024u, "single-seq 16K -> 1024");
                CHECK(ctx->effective_ubatch_for_n_kv(32768u)   == 1024u, "single-seq 32K -> 1024");
                CHECK(ctx->effective_ubatch_for_n_kv(65536u)   == 1024u, "single-seq 64K -> 1024");
                CHECK(ctx->effective_ubatch_for_n_kv(131072u)  == 1024u, "single-seq 128K -> 1024");
                CHECK(ctx->effective_ubatch_for_n_kv(262144u)  == 512u,  "single-seq 256K -> 512");
                CHECK(ctx->effective_ubatch_for_n_kv(524288u)  == 256u,  "single-seq 512K -> 256");
                CHECK(ctx->effective_ubatch_for_n_kv(1048576u) == 128u,  "single-seq 1M -> 128");
                CHECK(ctx->effective_ubatch_for_n_kv(2097152u) == 64u,   "single-seq 2M -> 64");
            }
        }

        // Multi-seq monolithic-mask fallback curve (<= 32M pairs)
        {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 4096; cp.n_batch = 1024; cp.n_ubatch = 1024; cp.n_seq_max = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            CHECK(ctx != nullptr, "init Qwen4 n_seq_max=2 ctx");
            if (ctx) {
                CHECK(ctx->effective_ubatch_for_n_kv(32768u)   == 1024u, "multi-seq 32K -> 1024");
                CHECK(ctx->effective_ubatch_for_n_kv(65536u)   == 512u,  "multi-seq 64K -> 512");
                CHECK(ctx->effective_ubatch_for_n_kv(131072u)  == 256u,  "multi-seq 128K -> 256");
                CHECK(ctx->effective_ubatch_for_n_kv(262144u)  == 128u,  "multi-seq 256K -> 128");
                CHECK(ctx->effective_ubatch_for_n_kv(524288u)  == 64u,   "multi-seq 512K -> 64");
                CHECK(ctx->effective_ubatch_for_n_kv(1048576u) == 32u,   "multi-seq 1M -> 32");
                CHECK(ctx->effective_ubatch_for_n_kv(2097152u) == 16u,   "multi-seq 2M -> 16");
            }
        }

        // Small base=64 on multi-seq must still step down to 32 at 1M
        {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 4096; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            CHECK(ctx != nullptr, "init Qwen4 base=64 ctx");
            if (ctx) {
                CHECK(ctx->effective_ubatch_for_n_kv(524288u)  == 64u, "base=64 multi-seq 512K -> 64");
                CHECK(ctx->effective_ubatch_for_n_kv(1048576u) == 32u, "base=64 multi-seq 1M -> 32");
            }
        }
    }

    // 1b. Non-QSA model (Llama) keeps <= 32M pairs through 1M-2M
    {
        auto gguf = build_llama_gguf(1048576);
        size_t seed = 23;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
        CHECK(model != nullptr, "init Llama model for ubatch ladder");
        if (model) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 4096; cp.n_batch = 1024; cp.n_ubatch = 1024; cp.n_seq_max = 1;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            CHECK(ctx != nullptr, "init Llama ctx");
            if (ctx) {
                CHECK(ctx->effective_ubatch_for_n_kv(65536u)   == 1024u, "non-QSA 64K -> 1024");
                CHECK(ctx->effective_ubatch_for_n_kv(131072u)  == 256u,  "non-QSA 128K -> 256");
                CHECK(ctx->effective_ubatch_for_n_kv(262144u)  == 128u,  "non-QSA 256K -> 128");
                CHECK(ctx->effective_ubatch_for_n_kv(524288u)  == 64u,   "non-QSA 512K -> 64");
                CHECK(ctx->effective_ubatch_for_n_kv(1048576u) == 32u,   "non-QSA 1M -> 32");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: Real 40-layer Qwen4 compute scratch reservation up to 1,048,576 (1M)
//         with production indexer dims (idx_dim=128, n_idx_h=8, r=4, top_k=2048)
// ---------------------------------------------------------------------------
static void test_qwen4_40l_1m_compute_scratch_bounds() {
    std::printf("[Test 2] 40-layer Qwen4 real-indexer-dim compute scratch bounds 64K..1M...\n");

    auto gguf = build_qwen4_gguf(
        /*n_layer=*/40, /*n_ctx_train=*/1048576,
        /*idx_dim=*/128, /*n_idx_h=*/8, /*comp_ratio=*/4, /*indexer_top_k=*/2048);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 37;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "init 40L Qwen4 1M model");
    if (!model) return;

    struct tier_cfg {
        uint32_t n_ctx;
        uint32_t n_ubatch;
        uint32_t n_seq_max;
        double   max_mib;
        const char * label;
    };
    const tier_cfg tiers[] = {
        {   65536u, 1024u, 1u, 320.0, "40L 64K  @ u1024 (compact sliced QSA+FA)" },
        {  131072u, 1024u, 1u, 320.0, "40L 128K @ u1024 (compact sliced QSA+FA)" },
        {  262144u, 1024u, 1u, 320.0, "40L 256K @ u512  (compact sliced QSA+FA)" },
        {  524288u, 1024u, 1u, 320.0, "40L 512K @ u256  (compact sliced QSA+FA)" },
        { 1048576u, 1024u, 1u, 320.0, "40L 1M   @ u128  (compact sliced QSA+FA)" },
        { 1048576u,    1u, 1u, 260.0, "40L 1M   @ u1    (decode chunked K-pool)" },
        { 1048576u,   32u, 1u, 320.0, "40L 1M   @ u32   (tail chunked K-pool + sliced QSA)" },
    };

    for (const auto & tc : tiers) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = tc.n_ctx;
        cp.n_batch         = std::max<uint32_t>(tc.n_ubatch, 32u);
        cp.n_ubatch        = tc.n_ubatch;
        cp.n_seq_max       = tc.n_seq_max;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = GGML_TYPE_Q8_0;
        cp.type_v          = GGML_TYPE_Q8_0;
        cp.kv_paged        = false;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx != nullptr, "%s: llama_init_from_model succeeded", tc.label);
        if (!ctx) continue;

        const double cmp_mib = (double) get_compute_bytes(ctx.get()) / (1024.0 * 1024.0);
        const uint32_t eff_u = ctx->effective_ubatch_for_n_kv(tc.n_ctx);
        std::printf("  %-52s eff_u=%4u  compute=%.2f MiB (limit %.0f MiB)\n",
                    tc.label, eff_u, cmp_mib, tc.max_mib);
        CHECK(cmp_mib > 0.0 && cmp_mib <= tc.max_mib,
              "%s: compute scratch %.2f MiB exceeds %.0f MiB cap", tc.label, cmp_mib, tc.max_mib);
    }
}

// n_kv is computed from the padded live history. Decode a short nonzero prefix
// and fill the remaining attention and indexer slots with zero KV rows.
static llama_kv_cache * seed_qsa_prefix(llama_context * ctx, uint32_t past) {
    auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(ctx->get_memory());
    if (!mem || !mem->get_mem_attn() || !mem->get_mem_idx()) {
        return nullptr;
    }
    llama_memory_clear(ctx->get_memory(), true);
    constexpr uint32_t warmup = 64;
    if (past <= warmup || decode_tokens(ctx, std::vector<llama_token>(warmup, 13), 0) != 0) {
        return nullptr;
    }
    llama_synchronize(ctx);
    const uint32_t count = past - warmup;
    llama_batch_allocr balloc(/*n_pos_per_embd=*/ 4);
    auto prefix = balloc.ubatch_reserve(count, 1);
    for (uint32_t i = 0; i < count; ++i) {
        prefix.n_seq_id[i] = 1;
        prefix.seq_id[i] = prefix.seq_id_unq;
        prefix.pos[i] = prefix.pos[i + count] = prefix.pos[i + 2 * count] = (llama_pos) (i + warmup);
    }
    auto * attn = mem->get_mem_attn();
    const auto slots = attn->find_slot(prefix, /*cont=*/ true);
    if (slots.empty()) {
        return nullptr;
    }
    attn->apply_ubatch(slots, prefix);
    mem->get_mem_idx()->apply_ubatch(slots, prefix);
    return attn;
}

static void compare_logits(const char * label, const float * a, const float * b, uint32_t n_vocab, float tol);

// ---------------------------------------------------------------------------
// Test 3: Lossless numerical parity — compact sliced QSA+FA (>32M pairs) vs
//         monolithic QSA+FA (<=32M pairs) on real llama_decode forward pass
// ---------------------------------------------------------------------------
static void test_qsa_compact_vs_monolithic_parity() {
    std::printf("[Test 3] Compact delta-scattered sliced QSA+FA vs monolithic numerical parity...\n");

    // 544 queries cross the compact-mask threshold. At ubatch=256 none do.
    constexpr uint32_t past = 64512;
    static_assert(past * 544 > 32 * 1024 * 1024);
    const uint32_t n_vocab = 64;
    auto gguf = build_qwen4_gguf(
        /*n_layer=*/16, /*n_ctx_train=*/65536, // Flash KV requires at least four full-attention layers.
        /*idx_dim=*/32, /*n_idx_h=*/2, /*comp_ratio=*/4, /*indexer_top_k=*/16);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 101;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "init Qwen4 parity model");
    if (!model) return;

    struct graph_probe {
        bool sliced_pick = false;
        bool full_top_k  = false;
    } probe;
    auto make_ctx = [&](uint32_t ubatch) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 65536;
        cp.n_batch         = 1024;
        cp.n_ubatch        = ubatch;
        cp.n_seq_max       = 1;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.kv_paged        = false;
        if (ubatch == 1024) {
            cp.cb_eval_user_data = &probe;
            cp.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
                if (ask && t) {
                    auto & seen = *static_cast<graph_probe *>(data);
                    seen.full_top_k |= std::strncmp(t->name, "indexer_top_k-", 14) == 0;
                    if (t->op == GGML_OP_GET_ROWS && t->src[1]) {
                        const auto * pick = t->src[1];
                        seen.sliced_pick |= pick->view_src && pick->ne[1] < pick->view_src->ne[1] &&
                            std::strcmp(pick->view_src->name, "qsa_block_pick_idx") == 0;
                    }
                }
                return false;
            };
        }
        return llama_context_ptr(llama_init_from_model(model.get(), cp));
    };

    std::vector<llama_token> prompt(544);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) ((i * 17 + 3) % n_vocab);
    }

    auto ctx_compact = make_ctx(1024);
    auto ctx_mono    = make_ctx(256);
    CHECK(ctx_compact != nullptr && ctx_mono != nullptr, "init compact & monolithic contexts");
    if (!ctx_compact || !ctx_mono) return;

    const bool seeded = seed_qsa_prefix(ctx_compact.get(), past) && seed_qsa_prefix(ctx_mono.get(), past);
    CHECK(seeded, "seed compact and monolithic QSA prefixes");
    if (!seeded) return;

    probe = {};
    CHECK(decode_tokens(ctx_compact.get(), prompt, past) == 0, "compact sliced QSA+FA decode (544 tok @ 64K)");
    CHECK(probe.sliced_pick && !probe.full_top_k, "resident compact QSA keeps per-slice block picks");
    CHECK(decode_tokens(ctx_mono.get(), prompt, past) == 0, "monolithic QSA+FA decode (544 tok @ 64K)");

    const float * lc = llama_get_logits(ctx_compact.get());
    const float * lm = llama_get_logits(ctx_mono.get());
    compare_logits("Compact sliced vs monolithic QSA+FA (544 tok @ 64K)", lc, lm, n_vocab, 1e-4f);

#if !defined(_WIN32)
    // Reuse the same context and shape across the resident -> Flash KV transition.
    auto * attn = seed_qsa_prefix(ctx_compact.get(), past);
    CHECK(attn, "reseed compact QSA prefix");
    if (!attn) return;
    const size_t saved = llama_context_kv_flash_offload(ctx_compact.get(), /*idle_full_evict=*/ false);
    CHECK(saved > 0 && attn->is_flash_streaming(), "enable Flash KV for compact QSA");
    if (!attn->is_flash_streaming()) return;

    probe = {};
    const auto before = attn->flash_streaming_stats();
    const uint32_t cap = attn->flash_streaming_staging_cap_tokens();
    const int rc = decode_tokens(ctx_compact.get(), prompt, past);
    CHECK(rc == 0, "Flash KV compact QSA decode");
    if (rc != 0) return;
    const auto after = attn->flash_streaming_stats();
    CHECK(probe.sliced_pick && probe.full_top_k, "Flash KV requires full indexer_top_k across slices");
    CHECK(after.qsa_gather_calls > before.qsa_gather_calls, "compact QSA gathers sparse history");
    CHECK(after.prefetch_bytes == before.prefetch_bytes, "compact QSA avoids dense prefetch");
    CHECK(cap < past && attn->flash_streaming_staging_cap_tokens() == cap, "compact QSA keeps staging bounded");
    std::printf("  Flash KV sparse calls=%llu dense bytes=%llu staging=%u -> %u tokens\n",
                (unsigned long long) (after.qsa_gather_calls - before.qsa_gather_calls),
                (unsigned long long) (after.prefetch_bytes - before.prefetch_bytes),
                cap, attn->flash_streaming_staging_cap_tokens());
    compare_logits("Flash KV compact vs monolithic QSA+FA (544 tok @ 64K)",
                   llama_get_logits(ctx_compact.get()), lm, n_vocab, 1e-4f);
#endif
}

// ---------------------------------------------------------------------------
// Test 4: Hexagon HTP FlashAttention & Tiled TOP_K solver contracts up to 1M-2M
// ---------------------------------------------------------------------------
static void test_htp_1m_solver_contracts() {
    std::printf("[Test 4] Hexagon HTP FA_MAX_KV_BLOCKS & Tiled TOP_K VTCM solver contracts...\n");

    // 4a. FA_MAX_KV_BLOCKS covers 1M on HVX (Bc=64) and >=2M on HMX (Bc=128)
    static_assert(FA_MAX_KV_BLOCKS >= 16384, "FA_MAX_KV_BLOCKS must cover 1M at Bc=64");
    static_assert(FA_MAX_KV_BLOCKS <= 65535, "FA_MAX_KV_BLOCKS must fit in uint16_t n_kv_blocks");
    CHECK((1048576u + 63u) / 64u <= FA_MAX_KV_BLOCKS, "HVX Bc=64 covers exact 1M");
    CHECK((2097152u + 127u) / 128u <= FA_MAX_KV_BLOCKS, "HMX Bc=128 covers 2M");

    // HMX FA chunk solver at 1M on 4 MiB and 8 MiB VTCM
    for (size_t vtcm : { (size_t) 4u * 1024u * 1024u, (size_t) 8u * 1024u * 1024u }) {
        for (size_t qo_len : { (size_t) 1u, (size_t) 7u, (size_t) 32u, (size_t) 128u }) {
            size_t Br = 0, Bc = 0;
            const int rc = hmx_fa_find_chunk_size(
                &Br, &Bc, /*G=*/8, /*DK=*/256, /*DV=*/256,
                qo_len, /*kv_len=*/1048576u, vtcm, /*n_hvx=*/8,
                /*is_q_fp32=*/true, /*has_mask=*/true, /*has_sinks=*/false, /*n_heads=*/16, /*q_split=*/1);
            CHECK(rc == 0 && Br > 0 && Bc >= 64,
                  "hmx_fa_find_chunk_size 1M vtcm=%zuM qo=%zu succeeded (rc=%d Br=%zu Bc=%zu)",
                  vtcm >> 20, qo_len, rc, Br, Bc);
            if (rc == 0) {
                const uint32_t n_kv_blocks = (uint32_t) ((1048576u + Bc - 1u) / Bc);
                const size_t used = hmx_fa_compute_vtcm_usage(8, 256, 256, Br, Bc, 8, n_kv_blocks >= 3, true, true, false, 16);
                CHECK(n_kv_blocks <= FA_MAX_KV_BLOCKS,
                      "1M HMX FA n_kv_blocks=%u <= FA_MAX_KV_BLOCKS=%u", n_kv_blocks, (uint32_t) FA_MAX_KV_BLOCKS);
                CHECK(used <= vtcm, "1M HMX FA VTCM used=%zu <= budget=%zu", used, vtcm);
            }
        }
    }

    // 4a-vit. Unmasked Vision ViT HMX FA solver contracts (d_head=72 -> DK_pad=DV_pad=96, has_mask=false)
    {
        const size_t used_mask   = hmx_fa_compute_vtcm_usage(1, 96, 96, 448, 832, 8, true, true, /*has_mask=*/true,  false, 16);
        const size_t used_nomask = hmx_fa_compute_vtcm_usage(1, 96, 96, 448, 832, 8, true, true, /*has_mask=*/false, false, 16);
        CHECK(used_nomask < used_mask,
              "ViT has_mask=false saves VTCM (%zu < %zu)", used_nomask, used_mask);

        const struct { uint32_t seq; size_t vtcm; size_t n_hvx; size_t min_br; size_t min_bc; } vit_cases[] = {
            { 1024u, 4u << 20, 6u, 256u,  320u }, // 512x512 on 4 MiB VTCM (v73/v75/v79)
            { 1200u, 8u << 20, 8u, 512u,  384u }, // 640x480 on 8 MiB VTCM
            { 3072u, 8u << 20, 8u, 512u,  768u }, // 1024x768 on 8 MiB VTCM
            { 3888u, 8u << 20, 8u, 512u, 1024u }, // 1280x960 on 8 MiB VTCM (8 HVX)
            { 3888u, 8u << 20, 6u, 512u, 1024u }, // 1280x960 on 8 MiB VTCM (6 HVX)
        };
        for (const auto & vc : vit_cases) {
            size_t Br = 0, Bc = 0;
            const int rc = hmx_fa_find_chunk_size(
                &Br, &Bc, /*G=*/1, /*DK=*/96, /*DV=*/96,
                vc.seq, vc.seq, vc.vtcm, vc.n_hvx,
                /*is_q_fp32=*/true, /*has_mask=*/false, /*has_sinks=*/false, /*n_heads=*/16, /*q_split=*/1);
            CHECK(rc == 0 && Br >= vc.min_br && Bc >= vc.min_bc,
                  "ViT FA seq=%u vtcm=%zuM nhvx=%zu rc=%d Br=%zu(>=%zu) Bc=%zu(>=%zu)",
                  vc.seq, vc.vtcm >> 20, vc.n_hvx, rc, Br, vc.min_br, Bc, vc.min_bc);
            if (rc == 0) {
                const uint32_t n_kv_blocks = (uint32_t) ((vc.seq + Bc - 1u) / Bc);
                const size_t used = hmx_fa_compute_vtcm_usage(1, 96, 96, Br, Bc, vc.n_hvx, n_kv_blocks >= 3, true, false, false, 16);
                CHECK(used <= vc.vtcm, "ViT FA seq=%u VTCM used=%zu <= %zu", vc.seq, used, vc.vtcm);
            }
        }
    }

    // 4b. Tiled TOP_K layout solver across 256K..2M, single-row & multi-row, 4 MiB & 8 MiB VTCM
    struct sort_case {
        uint32_t ne00;
        uint32_t rows;
        uint32_t k;
        uint32_t n_hvx_max;
        size_t   vtcm;
        uint32_t expect_tiled;
        uint32_t min_hvx;
    };
    const sort_case cases[] = {
        { 1048576u, 1u, 2051u, 8u, 8u << 20, 1u, 8u }, // 1M decode v81/v85 8 MiB -> 8 HVX
        { 1048576u, 8u, 2051u, 8u, 8u << 20, 1u, 8u }, // 1M prefill v81/v85 8 MiB -> 8 HVX
        { 1048593u, 1u, 2051u, 8u, 8u << 20, 1u, 8u }, // 1M+17 unaligned decode -> 8 HVX
        { 1048593u, 8u, 2051u, 8u, 8u << 20, 1u, 8u }, // 1M+17 unaligned prefill -> 8 HVX
        { 1048576u, 1u, 2051u, 4u, 4u << 20, 1u, 4u }, // 1M decode v73 4 MiB -> 4 HVX
        { 1048576u, 8u, 2051u, 4u, 4u << 20, 1u, 4u }, // 1M prefill v73 4 MiB -> 4 HVX
        { 1048576u, 8u, 2051u, 6u, 4u << 20, 1u, 6u }, // 1M prefill v75 4 MiB -> 6 HVX
        { 1048576u, 8u, 2051u, 8u, 4u << 20, 1u, 6u }, // 1M prefill v79 4 MiB -> >=6 HVX
        {  524288u, 1u, 2051u, 4u, 4u << 20, 1u, 4u }, // 512K decode 4 MiB -> 4 HVX
        {  524288u, 8u, 2051u, 8u, 8u << 20, 1u, 8u }, // 512K prefill 8 MiB -> 8 HVX (vs old 2 HVX)
        { 2097152u, 8u, 2051u, 8u, 8u << 20, 1u, 8u }, // 2M prefill 8 MiB -> 8 HVX
        { 1048576u, 1u,   16u, 8u, 8u << 20, 1u, 8u }, // 1M small-k decode -> 8 HVX
    };
    for (const auto & sc : cases) {
        struct htp_sort_vtcm_layout L;
        const bool ok = htp_sort_solve_layout(&L, sc.ne00, sc.rows, sc.k, sc.n_hvx_max, sc.vtcm, /*is_top_k=*/true);
        CHECK(ok, "htp_sort_solve_layout ne00=%u rows=%u k=%u vtcm=%zuM succeeded",
              sc.ne00, sc.rows, sc.k, sc.vtcm >> 20);
        if (ok) {
            CHECK(L.tiled_mode == sc.expect_tiled,
                  "ne00=%u rows=%u expect tiled=%u got %u", sc.ne00, sc.rows, sc.expect_tiled, L.tiled_mode);
            CHECK(L.total_bytes <= sc.vtcm,
                  "ne00=%u rows=%u total_bytes=%zu <= vtcm=%zu", sc.ne00, sc.rows, L.total_bytes, sc.vtcm);
            CHECK(L.n_hvx >= sc.min_hvx,
                  "ne00=%u rows=%u n_hvx=%u >= min=%u", sc.ne00, sc.rows, L.n_hvx, sc.min_hvx);
        }
    }

    // Pathological huge k that cannot fit even tiled must cleanly reject (safe CPU fallback)
    {
        struct htp_sort_vtcm_layout L;
        const bool ok = htp_sort_solve_layout(&L, 1048576u, 1u, 500000u, 8u, 4u << 20, /*is_top_k=*/true);
        CHECK(!ok, "pathological ne00=1M k=500K on 4 MiB VTCM cleanly returns false");
    }

    // ARGSORT must NEVER enter tiled_mode and cleanly rejects when exceeding VTCM
    {
        struct htp_sort_vtcm_layout L;
        const bool ok_8m = htp_sort_solve_layout(&L, 1048576u + 32u, 1u, 1048576u + 32u, 8u, 8u << 20, /*is_top_k=*/false);
        CHECK(!ok_8m, "ARGSORT 1M+32 on 8 MiB VTCM cleanly rejects for CPU fallback");
        const bool ok_4m = htp_sort_solve_layout(&L, 1048576u, 1u, 1048576u, 8u, 4u << 20, /*is_top_k=*/false);
        CHECK(!ok_4m, "ARGSORT 1M on 4 MiB VTCM cleanly rejects for CPU fallback");
    }
}

// ---------------------------------------------------------------------------
// Test 5: 100%-Lossless Block-Level QSA TOP_K parity vs Token-Level QSA TOP_K
//         across non-compact prefill, all t_rem in {0,1,2,3} decode, compact
//         sliced QSA+FA with resident zero_mask_row, and seq_rm holes.
// ---------------------------------------------------------------------------
static void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val != nullptr) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static void compare_logits(
        const char * label,
        const float * a,
        const float * b,
        uint32_t n_vocab,
        float tol) {
    CHECK(a != nullptr && b != nullptr, "%s: logits non-null", label);
    if (!a || !b) return;
    float max_diff = 0.0f;
    uint32_t arg_a = 0, arg_b = 0;
    for (uint32_t v = 0; v < n_vocab; ++v) {
        CHECK(std::isfinite(a[v]) && std::isfinite(b[v]), "%s: logits finite at v=%u", label, v);
        const float d = std::fabs(a[v] - b[v]);
        if (d > max_diff) max_diff = d;
        if (a[v] > a[arg_a]) arg_a = v;
        if (b[v] > b[arg_b]) arg_b = v;
    }
    std::printf("  %-58s max_diff=%.3e argmax=%u/%u\n", label, max_diff, arg_a, arg_b);
    CHECK(max_diff <= tol, "%s: max_diff=%.3e exceeds %.1e", label, max_diff, tol);
    CHECK(arg_a == arg_b, "%s: argmax mismatch (%u vs %u)", label, arg_a, arg_b);
}

static void test_qsa_block_topk_lossless_parity() {
    std::printf("[Test 5] Block-level QSA TOP_K vs token-level QSA lossless parity...\n");

    const uint32_t n_vocab = 64;
    // r=4, indexer_top_k=16 -> width=19, k_blk = ceil(19/4) + 1 = 6 -> needs >= 24 past tokens.
    auto gguf = build_qwen4_gguf(
        /*n_layer=*/4, /*n_ctx_train=*/65536,
        /*idx_dim=*/32, /*n_idx_h=*/2, /*comp_ratio=*/4, /*indexer_top_k=*/16);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 2026;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "init Qwen4 block-topk parity model");
    if (!model) return;

    auto make_ctx = [&](uint32_t n_ctx, uint32_t ubatch, bool * saw_block_topk = nullptr) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = 1024;
        cp.n_ubatch        = ubatch;
        cp.n_seq_max       = 1;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.kv_paged        = false;
        if (saw_block_topk != nullptr) {
            cp.cb_eval = [](struct ggml_tensor * t, bool ask, void * ud) -> bool {
                if (ask && t != nullptr && ud != nullptr) {
                    auto check_name = [](const struct ggml_tensor * x) -> bool {
                        if (!x) return false;
                        if (std::strcmp(x->name, "qsa_block_pick_idx") == 0) return true;
                        if (x->view_src && std::strcmp(x->view_src->name, "qsa_block_pick_idx") == 0) return true;
                        return false;
                    };
                    if (check_name(t) || check_name(t->src[0]) || check_name(t->src[1])) {
                        *static_cast<bool *>(ud) = true;
                    }
                }
                return false;
            };
            cp.cb_eval_user_data = saw_block_topk;
        }
        return llama_context_ptr(llama_init_from_model(model.get(), cp));
    };

    // 5a. Non-compact prefill + decode across all t_rem in {0, 1, 2, 3} + seq_rm past & tail holes.
    //     Note: build_qwen4_gguf sets 4-section M-RoPE (n_pos_per_embd == 4, ubatch.is_pos_2d() == true),
    //     so we explicitly assert that block_topk ACTUALLY FIRES on pure-text M-RoPE (qsa_block_pick_idx seen)!
    {
        auto make_seq = [&](size_t n, size_t off) {
            std::vector<llama_token> v(n);
            for (size_t i = 0; i < n; ++i) {
                v[i] = (llama_token) (((i + off) * 29 + 7) % n_vocab);
            }
            return v;
        };

        auto run_noncompact = [&](const char * mode_val, std::vector<std::vector<float>> & snaps,
                                  std::vector<bool> & fired_flags) {
            set_env_var("LLAMA_QSA_BLOCK_TOPK", mode_val);
            bool saw_btk = false;
            auto ctx = make_ctx(4096, 256, &saw_btk);
            CHECK(ctx != nullptr, "init non-compact ctx (mode=%s)", mode_val);
            if (!ctx) return;

            // Warmup 64 tokens (pos 0..63 -> 16 complete blocks >= k_blk=6)
            CHECK(decode_tokens(ctx.get(), make_seq(64, 0), 0) == 0, "5a warmup 64 (mode=%s)", mode_val);
            // Prefill 97 tokens (pos 64..160 -> exercises block_topk non-compact prefill & unaligned end)
            saw_btk = false;
            CHECK(decode_tokens(ctx.get(), make_seq(97, 64), 64) == 0, "5a prefill 97 (mode=%s)", mode_val);
            fired_flags.push_back(saw_btk);
            const float * lp = llama_get_logits(ctx.get());
            snaps.emplace_back(lp, lp + n_vocab);

            // Decode 4 consecutive tokens covering all t_rem = (pos+1)%4 in {2, 3, 0, 1}
            for (int step = 0; step < 4; ++step) {
                const int pos = 161 + step;
                saw_btk = false;
                CHECK(decode_tokens(ctx.get(), { (llama_token) ((pos * 13 + 5) % n_vocab) }, pos) == 0,
                      "5a decode pos=%d (mode=%s)", pos, mode_val);
                fired_flags.push_back(saw_btk);
                const float * ld = llama_get_logits(ctx.get());
                snaps.emplace_back(ld, ld + n_vocab);
            }

            // Create a mid-block past hole (remove pos 21 -> block 5 becomes incomplete, filled=3<4)
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 21, 22);
            saw_btk = false;
            CHECK(decode_tokens(ctx.get(), { (llama_token) 19 }, 165) == 0, "5a decode after past hole (mode=%s)", mode_val);
            fired_flags.push_back(saw_btk);
            const float * lh1 = llama_get_logits(ctx.get());
            snaps.emplace_back(lh1, lh1 + n_vocab);

            // Create a hole inside the active tail block (pos 164 removed, decode pos 166 -> t_rem=3 with slot 0 missing)
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 164, 165);
            saw_btk = false;
            CHECK(decode_tokens(ctx.get(), { (llama_token) 23 }, 166) == 0, "5a decode after tail hole (mode=%s)", mode_val);
            fired_flags.push_back(saw_btk);
            const float * lh2 = llama_get_logits(ctx.get());
            snaps.emplace_back(lh2, lh2 + n_vocab);
        };

        std::vector<std::vector<float>> snaps_tok, snaps_blk;
        std::vector<bool> fired_tok, fired_blk;
        run_noncompact("0", snaps_tok, fired_tok);
        run_noncompact("1", snaps_blk, fired_blk);
        CHECK(snaps_tok.size() == 7 && snaps_blk.size() == 7, "5a snapshot count");
        CHECK(fired_tok.size() == 7 && fired_blk.size() == 7, "5a fired_flags count");
        const char * labels[7] = {
            "5a non-compact prefill (97 tok @ pos 64..160)",
            "5a decode pos=161 (t_rem=2)",
            "5a decode pos=162 (t_rem=3)",
            "5a decode pos=163 (t_rem=0)",
            "5a decode pos=164 (t_rem=1)",
            "5a decode after past mid-block seq_rm hole",
            "5a decode after tail-block seq_rm hole (fallback)",
        };
        const bool expect_blk_fire[7] = { true, true, true, true, true, true, false };
        for (size_t i = 0; i < snaps_tok.size() && i < snaps_blk.size(); ++i) {
            CHECK(!fired_tok[i], "%s: mode=0 must NOT fire block_topk", labels[i]);
            CHECK(fired_blk[i] == expect_blk_fire[i],
                  "%s: mode=1 M-RoPE n_pos=4 expected block_topk=%d, got %d",
                  labels[i], (int) expect_blk_fire[i], (int) fired_blk[i]);
            compare_logits(labels[i], snaps_blk[i].data(), snaps_tok[i].data(), n_vocab, 1e-4f);
        }
    }

    // 5b. Compact sliced QSA+FA (>32M pairs, p_min >= k_blk*r -> block_topk + zero_mask_row)
    {
        constexpr uint32_t past = 64512;
        std::vector<llama_token> chunk(544);
        for (size_t i = 0; i < chunk.size(); ++i) {
            chunk[i] = (llama_token) (((i + past) * 31 + 11) % n_vocab);
        }

        auto run_compact = [&](const char * mode_val, std::vector<float> & out_logits, bool & fired) {
            set_env_var("LLAMA_QSA_BLOCK_TOPK", mode_val);
            bool saw_btk = false;
            auto ctx = make_ctx(65536, 1024, &saw_btk);
            CHECK(ctx != nullptr, "init compact 64K ctx (mode=%s)", mode_val);
            if (!ctx) return;
            auto * attn = seed_qsa_prefix(ctx.get(), past);
            CHECK(attn, "5b seed compact QSA prefix (mode=%s)", mode_val);
            if (!attn) return;
            saw_btk = false;
            CHECK(decode_tokens(ctx.get(), chunk, past) == 0, "5b compact chunk 544 (mode=%s)", mode_val);
            fired = saw_btk;
            const float * l = llama_get_logits(ctx.get());
            if (l) {
                out_logits.assign(l, l + n_vocab);
            }
        };

        std::vector<float> lc_tok, lc_blk;
        bool fired_tok = false, fired_blk = false;
        run_compact("0", lc_tok, fired_tok);
        run_compact("1", lc_blk, fired_blk);
        CHECK(!fired_tok, "5b mode=0 must NOT fire block_topk");
        CHECK(fired_blk,  "5b mode=1 M-RoPE n_pos=4 compact sliced MUST fire block_topk");
        CHECK(lc_tok.size() == n_vocab && lc_blk.size() == n_vocab, "5b compact logits size");
        if (lc_tok.size() == n_vocab && lc_blk.size() == n_vocab) {
            compare_logits("5b compact sliced QSA+FA + zero_mask_row (544 @ 64K)",
                           lc_blk.data(), lc_tok.data(), n_vocab, 1e-4f);
        }
    }

    // 5c. True 2D M-RoPE image batch (divergent y/x coordinates + duplicate t) AND subsequent
    //     text decode with 2D image in KV history MUST safely fall back (block_topk=false)
    //     and stay bit-identical to LLAMA_QSA_BLOCK_TOPK=0.
    {
        const int n_embd = 64;
        std::vector<llama_token> warmup(64);
        for (size_t i = 0; i < warmup.size(); ++i) {
            warmup[i] = (llama_token) ((i * 23 + 3) % n_vocab);
        }
        // 4 image patches (2x2 grid) all at temporal t=64 with divergent (y, x) coordinates:
        //   patch 0: (t=64, y=64, x=64), patch 1: (64, 64, 65), patch 2: (64, 65, 64), patch 3: (64, 65, 65)
        const int32_t n_img = 4;
        std::vector<float> img_embd((size_t) n_img * n_embd);
        for (size_t i = 0; i < img_embd.size(); ++i) {
            img_embd[i] = 0.05f * std::sin((float) (i + 1) * 0.37f);
        }
        // 4 M-RoPE sections of length n_img: [t..., y..., x..., extra...]
        std::vector<llama_pos> img_pos(4 * n_img, 0);
        for (int p = 0; p < n_img; ++p) {
            img_pos[0 * n_img + p] = 64;
            img_pos[1 * n_img + p] = 64 + (p / 2);
            img_pos[2 * n_img + p] = 64 + (p % 2);
            img_pos[3 * n_img + p] = 0;
        }
        std::vector<int32_t> img_n_seq(n_img, 1);
        llama_seq_id seq0 = 0;
        std::vector<llama_seq_id *> img_seq_ptr(n_img, &seq0);
        std::vector<int8_t> img_logits(n_img, 0);
        img_logits[n_img - 1] = 1;

        llama_batch img_batch{};
        img_batch.n_tokens = n_img;
        img_batch.token    = nullptr;
        img_batch.embd     = img_embd.data();
        img_batch.pos      = img_pos.data();
        img_batch.n_seq_id = img_n_seq.data();
        img_batch.seq_id   = img_seq_ptr.data();
        img_batch.logits   = img_logits.data();

        auto run_2d_scenario = [&](const char * mode_val,
                                   std::vector<float> & logits_img,
                                   std::vector<float> & logits_post_text,
                                   bool & fired_img,
                                   bool & fired_post_text) {
            set_env_var("LLAMA_QSA_BLOCK_TOPK", mode_val);
            bool saw_btk = false;
            auto ctx = make_ctx(4096, 256, &saw_btk);
            CHECK(ctx != nullptr, "5c init ctx (mode=%s)", mode_val);
            if (!ctx) return;

            CHECK(decode_tokens(ctx.get(), warmup, 0) == 0, "5c warmup 64 (mode=%s)", mode_val);

            saw_btk = false;
            CHECK(llama_decode(ctx.get(), img_batch) == 0, "5c 2D image decode (mode=%s)", mode_val);
            fired_img = saw_btk;
            const float * l1 = llama_get_logits(ctx.get());
            if (l1) logits_img.assign(l1, l1 + n_vocab);

            // Subsequent pure-text decode at pos=66 (after 2x2 image occupying t=64 in KV history)
            saw_btk = false;
            CHECK(decode_tokens(ctx.get(), { (llama_token) 17 }, 66) == 0, "5c post-image text decode (mode=%s)", mode_val);
            fired_post_text = saw_btk;
            const float * l2 = llama_get_logits(ctx.get());
            if (l2) logits_post_text.assign(l2, l2 + n_vocab);
        };

        std::vector<float> l_img_0, l_img_1, l_txt_0, l_txt_1;
        bool f_img_0 = false, f_img_1 = false, f_txt_0 = false, f_txt_1 = false;
        run_2d_scenario("0", l_img_0, l_txt_0, f_img_0, f_txt_0);
        run_2d_scenario("1", l_img_1, l_txt_1, f_img_1, f_txt_1);

        CHECK(!f_img_0 && !f_img_1, "5c true 2D image batch must safely disable block_topk");
        CHECK(!f_txt_0 && !f_txt_1, "5c text decode with 2D multi-patch image in KV history must safely disable block_topk");
        compare_logits("5c true 2D M-RoPE image batch fallback", l_img_1.data(), l_img_0.data(), n_vocab, 0.0f);
        compare_logits("5c post-2D-image text decode fallback",  l_txt_1.data(), l_txt_0.data(), n_vocab, 0.0f);

        // 5d. Single-patch 1x1 2D token with divergent x != t (no duplicate t, but p1_x != p1):
        //     must also safely fall back on the 2D batch itself, and then safely RE-ENABLE on
        //     later pure-text decode (p0=64 < p1=65 so 2D rule p0==p1 never triggers!).
        std::vector<llama_pos> p1x1_pos = { 64, 64, 65, 0 }; // t=64, y=64, x=65 (divergent x!)
        int32_t p1x1_n_seq = 1;
        llama_seq_id * p1x1_seq_ptr = &seq0;
        int8_t p1x1_logit = 1;
        llama_batch p1x1_batch{};
        p1x1_batch.n_tokens = 1;
        p1x1_batch.token    = nullptr;
        p1x1_batch.embd     = img_embd.data();
        p1x1_batch.pos      = p1x1_pos.data();
        p1x1_batch.n_seq_id = &p1x1_n_seq;
        p1x1_batch.seq_id   = &p1x1_seq_ptr;
        p1x1_batch.logits   = &p1x1_logit;

        auto run_1x1 = [&](const char * mode_val,
                           std::vector<float> & l_div,
                           std::vector<float> & l_after,
                           bool & f_div,
                           bool & f_after) {
            set_env_var("LLAMA_QSA_BLOCK_TOPK", mode_val);
            bool saw_btk = false;
            auto ctx = make_ctx(4096, 256, &saw_btk);
            CHECK(ctx != nullptr, "5d init ctx (mode=%s)", mode_val);
            if (!ctx) return;
            CHECK(decode_tokens(ctx.get(), warmup, 0) == 0, "5d warmup 64 (mode=%s)", mode_val);
            saw_btk = false;
            CHECK(llama_decode(ctx.get(), p1x1_batch) == 0, "5d 1x1 divergent-x decode (mode=%s)", mode_val);
            f_div = saw_btk;
            const float * ld = llama_get_logits(ctx.get());
            if (ld) l_div.assign(ld, ld + n_vocab);

            saw_btk = false;
            CHECK(decode_tokens(ctx.get(), { (llama_token) 29 }, 65) == 0, "5d subsequent text pos=65 (mode=%s)", mode_val);
            f_after = saw_btk;
            const float * la = llama_get_logits(ctx.get());
            if (la) l_after.assign(la, la + n_vocab);
        };

        std::vector<float> ld0, ld1, la0, la1;
        bool fd0 = false, fd1 = false, fa0 = false, fa1 = false;
        run_1x1("0", ld0, la0, fd0, fa0);
        run_1x1("1", ld1, la1, fd1, fa1);
        CHECK(!fd0 && !fd1, "5d single divergent-x 2D token must safely disable block_topk");
        CHECK(!fa0 &&  fa1, "5d subsequent text decode after unique-t 1x1 cell safely enables block_topk");
        compare_logits("5d single divergent-x 2D token fallback",         ld1.data(), ld0.data(), n_vocab, 0.0f);
        compare_logits("5d post-unique-t text decode block_topk parity", la1.data(), la0.data(), n_vocab, 1e-4f);
    }

    // 5e. Inspect the actual pick-index views of the single full-attention layer. The
    // 1024-row chain can fuse with TOP_K_MASK, but CONCAT forces standalone GET_ROWS.
    {
        set_env_var("LLAMA_QSA_BLOCK_TOPK", "1");
        std::vector<int64_t> pick_rows;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 8192;
        cp.n_batch         = 2048;
        cp.n_ubatch        = 2048;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kv_paged        = false;
        cp.cb_eval_user_data = &pick_rows;
        cp.cb_eval = [](ggml_tensor * t, bool ask, void * ud) {
            if (ask && t->op == GGML_OP_GET_ROWS) {
                const ggml_tensor * idx = t->src[1];
                const ggml_tensor * root = idx->view_src ? idx->view_src : idx;
                if (std::strcmp(root->name, "qsa_block_pick_idx") == 0) {
                    static_cast<std::vector<int64_t> *>(ud)->push_back(idx->ne[1]);
                }
            }
            return false;
        };
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx != nullptr, "5e init wide ubatch context");
        if (ctx) {
            CHECK(decode_tokens(ctx.get(), std::vector<llama_token>(64, 1), 0) == 0, "5e warmup");
            int pos = 64;
            auto check_picks = [&](int n, const std::vector<int64_t> & expected) {
                pick_rows.clear();
                CHECK(decode_tokens(ctx.get(), std::vector<llama_token>(n, 2), pos) == 0, "5e prefill %d", n);
                CHECK(pick_rows == expected, "5e ubatch=%d expected %zu pick slices, got %zu",
                      n, expected.size(), pick_rows.size());
                pos += n;
            };
            check_picks(1024, {1024});
            check_picks(1025, {512, 512, 1});
            check_picks(2048, {512, 512, 512, 512});
        }
    }

    set_env_var("LLAMA_QSA_BLOCK_TOPK", nullptr);
}

#if !defined(_WIN32)
// Flash KV gathers the whole ubatch at indexer_top_k. This callback prevents
// TOP_K_MASK fusion, so the preceding GET_ROWS must use bounded pick views.
static void test_qsa_flash_block_picks() {
    std::printf("[Test 6] Flash KV block picks at production top-k width...\n");
    constexpr uint32_t past = 24576;
    constexpr uint32_t rows = 1024;
    constexpr uint32_t n_vocab = 64;
    constexpr int layers = 4; // Flash KV requires at least four full-attention layers.

    // Holding all shapes fixed, crossing the B2 threshold changes graph topology.
    llm_graph_params b1{};
    b1.arch = LLM_ARCH_QWEN4EXP;
    b1.ubatch.n_tokens = b1.ubatch.n_seq_tokens = rows;
    b1.ubatch.n_seqs = b1.ubatch.n_seqs_unq = 1;
    auto b2 = b1;
    CHECK(b1.allow_reuse(b2), "same Flash KV mode permits graph reuse");
    b2.cparams.qsa_stream_topk = true;
    CHECK(!b1.allow_reuse(b2) && !b2.allow_reuse(b1), "B1 and B2 must use distinct graphs");

    set_env_var("LLAMA_QSA_BLOCK_TOPK", "1");
    set_env_var("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "16384");
    auto gguf = build_qwen4_gguf(4 * layers, 65536, 32, /*n_idx_h=*/1, 4, /*indexer_top_k=*/2048);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 2026;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model, "init Flash KV block-pick model");
    if (!model) return;

    struct graph_probe {
        std::vector<int64_t> pick_rows;
        int full_top_k = 0;
        int concatenated = 0;
    } probe;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 65536;
    cp.n_batch         = rows;
    cp.n_ubatch        = rows;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_paged        = false;
    cp.cb_eval_user_data = &probe;
    cp.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
        if (!ask || !t) return false;
        auto & seen = *static_cast<graph_probe *>(data);
        if (t->op == GGML_OP_GET_ROWS) {
            const auto * idx = t->src[1];
            const auto * root = idx->view_src ? idx->view_src : idx;
            if (std::strcmp(root->name, "qsa_block_pick_idx") == 0 && idx->ne[0] == 2051) {
                seen.pick_rows.push_back(idx->ne[1]);
            }
        }
        if (t->op == GGML_OP_RESHAPE && std::strncmp(t->name, "indexer_top_k-", 14) == 0 &&
            t->ne[0] == 2051 && t->ne[1] == rows) {
            ++seen.full_top_k;
            seen.concatenated += t->src[0]->op == GGML_OP_CONCAT;
        }
        return false;
    };

    std::vector<llama_token> chunk(rows);
    for (size_t i = 0; i < rows; ++i) chunk[i] = (llama_token) ((i * 31 + 11) % n_vocab);
    std::vector<float> resident;
    auto run = [&](uint32_t history, bool flash) {
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx, "init block-pick context");
        if (!ctx) return;
        auto * attn = seed_qsa_prefix(ctx.get(), history);
        CHECK(attn, "seed Flash KV test prefix");
        if (!attn) return;
        if (flash) {
            const size_t saved = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/ false);
            CHECK(saved > 0 && attn->is_flash_streaming(), "enable Flash KV");
            if (!attn->is_flash_streaming()) return;
        }

        // At exactly the configured threshold B1 still prefetches densely.
        // Reuse this context for a second 1024-token batch crossing into B2.
        const int batches = history == 16384 ? 2 : 1;
        for (int batch = 0; batch < batches; ++batch, history += rows) {
            const bool sparse = flash && history > 16384;
            probe = {};
            const auto before = attn->flash_streaming_stats();
            const int rc = decode_tokens(ctx.get(), chunk, history, /*all_logits=*/true);
            CHECK(rc == 0, "Flash KV block-pick decode");
            if (rc != 0) return;
            const float * logits = llama_get_logits(ctx.get());
            CHECK(logits, "Flash KV block-pick logits");
            if (!logits) return;
            const auto after = attn->flash_streaming_stats();
            const auto gathers = after.qsa_gather_calls - before.qsa_gather_calls;
            const auto dense = after.prefetch_bytes - before.prefetch_bytes;
            std::printf("  Flash KV=%d history=%u picks=%zu first=%lld full_top_k=%d sparse=%llu dense_bytes=%llu\n",
                        flash, history, probe.pick_rows.size(), (long long) (probe.pick_rows.empty() ? 0 : probe.pick_rows[0]),
                        probe.full_top_k, (unsigned long long) gathers, (unsigned long long) dense);
            CHECK(probe.full_top_k == layers && probe.concatenated == (sparse ? layers : 0),
                  "one full indexer_top_k per layer, concatenated for B2");
            CHECK((gathers > 0) == sparse && (dense > 0) == (flash && !sparse), "expected Flash KV gather mode");
            const std::vector<int64_t> expected(sparse ? 2 * layers : layers, sparse ? 512 : rows);
            CHECK(probe.pick_rows == expected, "wrong block-pick slices (flash=%d history=%u)", flash, history);
            if (!flash) {
                resident.assign(logits, logits + rows * n_vocab);
            } else if (history == past && !resident.empty()) {
                CHECK(std::equal(resident.begin(), resident.end(), logits), "all 1024 rows match resident logits");
                const size_t last = (rows - 1) * n_vocab;
                compare_logits("Flash KV vs resident QSA (1024 tok after 24K)",
                               logits + last, resident.data() + last, n_vocab, 1e-4f);
            }
        }
    };
    run(past, false);
    run(16384, true);
    run(past, true);
    // With one indexer head, compact scoring alone would permit 992 pick rows.
    run(32768, true);
}
#endif

// The selected set must start at the first tied cell, regardless of the
// returned order. Check small, large and sparse K with four independent rows.
static void test_qsa_cpu_cutoff_ties() {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(cpu != nullptr, "CPU backend missing");
    if (!cpu) return;

    for (const int k : { 11, 67, 515, 1024 }) {
        const int n = k == 67 ? 4096 : 1024;
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, false }));
        ggml_tensor * scores = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, 4);
        float * data = ggml_get_data_f32(scores);
        for (int i = 0; i < n; ++i) {
            data[i] = -float(i / 4);
            data[n + i] = i == n - 1 ? 1.0f : -INFINITY;
            data[2*n + i] = float((i * 37) % 19);
            data[3*n + i] = i % 31 == 0 ? NAN : float(i / 4);
        }
        for (const bool blocks : { false, true }) {
            ggml_tensor * picks = ggml_top_k(ctx.get(), scores, k);
            picks->op_params[0] = GGML_TOP_K_CPU_PREFER_LOW_INDEX | (blocks ? GGML_TOP_K_CPU_SORT_SELECTED : 0);
            ggml_tensor * order = nullptr;
            ggml_cgraph * graph = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph, picks);
            if (blocks) {
                order = ggml_argsort(ctx.get(), scores, GGML_SORT_ORDER_DESC);
                order->op_params[1] = GGML_ARGSORT_CPU_STABLE;
                ggml_build_forward_expand(graph, order);
            }
            CHECK(ggml_backend_graph_compute(cpu.get(), graph) == GGML_STATUS_SUCCESS, "top-k failed");
            const int32_t * ids = static_cast<const int32_t *>(picks->data);
            for (int row = 0; row < 4; ++row) {
                std::vector<int32_t> selected(ids + row * k, ids + (row + 1) * k);
                std::vector<int32_t> expected(n);
                for (int i = 0; i < n; ++i) expected[i] = i;
                std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) {
                    const float x = data[row*n + a];
                    const float y = data[row*n + b];
                    return (std::isnan(x) ? -INFINITY : x) > (std::isnan(y) ? -INFINITY : y);
                });
                if (blocks) {
                    const auto * sorted_ids = static_cast<const int32_t *>(order->data);
                    CHECK(std::equal(expected.begin(), expected.end(), sorted_ids + row*n), "argsort row=%d", row);
                }
                expected.resize(k);
                if (!blocks) {
                    std::sort(selected.begin(), selected.end());
                    std::sort(expected.begin(), expected.end());
                }
                CHECK(selected == expected, "row=%d k=%d blocks=%d", row, k, blocks);
            }
        }
    }
}

int main() {
    llama_backend_init();

    test_effective_ubatch_1m_ladders();
    test_qwen4_40l_1m_compute_scratch_bounds();
    set_env_var("LLAMA_QSA_BLOCK_TOPK", "1");
    set_env_var("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "16384");
    test_qsa_compact_vs_monolithic_parity();
    test_htp_1m_solver_contracts();
    test_qsa_cpu_cutoff_ties();
    test_qsa_block_topk_lossless_parity();
#if !defined(_WIN32)
    test_qsa_flash_block_picks();
#endif

    llama_backend_free();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED: 1M QSA scratch bounds, compact parity & HTP >512K solver contracts\n");
    return 0;
}
