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
#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-model-saver.h"

#if !defined(__ARM_FP16_FORMAT_IEEE) && !defined(__HVX_ARCH__)
typedef uint16_t __fp16;
#endif
#include "flash-attn-ops.h"
#include "argsort-ops.h"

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

static int decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int pos0) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos0 + (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i + 1 == toks.size()) ? 1 : 0;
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

// ---------------------------------------------------------------------------
// Test 3: Lossless numerical parity — compact sliced QSA+FA (>32M pairs) vs
//         monolithic QSA+FA (<=32M pairs) on real llama_decode forward pass
// ---------------------------------------------------------------------------
static void test_qsa_compact_vs_monolithic_parity() {
    std::printf("[Test 3] Compact delta-scattered sliced QSA+FA vs monolithic numerical parity...\n");

    // n_ctx=65536 (non-paged -> n_kv=65536):
    //   - Context A (u=1024, prompt=544): n_kv * n_tps = 65536 * 544 = 35.6M > 32M -> COMPACT SLICED QSA+FA
    //   - Context B (u=256,  prompt=544): n_kv * n_tps = 65536 * 256 = 16.8M <= 32M -> MONOLITHIC QSA+FA
    const uint32_t n_vocab = 64;
    auto gguf = build_qwen4_gguf(
        /*n_layer=*/4, /*n_ctx_train=*/65536,
        /*idx_dim=*/32, /*n_idx_h=*/2, /*comp_ratio=*/4, /*indexer_top_k=*/16);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 101;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "init Qwen4 parity model");
    if (!model) return;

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

    CHECK(decode_tokens(ctx_compact.get(), prompt, 0) == 0, "compact sliced QSA+FA decode (544 tok @ n_kv=64K)");
    CHECK(decode_tokens(ctx_mono.get(),    prompt, 0) == 0, "monolithic QSA+FA decode (544 tok @ n_kv=64K)");

    const float * lc = llama_get_logits(ctx_compact.get());
    const float * lm = llama_get_logits(ctx_mono.get());
    CHECK(lc != nullptr && lm != nullptr, "logits non-null");
    if (lc && lm) {
        float max_diff = 0.0f;
        uint32_t arg_c = 0, arg_m = 0;
        for (uint32_t v = 0; v < n_vocab; ++v) {
            CHECK(std::isfinite(lc[v]) && std::isfinite(lm[v]), "logits finite at v=%u", v);
            const float d = std::fabs(lc[v] - lm[v]);
            if (d > max_diff) max_diff = d;
            if (lc[v] > lc[arg_c]) arg_c = v;
            if (lm[v] > lm[arg_m]) arg_m = v;
        }
        std::printf("  Compact sliced vs monolithic QSA+FA (544 tok @ 64K): max_diff=%.3e argmax=%u/%u\n",
                    max_diff, arg_c, arg_m);
        CHECK(max_diff < 1e-4f, "compact sliced QSA+FA matches monolithic within 1e-4 (got %.3e)", max_diff);
        CHECK(arg_c == arg_m, "argmax matches (%u vs %u)", arg_c, arg_m);
    }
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
                /*is_q_fp32=*/true, /*has_sinks=*/false, /*n_heads=*/16, /*q_split=*/1);
            CHECK(rc == 0 && Br > 0 && Bc >= 64,
                  "hmx_fa_find_chunk_size 1M vtcm=%zuM qo=%zu succeeded (rc=%d Br=%zu Bc=%zu)",
                  vtcm >> 20, qo_len, rc, Br, Bc);
            if (rc == 0) {
                const uint32_t n_kv_blocks = (uint32_t) ((1048576u + Bc - 1u) / Bc);
                const size_t used = hmx_fa_compute_vtcm_usage(8, 256, 256, Br, Bc, 8, n_kv_blocks >= 3, true, false, 16);
                CHECK(n_kv_blocks <= FA_MAX_KV_BLOCKS,
                      "1M HMX FA n_kv_blocks=%u <= FA_MAX_KV_BLOCKS=%u", n_kv_blocks, (uint32_t) FA_MAX_KV_BLOCKS);
                CHECK(used <= vtcm, "1M HMX FA VTCM used=%zu <= budget=%zu", used, vtcm);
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

int main() {
    llama_backend_init();

    test_effective_ubatch_1m_ladders();
    test_qwen4_40l_1m_compute_scratch_bounds();
    test_qsa_compact_vs_monolithic_parity();
    test_htp_1m_solver_contracts();

    llama_backend_free();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED: 1M QSA scratch bounds, compact parity & HTP >512K solver contracts\n");
    return 0;
}
