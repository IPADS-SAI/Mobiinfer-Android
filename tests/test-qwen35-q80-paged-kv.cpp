// Host C++ unit tests for Qwen3.5 / Qwen3.5-MoE Q8_0 KV + Paged KV + Ultra-Long Context (32K-128K):
//   1. Qwen3.5-MoE 32K / 64K / 128K Q8_0 + Paged KV cold-start allocation, adaptive ubatch cap
//      (>64K -> u256), and peak compute buffer bound (< 512 MiB Hexagon ceiling).
//   2. Qwen3.5-MoE Q8_0 paged KV vs Q8_0 contiguous KV numerical parity across multi-page prefill,
//      decode, speculative seq_rm rollback, quantized >16K growth + hysteresis, and explicit trim().
//   3. Qwen3.5-MoE real head_dim=256 (n_head=16, n_head_kv=2, G=8) Q8_0 Hadamard + Paged KV parity.
//   4. Qwen3.5-MoE native Tier-2 Flash KV offload (IDLE_EVICT & active B1 streaming) via
//      llama_moe_pressure_step() with LLAMA_KV_OFFLOAD_ALL_ARCH unset -> bit-exact logits restore
//      while keeping Tier-3 MoE expert slots untouched.
//   5. Qwen3.5 dense (LLM_ARCH_QWEN35) Q8_0 + Paged KV + native Tier-2 IDLE_EVICT round-trip.
//   6. Qwen3.5 dense (LLM_ARCH_QWEN35) speculative prefill K_eff=1 + strict_snapshots + deferred
//      conv-state copies + early build_qkvz z ordering + linear verify rollback parity (depths 1..6).

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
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

static gguf_context_ptr build_qwen35_gguf(
        llm_arch arch,
        uint32_t n_layer,
        uint32_t n_ctx_train,
        uint32_t n_head      = 4,
        uint32_t n_head_kv   = 2,
        uint32_t n_embd_head = 64) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(arch, ret.get());

    const uint32_t n_vocab = 128;
    const uint32_t n_embd  = 256;
    const uint32_t n_ff    = 256;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(arch));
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
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         uint32_t(64));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({11, 11, 10, 0}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    if (arch == LLM_ARCH_QWEN35MOE) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));
    }

    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(64));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(256));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));

    return ret;
}

static std::vector<float> decode_and_get_logits(
        llama_context * ctx,
        const llama_model * model,
        const std::vector<llama_token> & tokens,
        llama_pos pos_start,
        llama_seq_id seq_id = 0) {
    const int32_t n = (int32_t) tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i]     = tokens[(size_t) i];
        batch.pos[i]       = pos_start + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = (i == n - 1) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        return {};
    }
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits = llama_get_logits_ith(ctx, n - 1);
    if (!logits) {
        return {};
    }
    return std::vector<float>(logits, logits + n_vocab);
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return std::numeric_limits<float>::infinity();
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        // std::max(mx, NaN) would silently keep the previous finite maximum.
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Test 1: Qwen3.5-MoE 32K / 64K / 128K Q8_0 + Paged KV cold-start & compute cap
// ---------------------------------------------------------------------------
static void test_qwen35moe_32k_64k_128k_paged_init_and_compute_cap() {
    std::printf("[Test 1] Qwen3.5-MoE 32K/64K/128K Q8_0 + paged KV cold-start & compute cap...\n");

    auto gguf = build_qwen35_gguf(LLM_ARCH_QWEN35MOE, /*n_layer=*/8, /*n_ctx_train=*/262144);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 3501;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create synthetic Qwen3.5-MoE 256K model");
    if (!model) return;

    for (uint32_t n_ctx : { 32768u, 65536u, 131072u }) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = n_ctx;
        cp.n_batch             = 512;
        cp.n_ubatch            = 512;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k              = GGML_TYPE_Q8_0;
        cp.type_v              = GGML_TYPE_Q8_0;
        cp.kv_paged            = true;
        cp.kv_paged_explicit   = true;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 2;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx != nullptr, "init Qwen3.5-MoE paged Q8_0 ctx n_ctx=%u", n_ctx);
        if (!ctx) continue;

        auto * mem = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
        CHECK(mem != nullptr, "Qwen3.5-MoE uses llama_memory_hybrid");
        if (!mem) continue;

        CHECK(mem->get_n_kv_alloc() == 512u,
              "n_ctx=%u cold-start n_kv_alloc=%u (expected 512 = 2 pages)", n_ctx, mem->get_n_kv_alloc());

        const size_t init_kv  = get_kv_bytes(ctx.get());
        const size_t init_cmp = get_compute_bytes(ctx.get());
        CHECK(init_kv > 0 && init_kv < 8u * 1024u * 1024u,
              "n_ctx=%u cold-start paged KV is tiny (%.2f MiB)", n_ctx, init_kv / (1024.0 * 1024.0));
        CHECK(init_cmp > 0 && init_cmp < 256u * 1024u * 1024u,
              "n_ctx=%u cold-start compute buffer < 256 MiB (%.2f MiB)", n_ctx, init_cmp / (1024.0 * 1024.0));

        // Non-QSA adaptive ubatch cap: <=64K keeps base u512, >64K caps to u256
        CHECK(ctx->effective_ubatch_for_n_kv(32768u)  == 512u, "n_kv=32K keeps u512");
        CHECK(ctx->effective_ubatch_for_n_kv(65536u)  == 512u, "n_kv=64K keeps u512");
        CHECK(ctx->effective_ubatch_for_n_kv(131072u) == 256u, "n_kv=128K caps to u256");
    }

    // Non-paged 128K reservation stays well below Hexagon's 512 MiB opt_mbuf_dyn ceiling
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 131072;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.n_seq_max       = 1;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = GGML_TYPE_Q8_0;
        cp.type_v          = GGML_TYPE_Q8_0;
        cp.kv_paged        = false;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx != nullptr, "init non-paged Qwen3.5-MoE 128K Q8_0 ctx");
        if (ctx) {
            const size_t cmp_128k = get_compute_bytes(ctx.get());
            CHECK(cmp_128k < 420u * 1024u * 1024u,
                  "Qwen3.5-MoE 128K compute buffer (%.2f MiB) < 420 MiB", cmp_128k / (1024.0 * 1024.0));
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: Qwen3.5-MoE Q8_0 paged vs contiguous parity, growth, hysteresis & trim
// ---------------------------------------------------------------------------
static void test_qwen35moe_q80_paged_parity_growth_and_hysteresis() {
    std::printf("[Test 2] Qwen3.5-MoE Q8_0 paged vs contiguous parity, growth, hysteresis & trim...\n");

    auto gguf = build_qwen35_gguf(LLM_ARCH_QWEN35MOE, /*n_layer=*/8, /*n_ctx_train=*/65536);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 3502;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create synthetic Qwen3.5-MoE model");
    if (!model) return;

    auto make_cp = [&](bool paged, uint32_t n_ctx) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = n_ctx;
        cp.n_batch             = 512;
        cp.n_ubatch            = 128;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k              = GGML_TYPE_Q8_0;
        cp.type_v              = GGML_TYPE_Q8_0;
        cp.kv_paged            = paged;
        cp.kv_paged_explicit   = true;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 1;
        return cp;
    };

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), make_cp(/*paged=*/false, 1024)));
    llama_context_ptr ctx_pgd(llama_init_from_model(model.get(), make_cp(/*paged=*/true,  1024)));
    CHECK(ctx_ref && ctx_pgd, "init contiguous & paged Q8_0 Qwen3.5-MoE contexts");
    if (!ctx_ref || !ctx_pgd) return;

    const size_t ref_kv_init = get_kv_bytes(ctx_ref.get());
    const size_t pgd_kv_init = get_kv_bytes(ctx_pgd.get());
    CHECK(pgd_kv_init < ref_kv_init,
          "paged init KV (%zu B) < contiguous KV (%zu B)", pgd_kv_init, ref_kv_init);

    // Multi-page prefill (300 tokens -> crosses 256 -> 512 pages) + decode
    std::vector<llama_token> prompt(300);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) (1 + (i * 13) % 120);
    }
    const auto logits_ref_0 = decode_and_get_logits(ctx_ref.get(), model.get(), prompt, 0);
    const auto logits_pgd_0 = decode_and_get_logits(ctx_pgd.get(), model.get(), prompt, 0);
    const float diff0 = max_abs_diff(logits_ref_0, logits_pgd_0);
    CHECK(diff0 < 1e-4f, "Qwen3.5-MoE Q8_0 multi-page prefill parity max_diff=%g", diff0);

    auto * mem_pgd = dynamic_cast<llama_memory_hybrid *>(ctx_pgd->get_memory());
    CHECK(mem_pgd && mem_pgd->get_n_kv_alloc() >= 512u,
          "paged KV grew to >= 512 cells after 300 tokens (got %u)",
          mem_pgd ? mem_pgd->get_n_kv_alloc() : 0u);

    // 4 decode steps
    for (int step = 0; step < 4; ++step) {
        const llama_token tok = (llama_token) (10 + step * 7);
        const auto lr = decode_and_get_logits(ctx_ref.get(), model.get(), { tok }, 300 + step);
        const auto lp = decode_and_get_logits(ctx_pgd.get(), model.get(), { tok }, 300 + step);
        const float d = max_abs_diff(lr, lp);
        CHECK(d < 1e-4f, "Qwen3.5-MoE Q8_0 decode step %d parity max_diff=%g", step, d);
    }

    // Clear (+ explicit trim) reclaims pages back to init_pages (256 cells)
    const size_t kv_before_clear = get_kv_bytes(ctx_pgd.get());
    llama_memory_clear(llama_get_memory(ctx_pgd.get()), false);
    (void) llama_memory_trim(llama_get_memory(ctx_pgd.get()));
    const size_t kv_after_clear = get_kv_bytes(ctx_pgd.get());
    CHECK(kv_after_clear < kv_before_clear && mem_pgd->get_n_kv_alloc() == 256u,
          "clear+trim reclaimed KV (%zu -> %zu B) back to 1 page (alloc=%u)",
          kv_before_clear, kv_after_clear, mem_pgd->get_n_kv_alloc());

    // Quantized >16K growth + hysteresis on 64K Q8_0 paged KV
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = 65536;
        cp.n_batch             = 256;
        cp.n_ubatch            = 256;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k              = GGML_TYPE_Q8_0;
        cp.type_v              = GGML_TYPE_Q8_0;
        cp.kv_paged            = true;
        cp.kv_paged_explicit   = true;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 2;

        llama_context_ptr ctx64(llama_init_from_model(model.get(), cp));
        CHECK(ctx64 != nullptr, "init 64K Qwen3.5-MoE Q8_0 paged ctx");
        if (ctx64) {
            auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx64->get_memory());
            llama_kv_cache * kv = hyb ? hyb->get_mem_attn() : nullptr;
            CHECK(kv != nullptr, "64K hybrid has attn kv_cache");
            if (kv) {
                // Grow past 16K cells via ensure_capacity_for_cells (quantized to 4096-cell quantum = 20480)
                CHECK(kv->ensure_capacity_for_cells(16640u), "grow 64K Q8_0 paged KV past 16K");
                CHECK(kv->get_alloc_size() == 20480u,
                      "quantized growth past 16K -> 20480 cells (got %u)", kv->get_alloc_size());
                // Explicit trim reclaims cleanly down to min pages when empty
                const size_t freed = kv->trim();
                CHECK(freed > 0 && kv->get_alloc_size() == 512u,
                      "64K explicit trim freed %zu B back to 512 cells (got %u)", freed, kv->get_alloc_size());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: Qwen3.5-MoE production head_dim=256 (16H / 2KVH, G=8) Q8_0 + Paged KV
// ---------------------------------------------------------------------------
static void test_qwen35moe_head256_q80_paged() {
    std::printf("[Test 3] Qwen3.5-MoE production head_dim=256 (n_head=16, n_head_kv=2) Q8_0 + paged KV...\n");

    auto gguf = build_qwen35_gguf(LLM_ARCH_QWEN35MOE, /*n_layer=*/4, /*n_ctx_train=*/32768,
                                  /*n_head=*/16, /*n_head_kv=*/2, /*n_embd_head=*/256);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 3503;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create Qwen3.5-MoE head_dim=256 model");
    if (!model) return;

    auto make_cp = [&](bool paged, ggml_type kv_type) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = 512;
        cp.n_batch             = 128;
        cp.n_ubatch            = 64;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k              = kv_type;
        cp.type_v              = kv_type;
        cp.kv_paged            = paged;
        cp.kv_paged_explicit   = true;
        cp.kv_page_size        = 64;
        cp.kv_paged_init_pages = 1;
        return cp;
    };

    llama_context_ptr ctx_contig(llama_init_from_model(model.get(), make_cp(false, GGML_TYPE_Q8_0)));
    llama_context_ptr ctx_paged (llama_init_from_model(model.get(), make_cp(true,  GGML_TYPE_Q8_0)));
    llama_context_ptr ctx_f16   (llama_init_from_model(model.get(), make_cp(false, GGML_TYPE_F16)));
    CHECK(ctx_contig && ctx_paged && ctx_f16, "init head_dim=256 Q8_0 contig/paged and F16 contexts");
    if (!ctx_contig || !ctx_paged || !ctx_f16) return;

    // Verify Q8_0 KV RAM savings (~46.9%) on exact head_dim=256, n_head_kv=2 shape
    auto sum_mem = [](const llama_memory_i * m) {
        size_t total = 0;
        for (const auto & [buft, sz] : m->memory_breakdown()) {
            (void) buft;
            total += sz;
        }
        return total;
    };
    auto * hyb_q8  = dynamic_cast<llama_memory_hybrid *>(ctx_contig->get_memory());
    auto * hyb_f16 = dynamic_cast<llama_memory_hybrid *>(ctx_f16->get_memory());
    const size_t q8_attn_bytes  = sum_mem(hyb_q8->get_mem_attn());
    const size_t f16_attn_bytes = sum_mem(hyb_f16->get_mem_attn());
    CHECK(q8_attn_bytes < f16_attn_bytes && q8_attn_bytes * 100 <= f16_attn_bytes * 56,
          "head_dim=256 Q8_0 attn KV (%zu B) <= 56%% of F16 (%zu B)", q8_attn_bytes, f16_attn_bytes);

    std::vector<llama_token> prompt(96);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) (2 + (i * 11) % 120);
    }
    const auto l_contig = decode_and_get_logits(ctx_contig.get(), model.get(), prompt, 0);
    const auto l_paged  = decode_and_get_logits(ctx_paged.get(),  model.get(), prompt, 0);
    const auto l_f16    = decode_and_get_logits(ctx_f16.get(),    model.get(), prompt, 0);
    const float diff_cp = max_abs_diff(l_contig, l_paged);
    const float diff_qf = max_abs_diff(l_contig, l_f16);
    CHECK(diff_cp < 1e-4f, "head_dim=256 Q8_0 contig vs paged parity max_diff=%g", diff_cp);
    CHECK(diff_qf < 0.05f, "head_dim=256 Q8_0 vs F16 numerical sanity max_diff=%g", diff_qf);
}

// ---------------------------------------------------------------------------
// Test 4: Qwen3.5-MoE & Qwen3.5 dense native Tier-2 IDLE_EVICT + B1 streaming
// ---------------------------------------------------------------------------
static void test_qwen35_native_tier2_idle_evict_and_streaming(const std::string & offload_dir) {
    std::printf("[Test 4] Qwen3.5-MoE & Qwen3.5 dense native Tier-2 IDLE_EVICT & B1 streaming...\n");

    // Ensure LLAMA_KV_OFFLOAD_ALL_ARCH is UNSET so we prove native Qwen3.5 eligibility!
    unsetenv("LLAMA_KV_OFFLOAD_ALL_ARCH");
    unsetenv("LLAMA_KV_OFFLOAD_FORCE_MODE");
    setenv("LLAMA_KV_OFFLOAD_MIN_BYTES", "1", 1);
    setenv("LLAMA_KV_OFFLOAD_MIN_TOKENS", "16", 1);

    auto run_arch_test = [&](llm_arch arch, const char * label) {
        // 16 layers -> 4 full-attention layers (satisfies can_enable_flash_streaming >= 4 layers)
        auto gguf = build_qwen35_gguf(arch, /*n_layer=*/16, /*n_ctx_train=*/4096);
        auto devs = cpu_only_devs();
        llama_model_params mp = llama_model_default_params();
        mp.progress_callback = silent_progress;
        mp.devices = devs.data();
        size_t seed = (arch == LLM_ARCH_QWEN35MOE) ? 3504u : 3505u;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
        CHECK(model != nullptr, "%s: create model", label);
        if (!model) return;

        auto make_cp = [&]() {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx               = 512;
            cp.n_batch             = 128;
            cp.n_ubatch            = 64;
            cp.n_seq_max           = 1;
            cp.n_threads           = 2;
            cp.n_threads_batch     = 2;
            cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k              = GGML_TYPE_Q8_0;
            cp.type_v              = GGML_TYPE_Q8_0;
            cp.kv_paged            = true;
            cp.kv_paged_explicit   = true;
            cp.kv_page_size        = 64;
            cp.kv_paged_init_pages = 1;
            return cp;
        };

        llama_context_ptr ctx_ctrl(llama_init_from_model(model.get(), make_cp()));
        llama_context_ptr ctx_test(llama_init_from_model(model.get(), make_cp()));
        CHECK(ctx_ctrl && ctx_test, "%s: init ctrl & test contexts", label);
        if (!ctx_ctrl || !ctx_test) return;

        ctx_test->set_kv_offload_dir(offload_dir.c_str());

        int tier3_calls = 0;
        llama_context::moe_pressure_test_delegate del{};
        del.is_shrunk = []() { return false; };
        del.step = [&](int32_t, int32_t, int32_t, int32_t) -> int64_t {
            ++tier3_calls;
            return 0;
        };
        ctx_test->set_moe_pressure_test_delegate(del);

        // Prefill 96 tokens on both
        std::vector<llama_token> prompt(96);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = (llama_token) (3 + (i * 17) % 115);
        }
        const auto ctrl_p = decode_and_get_logits(ctx_ctrl.get(), model.get(), prompt, 0);
        const auto test_p = decode_and_get_logits(ctx_test.get(), model.get(), prompt, 0);
        CHECK(max_abs_diff(ctrl_p, test_p) == 0.0f, "%s: initial prefill bit-exact", label);

        // 4A. Native Tier-2 IDLE_EVICT via llama_moe_pressure_step() (without LLAMA_KV_OFFLOAD_ALL_ARCH)
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "500000", 1); // 488 MB < low_mb=1000
        llama_context_set_pressure_idle(ctx_test.get(), true);
        const int64_t freed_idle = llama_moe_pressure_step(ctx_test.get(), 1000, 2200, 400, 500);
        const auto st_idle = llama_context_get_pressure_stats(ctx_test.get());
        CHECK(freed_idle > 0, "%s: Tier-2 IDLE_EVICT freed %lld B", label, (long long) freed_idle);
        CHECK(st_idle.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT,
              "%s: kv_offload_mode=%d (expected IDLE_EVICT=%d)",
              label, st_idle.kv_offload_mode, (int) LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT);
        CHECK(llama_memory_is_evicted(llama_get_memory(ctx_test.get())),
              "%s: memory is evicted after IDLE_EVICT", label);
        CHECK(tier3_calls == 0, "%s: Tier-3 MoE shrink NOT called during Tier-2 IDLE_EVICT", label);

        // Auto-restore on next decode and verify bit-exact logits!
        const llama_token next_tok1 = 42;
        const auto ctrl_d1 = decode_and_get_logits(ctx_ctrl.get(), model.get(), { next_tok1 }, 96);
        const auto test_d1 = decode_and_get_logits(ctx_test.get(), model.get(), { next_tok1 }, 96);
        CHECK(!llama_memory_is_evicted(llama_get_memory(ctx_test.get())),
              "%s: memory auto-restored on decode", label);
        const float diff_idle = max_abs_diff(ctrl_d1, test_d1);
        CHECK(diff_idle == 0.0f, "%s: post-IDLE_EVICT logits bit-exact (diff=%g)", label, diff_idle);

        // 4B. Native Tier-2 Active B1 Flash KV Streaming on Q8_0 KV
        llama_context_set_pressure_idle(ctx_test.get(), false);
        const int64_t freed_stream = llama_moe_pressure_step(ctx_test.get(), 1000, 2200, 400, 500);
        const auto st_stream = llama_context_get_pressure_stats(ctx_test.get());
        CHECK(freed_stream > 0 && st_stream.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
              "%s: Tier-2 active B1 streaming activated (freed=%lld, mode=%d)",
              label, (long long) freed_stream, st_stream.kv_offload_mode);
        CHECK(tier3_calls == 0, "%s: Tier-3 MoE shrink NOT called during Tier-2 B1 streaming", label);

        // Decode 3 tokens while streaming B1 Q8_0 KV from Flash -> verify bit-exact logits!
        for (int step = 0; step < 3; ++step) {
            const llama_token tok = (llama_token) (55 + step * 5);
            const auto lc = decode_and_get_logits(ctx_ctrl.get(), model.get(), { tok }, 97 + step);
            const auto lt = decode_and_get_logits(ctx_test.get(), model.get(), { tok }, 97 + step);
            const float ds = max_abs_diff(lc, lt);
            CHECK(ds == 0.0f, "%s: B1 streaming Q8_0 decode step %d bit-exact (diff=%g)", label, step, ds);
        }

        // Restore streaming back to RAM and verify continued bit-exact decode
        CHECK(llama_context_kv_flash_restore(ctx_test.get()), "%s: restore B1 streaming back to RAM", label);
        const auto lc_post = decode_and_get_logits(ctx_ctrl.get(), model.get(), { 77 }, 100);
        const auto lt_post = decode_and_get_logits(ctx_test.get(), model.get(), { 77 }, 100);
        CHECK(max_abs_diff(lc_post, lt_post) == 0.0f, "%s: post-streaming-restore decode bit-exact", label);
    };

    run_arch_test(LLM_ARCH_QWEN35MOE, "Qwen3.5-MoE");
    run_arch_test(LLM_ARCH_QWEN35,    "Qwen3.5-Dense");

    unsetenv("LLAMA_MOE_TEST_MEMAVAIL_KB");
    unsetenv("LLAMA_KV_OFFLOAD_MIN_BYTES");
    unsetenv("LLAMA_KV_OFFLOAD_MIN_TOKENS");
}

// ---------------------------------------------------------------------------
// Test 5: Qwen3.5 dense speculative prefill K_eff=1, strict_snapshots,
//         deferred conv-state copies, early z ordering, and rollback parity
// ---------------------------------------------------------------------------
static void test_qwen35_dense_spec_prefill_conv_and_rollback() {
    std::printf("[Test 5] Qwen3.5 dense spec prefill K_eff=1, strict_snapshots, deferred conv & rollback parity...\n");

    auto gguf = build_qwen35_gguf(LLM_ARCH_QWEN35, /*n_layer=*/4, /*n_ctx_train=*/4096);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 3506;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create synthetic Qwen3.5 dense model for spec prefill test");
    if (!model) return;

    struct graph_trace {
        std::vector<int32_t> gdn_k_params;
        int idx_l0_wqkv      = -1;
        int idx_l0_z         = -1;
        int idx_l0_beta      = -1;
        int idx_l0_alpha     = -1;
        int idx_l0_concat    = -1;
        int idx_l0_conv_raw  = -1;
        int idx_l0_conv_silu = -1;
        int idx_l0_gdn       = -1;
        std::vector<int> idx_l0_conv_cpys;
        int compute_seq      = 0;
        int mul_mat_seq      = 0;
        int mm_l0_wqkv       = -1;
        int mm_l0_z          = -1;
        int mm_l0_beta       = -1;
        int mm_l0_alpha      = -1;

        void reset() {
            gdn_k_params.clear();
            idx_l0_wqkv      = -1;
            idx_l0_z         = -1;
            idx_l0_beta      = -1;
            idx_l0_alpha     = -1;
            idx_l0_concat    = -1;
            idx_l0_conv_raw  = -1;
            idx_l0_conv_silu = -1;
            idx_l0_gdn       = -1;
            idx_l0_conv_cpys.clear();
            compute_seq      = 0;
            mul_mat_seq      = 0;
            mm_l0_wqkv       = -1;
            mm_l0_z          = -1;
            mm_l0_beta       = -1;
            mm_l0_alpha      = -1;
        }
    };

    auto eval_cb = [](struct ggml_tensor * t, bool ask, void * user_data) -> bool {
        if (!ask) {
            return true;
        }
        auto * tr = static_cast<graph_trace *>(user_data);
        // Count non-view compute ops (matches HTP fusion adjacency scan)
        const bool is_view_op = (t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
                                 t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
                                 t->op == GGML_OP_TRANSPOSE);
        const int idx = is_view_op ? tr->compute_seq : tr->compute_seq++;
        const char * name = t->name;

        if (t->op == GGML_OP_GATED_DELTA_NET) {
            tr->gdn_k_params.push_back(t->op_params[0]);
            if (tr->idx_l0_gdn < 0) {
                tr->idx_l0_gdn = idx;
            }
        }
        if (t->op == GGML_OP_MUL_MAT && t->src[0]) {
            const int mm_idx = tr->mul_mat_seq++;
            if (std::strcmp(t->src[0]->name, "blk.0.attn_qkv.weight") == 0) {
                tr->idx_l0_wqkv = idx;
                tr->mm_l0_wqkv  = mm_idx;
            } else if (std::strcmp(t->src[0]->name, "blk.0.attn_gate.weight") == 0) {
                tr->idx_l0_z = idx;
                tr->mm_l0_z  = mm_idx;
            } else if (std::strcmp(t->src[0]->name, "blk.0.ssm_beta.weight") == 0) {
                tr->idx_l0_beta = idx;
                tr->mm_l0_beta  = mm_idx;
            } else if (std::strcmp(t->src[0]->name, "blk.0.ssm_alpha.weight") == 0) {
                tr->idx_l0_alpha = idx;
                tr->mm_l0_alpha  = mm_idx;
            }
        }
        if (t->op == GGML_OP_CONCAT && tr->idx_l0_concat < 0) {
            tr->idx_l0_concat = idx;
        }
        if (std::strcmp(name, "conv_output_raw-0") == 0) {
            tr->idx_l0_conv_raw = idx;
        }
        if (std::strcmp(name, "conv_output_silu-0") == 0) {
            tr->idx_l0_conv_silu = idx;
        }
        // Conv-state writeback copies write non-empty slices from qkv/conv_input into cache_r_l0
        // (exclude build_rs internal 0-row states_extra copy and cache_r_l0 -> cache_r_l0 copy).
        if (t->op == GGML_OP_CPY && ggml_nelements(t) > 0 && t->src[0] && t->src[1] &&
            std::strncmp(t->src[1]->name, "cache_r_l0", 10) == 0 &&
            std::strncmp(t->src[0]->name, "cache_r_l0", 10) != 0) {
            tr->idx_l0_conv_cpys.push_back(idx);
        }
        return false;
    };

    // Disable FP16 GDN snap quantization so CPU rollback parity is tight FP32.
    setenv("LLAMA_Q4_GDN_FP16_SNAP", "0", 1);

    graph_trace trace;
    auto make_cp = [&](uint32_t n_rs_seq, bool attach_cb) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 512;
        cp.n_batch         = 128;
        cp.n_ubatch        = 128;
        cp.n_seq_max       = 1;
        cp.n_rs_seq        = n_rs_seq;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (attach_cb) {
            cp.cb_eval           = eval_cb;
            cp.cb_eval_user_data = &trace;
        }
        return cp;
    };

    llama_context_ptr ctx_ref (llama_init_from_model(model.get(), make_cp(0, false)));
    llama_context_ptr ctx_spec(llama_init_from_model(model.get(), make_cp(6, true)));
    CHECK(ctx_ref && ctx_spec, "init Qwen3.5 dense ref (rs=0) and spec (rs=6) contexts");
    if (!ctx_ref || !ctx_spec) {
        unsetenv("LLAMA_Q4_GDN_FP16_SNAP");
        return;
    }

    // 5A. Prefill T=24 > K=7: must use K_eff=1, emit deferred single-slot conv CPY after silu,
    //     schedule z-0 immediately next to wqkv before GDN, refuse partial rollback, and match rs=0.
    std::vector<llama_token> prompt(24);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) (5 + (i * 19) % 110);
    }

    trace.reset();
    const auto logits_ref_pp  = decode_and_get_logits(ctx_ref.get(),  model.get(), prompt, 0);
    const auto logits_spec_pp = decode_and_get_logits(ctx_spec.get(), model.get(), prompt, 0);
    CHECK(max_abs_diff(logits_ref_pp, logits_spec_pp) < 1e-5f,
          "Qwen3.5 dense spec prefill T=24 parity vs rs=0 (diff=%g)",
          max_abs_diff(logits_ref_pp, logits_spec_pp));

    // 3 GDN layers (layers 0,1,2) must all run with K_eff == 1 during T=24 > K=7 prefill
    CHECK(trace.gdn_k_params.size() == 3u,
          "expected 3 GDN ops in 4-layer Qwen3.5 prefill (got %zu)", trace.gdn_k_params.size());
    for (size_t i = 0; i < trace.gdn_k_params.size(); ++i) {
        CHECK(trace.gdn_k_params[i] == 1,
              "GDN layer %zu prefill T=24 > K=7 must use K_eff=1 (got %d)", i, trace.gdn_k_params[i]);
    }

    // Deferred conv copy must appear after conv_output_silu-0 and write only 1 slot in prefill
    CHECK(trace.idx_l0_concat >= 0 && trace.idx_l0_conv_raw > trace.idx_l0_concat &&
          trace.idx_l0_conv_silu > trace.idx_l0_conv_raw,
          "layer 0 conv chain ordering concat(%d) < conv_raw(%d) < conv_silu(%d)",
          trace.idx_l0_concat, trace.idx_l0_conv_raw, trace.idx_l0_conv_silu);
    CHECK(trace.idx_l0_conv_cpys.size() == 1u && trace.idx_l0_conv_cpys[0] > trace.idx_l0_conv_silu,
          "layer 0 prefill conv copy deferred after silu (count=%zu, cpy_idx=%d, silu_idx=%d)",
          trace.idx_l0_conv_cpys.size(),
          trace.idx_l0_conv_cpys.empty() ? -1 : trace.idx_l0_conv_cpys[0],
          trace.idx_l0_conv_silu);

    // build_qkvz + beta/alpha must emit all 4 shared-input projections consecutively before conv/GDN
    // (synthetic models materialize optional *_s scale tensors -> 1 MUL between each MUL_MAT, while
    // quantized models without *_s have direct node adjacency for 4-way MUL_MAT_NX + rms-swiglu-f32).
    CHECK(trace.mm_l0_wqkv >= 0 &&
          trace.mm_l0_z     == trace.mm_l0_wqkv + 1 &&
          trace.mm_l0_beta  == trace.mm_l0_z + 1 &&
          trace.mm_l0_alpha == trace.mm_l0_beta + 1 &&
          trace.idx_l0_z    <  trace.idx_l0_conv_raw &&
          trace.idx_l0_alpha < trace.idx_l0_gdn,
          "layer 0 4-way shared-input projection ordering mm=[%d,%d,%d,%d] idx_z=%d < conv=%d, idx_alpha=%d < gdn=%d",
          trace.mm_l0_wqkv, trace.mm_l0_z, trace.mm_l0_beta, trace.mm_l0_alpha,
          trace.idx_l0_z, trace.idx_l0_conv_raw, trace.idx_l0_alpha, trace.idx_l0_gdn);

    // strict_snapshots: partial rollback immediately after T > K prefill must be refused
    const bool prefill_rb_allowed = llama_memory_seq_rm(llama_get_memory(ctx_spec.get()), 0, 23, -1);
    CHECK(!prefill_rb_allowed,
          "strict_snapshots must refuse partial rollback immediately after T=24 > K=7 prefill");

    // 5B. Single-token decode (T=1) under n_rs_seq=6 writes only 1 conv CPY per layer (not K=7) & matches rs=0
    trace.reset();
    const auto logits_ref_d1  = decode_and_get_logits(ctx_ref.get(),  model.get(), { 41 }, 24);
    const auto logits_spec_d1 = decode_and_get_logits(ctx_spec.get(), model.get(), { 41 }, 24);
    CHECK(max_abs_diff(logits_ref_d1, logits_spec_d1) < 1e-5f,
          "Qwen3.5 dense spec T=1 decode parity vs rs=0 (diff=%g)",
          max_abs_diff(logits_ref_d1, logits_spec_d1));
    CHECK(trace.idx_l0_conv_cpys.size() == 1u,
          "layer 0 T=1 decode under rs=6 writes single conv CPY instead of K=7 (count=%zu)",
          trace.idx_l0_conv_cpys.size());

    // 5C. Linear verify batch (T=6 <= K=7) uses K_eff=7, writes 6 deferred conv CPYs,
    //     and matches non-spec reference across every rollback depth keep in 1..5.
    const std::vector<llama_token> verify_toks = { 11, 22, 33, 44, 55, 66 };
    const llama_token follow_tok = 77;
    for (int keep = 1; keep <= 5; ++keep) {
        llama_memory_clear(llama_get_memory(ctx_ref.get()),  true);
        llama_memory_clear(llama_get_memory(ctx_spec.get()), true);

        // Reference: prefill 24, then decode `keep` tokens one-by-one, then follow_tok
        (void) decode_and_get_logits(ctx_ref.get(), model.get(), prompt, 0);
        for (int k = 0; k < keep; ++k) {
            (void) decode_and_get_logits(ctx_ref.get(), model.get(), { verify_toks[(size_t) k] }, 24 + k);
        }
        const auto ref_after = decode_and_get_logits(ctx_ref.get(), model.get(), { follow_tok }, 24 + keep);

        // Speculative: prefill 24 (K_eff=1), then verify 6 tokens (K_eff=7), then seq_rm back to 24+keep, then follow_tok
        (void) decode_and_get_logits(ctx_spec.get(), model.get(), prompt, 0);
        trace.reset();
        const auto spec_ver = decode_and_get_logits(ctx_spec.get(), model.get(), verify_toks, 24);
        CHECK(!spec_ver.empty() && std::all_of(spec_ver.begin(), spec_ver.end(), [](float x) { return std::isfinite(x); }),
              "verify batch T=6 produced finite logits (keep=%d)", keep);
        if (keep == 1) {
            CHECK(trace.gdn_k_params.size() == 3u, "verify T=6 ran 3 GDN ops");
            for (size_t i = 0; i < trace.gdn_k_params.size(); ++i) {
                CHECK(trace.gdn_k_params[i] == 7,
                      "verify T=6 <= K=7 must use full K_eff=7 (got %d)", trace.gdn_k_params[i]);
            }
            CHECK(trace.idx_l0_conv_cpys.size() == 6u,
                  "verify T=6 must emit 6 deferred conv CPYs (got %zu)", trace.idx_l0_conv_cpys.size());
            for (int cpy_idx : trace.idx_l0_conv_cpys) {
                CHECK(cpy_idx > trace.idx_l0_conv_silu,
                      "verify conv CPY (%d) must appear after conv_output_silu (%d)",
                      cpy_idx, trace.idx_l0_conv_silu);
            }
        }

        const bool rb_ok = llama_memory_seq_rm(llama_get_memory(ctx_spec.get()), 0, 24 + keep, -1);
        CHECK(rb_ok, "verify rollback keep=%d (rollback %d tokens) succeeded", keep, 6 - keep);
        const auto spec_after = decode_and_get_logits(ctx_spec.get(), model.get(), { follow_tok }, 24 + keep);
        const float d = max_abs_diff(ref_after, spec_after);
        CHECK(d < 1e-5f, "verify rollback keep=%d logits parity max_diff=%g", keep, d);
    }

    // 5D. Exercise both sides of K=7 and the 16-token conv-tail staging threshold
    // in one sequence. Start the first single-slot prefill from rollback plane 6.
    auto * mem_spec = llama_get_memory(ctx_spec.get());
    llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
    llama_memory_clear(mem_spec, true);
    llama_pos pos = 0;
    for (int t : { 7, 8, 15, 16 }) {
        const std::vector<llama_token> tokens(prompt.begin(), prompt.begin() + t);
        trace.reset();
        const auto got = decode_and_get_logits(ctx_spec.get(), model.get(), tokens, pos);
        const int slots = t == 7 ? 7 : 1;
        CHECK(trace.gdn_k_params == std::vector<int32_t>(3, slots),
              "T=%d expected three GDN layers with K_eff=%d", t, slots);
        CHECK(trace.idx_l0_conv_cpys.size() == (size_t) slots,
              "T=%d expected %d conv copies, got %zu", t, slots, trace.idx_l0_conv_cpys.size());
        if (t == 7 || t == 16) {
            CHECK(trace.idx_l0_conv_silu >= 0 && std::all_of(trace.idx_l0_conv_cpys.begin(),
                      trace.idx_l0_conv_cpys.end(), [&](int i) { return i > trace.idx_l0_conv_silu; }),
                  "T=%d conv copies must follow SiLU", t);
        }

        // Split the reference at T=16 to compare the staged tail with two short conv updates.
        const int split = t == 16 ? 8 : 0;
        if (split) {
            const std::vector<llama_token> first(tokens.begin(), tokens.begin() + split);
            CHECK(!decode_and_get_logits(ctx_ref.get(), model.get(), first, pos).empty(),
                  "T=%d reference first chunk failed", t);
        }
        const std::vector<llama_token> last(tokens.begin() + split, tokens.end());
        const auto ref = decode_and_get_logits(ctx_ref.get(), model.get(), last, pos + split);
        const float d = max_abs_diff(ref, got);
        CHECK(d < 1e-5f, "T=%d boundary logits parity max_diff=%g", t, d);
        if (t == 7) {
            CHECK(llama_memory_seq_rm(mem_spec, 0, 1, -1), "T=K must allow rollback by all 6 draft tokens");
            llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
            CHECK(!decode_and_get_logits(ctx_ref.get(), model.get(), { tokens.front() }, 0).empty(),
                  "reference replay of retained token failed");
            pos = 1;
        } else {
            pos += t;
            CHECK(!llama_memory_seq_rm(mem_spec, 0, pos - 1, -1),
                  "T=%d must refuse rollback into stale snapshots", t);
        }
        CHECK(llama_memory_seq_pos_max(mem_spec, 0) == pos - 1, "T=%d unexpected tail after rollback request", t);
    }
    const auto ref_next = decode_and_get_logits(ctx_ref.get(), model.get(), { follow_tok }, pos);
    const auto got_next = decode_and_get_logits(ctx_spec.get(), model.get(), { follow_tok }, pos);
    CHECK(max_abs_diff(ref_next, got_next) < 1e-5f, "decode after T=16 must preserve the staged conv tail");

    unsetenv("LLAMA_Q4_GDN_FP16_SNAP");
}

// Speculative rollback leaves a recurrent sequence reading snapshot plane rs_idx[seq] instead of
// plane 0. A sequence that shares that tail cell through seq_cp must read the same plane, a
// partial rollback must not truncate a tail cell that other sequences still share, a sequence
// that loses its tail must not keep a rollback index, and removing every sequence must not
// leave tails pointing at emptied cells.
static void test_qwen35_rollback_then_seq_cp() {
    std::printf("[Test 6] Qwen3.5 dense recurrent tail/rollback-index invariants under seq_cp, seq_rm and seq_keep...\n");

    auto gguf = build_qwen35_gguf(LLM_ARCH_QWEN35, /*n_layer=*/4, /*n_ctx_train=*/4096);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 3507;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "create synthetic Qwen3.5 dense model for rollback + seq_cp test");
    if (!model) return;

    setenv("LLAMA_Q4_GDN_FP16_SNAP", "0", 1);

    auto make_ctx = [&](uint32_t n_seq_max, uint32_t n_rs_seq = 6) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 32;
        cp.n_ubatch        = 32;
        cp.n_seq_max       = n_seq_max;
        cp.kv_unified      = n_seq_max > 1;
        cp.n_rs_seq        = n_rs_seq;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        return llama_context_ptr(llama_init_from_model(model.get(), cp));
    };
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    auto decode = [&](llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, llama_seq_id seq) {
        llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.token[batch.n_tokens]     = toks[i];
            batch.pos[batch.n_tokens]       = pos0 + (llama_pos) i;
            batch.n_seq_id[batch.n_tokens]  = 1;
            batch.seq_id[batch.n_tokens][0] = seq;
            batch.logits[batch.n_tokens]    = i + 1 == toks.size();
            batch.n_tokens++;
        }
        const bool ok = llama_decode(ctx, batch) == 0;
        llama_batch_free(batch);
        std::vector<float> out;
        const float * logits = ok ? llama_get_logits_ith(ctx, -1) : nullptr;
        if (logits) {
            out.assign(logits, logits + n_vocab);
        }
        return out;
    };
    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        if (a.empty() || a.size() != b.size()) return INFINITY;
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
            m = std::max(m, std::fabs(a[i] - b[i]));
        }
        return m;
    };
    // the compared decodes use different batch splits, so allow for reduction-order rounding;
    // reading a wrong rollback plane moves the logits by orders of magnitude more
    const float tol = 1e-4f;

    // rollback plane each sequence will read on its next decode (rs_idx of the recurrent part)
    auto rs_idx = [](llama_context * ctx, llama_seq_id seq) -> int64_t {
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
        if (hyb == nullptr || (size_t) seq >= hyb->get_mem_recr()->rs_idx.size()) {
            return -1;
        }
        return hyb->get_mem_recr()->rs_idx[seq];
    };

    const std::vector<llama_token> prompt = { 5, 24, 43 };
    const std::vector<llama_token> draft  = { 62, 81, 100, 9 }; // verify batch at positions 3..6
    const llama_token next = 28;

    // Reference: plain decode of the accepted prefix (prompt + 2 accepted draft tokens).
    auto ref = make_ctx(1);
    CHECK(ref != nullptr, "init reference context");
    if (!ref) { unsetenv("LLAMA_Q4_GDN_FP16_SNAP"); return; }
    decode(ref.get(), { 5, 24, 43, 62, 81 }, 0, 0);
    const auto logits_ref = decode(ref.get(), { next }, 5, 0);
    CHECK(!logits_ref.empty(), "reference decode");

    // 6A. verify -> partial rollback -> seq_cp: both sequences must continue from the accepted state.
    for (int dst_first = 0; dst_first < 2; ++dst_first) {
        auto ctx = make_ctx(2);
        CHECK(ctx != nullptr, "init 2-seq context");
        if (!ctx) break;
        auto * mem = llama_get_memory(ctx.get());
        decode(ctx.get(), prompt, 0, 0);
        decode(ctx.get(), draft, 3, 0);
        CHECK(llama_memory_seq_rm(mem, 0, 5, -1), "partial rollback of an unshared tail succeeds");
        CHECK(rs_idx(ctx.get(), 0) == 2, "rollback selects plane 2 (got %lld)", (long long) rs_idx(ctx.get(), 0));
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        CHECK(rs_idx(ctx.get(), 1) == rs_idx(ctx.get(), 0), "copy inherits the rollback plane");
        CHECK(llama_memory_seq_pos_max(mem, 1) == 4, "copied sequence ends at the accepted position");
        CHECK(llama_state_get_size(ctx.get()) > 0, "full state save of the shared rolled-back tail");
        std::vector<float> l0, l1;
        if (dst_first) {
            l1 = decode(ctx.get(), { next }, 5, 1);
            l0 = decode(ctx.get(), { next }, 5, 0);
        } else {
            l0 = decode(ctx.get(), { next }, 5, 0);
            l1 = decode(ctx.get(), { next }, 5, 1);
        }
        CHECK(max_diff(logits_ref, l0) <= tol, "source matches plain decode (dst_first=%d, diff=%g)", dst_first, max_diff(logits_ref, l0));
        CHECK(max_diff(logits_ref, l1) <= tol, "copied sequence matches plain decode (dst_first=%d, diff=%g)", dst_first, max_diff(logits_ref, l1));
    }

    // 6B. seq_cp before rollback: the tail is shared, so a partial rollback of one sequence must be
    //     refused without mutation, and the other sequence must keep its full history.
    {
        auto ctx = make_ctx(2);
        CHECK(ctx != nullptr, "init 2-seq context");
        if (ctx) {
            auto * mem = llama_get_memory(ctx.get());
            decode(ctx.get(), prompt, 0, 0);
            decode(ctx.get(), draft, 3, 0);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            CHECK(!llama_memory_seq_rm(mem, 0, 5, -1), "partial rollback of a shared tail is refused");
            CHECK(llama_memory_seq_pos_max(mem, 0) == 6 && llama_memory_seq_pos_max(mem, 1) == 6,
                  "refused rollback leaves both sequences unchanged");
            CHECK(llama_state_get_size(ctx.get()) > 0, "full state save after refused rollback");
            auto ref_full = make_ctx(1);
            decode(ref_full.get(), { 5, 24, 43, 62, 81, 100, 9 }, 0, 0);
            const auto logits_full = decode(ref_full.get(), { next }, 7, 0);
            const auto l1 = decode(ctx.get(), { next }, 7, 1);
            CHECK(max_diff(logits_full, l1) <= tol, "sharing sequence keeps its full state (diff=%g)", max_diff(logits_full, l1));
        }
    }

    // 6E. verify -> rollback -> seq_cp -> one token decoded for both sequences: the graph consumes
    //     the shared rollback plane, so both sequences continue from plane 0 afterwards.
    {
        auto ctx = make_ctx(2);
        CHECK(ctx != nullptr, "init 2-seq context");
        if (ctx) {
            auto * mem = llama_get_memory(ctx.get());
            decode(ctx.get(), prompt, 0, 0);
            decode(ctx.get(), draft, 3, 0);
            CHECK(llama_memory_seq_rm(mem, 0, 5, -1), "rollback before shared decode");
            llama_memory_seq_cp(mem, 0, 1, -1, -1);

            llama_batch both = llama_batch_init(1, 0, 2);
            both.token[0]     = next;
            both.pos[0]       = 5;
            both.n_seq_id[0]  = 2;
            both.seq_id[0][0] = 0;
            both.seq_id[0][1] = 1;
            both.logits[0]    = 1;
            both.n_tokens     = 1;
            CHECK(llama_decode(ctx.get(), both) == 0, "decode one token for both sequences");
            llama_batch_free(both);
            CHECK(rs_idx(ctx.get(), 0) == 0 && rs_idx(ctx.get(), 1) == 0, "shared decode consumes the plane for both sequences");
            CHECK(llama_state_get_size(ctx.get()) > 0, "full state save after shared decode");

            const llama_token next2 = 33;
            auto ref2 = make_ctx(1);
            decode(ref2.get(), { 5, 24, 43, 62, 81, next }, 0, 0);
            const auto logits_ref2 = decode(ref2.get(), { next2 }, 6, 0);
            const auto l1 = decode(ctx.get(), { next2 }, 6, 1);
            const auto l0 = decode(ctx.get(), { next2 }, 6, 0);
            CHECK(max_diff(logits_ref2, l1) <= tol, "seq 1 continues after shared decode (diff=%g)", max_diff(logits_ref2, l1));
            CHECK(max_diff(logits_ref2, l0) <= tol, "seq 0 continues after shared decode (diff=%g)", max_diff(logits_ref2, l0));
        }
    }

    // 6F. tree verify -> seq_cp -> tree commit: selecting a tree snapshot of a shared tail would
    //     move the other sequence too, so the commit is refused before any sub-memory changes.
    {
        auto ctx = make_ctx(2);
        CHECK(ctx != nullptr, "init 2-seq context");
        if (ctx) {
            auto * mem = llama_get_memory(ctx.get());
            decode(ctx.get(), prompt, 0, 0);
            const int8_t parents[3] = { -1, 0, 0 };
            CHECK(llama_set_tree_verify(ctx.get(), parents, 3), "arm 3-node tree verify");
            llama_batch tree = llama_batch_init(3, 0, 1);
            const llama_token tree_tok[3] = { 62, 81, 100 };
            const llama_pos   tree_pos[3] = { 3, 4, 4 };
            for (int k = 0; k < 3; ++k) {
                tree.token[k] = tree_tok[k]; tree.pos[k] = tree_pos[k];
                tree.n_seq_id[k] = 1; tree.seq_id[k][0] = 0; tree.logits[k] = 1;
            }
            tree.n_tokens = 3;
            CHECK(llama_decode(ctx.get(), tree) == 0, "tree verify decode");
            llama_batch_free(tree);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            const llama_pos max0 = llama_memory_seq_pos_max(mem, 0);
            const llama_pos max1 = llama_memory_seq_pos_max(mem, 1);
            const int32_t path[2] = { 0, 2 };
            CHECK(!llama_memory_seq_commit_tree(mem, 0, 3, path, 2), "tree commit of a shared tail is refused");
            CHECK(rs_idx(ctx.get(), 0) == 0 && rs_idx(ctx.get(), 1) == 0, "refused tree commit selects no plane");
            CHECK(llama_memory_seq_pos_max(mem, 0) == max0 && llama_memory_seq_pos_max(mem, 1) == max1,
                  "refused tree commit leaves both sequences unchanged");
            CHECK(llama_state_get_size(ctx.get()) > 0, "full state save after refused tree commit");
        }
    }

    // 6G. seq 1 reaches position 4 through verify + rollback (plane 2), seq 0 reaches the same
    //     tokens by plain decode (plane 0). One token decoded for { 1, 0 } continues from seq 1's
    //     cell, so it must read seq 1's plane, not the plane of the smaller id.
    {
        auto ctx = make_ctx(2);
        CHECK(ctx != nullptr, "init 2-seq context");
        if (ctx) {
            auto * mem = llama_get_memory(ctx.get());
            decode(ctx.get(), prompt, 0, 1);
            decode(ctx.get(), draft, 3, 1);
            CHECK(llama_memory_seq_rm(mem, 1, 5, -1), "rollback of seq 1");
            decode(ctx.get(), { 5, 24, 43, 62, 81 }, 0, 0);
            CHECK(rs_idx(ctx.get(), 1) == 2 && rs_idx(ctx.get(), 0) == 0, "same tokens, different planes");
            llama_batch both = llama_batch_init(1, 0, 2);
            both.token[0]     = next;
            both.pos[0]       = 5;
            both.n_seq_id[0]  = 2;
            both.seq_id[0][0] = 1;
            both.seq_id[0][1] = 0;
            both.logits[0]    = 1;
            both.n_tokens     = 1;
            CHECK(llama_decode(ctx.get(), both) == 0, "decode one token for { 1, 0 }");
            const float * lg = llama_get_logits_ith(ctx.get(), -1);
            const std::vector<float> l = lg ? std::vector<float>(lg, lg + n_vocab) : std::vector<float>();
            llama_batch_free(both);
            CHECK(max_diff(logits_ref, l) <= tol, "shared token continues seq 1's accepted state (diff=%g)", max_diff(logits_ref, l));
            CHECK(rs_idx(ctx.get(), 0) == 0 && rs_idx(ctx.get(), 1) == 0, "shared token consumes the plane for both sequences");
            CHECK(llama_state_get_size(ctx.get()) > 0, "full state save after shared token");
        }
    }

    // A fresh sequence must start from the zero state, whatever happened to an earlier
    // sequence with the same id.
    const std::vector<llama_token> fresh = { 7, 3, 8 };
    auto fresh_ref = make_ctx(1);
    const auto logits_fresh = decode(fresh_ref.get(), fresh, 0, 0);
    CHECK(!logits_fresh.empty(), "fresh reference decode");

    // 6C. rollback, then the sequence loses its tail through a finite full-range removal or
    //     seq_keep of another sequence: its rollback index must not leak into the next sequence.
    for (int via_keep = 0; via_keep < 2; ++via_keep) {
        auto ctx = make_ctx(2);
        if (!ctx) break;
        auto * mem = llama_get_memory(ctx.get());
        const llama_seq_id victim = via_keep ? 1 : 0;
        decode(ctx.get(), prompt, 0, victim);
        decode(ctx.get(), draft, 3, victim);
        CHECK(llama_memory_seq_rm(mem, victim, 5, -1), "rollback before removal");
        CHECK(rs_idx(ctx.get(), victim) == 2, "rollback selects plane 2 (via_keep=%d)", via_keep);
        if (via_keep) {
            llama_memory_seq_keep(mem, 0);
        } else {
            CHECK(llama_memory_seq_rm(mem, victim, 0, 1000), "finite range covering the whole sequence");
        }
        CHECK(llama_memory_seq_pos_max(mem, victim) == -1, "sequence removed (via_keep=%d)", via_keep);
        CHECK(rs_idx(ctx.get(), victim) == 0, "removed sequence has no rollback plane (via_keep=%d, got %lld)", via_keep, (long long) rs_idx(ctx.get(), victim));
        const auto l = decode(ctx.get(), fresh, 0, victim);
        CHECK(max_diff(logits_fresh, l) <= tol, "reused sequence id starts from zero state (via_keep=%d, diff=%g)", via_keep, max_diff(logits_fresh, l));
    }

    // 6D. Wildcard full removal (seq_id = -1, as llama-cli does for a non-matching prompt cache)
    //     must leave no tail behind, with and without the rollback ring.
    for (uint32_t n_rs_seq : { 0u, 6u }) {
        auto ctx = make_ctx(1, n_rs_seq);
        if (!ctx) break;
        auto * mem = llama_get_memory(ctx.get());
        decode(ctx.get(), prompt, 0, 0);
        CHECK(llama_memory_seq_rm(mem, -1, 0, -1), "wildcard full removal (n_rs_seq=%u)", n_rs_seq);
        CHECK(llama_memory_seq_pos_max(mem, 0) == -1, "wildcard removal empties the sequence (n_rs_seq=%u)", n_rs_seq);
        const auto l = decode(ctx.get(), fresh, 0, 0);
        CHECK(max_diff(logits_fresh, l) <= tol, "decode after wildcard removal starts fresh (n_rs_seq=%u, diff=%g)", n_rs_seq, max_diff(logits_fresh, l));
    }

    unsetenv("LLAMA_Q4_GDN_FP16_SNAP");
}

int main() {
    llama_backend_init();

    const std::string tmp_dir = "/tmp/test_qwen35_q80_paged_kv_" + std::to_string((long long) getpid());
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);

    test_qwen35moe_32k_64k_128k_paged_init_and_compute_cap();
    test_qwen35moe_q80_paged_parity_growth_and_hysteresis();
    test_qwen35moe_head256_q80_paged();
    test_qwen35_native_tier2_idle_evict_and_streaming(tmp_dir);
    test_qwen35_dense_spec_prefill_conv_and_rollback();
    test_qwen35_rollback_then_seq_cp();

    std::filesystem::remove_all(tmp_dir, ec);
    llama_backend_free();

    std::printf("test-qwen35-q80-paged-kv: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
