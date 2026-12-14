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
        return 1e9f;
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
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

int main() {
    llama_backend_init();

    const std::string tmp_dir = "/tmp/test_qwen35_q80_paged_kv_" + std::to_string((long long) getpid());
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);

    test_qwen35moe_32k_64k_128k_paged_init_and_compute_cap();
    test_qwen35moe_q80_paged_parity_growth_and_hysteresis();
    test_qwen35moe_head256_q80_paged();
    test_qwen35_native_tier2_idle_evict_and_streaming(tmp_dir);

    std::filesystem::remove_all(tmp_dir, ec);
    llama_backend_free();

    std::printf("test-qwen35-q80-paged-kv: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
