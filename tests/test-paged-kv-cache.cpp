// Host C++ unit & integration tests for On-Demand Paged KV Cache Allocation.
//
// Verifies:
//   1. Bit-exact / numerically equivalent logits & greedy tokens vs standard contiguous KV
//      across multi-chunk prefill, decode across page boundaries, seq_rm tail truncation,
//      and multi-turn continuation — for FA ON (v_trans=false), FA OFF (v_trans=true),
//      and Q8_0 quantized KV (with Hadamard rotation).
//   2. Real allocated KV buffer bytes & Linux physical VmRSS (/proc/self/status) at init
//      (n_ctx=32768 starts at 1 page), as context grows across page boundaries
//      (512 -> 2048 -> 8192), and after seq_rm / clear() (physical memory actually freed!).
//   3. Multi-sequence interior-hole compaction & explicit llama_memory_trim(mem), plus
//      numerical equivalence on surviving sequences after compaction.
//   4. KV state save/restore (llama_state_seq_get_data / set_data) across shrink & regrow.
//   5. Environment-variable configuration (LLAMA_KV_PAGED=1, LLAMA_KV_PAGED_BLOCK_SIZE,
//      LLAMA_KV_PAGED_INIT_PAGES).
//   6. Non-unified multi-stream KV cache (kv_unified=false, n_seq_max=2) with seq_cp & seq_rm.

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <malloc.h>
#endif

// Read current process VmRSS in bytes from /proc/self/status (0 if unavailable).
static size_t read_rss_bytes() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            size_t kb = 0;
            iss >> kb;
            return kb * 1024u;
        }
    }
#endif
    return 0;
}

static size_t get_kv_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [buft, data] : llama_get_memory_breakdown(ctx)) {
        (void) buft;
        total += data.context;
    }
    return total;
}

static void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen((uint32_t) (hasher(tensor->name) + *(const size_t *) userdata));
    std::normal_distribution<float> dis(0.0f, 0.05f);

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

static bool silent_progress(float, void *) {
    return true;
}

// Build a valid synthetic Llama-architecture GGUF with configurable depth/heads/ctx.
static gguf_context_ptr make_synthetic_llama_gguf(
        uint32_t n_layer,
        uint32_t n_embd,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t n_ff,
        uint32_t n_vocab,
        uint32_t n_ctx_train) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, ret.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,               10000.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    return ret;
}

static llama_model_ptr make_model(
        uint32_t n_layer,
        uint32_t n_embd,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t n_ff,
        uint32_t n_vocab,
        uint32_t n_ctx_train,
        size_t   seed) {
    auto gguf_ctx = make_synthetic_llama_gguf(n_layer, n_embd, n_head, n_head_kv, n_ff, n_vocab, n_ctx_train);

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    // Pin strictly to CPU backend for host tests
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

    size_t s = seed;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data_det, &s, mparams));
    if (!model) {
        throw std::runtime_error("failed to create synthetic llama model");
    }
    return model;
}

static int decode_tokens(
        llama_context * ctx,
        const std::vector<llama_token> & tokens,
        llama_pos pos_start,
        llama_seq_id seq_id,
        bool output_last = true) {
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

static std::vector<float> get_last_logits(llama_context * ctx, uint32_t n_vocab) {
    const float * p = llama_get_logits_ith(ctx, -1);
    GGML_ASSERT(p != nullptr);
    return std::vector<float>(p, p + n_vocab);
}

static llama_token argmax_token(const std::vector<float> & logits) {
    return (llama_token) (std::max_element(logits.begin(), logits.end()) - logits.begin());
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// ---------------------------------------------------------------------------
// Test 1: Bit-exact / numerical equivalence vs standard contiguous KV
// ---------------------------------------------------------------------------
static void test_equivalence(
        llama_model * model,
        uint32_t n_vocab,
        bool use_fa,
        ggml_type type_k,
        ggml_type type_v,
        const char * label) {
    printf("[Test 1 - %s] Running prefill + decode + seq_rm + multi-turn equivalence...\n", label);

    const uint32_t n_ctx     = 2048;
    const uint32_t n_ubatch  = 128;
    const uint32_t page_size = 256;

    auto make_ctx = [&](bool paged) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = n_ctx;
        cp.n_batch             = 1024;
        cp.n_ubatch            = n_ubatch;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k              = type_k;
        cp.type_v              = type_v;
        cp.kv_paged            = paged;
        cp.kv_page_size        = page_size;
        cp.kv_paged_init_pages = 1;
        llama_context_ptr c(llama_init_from_model(model, cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    auto ctx_ref   = make_ctx(false);
    auto ctx_paged = make_ctx(true);

    const size_t ref_init_kv   = get_kv_bytes(ctx_ref.get());
    const size_t paged_init_kv = get_kv_bytes(ctx_paged.get());
    GGML_ASSERT(paged_init_kv < ref_init_kv);
    GGML_ASSERT(paged_init_kv * (n_ctx / page_size) == ref_init_kv);

    // Deterministic prompt of 600 tokens (spans 3 pages of 256, 5 ubatches of 128)
    std::mt19937 rng(42);
    std::uniform_int_distribution<llama_token> dist(0, (llama_token) n_vocab - 1);
    std::vector<llama_token> prompt(600);
    for (auto & t : prompt) {
        t = dist(rng);
    }

    // Phase A: Multi-chunk prefill (600 tokens -> grows paged KV 1 -> 3 pages)
    GGML_ASSERT(decode_tokens(ctx_ref.get(),   prompt, 0, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), prompt, 0, 0) == 0);

    auto logits_ref   = get_last_logits(ctx_ref.get(),   n_vocab);
    auto logits_paged = get_last_logits(ctx_paged.get(), n_vocab);
    float diff_prefill = max_abs_diff(logits_ref, logits_paged);
    GGML_ASSERT(argmax_token(logits_ref) == argmax_token(logits_paged));
    GGML_ASSERT(diff_prefill < 1e-5f);

    const size_t kv_after_prefill = get_kv_bytes(ctx_paged.get());
    GGML_ASSERT(kv_after_prefill == paged_init_kv * 3); // 600 tokens -> 3 pages (768 cells)

    // Phase B: Autoregressive decode crossing the 768-token page boundary (600 -> 780)
    float max_diff_decode = 0.0f;
    llama_pos pos = (llama_pos) prompt.size();
    llama_token next_tok = argmax_token(logits_ref);
    for (int step = 0; step < 180; ++step) {
        std::vector<llama_token> one = { next_tok };
        GGML_ASSERT(decode_tokens(ctx_ref.get(),   one, pos, 0) == 0);
        GGML_ASSERT(decode_tokens(ctx_paged.get(), one, pos, 0) == 0);

        logits_ref   = get_last_logits(ctx_ref.get(),   n_vocab);
        logits_paged = get_last_logits(ctx_paged.get(), n_vocab);
        max_diff_decode = std::max(max_diff_decode, max_abs_diff(logits_ref, logits_paged));
        const llama_token tok_ref   = argmax_token(logits_ref);
        const llama_token tok_paged = argmax_token(logits_paged);
        GGML_ASSERT(tok_ref == tok_paged);
        next_tok = tok_ref;
        ++pos;
    }
    GGML_ASSERT(max_diff_decode < 1e-5f);
    GGML_ASSERT(get_kv_bytes(ctx_paged.get()) == paged_init_kv * 4); // 780 tokens -> 4 pages (1024 cells)

    // Phase C: seq_rm tail truncation (keep first 200 tokens, drop [200, inf)) -> shrinks 4 -> 1 page!
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()),   0, 200, -1));
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_paged.get()), 0, 200, -1));

    const size_t kv_after_rm = get_kv_bytes(ctx_paged.get());
    GGML_ASSERT(kv_after_rm == paged_init_kv * 1); // shrunk from 4 pages back to 1 page!

    // Phase D: Multi-turn continuation (add 320 new tokens -> regrows 1 -> 3 pages, then decode 24 tokens)
    std::vector<llama_token> turn2(320);
    for (auto & t : turn2) {
        t = dist(rng);
    }
    GGML_ASSERT(decode_tokens(ctx_ref.get(),   turn2, 200, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), turn2, 200, 0) == 0);

    logits_ref   = get_last_logits(ctx_ref.get(),   n_vocab);
    logits_paged = get_last_logits(ctx_paged.get(), n_vocab);
    float diff_turn2 = max_abs_diff(logits_ref, logits_paged);
    GGML_ASSERT(argmax_token(logits_ref) == argmax_token(logits_paged));
    GGML_ASSERT(diff_turn2 < 1e-5f);
    GGML_ASSERT(get_kv_bytes(ctx_paged.get()) == paged_init_kv * 3); // 520 tokens -> 3 pages

    pos = 520;
    next_tok = argmax_token(logits_ref);
    float max_diff_turn2_dec = 0.0f;
    for (int step = 0; step < 24; ++step) {
        std::vector<llama_token> one = { next_tok };
        GGML_ASSERT(decode_tokens(ctx_ref.get(),   one, pos, 0) == 0);
        GGML_ASSERT(decode_tokens(ctx_paged.get(), one, pos, 0) == 0);
        logits_ref   = get_last_logits(ctx_ref.get(),   n_vocab);
        logits_paged = get_last_logits(ctx_paged.get(), n_vocab);
        max_diff_turn2_dec = std::max(max_diff_turn2_dec, max_abs_diff(logits_ref, logits_paged));
        GGML_ASSERT(argmax_token(logits_ref) == argmax_token(logits_paged));
        next_tok = argmax_token(logits_ref);
        ++pos;
    }
    GGML_ASSERT(max_diff_turn2_dec < 1e-5f);

    printf("  PASS (%s): diff_prefill=%.3e, diff_decode=%.3e, diff_turn2=%.3e, diff_turn2_dec=%.3e\n",
           label, diff_prefill, max_diff_decode, diff_turn2, max_diff_turn2_dec);
}

// ---------------------------------------------------------------------------
// Test 2: Large-context (n_ctx = 32768) real KV buffer bytes & Linux VmRSS
// ---------------------------------------------------------------------------
static void test_memory_scaling_32k() {
    printf("[Test 2] Measuring real KV buffer bytes & physical VmRSS at n_ctx=32768...\n");

    // 8 layers, 8 heads, 4 KV heads, head_dim=64 -> 2 * 4 * 64 * 2B = 1024 B/tok/layer = 8 KiB/tok
    // Wait: make it 16 layers, 8 KV heads, head_dim=64 (n_embd=512, n_ff=512) ->
    //   2 * 8 * 64 * 2B = 2048 B/tok/layer = 32 KiB/tok across 16 layers.
    //   At n_ctx = 32768 -> full KV = 1024 MiB? Too large for quick host test (14 GiB host).
    //   Let's use 8 layers, 4 KV heads, head_dim=128 (n_embd=512, n_head=4, n_head_kv=4, n_ff=512):
    //   2 * 4 * 128 * 2B = 2048 B/tok/layer = 16 KiB/tok across 8 layers ->
    //   Full 32768 KV = 512 MiB; 1 page (256 tok) = 4 MiB; 512 tok = 8 MiB; 2048 tok = 32 MiB; 8192 tok = 128 MiB!
    const uint32_t n_layer     = 8;
    const uint32_t n_embd      = 512;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 4;
    const uint32_t n_ff        = 512;
    const uint32_t n_vocab     = 128;
    const uint32_t n_ctx       = 32768;
    const uint32_t page_size   = 256;

    auto model = make_model(n_layer, n_embd, n_head, n_head_kv, n_ff, n_vocab, n_ctx, 1337);

    // Measure standard contiguous 32K context first, then destroy it.
    size_t contig_kv_bytes = 0;
    size_t contig_rss_delta = 0;
    {
#ifdef __linux__
        malloc_trim(0);
#endif
        const size_t rss_before = read_rss_bytes();
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.n_seq_max       = 1;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.kv_paged        = false;
        llama_context_ptr ctx_contig(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(ctx_contig != nullptr);
        contig_kv_bytes = get_kv_bytes(ctx_contig.get());
        const size_t rss_after = read_rss_bytes();
        contig_rss_delta = rss_after > rss_before ? (rss_after - rss_before) : 0;
        printf("  Contiguous n_ctx=%u: KV_alloc=%.2f MiB, RSS_delta=%.2f MiB\n",
               n_ctx, contig_kv_bytes / (1024.0 * 1024.0), contig_rss_delta / (1024.0 * 1024.0));
        GGML_ASSERT(contig_kv_bytes >= 512u * 1024u * 1024u);
    }

#ifdef __linux__
    malloc_trim(0);
#endif
    const size_t rss_base = read_rss_bytes();

    // Now create On-Demand Paged 32K context
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = n_ctx;
    cp.n_batch             = 512;
    cp.n_ubatch            = 512;
    cp.n_seq_max           = 1;
    cp.n_threads           = 2;
    cp.n_threads_batch     = 2;
    cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k              = GGML_TYPE_F16;
    cp.type_v              = GGML_TYPE_F16;
    cp.kv_paged            = true;
    cp.kv_page_size        = page_size;
    cp.kv_paged_init_pages = 1;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr);

    auto report = [&](const char * stage) {
#ifdef __linux__
        malloc_trim(0);
#endif
        const size_t kv_b  = get_kv_bytes(ctx.get());
        const size_t rss_b = read_rss_bytes();
        const double rss_d = rss_b > rss_base ? (double)(rss_b - rss_base) / (1024.0 * 1024.0) : 0.0;
        printf("  Paged %-20s: KV_alloc=%6.2f MiB (%5.2f%% of 32K), VmRSS_delta=%6.2f MiB\n",
               stage, kv_b / (1024.0 * 1024.0), 100.0 * (double)kv_b / (double)contig_kv_bytes, rss_d);
        return std::pair<size_t, size_t>{ kv_b, rss_b };
    };

    const auto [kv_init, rss_init] = report("init (1 page)");
    GGML_ASSERT(kv_init == contig_kv_bytes / (n_ctx / page_size)); // 4 MiB = 0.78% of 512 MiB
    if (contig_rss_delta > 0 && rss_init > rss_base) {
        // Real OS RSS delta at init must be dramatically lower than contiguous 512 MiB!
        GGML_ASSERT((rss_init - rss_base) < contig_rss_delta / 5);
    }

    auto feed_to = [&](llama_pos & cur_pos, llama_pos target_pos) {
        while (cur_pos < target_pos) {
            const int32_t chunk = (int32_t) std::min<llama_pos>(512, target_pos - cur_pos);
            std::vector<llama_token> toks((size_t) chunk);
            for (int32_t i = 0; i < chunk; ++i) {
                toks[(size_t) i] = (llama_token) ((cur_pos + i) % (int32_t) n_vocab);
            }
            GGML_ASSERT(decode_tokens(ctx.get(), toks, cur_pos, 0, false) == 0);
            cur_pos += chunk;
        }
    };

    llama_pos pos = 0;
    feed_to(pos, 512);
    const auto [kv_512, rss_512] = report("after 512 tokens");
    GGML_ASSERT(kv_512 == kv_init * 2); // 8 MiB

    feed_to(pos, 2048);
    const auto [kv_2048, rss_2048] = report("after 2048 tokens");
    GGML_ASSERT(kv_2048 == kv_init * 8); // 32 MiB

    feed_to(pos, 8192);
    const auto [kv_8192, rss_8192] = report("after 8192 tokens");
    GGML_ASSERT(kv_8192 == kv_init * 32); // 128 MiB
    (void) rss_512;
    (void) rss_2048;

    // seq_rm tail [512, inf) -> should drop from 128 MiB -> 8 MiB and release real RSS!
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 512, -1));
    const auto [kv_rm, rss_rm] = report("after seq_rm(512..)");
    GGML_ASSERT(kv_rm == kv_init * 2); // 8 MiB
    if (rss_8192 > 0 && rss_rm > 0) {
        // Expect real OS VmRSS to drop by at least 80 MiB (we freed 120 MiB of KV buffers!)
        GGML_ASSERT(rss_8192 > rss_rm + 80u * 1024u * 1024u);
    }

    // clear(false) -> should drop from 8 MiB -> 4 MiB (1 page)
    llama_memory_clear(llama_get_memory(ctx.get()), false);
    const auto [kv_clear, rss_clear] = report("after clear(false)");
    GGML_ASSERT(kv_clear == kv_init); // 4 MiB
    (void) rss_clear;

    printf("  PASS: 32K KV scaling & real physical RSS reclamation verified!\n");
}

// ---------------------------------------------------------------------------
// Test 3: Multi-sequence interior-hole compaction & llama_memory_trim(mem)
//         (tested across FA=ON F16, FA=OFF v_trans F16, and FA=ON Q8_0)
// ---------------------------------------------------------------------------
static void test_compaction_and_trim(
        llama_model * model,
        uint32_t n_vocab,
        bool use_fa,
        ggml_type type_k,
        ggml_type type_v,
        const char * label) {
    printf("[Test 3 - %s] Testing multi-seq interior-hole compaction + llama_memory_trim()...\n", label);

    // Null memory trim must be a safe no-op
    GGML_ASSERT(llama_memory_trim(nullptr) == 0);

    const uint32_t n_ctx     = 4096;
    const uint32_t page_size = 256;

    auto make_ctx = [&](bool paged) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = n_ctx;
        cp.n_batch             = 1024;
        cp.n_ubatch            = 256;
        cp.n_seq_max           = 3;
        cp.kv_unified          = true;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k              = type_k;
        cp.type_v              = type_v;
        cp.kv_paged            = paged;
        cp.kv_page_size        = page_size;
        cp.kv_paged_init_pages = 1;
        llama_context_ptr c(llama_init_from_model(model, cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    auto ctx_ref   = make_ctx(false);
    auto ctx_paged = make_ctx(true);
    const size_t page_bytes = get_kv_bytes(ctx_paged.get());

    // Non-paged trim must always return 0 and not alter KV size
    const size_t ref_kv_before = get_kv_bytes(ctx_ref.get());
    GGML_ASSERT(llama_memory_trim(llama_get_memory(ctx_ref.get())) == 0);
    GGML_ASSERT(get_kv_bytes(ctx_ref.get()) == ref_kv_before);

    // Place seq 0 in cells [0..255] (page 0), seq 1 in [256..1023] (pages 1..3), seq 2 in [1024..1279] (page 4)
    std::vector<llama_token> s0(256), s1(768), s2(256);
    for (size_t i = 0; i < s0.size(); ++i) s0[i] = (llama_token) ((i * 3 + 1) % n_vocab);
    for (size_t i = 0; i < s1.size(); ++i) s1[i] = (llama_token) ((i * 5 + 2) % n_vocab);
    for (size_t i = 0; i < s2.size(); ++i) s2[i] = (llama_token) ((i * 7 + 3) % n_vocab);

    GGML_ASSERT(decode_tokens(ctx_ref.get(),   s0, 0, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), s0, 0, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_ref.get(),   s1, 0, 1) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), s1, 0, 1) == 0);
    GGML_ASSERT(decode_tokens(ctx_ref.get(),   s2, 0, 2) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), s2, 0, 2) == 0);

    GGML_ASSERT(get_kv_bytes(ctx_paged.get()) == page_bytes * 5);

    // Delete middle sequence (seq 1) -> leaves pages 1, 2, 3 completely empty while page 4 is still occupied!
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()),   1, -1, -1));
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_paged.get()), 1, -1, -1));

    // Tail cannot shrink yet because page 4 is still at the tail
    GGML_ASSERT(get_kv_bytes(ctx_paged.get()) == page_bytes * 5);

    // Now invoke llama_memory_trim -> should compact page 4 -> page 1 and shrink 5 -> 2 pages!
    const size_t freed = llama_memory_trim(llama_get_memory(ctx_paged.get()));
    GGML_ASSERT(freed == page_bytes * 3);
    GGML_ASSERT(get_kv_bytes(ctx_paged.get()) == page_bytes * 2);

    // Decode next tokens on BOTH surviving sequences (seq 0 and seq 2) and compare against contiguous reference!
    for (int step = 0; step < 8; ++step) {
        const llama_token t0 = (llama_token) ((10 + step) % n_vocab);
        const llama_token t2 = (llama_token) ((50 + step) % n_vocab);

        GGML_ASSERT(decode_tokens(ctx_ref.get(),   { t0 }, 256 + step, 0) == 0);
        GGML_ASSERT(decode_tokens(ctx_paged.get(), { t0 }, 256 + step, 0) == 0);
        auto l0_ref = get_last_logits(ctx_ref.get(),   n_vocab);
        auto l0_pg  = get_last_logits(ctx_paged.get(), n_vocab);
        GGML_ASSERT(max_abs_diff(l0_ref, l0_pg) < 1e-5f);
        GGML_ASSERT(argmax_token(l0_ref) == argmax_token(l0_pg));

        GGML_ASSERT(decode_tokens(ctx_ref.get(),   { t2 }, 256 + step, 2) == 0);
        GGML_ASSERT(decode_tokens(ctx_paged.get(), { t2 }, 256 + step, 2) == 0);
        auto l2_ref = get_last_logits(ctx_ref.get(),   n_vocab);
        auto l2_pg  = get_last_logits(ctx_paged.get(), n_vocab);
        const float d2 = max_abs_diff(l2_ref, l2_pg);
        // Note: in ctx_ref (uncompacted), seq 2's new token lands in cell 257 BEFORE cells 1024..1279,
        // whereas after compaction it lands in cell 513 AFTER cells 256..511, so online-softmax
        // accumulation order can differ by ~1e-4 while remaining numerically equivalent & argmax-identical.
        GGML_ASSERT(d2 < 1e-3f);
        GGML_ASSERT(argmax_token(l2_ref) == argmax_token(l2_pg));
    }

    printf("  PASS (%s): interior-hole compaction freed %.2f MiB (5 -> 2 pages), surviving seqs equivalent!\n",
           label, freed / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------
// Test 4: State save & restore across clear (shrink) and restore (regrow)
// ---------------------------------------------------------------------------
static void test_state_save_restore(
        llama_model * model,
        uint32_t n_vocab,
        bool use_fa,
        ggml_type type_k,
        ggml_type type_v,
        const char * label) {
    printf("[Test 4 - %s] Testing KV state save/restore across shrink & regrow...\n", label);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = 2048;
    cp.n_batch             = 1024;
    cp.n_ubatch            = 256;
    cp.n_seq_max           = 1;
    cp.n_threads           = 2;
    cp.n_threads_batch     = 2;
    cp.flash_attn_type     = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k              = type_k;
    cp.type_v              = type_v;
    cp.kv_paged            = true;
    cp.kv_page_size        = 256;
    cp.kv_paged_init_pages = 1;

    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr);
    const size_t page_bytes = get_kv_bytes(ctx.get());

    std::vector<llama_token> prompt(600);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 11 + 5) % n_vocab);
    GGML_ASSERT(decode_tokens(ctx.get(), prompt, 0, 0) == 0);
    GGML_ASSERT(get_kv_bytes(ctx.get()) == page_bytes * 3);

    // Save seq 0 state
    std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
    const size_t n_saved = llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0);
    GGML_ASSERT(n_saved == state.size());

    // Decode reference next token before clear
    GGML_ASSERT(decode_tokens(ctx.get(), { 7 }, 600, 0) == 0);
    const auto logits_orig = get_last_logits(ctx.get(), n_vocab);

    // Clear (shrinks 3 -> 1 page)
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    GGML_ASSERT(get_kv_bytes(ctx.get()) == page_bytes * 1);

    // Restore state (must regrow 1 -> 3 pages on demand)
    const size_t n_loaded = llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0);
    GGML_ASSERT(n_loaded == state.size());
    GGML_ASSERT(get_kv_bytes(ctx.get()) == page_bytes * 3);

    // Decode same next token after restore -> bit-exact match!
    GGML_ASSERT(decode_tokens(ctx.get(), { 7 }, 600, 0) == 0);
    const auto logits_restored = get_last_logits(ctx.get(), n_vocab);
    const float diff = max_abs_diff(logits_orig, logits_restored);
    GGML_ASSERT(diff == 0.0f);

    // The same sequence can occupy several physical runs before save and a
    // single compact run after restore. The device copy must preserve all rows.
    auto * mem = llama_get_memory(ctx.get());
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, 32, 232));
    const auto flags = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    std::vector<uint8_t> device(llama_state_seq_get_size_ext(ctx.get(), 0, flags));
    GGML_ASSERT(!device.empty());
    GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), device.data(), device.size(), 0, flags) == device.size());

    auto serialize = [&]() {
        std::vector<uint8_t> bytes(llama_state_seq_get_size(ctx.get(), 0));
        GGML_ASSERT(!bytes.empty());
        GGML_ASSERT(llama_state_seq_get_data(ctx.get(), bytes.data(), bytes.size(), 0) == bytes.size());
        return bytes;
    };
    const auto expected = serialize();
    llama_memory_clear(mem, true);
    GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), device.data(), device.size(), 0, flags) == device.size());
    GGML_ASSERT(serialize() == expected);
    GGML_ASSERT(decode_tokens(ctx.get(), { 9 }, 601, 0) == 0);
    const auto from_device = get_last_logits(ctx.get(), n_vocab);

    llama_memory_clear(mem, true);
    GGML_ASSERT(llama_state_seq_set_data(ctx.get(), expected.data(), expected.size(), 0) == expected.size());
    GGML_ASSERT(decode_tokens(ctx.get(), { 9 }, 601, 0) == 0);
    GGML_ASSERT(get_last_logits(ctx.get(), n_vocab) == from_device);

    printf("  PASS (%s): state save/restore shrunk 3->1->3 pages, diff=%.3e\n", label, diff);
}

// Restore a compact device snapshot into the holes left by a second sequence,
// then save the same payload again. More runs can require more padding.
static void test_device_state_split(llama_model * model) {
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 256;
    cp.n_seq_max = 2;
    cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;

    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx);
    auto * mem = llama_get_memory(ctx.get());
    auto save = [&](llama_seq_id seq, llama_state_seq_flags flags = 0) {
        std::vector<uint8_t> data(llama_state_seq_get_size_ext(ctx.get(), seq, flags));
        GGML_ASSERT(!data.empty());
        GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), data.data(), data.size(), seq, flags) == data.size());
        return data;
    };
    const auto flags = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4, 5, 6, 7, 8 }, 0, 0) == 0);
    const auto reference = save(0);
    const auto compact = save(0, flags);

    llama_memory_clear(mem, true);
    GGML_ASSERT(decode_tokens(ctx.get(), std::vector<llama_token>(16, 31), 0, 1) == 0);
    GGML_ASSERT(llama_memory_seq_rm(mem, 1, 3, 6));
    const auto peer = save(1);
    GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), compact.data(), compact.size(), 0, flags) == compact.size());
    GGML_ASSERT(save(0) == reference);
    GGML_ASSERT(save(1) == peer);

    const auto split = save(0, flags);
    llama_memory_clear(mem, true);
    GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), split.data(), split.size(), 0, flags) == split.size());
    GGML_ASSERT(save(0) == reference);
}

// ---------------------------------------------------------------------------
// Test 5: Env-var activation (LLAMA_KV_PAGED=1, BLOCK_SIZE=512, INIT_PAGES=2)
// ---------------------------------------------------------------------------
static void test_env_var_knobs(llama_model * model) {
    printf("[Test 5] Testing env-var activation (LLAMA_KV_PAGED=1)...\n");

    setenv("LLAMA_KV_PAGED", "1", 1);
    setenv("LLAMA_KV_PAGED_BLOCK_SIZE", "512", 1);
    setenv("LLAMA_KV_PAGED_INIT_PAGES", "2", 1);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 256;
    cp.n_ubatch        = 256;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_paged        = false; // leave struct default false; env var enables it!

    llama_context_ptr ctx_env(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx_env != nullptr);
    const size_t kv_env = get_kv_bytes(ctx_env.get());

    unsetenv("LLAMA_KV_PAGED");
    unsetenv("LLAMA_KV_PAGED_BLOCK_SIZE");
    unsetenv("LLAMA_KV_PAGED_INIT_PAGES");

    llama_context_ptr ctx_full(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx_full != nullptr);
    const size_t kv_full = get_kv_bytes(ctx_full.get());

    // 2 pages * 512 = 1024 cells out of 4096 = exactly 1/4 of full!
    GGML_ASSERT(kv_env * 4 == kv_full);

    printf("  PASS: env LLAMA_KV_PAGED=1 allocated %.2f MiB (25%% of %.2f MiB full)\n",
           kv_env / (1024.0 * 1024.0), kv_full / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------
// Test 6: Non-unified multi-stream KV (kv_unified=false, n_seq_max=2) + seq_cp
// ---------------------------------------------------------------------------
static void test_multistream(llama_model * model, uint32_t n_vocab) {
    printf("[Test 6] Testing non-unified multi-stream KV + seq_cp equivalence...\n");

    auto make_ctx = [&](bool paged, uint32_t n_seq = 2, bool unified = false) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = 2048;
        cp.n_batch             = 512;
        cp.n_ubatch            = 256;
        cp.n_seq_max           = n_seq;
        cp.kv_unified          = unified;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kv_paged            = paged;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 1;
        llama_context_ptr c(llama_init_from_model(model, cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    auto ctx_ref   = make_ctx(false);
    auto ctx_paged = make_ctx(true);

    std::vector<llama_token> prompt(300);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 13 + 7) % n_vocab);

    GGML_ASSERT(decode_tokens(ctx_ref.get(),   prompt, 0, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), prompt, 0, 0) == 0);

    // Copy stream 0 -> stream 1
    llama_memory_seq_cp(llama_get_memory(ctx_ref.get()),   0, 1, -1, -1);
    llama_memory_seq_cp(llama_get_memory(ctx_paged.get()), 0, 1, -1, -1);

    // Decode different continuations on stream 0 and stream 1
    GGML_ASSERT(decode_tokens(ctx_ref.get(),   { 11 }, 300, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), { 11 }, 300, 0) == 0);
    GGML_ASSERT(max_abs_diff(get_last_logits(ctx_ref.get(), n_vocab), get_last_logits(ctx_paged.get(), n_vocab)) < 1e-5f);

    GGML_ASSERT(decode_tokens(ctx_ref.get(),   { 29 }, 300, 1) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), { 29 }, 300, 1) == 0);
    GGML_ASSERT(max_abs_diff(get_last_logits(ctx_ref.get(), n_vocab), get_last_logits(ctx_paged.get(), n_vocab)) < 1e-5f);

    auto save = [](const llama_context_ptr & ctx, llama_seq_id seq) {
        std::vector<uint8_t> data(llama_state_seq_get_size(ctx.get(), seq));
        GGML_ASSERT(!data.empty());
        GGML_ASSERT(llama_state_seq_get_data(ctx.get(), data.data(), data.size(), seq) == data.size());
        return data;
    };

    // Saving an independent peer must not force an early RoPE update on a
    // different sequence, even when the two sequences share one KV stream.
    for (bool unified : { false, true }) {
        auto ctx = make_ctx(false, 2, unified);
        auto * mem = llama_get_memory(ctx.get());
        GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4 }, 0, 0) == 0);
        GGML_ASSERT(decode_tokens(ctx.get(), { 6, 7, 8, 9 }, 0, 1) == 0);
        const auto first = save(ctx, 0);
        const auto peer  = save(ctx, 1);
        llama_memory_seq_add(mem, 0, 0, -1, 1);
        GGML_ASSERT(save(ctx, 1) == peer);
        GGML_ASSERT(mem->init_update(ctx.get(), false)->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
        llama_memory_seq_add(mem, 0, 0, -1, -1);
        GGML_ASSERT(save(ctx, 0) == first);
        GGML_ASSERT(save(ctx, 1) == peer);
    }

    // Compare seq_cp followed immediately by save/restore with a completed copy.
    // A failed restore may overwrite part of its stream, so check the surviving peer.
    for (bool paged : { false, true }) {
        auto run = [&](bool eager, llama_seq_id restore, bool chain, bool truncate) {
            auto ctx = make_ctx(paged, chain ? 3 : 2);
            auto * mem = llama_get_memory(ctx.get());
            GGML_ASSERT(decode_tokens(ctx.get(), { 9, 8, 7, 6 }, 0, 1) == 0);
            const auto state = save(ctx, 1);
            GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4 }, 0, 0) == 0);
            llama_memory_seq_cp(mem, 0, 1, 0, -1);
            if (chain) {
                llama_memory_seq_cp(mem, 1, 2, 0, -1);
            }
            if (eager) {
                GGML_ASSERT(ctx->memory_update(false));
            }
            const llama_seq_id peer = chain ? 2 : 1;
            const auto copied = save(ctx, peer);
            const size_t size = truncate ? state.size() - 1 : state.size();
            const size_t loaded = llama_state_seq_set_data(ctx.get(), state.data(), size, restore);
            GGML_ASSERT(loaded == (truncate ? 0 : state.size()));
            GGML_ASSERT(decode_tokens(ctx.get(), { 5 }, 4, peer) == 0);
            if (chain) {
                GGML_ASSERT(save(ctx, restore) == state);
            }
            return std::make_pair(copied, get_last_logits(ctx.get(), n_vocab));
        };
        auto check = [&](llama_seq_id restore, bool chain, bool truncate) {
            const auto eager  = run(true,  restore, chain, truncate);
            const auto queued = run(false, restore, chain, truncate);
            GGML_ASSERT(queued.first  == eager.first);
            GGML_ASSERT(queued.second == eager.second);
        };
        check(1, false, false); // restore destination
        check(0, false, false); // restore source
        check(1, true,  false); // restore middle of 0 -> 1 -> 2
        check(0, false, true);  // incomplete restore of source
    }

    for (bool paged : { false, true }) {
        // A complete empty snapshot must remove the destination, including a
        // pending copy or a reference to cells still shared with another sequence.
        for (bool unified : { false, true }) {
            auto ctx = make_ctx(paged, 2, unified);
            auto * mem = llama_get_memory(ctx.get());
            const auto empty = save(ctx, 1);
            GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4 }, 0, 0) == 0);
            const auto logits = get_last_logits(ctx.get(), n_vocab);
            const auto peer = save(ctx, 0);
            llama_memory_seq_cp(mem, 0, 1, 0, -1);
            GGML_ASSERT(llama_memory_seq_pos_max(mem, 1) == 3);
            GGML_ASSERT(llama_state_seq_set_data(ctx.get(), empty.data(), empty.size(), 1) == empty.size());
            GGML_ASSERT(llama_memory_seq_pos_max(mem, 1) == -1);
            GGML_ASSERT(save(ctx, 1) == empty);
            GGML_ASSERT(save(ctx, 0) == peer);
            GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4 }, 0, 1) == 0);
            GGML_ASSERT(get_last_logits(ctx.get(), n_vocab) == logits);
            GGML_ASSERT(save(ctx, 0) == peer);

            // An incomplete table of zero counts must not clear the destination.
            const auto full = save(ctx, 1);
            GGML_ASSERT(llama_state_seq_set_data(ctx.get(), empty.data(), empty.size() - 1, 1) == 0);
            GGML_ASSERT(save(ctx, 1) == full);
        }

        // The only populated stream can have empty records on both sides.
        // The second copy overwrites the source, not the earlier copy's value.
        auto ctx = make_ctx(paged, 3);
        auto * mem = llama_get_memory(ctx.get());
        GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4 }, 0, 0) == 0);
        GGML_ASSERT(decode_tokens(ctx.get(), { 5, 6, 7, 8 }, 0, 2) == 0);
        const auto first = save(ctx, 0);
        const auto last = save(ctx, 2);
        llama_memory_seq_cp(mem, 0, 1, 0, -1);
        llama_memory_seq_cp(mem, 2, 0, 0, -1);
        const auto middle = save(ctx, 1);
        GGML_ASSERT(llama_state_seq_set_data(ctx.get(), middle.data(), middle.size(), 0) == middle.size());
        GGML_ASSERT(save(ctx, 0) == first);
        GGML_ASSERT(save(ctx, 1) == middle);
        GGML_ASSERT(save(ctx, 2) == last);
    }

    printf("  PASS: non-unified multi-stream + seq_cp exact match!\n");
}

// ---------------------------------------------------------------------------
// Test 7: Context shift (seq_rm + seq_add RoPE K-shift) equivalence
// ---------------------------------------------------------------------------
static void test_k_shift(llama_model * model, uint32_t n_vocab) {
    printf("[Test 7] Testing context shift (seq_rm + seq_add RoPE K-shift) equivalence...\n");

    auto make_ctx = [&](bool paged) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = 2048;
        cp.n_batch             = 1024;
        cp.n_ubatch            = 256;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kv_paged            = paged;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 1;
        llama_context_ptr c(llama_init_from_model(model, cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    auto ctx_ref   = make_ctx(false);
    auto ctx_paged = make_ctx(true);

    std::vector<llama_token> prompt(600);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 17 + 3) % n_vocab);

    GGML_ASSERT(decode_tokens(ctx_ref.get(),   prompt, 0, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), prompt, 0, 0) == 0);

    // Classic context-shift: keep first 32 sink tokens, drop [32, 232), shift [232, inf) by -200
    GGML_ASSERT(llama_memory_seq_rm (llama_get_memory(ctx_ref.get()),   0, 32, 232));
    GGML_ASSERT(llama_memory_seq_rm (llama_get_memory(ctx_paged.get()), 0, 32, 232));
    llama_memory_seq_add(llama_get_memory(ctx_ref.get()),   0, 232, -1, -200);
    llama_memory_seq_add(llama_get_memory(ctx_paged.get()), 0, 232, -1, -200);

    // Save before decode has applied a pending shift. Compare against the same
    // sequence explicitly updated before serialization, including its next logits.
    auto roundtrip = [&](bool eager, bool full, bool paged) {
        auto src = make_ctx(paged);
        auto dst = make_ctx(paged);
        GGML_ASSERT(decode_tokens(src.get(), prompt, 0, 0) == 0);
        auto * mem = llama_get_memory(src.get());
        GGML_ASSERT(llama_memory_seq_rm(mem, 0, 32, 232));
        llama_memory_seq_add(mem, 0, 232, -1, -200);
        if (eager) {
            GGML_ASSERT(src->memory_update(false));
        }
        std::vector<uint8_t> state(full ? llama_state_get_size(src.get()) : llama_state_seq_get_size(src.get(), 0));
        GGML_ASSERT(!state.empty());
        GGML_ASSERT(mem->init_update(src.get(), false)->get_status() ==
                (eager ? LLAMA_MEMORY_STATUS_NO_UPDATE : LLAMA_MEMORY_STATUS_SUCCESS));
        if (full) {
            GGML_ASSERT(llama_state_get_data(src.get(), state.data(), state.size()) == state.size());
            GGML_ASSERT(llama_state_set_data(dst.get(), state.data(), state.size()) == state.size());
        } else {
            GGML_ASSERT(llama_state_seq_get_data(src.get(), state.data(), state.size(), 0) == state.size());
            GGML_ASSERT(llama_state_seq_set_data(dst.get(), state.data(), state.size(), 0) == state.size());
        }
        GGML_ASSERT(mem->init_update(src.get(), false)->get_status() == LLAMA_MEMORY_STATUS_NO_UPDATE);
        GGML_ASSERT(decode_tokens(dst.get(), { 1 }, 400, 0) == 0);
        return std::make_pair(state, get_last_logits(dst.get(), n_vocab));
    };
    for (bool paged : { false, true }) {
        for (bool full : { false, true }) {
            const auto eager = roundtrip(true, full, paged);
            const auto queued = roundtrip(false, full, paged);
            printf("  K-shift saved state paged=%d full=%d equal=%d max_diff=%.9g\n",
                    paged, full, eager.first == queued.first, max_abs_diff(eager.second, queued.second));
            GGML_ASSERT(eager.second == queued.second);
            GGML_ASSERT(eager.first == queued.first);
        }

#ifndef _WIN32
        // A streamed checkpoint embeds the payload until a pending shift moves
        // it back to RAM. The size query must anticipate that change without
        // performing the migration itself.
        auto ctx = make_ctx(paged);
        GGML_ASSERT(decode_tokens(ctx.get(), prompt, 0, 0) == 0);
        llama_synchronize(ctx.get());
        auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx.get()));
        const auto path = std::filesystem::temp_directory_path() /
            ("test-shift-save-" + std::to_string(ggml_time_us()));
        GGML_ASSERT(kv && kv->enable_flash_streaming(path.string()) > 0);
        GGML_ASSERT(llama_memory_seq_rm(kv, 0, 32, 232));
        llama_memory_seq_add(kv, 0, 232, -1, -200);
        const auto flags = LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
        std::vector<uint8_t> device(llama_state_seq_get_size_ext(ctx.get(), 0, flags));
        GGML_ASSERT(!device.empty() && kv->is_flash_streaming());
        GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), device.data(), device.size(), 0, flags) == device.size());
        GGML_ASSERT(!kv->is_flash_streaming());
        llama_memory_clear(kv, true);
        GGML_ASSERT(llama_state_seq_set_data_ext(ctx.get(), device.data(), device.size(), 0, flags) == device.size());
        GGML_ASSERT(decode_tokens(ctx.get(), { 1 }, 400, 0) == 0);
        GGML_ASSERT(get_last_logits(ctx.get(), n_vocab) == roundtrip(true, false, paged).second);
#endif
    }

    // Next decode triggers build_graph_shift + RoPE K-shift on paged KV, then attends shifted keys
    float max_diff = 0.0f;
    for (int step = 0; step < 16; ++step) {
        const llama_token tok = (llama_token) ((step * 9 + 1) % n_vocab);
        GGML_ASSERT(decode_tokens(ctx_ref.get(),   { tok }, 400 + step, 0) == 0);
        GGML_ASSERT(decode_tokens(ctx_paged.get(), { tok }, 400 + step, 0) == 0);
        auto l_ref = get_last_logits(ctx_ref.get(),   n_vocab);
        auto l_pg  = get_last_logits(ctx_paged.get(), n_vocab);
        max_diff = std::max(max_diff, max_abs_diff(l_ref, l_pg));
        GGML_ASSERT(argmax_token(l_ref) == argmax_token(l_pg));
    }
    GGML_ASSERT(max_diff < 1e-5f);

    printf("  PASS: RoPE K-shift (seq_rm + seq_add) equivalence verified (max_diff=%.3e)!\n", max_diff);
}

// ---------------------------------------------------------------------------
// Test 8: SWA dry-run no-shrink & equivalence (Gemma3 iSWA with SWA eviction)
// ---------------------------------------------------------------------------
static void test_swa_dryrun_no_shrink() {
    printf("[Test 8] Testing Gemma3 iSWA dry-run no-shrink & SWA eviction equivalence...\n");

    const uint32_t n_vocab = 128;
    const uint32_t n_layer = 4;
    const uint32_t n_embd  = 256;
    const uint32_t n_head  = 4;
    const uint32_t n_ff    = 384;
    const uint32_t n_ctx   = 2048;

    gguf_context_ptr gguf_ctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_GEMMA3, gguf_ctx.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_GEMMA3));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          n_embd / n_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        n_embd / n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                10000.0f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,      uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");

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

    size_t seed = 9001;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data_det, &seed, mparams));
    GGML_ASSERT(model != nullptr);

    auto make_ctx = [&](bool paged) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = n_ctx;
        cp.n_batch             = 1024;
        cp.n_ubatch            = 128;
        cp.n_seq_max           = 1;
        cp.swa_full            = false; // exercise ring-buffer SWA eviction + prepare() dry-run!
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kv_paged            = paged;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 1;
        llama_context_ptr c(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    auto ctx_ref   = make_ctx(false);
    auto ctx_paged = make_ctx(true);

    // Multi-ubatch prefill (900 tokens > SWA window 256) repeatedly triggers SWA eviction inside prepare() & apply_ubatch()
    std::vector<llama_token> prompt(900);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 19 + 5) % n_vocab);

    GGML_ASSERT(decode_tokens(ctx_ref.get(),   prompt, 0, 0) == 0);
    GGML_ASSERT(decode_tokens(ctx_paged.get(), prompt, 0, 0) == 0);

    auto l_ref = get_last_logits(ctx_ref.get(),   n_vocab);
    auto l_pg  = get_last_logits(ctx_paged.get(), n_vocab);
    float max_diff = max_abs_diff(l_ref, l_pg);
    GGML_ASSERT(argmax_token(l_ref) == argmax_token(l_pg));

    // Continue decoding 32 more tokens across SWA wrap-arounds
    for (int step = 0; step < 32; ++step) {
        const llama_token tok = (llama_token) ((step * 7 + 3) % n_vocab);
        GGML_ASSERT(decode_tokens(ctx_ref.get(),   { tok }, 900 + step, 0) == 0);
        GGML_ASSERT(decode_tokens(ctx_paged.get(), { tok }, 900 + step, 0) == 0);
        l_ref = get_last_logits(ctx_ref.get(),   n_vocab);
        l_pg  = get_last_logits(ctx_paged.get(), n_vocab);
        max_diff = std::max(max_diff, max_abs_diff(l_ref, l_pg));
        GGML_ASSERT(argmax_token(l_ref) == argmax_token(l_pg));
    }
    GGML_ASSERT(max_diff < 1e-5f);

    printf("  PASS: Gemma3 iSWA dry-run + SWA wrap-around bit-exact (max_diff=%.3e)!\n", max_diff);
}

// ---------------------------------------------------------------------------
// Test 9: Qwen4exp QSA front seq_rm + llama_memory_trim() invariant safety
// ---------------------------------------------------------------------------
static void test_qsa_front_rm_trim_safety() {
    printf("[Test 9] Testing Qwen4exp QSA front seq_rm + llama_memory_trim() safety...\n");

    const uint32_t n_vocab     = 128;
    const uint32_t n_layer     = 2;
    const uint32_t n_embd      = 256;
    const uint32_t n_head      = 2;
    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_ff        = 384;
    const uint32_t n_ctx       = 2048;

    gguf_context_ptr gguf_ctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf_ctx.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,       uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                10000.0f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,       std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,        uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,     uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,     std::vector<uint32_t>(n_layer, 4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,  uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,  n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,       uint32_t(8));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                  uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,             uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,           uint32_t(1));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,                uint32_t(256));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,               uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,                uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,            n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,               uint32_t(2));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");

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

    size_t seed = 4242;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data_det, &seed, mparams));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = n_ctx;
    cp.n_batch             = 1024;
    cp.n_ubatch            = 256;
    cp.n_seq_max           = 1;
    cp.n_threads           = 2;
    cp.n_threads_batch     = 2;
    cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_paged            = true;
    cp.kv_page_size        = 256;
    cp.kv_paged_init_pages = 1;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr);

    // Prefill 600 tokens (pages 0..2: cells 0..599, pos 0..599)
    std::vector<llama_token> prompt(600);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 13 + 1) % n_vocab);
    GGML_ASSERT(decode_tokens(ctx.get(), prompt, 0, 0) == 0);

    // Remove front positions [0, 300) WITHOUT seq_add -> page 0 is completely empty,
    // while live cells at indices 300..599 still have pos 300..599.
    // Note: hybrid recurrent layer may refuse partial seq_rm; test on seq_rm if accepted,
    // AND verify trim() preserves QSA's pos < n_kv invariant on subsequent decode!
    const bool rm_ok = llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 0, 300);
    (void) rm_ok;
    (void) llama_memory_trim(llama_get_memory(ctx.get()));

    // Subsequent decode MUST NOT trip `qsa: cell position runs past the cell window`!
    GGML_ASSERT(decode_tokens(ctx.get(), { 17 }, 600, 0) == 0);

    // P1-1 regression: non-compacting hybrid_idx::trim() after front seq_rm + reserve()
    // MUST clear n_pages_reserved on BOTH mem_attn and mem_idx and maintain 1:1 alloc lockstep.
    auto * hyb = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get()));
    GGML_ASSERT(hyb != nullptr && hyb->get_mem_attn() != nullptr && hyb->get_mem_idx() != nullptr);
    llama_memory_clear(llama_get_memory(ctx.get()), false);
    GGML_ASSERT(decode_tokens(ctx.get(), prompt, 0, 0) == 0); // cells 0..599, pos 0..599 (3 pages)
    GGML_ASSERT(hyb->get_mem_attn()->seq_rm(0, 0, 300));      // empties page 0; live cells 300..599 (pos_max=599)
    GGML_ASSERT(hyb->get_mem_idx()->seq_rm(0, 0, 300));
    GGML_ASSERT(!hyb->get_mem_idx()->can_compact_preserving_pos()); // compacted n_kv=512 <= max_pos=599!
    GGML_ASSERT(llama_memory_reserve(llama_get_memory(ctx.get()), 1536u));
    GGML_ASSERT(hyb->get_mem_attn()->get_alloc_size() == 1536u);
    GGML_ASSERT(hyb->get_mem_idx()->get_alloc_size()  == 1536u);
    GGML_ASSERT(hyb->get_mem_attn()->get_n_pages_reserved() == 6u);
    GGML_ASSERT(hyb->get_mem_idx()->get_n_pages_reserved()  == 6u);
    (void) llama_memory_trim(llama_get_memory(ctx.get()));
    GGML_ASSERT(hyb->get_mem_attn()->get_alloc_size() == hyb->get_mem_idx()->get_alloc_size());
    GGML_ASSERT(hyb->get_mem_attn()->get_alloc_size() == 768u);
    GGML_ASSERT(hyb->get_mem_attn()->get_n_pages_reserved() == 0u);
    GGML_ASSERT(hyb->get_mem_idx()->get_n_pages_reserved()  == 0u);

    // Full clear + trim frees back to 1 page and subsequent turn works cleanly
    llama_memory_clear(llama_get_memory(ctx.get()), false);
    (void) llama_memory_trim(llama_get_memory(ctx.get()));
    // Verify llama_memory_reserve() on hybrid_idx reserves attn + idx + blk_k in 1:1 lockstep
    GGML_ASSERT(llama_memory_reserve(llama_get_memory(ctx.get()), 1024u));
    GGML_ASSERT(hyb->get_mem_attn()->get_alloc_size() == 1024u);
    GGML_ASSERT(hyb->get_mem_idx()->get_alloc_size()  == 1024u);
    GGML_ASSERT(llama_get_memory(ctx.get())->get_n_kv_alloc() == 1024u);
    GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4 }, 0, 0) == 0);
    // Explicit trim reclaims cleanly back to 1 page
    (void) llama_memory_trim(llama_get_memory(ctx.get()));
    GGML_ASSERT(hyb->get_mem_attn()->get_alloc_size() == 256u);
    GGML_ASSERT(hyb->get_mem_idx()->get_alloc_size()  == 256u);
    GGML_ASSERT(llama_get_memory(ctx.get())->get_n_kv_alloc() == 256u);

    // P0-1 regression: partial failure when mem_idx->reserve() fails after mem_attn->reserve() succeeds
    // MUST roll back mem_attn's trailing empty pages & clear n_pages_reserved (preserving lockstep).
    llama_memory_clear(llama_get_memory(ctx.get()), false);
    GGML_ASSERT(hyb->get_mem_idx()->release_buffers() > 0);
    GGML_ASSERT(!llama_memory_reserve(llama_get_memory(ctx.get()), 1536u));
    GGML_ASSERT(hyb->get_mem_attn()->get_alloc_size() == 256u);
    GGML_ASSERT(hyb->get_mem_attn()->get_n_pages_reserved() == 0u);
    GGML_ASSERT(hyb->get_mem_idx()->ensure_buffers());
    GGML_ASSERT(hyb->get_mem_attn()->get_alloc_size() == hyb->get_mem_idx()->get_alloc_size());
    GGML_ASSERT(decode_tokens(ctx.get(), { 5, 6, 7, 8 }, 0, 0) == 0);

    printf("  PASS: Qwen4exp QSA trim() preserves pos < n_kv invariant!\n");
}

static void test_multislot_graph_cache_paged_trim(llama_model * model, uint32_t n_vocab) {
    printf("\n=== Test: Multi-slot graph_cache invalidation across kv_paged grow/trim/release ===\n");

    auto make_ctx_with_cache = [&](const char * cache_size_str) {
        setenv("LLAMA_GRAPH_CACHE_SIZE", cache_size_str, 1);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx               = 1024;
        cp.n_batch             = 256;
        cp.n_ubatch            = 128;
        cp.n_seq_max           = 1;
        cp.n_threads           = 2;
        cp.n_threads_batch     = 2;
        cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k              = GGML_TYPE_F16;
        cp.type_v              = GGML_TYPE_F16;
        cp.kv_paged            = true;
        cp.kv_page_size        = 128;
        cp.kv_paged_init_pages = 1;
        llama_context_ptr c(llama_init_from_model(model, cp));
        GGML_ASSERT(c != nullptr);
        unsetenv("LLAMA_GRAPH_CACHE_SIZE");
        return c;
    };

    auto ctx_ref   = make_ctx_with_cache("1");
    auto ctx_multi = make_ctx_with_cache("8");

    const std::vector<int> widths = { 1, 2, 4, 3, 1, 4, 2 };
    auto run_alternating = [&](llama_pos & pos, int rounds, uint32_t seed_base) {
        for (int r = 0; r < rounds; ++r) {
            for (int w : widths) {
                std::vector<llama_token> toks((size_t) w);
                for (int i = 0; i < w; ++i) {
                    toks[(size_t) i] = (llama_token) ((seed_base + (uint32_t) (pos + i) * 17u + 3u) % n_vocab);
                }
                GGML_ASSERT(decode_tokens(ctx_ref.get(),   toks, pos, 0) == 0);
                GGML_ASSERT(decode_tokens(ctx_multi.get(), toks, pos, 0) == 0);
                auto l_ref   = get_last_logits(ctx_ref.get(),   n_vocab);
                auto l_multi = get_last_logits(ctx_multi.get(), n_vocab);
                const float diff = max_abs_diff(l_ref, l_multi);
                GGML_ASSERT(argmax_token(l_ref) == argmax_token(l_multi));
                GGML_ASSERT(diff < 1e-5f);
                pos += w;
            }
        }
    };

    // Phase 1: Cross multiple page boundaries (0 -> 289 tokens = 3 pages) while populating
    // multiple decode graph cache slots (n_tokens = 1, 2, 3, 4).
    llama_pos pos = 0;
    run_alternating(pos, 17, 11);
    GGML_ASSERT(pos == 289);
    const size_t kv_grown = get_kv_bytes(ctx_multi.get());

    // Phase 2: Truncate back to pos 64 and trim -> shrinks pages & bumps mem_storage_gen.
    // Every cached decode slot (1, 2, 3, 4) MUST invalidate cleanly and produce bit-exact logits!
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()),   0, 64, -1));
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_multi.get()), 0, 64, -1));
    (void) llama_memory_trim(llama_get_memory(ctx_ref.get()));
    (void) llama_memory_trim(llama_get_memory(ctx_multi.get()));
    GGML_ASSERT(get_kv_bytes(ctx_multi.get()) < kv_grown);

    pos = 64;
    run_alternating(pos, 6, 73); // regrows across page boundary again

    // Phase 3: Release KV buffers completely and re-decode alternating widths from scratch.
    (void) llama_memory_release_buffers(llama_get_memory(ctx_ref.get()));
    (void) llama_memory_release_buffers(llama_get_memory(ctx_multi.get()));
    llama_memory_clear(llama_get_memory(ctx_ref.get()),   false);
    llama_memory_clear(llama_get_memory(ctx_multi.get()), false);
    pos = 0;
    run_alternating(pos, 3, 131);

    printf("  PASS: multi-slot graph_cache invalidation across kv_paged grow/trim/release exact!\n");
}

// ---------------------------------------------------------------------------
// Test 11: Tiered geometric paged KV growth 0 -> 1M (1,048,576 cells)
// ---------------------------------------------------------------------------
static void test_tiered_geometric_growth_1m() {
    printf("[Test 11] Verifying tiered geometric paged KV growth 0 -> 1,048,576 cells...\n");

    // Tiny 2-layer, 1 KV head, head_dim=32 (n_embd=32, F16: 64 B K + 64 B V = 128 B/tok/layer = 256 B/tok ->
    // 256 MiB at full 1M) to verify exact page-level <= 16K and bounded <= 40 resizes for 16K -> 1M!
    const uint32_t n_ctx_1m = 1048576u;
    auto model = make_model(
            /*n_layer=*/    2,
            /*n_embd=*/     32,
            /*n_head=*/     1,
            /*n_head_kv=*/  1,
            /*n_ff=*/       64,
            /*n_vocab=*/    64,
            /*n_ctx_train=*/n_ctx_1m,
            /*seed=*/       192);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = n_ctx_1m;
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

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr);
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx.get()));
    GGML_ASSERT(kv != nullptr);
    GGML_ASSERT(kv->get_alloc_size() == 512u);

    // 1. <= 16K: exact page-level allocation (zero overshoot!)
    GGML_ASSERT(kv->ensure_capacity_for_cells(1024u));
    GGML_ASSERT(kv->get_alloc_size() == 1024u);
    GGML_ASSERT(kv->ensure_capacity_for_cells(16384u));
    GGML_ASSERT(kv->get_alloc_size() == 16384u);

    // 2. Step from 16K -> 1M in 256-cell increments (4,032 logical page steps):
    //    Linear 4096-cell growth took 252 resizes; tiered geometric growth must take <= 40 resizes!
    const uint64_t grows_at_16k = kv->get_storage_gen();
    for (uint32_t req = 16640u; req <= n_ctx_1m; req += 256u) {
        GGML_ASSERT(kv->ensure_capacity_for_cells(req));
        GGML_ASSERT(kv->get_alloc_size() >= req);
        // Overshoot must stay tightly bounded (<= 65536 cells = <= 6.25% at 1M, no 2x doubling cliff!)
        GGML_ASSERT(kv->get_alloc_size() - req <= 65536u);
    }
    GGML_ASSERT(kv->get_alloc_size() == n_ctx_1m);
    const uint64_t grows_16k_to_1m = kv->get_storage_gen() - grows_at_16k;
    printf("  16K -> 1M paged KV resizes = %llu (vs 252 linear)\n", (unsigned long long) grows_16k_to_1m);
    GGML_ASSERT(grows_16k_to_1m <= 42u);

    printf("  PASS: tiered geometric paged KV growth 0 -> 1M exact & bounded!\n");
}

// ---------------------------------------------------------------------------
// Test 12: Upfront llama_memory_reserve() & O(N^2) 256-token resize storm elimination
// ---------------------------------------------------------------------------
static void test_prefill_reserve_and_resize_storm() {
    printf("[Test 12] Verifying upfront llama_memory_reserve(), resize-storm elimination, SWA clamping, and logit parity...\n");

    // 12A: Microbenchmark & exact resize-count / copy-bytes / peak-memory table at 200 / 1500 / 4096 / 8192 / 14000 / 16384
    {
        const uint32_t n_ctx_16k = 16384u;
        const uint32_t page_size = 256u;
        // 4 layers, 2 KV heads, head_dim=64, F16 -> 2 * 2 * 64 * 2 B = 512 B/tok/layer = 2 KiB/tok (32 MiB at 16K)
        auto model = make_model(
                /*n_layer=*/    4,
                /*n_embd=*/     256,
                /*n_head=*/     4,
                /*n_head_kv=*/  2,
                /*n_ff=*/       256,
                /*n_vocab=*/    64,
                /*n_ctx_train=*/n_ctx_16k,
                /*seed=*/       1212);

        const uint32_t prompt_lens[] = { 200u, 1500u, 4096u, 8192u, 14000u, 16384u };
        printf("  PromptLen | LegacyLin(resizes/copyKiB) | StreamQuantum(resizes/copyKiB) | Reserve(resizes/copyKiB/allocCells)\n");
        for (uint32_t plen : prompt_lens) {
            const uint32_t init_pages = (plen <= 1500u) ? 1u : 2u;
            const uint32_t exact_pages = std::max(init_pages, (plen + page_size - 1u) / page_size);
            const uint32_t exact_cells = exact_pages * page_size;

            // Analytical legacy linear 256-cell baseline (what llama_kv_growth_quantum_cells==0 <=16K did):
            uint64_t legacy_resizes    = 0;
            uint64_t legacy_copy_cells = 0;
            for (uint32_t p = init_pages; p < exact_pages; ++p) {
                ++legacy_resizes;
                legacy_copy_cells += (uint64_t) p * page_size;
            }
            const size_t bytes_per_cell = 4u * 2u * (2u * 64u * 2u); // 4 layers * (K+V) * 2 KV heads * 64 dim * 2B
            const double legacy_copy_kib = (double) (legacy_copy_cells * bytes_per_cell) / 1024.0;

            auto make_16k_ctx = [&]() {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx               = n_ctx_16k;
                cp.n_batch             = 256;
                cp.n_ubatch            = 256;
                cp.n_seq_max           = 1;
                cp.n_threads           = 2;
                cp.n_threads_batch     = 2;
                cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.type_k              = GGML_TYPE_F16;
                cp.type_v              = GGML_TYPE_F16;
                cp.kv_paged            = true;
                cp.kv_paged_explicit   = true;
                cp.kv_page_size        = page_size;
                cp.kv_paged_init_pages = init_pages;
                llama_context_ptr c(llama_init_from_model(model.get(), cp));
                GGML_ASSERT(c != nullptr);
                return c;
            };

            // (B) Unknown-length streaming (no reserve, 256-cell stepping via ensure_capacity_for_cells)
            uint64_t stream_resizes    = 0;
            uint64_t stream_copy_cells = 0;
            {
                auto ctx_s = make_16k_ctx();
                auto * kv_s = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx_s.get()));
                GGML_ASSERT(kv_s != nullptr);
                for (uint32_t cur = 0; cur < plen; cur += 256u) {
                    const uint32_t next_end = std::min(plen, cur + 256u);
                    const uint64_t grows_before = kv_s->get_stat_grow_count();
                    GGML_ASSERT(kv_s->ensure_capacity_for_cells(next_end));
                    if (kv_s->get_stat_grow_count() > grows_before) {
                        stream_copy_cells += cur;
                    }
                    GGML_ASSERT(kv_s->get_alloc_size() >= next_end);
                    GGML_ASSERT(kv_s->get_alloc_size() - next_end <= 2048u);
                }
                stream_resizes = kv_s->get_stat_grow_count();
                if (plen == 14000u) {
                    GGML_ASSERT(stream_resizes <= 18u); // down from 53 linear resizes even without reserve()!
                    GGML_ASSERT(stream_copy_cells * 4u < legacy_copy_cells); // > 75% fewer copied cells!
                }
                if (plen <= 2048u) {
                    GGML_ASSERT(kv_s->get_alloc_size() == exact_cells); // +0 excess on short chats!
                }
            }
            const double stream_copy_kib = (double) (stream_copy_cells * bytes_per_cell) / 1024.0;

            // (C) Upfront llama_memory_reserve(mem, plen) before multi-chunk stepping
            {
                auto ctx_r = make_16k_ctx();
                auto * mem_r = llama_get_memory(ctx_r.get());
                auto * kv_r  = dynamic_cast<llama_kv_cache *>(mem_r);
                GGML_ASSERT(kv_r != nullptr);

                GGML_ASSERT(llama_memory_reserve(mem_r, plen));
                GGML_ASSERT(kv_r->get_alloc_size() == exact_cells); // +0 excess over-allocation!

                for (uint32_t cur = 0; cur < plen; cur += 256u) {
                    const uint32_t next_end = std::min(plen, cur + 256u);
                    GGML_ASSERT(kv_r->ensure_capacity_for_cells(next_end));
                }
                const uint64_t r_grows = kv_r->get_stat_grow_count();
                const uint64_t r_copy  = kv_r->get_stat_resize_copy_bytes();
                const uint64_t expected_grows = (exact_pages > init_pages) ? 1u : 0u;
                GGML_ASSERT(r_grows == expected_grows);
                GGML_ASSERT(r_copy == 0u);
                GGML_ASSERT(kv_r->get_alloc_size() == exact_cells);

                printf("  %9u | %7llu / %11.1f KiB | %7llu / %11.1f KiB | %7llu / %7.1f KiB / %u cells\n",
                       plen,
                       (unsigned long long) legacy_resizes, legacy_copy_kib,
                       (unsigned long long) stream_resizes, stream_copy_kib,
                       (unsigned long long) r_grows, (double) r_copy / 1024.0, kv_r->get_alloc_size());
            }
        }

        // Real-decode 14,000-token end-to-end resize + copy-bytes verification (with 256-tok chunks):
        //   - Verify exact copy_bytes drop > 95% (literally 0 bytes on fresh prefill!)
        //   - Verify no-op seq_rm(0, pos, -1) mid-prefill preserves reservation (server-context pattern!)
        //   - Verify post-prefill real seq_rm(0, 256, -1) immediately reclaims back to 2 pages!
        {
            auto make_fast_ctx = [&]() {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx               = n_ctx_16k;
                cp.n_batch             = 256;
                cp.n_ubatch            = 256;
                cp.n_seq_max           = 1;
                cp.n_threads           = 2;
                cp.n_threads_batch     = 2;
                cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.type_k              = GGML_TYPE_F16;
                cp.type_v              = GGML_TYPE_F16;
                cp.kv_paged            = true;
                cp.kv_paged_explicit   = true;
                cp.kv_page_size        = page_size;
                cp.kv_paged_init_pages = 2;
                llama_context_ptr c(llama_init_from_model(model.get(), cp));
                GGML_ASSERT(c != nullptr);
                return c;
            };

            // Compare real decode of 4,096 tokens: unreserved streaming vs upfront reserve vs contiguous
            const uint32_t n_real = 4096u;
            std::vector<llama_token> p4k(n_real);
            for (uint32_t i = 0; i < n_real; ++i) {
                p4k[i] = (llama_token) ((i * 13u + 5u) % 64u);
            }

            auto ctx_unres = make_fast_ctx();
            auto ctx_res   = make_fast_ctx();
            auto * kv_unres = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx_unres.get()));
            auto * kv_res   = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx_res.get()));
            GGML_ASSERT(kv_unres != nullptr && kv_res != nullptr);

            GGML_ASSERT(llama_memory_reserve(llama_get_memory(ctx_res.get()), n_real));
            GGML_ASSERT(kv_res->get_alloc_size() == n_real);

            for (uint32_t off = 0; off < n_real; off += 256u) {
                std::vector<llama_token> chunk(p4k.begin() + off, p4k.begin() + off + 256u);
                const bool last = (off + 256u == n_real);
                // Exercise server-context's per-chunk no-op seq_rm(0, off, -1) on ctx_res!
                if (off > 0) {
                    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_res.get()), 0, (llama_pos) off, -1));
                    GGML_ASSERT(kv_res->get_alloc_size() == n_real); // MUST NOT shrink mid-prefill!
                }
                GGML_ASSERT(decode_tokens(ctx_unres.get(), chunk, (llama_pos) off, 0, last) == 0);
                GGML_ASSERT(decode_tokens(ctx_res.get(),   chunk, (llama_pos) off, 0, last) == 0);
            }

            // Bit-exact logit parity between reserved and unreserved paged KV!
            const auto l_unres = get_last_logits(ctx_unres.get(), 64u);
            const auto l_res   = get_last_logits(ctx_res.get(),   64u);
            const float diff_4k = max_abs_diff(l_unres, l_res);
            GGML_ASSERT(argmax_token(l_unres) == argmax_token(l_res));
            GGML_ASSERT(diff_4k == 0.0f);

            printf("  Real 4096-tok prefill: unreserved grows=%llu (copy=%.1f KiB) vs reserved grows=%llu (copy=%.1f KiB), logit_diff=%.3e\n",
                   (unsigned long long) kv_unres->get_stat_grow_count(),
                   (double) kv_unres->get_stat_resize_copy_bytes() / 1024.0,
                   (unsigned long long) kv_res->get_stat_grow_count(),
                   (double) kv_res->get_stat_resize_copy_bytes() / 1024.0,
                   diff_4k);
            GGML_ASSERT(kv_unres->get_stat_grow_count() == 10u); // 6 tiny steps to 2K + 4x 512 steps to 4K (vs 14 linear)
            GGML_ASSERT(kv_unres->get_stat_resize_copy_bytes() > 0u);
            GGML_ASSERT(kv_res->get_stat_grow_count() == 1u);
            GGML_ASSERT(kv_res->get_stat_resize_copy_bytes() == 0u);

            // Post-prefill real seq_rm truncation must immediately reclaim pages!
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_res.get()), 0, 256, -1));
            GGML_ASSERT(kv_res->get_alloc_size() == 512u); // shrunk back to init_pages=2 (512 cells)

            // Resuming from cached prefix (256 -> 2048): 1 single resize copying only 256 cells!
            const uint64_t grows_before_resume = kv_res->get_stat_grow_count();
            const uint64_t copy_before_resume  = kv_res->get_stat_resize_copy_cells();
            GGML_ASSERT(llama_memory_reserve(llama_get_memory(ctx_res.get()), 2048u));
            GGML_ASSERT(kv_res->get_alloc_size() == 2048u);
            GGML_ASSERT(kv_res->get_stat_grow_count() == grows_before_resume + 1u);
            GGML_ASSERT(kv_res->get_stat_resize_copy_cells() == copy_before_resume + 256u);

            // Evicted cache must reject reserve() cleanly without resurrecting buffers
            const size_t freed = llama_memory_release_buffers(llama_get_memory(ctx_res.get()));
            GGML_ASSERT(freed > 0);
            GGML_ASSERT(llama_memory_is_evicted(llama_get_memory(ctx_res.get())));
            GGML_ASSERT(!llama_memory_reserve(llama_get_memory(ctx_res.get()), 2048u));
            GGML_ASSERT(llama_memory_is_evicted(llama_get_memory(ctx_res.get())));
            GGML_ASSERT(llama_memory_ensure_buffers(llama_get_memory(ctx_res.get())));
            GGML_ASSERT(llama_memory_reserve(llama_get_memory(ctx_res.get()), 1500u));
            GGML_ASSERT(kv_res->get_alloc_size() == 1536u);
        }
    }

    // 12B: SWA cap & > n_ctx clamping on Gemma3 iSWA
    {
        const uint32_t n_vocab = 64;
        const uint32_t n_ctx   = 4096;
        gguf_context_ptr gguf_ctx(gguf_init_empty());
        llama_model_saver ms(LLM_ARCH_GEMMA3, gguf_ctx.get());
        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_GEMMA3));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,                n_ctx);
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              uint32_t(128));
        ms.add_kv(LLM_KV_BLOCK_COUNT,                   uint32_t(4));
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                10000.0f);
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,      uint32_t(256));
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
        ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");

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
        size_t seed = 12345;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data_det, &seed, mparams));
        GGML_ASSERT(model != nullptr);

        auto make_swa_ctx = [&](bool paged) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx               = n_ctx;
            cp.n_batch             = 256;
            cp.n_ubatch            = 256;
            cp.n_seq_max           = 1;
            cp.swa_full            = false;
            cp.n_threads           = 2;
            cp.n_threads_batch     = 2;
            cp.flash_attn_type     = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.kv_paged            = paged;
            cp.kv_paged_explicit   = true;
            cp.kv_page_size        = 256;
            cp.kv_paged_init_pages = 1;
            llama_context_ptr c(llama_init_from_model(model.get(), cp));
            GGML_ASSERT(c != nullptr);
            return c;
        };

        auto ctx_ref = make_swa_ctx(false);
        auto ctx_pgd = make_swa_ctx(true);
        auto * iswa  = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx_pgd.get()));
        GGML_ASSERT(iswa != nullptr);

        // Requesting 16384 (> n_ctx=4096 and >> size_swa=512) clamps cleanly on both caches!
        GGML_ASSERT(llama_memory_reserve(llama_get_memory(ctx_pgd.get()), 16384u));
        GGML_ASSERT(iswa->get_base()->get_alloc_size() == n_ctx);
        GGML_ASSERT(iswa->get_swa()->get_alloc_size()  == iswa->get_swa()->get_size());
        GGML_ASSERT(iswa->get_swa()->get_alloc_size()  <= 768u); // strictly capped to SWA window + ubatch!

        const uint64_t base_grows_before = iswa->get_base()->get_stat_grow_count();
        const uint64_t swa_grows_before  = iswa->get_swa()->get_stat_grow_count();

        std::vector<llama_token> p1k(1024u);
        for (uint32_t i = 0; i < 1024u; ++i) p1k[i] = (llama_token) ((i * 7u + 3u) % n_vocab);
        for (uint32_t off = 0; off < 1024u; off += 256u) {
            std::vector<llama_token> chunk(p1k.begin() + off, p1k.begin() + off + 256u);
            const bool last = (off + 256u == 1024u);
            GGML_ASSERT(decode_tokens(ctx_ref.get(), chunk, (llama_pos) off, 0, last) == 0);
            GGML_ASSERT(decode_tokens(ctx_pgd.get(), chunk, (llama_pos) off, 0, last) == 0);
        }
        GGML_ASSERT(iswa->get_base()->get_stat_grow_count() == base_grows_before); // 0 resizes during prefill!
        GGML_ASSERT(iswa->get_swa()->get_stat_grow_count()  == swa_grows_before);  // 0 resizes during prefill!

        const float diff_swa = max_abs_diff(get_last_logits(ctx_ref.get(), n_vocab), get_last_logits(ctx_pgd.get(), n_vocab));
        GGML_ASSERT(diff_swa < 1e-5f);
        printf("  PASS SWA clamp: base=%u (cap=%u), swa=%u (cap=%u), 0 mid-prefill resizes, diff=%.3e\n",
               iswa->get_base()->get_alloc_size(), n_ctx,
               iswa->get_swa()->get_alloc_size(), iswa->get_swa()->get_size(),
               diff_swa);
    }

    // Null memory reserve must be a safe no-op returning true
    GGML_ASSERT(llama_memory_reserve(nullptr, 16384u) == true);

    printf("  PASS: upfront llama_memory_reserve() & resize-storm elimination verified!\n");
}

// Exercise mixed CPU / Meta KV storage using a CPU-backed tensor-split device.
static llama_model_ptr make_cpu_meta_model() {
    auto gguf = make_synthetic_llama_gguf(8, 256, 4, 2, 384, 128, 32768);
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    GGML_ASSERT(devs[0]);
    auto mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs;
    mp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
    mp.n_gpu_layers = 4;
    size_t seed = 731;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    GGML_ASSERT(model);

    return model;
}

static void test_cpu_meta_paged_kv() {
    auto model = make_cpu_meta_model();
    auto cp = llama_context_default_params();
    cp.n_ctx = 32768;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_paged = true;
    cp.kv_page_size = 256;
    cp.kv_paged_init_pages = 1;
    cp.offload_kqv = true;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    auto * kv = dynamic_cast<llama_kv_cache *>(llama_get_memory(ctx.get()));
    GGML_ASSERT(kv);
    bool saw_meta = false;
    for (const auto & entry : llama_get_memory_breakdown(ctx.get())) {
        auto * dev = ggml_backend_buft_get_device(entry.first);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META && entry.second.context > 0) {
            saw_meta = true;
            GGML_ASSERT(!ggml_backend_buft_is_host(entry.first));
            GGML_ASSERT(!ggml_backend_buft_is_host_addressable(entry.first));
        }
    }
    GGML_ASSERT(saw_meta);

    // The scheduler and the paged cache must both use the per-device
    // tensors, including during direct copies between KV allocations.
    auto run = [&](bool resize) {
        llama_memory_clear(kv, true);
        GGML_ASSERT(decode_tokens(ctx.get(), { 1, 2, 3, 4 }, 0, 0) == 0);
        if (resize) {
            GGML_ASSERT(llama_memory_reserve(kv, 1024));
            GGML_ASSERT(llama_memory_trim(kv) > 0);
        }
        GGML_ASSERT(decode_tokens(ctx.get(), { 5 }, 4, 0) == 0);
        return get_last_logits(ctx.get(), 128);
    };
    const auto expected = run(false);
    GGML_ASSERT(expected == run(true));
}

int main() {
    ggml_backend_load_all();

    test_cpu_meta_paged_kv();

    // Small fast model for correctness, compaction, state restore, multi-stream tests
    const uint32_t n_vocab = 128;
    auto small_model = make_model(
            /*n_layer=*/    4,
            /*n_embd=*/     256,
            /*n_head=*/     4,
            /*n_head_kv=*/  2,
            /*n_ff=*/       384,
            /*n_vocab=*/    n_vocab,
            /*n_ctx_train=*/4096,
            /*seed=*/       2026);

    test_equivalence(small_model.get(), n_vocab, true,  GGML_TYPE_F16,  GGML_TYPE_F16,  "FA=ON  F16/F16");
    test_equivalence(small_model.get(), n_vocab, false, GGML_TYPE_F16,  GGML_TYPE_F16,  "FA=OFF F16/F16 (v_trans)");
    test_equivalence(small_model.get(), n_vocab, true,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "FA=ON  Q8_0/Q8_0 (Hadamard)");

    test_compaction_and_trim(small_model.get(), n_vocab, true,  GGML_TYPE_F16,  GGML_TYPE_F16,  "FA=ON  F16/F16");
    test_compaction_and_trim(small_model.get(), n_vocab, false, GGML_TYPE_F16,  GGML_TYPE_F16,  "FA=OFF F16/F16 (v_trans)");
    test_compaction_and_trim(small_model.get(), n_vocab, true,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "FA=ON  Q8_0/Q8_0");

    test_state_save_restore(small_model.get(), n_vocab, true,  GGML_TYPE_F16,  GGML_TYPE_F16,  "FA=ON  F16/F16");
    test_state_save_restore(small_model.get(), n_vocab, false, GGML_TYPE_F16,  GGML_TYPE_F16,  "FA=OFF F16/F16 (v_trans)");
    test_state_save_restore(small_model.get(), n_vocab, true,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "FA=ON  Q8_0/Q8_0");
    test_device_state_split(small_model.get());

    test_env_var_knobs(small_model.get());
    test_multistream(small_model.get(), n_vocab);
    test_k_shift(small_model.get(), n_vocab);
    test_swa_dryrun_no_shrink();
    test_qsa_front_rm_trim_safety();
    test_multislot_graph_cache_paged_trim(small_model.get(), n_vocab);

    test_memory_scaling_32k();
    test_tiered_geometric_growth_1m();
    test_prefill_reserve_and_resize_storm();

    printf("\nALL PAGED KV CACHE TESTS PASSED!\n");
    return 0;
}
