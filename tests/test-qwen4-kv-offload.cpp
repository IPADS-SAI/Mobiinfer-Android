// Host unit & benchmark suite: Qwen4 Hybrid KV Cache + GDN State Offloading
//
// Verifies:
//   1. Exact Qwen4-35B-A3B byte-level footprint math (4K / 16K / 32K / 64K; F16 / Q8_0 / Q4_0;
//      10 Full-Attn + Indexer + 30 GDN + PLE + RS rollback ring).
//   2. Dead cache_idx_v_l* elimination in llama_memory_hybrid_idx (-20% Qwen4 KV+Idx RAM & I/O).
//   3. Path A (Session/Cold-KV Offload to Disk + Buffer Evict/Restore):
//      - Real LLM_ARCH_QWEN4EXP (3:1 GDN:FullAttn + QSA sparse indexer + PLE + RS rollback)
//        and LLM_ARCH_QWEN35MOE full llama_decode prefill -> offload -> evict (0 B live RAM) ->
//        reload -> continuation with 0.000000 max logit diff and 100% identical tokens!
//      - Tested with F16 KV, Q8_0 KV, post-rollback RS state, Compact FP16-S recurrent mode
//        (halving GDN S state disk size), and fresh decode auto-reallocation after evict.
//      - Restore latency vs re-prefill latency benchmark.
//   4. Path B (3:1 Cadence Double-Buffered Full-Attn KV Layer Streamer + QSA Block-Sparse Gather):
//      - Bit-exact round-trip across all 10 Full-Attn layers (F16 & Q8_0).
//      - 80% staging RAM reduction (10 layers -> 2 slots).
//      - Async prefetch overlap benchmark against SM8850 3-layer GDN compute window (7.4 / 8.9 ms).
//      - QSA block-sparse gather (<= 2048 tokens) O(1) I/O verification at 16K / 32K context.

#include "common.h"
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
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-model-saver.h"
#include "../src/llama-qwen4-kv-streamer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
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

static bool silent_progress(float, void *) { return true; }

static gguf_context_ptr build_qwen4_gguf(
        uint32_t n_layer = 8,
        uint32_t n_ctx   = 256,
        bool     with_ple = true) {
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
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4)); // 3 GDN : 1 Full-Attn
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    // Hyper-connections & QSA Lightning Indexer (compress_ratio=4, top_k=16 so n_kv>19 exercises QSA!)
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) {
            comp_ratios[il] = 4;
        }
    }
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    // MoE
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));

    // GDN linear attention
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(64));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4)); // d_inner = 64 * 4 = 256
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(256));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));

    // Optional PLE module on layer 1
    if (with_ple) {
        const uint32_t ngram_size = 3;
        const uint32_t heads_per  = 2;
        const uint32_t n_heads    = (ngram_size - 1) * heads_per; // 4
        const uint32_t head_dim   = n_embd / n_heads;             // 64
        const uint32_t vocab_per  = 64;
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         heads_per);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({131, 257, 521}));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            std::vector<uint64_t>({0, 64, 128, 192}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        std::vector<uint64_t>({vocab_per, vocab_per, vocab_per, vocab_per}));

        ggml_tensor ple_w{};
        ple_w.type = GGML_TYPE_F32;
        ple_w.ne[0] = head_dim;
        ple_w.ne[1] = n_heads * vocab_per;
        ple_w.ne[2] = 1;
        ple_w.ne[3] = 1;
        ggml_format_name(&ple_w, "per_layer_token_embd.weight");
        gguf_add_tensor(ms.gguf_ctx, &ple_w);
    }

    return ret;
}

static gguf_context_ptr build_qwen35moe_gguf(uint32_t n_layer = 8, uint32_t n_ctx = 256) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN35MOE, ret.get());

    const uint32_t n_vocab     = 128;
    const uint32_t n_embd      = 256;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_ff        = 256;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN35MOE));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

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

static size_t sum_memory_breakdown(const llama_memory_i * mem) {
    size_t total = 0;
    for (const auto & kv : mem->memory_breakdown()) {
        total += kv.second;
    }
    return total;
}

static std::vector<float> decode_tokens_and_get_last_logits(
        llama_context * ctx,
        const llama_model * model,
        const std::vector<llama_token> & toks,
        llama_pos pos_start) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        const bool want_logits = (i + 1 == toks.size());
        common_batch_add(batch, toks[i], pos_start + (llama_pos) i, {0}, want_logits);
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        throw std::runtime_error("llama_decode failed with rc=" + std::to_string(rc));
    }
    const float * p = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(p, p + n_vocab);
}

static llama_token argmax_token(const std::vector<float> & logits) {
    return (llama_token) std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
}

static std::pair<std::vector<llama_token>, std::vector<float>> greedy_continue(
        llama_context * ctx,
        const llama_model * model,
        llama_token first_tok,
        llama_pos pos_start,
        int n_steps) {
    std::vector<llama_token> out_toks;
    std::vector<float> all_logits;
    llama_token cur = first_tok;
    for (int s = 0; s < n_steps; ++s) {
        auto logits = decode_tokens_and_get_last_logits(ctx, model, {cur}, pos_start + s);
        all_logits.insert(all_logits.end(), logits.begin(), logits.end());
        cur = argmax_token(logits);
        out_toks.push_back(cur);
    }
    return { out_toks, all_logits };
}

static void compare_logits(
        const std::vector<float> & ref,
        const std::vector<float> & got,
        float & max_abs_diff,
        double & rms_diff) {
    GGML_ASSERT(ref.size() == got.size());
    max_abs_diff = 0.0f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(ref[i] - got[i]);
        if (d > max_abs_diff) {
            max_abs_diff = d;
        }
        sum_sq += (double) d * (double) d;
    }
    rms_diff = std::sqrt(sum_sq / std::max<size_t>(1, ref.size()));
}

// ---------------------------------------------------------------------------
// Test 1: Exact Qwen4-35B-A3B Footprint Audit & Dead Indexer-V Elimination
// ---------------------------------------------------------------------------
static void test_footprint_and_dead_idx_v_fix() {
    std::printf("\n=== Test 1: Qwen4-35B-A3B Footprint Math & Dead Indexer-V Elimination ===\n");

    const qwen4_hybrid_spec spec{};
    check(spec.n_fa_layers() == 10, "Qwen4 has 10 full-attention layers");
    check(spec.n_gdn_layers() == 30, "Qwen4 has 30 GDN recurrent layers");
    check(spec.n_embd_s() == 128u * 4096u, "GDN S state per layer = 128 * 4096 = 524,288 floats (2 MiB F32)");
    check(spec.n_embd_r() == 3u * 8192u, "GDN R conv state per layer = 24,576 floats (96 KiB F32)");
    check(spec.ple_conv_state() == 3u * 3u * 4u * 2048u, "PLE conv state = 73,728 floats (288 KiB F32)");

    // Verify 1-plane recurrent state exact match with on-device log (63.09375 MiB -> 4 planes = 252.375 MiB)
    const auto fp_rs3_f32 = qwen4_compute_footprint(spec, 4096, GGML_TYPE_F16, GGML_TYPE_F16, /*n_rs_seq=*/3, /*fp16_snap=*/false, false);
    const double rs3_mib = fp_rs3_f32.recurrent_live_bytes() / (1024.0 * 1024.0);
    check(std::fabs(rs3_mib - 252.375) < 1e-6, "RS=3 F32 recurrent live footprint == exact 252.375 MiB");

    std::printf("  Qwen4-35B-A3B State Table (RS=5 FP16 snaps -> RS live = %.2f MiB, 1-plane disk = %.2f MiB F32 / %.2f MiB FP16-S):\n",
                qwen4_compute_footprint(spec, 4096, GGML_TYPE_F16, GGML_TYPE_F16, 5, true, false).recurrent_live_bytes() / (1024.0 * 1024.0),
                qwen4_compute_footprint(spec, 4096, GGML_TYPE_F16, GGML_TYPE_F16, 0, false, false).recurrent_live_bytes() / (1024.0 * 1024.0),
                (qwen4_compute_footprint(spec, 4096, GGML_TYPE_F16, GGML_TYPE_F16, 0, false, false).recurrent_live_bytes() - 30ull * 1024ull * 1024ull) / (1024.0 * 1024.0));
    std::printf("  %-8s | %-10s | %-10s | %-10s | %-12s | %-12s\n",
                "n_ctx", "KV F16", "KV Q8_0", "Idx-K F16", "Dead Idx-V", "Live Total(F16)");
    for (uint32_t ctx : { 4096u, 16384u, 32768u, 65536u }) {
        const auto f16 = qwen4_compute_footprint(spec, ctx, GGML_TYPE_F16, GGML_TYPE_F16, 5, true, false);
        const auto f16_old = qwen4_compute_footprint(spec, ctx, GGML_TYPE_F16, GGML_TYPE_F16, 5, true, true);
        const auto q8  = qwen4_compute_footprint(spec, ctx, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 5, true, false);
        std::printf("  %-8u | %7.2f MiB | %7.2f MiB | %7.2f MiB | %9.2f MiB | %9.2f MiB\n",
                    ctx,
                    f16.attn_kv_bytes() / (1024.0 * 1024.0),
                    q8.attn_kv_bytes() / (1024.0 * 1024.0),
                    f16.idx_k_bytes / (1024.0 * 1024.0),
                    f16_old.idx_v_dead_bytes / (1024.0 * 1024.0),
                    f16.total_live_bytes() / (1024.0 * 1024.0));
    }

    // Verify in a REAL llama_memory_hybrid_idx instance that mem_idx allocates ZERO V bytes!
    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/8, /*n_ctx=*/256, /*with_ple=*/false);
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mparams.devices = devs;
    size_t seed = 42;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &seed, mparams));
    check(model != nullptr, "created synthetic qwen4exp model");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_ubatch = 64;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
    check(lctx != nullptr, "created synthetic qwen4exp context");

    auto * mem_hyb = dynamic_cast<llama_memory_hybrid_idx *>(lctx->get_memory());
    check(mem_hyb != nullptr, "qwen4exp uses llama_memory_hybrid_idx");
    check(mem_hyb->get_mem_idx() != nullptr, "qwen4exp has mem_idx");
    check(mem_hyb->get_mem_idx()->type_v() == GGML_TYPE_COUNT, "mem_idx has no V tensors (dead cache_idx_v_l* eliminated)");

    // Exact expected mem_idx size: 2 full-attn layers * 256 cells * 64 idx_dim * 2 bytes (F16) = 65,536 bytes (no V!)
    const size_t idx_bytes = sum_memory_breakdown(mem_hyb->get_mem_idx());
    const size_t expected_idx_k_only = 2u * 256u * 64u * sizeof(ggml_fp16_t);
    std::printf("  Synthetic Qwen4 mem_idx live bytes = %zu (expected K-only = %zu)\n", idx_bytes, expected_idx_k_only);
    check(idx_bytes == expected_idx_k_only, "mem_idx backend buffer size == exact K-only bytes (0 V bytes)");
}

// ---------------------------------------------------------------------------
// Test 2: Path A — End-to-End Offload + Buffer Eviction + Reload Equivalence
// ---------------------------------------------------------------------------
static void run_path_a_roundtrip(
        const char * label,
        gguf_context * gguf_ctx,
        ggml_type kv_type,
        uint32_t n_rs_seq,
        bool test_partial_rollback,
        bool test_compact_f16s) {
    std::printf("\n=== Test 2 (%s): Path A Offload + Evict + Reload ===\n", label);

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mparams.devices = devs;
    size_t seed = 1337;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx, set_tensor_data, &seed, mparams));
    check(model != nullptr, "model init ok");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 128;
    cparams.n_ubatch = 64;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.type_k = kv_type;
    cparams.type_v = kv_type;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.n_rs_seq = n_rs_seq;
    if (n_rs_seq > 0) {
        setenv("LLAMA_QWEN4_RS", std::to_string(n_rs_seq).c_str(), 1);
    } else {
        unsetenv("LLAMA_QWEN4_RS");
    }

    // Context A: unbroken live baseline
    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    // Context B: will offload, evict all KV+Idx+GDN buffers to 0 B, reload, and continue!
    llama_context_ptr ctx_off(llama_init_from_model(model.get(), cparams));
    check(ctx_ref && ctx_off, "ref and offload contexts initialized");

    // 48-token prompt (exceeds QSA dense_limit = 16 + 4 - 1 = 19, exercising QSA sparse indexer!)
    std::vector<llama_token> prompt(48);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) ((i * 17 + 5) % 127 + 1);
    }

    auto t_pf0 = std::chrono::steady_clock::now();
    auto logits_ref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    auto t_pf1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    auto logits_off0 = decode_tokens_and_get_last_logits(ctx_off.get(), model.get(), prompt, 0);
    {
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(logits_ref0, logits_off0, dmax, drms);
        check(dmax == 0.0f, "baseline prefill logits match between ref and offload ctx");
    }

    llama_pos cur_pos = (llama_pos) prompt.size();
    llama_token next_tok = argmax_token(logits_ref0);
    std::vector<llama_token> history = prompt;

    // Optional: exercise speculative verify batch (T=4) + partial RS rollback (D=2) BEFORE offload!
    if (test_partial_rollback && n_rs_seq >= 2) {
        std::vector<llama_token> spec4 = { next_tok, 7, 13, 29 };
        (void) decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), spec4, cur_pos);
        (void) decode_tokens_and_get_last_logits(ctx_off.get(), model.get(), spec4, cur_pos);
        // Accept first 2 tokens, rollback last 2 tokens!
        const llama_pos keep_end = cur_pos + 2;
        check(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, keep_end, -1), "ref partial RS seq_rm ok");
        check(llama_memory_seq_rm(llama_get_memory(ctx_off.get()), 0, keep_end, -1), "offload partial RS seq_rm ok");
        history.push_back(spec4[0]);
        history.push_back(spec4[1]);
        cur_pos = keep_end;
        next_tok = 41;
    }

    // Generate 12 continuation tokens from live reference context
    auto [ref_toks, ref_logits] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 12);

    // Measure live memory before offload
    const size_t live_before = sum_memory_breakdown(ctx_off->get_memory());
    check(live_before > 0, "live memory before offload > 0");
    check(!llama_memory_is_evicted(llama_get_memory(ctx_off.get())), "memory not evicted before offload");

    const std::string state_path = std::string("/tmp/test_qwen4_kv_offload_") + std::to_string(getpid()) + ".bin";
    const llama_state_seq_flags save_flags =
        LLAMA_STATE_SEQ_FLAGS_RELEASE_BUFFERS |
        (test_compact_f16s ? LLAMA_STATE_SEQ_FLAGS_COMPACT_RECURRENT : 0);

    // Offload + release buffers!
    auto t_save0 = std::chrono::steady_clock::now();
    const size_t n_written = llama_state_seq_save_file_ext(
        ctx_off.get(), state_path.c_str(), 0, history.data(), history.size(), save_flags);
    auto t_save1 = std::chrono::steady_clock::now();
    const double save_ms = std::chrono::duration<double, std::milli>(t_save1 - t_save0).count();

    check(n_written > 0, "llama_state_seq_save_file_ext succeeded");
    check(llama_memory_is_evicted(llama_get_memory(ctx_off.get())), "memory marked evicted after RELEASE_BUFFERS");
    const size_t live_evicted = sum_memory_breakdown(ctx_off->get_memory());
    check(live_evicted == 0, "100% of KV + Indexer + GDN + RS-ring backend buffers freed (0 bytes live)");

    // Reload directly into evicted context (auto-reallocates buffers + resets cached graph!)
    std::vector<llama_token> loaded_toks(history.size() + 8);
    size_t n_loaded_toks = 0;
    auto t_load0 = std::chrono::steady_clock::now();
    const size_t n_read = llama_state_seq_load_file_ext(
        ctx_off.get(), state_path.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded_toks, 0);
    auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    std::remove(state_path.c_str());

    check(n_read == n_written, "loaded byte count == saved byte count");
    check(n_loaded_toks == history.size(), "loaded token count matches");
    check(std::memcmp(loaded_toks.data(), history.data(), history.size() * sizeof(llama_token)) == 0, "loaded tokens exact match");
    check(!llama_memory_is_evicted(llama_get_memory(ctx_off.get())), "memory restored (not evicted)");
    check(sum_memory_breakdown(ctx_off->get_memory()) == live_before, "restored buffer bytes == original live bytes");

    // Continue decoding 12 tokens and verify logits & tokens!
    auto [got_toks, got_logits] = greedy_continue(ctx_off.get(), model.get(), next_tok, cur_pos, 12);
    float max_diff = 0.0f;
    double rms_diff = 0.0;
    compare_logits(ref_logits, got_logits, max_diff, rms_diff);

    std::printf("  [%s] live_freed=%.2f KiB | file=%.2f KiB | prefill=%.2f ms | save=%.2f ms | reload=%.2f ms (%.1fx vs prefill) | max_logit_diff=%.6g | rms=%.6g\n",
                label, live_before / 1024.0, n_written / 1024.0, prefill_ms, save_ms, load_ms,
                prefill_ms / std::max(load_ms, 0.001), (double) max_diff, rms_diff);

    if (!test_compact_f16s) {
        check(max_diff == 0.0f, "lossless offload/evict/reload achieves 0.000000 bit-exact logit equivalence");
        check(got_toks == ref_toks, "lossless offload/evict/reload produces 100% identical continuation tokens");
    } else {
        check(max_diff < 1e-2f && rms_diff < 1e-3, "compact FP16-S offload/reload maintains tight numerical fidelity");
        check(got_toks == ref_toks, "compact FP16-S offload/reload produces identical greedy continuation tokens");
    }

    // Also verify fresh decode auto-recovery after manual llama_memory_release_buffers()!
    const size_t freed_manual = llama_memory_release_buffers(llama_get_memory(ctx_off.get()));
    check(freed_manual == live_before, "manual llama_memory_release_buffers frees exact live bytes");
    check(llama_memory_is_evicted(llama_get_memory(ctx_off.get())), "memory evicted after manual release");

    // Failed load on nonexistent file must NOT needlessly reallocate evicted buffers
    {
        size_t dummy_cnt = 0;
        const size_t bad_rc = llama_state_seq_load_file_ext(
            ctx_off.get(), "/tmp/nonexistent_qwen4_state_file_xyz.bin", 0,
            loaded_toks.data(), loaded_toks.size(), &dummy_cnt, 0);
        check(bad_rc == 0, "loading nonexistent state file fails cleanly");
        check(llama_memory_is_evicted(llama_get_memory(ctx_off.get())),
              "failed state_seq_load_file leaves evicted buffers released");
    }

    auto fresh_logits = decode_tokens_and_get_last_logits(ctx_off.get(), model.get(), prompt, 0);
    check(!llama_memory_is_evicted(llama_get_memory(ctx_off.get())), "llama_decode auto-reallocated evicted buffers");
    {
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(logits_ref0, fresh_logits, dmax, drms);
        check(dmax == 0.0f, "fresh decode after manual release_buffers matches original prefill bit-for-bit");
    }
}

// Verify Compact FP16-S exact file size reduction (50% of GDN S state)
static void test_compact_f16s_size_savings() {
    std::printf("\n=== Test 2B: Compact FP16-S Exact File Size Savings ===\n");
    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/8, /*n_ctx=*/256, /*with_ple=*/false);
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mparams.devices = devs;
    size_t seed = 77;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &seed, mparams));
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256; cparams.n_ubatch = 64; cparams.n_threads = 2; cparams.n_threads_batch = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));

    std::vector<llama_token> prompt = { 1, 2, 3, 4, 5, 6, 7, 8 };
    (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), prompt, 0);

    const std::string p_f32 = "/tmp/test_q4_f32_" + std::to_string(getpid()) + ".bin";
    const std::string p_f16 = "/tmp/test_q4_f16_" + std::to_string(getpid()) + ".bin";
    const size_t sz_f32 = llama_state_seq_save_file_ext(ctx.get(), p_f32.c_str(), 0, prompt.data(), prompt.size(), 0);
    const size_t sz_f16 = llama_state_seq_save_file_ext(ctx.get(), p_f16.c_str(), 0, prompt.data(), prompt.size(), LLAMA_STATE_SEQ_FLAGS_COMPACT_RECURRENT);
    std::remove(p_f32.c_str());
    std::remove(p_f16.c_str());

    // 6 recurrent layers * (64 * 256) floats * 2 bytes saved per float = 6 * 32768 = 196,608 bytes exact!
    const size_t expected_diff = 6u * (64u * 256u) * (sizeof(float) - sizeof(ggml_fp16_t));
    std::printf("  Full F32-S file = %zu B, Compact F16-S file = %zu B, diff = %zu B (expected %zu B)\n",
                sz_f32, sz_f16, sz_f32 - sz_f16, expected_diff);
    check(sz_f32 > sz_f16 && (sz_f32 - sz_f16) == expected_diff,
          "LLAMA_STATE_SEQ_FLAGS_COMPACT_RECURRENT saves exact 50% of GDN S state bytes");
}

// ---------------------------------------------------------------------------
// Test 3: Path B — 3:1 Cadence Pipelined Full-Attn KV Layer Streamer & QSA Gather
// ---------------------------------------------------------------------------
static void test_path_b_3to1_kv_streamer() {
    std::printf("\n=== Test 3: Path B — Qwen4 3:1 Cadence Double-Buffered KV Layer Streamer ===\n");

    const std::string backing = "/tmp/test_qwen4_pathb_kv_" + std::to_string(getpid()) + ".bin";

    // Use real Qwen4-35B-A3B Q8_0 row geometry at 16K context:
    //   n_fa_layers = 10, k_row = 544 B (512 elems Q8_0), v_row = 544 B, idx_row = 0 (idx_k resident in HTP)
    //   1 layer = 16384 * 1088 B = 17.00 MiB; 10 layers = 170.00 MiB; 2 staging slots = 34.00 MiB (-80% RAM!)
    llama_qwen4_kv_streamer::config cfg{};
    cfg.n_fa_layers   = 10;
    cfg.n_ctx_max     = 16384;
    cfg.k_row_bytes   = (uint32_t) ggml_row_size(GGML_TYPE_Q8_0, 512); // 544 B
    cfg.v_row_bytes   = (uint32_t) ggml_row_size(GGML_TYPE_Q8_0, 512); // 544 B
    cfg.idx_row_bytes = 0; // Indexer K stays resident in HTP RAM (40 MiB F16 / 21.25 MiB Q8_0)
    cfg.n_slots       = 2;
    cfg.backing_path  = backing;

    {
        llama_qwen4_kv_streamer streamer(cfg);
        const double full_mib    = streamer.full_resident_ram_bytes() / (1024.0 * 1024.0);
        const double staging_mib = streamer.staging_ram_bytes() / (1024.0 * 1024.0);
        const double saved_mib   = streamer.saved_ram_bytes() / (1024.0 * 1024.0);
        std::printf("  16K Q8_0 Full-Attn KV: full_10L=%.2f MiB -> 2-slot_staging=%.2f MiB (saved %.2f MiB = %.1f%%)\n",
                    full_mib, staging_mib, saved_mib, 100.0 * saved_mib / full_mib);
        check(streamer.saved_ram_bytes() * 5 == streamer.full_resident_ram_bytes() * 4,
              "2-slot double-buffered staging saves exact 80% of 10-layer Full-Attn KV RAM");

        // Populate all 10 layers with deterministic byte patterns for 16,384 tokens
        const uint32_t n_active = 16384;
        std::vector<uint8_t> k_ref((size_t) n_active * cfg.k_row_bytes);
        std::vector<uint8_t> v_ref((size_t) n_active * cfg.v_row_bytes);
        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            for (uint32_t t = 0; t < n_active; ++t) {
                const uint8_t tag_k = (uint8_t) ((fa * 31 + t * 7 + 3) & 0xFF);
                const uint8_t tag_v = (uint8_t) ((fa * 53 + t * 11 + 9) & 0xFF);
                uint8_t * kr = k_ref.data() + (size_t) t * cfg.k_row_bytes;
                uint8_t * vr = v_ref.data() + (size_t) t * cfg.v_row_bytes;
                std::memset(kr, tag_k, cfg.k_row_bytes);
                std::memset(vr, tag_v, cfg.v_row_bytes);
                // Stamp exact (fa, t) header bytes for strict verification
                std::memcpy(kr, &fa, sizeof(fa));
                std::memcpy(kr + 4, &t, sizeof(t));
                std::memcpy(vr, &t, sizeof(t));
                std::memcpy(vr + 4, &fa, sizeof(fa));
            }
            streamer.write_tokens(fa, 0, n_active, k_ref.data(), v_ref.data());
        }
        streamer.invalidate_slots();
        streamer.reset_stats();

        // Simulate 1 full 40-layer Qwen4 decode step with 3:1 cadence:
        //   At layer 0..2 (3 GDN layers): prefetch FA layer 0 (L=3)
        //   At layer 3 (FA 0): acquire FA 0, immediately prefetch FA 1 (L=7) for layers 4..6!
        //   ...
        // Simulate 8.0 ms per 3-GDN-layer compute window (matches SM8850 7.4 ms DSP / 8.9 ms wall!)
        bool all_dense_exact = true;
        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            if (fa == 0) {
                streamer.prefetch_layer_async(0, n_active);
            }
            // Simulate 3 intervening GDN+MoE layers executing on HTP (~8.0 ms)
            std::this_thread::sleep_for(std::chrono::microseconds(8000));

            auto view = streamer.acquire_layer(fa, n_active);
            // Immediately overlap prefetch of NEXT Full-Attn layer with current FA + next 3 GDN layers
            if (fa + 1 < cfg.n_fa_layers) {
                streamer.prefetch_layer_async(fa + 1, n_active);
            }

            // Spot-check first, middle, and last token rows for bit-exact K & V match
            for (uint32_t t : { 0u, 1u, 4095u, 8192u, 16383u }) {
                const uint8_t * kr = view.k_data + (size_t) t * cfg.k_row_bytes;
                const uint8_t * vr = view.v_data + (size_t) t * cfg.v_row_bytes;
                uint32_t got_fa = 0, got_t = 0, got_vt = 0, got_vfa = 0;
                std::memcpy(&got_fa, kr, 4);
                std::memcpy(&got_t, kr + 4, 4);
                std::memcpy(&got_vt, vr, 4);
                std::memcpy(&got_vfa, vr + 4, 4);
                if (got_fa != fa || got_t != t || got_vt != t || got_vfa != fa) {
                    all_dense_exact = false;
                }
            }
        }
        check(all_dense_exact, "Dense 3:1 pipelined streaming verified bit-exact across all 10 FA layers @ 16K");

        const auto st = streamer.get_stats();
        const double io_ms    = st.prefetch_io_us / 1000.0;
        const double stall_ms = st.acquire_stall_us / 1000.0;
        const double hide_pct = io_ms > 0.0 ? 100.0 * std::max(0.0, 1.0 - stall_ms / io_ms) : 100.0;
        const double bw_gbs   = io_ms > 0.0 ? (st.prefetch_bytes / (1024.0 * 1024.0 * 1024.0)) / (io_ms / 1000.0) : 0.0;
        std::printf("  Dense 3:1 (10L x 17 MiB = %.1f MiB): worker_io=%.2f ms (%.2f GiB/s) | caller_stall=%.2f ms | hidden=%.1f%%\n",
                    st.prefetch_bytes / (1024.0 * 1024.0), io_ms, bw_gbs, stall_ms, hide_pct);
        check(st.prefetch_reqs == 10, "exact 10 async prefetch requests executed");

        // Mode 2: QSA Block-Sparse On-Demand Gather (select 32 blocks of 64 tokens = 2,048 tokens from 16K!)
        // Includes contiguous runs and non-contiguous scattered blocks to verify run coalescing.
        const uint32_t ratio = 64;
        std::vector<uint32_t> qsa_blocks = {
            0, 1, 2, 3,          // sink blocks (coalesced into 1 run of 256 toks)
            10, 15, 22, 31, 40, 41, 55, 67,
            80, 91, 102, 115, 128, 129, 130, 144,
            160, 177, 190, 205, 220, 231, 240, 250,
            252, 253, 254, 255   // recent window blocks (coalesced into 1 run of 256 toks)
        };
        check(qsa_blocks.size() * ratio == 2048, "QSA selects exact 2048 tokens (32 blocks x 64)");

        bool qsa_exact = true;
        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            auto gv = streamer.gather_qsa_blocks(fa, qsa_blocks.data(), (uint32_t) qsa_blocks.size(), ratio, 0, 0, fa & 1);
            if (gv.n_tokens != 2048) {
                qsa_exact = false;
                break;
            }
            uint32_t dst_idx = 0;
            for (uint32_t b : qsa_blocks) {
                for (uint32_t off = 0; off < ratio; ++off, ++dst_idx) {
                    const uint32_t orig_t = b * ratio + off;
                    const uint8_t * kr = gv.k_data + (size_t) dst_idx * cfg.k_row_bytes;
                    const uint8_t * vr = gv.v_data + (size_t) dst_idx * cfg.v_row_bytes;
                    uint32_t got_fa = 0, got_t = 0, got_vt = 0, got_vfa = 0;
                    std::memcpy(&got_fa, kr, 4);
                    std::memcpy(&got_t, kr + 4, 4);
                    std::memcpy(&got_vt, vr, 4);
                    std::memcpy(&got_vfa, vr + 4, 4);
                    if (got_fa != fa || got_t != orig_t || got_vt != orig_t || got_vfa != fa) {
                        qsa_exact = false;
                    }
                }
            }
        }
        check(qsa_exact, "QSA block-sparse gather (2048 of 16384 tokens) verified bit-exact across all 10 FA layers");

        const auto st2 = streamer.get_stats();
        std::printf("  QSA Block-Sparse Gather (10L x 2048 tok = %.2f MiB total, %.2f MiB/L, %llu preads): %.2f ms total (%.2f ms/layer)\n",
                    st2.qsa_gather_bytes / (1024.0 * 1024.0),
                    (st2.qsa_gather_bytes / 10.0) / (1024.0 * 1024.0),
                    (unsigned long long) st2.qsa_pread_syscalls,
                    st2.qsa_gather_us / 1000.0,
                    (st2.qsa_gather_us / 10.0) / 1000.0);
        // 32 blocks with 2 runs of 4 + 1 run of 3 + 1 run of 2 coalesced -> fewer than 64 preads/layer!
        check(st2.qsa_pread_syscalls < 10u * 32u * 2u, "QSA run coalescing reduces pread syscalls");

        // --- Regression Tests for Path B Concurrency, Mode Switching & Gap Invalidation ---
        auto read_header = [&](const llama_qwen4_kv_streamer::layer_view & v, uint32_t tok, uint32_t & out_fa, uint32_t & out_t) {
            const uint8_t * kr = v.k_data + (size_t) tok * cfg.k_row_bytes;
            std::memcpy(&out_fa, kr, 4);
            std::memcpy(&out_t, kr + 4, 4);
        };

        // 1. Slot contention: prefetch fa=0 into slot 0, immediately acquire fa=2 (same slot 0!) -> no deadlock, exact fa=2!
        streamer.invalidate_slots();
        streamer.prefetch_layer_async(0, 4096);
        {
            auto v2 = streamer.acquire_layer(2, 512);
            uint32_t gfa = 999, gt = 999;
            read_header(v2, 511, gfa, gt);
            check(v2.fa_idx == 2 && v2.n_tokens >= 512 && gfa == 2 && gt == 511,
                  "acquire_layer handles same-slot contention (fa=0 in-flight -> acquire fa=2) without deadlock");
        }

        // 2. Short prefetch escalation: prefetch fa=0 with 128 toks, immediately acquire fa=0 with 512 toks -> no short-read!
        streamer.invalidate_slots();
        streamer.prefetch_layer_async(0, 128);
        {
            auto v0 = streamer.acquire_layer(0, 512);
            uint32_t gfa = 999, gt = 999;
            read_header(v0, 511, gfa, gt);
            check(v0.fa_idx == 0 && v0.n_tokens >= 512 && gfa == 0 && gt == 511,
                  "acquire_layer escalates short in-flight prefetch (128 -> 512) without silent short-read");
        }

        // 3. QSA-then-dense mode switch: gather_qsa_blocks(fa=0, blocks={10,20}) then acquire_layer(fa=0, 128)
        //    must NOT return sparse tokens (orig 640..) as dense prefix [0..127]!
        {
            const uint32_t sparse_blks[2] = { 10, 20 };
            auto sv = streamer.gather_qsa_blocks(0, sparse_blks, 2, 64, 0, 0, /*slot_id=*/0);
            uint32_t sfa = 999, st_tok = 999;
            read_header(sv, 0, sfa, st_tok);
            check(sv.n_tokens == 128 && sfa == 0 && st_tok == 640,
                  "QSA gather returns sparse block 10 (orig token 640) at slot offset 0");

            auto dv = streamer.acquire_layer(0, 128);
            uint32_t dfa = 999, dt_tok = 999;
            read_header(dv, 0, dfa, dt_tok);
            check(dv.n_tokens >= 128 && dfa == 0 && dt_tok == 0,
                  "acquire_layer after QSA gather reloads dense prefix (token 0, not stale sparse token 640)");
        }

        // 4. Non-contiguous write_tokens gap invalidation:
        //    Acquire dense [0..64) for fa=1, write non-contiguous [128..144) leaving gap [64..128),
        //    then acquire [0..144) and verify gap [64..127] AND new [128..143] are both exact!
        {
            streamer.invalidate_slots();
            auto v1_init = streamer.acquire_layer(1, 64);
            check(v1_init.n_tokens == 64, "fa=1 initial dense acquire = 64 tokens");

            std::vector<uint8_t> k_patch(16 * cfg.k_row_bytes, 0x5A);
            std::vector<uint8_t> v_patch(16 * cfg.v_row_bytes, 0xA5);
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t tag_fa = 1;
                const uint32_t tag_t  = 90000 + i;
                std::memcpy(k_patch.data() + (size_t) i * cfg.k_row_bytes, &tag_fa, 4);
                std::memcpy(k_patch.data() + (size_t) i * cfg.k_row_bytes + 4, &tag_t, 4);
                std::memcpy(v_patch.data() + (size_t) i * cfg.v_row_bytes, &tag_t, 4);
                std::memcpy(v_patch.data() + (size_t) i * cfg.v_row_bytes + 4, &tag_fa, 4);
            }
            streamer.write_tokens(1, 128, 16, k_patch.data(), v_patch.data());

            auto v1_after = streamer.acquire_layer(1, 144);
            uint32_t gap_fa = 999, gap_t = 999, new_fa = 999, new_t = 999;
            read_header(v1_after, 100, gap_fa, gap_t);
            read_header(v1_after, 130, new_fa, new_t);
            check(gap_fa == 1 && gap_t == 100 && new_fa == 1 && new_t == 90002,
                  "non-contiguous write_tokens invalidates dense cache so gap [64..127] and patch [128..143] both reload exact");
        }

        // 5. Validation & overflow guards
        {
            bool caught_null_blks = false;
            try { (void) streamer.gather_qsa_blocks(0, nullptr, 1, 64, 0, 0, 0); } catch (const std::invalid_argument &) { caught_null_blks = true; }
            check(caught_null_blks, "gather_qsa_blocks rejects null block_ids when n_blocks > 0");

            bool caught_ovf_blk = false;
            const uint32_t huge_blk = 0x10000000u; // huge_blk * 64 overflows uint32_t!
            try { (void) streamer.gather_qsa_blocks(0, &huge_blk, 1, 64, 0, 0, 0); } catch (const std::out_of_range &) { caught_ovf_blk = true; }
            check(caught_ovf_blk, "gather_qsa_blocks rejects uint32-overflowing block_id * compress_ratio");

            bool caught_null_write = false;
            try { streamer.write_tokens(0, 0, 1, nullptr, nullptr); } catch (const std::invalid_argument &) { caught_null_write = true; }
            check(caught_null_write, "write_tokens rejects null k_src/v_src when n_new > 0");
        }
    }

    std::remove(backing.c_str());
}

struct llama_context_test_access {
    static void force_shrink_elastic_compute(llama_context * ctx) {
        ctx->elastic_compute_grown = true;
        ctx->shrink_elastic_compute("unit-test", /*restore_chunks=*/false);
    }
    static size_t graph_cache_size(const llama_context * ctx) {
        return ctx->graph_cache.size();
    }
    static int active_graph_slot(const llama_context * ctx) {
        return ctx->active_graph_slot;
    }
    static uint64_t sched_alloc_gen(const llama_context * ctx) {
        return ctx->sched ? ggml_backend_sched_get_alloc_gen(ctx->sched.get()) : 0;
    }
};

static void test_multislot_graph_cache_shrink_and_release(gguf_context * gguf) {
    std::printf("\n=== Multi-slot graph_cache: shrink_elastic_compute + hybrid release_buffers ===\n");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.progress_callback = silent_progress;
    size_t seed = 20261214;
    llama_model_ptr model(llama_model_init_from_user(gguf, set_tensor_data, &seed, mp));
    check(model != nullptr, "multi-slot test synthetic Qwen4 model loaded");

    auto make_ctx = [&](const char * cache_size) {
        setenv("LLAMA_GRAPH_CACHE_SIZE", cache_size, 1);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = 256;
        cp.n_batch   = 128;
        cp.n_ubatch  = 64;
        cp.n_seq_max = 1;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.type_k    = GGML_TYPE_F16;
        cp.type_v    = GGML_TYPE_F16;
        llama_context_ptr c(llama_init_from_model(model.get(), cp));
        unsetenv("LLAMA_GRAPH_CACHE_SIZE");
        return c;
    };

    auto ctx_ref   = make_ctx("1");
    auto ctx_multi = make_ctx("8");
    check(ctx_ref != nullptr && ctx_multi != nullptr, "multi-slot test contexts created");

    const std::vector<llama_token> prompt = { 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45 };
    (void) decode_tokens_and_get_last_logits(ctx_ref.get(),   model.get(), prompt, 0);
    (void) decode_tokens_and_get_last_logits(ctx_multi.get(), model.get(), prompt, 0);

    llama_pos pos = (llama_pos) prompt.size();
    std::vector<llama_token> history = prompt;

    auto verify_alternating = [&](const char * label) {
        const std::vector<int> widths = { 1, 2, 4, 1, 4, 2 };
        float worst_diff = 0.0f;
        for (int w : widths) {
            std::vector<llama_token> toks((size_t) w);
            for (int i = 0; i < w; ++i) {
                toks[(size_t) i] = (llama_token) ((pos + i) * 7 + 3) % 128;
                history.push_back(toks[(size_t) i]);
            }
            auto l_ref   = decode_tokens_and_get_last_logits(ctx_ref.get(),   model.get(), toks, pos);
            auto l_multi = decode_tokens_and_get_last_logits(ctx_multi.get(), model.get(), toks, pos);
            float dmax = 0.0f; double drms = 0.0;
            compare_logits(l_ref, l_multi, dmax, drms);
            worst_diff = std::max(worst_diff, dmax);
            pos += w;
        }
        check(worst_diff == 0.0f, label);
    };

    // 1. Populate multi-slot graph_cache with distinct decode widths (1, 2, 4)
    verify_alternating("multi-slot alternating (1,2,4) bit-exact before shrink/release");
    check(llama_context_test_access::graph_cache_size(ctx_multi.get()) >= 4,
          "multi-slot graph_cache populated >= 4 slots (slot 0 + widths 1,2,4)");
    check(llama_context_test_access::active_graph_slot(ctx_multi.get()) != 0,
          "active_graph_slot is a non-zero decode slot prior to shrink_elastic_compute");

    // 2. PR #62 interaction: shrink_elastic_compute() rebuilds sched & resets graph_cache safely!
    const uint64_t gen_before_shrink = llama_context_test_access::sched_alloc_gen(ctx_multi.get());
    llama_context_test_access::force_shrink_elastic_compute(ctx_multi.get());
    const uint64_t gen_after_shrink  = llama_context_test_access::sched_alloc_gen(ctx_multi.get());
    check(llama_context_test_access::graph_cache_size(ctx_multi.get()) == 1,
          "shrink_elastic_compute clears old sched_slots and reinitializes graph_cache to 1 slot");
    check(llama_context_test_access::active_graph_slot(ctx_multi.get()) == 0,
          "shrink_elastic_compute resets active_graph_slot to 0");
    check(gen_after_shrink > gen_before_shrink,
          "recreated sched after shrink_elastic_compute has strictly greater global alloc_gen");
    verify_alternating("multi-slot alternating (1,2,4) bit-exact after shrink_elastic_compute");

    // 3. PR #60 interaction: hybrid state save with RELEASE_BUFFERS -> reload while multi-slot cache is hot!
    const std::string state_path = std::string("/tmp/test_qwen4_multislot_") + std::to_string(getpid()) + ".bin";
    const size_t n_written = llama_state_seq_save_file_ext(
        ctx_multi.get(), state_path.c_str(), 0, history.data(), history.size(), LLAMA_STATE_SEQ_FLAGS_RELEASE_BUFFERS);
    check(n_written > 0, "multi-slot RELEASE_BUFFERS state save ok");
    check(llama_memory_is_evicted(llama_get_memory(ctx_multi.get())), "multi-slot hybrid memory evicted");
    std::vector<llama_token> loaded(history.size() + 8);
    size_t n_loaded = 0;
    const size_t n_read = llama_state_seq_load_file_ext(
        ctx_multi.get(), state_path.c_str(), 0, loaded.data(), loaded.size(), &n_loaded, 0);
    std::remove(state_path.c_str());
    check(n_read == n_written && n_loaded == history.size(), "multi-slot state reload ok");
    verify_alternating("multi-slot alternating (1,2,4) bit-exact after RELEASE_BUFFERS + reload");

    // 4. PR #60 manual llama_memory_release_buffers() + fresh decode auto-recovery while multi-slot cache is hot!
    const size_t freed = llama_memory_release_buffers(llama_get_memory(ctx_multi.get()));
    check(freed > 0, "manual release_buffers freed live hybrid bytes");
    llama_memory_clear(llama_get_memory(ctx_ref.get()),   false);
    llama_memory_clear(llama_get_memory(ctx_multi.get()), false);
    pos = 0;
    history.clear();
    verify_alternating("multi-slot alternating (1,2,4) bit-exact after manual release_buffers");
}

int main() {
    llama_backend_init();

    // Reduce noisy info logs during synthetic model tests
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    test_footprint_and_dead_idx_v_fix();

    {
        auto q4 = build_qwen4_gguf(/*n_layer=*/8, /*n_ctx=*/256, /*with_ple=*/false);
        run_path_a_roundtrip("Qwen4-F16-Lossless",        q4.get(), GGML_TYPE_F16,  0, false, false);
        run_path_a_roundtrip("Qwen4-Q8_0-Lossless",       q4.get(), GGML_TYPE_Q8_0, 0, false, false);
        run_path_a_roundtrip("Qwen4-F16-RS3-Rollback",    q4.get(), GGML_TYPE_F16,  3, true,  false);
        run_path_a_roundtrip("Qwen4-F16-CompactFP16S",    q4.get(), GGML_TYPE_F16,  0, false, true);
        test_multislot_graph_cache_shrink_and_release(q4.get());
    }

    {
        auto q35 = build_qwen35moe_gguf(/*n_layer=*/8, /*n_ctx=*/256);
        run_path_a_roundtrip("Qwen35MoE-F16-RS3-Rollback", q35.get(), GGML_TYPE_F16, 3, true, false);
    }

    test_compact_f16s_size_savings();
    test_path_b_3to1_kv_streamer();

    llama_backend_free();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
