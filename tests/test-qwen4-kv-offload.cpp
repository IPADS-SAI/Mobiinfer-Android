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
#include "../src/llama-io.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-model-saver.h"
#include "../src/llama-qwen4-kv-streamer.h"
#include "../src/llama-thread-affinity.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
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

// ---------------------------------------------------------------------------
// Test 3B: Parallel O_DIRECT Coherence, tmpfs Fallback, Cross-Block Writes,
//          Concurrent B1/B2 Stress & Parallel Exception Safety
// ---------------------------------------------------------------------------
static void test_path_b_parallel_odirect_and_coherence() {
    std::printf("\n=== Test 3B: Parallel O_DIRECT Coherence, tmpfs Fallback & Concurrency ===\n");

    auto fill_row = [](uint8_t * kr, uint8_t * vr, uint8_t * ir,
                       uint32_t k_row, uint32_t v_row, uint32_t idx_row,
                       uint32_t fa, uint32_t tok, uint32_t epoch) {
        const uint8_t tk = (uint8_t) ((fa * 37u + tok * 13u + epoch * 7u + 5u) & 0xFFu);
        const uint8_t tv = (uint8_t) ((fa * 59u + tok * 17u + epoch * 11u + 3u) & 0xFFu);
        std::memset(kr, tk, k_row);
        std::memset(vr, tv, v_row);
        std::memcpy(kr, &fa, 4);
        std::memcpy(kr + 4, &tok, 4);
        std::memcpy(kr + 8, &epoch, 4);
        std::memcpy(vr, &tok, 4);
        std::memcpy(vr + 4, &fa, 4);
        std::memcpy(vr + 8, &epoch, 4);
        if (ir != nullptr && idx_row >= 12) {
            const uint8_t ti = (uint8_t) ((fa * 19u + tok * 23u + epoch * 29u + 1u) & 0xFFu);
            std::memset(ir, ti, idx_row);
            std::memcpy(ir, &fa, 4);
            std::memcpy(ir + 4, &tok, 4);
            std::memcpy(ir + 8, &epoch, 4);
        }
    };

    auto verify_row_full = [](const uint8_t * kr, const uint8_t * vr, const uint8_t * ir,
                              uint32_t k_row, uint32_t v_row, uint32_t idx_row,
                              uint32_t fa, uint32_t tok, uint32_t epoch) -> bool {
        uint32_t g0 = 0, g1 = 0, g2 = 0;
        std::memcpy(&g0, kr, 4);
        std::memcpy(&g1, kr + 4, 4);
        std::memcpy(&g2, kr + 8, 4);
        if (g0 != fa || g1 != tok || g2 != epoch) return false;
        const uint8_t tk = (uint8_t) ((fa * 37u + tok * 13u + epoch * 7u + 5u) & 0xFFu);
        if (kr[k_row - 1] != tk) return false;

        std::memcpy(&g0, vr, 4);
        std::memcpy(&g1, vr + 4, 4);
        std::memcpy(&g2, vr + 8, 4);
        if (g0 != tok || g1 != fa || g2 != epoch) return false;
        const uint8_t tv = (uint8_t) ((fa * 59u + tok * 17u + epoch * 11u + 3u) & 0xFFu);
        if (vr[v_row - 1] != tv) return false;

        if (ir != nullptr && idx_row >= 12) {
            std::memcpy(&g0, ir, 4);
            std::memcpy(&g1, ir + 4, 4);
            std::memcpy(&g2, ir + 8, 4);
            if (g0 != fa || g1 != tok || g2 != epoch) return false;
            const uint8_t ti = (uint8_t) ((fa * 19u + tok * 23u + epoch * 29u + 1u) & 0xFFu);
            if (ir[idx_row - 1] != ti) return false;
        }
        return true;
    };

    // 1. Coherence & cross-block partial/overwrite tests across BOTH layouts (interleaved & separate)
    //    and O_DIRECT on/off + multiple thread counts (1, 4, 6)
    const uint32_t k_row = (uint32_t) ggml_row_size(GGML_TYPE_Q8_0, 512); // 544 B
    const uint32_t v_row = k_row;
    for (int interleave : { 1, 0 }) {
        for (int o_dir : { 1, 0 }) {
            const std::string path = "/tmp/test_qwen4_kv_coher_" +
                std::to_string(interleave) + "_" + std::to_string(o_dir) + "_" + std::to_string(getpid()) + ".bin";

            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers        = 4;
            cfg.n_ctx_max          = 1024;
            cfg.k_row_bytes        = k_row;
            cfg.v_row_bytes        = v_row;
            cfg.idx_row_bytes      = 256;
            cfg.n_slots            = 2;
            cfg.staging_cap_tokens = 128; // exercises dynamic growth under aligned_buffer
            cfg.backing_path       = path;
            cfg.n_io_threads       = 6;
            cfg.o_direct           = o_dir;
            cfg.interleave_kv      = interleave;
            cfg.block_tokens       = 64;

            {
                llama_qwen4_kv_streamer streamer(cfg);
                check(streamer.interleaved_kv() == (interleave == 1), "interleaved_kv matches config");
                check(streamer.io_threads() == 6, "io_threads matches config");
                if (o_dir == 0) {
                    check(!streamer.o_direct_active(), "o_direct=0 keeps O_DIRECT disabled");
                }

                // Track exact expected epoch for every (fa, tok)
                std::vector<std::vector<uint32_t>> expected_epoch(cfg.n_fa_layers, std::vector<uint32_t>(cfg.n_ctx_max, 0));

                auto do_write = [&](uint32_t fa, uint32_t pos, uint32_t cnt, uint32_t epoch) {
                    std::vector<uint8_t> kb((size_t) cnt * k_row);
                    std::vector<uint8_t> vb((size_t) cnt * v_row);
                    std::vector<uint8_t> ib((size_t) cnt * cfg.idx_row_bytes);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        fill_row(kb.data() + (size_t) i * k_row,
                                 vb.data() + (size_t) i * v_row,
                                 ib.data() + (size_t) i * cfg.idx_row_bytes,
                                 k_row, v_row, cfg.idx_row_bytes, fa, pos + i, epoch);
                        expected_epoch[fa][pos + i] = epoch;
                    }
                    streamer.write_tokens(fa, pos, cnt, kb.data(), vb.data(), ib.data());
                };

                // Phase A: Aligned bulk write [0..512) (uses O_DIRECT write path when active)
                for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
                    do_write(fa, 0, 512, 1);
                }

                // Phase B: Single-token unaligned buffered append at 512, 513, 514 + in-place overwrites
                // inside already-written O_DIRECT blocks (pos=7, 63, 64, 511)
                for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
                    do_write(fa, 512, 1, 2);
                    do_write(fa, 513, 1, 2);
                    do_write(fa, 514, 1, 2);
                    do_write(fa, 7,   1, 3);
                    do_write(fa, 63,  1, 3);
                    do_write(fa, 64,  1, 3);
                    do_write(fa, 511, 1, 3);
                }

                // Phase C: Cross-block partial writes spanning 2 blocks [50..80) and 3 blocks [127..257)
                do_write(0, 50,  30,  4);
                do_write(1, 127, 130, 5);

                // Phase D: Buffered partial write to block 3 [195..200) followed IMMEDIATELY by full-block
                // O_DIRECT overwrite of block 3 [192..256) — must never revert to older buffered bytes!
                do_write(2, 195, 5,  6);
                do_write(2, 192, 64, 7);

                // Force reload from storage (O_DIRECT when active) and verify EVERY token [0..515)
                streamer.invalidate_slots();
                bool dense_ok = true;
                for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
                    auto view = streamer.acquire_layer(fa, 515);
                    for (uint32_t t = 0; t < 515; ++t) {
                        if (!verify_row_full(
                                view.k_data + (size_t) t * k_row,
                                view.v_data + (size_t) t * v_row,
                                view.idx_data + (size_t) t * cfg.idx_row_bytes,
                                k_row, v_row, cfg.idx_row_bytes, fa, t, expected_epoch[fa][t])) {
                            dense_ok = false;
                            break;
                        }
                    }
                }
                check(dense_ok, "O_DIRECT/buffered write->read coherence bit-exact across bulk, 1-tok, cross-block & overwrite");

                // Phase E: QSA gather with unsorted/duplicate blocks, compress_ratio=64 + unaligned tail [512..515)
                // plus non-64 compress_ratio=4 and compress_ratio=1!
                const uint32_t unsorted_blks[6] = { 7, 1, 0, 3, 1, 2 }; // dedups to {0,1,2,3,7}
                auto gv64 = streamer.gather_qsa_blocks(2, unsorted_blks, 6, 64, 512, 3, 0);
                bool qsa64_ok = (gv64.n_tokens == 5 * 64 + 3);
                if (qsa64_ok) {
                    const uint32_t expected_blks[5] = { 0, 1, 2, 3, 7 };
                    uint32_t dst = 0;
                    for (uint32_t b : expected_blks) {
                        for (uint32_t off = 0; off < 64; ++off, ++dst) {
                            const uint32_t orig = b * 64 + off;
                            if (!verify_row_full(gv64.k_data + (size_t) dst * k_row,
                                                 gv64.v_data + (size_t) dst * v_row,
                                                 nullptr, k_row, v_row, 0, 2, orig, expected_epoch[2][orig])) {
                                qsa64_ok = false;
                            }
                        }
                    }
                    for (uint32_t off = 0; off < 3; ++off, ++dst) {
                        const uint32_t orig = 512 + off;
                        if (!verify_row_full(gv64.k_data + (size_t) dst * k_row,
                                             gv64.v_data + (size_t) dst * v_row,
                                             nullptr, k_row, v_row, 0, 2, orig, expected_epoch[2][orig])) {
                            qsa64_ok = false;
                        }
                    }
                }
                check(qsa64_ok, "parallel QSA gather bit-exact with unsorted/dup blocks + unaligned tail");

                const uint32_t cr4_blks[5] = { 15, 16, 17, 31, 32 }; // crosses 64-tok block boundaries!
                auto gv4 = streamer.gather_qsa_blocks(0, cr4_blks, 5, 4, 513, 2, 1);
                bool qsa4_ok = (gv4.n_tokens == 5 * 4 + 2);
                if (qsa4_ok) {
                    uint32_t dst = 0;
                    for (uint32_t b : cr4_blks) {
                        for (uint32_t off = 0; off < 4; ++off, ++dst) {
                            const uint32_t orig = b * 4 + off;
                            if (!verify_row_full(gv4.k_data + (size_t) dst * k_row,
                                                 gv4.v_data + (size_t) dst * v_row,
                                                 nullptr, k_row, v_row, 0, 0, orig, expected_epoch[0][orig])) {
                                qsa4_ok = false;
                            }
                        }
                    }
                    for (uint32_t off = 0; off < 2; ++off, ++dst) {
                        const uint32_t orig = 513 + off;
                        if (!verify_row_full(gv4.k_data + (size_t) dst * k_row,
                                             gv4.v_data + (size_t) dst * v_row,
                                             nullptr, k_row, v_row, 0, 0, orig, expected_epoch[0][orig])) {
                            qsa4_ok = false;
                        }
                    }
                }
                check(qsa4_ok, "parallel QSA gather bit-exact with compress_ratio=4 crossing 64-tok block boundaries");

                // compress_ratio=1 (rem_cells scatter-gather across 64-token block boundaries)
                const uint32_t cr1_cells[8] = { 0, 63, 64, 127, 128, 195, 511, 514 };
                auto gv1 = streamer.gather_qsa_blocks(2, cr1_cells, 8, 1, 0, 0, 0);
                bool qsa1_ok = (gv1.n_tokens == 8);
                if (qsa1_ok) {
                    for (uint32_t i = 0; i < 8; ++i) {
                        const uint32_t orig = cr1_cells[i];
                        if (!verify_row_full(gv1.k_data + (size_t) i * k_row,
                                             gv1.v_data + (size_t) i * v_row,
                                             nullptr, k_row, v_row, 0, 2, orig, expected_epoch[2][orig])) {
                            qsa1_ok = false;
                        }
                    }
                }
                check(qsa1_ok, "parallel QSA gather bit-exact with compress_ratio=1 across block boundaries");
            }
            std::remove(path.c_str());
        }
    }

    // 2. Odd non-4K-multiple row sizes (300 B K/V, 120 B Idx) to test block alignment padding
    {
        const std::string path = "/tmp/test_qwen4_kv_oddrow_" + std::to_string(getpid()) + ".bin";
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers   = 2;
        cfg.n_ctx_max     = 200;
        cfg.k_row_bytes   = 300;
        cfg.v_row_bytes   = 300;
        cfg.idx_row_bytes = 120;
        cfg.n_slots       = 2;
        cfg.backing_path  = path;
        cfg.n_io_threads  = 4;
        cfg.o_direct      = 1;
        cfg.interleave_kv = 1;
        cfg.block_tokens  = 64;

        {
            llama_qwen4_kv_streamer streamer(cfg);
            std::vector<uint8_t> kb(195u * 300u);
            std::vector<uint8_t> vb(195u * 300u);
            std::vector<uint8_t> ib(195u * 120u);
            for (uint32_t t = 0; t < 195u; ++t) {
                fill_row(kb.data() + (size_t) t * 300u, vb.data() + (size_t) t * 300u,
                         ib.data() + (size_t) t * 120u, 300u, 300u, 120u, 1, t, 9);
            }
            streamer.write_tokens(1, 0, 195, kb.data(), vb.data(), ib.data());
            streamer.invalidate_slots();
            auto v = streamer.acquire_layer(1, 195);
            bool odd_ok = true;
            for (uint32_t t = 0; t < 195u; ++t) {
                if (!verify_row_full(v.k_data + (size_t) t * 300u, v.v_data + (size_t) t * 300u,
                                     v.idx_data + (size_t) t * 120u, 300u, 300u, 120u, 1, t, 9)) {
                    odd_ok = false;
                    break;
                }
            }
            check(odd_ok, "non-4K-multiple row sizes (300 B) with interleaved padding round-trip bit-exact");

            // Also verify gather_qsa_blocks on full blocks + incomplete trailing block [192..195)
            const uint32_t odd_blks[2] = { 0, 2 };
            auto gv_tail = streamer.gather_qsa_blocks(1, odd_blks, 2, 64, 192, 3, 0);
            bool odd_tail_ok = (gv_tail.n_tokens == 2 * 64 + 3);
            if (odd_tail_ok) {
                uint32_t dst = 0;
                for (uint32_t b : odd_blks) {
                    for (uint32_t off = 0; off < 64; ++off, ++dst) {
                        const uint32_t orig = b * 64 + off;
                        if (!verify_row_full(gv_tail.k_data + (size_t) dst * 300u,
                                             gv_tail.v_data + (size_t) dst * 300u,
                                             nullptr, 300u, 300u, 0, 1, orig, 9)) {
                            odd_tail_ok = false;
                        }
                    }
                }
                for (uint32_t off = 0; off < 3; ++off, ++dst) {
                    const uint32_t orig = 192 + off;
                    if (!verify_row_full(gv_tail.k_data + (size_t) dst * 300u,
                                         gv_tail.v_data + (size_t) dst * 300u,
                                         nullptr, 300u, 300u, 0, 1, orig, 9)) {
                        odd_tail_ok = false;
                    }
                }
            }
            check(odd_tail_ok, "gather_qsa_blocks bit-exact on odd row sizes (300 B) + incomplete trailing block [192..195)");
        }
        std::remove(path.c_str());
    }

    // 2B. Non-4K-multiple io_chunk_kb=65 + O_DIRECT + separate slabs + idx_row_bytes > 0
    //     Regression check: resolve_chunk_kb() rounds up to 4 KiB multiple (68 KiB) so O_DIRECT never hits EINVAL.
    {
        const std::string path = "/tmp/test_qwen4_kv_chunk65_" + std::to_string(getpid()) + ".bin";
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers   = 2;
        cfg.n_ctx_max     = 512;
        cfg.k_row_bytes   = k_row;
        cfg.v_row_bytes   = v_row;
        cfg.idx_row_bytes = 256;
        cfg.n_slots       = 2;
        cfg.backing_path  = path;
        cfg.n_io_threads  = 4;
        cfg.o_direct      = 1;
        cfg.interleave_kv = 0;
        cfg.io_chunk_kb   = 65; // intentionally not divisible by 4!

        {
            llama_qwen4_kv_streamer streamer(cfg);
            // 512 tokens -> 272 KiB K, 272 KiB V, 128 KiB Idx -> forces multi-chunk O_DIRECT pwrite & pread
            std::vector<uint8_t> kb(512u * k_row);
            std::vector<uint8_t> vb(512u * v_row);
            std::vector<uint8_t> ib(512u * cfg.idx_row_bytes);
            for (uint32_t t = 0; t < 512u; ++t) {
                fill_row(kb.data() + (size_t) t * k_row, vb.data() + (size_t) t * v_row,
                         ib.data() + (size_t) t * cfg.idx_row_bytes, k_row, v_row, cfg.idx_row_bytes, 0, t, 77);
            }
            streamer.write_tokens(0, 0, 512, kb.data(), vb.data(), ib.data());
            streamer.invalidate_slots();
            auto v = streamer.acquire_layer(0, 512);
            bool dense65_ok = true;
            for (uint32_t t = 0; t < 512u; ++t) {
                if (!verify_row_full(v.k_data + (size_t) t * k_row, v.v_data + (size_t) t * v_row,
                                     v.idx_data + (size_t) t * cfg.idx_row_bytes,
                                     k_row, v_row, cfg.idx_row_bytes, 0, t, 77)) {
                    dense65_ok = false;
                    break;
                }
            }
            // Also exercise multi-chunk O_DIRECT read_slab_range in gather_qsa_blocks (4 contiguous blocks = 136 KiB > 68 KiB)
            const uint32_t blks[4] = { 1, 2, 3, 4 }; // coalesced 256-tok run starting at odd block (half-page unaligned!)
            auto gv = streamer.gather_qsa_blocks(0, blks, 4, 64, 0, 0, 1);
            bool qsa65_ok = (gv.n_tokens == 256);
            if (qsa65_ok) {
                for (uint32_t i = 0; i < 256u; ++i) {
                    if (!verify_row_full(gv.k_data + (size_t) i * k_row, gv.v_data + (size_t) i * v_row,
                                         nullptr, k_row, v_row, 0, 0, 64u + i, 77)) {
                        qsa65_ok = false;
                        break;
                    }
                }
            }
            check(dense65_ok && qsa65_ok,
                  "io_chunk_kb=65 + O_DIRECT + separate slabs + idx_row_bytes>0 rounds to 4 KiB multiple without EINVAL");
        }
        std::remove(path.c_str());
    }

    // 3. tmpfs automatic silent O_DIRECT fallback (when /dev/shm is writable)
    if (::access("/dev/shm", W_OK) == 0) {
        const std::string shm_path = "/dev/shm/test_qwen4_kv_tmpfs_" + std::to_string(getpid()) + ".bin";
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers   = 2;
        cfg.n_ctx_max     = 256;
        cfg.k_row_bytes   = k_row;
        cfg.v_row_bytes   = v_row;
        cfg.idx_row_bytes = 0;
        cfg.n_slots       = 2;
        cfg.backing_path  = shm_path;
        cfg.n_io_threads  = 4;
        cfg.o_direct      = 1; // requests O_DIRECT -> tmpfs rejects -> must silently fall back!
        cfg.interleave_kv = 1;

        bool no_throw = true;
        bool fallback_exact = false;
        bool direct_active_on_tmpfs = false;
        try {
            llama_qwen4_kv_streamer streamer(cfg);
            direct_active_on_tmpfs = streamer.o_direct_active();
            std::vector<uint8_t> kb(192u * k_row);
            std::vector<uint8_t> vb(192u * v_row);
            for (uint32_t t = 0; t < 192u; ++t) {
                fill_row(kb.data() + (size_t) t * k_row, vb.data() + (size_t) t * v_row,
                         nullptr, k_row, v_row, 0, 0, t, 42);
            }
            streamer.write_tokens(0, 0, 192, kb.data(), vb.data());
            streamer.invalidate_slots();
            auto v = streamer.acquire_layer(0, 192);
            fallback_exact = verify_row_full(v.k_data, v.v_data, nullptr, k_row, v_row, 0, 0, 0, 42) &&
                             verify_row_full(v.k_data + 191u * k_row, v.v_data + 191u * v_row, nullptr, k_row, v_row, 0, 0, 191, 42);
        } catch (...) {
            no_throw = false;
        }
        std::remove(shm_path.c_str());
        std::printf("  tmpfs (/dev/shm) probe: o_direct_active=%s (seamless on both O_DIRECT-capable and legacy tmpfs)\n",
                    direct_active_on_tmpfs ? "true" : "false");
        check(no_throw && fallback_exact,
              "tmpfs (/dev/shm) handles O_DIRECT probe seamlessly (either direct or silent buffered fallback) with bit-exact round-trip");
    }

    // 4. Multi-threaded concurrent stress: prefetch/acquire on even layers + gather/write on odd layers
    {
        const std::string path = "/tmp/test_qwen4_kv_stress_" + std::to_string(getpid()) + ".bin";
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers   = 4;
        cfg.n_ctx_max     = 512;
        cfg.k_row_bytes   = k_row;
        cfg.v_row_bytes   = v_row;
        cfg.idx_row_bytes = 0;
        cfg.n_slots       = 2;
        cfg.backing_path  = path;
        cfg.n_io_threads  = 6;
        cfg.o_direct      = 1;
        cfg.interleave_kv = 1;

        {
            llama_qwen4_kv_streamer streamer(cfg);
            std::vector<uint8_t> kb(512u * k_row);
            std::vector<uint8_t> vb(512u * v_row);
            for (uint32_t fa = 0; fa < 4; ++fa) {
                for (uint32_t t = 0; t < 512u; ++t) {
                    fill_row(kb.data() + (size_t) t * k_row, vb.data() + (size_t) t * v_row,
                             nullptr, k_row, v_row, 0, fa, t, 100);
                }
                streamer.write_tokens(fa, 0, 512, kb.data(), vb.data());
            }
            streamer.invalidate_slots();

            std::atomic<bool> stress_ok{ true };
            // Thread A hammers even layers (slot 0) with prefetch_layer_async + acquire_layer
            std::thread th_a([&] {
                try {
                    for (int iter = 0; iter < 40; ++iter) {
                        const uint32_t fa = (iter & 1) ? 2u : 0u;
                        streamer.prefetch_layer_async(fa, 512);
                        auto v = streamer.acquire_layer(fa, 512);
                        if (!verify_row_full(v.k_data, v.v_data, nullptr, k_row, v_row, 0, fa, 0, 100) ||
                            !verify_row_full(v.k_data + 511u * k_row, v.v_data + 511u * v_row, nullptr, k_row, v_row, 0, fa, 511, 100)) {
                            stress_ok.store(false);
                        }
                    }
                } catch (...) {
                    stress_ok.store(false);
                }
            });
            // Thread B hammers odd layers (slot 1) with gather_qsa_blocks + 1-token write_tokens
            std::thread th_b([&] {
                try {
                    const uint32_t blks[4] = { 0, 3, 5, 7 };
                    std::vector<uint8_t> k1(k_row), v1(v_row);
                    for (int iter = 0; iter < 40; ++iter) {
                        const uint32_t fa = (iter & 1) ? 3u : 1u;
                        const uint32_t ep = 1000u + (uint32_t) iter;
                        fill_row(k1.data(), v1.data(), nullptr, k_row, v_row, 0, fa, 448, ep);
                        streamer.write_tokens(fa, 448, 1, k1.data(), v1.data());
                        auto gv = streamer.gather_qsa_blocks(fa, blks, 4, 64, 0, 0, /*slot_id=*/1);
                        // Block 7 starts at token 448 -> dst index 3 * 64 = 192
                        if (!verify_row_full(gv.k_data + 192u * k_row, gv.v_data + 192u * v_row,
                                             nullptr, k_row, v_row, 0, fa, 448, ep)) {
                            stress_ok.store(false);
                        }
                    }
                } catch (...) {
                    stress_ok.store(false);
                }
            });
            th_a.join();
            th_b.join();
            check(stress_ok.load(), "concurrent B1 prefetch/acquire + B2 gather + write_tokens stress test bit-exact & deadlock-free");
        }
        std::remove(path.c_str());
    }

    // 5. Parallel I/O exception safety: truncate backing file -> parallel workers hit EOF ->
    //    cleanly propagate std::runtime_error (never std::terminate!) and release slot in_flight!
    {
        const std::string path = "/tmp/test_qwen4_kv_eof_" + std::to_string(getpid()) + ".bin";
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers   = 2;
        cfg.n_ctx_max     = 512;
        cfg.k_row_bytes   = k_row;
        cfg.v_row_bytes   = v_row;
        cfg.idx_row_bytes = 0;
        cfg.n_slots       = 2;
        cfg.backing_path  = path;
        cfg.n_io_threads  = 6;
        cfg.o_direct      = 1;
        cfg.interleave_kv = 1;

        {
            llama_qwen4_kv_streamer streamer(cfg);
            const int rc = ::truncate(path.c_str(), 0);
            check(rc == 0, "truncated backing file to 0 for EOF exception-safety test");

            bool caught_dense_eof = false;
            try {
                (void) streamer.acquire_layer(0, 512);
            } catch (const std::runtime_error &) {
                caught_dense_eof = true;
            }
            check(caught_dense_eof, "parallel dense acquire_layer propagates EOF exception cleanly without std::terminate");

            bool caught_qsa_eof = false;
            const uint32_t blks[4] = { 0, 2, 4, 6 };
            try {
                (void) streamer.gather_qsa_blocks(1, blks, 4, 64, 0, 0, 1);
            } catch (const std::runtime_error &) {
                caught_qsa_eof = true;
            }
            check(caught_qsa_eof, "parallel gather_qsa_blocks propagates EOF exception cleanly without std::terminate");

            // Must NOT hang (slots must have in_flight == false after exceptions)
            streamer.invalidate_slots();
            check(true, "invalidate_slots and destructor complete cleanly after parallel I/O exceptions");
        }
        std::remove(path.c_str());
    }

    // 6. Environment variable configuration overrides
    {
        const std::string path = "/tmp/test_qwen4_kv_env_" + std::to_string(getpid()) + ".bin";
        setenv("LLAMA_KV_OFFLOAD_IO_THREADS", "4", 1);
        setenv("LLAMA_KV_OFFLOAD_O_DIRECT", "0", 1);
        setenv("LLAMA_KV_OFFLOAD_INTERLEAVE_KV", "0", 1);
        setenv("LLAMA_KV_OFFLOAD_CHUNK_KB", "256", 1);
        {
            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers   = 2;
            cfg.n_ctx_max     = 256;
            cfg.k_row_bytes   = k_row;
            cfg.v_row_bytes   = v_row;
            cfg.idx_row_bytes = 0;
            cfg.n_slots       = 2;
            cfg.backing_path  = path;
            llama_qwen4_kv_streamer streamer(cfg);
            check(streamer.io_threads() == 4, "LLAMA_KV_OFFLOAD_IO_THREADS=4 applied");
            check(!streamer.o_direct_active(), "LLAMA_KV_OFFLOAD_O_DIRECT=0 applied");
            check(!streamer.interleaved_kv(), "LLAMA_KV_OFFLOAD_INTERLEAVE_KV=0 applied");
        }
        unsetenv("LLAMA_KV_OFFLOAD_IO_THREADS");
        unsetenv("LLAMA_KV_OFFLOAD_O_DIRECT");
        unsetenv("LLAMA_KV_OFFLOAD_INTERLEAVE_KV");
        unsetenv("LLAMA_KV_OFFLOAD_CHUNK_KB");

        // Overflow clamp test: 2^32 in env must clamp to 32 threads (never wrap to 0 on uint32_t cast!)
        setenv("LLAMA_KV_OFFLOAD_IO_THREADS", "4294967296", 1);
        setenv("LLAMA_KV_OFFLOAD_CHUNK_KB", "4294967296", 1);
        {
            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers   = 2;
            cfg.n_ctx_max     = 256;
            cfg.k_row_bytes   = k_row;
            cfg.v_row_bytes   = v_row;
            cfg.idx_row_bytes = 0;
            cfg.n_slots       = 2;
            cfg.backing_path  = path;
            llama_qwen4_kv_streamer streamer(cfg);
            check(streamer.io_threads() == 32, "LLAMA_KV_OFFLOAD_IO_THREADS=2^32 clamps to 32 without narrowing wraparound");
        }
        unsetenv("LLAMA_KV_OFFLOAD_IO_THREADS");
        unsetenv("LLAMA_KV_OFFLOAD_CHUNK_KB");
        std::remove(path.c_str());
    }
}

static void test_qsa_hot_block_lru_cache() {
    std::printf("\n=== Path-B QSA Hot-Block RAM LRU Cache (Hit/Evict/Coherence/Concurrency) ===\n");

    auto fill_row = [](uint8_t * kr, uint8_t * vr, uint32_t k_row, uint32_t v_row,
                       uint32_t fa, uint32_t tok, uint32_t epoch) {
        const uint8_t tk = (uint8_t) ((fa * 31u + tok * 7u + epoch * 13u + 3u) & 0xFFu);
        const uint8_t tv = (uint8_t) ((fa * 53u + tok * 11u + epoch * 17u + 9u) & 0xFFu);
        std::memset(kr, tk, k_row);
        std::memset(vr, tv, v_row);
        std::memcpy(kr, &fa, 4);
        std::memcpy(kr + 4, &tok, 4);
        std::memcpy(kr + 8, &epoch, 4);
        std::memcpy(vr, &tok, 4);
        std::memcpy(vr + 4, &fa, 4);
        std::memcpy(vr + 8, &epoch, 4);
    };

    auto verify_row = [](const uint8_t * kr, const uint8_t * vr, uint32_t k_row, uint32_t v_row,
                         uint32_t fa, uint32_t tok, uint32_t epoch) -> bool {
        uint32_t g0 = 0, g1 = 0, g2 = 0;
        std::memcpy(&g0, kr, 4);
        std::memcpy(&g1, kr + 4, 4);
        std::memcpy(&g2, kr + 8, 4);
        if (g0 != fa || g1 != tok || g2 != epoch) return false;
        std::memcpy(&g0, vr, 4);
        std::memcpy(&g1, vr + 4, 4);
        std::memcpy(&g2, vr + 8, 4);
        if (g0 != tok || g1 != fa || g2 != epoch) return false;
        const uint8_t tk = (uint8_t) ((fa * 31u + tok * 7u + epoch * 13u + 3u) & 0xFFu);
        const uint8_t tv = (uint8_t) ((fa * 53u + tok * 11u + epoch * 17u + 9u) & 0xFFu);
        return kr[k_row - 1] == tk && vr[v_row - 1] == tv;
    };

    const uint32_t k_row = (uint32_t) ggml_row_size(GGML_TYPE_Q8_0, 512); // 544 B
    const uint32_t v_row = k_row;
    const size_t block_bytes = 64u * ((size_t) k_row + (size_t) v_row);   // 69,632 B (68 KiB)

    // 1. Hit / Miss / Strict LRU Eviction / Byte Ceiling + Partial Overwrite Invalidation
    //    verified on BOTH interleaved and separate slab layouts.
    for (int interleave : { 1, 0 }) {
        const std::string path = "/tmp/test_qwen4_qsa_lru_" + std::to_string(interleave) + "_" + std::to_string(getpid()) + ".bin";
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers           = 4;
        cfg.n_ctx_max             = 1024;
        cfg.k_row_bytes           = k_row;
        cfg.v_row_bytes           = v_row;
        cfg.idx_row_bytes         = 0;
        cfg.n_slots               = 2;
        cfg.backing_path          = path;
        cfg.n_io_threads          = 4;
        cfg.o_direct              = 1;
        cfg.interleave_kv         = interleave;
        cfg.block_tokens          = 64;
        cfg.qsa_block_cache_bytes = 4u * block_bytes; // Exact 4-block budget!

        {
            llama_qwen4_kv_streamer streamer(cfg);
            check(streamer.qsa_cache_capacity_bytes() == 4u * block_bytes, "QSA LRU capacity matches config");
            check(streamer.qsa_cache_bytes() == 0, "QSA LRU starts empty at 0 bytes");

            std::vector<std::vector<uint32_t>> expected_epoch(cfg.n_fa_layers, std::vector<uint32_t>(cfg.n_ctx_max, 0));
            auto do_write = [&](uint32_t fa, uint32_t pos, uint32_t cnt, uint32_t epoch) {
                std::vector<uint8_t> kb((size_t) cnt * k_row);
                std::vector<uint8_t> vb((size_t) cnt * v_row);
                for (uint32_t i = 0; i < cnt; ++i) {
                    fill_row(kb.data() + (size_t) i * k_row, vb.data() + (size_t) i * v_row,
                             k_row, v_row, fa, pos + i, epoch);
                    expected_epoch[fa][pos + i] = epoch;
                }
                streamer.write_tokens(fa, pos, cnt, kb.data(), vb.data());
            };

            for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
                do_write(fa, 0, 515, 1); // 8 full blocks + 3 tail tokens
            }

            // Cold gather of 4 blocks -> 4 misses, 0 hits, 0 evictions, cache == 4 blocks
            const uint32_t b0123[4] = { 0, 1, 2, 3 };
            auto gv0 = streamer.gather_qsa_blocks(0, b0123, 4, 64, 0, 0, 0);
            auto st0 = streamer.get_stats();
            bool ok0 = (gv0.n_tokens == 256);
            for (uint32_t t = 0; ok0 && t < 256; ++t) {
                if (!verify_row(gv0.k_data + (size_t) t * k_row, gv0.v_data + (size_t) t * v_row,
                                k_row, v_row, 0, t, expected_epoch[0][t])) ok0 = false;
            }
            check(ok0, "QSA LRU cold gather bit-exact");
            check(st0.qsa_cache_hits == 0 && st0.qsa_cache_misses == 4 && st0.qsa_cache_evictions == 0,
                  "QSA LRU cold gather counts 0 hits, 4 misses, 0 evictions");
            check(st0.qsa_cache_bytes == 4u * block_bytes, "QSA LRU live bytes == 4 blocks");

            // Repeat same 4 blocks -> 100% RAM hit (0 new syscalls, 0 new disk bytes!)
            auto gv1 = streamer.gather_qsa_blocks(0, b0123, 4, 64, 0, 0, 0);
            auto st1 = streamer.get_stats();
            bool ok1 = (gv1.n_tokens == 256);
            for (uint32_t t = 0; ok1 && t < 256; ++t) {
                if (!verify_row(gv1.k_data + (size_t) t * k_row, gv1.v_data + (size_t) t * v_row,
                                k_row, v_row, 0, t, expected_epoch[0][t])) ok1 = false;
            }
            check(ok1, "QSA LRU warm 100% hit gather bit-exact");
            check(st1.qsa_cache_hits == 4 && st1.qsa_cache_misses == 4, "QSA LRU 100% hit incremented hits by 4");
            check(st1.qsa_pread_syscalls == st0.qsa_pread_syscalls && st1.qsa_gather_bytes == st0.qsa_gather_bytes,
                  "QSA LRU 100% hit performs 0 pread syscalls and 0 UFS bytes");

            // Promote {0, 1} to MRU so {2, 3} are LRU, then gather {4, 5} -> must evict {2, 3}
            const uint32_t b01[2] = { 0, 1 };
            (void) streamer.gather_qsa_blocks(0, b01, 2, 64, 0, 0, 0);
            const uint32_t b45[2] = { 4, 5 };
            auto gv45 = streamer.gather_qsa_blocks(0, b45, 2, 64, 0, 0, 0);
            auto st2 = streamer.get_stats();
            check(st2.qsa_cache_evictions == 2 && st2.qsa_cache_bytes == 4u * block_bytes,
                  "QSA LRU evicts exactly 2 LRU blocks and respects byte ceiling");
            check(gv45.n_tokens == 128 &&
                  verify_row(gv45.k_data, gv45.v_data, k_row, v_row, 0, 4u * 64u, 1) &&
                  verify_row(gv45.k_data + 127u * k_row, gv45.v_data + 127u * v_row, k_row, v_row, 0, 6u * 64u - 1u, 1),
                  "QSA LRU post-eviction gather bit-exact");

            // Verify {0, 1} survived (2 hits, 0 misses) while {2, 3} were evicted (2 misses)
            const uint64_t hits_before = st2.qsa_cache_hits;
            const uint64_t miss_before = st2.qsa_cache_misses;
            (void) streamer.gather_qsa_blocks(0, b01, 2, 64, 0, 0, 0);
            auto st3 = streamer.get_stats();
            check(st3.qsa_cache_hits == hits_before + 2 && st3.qsa_cache_misses == miss_before,
                  "QSA LRU kept MRU blocks {0, 1} resident");
            const uint32_t b23[2] = { 2, 3 };
            (void) streamer.gather_qsa_blocks(0, b23, 2, 64, 0, 0, 0);
            auto st4 = streamer.get_stats();
            check(st4.qsa_cache_misses == miss_before + 2 && st4.qsa_cache_bytes == 4u * block_bytes,
                  "QSA LRU evicted LRU blocks {2, 3} accurately");

            // Write invalidation: single-token mid-block overwrite + cross-block partial overwrite
            (void) streamer.gather_qsa_blocks(0, b0123, 4, 64, 0, 0, 0); // cache now holds {0, 1, 2, 3}
            do_write(0, 64 + 17, 1, 2); // single token inside block 1
            check(streamer.qsa_cache_bytes() == 3u * block_bytes,
                  "single-token write immediately invalidates exact affected block in QSA LRU");
            do_write(0, 50, 30, 3); // crosses block 0 [50..64) and block 1 [64..80)
            check(streamer.qsa_cache_bytes() == 2u * block_bytes,
                  "cross-block partial write immediately invalidates both affected blocks");

            auto gv_inv = streamer.gather_qsa_blocks(0, b0123, 4, 64, 0, 0, 0);
            bool ok_inv = (gv_inv.n_tokens == 256);
            for (uint32_t t = 0; ok_inv && t < 256; ++t) {
                if (!verify_row(gv_inv.k_data + (size_t) t * k_row, gv_inv.v_data + (size_t) t * v_row,
                                k_row, v_row, 0, t, expected_epoch[0][t])) ok_inv = false;
            }
            check(ok_inv, "QSA LRU post-partial-write gather 100% bit-exact (zero stale bytes)");

            // Tail block caching + single-token tail append invalidation
            const uint32_t b0[1] = { 0 };
            (void) streamer.gather_qsa_blocks(0, b0, 1, 64, 512, 3, 0); // caches tail block 8
            do_write(0, 515, 1, 4); // append token 515 into block 8
            auto gv_tail = streamer.gather_qsa_blocks(0, b0, 1, 64, 512, 4, 0);
            bool ok_tail = (gv_tail.n_tokens == 68);
            for (uint32_t i = 0; ok_tail && i < 4; ++i) {
                if (!verify_row(gv_tail.k_data + (size_t) (64u + i) * k_row,
                                gv_tail.v_data + (size_t) (64u + i) * v_row,
                                k_row, v_row, 0, 512u + i, expected_epoch[0][512u + i])) ok_tail = false;
            }
            check(ok_tail, "QSA LRU tail block append invalidation bit-exact");

            // Dense async prefetch reuses warm hot blocks without thrashing LRU cache
            streamer.invalidate_slots();
            check(streamer.qsa_cache_bytes() == 0, "invalidate_slots clears QSA LRU cache to 0 bytes");
            (void) streamer.gather_qsa_blocks(0, b0123, 4, 64, 0, 0, 0); // warm {0, 1, 2, 3}
            const auto st_pre_b1 = streamer.get_stats();
            streamer.prefetch_layer_async(0, 515);
            auto dv = streamer.acquire_layer(0, 515);
            const auto st_post_b1 = streamer.get_stats();
            bool ok_b1 = (dv.n_tokens == 515);
            for (uint32_t t = 0; ok_b1 && t < 515; ++t) {
                if (!verify_row(dv.k_data + (size_t) t * k_row, dv.v_data + (size_t) t * v_row,
                                k_row, v_row, 0, t, expected_epoch[0][t])) ok_b1 = false;
            }
            check(ok_b1, "dense prefetch_layer_async with warm QSA LRU cache is 100% bit-exact");
            check(st_post_b1.qsa_cache_hits == st_pre_b1.qsa_cache_hits + 4,
                  "dense prefetch served all 4 warm hot blocks directly from RAM LRU");
            check(st_post_b1.prefetch_bytes < (uint64_t) 515u * (k_row + v_row),
                  "dense prefetch reduced cold storage bytes read via hot-block cache hits");
            check(streamer.qsa_cache_bytes() == 4u * block_bytes,
                  "dense prefetch did not thrash QSA LRU cache");

            // Explicit invalidation & dynamic budget release to 0
            streamer.invalidate_tokens(0, 64, 1);
            check(streamer.qsa_cache_bytes() == 3u * block_bytes, "invalidate_tokens evicts targeted block");
            streamer.invalidate_layer(0);
            check(streamer.qsa_cache_bytes() == 0, "invalidate_layer clears layer blocks to 0");
            (void) streamer.gather_qsa_blocks(0, b0123, 4, 64, 0, 0, 0);
            check(streamer.qsa_cache_bytes() == 4u * block_bytes, "QSA LRU refilled after invalidate_layer");
            streamer.set_qsa_cache_bytes(2u * block_bytes);
            check(streamer.qsa_cache_bytes() == 2u * block_bytes, "set_qsa_cache_bytes shrinks live RAM immediately");
            streamer.set_qsa_cache_bytes(0);
            check(streamer.qsa_cache_bytes() == 0 && streamer.qsa_cache_capacity_bytes() == 0,
                  "set_qsa_cache_bytes(0) releases 100% cache RAM and disables cache immediately");
        }
        std::remove(path.c_str());
    }

    // 2. Disabled (0), sub-block budget, and LLAMA_QWEN4_KV_QSA_CACHE_MB env resolution & overflow clamp
    {
        const std::string path = "/tmp/test_qwen4_qsa_lru_env_" + std::to_string(getpid()) + ".bin";
        unsetenv("LLAMA_QWEN4_KV_QSA_CACHE_MB");
        {
            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers = 2; cfg.n_ctx_max = 256; cfg.k_row_bytes = k_row; cfg.v_row_bytes = v_row;
            cfg.idx_row_bytes = 0; cfg.n_slots = 2; cfg.backing_path = path;
            llama_qwen4_kv_streamer s(cfg);
            check(s.qsa_cache_capacity_bytes() == 0 && s.qsa_cache_bytes() == 0,
                  "default config with unset env disables QSA cache safely (0 B)");
            const uint32_t blks[2] = { 0, 1 };
            (void) s.gather_qsa_blocks(0, blks, 2, 64, 0, 0, 0);
            const auto st = s.get_stats();
            check(st.qsa_cache_hits == 0 && st.qsa_cache_misses == 0 && st.qsa_cache_bytes == 0,
                  "disabled QSA cache reports 0 hits, 0 misses, 0 bytes");
        }
        setenv("LLAMA_QWEN4_KV_QSA_CACHE_MB", "16", 1);
        {
            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers = 2; cfg.n_ctx_max = 256; cfg.k_row_bytes = k_row; cfg.v_row_bytes = v_row;
            cfg.idx_row_bytes = 0; cfg.n_slots = 2; cfg.backing_path = path;
            llama_qwen4_kv_streamer s_auto(cfg);
            check(s_auto.qsa_cache_capacity_bytes() == 16ull * 1024ull * 1024ull,
                  "LLAMA_QWEN4_KV_QSA_CACHE_MB=16 applied when config uses kQsaCacheBytesAuto");

            cfg.qsa_block_cache_bytes = 0;
            llama_qwen4_kv_streamer s_off(cfg);
            check(s_off.qsa_cache_capacity_bytes() == 0,
                  "explicit qsa_block_cache_bytes=0 overrides LLAMA_QWEN4_KV_QSA_CACHE_MB");

            cfg.qsa_block_cache_bytes = 1024; // smaller than 1 block (69,632 B)
            llama_qwen4_kv_streamer s_tiny(cfg);
            const uint32_t blks[2] = { 0, 1 };
            (void) s_tiny.gather_qsa_blocks(0, blks, 2, 64, 0, 0, 0);
            check(s_tiny.qsa_cache_bytes() == 0, "sub-block budget safely caches 0 blocks without exceeding cap");
        }
        setenv("LLAMA_QWEN4_KV_QSA_CACHE_MB", "999999999999", 1);
        {
            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers = 2; cfg.n_ctx_max = 256; cfg.k_row_bytes = k_row; cfg.v_row_bytes = v_row;
            cfg.idx_row_bytes = 0; cfg.n_slots = 2; cfg.backing_path = path;
            llama_qwen4_kv_streamer s_clamp(cfg);
            check(s_clamp.qsa_cache_capacity_bytes() == 1024ull * 1024ull * 1024ull,
                  "LLAMA_QWEN4_KV_QSA_CACHE_MB overflow clamps safely to 1024 MiB");
        }
        unsetenv("LLAMA_QWEN4_KV_QSA_CACHE_MB");
        std::remove(path.c_str());
    }

    // 3. Multi-threaded concurrency & coherence stress:
    //    Thread A: dense prefetch/acquire (slot 0, even layers)
    //    Thread B: write_tokens + gather_qsa_blocks (slot 1, odd layers, bit-exact epoch check)
    //    Thread C: concurrent budget resize / clear_qsa_cache / invalidate_tokens / stats polling
    {
        const std::string path = "/tmp/test_qwen4_qsa_lru_mt_" + std::to_string(getpid()) + ".bin";
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers           = 4;
        cfg.n_ctx_max             = 512;
        cfg.k_row_bytes           = k_row;
        cfg.v_row_bytes           = v_row;
        cfg.idx_row_bytes         = 0;
        cfg.n_slots               = 2;
        cfg.backing_path          = path;
        cfg.n_io_threads          = 6;
        cfg.o_direct              = 1;
        cfg.interleave_kv         = 1;
        cfg.qsa_block_cache_bytes = 8u * block_bytes;

        {
            llama_qwen4_kv_streamer streamer(cfg);
            std::vector<uint8_t> kb(512u * k_row), vb(512u * v_row);
            for (uint32_t fa = 0; fa < 4; ++fa) {
                for (uint32_t t = 0; t < 512u; ++t) {
                    fill_row(kb.data() + (size_t) t * k_row, vb.data() + (size_t) t * v_row, k_row, v_row, fa, t, 100);
                }
                streamer.write_tokens(fa, 0, 512, kb.data(), vb.data());
            }

            std::atomic<bool> stop_c{ false };
            std::atomic<bool> ok{ true };

            std::thread th_a([&] {
                try {
                    const uint32_t blks[4] = { 0, 2, 4, 6 };
                    for (int iter = 0; iter < 50; ++iter) {
                        const uint32_t fa = (iter & 1) ? 2u : 0u;
                        auto gv = streamer.gather_qsa_blocks(fa, blks, 4, 64, 0, 0, 0);
                        if (!verify_row(gv.k_data, gv.v_data, k_row, v_row, fa, 0, 100) ||
                            !verify_row(gv.k_data + 192u * k_row, gv.v_data + 192u * v_row, k_row, v_row, fa, 384, 100)) {
                            ok.store(false);
                        }
                        streamer.prefetch_layer_async(fa, 512);
                        auto dv = streamer.acquire_layer(fa, 512);
                        if (!verify_row(dv.k_data, dv.v_data, k_row, v_row, fa, 0, 100) ||
                            !verify_row(dv.k_data + 511u * k_row, dv.v_data + 511u * v_row, k_row, v_row, fa, 511, 100)) {
                            ok.store(false);
                        }
                    }
                } catch (...) {
                    ok.store(false);
                }
            });

            std::thread th_b([&] {
                try {
                    const uint32_t blks[4] = { 0, 3, 5, 7 };
                    std::vector<uint8_t> k1(k_row), v1(v_row);
                    for (int iter = 0; iter < 60; ++iter) {
                        const uint32_t fa = (iter & 1) ? 3u : 1u;
                        const uint32_t ep = 2000u + (uint32_t) iter;
                        fill_row(k1.data(), v1.data(), k_row, v_row, fa, 448, ep);
                        streamer.write_tokens(fa, 448, 1, k1.data(), v1.data());
                        auto gv = streamer.gather_qsa_blocks(fa, blks, 4, 64, 0, 0, 1);
                        if (!verify_row(gv.k_data + 192u * k_row, gv.v_data + 192u * v_row, k_row, v_row, fa, 448, ep) ||
                            !verify_row(gv.k_data + 193u * k_row, gv.v_data + 193u * v_row, k_row, v_row, fa, 449, 100)) {
                            ok.store(false);
                        }
                    }
                } catch (...) {
                    ok.store(false);
                }
            });

            std::thread th_c([&] {
                try {
                    int iter = 0;
                    while (!stop_c.load(std::memory_order_acquire)) {
                        const size_t cap = (iter % 3 == 0) ? 0u : ((iter % 3 == 1) ? 4u * block_bytes : 8u * block_bytes);
                        streamer.set_qsa_cache_bytes(cap);
                        if (iter % 5 == 0) {
                            streamer.clear_qsa_cache();
                        }
                        if (iter % 7 == 0) {
                            streamer.invalidate_tokens_all_layers(0, 64);
                        }
                        const auto st = streamer.get_stats();
                        if (st.qsa_cache_bytes > 8u * block_bytes) {
                            ok.store(false);
                        }
                        ++iter;
                        std::this_thread::yield();
                    }
                } catch (...) {
                    ok.store(false);
                }
            });

            th_a.join();
            th_b.join();
            stop_c.store(true, std::memory_order_release);
            th_c.join();
            check(ok.load(), "QSA LRU 3-thread concurrent gather + write + prefetch + dynamic clear/resize stress bit-exact & deadlock-free");
        }
        std::remove(path.c_str());
    }
}

static void test_1m_sparse_streaming_and_zero_leak() {
    std::printf("\n=== Test 6: 1M Sparse KV Streaming, Bounded Host Staging & Zero-Leak Lifecycle ===\n");

    const std::string backing = "/tmp/test_qwen4_1m_sparse_" + std::to_string(getpid()) + ".bin";
    const uint32_t k_row = (uint32_t) ggml_row_size(GGML_TYPE_Q8_0, 512); // 544 B
    const uint32_t v_row = (uint32_t) ggml_row_size(GGML_TYPE_Q8_0, 512); // 544 B

    llama_qwen4_kv_streamer::config cfg{};
    cfg.n_fa_layers        = 10;
    cfg.n_ctx_max          = 1048576; // full 1M context (10.625 GiB sparse backing file!)
    cfg.k_row_bytes        = k_row;
    cfg.v_row_bytes        = v_row;
    cfg.idx_row_bytes      = 0;
    cfg.n_slots            = 2;
    cfg.staging_cap_tokens = 512;
    cfg.backing_path       = backing;
    cfg.unlink_on_open     = true;
    cfg.unlink_on_close    = true;

    {
        llama_qwen4_kv_streamer streamer(cfg);

        // Immediately unlinked on open -> immune to SIGKILL / LMKD flash leaks
        struct stat st{};
        check(::stat(backing.c_str(), &st) != 0 && errno == ENOENT,
              "1M streamer unlink_on_open immediately removes path from directory");
        check(streamer.staging_capacity_tokens() == 512,
              "1M streamer starts with bounded 512-token host staging cap");

        // Write 64-token blocks spanning 0 -> 1,048,575 (> 4 GiB offsets across all 10 layers -> ~10.6 GiB!)
        const uint32_t test_blocks[] = { 0u, 1024u, 4096u, 8192u, 16383u };
        const uint32_t B = 64u;
        std::vector<uint8_t> k_blk((size_t) B * k_row);
        std::vector<uint8_t> v_blk((size_t) B * v_row);

        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            for (uint32_t blk : test_blocks) {
                const uint32_t pos = blk * B;
                for (uint32_t t = 0; t < B; ++t) {
                    const uint32_t gpos = pos + t;
                    uint8_t * kr = k_blk.data() + (size_t) t * k_row;
                    uint8_t * vr = v_blk.data() + (size_t) t * v_row;
                    std::memset(kr, (uint8_t) ((fa * 17 + blk * 3 + t) & 0xFF), k_row);
                    std::memset(vr, (uint8_t) ((fa * 29 + blk * 5 + t) & 0xFF), v_row);
                    std::memcpy(kr, &fa, sizeof(fa));
                    std::memcpy(kr + 4, &gpos, sizeof(gpos));
                    std::memcpy(vr, &gpos, sizeof(gpos));
                    std::memcpy(vr + 4, &fa, sizeof(fa));
                }
                streamer.write_tokens(fa, pos, B, k_blk.data(), v_blk.data());
            }
        }

        // Critical 1M invariant: writing up to pos=1,048,575 MUST NOT bloat host staging slots!
        check(streamer.staging_capacity_tokens() == 512,
              "1M write_tokens up to pos=1,048,575 keeps host staging cap at 512 (no 2.13 GiB bloat)");
        check(streamer.staging_ram_bytes() < 2u * 1024u * 1024u,
              "1M host staging RAM stays < 2 MiB while full_resident_ram_bytes == 10.625 GiB");
        check(streamer.full_resident_ram_bytes() == 10ull * 1048576ull * (k_row + v_row),
              "1M full_resident_ram_bytes matches exact 10.625 GiB");

        // Verify bit-exact QSA block-sparse gather across all 10 layers including layer 9 @ ~10.6 GiB offset!
        bool all_1m_exact = true;
        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            auto view = streamer.gather_qsa_blocks(fa, test_blocks, 5u, B, 0u, 0u, fa % 2u);
            if (view.n_tokens != 5u * B) {
                all_1m_exact = false;
                break;
            }
            for (uint32_t bi = 0; bi < 5u; ++bi) {
                const uint32_t blk = test_blocks[bi];
                for (uint32_t t : { 0u, 31u, 63u }) {
                    const uint32_t gpos = blk * B + t;
                    const uint32_t dst_t = bi * B + t;
                    const uint8_t * kr = view.k_data + (size_t) dst_t * k_row;
                    const uint8_t * vr = view.v_data + (size_t) dst_t * v_row;
                    uint32_t got_fa = 0, got_pos = 0, got_vpos = 0, got_vfa = 0;
                    std::memcpy(&got_fa, kr, 4);
                    std::memcpy(&got_pos, kr + 4, 4);
                    std::memcpy(&got_vpos, vr, 4);
                    std::memcpy(&got_vfa, vr + 4, 4);
                    if (got_fa != fa || got_pos != gpos || got_vpos != gpos || got_vfa != fa) {
                        all_1m_exact = false;
                    }
                }
            }
        }
        check(all_1m_exact, "1M sparse QSA gather across 10 layers (up to 10.625 GiB file offset) is 100% bit-exact");
        check(streamer.staging_capacity_tokens() == 512,
              "1M QSA gather of 320 tokens keeps host staging cap at 512");

        // Grow staging explicitly, then verify reset_backing_storage() shrinks staging AND punches blocks to 0
        const size_t initial_bytes = 4u * 512 * k_row;
        const size_t grown_bytes = 4u * 4096 * k_row;
        check(streamer.staging_ram_bytes() == initial_bytes && streamer.staging_growth_peak_bytes(512) == 0,
              "initial staging slots need no extra headroom for a 512-token read");
        check(streamer.staging_growth_peak_bytes(4096) == grown_bytes - initial_bytes + 512 * k_row,
              "peak staging growth includes one overlapping old allocation");
        streamer.ensure_staging_capacity(4096);
        check(streamer.staging_capacity_tokens() == 4096, "staging cap grew to 4096 on demand");
        check(streamer.staging_ram_bytes() == grown_bytes && streamer.staging_growth_peak_bytes(4096) == 0,
              "grown slots are fully charged and need no further growth");
        streamer.reset_backing_storage();
        check(streamer.staging_ram_bytes() == initial_bytes, "reset releases the extra staging allocations");
        check(streamer.staging_capacity_tokens() == 512,
              "reset_backing_storage() shrinks host staging back to initial 512 tokens");

        // Reading back a previously written 1M block after reset_backing_storage() must yield all zeros
        auto view_zero = streamer.gather_qsa_blocks(9u, &test_blocks[4], 1u, B, 0u, 0u, 1u);
        bool all_zero = true;
        for (size_t i = 0; i < (size_t) B * k_row; ++i) {
            if (view_zero.k_data[i] != 0 || view_zero.v_data[i] != 0) {
                all_zero = false;
                break;
            }
        }
        check(all_zero, "reset_backing_storage() punches sparse 1M file blocks back to zero");
    }

    struct stat st_after{};
    check(::stat(backing.c_str(), &st_after) != 0 && errno == ENOENT,
          "zero backing file left after 1M streamer destruction");
    std::printf("  [1M Sparse Streamer] all 1M offset, bounded staging, and zero-leak checks PASSED!\n");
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

static void test_zero_fdatasync_and_block_dedup() {
    std::printf("\n=== Test: Zero-fdatasync Unaligned O_DIRECT, Tail-Block RAM Hit & 64-Tok Block Dedup ===\n");
    const uint32_t k_row = 544;
    const uint32_t v_row = 544;
    const std::string path = "/tmp/test_qwen4_zero_fsync_" + std::to_string(getpid()) + ".bin";

    auto fill_row = [](uint8_t * k, uint8_t * v, uint32_t kr, uint32_t vr, uint32_t fa, uint32_t tok, uint32_t epoch) {
        const uint32_t seed_k = (fa * 0x9e3779b1u) ^ (tok * 0x85ebca6bu) ^ (epoch * 0xc2b2ae35u) ^ 0x11111111u;
        const uint32_t seed_v = (fa * 0x9e3779b1u) ^ (tok * 0x85ebca6bu) ^ (epoch * 0xc2b2ae35u) ^ 0x77777777u;
        for (uint32_t i = 0; i < kr; ++i) {
            k[i] = (uint8_t) ((seed_k + i * 31u) & 0xFFu);
        }
        for (uint32_t i = 0; i < vr; ++i) {
            v[i] = (uint8_t) ((seed_v + i * 37u) & 0xFFu);
        }
    };
    auto verify_row = [](const uint8_t * k, const uint8_t * v, uint32_t kr, uint32_t vr, uint32_t fa, uint32_t tok, uint32_t epoch) -> bool {
        const uint32_t seed_k = (fa * 0x9e3779b1u) ^ (tok * 0x85ebca6bu) ^ (epoch * 0xc2b2ae35u) ^ 0x11111111u;
        const uint32_t seed_v = (fa * 0x9e3779b1u) ^ (tok * 0x85ebca6bu) ^ (epoch * 0xc2b2ae35u) ^ 0x77777777u;
        for (uint32_t i = 0; i < kr; ++i) {
            if (k[i] != (uint8_t) ((seed_k + i * 31u) & 0xFFu)) return false;
        }
        for (uint32_t i = 0; i < vr; ++i) {
            if (v[i] != (uint8_t) ((seed_v + i * 37u) & 0xFFu)) return false;
        }
        return true;
    };

    // 1. Unaligned 13-token chat prefix + multi-chunk 1024-tok prefill + 6-tok decode appends + overwrites + reset
    {
        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers   = 4;
        cfg.n_ctx_max     = 8192;
        cfg.k_row_bytes   = k_row;
        cfg.v_row_bytes   = v_row;
        cfg.idx_row_bytes = 0;
        cfg.n_slots       = 2;
        cfg.backing_path  = path;
        cfg.o_direct      = 1;
        cfg.interleave_kv = 1;
        cfg.block_tokens  = 64;
        cfg.unlink_on_open = true;
        cfg.unlink_on_close = true;
        cfg.qsa_block_cache_bytes = 0; // explicitly test cache=0 block dedup + tail-block zero-readback

        llama_qwen4_kv_streamer streamer(cfg);
        std::vector<std::vector<uint32_t>> expected_epoch(cfg.n_fa_layers, std::vector<uint32_t>(cfg.n_ctx_max, 0));
        auto do_write = [&](uint32_t fa, uint32_t pos, uint32_t cnt, uint32_t epoch) {
            std::vector<uint8_t> kb((size_t) cnt * k_row);
            std::vector<uint8_t> vb((size_t) cnt * v_row);
            for (uint32_t i = 0; i < cnt; ++i) {
                fill_row(kb.data() + (size_t) i * k_row, vb.data() + (size_t) i * v_row,
                         k_row, v_row, fa, pos + i, epoch);
                expected_epoch[fa][pos + i] = epoch;
            }
            streamer.write_tokens(fa, pos, cnt, kb.data(), vb.data());
        };

        // Mimic real App Qwen4 chat template: 13-token header followed by 1024-token prefill chunks
        // (13 % 64 != 0 -> every chunk has BOTH unaligned leading AND trailing partial blocks!)
        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            do_write(fa, 0, 13, 1);
            do_write(fa, 13, 1024, 1);
            do_write(fa, 1037, 1024, 1);
            // 10 consecutive 6-token speculative decode appends across block boundaries
            uint32_t p = 2061;
            for (uint32_t step = 0; step < 10; ++step) {
                do_write(fa, p, 6, 2 + step);
                p += 6;
            }
            // Mid-block partial overwrite inside an earlier flushed block (exercises O_DIRECT RMW)
            do_write(fa, 128 + 11, 19, 99);
            // Full-block overwrite spanning a previously cached tail block
            do_write(fa, 192, 128, 100);
        }

        const uint32_t total_live = 2061 + 60;
        const auto st_writes = streamer.get_stats();
        check(st_writes.fdatasync_calls == 0,
              "unaligned 13-tok prefix + 1024-tok prefill + 6-tok decode + RMW performs 0 fdatasync calls");

        // Verify 100% bit-exact dense readback across all 4 layers
        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            auto dv = streamer.acquire_layer(fa, total_live);
            bool ok = (dv.n_tokens == total_live);
            for (uint32_t t = 0; ok && t < total_live; ++t) {
                if (!verify_row(dv.k_data + (size_t) t * k_row, dv.v_data + (size_t) t * v_row,
                                k_row, v_row, fa, t, expected_epoch[fa][t])) {
                    ok = false;
                }
            }
            check(ok, "zero-fdatasync dense readback bit-exact across all unaligned writes & RMW");
        }
        check(streamer.get_stats().fdatasync_calls == 0, "dense readback after unaligned writes keeps fdatasync_calls == 0");

        // Verify 64-token block deduplication with cache=0:
        // Request 8 scattered r=4 QSA blocks ALL inside the SAME 64-token interleaved block 0
        // (r=4 blocks {0, 2, 4, 6, 8, 10, 12, 14} -> tokens [0..3], [8..11], ..., [56..59])
        // Must issue at most 1 pread syscall (not 8!).
        streamer.reset_stats();
        const uint32_t scattered_r4[8] = { 0, 2, 4, 6, 8, 10, 12, 14 };
        auto gv_dedup = streamer.gather_qsa_blocks(0, scattered_r4, 8, 4, 0, 0, 0);
        const auto st_dedup = streamer.get_stats();
        bool ok_dedup = (gv_dedup.n_tokens == 32);
        for (uint32_t b = 0; ok_dedup && b < 8; ++b) {
            for (uint32_t j = 0; ok_dedup && j < 4; ++j) {
                const uint32_t src_tok = scattered_r4[b] * 4u + j;
                const uint32_t dst_tok = b * 4u + j;
                if (!verify_row(gv_dedup.k_data + (size_t) dst_tok * k_row,
                                gv_dedup.v_data + (size_t) dst_tok * v_row,
                                k_row, v_row, 0, src_tok, expected_epoch[0][src_tok])) {
                    ok_dedup = false;
                }
            }
        }
        check(ok_dedup, "cache=0 64-tok block dedup gather is 100% bit-exact");
        check(st_dedup.qsa_pread_syscalls == 1,
              "8 scattered r=4 runs inside one 64-tok block coalesce to exactly 1 pread syscall");
        check(st_dedup.fdatasync_calls == 0, "QSA gather keeps fdatasync_calls == 0");

        // Verify active tail-block RAM hit: write 4 tokens to tail block 40 (pos 2560..2563)
        // and immediately gather those tail tokens -> 0 pread syscalls when O_DIRECT is active!
        do_write(0, 2560, 4, 200);
        streamer.reset_stats();
        auto gv_tail = streamer.gather_qsa_blocks(0, nullptr, 0, 4, 2560, 4, 0);
        const auto st_tail = streamer.get_stats();
        bool ok_tail = (gv_tail.n_tokens == 4);
        for (uint32_t j = 0; ok_tail && j < 4; ++j) {
            if (!verify_row(gv_tail.k_data + (size_t) j * k_row,
                            gv_tail.v_data + (size_t) j * v_row,
                            k_row, v_row, 0, 2560u + j, expected_epoch[0][2560u + j])) {
                ok_tail = false;
            }
        }
        check(ok_tail, "active tail-block gather is 100% bit-exact");
        if (streamer.o_direct_active()) {
            check(st_tail.qsa_pread_syscalls == 0,
                  "active tail-block gather served straight from RAM with 0 pread syscalls");
        }

        // Verify reset_backing_storage clears tail block cache and high-water mark cleanly
        streamer.reset_backing_storage();
        do_write(0, 0, 17, 300);
        auto gv_post_reset = streamer.gather_qsa_blocks(0, nullptr, 0, 4, 0, 17, 0);
        bool ok_reset = (gv_post_reset.n_tokens == 17);
        for (uint32_t j = 0; ok_reset && j < 17; ++j) {
            if (!verify_row(gv_post_reset.k_data + (size_t) j * k_row,
                            gv_post_reset.v_data + (size_t) j * v_row,
                            k_row, v_row, 0, j, 300)) {
                ok_reset = false;
            }
        }
        check(ok_reset, "post-reset_backing_storage unaligned write & gather is 100% bit-exact");
        check(streamer.get_stats().fdatasync_calls == 0, "post-reset fdatasync_calls remains 0");
    }
    std::remove(path.c_str());

    // 2. Dirty write-back tail_blocks_: >=4x decode pwrite reduction, unaligned 13-tok prefix
    //    coalescing (zero boundary double-write), WriteBooster 64/128 KiB chunk alignment,
    //    partial-block rollback preservation, and B1/B2/flush bit-exactness!
    for (uint32_t blk_toks : { 8u, 64u }) {
        for (int o_dir : { 1, 0 }) {
            const std::string wb_path = "/tmp/test_qwen4_dirty_wb_" +
                std::to_string(blk_toks) + "_" + std::to_string(o_dir) + "_" + std::to_string(getpid()) + ".bin";
            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers     = 2;
            cfg.n_ctx_max       = 4096;
            cfg.k_row_bytes     = k_row;
            cfg.v_row_bytes     = v_row;
            cfg.idx_row_bytes   = 0;
            cfg.n_slots         = 2;
            cfg.backing_path    = wb_path;
            cfg.o_direct        = o_dir;
            cfg.interleave_kv   = 1;
            cfg.block_tokens    = blk_toks;
            cfg.unlink_on_open  = true;
            cfg.unlink_on_close = true;
            cfg.qsa_block_cache_bytes = 0;

            llama_qwen4_kv_streamer streamer(cfg);
            std::vector<uint32_t> expected_epoch(cfg.n_ctx_max, 0);
            auto do_write = [&](uint32_t fa, uint32_t pos, uint32_t cnt, uint32_t epoch) {
                std::vector<uint8_t> kb((size_t) cnt * k_row);
                std::vector<uint8_t> vb((size_t) cnt * v_row);
                for (uint32_t i = 0; i < cnt; ++i) {
                    fill_row(kb.data() + (size_t) i * k_row, vb.data() + (size_t) i * v_row,
                             k_row, v_row, fa, pos + i, epoch);
                    if (fa == 0) {
                        expected_epoch[pos + i] = epoch;
                    }
                }
                streamer.write_tokens(fa, pos, cnt, kb.data(), vb.data());
            };

            // (a) 64 consecutive 1-token decode appends -> pwrite_syscalls drops >= 4x (8x for B=8, 64x for B=64)!
            streamer.reset_stats();
            for (uint32_t t = 0; t < 64u; ++t) {
                do_write(0, t, 1, 10 + (t % 7));
            }
            const uint64_t expected_full_pwrites = 64u / blk_toks;
            const auto st_dec64 = streamer.get_stats();
            check(st_dec64.pwrite_syscalls == expected_full_pwrites && st_dec64.pwrite_syscalls * 4u <= 64u,
                  "dirty write-back cuts 64x 1-tok decode pwrite_syscalls by >=4x (exact 1 pwrite per block)");
            check(st_dec64.fdatasync_calls == 0, "dirty write-back decode keeps fdatasync_calls == 0");

            // (b) Write 5 more tokens into an incomplete dirty tail block -> ZERO extra pwrites!
            for (uint32_t t = 64u; t < 69u; ++t) {
                do_write(0, t, 1, 20 + (t - 64u));
            }
            check(streamer.get_stats().pwrite_syscalls == expected_full_pwrites,
                  "partial decode appends stay dirty in RAM with 0 additional pwrites");

            // (c) Coarse bounding-box invalidation (simulating seq_rm_cells / seq_keep bounding box
            //     [rm_min_cell, rm_max_cell] enclosing interleaved live cells on a dirty tail block!)
            //     must NOT drop dirty tb unflushed or zero enclosed live cells, with 0 extra pwrites!
            streamer.invalidate_tokens(0, 65, 3); // partial bounding box enclosing live cell 66
            streamer.invalidate_tokens_all_layers(64, blk_toks); // full-block coarse bounding box enclosing live [64..69)
            check(streamer.get_stats().pwrite_syscalls == expected_full_pwrites,
                  "coarse bounding-box invalidate_tokens* preserves dirty tail block with 0 extra pwrites");
            {
                auto gv_bbox = streamer.gather_qsa_blocks(0, nullptr, 0, 4, 64, 5, 0);
                bool ok_bbox = (gv_bbox.n_tokens == 5);
                for (uint32_t i = 0; ok_bbox && i < 5; ++i) {
                    if (!verify_row(gv_bbox.k_data + (size_t) i * k_row,
                                    gv_bbox.v_data + (size_t) i * v_row,
                                    k_row, v_row, 0, 64u + i, expected_epoch[64u + i])) {
                        ok_bbox = false;
                    }
                }
                check(ok_bbox, "interleaved live cells inside coarse [rm_min, rm_max] bounding box survive dirty invalidate_tokens* bit-exact");
            }
            do_write(0, 67, 2, 77); // overwrite dead cells [67..69) with new epoch (live [64..67) preserved!)

            // (d) B2 QSA gather reads dirty tail block [64..69) straight from RAM (0 preads, bit-exact)
            streamer.reset_stats();
            auto gv_dirty = streamer.gather_qsa_blocks(0, nullptr, 0, 4, 64, 5, 0);
            bool ok_dirty_qsa = (gv_dirty.n_tokens == 5);
            for (uint32_t i = 0; ok_dirty_qsa && i < 5; ++i) {
                if (!verify_row(gv_dirty.k_data + (size_t) i * k_row,
                                gv_dirty.v_data + (size_t) i * v_row,
                                k_row, v_row, 0, 64u + i, expected_epoch[64u + i])) {
                    ok_dirty_qsa = false;
                }
            }
            check(ok_dirty_qsa && streamer.get_stats().qsa_pread_syscalls == 0,
                  "B2 QSA gather serves dirty write-back tail block bit-exact from RAM with 0 preads");

            // (e) B1 dense acquire_layer reads [0..69) bit-exact BEFORE flush_dirty_tail_blocks()!
            streamer.invalidate_slots();
            auto dv_dirty = streamer.acquire_layer(0, 69);
            bool ok_dirty_b1 = (dv_dirty.n_tokens == 69);
            for (uint32_t t = 0; ok_dirty_b1 && t < 69; ++t) {
                if (!verify_row(dv_dirty.k_data + (size_t) t * k_row,
                                dv_dirty.v_data + (size_t) t * v_row,
                                k_row, v_row, 0, t, expected_epoch[t])) {
                    ok_dirty_b1 = false;
                }
            }
            check(ok_dirty_b1, "B1 dense acquire_layer reads unflushed dirty tail block bit-exact");

            // (f) Explicit flush_dirty_tail_blocks() persists dirty tail block in 1 pwrite,
            //     and subsequent disk reload (after clean invalidate_tokens drops RAM tb) stays bit-exact!
            streamer.reset_stats();
            streamer.flush_dirty_tail_blocks();
            check(streamer.get_stats().pwrite_syscalls == 1,
                  "flush_dirty_tail_blocks() flushes dirty tail block in exact 1 pwrite");
            streamer.flush_dirty_tail_blocks();
            check(streamer.get_stats().pwrite_syscalls == 1,
                  "second flush_dirty_tail_blocks() is a 0-pwrite no-op");
            // Now tb is clean -> invalidate_tokens drops RAM tb, forcing true disk readback of flushed block!
            streamer.invalidate_tokens(0, 64, blk_toks);
            streamer.invalidate_slots();
            auto dv_flushed = streamer.acquire_layer(0, 69);
            bool ok_flushed_disk = (dv_flushed.n_tokens == 69);
            for (uint32_t t = 0; ok_flushed_disk && t < 69; ++t) {
                if (!verify_row(dv_flushed.k_data + (size_t) t * k_row,
                                dv_flushed.v_data + (size_t) t * v_row,
                                k_row, v_row, 0, t, expected_epoch[t])) {
                    ok_flushed_disk = false;
                }
            }
            check(ok_flushed_disk, "disk readback after flush_dirty_tail_blocks() is 100% bit-exact");

            // (g) Unaligned 13-token prefix + 1024-token prefill coalescing (zero boundary double-write!)
            streamer.reset_backing_storage();
            streamer.reset_stats();
            std::fill(expected_epoch.begin(), expected_epoch.end(), 0);
            do_write(0, 0, 13, 30);
            do_write(0, 13, 1024, 31);
            const auto st_coal = streamer.get_stats();
            // For B=64: 13+1024 = 1037 toks -> blks 0..15 coalesced (<= 2 pwrites, blk 16 dirty).
            // For B=8:  13 toks -> blk 0 (1 pwrite) + blk 1 dirty; 1024 toks -> blk 1..128 (128 blks = 2x 768 KiB aligned pwrites) + blk 129 dirty -> 3 pwrites total!
            const uint64_t max_expected_coal_pwrites = (blk_toks == 64u) ? 2u : 3u;
            check(st_coal.pwrite_syscalls <= max_expected_coal_pwrites,
                  "unaligned 13-tok prefix + 1024-tok prefill coalesces completed leading block cleanly");
            check(st_coal.fdatasync_calls == 0, "coalesced 13-tok prefix keeps fdatasync_calls == 0");

            streamer.invalidate_slots();
            auto dv_coal = streamer.acquire_layer(0, 1037);
            bool ok_coal = (dv_coal.n_tokens == 1037);
            for (uint32_t t = 0; ok_coal && t < 1037; ++t) {
                if (!verify_row(dv_coal.k_data + (size_t) t * k_row,
                                dv_coal.v_data + (size_t) t * v_row,
                                k_row, v_row, 0, t, expected_epoch[t])) {
                    ok_coal = false;
                }
            }
            check(ok_coal, "coalesced 13-tok prefix + 1024-tok prefill dense readback 100% bit-exact");
            std::remove(wb_path.c_str());
        }
    }

    // 3. Explicit allow_lru_insert gate: B=8 cold verify (>1024 misses) warms LRU immediately,
    //    while bulk prefill (allow_lru_insert=false) bypasses LRU insertion without evicting warm blocks!
    {
        const std::string lru_path = "/tmp/test_qwen4_lru_insert_gate_" + std::to_string(getpid()) + ".bin";
        const uint32_t B = 8u;
        const size_t blk_bytes = (size_t) B * ((size_t) k_row + (size_t) v_row);
        constexpr size_t kCapBlks = 256u;

        llama_qwen4_kv_streamer::config cfg{};
        cfg.n_fa_layers           = 1;
        cfg.n_ctx_max             = 16384;
        cfg.k_row_bytes           = k_row;
        cfg.v_row_bytes           = v_row;
        cfg.idx_row_bytes         = 0;
        cfg.n_slots               = 2;
        cfg.backing_path          = lru_path;
        cfg.o_direct              = 1;
        cfg.interleave_kv         = 1;
        cfg.block_tokens          = B;
        cfg.unlink_on_open        = true;
        cfg.unlink_on_close       = true;
        cfg.qsa_block_cache_bytes = kCapBlks * blk_bytes;

        llama_qwen4_kv_streamer streamer(cfg);
        const uint32_t n_toks = 12000u; // 1500 blocks of B=8 (> 1024!)
        std::vector<uint8_t> kb((size_t) n_toks * k_row);
        std::vector<uint8_t> vb((size_t) n_toks * v_row);
        for (uint32_t t = 0; t < n_toks; ++t) {
            fill_row(kb.data() + (size_t) t * k_row, vb.data() + (size_t) t * v_row, k_row, v_row, 0, t, 42);
        }
        streamer.write_tokens(0, 0, n_toks, kb.data(), vb.data());

        // 1200 cold blocks (> old kBulkPrefillBypassMisses=1024!)
        std::vector<uint32_t> blks_1200(1200u);
        for (uint32_t i = 0; i < 1200u; ++i) {
            blks_1200[i] = i;
        }

        // (a) Bulk prefill (allow_lru_insert=false) must NOT insert into LRU
        auto gv_pf = streamer.gather_qsa_blocks(0, blks_1200.data(), (uint32_t) blks_1200.size(), B, 0, 0, 0, /*allow_lru_insert=*/false);
        check(gv_pf.n_tokens == 1200u * B, "bulk prefill gather returned 1200 blocks");
        check(streamer.qsa_cache_bytes() == 0,
              "allow_lru_insert=false (bulk prefill) bypasses LRU insertion cleanly (0 bytes cached)");

        // (b) Cold B=8 speculative verify (allow_lru_insert=true, 1200 misses > 1024!) MUST warm LRU to capacity!
        auto gv_ver = streamer.gather_qsa_blocks(0, blks_1200.data(), (uint32_t) blks_1200.size(), B, 0, 0, 0, /*allow_lru_insert=*/true);
        check(gv_ver.n_tokens == 1200u * B, "cold B=8 verify gather returned 1200 blocks");
        check(streamer.qsa_cache_bytes() == kCapBlks * blk_bytes,
              "allow_lru_insert=true warms LRU to min(n_misses, snap_max_blocks) even when n_misses > 1024");

        // Verify the last kCapBlks blocks [1200 - 256 .. 1200) are now 100% RAM hits with 0 preads
        streamer.reset_stats();
        auto gv_hit = streamer.gather_qsa_blocks(
            0, blks_1200.data() + (1200u - kCapBlks), (uint32_t) kCapBlks, B, 0, 0, 0, /*allow_lru_insert=*/true);
        const auto st_hit = streamer.get_stats();
        check(st_hit.qsa_cache_hits == kCapBlks && st_hit.qsa_pread_syscalls == 0,
              "blocks populated by >1024-miss verify gather hit 100% in LRU with 0 preads");
        check(verify_row(gv_hit.k_data, gv_hit.v_data, k_row, v_row, 0, (1200u - kCapBlks) * B, 42),
              "LRU-hit verify block data bit-exact");

        // (c) Bulk prefill (allow_lru_insert=false) still serves existing LRU hits without evicting them!
        std::vector<uint32_t> mixed_blks;
        for (uint32_t i = 0; i < 64u; ++i) mixed_blks.push_back(i);                        // 64 cold
        for (uint32_t i = 0; i < 64u; ++i) mixed_blks.push_back(1200u - kCapBlks + i);     // 64 warm
        streamer.reset_stats();
        (void) streamer.gather_qsa_blocks(0, mixed_blks.data(), (uint32_t) mixed_blks.size(), B, 0, 0, 0, /*allow_lru_insert=*/false);
        const auto st_mix = streamer.get_stats();
        check(st_mix.qsa_cache_hits == 64u && st_mix.qsa_cache_evictions == 0 &&
              streamer.qsa_cache_bytes() == kCapBlks * blk_bytes,
              "allow_lru_insert=false serves warm LRU hits while causing 0 evictions");
        std::remove(lru_path.c_str());
    }
}

static std::vector<uint8_t> read_binary_file_all(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return {};
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        return {};
    }
    std::vector<uint8_t> out((size_t) sz);
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char *>(out.data()), sz);
    }
    return out;
}

static bool write_binary_file_all(const std::string & path, const uint8_t * data, size_t len) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return false;
    }
    if (len > 0) {
        ofs.write(reinterpret_cast<const char *>(data), (std::streamsize) len);
    }
    return (bool) ofs;
}

#if defined(__SANITIZE_ADDRESS__)
#    define TEST_QWEN4_HAS_ASAN 1
#elif defined(__has_feature)
#    if __has_feature(address_sanitizer)
#        define TEST_QWEN4_HAS_ASAN 1
#    endif
#endif
#if defined(TEST_QWEN4_HAS_ASAN)
#    if defined(__has_include)
#        if __has_include(<sanitizer/allocator_interface.h>)
#            include <sanitizer/allocator_interface.h>
#        else
extern "C" size_t __sanitizer_get_current_allocated_bytes(void);
#        endif
#    else
extern "C" size_t __sanitizer_get_current_allocated_bytes(void);
#    endif
#endif

#if defined(__linux__)
// The 200 us poll loop must not allocate. In particular, constructing an
// ifstream per sample fills ASan's quarantine even while the loader is idle.
static size_t read_self_vmrss_bytes(int status_fd) {
    char status[4096];
    ssize_t n;
    do {
        n = ::pread(status_fd, status, sizeof(status) - 1, 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) {
        return 0;
    }
    status[n] = '\0';
    constexpr char label[] = "\nVmRSS:";
    const char * line = std::strstr(status, label);
    if (!line) {
        return 0;
    }
    char * end = nullptr;
    const auto kb = std::strtoull(line + sizeof(label) - 1, &end, 10);
    return std::strncmp(end, " kB", 3) == 0 && kb <= SIZE_MAX / 1024u ? (size_t) kb * 1024u : 0;
}
#endif

// Sequential-only llama_io_write_i / llama_io_read_i (no random-access overrides)
// to verify backward compatibility and fallback behavior for custom IO implementations.
class seq_only_io_writer : public llama_io_write_i {
public:
    std::vector<uint8_t> buf;

    void write(const void * src, size_t size) override {
        if (size == 0) {
            return;
        }
        const auto * p = static_cast<const uint8_t *>(src);
        buf.insert(buf.end(), p, p + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size == 0) {
            return;
        }
        const size_t old_sz = buf.size();
        buf.resize(old_sz + size);
        ggml_backend_tensor_get(tensor, buf.data() + old_sz, offset, size);
    }

    size_t n_bytes() override {
        return buf.size();
    }
};

class seq_only_io_reader : public llama_io_read_i {
public:
    seq_only_io_reader(const uint8_t * data, size_t len) : ptr(data), rem(len) {}

    void read(void * dst, size_t size) override {
        if (size > rem) {
            throw std::runtime_error("seq_only_io_reader: unexpected EOF");
        }
        if (size > 0) {
            std::memcpy(dst, ptr, size);
            ptr += size;
            rem -= size;
            pos += size;
        }
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > rem) {
            throw std::runtime_error("seq_only_io_reader: unexpected EOF");
        }
        if (size > 0) {
            ggml_backend_tensor_set(tensor, ptr, offset, size);
            ptr += size;
            rem -= size;
            pos += size;
        }
    }

    size_t n_bytes() override {
        return pos;
    }

private:
    const uint8_t * ptr = nullptr;
    size_t          rem = 0;
    size_t          pos = 0;
};

// Streaming deterministic KV blob generator for seeding 128K/256K resident caches in O(1) RAM.
class deterministic_kv_seed_reader : public llama_io_read_i {
public:
    deterministic_kv_seed_reader(
            uint32_t  n_cells,
            uint32_t  n_layers,
            ggml_type type_k,
            uint64_t  k_row_bytes,
            ggml_type type_v,
            uint64_t  v_row_bytes,
            bool      has_v)
        : n_cells(n_cells),
          n_layers(n_layers),
          type_k(type_k),
          k_row(k_row_bytes),
          type_v(type_v),
          v_row(v_row_bytes),
          has_v(has_v) {
        // Prebuild tiny header + metadata prefix, then stream K/V layer payloads on demand.
        // Qwen4 uses M-RoPE (n_pos_per_embd > 1), so each cell record has (pos, n_seq_id, ext.x, ext.y, seq_id) = 20 bytes.
        append_u32(1u);       // n_stream
        append_u32(n_cells);  // cell_count
        meta_prefix_bytes = hdr.size();
        meta_total_bytes  = (size_t) n_cells * (sizeof(llama_pos) + sizeof(uint32_t) + 2u * sizeof(llama_pos) + sizeof(llama_seq_id));

        data_hdr.resize(8u);
        const uint32_t v_trans_u32 = 0u;
        std::memcpy(data_hdr.data(),      &v_trans_u32, 4u);
        std::memcpy(data_hdr.data() + 4u, &n_layers,    4u);

        k_layer_hdr_bytes = sizeof(int32_t) + sizeof(uint64_t);
        k_layer_pay_bytes = (size_t) n_cells * (size_t) k_row;
        k_layer_stride    = k_layer_hdr_bytes + k_layer_pay_bytes;
        k_section_bytes   = (size_t) n_layers * k_layer_stride;

        v_layer_hdr_bytes = sizeof(int32_t) + sizeof(uint64_t);
        v_layer_pay_bytes = has_v ? (size_t) n_cells * (size_t) v_row : 0u;
        v_layer_stride    = has_v ? (v_layer_hdr_bytes + v_layer_pay_bytes) : 0u;
        v_section_bytes   = has_v ? (size_t) n_layers * v_layer_stride : 0u;
    }

    static uint8_t pattern_byte(bool is_v, uint32_t ikv, uint32_t cell, uint32_t col) {
        uint32_t h = (is_v ? 0x5A3C9611u : 0x1F2E3D4Cu) ^
                     (ikv * 0x9E3779B1u) ^
                     (cell * 0x85EBCA6Bu) ^
                     (col * 0xC2B2AE35u);
        h ^= (h >> 16);
        return (uint8_t) (h & 0xFFu);
    }

    void read(void * dst, size_t size) override {
        fill_range(cursor, static_cast<uint8_t *>(dst), size);
        cursor += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        constexpr size_t kBuf = 1024u * 1024u;
        std::vector<uint8_t> tmp(std::min(size, kBuf));
        size_t done = 0;
        while (done < size) {
            const size_t cur = std::min(tmp.size(), size - done);
            fill_range(cursor + done, tmp.data(), cur);
            ggml_backend_tensor_set(tensor, tmp.data(), offset + done, cur);
            done += cur;
        }
        cursor += size;
    }

    size_t n_bytes() override {
        return cursor;
    }

private:
    void append_u32(uint32_t v) {
        const size_t o = hdr.size();
        hdr.resize(o + 4u);
        std::memcpy(hdr.data() + o, &v, 4u);
    }

    void fill_range(size_t off, uint8_t * dst, size_t len) const {
        const size_t meta_end = meta_prefix_bytes + meta_total_bytes;
        const size_t dhdr_end = meta_end + data_hdr.size();
        const size_t k_end    = dhdr_end + k_section_bytes;
        const size_t v_end    = k_end + v_section_bytes;

        size_t cur = off;
        size_t out = 0;
        while (out < len) {
            const size_t rem = len - out;
            if (cur < meta_prefix_bytes) {
                const size_t n = std::min(rem, meta_prefix_bytes - cur);
                std::memcpy(dst + out, hdr.data() + cur, n);
                cur += n; out += n;
            } else if (cur < meta_end) {
                const size_t rec_sz = sizeof(llama_pos) + sizeof(uint32_t) + 2u * sizeof(llama_pos) + sizeof(llama_seq_id);
                const size_t rel = cur - meta_prefix_bytes;
                const uint32_t cell = (uint32_t) (rel / rec_sz);
                const size_t in_rec = rel % rec_sz;
                uint8_t rec[24];
                const llama_pos p = (llama_pos) cell;
                const uint32_t nseq = 1u;
                const llama_pos ext_xy = 0;
                const llama_seq_id sid = 0;
                size_t ro = 0;
                std::memcpy(rec + ro, &p, sizeof(p));           ro += sizeof(p);
                std::memcpy(rec + ro, &nseq, sizeof(nseq));     ro += sizeof(nseq);
                std::memcpy(rec + ro, &ext_xy, sizeof(ext_xy)); ro += sizeof(ext_xy);
                std::memcpy(rec + ro, &ext_xy, sizeof(ext_xy)); ro += sizeof(ext_xy);
                std::memcpy(rec + ro, &sid, sizeof(sid));
                const size_t n = std::min(rem, rec_sz - in_rec);
                std::memcpy(dst + out, rec + in_rec, n);
                cur += n; out += n;
            } else if (cur < dhdr_end) {
                const size_t rel = cur - meta_end;
                const size_t n = std::min(rem, data_hdr.size() - rel);
                std::memcpy(dst + out, data_hdr.data() + rel, n);
                cur += n; out += n;
            } else if (cur < k_end) {
                const size_t rel = cur - dhdr_end;
                const uint32_t ikv = (uint32_t) (rel / k_layer_stride);
                const size_t in_l = rel % k_layer_stride;
                if (in_l < k_layer_hdr_bytes) {
                    uint8_t lh[12];
                    const int32_t ti = (int32_t) type_k;
                    std::memcpy(lh, &ti, 4u);
                    std::memcpy(lh + 4u, &k_row, 8u);
                    const size_t n = std::min(rem, k_layer_hdr_bytes - in_l);
                    std::memcpy(dst + out, lh + in_l, n);
                    cur += n; out += n;
                } else {
                    const size_t pay_off = in_l - k_layer_hdr_bytes;
                    const size_t n = std::min(rem, k_layer_pay_bytes - pay_off);
                    for (size_t i = 0; i < n; ++i) {
                        const size_t p = pay_off + i;
                        dst[out + i] = pattern_byte(false, ikv, (uint32_t) (p / k_row), (uint32_t) (p % k_row));
                    }
                    cur += n; out += n;
                }
            } else if (has_v && cur < v_end) {
                const size_t rel = cur - k_end;
                const uint32_t ikv = (uint32_t) (rel / v_layer_stride);
                const size_t in_l = rel % v_layer_stride;
                if (in_l < v_layer_hdr_bytes) {
                    uint8_t lh[12];
                    const int32_t ti = (int32_t) type_v;
                    std::memcpy(lh, &ti, 4u);
                    std::memcpy(lh + 4u, &v_row, 8u);
                    const size_t n = std::min(rem, v_layer_hdr_bytes - in_l);
                    std::memcpy(dst + out, lh + in_l, n);
                    cur += n; out += n;
                } else {
                    const size_t pay_off = in_l - v_layer_hdr_bytes;
                    const size_t n = std::min(rem, v_layer_pay_bytes - pay_off);
                    for (size_t i = 0; i < n; ++i) {
                        const size_t p = pay_off + i;
                        dst[out + i] = pattern_byte(true, ikv, (uint32_t) (p / v_row), (uint32_t) (p % v_row));
                    }
                    cur += n; out += n;
                }
            } else {
                throw std::runtime_error("deterministic_kv_seed_reader: out of range");
            }
        }
    }

    uint32_t  n_cells;
    uint32_t  n_layers;
    ggml_type type_k;
    uint64_t  k_row;
    ggml_type type_v;
    uint64_t  v_row;
    bool      has_v;
    size_t    cursor = 0;

    std::vector<uint8_t> hdr;
    std::vector<uint8_t> data_hdr;
    size_t meta_prefix_bytes = 0;
    size_t meta_total_bytes  = 0;
    size_t k_layer_hdr_bytes = 0;
    size_t k_layer_pay_bytes = 0;
    size_t k_layer_stride    = 0;
    size_t k_section_bytes   = 0;
    size_t v_layer_hdr_bytes = 0;
    size_t v_layer_pay_bytes = 0;
    size_t v_layer_stride    = 0;
    size_t v_section_bytes   = 0;
};

// Synthetic Qwen4 GGUF with head_dim=128 & indexer_head_size=128 so TurboQuant TQ4_0/TQ3_0
// (block size 128) are supported natively alongside F16/Q8_0/Q4_0.
static gguf_context_ptr build_qwen4_gguf_hd128(uint32_t n_layer = 16, uint32_t n_ctx = 512) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, ret.get());

    const uint32_t n_vocab     = 128;
    const uint32_t n_embd      = 256;
    const uint32_t n_head      = 2;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = 128;
    const uint32_t n_ff        = 256;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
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
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({32, 32, 32, 32}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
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

static void test_flash_streaming_snapshot_zero_amp_and_bounded_restore() {
    std::printf("\n=== Test: Flash-Streaming Snapshot Zero Read-Amp / Zero Bloat / Bounded Parallel Restore ===\n");

    const std::string pid_s = std::to_string(::getpid());

    // -----------------------------------------------------------------------
    // Part A: Real llama_decode across F16/Q8_0/Q4_0/TQ4_0/TQ4+TQ3/TQ3_0
    //         - Exact binary equivalence with resident snapshot format
    //         - Cross-format restore (resident->streaming & streaming->resident) max_logit_diff == 0.0
    //         - Zero UFS read on state_seq_get_size, constant staging_cap, 1x read on save
    //         - Host buffer get_data/set_data + LLAMA_STATE_IO_THREADS=1/4 matrix
    // -----------------------------------------------------------------------
    {
        auto gguf = build_qwen4_gguf_hd128(/*n_layer=*/16, /*n_ctx=*/512);
        llama_model_params mp = llama_model_default_params();
        mp.progress_callback = silent_progress;
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
        mp.devices = devs;
        size_t seed = 20261228;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mp));
        check(model != nullptr, "flash-stream snap: synthetic 16L (4-FA) qwen4exp model init");

        struct kv_pair {
            const char * name;
            ggml_type    tk;
            ggml_type    tv;
            int          io_threads;
        };
        const kv_pair matrix[] = {
            { "F16",     GGML_TYPE_F16,   GGML_TYPE_F16,   4 },
            { "Q8_0",    GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  1 },
            { "Q4_0",    GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0,  4 },
            { "TQ4_0",   GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0, 4 },
            { "TQ4+TQ3", GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0, 4 },
            { "TQ3_0",   GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0, 2 },
        };

        std::vector<llama_token> prompt(64);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = (llama_token) ((i * 19u + 7u) % 127u + 1u);
        }

        for (const auto & tc : matrix) {
            const std::string tag = std::string("flash-snap[") + tc.name + "]";
            setenv("LLAMA_STATE_IO_THREADS", std::to_string(tc.io_threads).c_str(), 1);

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 512;
            cp.n_batch         = 128;
            cp.n_ubatch        = 64;
            cp.n_threads       = 2;
            cp.n_threads_batch = 2;
            cp.type_k          = tc.tk;
            cp.type_v          = tc.tv;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            llama_context_ptr ctx_res(llama_init_from_model(model.get(), cp));
            llama_context_ptr ctx_strm(llama_init_from_model(model.get(), cp));
            check(ctx_res && ctx_strm, (tag + " contexts created").c_str());
            if (!ctx_res || !ctx_strm) {
                unsetenv("LLAMA_STATE_IO_THREADS");
                continue;
            }

            auto logits_res  = decode_tokens_and_get_last_logits(ctx_res.get(),  model.get(), prompt, 0);
            auto logits_strm = decode_tokens_and_get_last_logits(ctx_strm.get(), model.get(), prompt, 0);
            {
                float dmax = 0.0f; double drms = 0.0;
                compare_logits(logits_res, logits_strm, dmax, drms);
                check(dmax == 0.0f, (tag + " prefill logits identical before streaming").c_str());
            }

            const llama_token next_tok = argmax_token(logits_res);
            const std::string res_snap  = "/tmp/test_q4_fs_res_" + std::string(tc.name) + "_" + pid_s + ".bin";
            const std::string strm_snap = "/tmp/test_q4_fs_strm_" + std::string(tc.name) + "_" + pid_s + ".bin";
            const std::string back_save = "/tmp/test_q4_fs_back_save_" + std::string(tc.name) + "_" + pid_s + ".bin";
            const std::string back_load = "/tmp/test_q4_fs_back_load_" + std::string(tc.name) + "_" + pid_s + ".bin";

            // Save resident "old format" gold snapshot
            const size_t res_sz_est = llama_state_seq_get_size(ctx_res.get(), 0);
            const size_t res_written = llama_state_seq_save_file_ext(
                ctx_res.get(), res_snap.c_str(), 0, prompt.data(), prompt.size(), 0);
            check(res_written > 0 && res_sz_est > 0, (tag + " resident snapshot saved").c_str());

            // Live reference continuation (8 tokens)
            auto [ref_toks, ref_logits] = greedy_continue(ctx_res.get(), model.get(), next_tok, (llama_pos) prompt.size(), 8);

            // Enable Flash-Streaming on ctx_strm (with dirty tail decode of 0 extra tokens, then verify)
            auto * hyb_strm = dynamic_cast<llama_memory_hybrid_idx *>(ctx_strm->get_memory());
            check(hyb_strm != nullptr, (tag + " hybrid_idx memory").c_str());
            auto * attn_strm = hyb_strm->get_mem_attn();
            check(attn_strm->can_enable_flash_streaming(), (tag + " can_enable_flash_streaming").c_str());
            check(attn_strm->enable_flash_streaming(back_save) > 0, (tag + " enable_flash_streaming ok").c_str());
            const uint32_t cap_before = attn_strm->flash_streaming_staging_cap_tokens();

            // 1. Counting fast path: state_seq_get_size must do ZERO UFS reads and ZERO staging growth!
            const auto st_before_sz = attn_strm->flash_streaming_stats();
            const size_t strm_sz_est = llama_state_seq_get_size(ctx_strm.get(), 0);
            const auto st_after_sz = attn_strm->flash_streaming_stats();
            check(strm_sz_est == res_sz_est, (tag + " streaming get_size == resident get_size").c_str());
            check(st_after_sz.prefetch_bytes == st_before_sz.prefetch_bytes &&
                  st_after_sz.qsa_gather_bytes == st_before_sz.qsa_gather_bytes,
                  (tag + " get_size performs 0 UFS reads").c_str());
            check(attn_strm->flash_streaming_staging_cap_tokens() == cap_before,
                  (tag + " get_size keeps staging_cap constant").c_str());

            // Also verify ON_DEVICE size query matches actual ON_DEVICE data size without UFS reads
            {
                const auto st_od0 = attn_strm->flash_streaming_stats();
                const size_t od_sz = llama_state_seq_get_size_ext(ctx_strm.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
                const auto st_od1 = attn_strm->flash_streaming_stats();
                check(od_sz > 0, (tag + " ON_DEVICE get_size > 0").c_str());
                check(st_od1.prefetch_bytes == st_od0.prefetch_bytes &&
                      st_od1.qsa_gather_bytes == st_od0.qsa_gather_bytes,
                      (tag + " ON_DEVICE get_size performs 0 UFS reads").c_str());
                std::vector<uint8_t> od_buf(od_sz);
                const size_t od_written = llama_state_seq_get_data_ext(
                    ctx_strm.get(), od_buf.data(), od_buf.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
                check(od_written == od_sz, (tag + " ON_DEVICE get_data == get_size").c_str());
            }

            // 2. Streaming save to file: exact byte-for-byte match with resident snapshot, 0 prefetch, <= 1x gather!
            const auto st_before_sv = attn_strm->flash_streaming_stats();
            const size_t strm_written = llama_state_seq_save_file_ext(
                ctx_strm.get(), strm_snap.c_str(), 0, prompt.data(), prompt.size(), 0);
            const auto st_after_sv = attn_strm->flash_streaming_stats();
            check(strm_written == res_written, (tag + " streaming save byte count == resident").c_str());
            check(attn_strm->flash_streaming_staging_cap_tokens() == cap_before,
                  (tag + " save keeps staging_cap constant").c_str());
            check(st_after_sv.prefetch_bytes == st_before_sv.prefetch_bytes,
                  (tag + " save issues 0 dense acquire_layer prefetches").c_str());
            const uint64_t expected_1x_kv = 4ull * (uint64_t) prompt.size() *
                (ggml_row_size(tc.tk, 256) + ggml_row_size(tc.tv, 256));
            check((st_after_sv.qsa_gather_bytes - st_before_sv.qsa_gather_bytes) == expected_1x_kv,
                  (tag + " streaming save reads exactly 1.0x KV bytes from UFS").c_str());

            const auto bytes_res  = read_binary_file_all(res_snap);
            const auto bytes_strm = read_binary_file_all(strm_snap);
            check(!bytes_res.empty() && bytes_res == bytes_strm,
                  (tag + " streaming snapshot is 100% bit-for-bit identical to resident format").c_str());

            // 3. Cross-format restore: load resident ("old format") snapshot into Flash-Streaming context!
            {
                llama_context_ptr ctx_load_strm(llama_init_from_model(model.get(), cp));
                auto * hyb_ld = dynamic_cast<llama_memory_hybrid_idx *>(ctx_load_strm->get_memory());
                auto * attn_ld = hyb_ld->get_mem_attn();
                check(attn_ld->enable_flash_streaming(back_load) > 0, (tag + " enable_flash_streaming on load ctx").c_str());
                const uint32_t ld_cap0 = attn_ld->flash_streaming_staging_cap_tokens();

                std::vector<llama_token> loaded_toks(prompt.size() + 8);
                size_t n_loaded = 0;
                const size_t n_rd = llama_state_seq_load_file_ext(
                    ctx_load_strm.get(), res_snap.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded, 0);
                check(n_rd == res_written && n_loaded == prompt.size(),
                      (tag + " old-format snapshot loaded into streaming ctx").c_str());
                check(attn_ld->flash_streaming_staging_cap_tokens() == ld_cap0,
                      (tag + " streaming load keeps staging_cap constant").c_str());

                auto [got_toks, got_logits] = greedy_continue(
                    ctx_load_strm.get(), model.get(), next_tok, (llama_pos) prompt.size(), 8);
                float dmax = 0.0f; double drms = 0.0;
                compare_logits(ref_logits, got_logits, dmax, drms);
                check(dmax == 0.0f && got_toks == ref_toks,
                      (tag + " old-format -> streaming restore achieves max_logit_diff == 0.0").c_str());
            }

            // 4. Reverse cross-format: load streaming snapshot into fresh resident context!
            {
                llama_context_ptr ctx_load_res(llama_init_from_model(model.get(), cp));
                std::vector<llama_token> loaded_toks(prompt.size() + 8);
                size_t n_loaded = 0;
                const size_t n_rd = llama_state_seq_load_file_ext(
                    ctx_load_res.get(), strm_snap.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded, 0);
                check(n_rd == strm_written && n_loaded == prompt.size(),
                      (tag + " streaming snapshot loaded into resident ctx").c_str());
                auto [got_toks, got_logits] = greedy_continue(
                    ctx_load_res.get(), model.get(), next_tok, (llama_pos) prompt.size(), 8);
                float dmax = 0.0f; double drms = 0.0;
                compare_logits(ref_logits, got_logits, dmax, drms);
                check(dmax == 0.0f && got_toks == ref_toks,
                      (tag + " streaming -> resident restore achieves max_logit_diff == 0.0").c_str());
            }

            // 5. In-memory host buffer path (llama_state_seq_get_data / set_data) on streaming ctx!
            {
                std::vector<uint8_t> mem_buf(strm_sz_est);
                const size_t n_get = llama_state_seq_get_data(ctx_strm.get(), mem_buf.data(), mem_buf.size(), 0);
                check(n_get == strm_sz_est, (tag + " host get_data exact size").c_str());

                // Undersized host buffer must fail cleanly (return 0) without OOB write
                std::vector<uint8_t> small_buf(strm_sz_est > 1 ? strm_sz_est - 1 : 0);
                const size_t n_bad = llama_state_seq_get_data(ctx_strm.get(), small_buf.data(), small_buf.size(), 0);
                check(n_bad == 0, (tag + " undersized host get_data rejected cleanly").c_str());

                llama_context_ptr ctx_mem_ld(llama_init_from_model(model.get(), cp));
                auto * attn_mem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_mem_ld->get_memory())->get_mem_attn();
                const std::string back_mem = "/tmp/test_q4_fs_back_mem_" + std::string(tc.name) + "_" + pid_s + ".bin";
                check(attn_mem->enable_flash_streaming(back_mem) > 0, (tag + " host set_data streaming enabled").c_str());
                const size_t n_set = llama_state_seq_set_data(ctx_mem_ld.get(), mem_buf.data(), mem_buf.size(), 0);
                check(n_set == strm_sz_est, (tag + " host set_data exact size").c_str());
                auto [got_toks, got_logits] = greedy_continue(
                    ctx_mem_ld.get(), model.get(), next_tok, (llama_pos) prompt.size(), 8);
                float dmax = 0.0f; double drms = 0.0;
                compare_logits(ref_logits, got_logits, dmax, drms);
                check(dmax == 0.0f && got_toks == ref_toks,
                      (tag + " host get_data/set_data on streaming ctx max_logit_diff == 0.0").c_str());
                std::remove(back_mem.c_str());
            }

            std::remove(res_snap.c_str());
            std::remove(strm_snap.c_str());
            std::remove(back_save.c_str());
            std::remove(back_load.c_str());
            unsetenv("LLAMA_STATE_IO_THREADS");
        }
    }

    // -----------------------------------------------------------------------
    // Part B: Non-contiguous / fragmented cells (!sinfo.is_contiguous()),
    //         dirty unflushed tail block, odd counts, and non-random-IO fallback
    // -----------------------------------------------------------------------
    {
        auto gguf = build_qwen4_gguf_hd128(/*n_layer=*/16, /*n_ctx=*/512);
        llama_model_params mp = llama_model_default_params();
        mp.progress_callback = silent_progress;
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
        mp.devices = devs;
        size_t seed = 20261229;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mp));

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 512;
        cp.n_batch         = 128;
        cp.n_ubatch        = 64;
        cp.n_seq_max       = 2;
        cp.kv_unified      = true; // single unified stream -> can_enable_flash_streaming() == true with 2 seqs!
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.type_k          = GGML_TYPE_TQ4_0;
        cp.type_v          = GGML_TYPE_TQ3_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        llama_context_ptr ctx_frag(llama_init_from_model(model.get(), cp));
        llama_context_ptr ctx_live(llama_init_from_model(model.get(), cp));
        check(ctx_frag && ctx_live, "frag: contexts created");

        auto decode_seq = [&](llama_context * c, llama_seq_id sid, const std::vector<llama_token> & toks, llama_pos p0) {
            llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
            for (size_t i = 0; i < toks.size(); ++i) {
                common_batch_add(b, toks[i], p0 + (llama_pos) i, { sid }, i + 1 == toks.size());
            }
            const int rc = llama_decode(c, b);
            llama_batch_free(b);
            check(rc == 0, "frag: llama_decode ok");
        };

        // Interleave seq 0 (37 tok) + seq 1 (29 tok) + seq 0 (43 tok) => seq 0 has 2 non-contiguous ranges!
        std::vector<llama_token> s0_a(37), s1_a(29), s0_b(43);
        for (size_t i = 0; i < s0_a.size(); ++i) s0_a[i] = (llama_token) ((i * 11u + 3u) % 127u + 1u);
        for (size_t i = 0; i < s1_a.size(); ++i) s1_a[i] = (llama_token) ((i * 13u + 9u) % 127u + 1u);
        for (size_t i = 0; i < s0_b.size(); ++i) s0_b[i] = (llama_token) ((i * 23u + 5u) % 127u + 1u);

        auto * attn_frag = dynamic_cast<llama_memory_hybrid_idx *>(ctx_frag->get_memory())->get_mem_attn();
        const std::string back_frag = "/tmp/test_q4_fs_frag_" + pid_s + ".bin";
        check(attn_frag->enable_flash_streaming(back_frag) > 0, "frag: enable_flash_streaming before decode");

        // Decode while flash-streaming is active (leaves dirty unflushed tail block!)
        decode_seq(ctx_frag.get(), 0, s0_a, 0);
        decode_seq(ctx_frag.get(), 1, s1_a, 0);
        decode_seq(ctx_frag.get(), 0, s0_b, (llama_pos) s0_a.size());

        decode_seq(ctx_live.get(), 0, s0_a, 0);
        decode_seq(ctx_live.get(), 1, s1_a, 0);
        decode_seq(ctx_live.get(), 0, s0_b, (llama_pos) s0_a.size());

        std::vector<llama_token> s0_all = s0_a;
        s0_all.insert(s0_all.end(), s0_b.begin(), s0_b.end());
        auto [ref_toks, ref_logits] = greedy_continue(ctx_live.get(), model.get(), 17, (llama_pos) s0_all.size(), 6);

        // Save fragmented seq 0 (80 tokens split across [0..37) and [66..109) + dirty tail!)
        const std::string frag_snap = "/tmp/test_q4_fs_frag_snap_" + pid_s + ".bin";
        const size_t frag_written = llama_state_seq_save_file_ext(
            ctx_frag.get(), frag_snap.c_str(), 0, s0_all.data(), s0_all.size(), 0);
        check(frag_written > 0, "frag: fragmented streaming save succeeded");

        // Restore into a streaming context whose cells [20..55) are occupied by seq 1 -> forces !sinfo.is_contiguous()!
        {
            llama_context_ptr ctx_dst(llama_init_from_model(model.get(), cp));
            auto * attn_dst = dynamic_cast<llama_memory_hybrid_idx *>(ctx_dst->get_memory())->get_mem_attn();
            const std::string back_dst = "/tmp/test_q4_fs_frag_dst_" + pid_s + ".bin";
            check(attn_dst->enable_flash_streaming(back_dst) > 0, "frag: dst streaming enabled");

            // Put 20 tokens in seq 0, 35 tokens in seq 1 -> then load seq 0 (seq_rm frees [0..20), leaving [20..55) busy -> split restore!)
            decode_seq(ctx_dst.get(), 0, std::vector<llama_token>(20, 7), 0);
            decode_seq(ctx_dst.get(), 1, std::vector<llama_token>(35, 11), 0);

            std::vector<llama_token> ld_toks(s0_all.size() + 8);
            size_t n_ld = 0;
            const size_t n_rd = llama_state_seq_load_file_ext(
                ctx_dst.get(), frag_snap.c_str(), 0, ld_toks.data(), ld_toks.size(), &n_ld, 0);
            check(n_rd == frag_written && n_ld == s0_all.size(), "frag: non-contiguous streaming restore ok");

            auto [got_toks, got_logits] = greedy_continue(ctx_dst.get(), model.get(), 17, (llama_pos) s0_all.size(), 6);
            float dmax = 0.0f; double drms = 0.0;
            compare_logits(ref_logits, got_logits, dmax, drms);
            check(dmax == 0.0f && got_toks == ref_toks,
                  "frag: non-contiguous save + non-contiguous parallel restore achieves max_logit_diff == 0.0");
            std::remove(back_dst.c_str());
        }

        // Custom sequential-only llama_io_write_i & llama_io_read_i fallback test
        {
            seq_only_io_writer sw;
            attn_frag->state_write(sw, 0, 0);
            check(sw.n_bytes() > 0, "frag: custom sequential-only writer succeeded");

            llama_context_ptr ctx_seq(llama_init_from_model(model.get(), cp));
            auto * attn_seq = dynamic_cast<llama_memory_hybrid_idx *>(ctx_seq->get_memory())->get_mem_attn();
            const std::string back_seq = "/tmp/test_q4_fs_seqfb_" + pid_s + ".bin";
            check(attn_seq->enable_flash_streaming(back_seq) > 0, "frag: seq-fallback streaming enabled");

            // Also force non-contiguous sinfo on sequential fallback restore
            decode_seq(ctx_seq.get(), 0, std::vector<llama_token>(15, 3), 0);
            decode_seq(ctx_seq.get(), 1, std::vector<llama_token>(25, 5), 0);

            seq_only_io_reader sr(sw.buf.data(), sw.buf.size());
            attn_seq->state_read(sr, 0, 0);
            check(sr.n_bytes() == sw.n_bytes(), "frag: custom sequential-only reader consumed exact bytes");

            // Re-serialize attn_seq and confirm 100% byte-for-byte identity with sw.buf!
            seq_only_io_writer sw2;
            attn_seq->state_write(sw2, 0, 0);
            check(sw2.buf == sw.buf, "frag: sequential fallback save/restore is 100% byte-exact");
            std::remove(back_seq.c_str());
        }

        std::remove(frag_snap.c_str());
        std::remove(back_frag.c_str());
    }

    // -----------------------------------------------------------------------
    // Part C: 128K (TQ4+TQ3) & 256K (Q8_0) Scale Proof
    //         - get_size: 0 UFS reads, staging_cap constant (16384)
    //         - save: staging_cap constant (16384), 0 dense prefetch, 1.0x UFS read
    //         - restore: bounded RSS and, under ASan, bounded live heap
    //         - bit-exact cell verification across all layers
    // -----------------------------------------------------------------------
    {
        struct scale_case {
            const char * name;
            uint32_t     n_ctx;
            ggml_type    tk;
            ggml_type    tv;
        };
        const scale_case scales[] = {
            { "128K-TQ4+TQ3", 131072u, GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0 },
            { "256K-Q8_0",    262144u, GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0  },
        };

        for (const auto & sc : scales) {
            const std::string tag = std::string("scale[") + sc.name + "]";
            auto gguf = build_qwen4_gguf_hd128(/*n_layer=*/16, /*n_ctx=*/sc.n_ctx);
            llama_model_params mp = llama_model_default_params();
            mp.progress_callback = silent_progress;
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
            mp.devices = devs;
            size_t seed = 999111;
            llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mp));
            check(model != nullptr, (tag + " model created").c_str());

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = sc.n_ctx;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_threads       = 2;
            cp.n_threads_batch = 2;
            cp.type_k          = sc.tk;
            cp.type_v          = sc.tv;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            const uint64_t k_row = ggml_row_size(sc.tk, 256);
            const uint64_t v_row = ggml_row_size(sc.tv, 256);
            const uint64_t idx_row = ggml_row_size(sc.tk, 128);
            const std::string snap_path = "/tmp/test_q4_scale_" + std::string(sc.name) + "_" + pid_s + ".bin";
            const std::string back_a    = "/tmp/test_q4_scale_ba_" + std::string(sc.name) + "_" + pid_s + ".bin";
            const std::string back_b    = "/tmp/test_q4_scale_bb_" + std::string(sc.name) + "_" + pid_s + ".bin";

            size_t saved_bytes = 0;
            {
                llama_context_ptr ctx_src(llama_init_from_model(model.get(), cp));
                auto * hyb = dynamic_cast<llama_memory_hybrid_idx *>(ctx_src->get_memory());
                auto * attn = hyb->get_mem_attn();
                auto * idx  = hyb->get_mem_idx();

                // Seed all n_ctx cells deterministically while resident (independent of streaming state_read)
                deterministic_kv_seed_reader attn_seed(sc.n_ctx, 4u, sc.tk, k_row, sc.tv, v_row, true);
                attn->state_read(attn_seed, 0, 0);
                deterministic_kv_seed_reader idx_seed(sc.n_ctx, 4u, sc.tk, idx_row, GGML_TYPE_COUNT, 0, false);
                idx->state_read(idx_seed, 0, 0);

                // Enable Flash-Streaming if not already auto-enabled at 256K -> initial staging cap must be 16384
                if (!attn->is_flash_streaming()) {
                    check(attn->enable_flash_streaming(back_a) > 0, (tag + " enable_flash_streaming ok").c_str());
                }
                check(attn->is_flash_streaming(), (tag + " flash_streaming active").c_str());
                const uint32_t stg_cap0 = attn->flash_streaming_staging_cap_tokens();
                check(stg_cap0 == 16384u, (tag + " initial staging_cap == 16384").c_str());

                // 1) get_size: 0 UFS reads, staging_cap == 16384
                const auto st0 = attn->flash_streaming_stats();
                auto t0 = std::chrono::steady_clock::now();
                const size_t est_sz = llama_state_seq_get_size(ctx_src.get(), 0);
                auto t1 = std::chrono::steady_clock::now();
                const auto st1 = attn->flash_streaming_stats();
                const double getsz_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                check(est_sz > 0, (tag + " get_size > 0").c_str());
                check(st1.prefetch_bytes == st0.prefetch_bytes && st1.qsa_gather_bytes == st0.qsa_gather_bytes,
                      (tag + " get_size performs ZERO UFS reads").c_str());
                check(attn->flash_streaming_staging_cap_tokens() == 16384u,
                      (tag + " get_size keeps staging_cap == 16384 (no bloat)").c_str());

                // 2) save_file: staging_cap == 16384, 0 dense prefetch, exact 1.0x KV read
                std::vector<llama_token> dummy_toks(1, 1);
                const auto st2 = attn->flash_streaming_stats();
                auto ts0 = std::chrono::steady_clock::now();
                saved_bytes = llama_state_seq_save_file_ext(
                    ctx_src.get(), snap_path.c_str(), 0, dummy_toks.data(), dummy_toks.size(), 0);
                auto ts1 = std::chrono::steady_clock::now();
                const auto st3 = attn->flash_streaming_stats();
                const double save_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

                const uint64_t exact_1x = 4ull * (uint64_t) sc.n_ctx * (k_row + v_row);
                check(saved_bytes > est_sz, (tag + " save_file wrote full snapshot").c_str());
                check(attn->flash_streaming_staging_cap_tokens() == 16384u,
                      (tag + " save_file keeps staging_cap == 16384 (zero memory leak)").c_str());
                check(st3.prefetch_bytes == st2.prefetch_bytes,
                      (tag + " save_file performs 0 acquire_layer prefetches").c_str());
                check((st3.qsa_gather_bytes - st2.qsa_gather_bytes) == exact_1x,
                      (tag + " save_file performs exact 1.0x KV UFS read (not 2x/4x)").c_str());

                std::printf("  [%s] getsz=%.2f ms (0 B read) | save=%.2f ms (stg_cap=%u, gather=%.1f MiB)\n",
                            sc.name, getsz_ms, save_ms, attn->flash_streaming_staging_cap_tokens(),
                            (st3.qsa_gather_bytes - st2.qsa_gather_bytes) / (1024.0 * 1024.0));
            }

            // 3) Measure transient memory during cold restore into a fresh streaming context.
            {
                setenv("LLAMA_STATE_IO_THREADS", "4", 1);
                llama_context_ptr ctx_dst(llama_init_from_model(model.get(), cp));
                auto * hyb_dst = dynamic_cast<llama_memory_hybrid_idx *>(ctx_dst->get_memory());
                auto * attn_dst = hyb_dst->get_mem_attn();
                if (!attn_dst->is_flash_streaming()) {
                    check(attn_dst->enable_flash_streaming(back_b) > 0, (tag + " dst enable_flash_streaming ok").c_str());
                }
                check(attn_dst->is_flash_streaming(), (tag + " dst flash_streaming active").c_str());
                // Touch pre-allocated static buffers (stream_k/v, mem_idx, mem_recr) so VmRSS baseline
                // already includes them and delta_VmRSS isolates ONLY transient restore heap!
                llama_memory_clear(llama_get_memory(ctx_dst.get()), true);

                std::vector<llama_token> loaded_toks(4);
                size_t n_loaded = 0;

#if defined(__linux__)
                const std::unique_ptr<FILE, decltype(&std::fclose)> status(
                        std::fopen("/proc/self/status", "r"), &std::fclose);
                const int status_fd = status ? ::fileno(status.get()) : -1;
                const size_t rss_before = read_self_vmrss_bytes(status_fd);
#if defined(TEST_QWEN4_HAS_ASAN)
                const size_t live_before = __sanitizer_get_current_allocated_bytes();
                size_t peak_live = live_before;
#endif
                // Only the poller updates the samples until join().
                std::atomic<bool> stop_poll{ false };
                size_t peak_rss = rss_before;
                bool rss_ok = rss_before > 0;
                std::thread poller([&]() {
                    while (!stop_poll.load(std::memory_order_relaxed)) {
                        const size_t cur = read_self_vmrss_bytes(status_fd);
                        rss_ok = rss_ok && cur > 0;
                        peak_rss = std::max(peak_rss, cur);
#if defined(TEST_QWEN4_HAS_ASAN)
                        peak_live = std::max(peak_live, __sanitizer_get_current_allocated_bytes());
#endif
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                });
#endif
                auto tl0 = std::chrono::steady_clock::now();
                const size_t loaded_bytes = llama_state_seq_load_file_ext(
                    ctx_dst.get(), snap_path.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded, 0);
                auto tl1 = std::chrono::steady_clock::now();
                const double load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
#if defined(__linux__)
                stop_poll.store(true, std::memory_order_relaxed);
                poller.join();
                const size_t rss_after = read_self_vmrss_bytes(status_fd);
                check(rss_ok && rss_after > 0, (tag + " valid /proc/self/status RSS samples").c_str());
                const size_t peak_val = std::max(peak_rss, rss_after);
                const size_t spike_bytes = peak_val > rss_before ? (peak_val - rss_before) : 0u;
                const double spike_mib = spike_bytes / (1024.0 * 1024.0);
#if !defined(TEST_QWEN4_HAS_ASAN)
                std::printf("  [%s] load=%.2f ms | stg_cap=%u | VmRSS_spike=%.2f MiB\n",
                            sc.name, load_ms, attn_dst->flash_streaming_staging_cap_tokens(), spike_mib);
                check(spike_bytes < 32u * 1024u * 1024u,
                      (tag + " streaming restore peak VmRSS spike < 32 MiB").c_str());
#else
                const size_t live_after = __sanitizer_get_current_allocated_bytes();
                const size_t peak_live_val = std::max(peak_live, live_after);
                const size_t live_spike_bytes = peak_live_val > live_before ? (peak_live_val - live_before) : 0u;
                const double live_spike_mib = live_spike_bytes / (1024.0 * 1024.0);
                std::printf("  [%s] load=%.2f ms | stg_cap=%u | VmRSS_spike=%.2f MiB | asan_live_spike=%.2f MiB\n",
                            sc.name, load_ms, attn_dst->flash_streaming_staging_cap_tokens(), spike_mib, live_spike_mib);
                // Check live allocations independently of ASan shadow pages and quarantine.
                check(live_spike_bytes < 48u * 1024u * 1024u,
                      (tag + " streaming restore peak live heap bounded under ASan (< 48 MiB)").c_str());
                check(spike_bytes < 96u * 1024u * 1024u,
                      (tag + " streaming restore peak VmRSS spike bounded under ASan (< 96 MiB)").c_str());
#endif
#else
                (void) load_ms;
#endif
                check(loaded_bytes == saved_bytes && n_loaded == 1u, (tag + " load_file exact byte count").c_str());
                check(attn_dst->flash_streaming_staging_cap_tokens() == 16384u,
                      (tag + " load_file keeps staging_cap == 16384").c_str());

                // Verify bit-exact roundtrip by re-saving to a second file and checking sample cells at 0, mid, tail!
                const std::string verify_snap = "/tmp/test_q4_scale_ver_" + std::string(sc.name) + "_" + pid_s + ".bin";
                const size_t ver_bytes = llama_state_seq_save_file_ext(
                    ctx_dst.get(), verify_snap.c_str(), 0, loaded_toks.data(), n_loaded, 0);
                check(ver_bytes == saved_bytes, (tag + " re-saved snapshot byte count matches").c_str());

                // Spot-check file SHA / byte equality in 4 MiB streaming chunks (no huge RAM allocation)
                bool files_match = (ver_bytes == saved_bytes);
                if (files_match) {
                    std::ifstream f1(snap_path, std::ios::binary);
                    std::ifstream f2(verify_snap, std::ios::binary);
                    std::vector<uint8_t> b1(4u * 1024u * 1024u), b2(4u * 1024u * 1024u);
                    size_t checked = 0;
                    while (checked < saved_bytes) {
                        const size_t cur = std::min(b1.size(), saved_bytes - checked);
                        f1.read(reinterpret_cast<char *>(b1.data()), (std::streamsize) cur);
                        f2.read(reinterpret_cast<char *>(b2.data()), (std::streamsize) cur);
                        if (!f1 || !f2 || std::memcmp(b1.data(), b2.data(), cur) != 0) {
                            files_match = false;
                            break;
                        }
                        checked += cur;
                    }
                }
                check(files_match, (tag + " restored 128K/256K streaming state is 100% bit-for-bit identical").c_str());

                // Verify mid-pipeline async EIO propagation (>= 4 MiB, jobs.size() > 1 -> exercises producer thread cancellation & join!)
                if (sc.n_ctx == 131072u) {
                    class failing_async_pipeline_reader : public llama_io_read_i {
                    public:
                        failing_async_pipeline_reader(const std::string & path, size_t start_byte, size_t fail_call)
                            : ifs(path, std::ios::binary), base(start_byte), fail_after(fail_call) {
                            ifs.seekg(0, std::ios::end);
                            total = (size_t) ifs.tellg() - base;
                            ifs.seekg((std::streamoff) base, std::ios::beg);
                        }
                        void read(void * dst, size_t size) override {
                            if (size > total - pos) throw std::runtime_error("EOF");
                            ifs.seekg((std::streamoff) (base + pos), std::ios::beg);
                            ifs.read(static_cast<char *>(dst), (std::streamsize) size);
                            if (!ifs) throw std::runtime_error("read error");
                            pos += size;
                        }
                        void read_tensor(ggml_tensor *, size_t, size_t) override {
                            throw std::runtime_error("unexpected read_tensor");
                        }
                        bool can_read_at() const override { return true; }
                        void skip(size_t size) override {
                            if (size > total - pos) throw std::runtime_error("EOF");
                            pos += size;
                        }
                        void read_ranges_at(const llama_io_read_range * ranges, size_t n_ranges) override {
                            if (++calls >= fail_after) {
                                throw std::runtime_error("injected async pipeline EIO");
                            }
                            for (size_t i = 0; i < n_ranges; ++i) {
                                ifs.seekg((std::streamoff) (base + ranges[i].offset), std::ios::beg);
                                ifs.read(static_cast<char *>(ranges[i].dst), (std::streamsize) ranges[i].size);
                                if (!ifs) throw std::runtime_error("read_ranges_at error");
                            }
                        }
                        size_t n_bytes() override { return pos; }

                        std::ifstream ifs;
                        size_t base = 0;
                        size_t total = 0;
                        size_t pos = 0;
                        size_t fail_after = 3;
                        size_t calls = 0;
                    };

                    // seq state file prefix: magic(4) + ver(4) + n_tok(4) + 1 token(4) = 16 bytes
                    failing_async_pipeline_reader async_fr(snap_path, 16u, /*fail_call=*/3u);
                    bool caught_async_eio = false;
                    try {
                        attn_dst->state_read(async_fr, 0, 0);
                    } catch (const std::runtime_error &) {
                        caught_async_eio = true;
                    }
                    check(caught_async_eio, (tag + " injected async-pipeline read_ranges_at EIO propagates cleanly").c_str());
                    check(attn_dst->get_used_cells_max_p1() == 0u,
                          (tag + " async-pipeline EIO rolls back cache with zero leaked cells").c_str());

                    // Verify clean retry after async-pipeline EIO succeeds bit-exact!
                    const size_t retry_bytes = llama_state_seq_load_file_ext(
                        ctx_dst.get(), snap_path.c_str(), 0, loaded_toks.data(), loaded_toks.size(), &n_loaded, 0);
                    check(retry_bytes == saved_bytes && n_loaded == 1u,
                          (tag + " clean retry after async-pipeline EIO succeeds").c_str());

                    // Verify mid-pipeline async save write_at ENOSPC propagation (>= 4 MiB, sjobs.size() > 1)
                    class failing_async_save_writer : public llama_io_write_i {
                    public:
                        size_t fail_after_calls = 12; // after K/V headers + first payload chunk
                        size_t calls            = 0;
                        bool   region_ended     = false;
                        size_t seq_bytes        = 0;
                        void write(const void *, size_t s) override { seq_bytes += s; }
                        void write_tensor(ggml_tensor *, size_t, size_t s) override { seq_bytes += s; }
                        bool can_write_at() const override { return true; }
                        void begin_random_write_region(size_t) override {}
                        void write_at(size_t, const void *, size_t) override {
                            if (++calls >= fail_after_calls) {
                                throw std::runtime_error("injected async-save write_at ENOSPC");
                            }
                        }
                        void end_random_write_region() override { region_ended = true; }
                        size_t n_bytes() override { return seq_bytes; }
                    };
                    failing_async_save_writer async_fw;
                    bool caught_async_save_err = false;
                    try {
                        attn_dst->state_write(async_fw, 0, 0);
                    } catch (const std::runtime_error &) {
                        caught_async_save_err = true;
                    }
                    check(caught_async_save_err && !async_fw.region_ended,
                          (tag + " injected async-save write_at ENOSPC cancels producer and propagates cleanly").c_str());
                }

                std::remove(verify_snap.c_str());
                unsetenv("LLAMA_STATE_IO_THREADS");
            }

            std::remove(snap_path.c_str());
            std::remove(back_a.c_str());
            std::remove(back_b.c_str());
        }
    }

    // -----------------------------------------------------------------------
    // Part D: Fault / Truncation / Header Corruption Error Chain & Clean Recovery
    // -----------------------------------------------------------------------
    {
        auto gguf = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/256, /*with_ple=*/false);
        llama_model_params mp = llama_model_default_params();
        mp.progress_callback = silent_progress;
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
        mp.devices = devs;
        size_t seed = 555666;
        llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mp));

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.type_k          = GGML_TYPE_Q8_0;
        cp.type_v          = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        llama_context_ptr ctx_good(llama_init_from_model(model.get(), cp));
        llama_context_ptr ctx_err(llama_init_from_model(model.get(), cp));
        auto * attn_err = dynamic_cast<llama_memory_hybrid_idx *>(ctx_err->get_memory())->get_mem_attn();
        const std::string back_err = "/tmp/test_q4_fs_err_" + pid_s + ".bin";
        check(attn_err->enable_flash_streaming(back_err) > 0, "err: streaming enabled");

        std::vector<llama_token> prompt = { 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59 };
        auto logits_good = decode_tokens_and_get_last_logits(ctx_good.get(), model.get(), prompt, 0);
        const llama_token next_tok = argmax_token(logits_good);
        const std::string good_snap = "/tmp/test_q4_fs_err_good_" + pid_s + ".bin";
        const std::string bad_snap  = "/tmp/test_q4_fs_err_bad_" + pid_s + ".bin";
        const size_t good_sz = llama_state_seq_save_file_ext(
            ctx_good.get(), good_snap.c_str(), 0, prompt.data(), prompt.size(), 0);
        check(good_sz > 0, "err: good snapshot saved");
        auto [ref_toks, ref_logits] = greedy_continue(ctx_good.get(), model.get(), next_tok, (llama_pos) prompt.size(), 6);

        const auto good_bytes = read_binary_file_all(good_snap);
        check(good_bytes.size() == good_sz, "err: good snapshot bytes loaded");

        // Locate header offsets inside good_bytes:
        // [magic:4][ver:4][n_tok:4][tokens:16*4=64] => state starts at 76
        // [n_stream:4][cell_count:4][meta:16*20=320 (M-RoPE)] => data starts at 404
        // [v_trans:4][n_layer:4] => layer 0 K header at data_off+8
        const size_t meta_rec_sz = sizeof(llama_pos) + sizeof(uint32_t) + 2u * sizeof(llama_pos) + sizeof(llama_seq_id);
        const size_t data_off   = 12u + prompt.size() * sizeof(llama_token) + 8u + prompt.size() * meta_rec_sz;
        const size_t k0_hdr_off = data_off + 8u;
        const size_t k_sec_sz   = 4u * (12u + prompt.size() * ggml_row_size(GGML_TYPE_Q8_0, 128));
        const size_t v0_hdr_off = k0_hdr_off + k_sec_sz;

        std::vector<llama_token> tmp_toks(prompt.size() + 4);
        size_t n_ld = 0;

        // 1) Truncated snapshots at 5 strategic cut points (K hdr, mid-K, V hdr, mid-V, 1B short of V end)
        const size_t cut_points[] = {
            k0_hdr_off + 4u,
            k0_hdr_off + 128u,
            v0_hdr_off + 4u,
            v0_hdr_off + 128u,
            v0_hdr_off + k_sec_sz - 1u,
        };
        for (size_t ci = 0; ci < sizeof(cut_points) / sizeof(cut_points[0]); ++ci) {
            const size_t cut = std::min(cut_points[ci], good_bytes.size() - 1u);
            check(write_binary_file_all(bad_snap, good_bytes.data(), cut), "err: wrote truncated snap");
            const size_t rc = llama_state_seq_load_file_ext(
                ctx_err.get(), bad_snap.c_str(), 0, tmp_toks.data(), tmp_toks.size(), &n_ld, 0);
            check(rc == 0, "err: truncated snapshot rejected cleanly");
            check(attn_err->get_used_cells_max_p1() == 0, "err: truncated load leaves cache cleanly rolled back");
        }

        // 2) Corrupt K type, K row size, V type, V row size, v_trans, n_layer
        auto test_corrupt_u32 = [&](size_t off, uint32_t bad_val, const char * label) {
            auto mut = good_bytes;
            std::memcpy(mut.data() + off, &bad_val, sizeof(bad_val));
            check(write_binary_file_all(bad_snap, mut.data(), mut.size()), "err: wrote corrupt snap");
            const size_t rc = llama_state_seq_load_file_ext(
                ctx_err.get(), bad_snap.c_str(), 0, tmp_toks.data(), tmp_toks.size(), &n_ld, 0);
            check(rc == 0, label);
            check(attn_err->get_used_cells_max_p1() == 0, "err: corrupt load rolled back cleanly");
        };
        test_corrupt_u32(data_off,        1u,               "err: v_trans mismatch rejected");
        test_corrupt_u32(data_off + 4u,   99u,              "err: n_layer mismatch rejected");
        test_corrupt_u32(k0_hdr_off,      (uint32_t) 999,   "err: K type mismatch rejected");
        test_corrupt_u32(k0_hdr_off + 4u, 777u,             "err: K row_size mismatch rejected");
        test_corrupt_u32(v0_hdr_off,      (uint32_t) 999,   "err: V type mismatch rejected");
        test_corrupt_u32(v0_hdr_off + 4u, 777u,             "err: V row_size mismatch rejected");

        // 3) Clean retry after all 11 consecutive failures must succeed bit-for-bit!
        const size_t retry_rc = llama_state_seq_load_file_ext(
            ctx_err.get(), good_snap.c_str(), 0, tmp_toks.data(), tmp_toks.size(), &n_ld, 0);
        check(retry_rc == good_sz && n_ld == prompt.size(), "err: clean retry after faults succeeded");
        auto [got_toks, got_logits] = greedy_continue(ctx_err.get(), model.get(), next_tok, (llama_pos) prompt.size(), 6);
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(ref_logits, got_logits, dmax, drms);
        check(dmax == 0.0f && got_toks == ref_toks,
              "err: clean retry after faults achieves max_logit_diff == 0.0");

        // 4) Mid-stream fault injection on random-access write_at() (ENOSPC) and read_ranges_at() (EIO)
        {
            class failing_random_writer : public llama_io_write_i {
            public:
                size_t fail_after_calls = 3;
                size_t write_at_calls   = 0;
                bool   region_ended     = false;
                size_t bytes_seq        = 0;

                void write(const void *, size_t size) override { bytes_seq += size; }
                void write_tensor(ggml_tensor *, size_t, size_t size) override { bytes_seq += size; }
                bool can_write_at() const override { return true; }
                void begin_random_write_region(size_t) override {}
                void write_at(size_t, const void *, size_t) override {
                    if (++write_at_calls >= fail_after_calls) {
                        throw std::runtime_error("injected write_at ENOSPC");
                    }
                }
                void end_random_write_region() override { region_ended = true; }
                size_t n_bytes() override { return bytes_seq; }
            };

            failing_random_writer fw;
            bool caught_write_err = false;
            try {
                attn_err->state_write(fw, 0, 0);
            } catch (const std::runtime_error &) {
                caught_write_err = true;
            }
            check(caught_write_err, "err: injected write_at failure propagates to caller");
            check(!fw.region_ended, "err: failed write_at does not commit end_random_write_region");

            // Serialize attn_err cleanly, then inject a mid-restore EIO in read_ranges_at()
            seq_only_io_writer good_attn_io;
            attn_err->state_write(good_attn_io, 0, 0);

            class failing_random_reader : public llama_io_read_i {
            public:
                failing_random_reader(const uint8_t * p, size_t len, size_t fail_call)
                    : base(p), total(len), fail_after(fail_call) {}

                void read(void * dst, size_t size) override {
                    if (size > total - pos) throw std::runtime_error("EOF");
                    if (size > 0) std::memcpy(dst, base + pos, size);
                    pos += size;
                }
                void read_tensor(ggml_tensor *, size_t, size_t) override {
                    throw std::runtime_error("unexpected read_tensor");
                }
                bool can_read_at() const override { return true; }
                void skip(size_t size) override {
                    if (size > total - pos) throw std::runtime_error("EOF");
                    pos += size;
                }
                void read_ranges_at(const llama_io_read_range * ranges, size_t n_ranges) override {
                    if (++calls >= fail_after) {
                        throw std::runtime_error("injected read_ranges_at EIO");
                    }
                    for (size_t i = 0; i < n_ranges; ++i) {
                        std::memcpy(ranges[i].dst, base + ranges[i].offset, ranges[i].size);
                    }
                }
                size_t n_bytes() override { return pos; }

                const uint8_t * base = nullptr;
                size_t total = 0;
                size_t pos   = 0;
                size_t fail_after = 1;
                size_t calls = 0;
            };

            failing_random_reader fr(good_attn_io.buf.data(), good_attn_io.buf.size(), /*fail_call=*/2u);
            bool caught_read_err = false;
            try {
                attn_err->state_read(fr, 0, 0);
            } catch (const std::runtime_error &) {
                caught_read_err = true;
            }
            check(caught_read_err, "err: injected mid-restore read_ranges_at EIO propagates");
            check(attn_err->get_used_cells_max_p1() == 0,
                  "err: mid-restore read_ranges_at EIO rolls back cache cleanly");

            // Clean retry after injected read_ranges_at EIO must still succeed bit-exact!
            const size_t retry2 = llama_state_seq_load_file_ext(
                ctx_err.get(), good_snap.c_str(), 0, tmp_toks.data(), tmp_toks.size(), &n_ld, 0);
            check(retry2 == good_sz && n_ld == prompt.size(),
                  "err: clean retry after injected read_ranges_at EIO succeeds");
            auto [got2_toks, got2_logits] = greedy_continue(ctx_err.get(), model.get(), next_tok, (llama_pos) prompt.size(), 6);
            float dmax2 = 0.0f; double drms2 = 0.0;
            compare_logits(ref_logits, got2_logits, dmax2, drms2);
            check(dmax2 == 0.0f && got2_toks == ref_toks,
                  "err: clean retry after injected EIO achieves max_logit_diff == 0.0");
        }

        std::remove(good_snap.c_str());
        std::remove(bad_snap.c_str());
        std::remove(back_err.c_str());
    }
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
    test_path_b_parallel_odirect_and_coherence();
    test_qsa_hot_block_lru_cache();
    test_zero_fdatasync_and_block_dedup();
    test_1m_sparse_streaming_and_zero_leak();
    test_flash_streaming_snapshot_zero_amp_and_bounded_restore();

    // 7. Unified non-prime thread affinity & worker naming primitives (llama-thread-affinity.h)
    {
        std::printf("\n=== Thread Affinity Primitives (llama-thread-affinity.h) ===\n");

        // 6+2 flagship mobile SoC topology -> cpu0..5 non-prime, cpu6..7 prime
        const long freqs_6p2[8] = { 3532800, 3532800, 3532800, 3532800, 3532800, 3532800, 4320000, 4320000 };
        bool mask[8] = { false };
        const int n_6p2 = llama_classify_non_prime_freqs(freqs_6p2, 8, mask);
        check(n_6p2 == 6 && mask[0] && mask[5] && !mask[6] && !mask[7],
              "6+2 topology detects 6 non-prime CPUs (cpu0..5) and leaves prime cpu6..7 unpinned");

        // 1+3+4 heterogeneous topology -> cpu0..6 non-prime, cpu7 prime
        const long freqs_134[8] = { 2200000, 2200000, 2200000, 2200000, 3100000, 3100000, 3100000, 3800000 };
        const int n_134 = llama_classify_non_prime_freqs(freqs_134, 8, mask);
        check(n_134 == 7 && mask[0] && mask[6] && !mask[7],
              "1+3+4 topology detects 7 non-prime CPUs (cpu0..6) and leaves prime cpu7 unpinned");

        // Homogeneous 8-core desktop/server -> 0 non-prime CPUs
        const long freqs_homo[8] = { 3600000, 3600000, 3600000, 3600000, 3600000, 3600000, 3600000, 3600000 };
        check(llama_classify_non_prime_freqs(freqs_homo, 8, mask) == 0,
              "homogeneous 8-core topology returns 0 non-prime CPUs");

        // Missing/offline core frequency -> safely returns 0 (never misclassifies offline prime core)
        const long freqs_offline[8] = { 3532800, 3532800, 3532800, 3532800, 3532800, 3532800, 4320000, 0 };
        check(llama_classify_non_prime_freqs(freqs_offline, 8, mask) == 0,
              "offline CPU (freq==0) safely disables non-prime classification");

        // < 6 CPUs -> safely returns 0
        const long freqs_small[4] = { 2000000, 2000000, 2000000, 3000000 };
        check(llama_classify_non_prime_freqs(freqs_small, 4, mask) == 0,
              "< 6 CPU count safely disables non-prime classification");

        // Env parsing for LLAMA_MOE_IO_NICE and LLAMA_MOE_PIN_NON_PRIME
        setenv("LLAMA_MOE_IO_NICE", "7", 1);
        check(llama_io_worker_nice_value(4) == 7, "LLAMA_MOE_IO_NICE=7 parsed accurately");
        setenv("LLAMA_MOE_IO_NICE", "99", 1);
        check(llama_io_worker_nice_value(4) == 19, "LLAMA_MOE_IO_NICE=99 clamped to 19");
        setenv("LLAMA_MOE_IO_NICE", "-5", 1);
        check(llama_io_worker_nice_value(4) == 0, "LLAMA_MOE_IO_NICE=-5 clamped to 0");
        unsetenv("LLAMA_MOE_IO_NICE");

        setenv("LLAMA_MOE_PIN_NON_PRIME", "off", 1);
        check(!llama_pin_non_prime_enabled(), "LLAMA_MOE_PIN_NON_PRIME=off disables pinning");
        setenv("LLAMA_MOE_PIN_NON_PRIME", "no", 1);
        check(!llama_pin_non_prime_enabled(), "LLAMA_MOE_PIN_NON_PRIME=no disables pinning");
        setenv("LLAMA_MOE_PIN_NON_PRIME", "NO", 1);
        check(!llama_pin_non_prime_enabled(), "LLAMA_MOE_PIN_NON_PRIME=NO disables pinning");
        setenv("LLAMA_MOE_PIN_NON_PRIME", "1", 1);
        check(llama_pin_non_prime_enabled(), "LLAMA_MOE_PIN_NON_PRIME=1 enables pinning");
        unsetenv("LLAMA_MOE_PIN_NON_PRIME");

#if defined(__linux__)
        // Verify worker naming & >15-char safe truncation on spawned Linux threads
        std::string observed_pref;
        std::string observed_io;
        std::string observed_trunc;
        std::thread([&] {
            llama_configure_worker_thread("kv-pref", llama_worker_class::background_io);
            char buf[32] = {};
            if (pthread_getname_np(pthread_self(), buf, sizeof(buf)) == 0) {
                observed_pref = buf;
            }
        }).join();
        std::thread([&] {
            llama_configure_worker_thread("kv-io", 3, llama_worker_class::background_io);
            char buf[32] = {};
            if (pthread_getname_np(pthread_self(), buf, sizeof(buf)) == 0) {
                observed_io = buf;
            }
        }).join();
        std::thread([&] {
            llama_set_current_thread_name("very-long-worker-thread-name-exceeding-15");
            char buf[32] = {};
            if (pthread_getname_np(pthread_self(), buf, sizeof(buf)) == 0) {
                observed_trunc = buf;
            }
        }).join();
        std::string observed_explicit;
        std::thread([&] {
            const int pinned = llama_configure_worker_thread_explicit("moe-io", false, 0);
            check(pinned == 0, "explicit pin_non_prime=false returns 0 pinned");
            char buf[32] = {};
            if (pthread_getname_np(pthread_self(), buf, sizeof(buf)) == 0) {
                observed_explicit = buf;
            }
        }).join();
        check(observed_pref == "kv-pref", "worker thread named 'kv-pref'");
        check(observed_io == "kv-io-3", "indexed worker thread named 'kv-io-3'");
        check(observed_trunc == "very-long-worke", "overlong thread name truncated safely to 15 chars");
        check(observed_explicit == "moe-io", "explicit worker thread named 'moe-io'");
#endif
    }

    // Q4_0 / K8V4 / TQ4_0 / TQ3_0 UFS streamer alignment & round-trip verification
    {
        qwen4_hybrid_spec spec{};
        const uint32_t k_q8_row  = (uint32_t) ggml_row_size(GGML_TYPE_Q8_0,  spec.n_head_kv * spec.head_dim);
        const uint32_t v_q4_row  = (uint32_t) ggml_row_size(GGML_TYPE_Q4_0,  spec.n_head_kv * spec.head_dim);
        const uint32_t k_tq4_row = (uint32_t) ggml_row_size(GGML_TYPE_TQ4_0, spec.n_head_kv * spec.head_dim);
        const uint32_t v_tq3_row = (uint32_t) ggml_row_size(GGML_TYPE_TQ3_0, spec.n_head_kv * spec.head_dim);
        check(k_q8_row  == 544u, "Qwen4 Q8_0 row size == 544 B");
        check(v_q4_row  == 288u, "Qwen4 Q4_0 row size == 288 B");
        check(k_tq4_row == 264u, "Qwen4 TQ4_0 row size == 264 B");
        check(v_tq3_row == 200u, "Qwen4 TQ3_0 row size == 200 B");

        const auto fp_q8      = qwen4_compute_footprint(spec, 131072, GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0);
        const auto fp_k8v4    = qwen4_compute_footprint(spec, 131072, GGML_TYPE_Q8_0,  GGML_TYPE_Q4_0);
        const auto fp_k4v4    = qwen4_compute_footprint(spec, 131072, GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0);
        const auto fp_tq4     = qwen4_compute_footprint(spec, 131072, GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0);
        const auto fp_tq4_tq3 = qwen4_compute_footprint(spec, 131072, GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0);
        check(fp_k8v4.attn_kv_bytes()    < fp_q8.attn_kv_bytes(),   "K8V4 attn KV footprint < Q8_0");
        check(fp_k4v4.attn_kv_bytes()    < fp_k8v4.attn_kv_bytes(), "K4V4 attn KV footprint < K8V4");
        check(fp_tq4.attn_kv_bytes()     < fp_k4v4.attn_kv_bytes(), "TQ4+TQ4 attn KV footprint < Q4_0");
        check(fp_tq4_tq3.attn_kv_bytes() < fp_tq4.attn_kv_bytes(),  "TQ4+TQ3 attn KV footprint < TQ4+TQ4");

        struct mode_case {
            const char * name;
            uint32_t     k_row;
            uint32_t     v_row;
            uint32_t     block_toks;
            size_t       exp_block_stride;
        };
        const mode_case cases[] = {
            { "K8V4-64t",    k_q8_row,  v_q4_row,  64u, 53248u }, // 64 * (544 + 288) = 13 * 4096 (0 B pad)
            { "K4V4-64t",    v_q4_row,  v_q4_row,  64u, 36864u }, // 64 * (288 + 288) =  9 * 4096 (0 B pad)
            { "K8V4-8t",     k_q8_row,  v_q4_row,   8u,  8192u }, // 8 * 832 = 6656 -> 2 * 4096
            { "K4V4-8t",     v_q4_row,  v_q4_row,   8u,  8192u }, // 8 * 576 = 4608 -> 2 * 4096
            { "TQ4TQ4-64t",  k_tq4_row, k_tq4_row, 64u, 36864u }, // 64 * (264 + 264) = 33792 ->  9 * 4096
            { "TQ4TQ3-64t",  k_tq4_row, v_tq3_row, 64u, 32768u }, // 64 * (264 + 200) = 29696 ->  8 * 4096
            { "Q8TQ4-64t",   k_q8_row,  k_tq4_row, 64u, 53248u }, // 64 * (544 + 264) = 51712 -> 13 * 4096
            { "Q8TQ3-64t",   k_q8_row,  v_tq3_row, 64u, 49152u }, // 64 * (544 + 200) = 47616 -> 12 * 4096
            { "TQ4TQ4-8t",   k_tq4_row, k_tq4_row,  8u,  8192u }, //  8 * 528 = 4224 -> 2 * 4096
            { "TQ4TQ3-8t",   k_tq4_row, v_tq3_row,  8u,  4096u }, //  8 * 464 = 3712 -> 1 * 4096 (single 4 KiB page!)
            { "Q8TQ4-8t",    k_q8_row,  k_tq4_row,  8u,  8192u }, //  8 * 808 = 6464 -> 2 * 4096
            { "Q8TQ3-8t",    k_q8_row,  v_tq3_row,  8u,  8192u }, //  8 * 744 = 5952 -> 2 * 4096
        };

        for (const auto & mc : cases) {
            const std::string path = std::string("/tmp/test-qwen4-q4-kv-") + mc.name + "-" + std::to_string(::getpid()) + ".bin";
            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers           = 4;
            cfg.n_ctx_max             = 512;
            cfg.k_row_bytes           = mc.k_row;
            cfg.v_row_bytes           = mc.v_row;
            cfg.idx_row_bytes         = 0;
            cfg.n_slots               = 2;
            cfg.block_tokens          = mc.block_toks;
            cfg.interleave_kv         = 1;
            cfg.o_direct              = 0; // portable tmpfs/buffered test
            cfg.qsa_block_cache_bytes = 256u * 1024u;
            cfg.backing_path          = path;
            cfg.unlink_on_open        = true;
            cfg.unlink_on_close       = true;

            llama_qwen4_kv_streamer streamer(cfg);
            check(streamer.block_stride_bytes() == mc.exp_block_stride,
                  (std::string(mc.name) + " exact 4 KiB block stride").c_str());
            check((streamer.block_stride_bytes() % llama_qwen4_kv_streamer::kDirectAlign) == 0u,
                  (std::string(mc.name) + " block stride 4 KiB aligned").c_str());
            check(streamer.k_row_bytes() == mc.k_row && streamer.v_row_bytes() == mc.v_row,
                  (std::string(mc.name) + " row stride getters match config").c_str());

            const uint32_t n_tok = 300;
            std::vector<uint8_t> k_ref((size_t) n_tok * mc.k_row);
            std::vector<uint8_t> v_ref((size_t) n_tok * mc.v_row);
            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t b = 0; b < mc.k_row; ++b) {
                    k_ref[(size_t) t * mc.k_row + b] = (uint8_t) ((t * 31u + b * 7u + 13u) & 0xFFu);
                }
                for (uint32_t b = 0; b < mc.v_row; ++b) {
                    v_ref[(size_t) t * mc.v_row + b] = (uint8_t) ((t * 53u + b * 11u + 29u) & 0xFFu);
                }
            }
            // Write in two chunks (bulk + partial decode tail) to exercise dirty tail cache + full blocks
            streamer.write_tokens(1, 0, 260, k_ref.data(), v_ref.data());
            streamer.write_tokens(1, 260, 40, k_ref.data() + 260u * mc.k_row, v_ref.data() + 260u * mc.v_row);
            streamer.flush_dirty_tail_blocks();

            streamer.prefetch_layer_async(1, n_tok);
            const auto dense = streamer.acquire_layer(1, n_tok);
            check(dense.n_tokens == n_tok, (std::string(mc.name) + " dense acquire n_tokens").c_str());
            check(std::memcmp(dense.k_data, k_ref.data(), k_ref.size()) == 0,
                  (std::string(mc.name) + " dense K byte-exact").c_str());
            check(std::memcmp(dense.v_data, v_ref.data(), v_ref.size()) == 0,
                  (std::string(mc.name) + " dense V byte-exact").c_str());

            // QSA block-sparse gather (r=4 blocks + tail)
            const uint32_t blks[] = { 0u, 3u, 15u, 40u, 64u };
            const auto sparse = streamer.gather_qsa_blocks(1, blks, 5, 4, 288, 12, 0, true);
            check(sparse.n_tokens == 5u * 4u + 12u, (std::string(mc.name) + " QSA gather n_tokens").c_str());
            bool qsa_ok = true;
            for (uint32_t bi = 0; bi < 5 && qsa_ok; ++bi) {
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t src_t = blks[bi] * 4u + j;
                    const uint32_t dst_t = bi * 4u + j;
                    if (std::memcmp(sparse.k_data + dst_t * mc.k_row, k_ref.data() + src_t * mc.k_row, mc.k_row) != 0 ||
                        std::memcmp(sparse.v_data + dst_t * mc.v_row, v_ref.data() + src_t * mc.v_row, mc.v_row) != 0) {
                        qsa_ok = false;
                        break;
                    }
                }
            }
            for (uint32_t j = 0; j < 12 && qsa_ok; ++j) {
                const uint32_t src_t = 288u + j;
                const uint32_t dst_t = 20u + j;
                if (std::memcmp(sparse.k_data + dst_t * mc.k_row, k_ref.data() + src_t * mc.k_row, mc.k_row) != 0 ||
                    std::memcmp(sparse.v_data + dst_t * mc.v_row, v_ref.data() + src_t * mc.v_row, mc.v_row) != 0) {
                    qsa_ok = false;
                }
            }
            check(qsa_ok, (std::string(mc.name) + " QSA gather K/V byte-exact").c_str());
        }
    }

    // -------------------------------------------------------------------------
    // Test: gather_qsa_blocks_direct (zero-staging direct scatter parity,
    //       interleaved & split layouts, LRU + dirty tail + cold miss,
    //       zero staging RAM growth, and null/OOB negative guards)
    // -------------------------------------------------------------------------
    {
        std::printf("\n--- Test: gather_qsa_blocks_direct (direct scatter parity & guards) ---\n");
        for (int interleave : { 1, 0 }) {
            const std::string tag = interleave ? "interleaved" : "split";
            const std::string path = std::string("/tmp/test-qwen4-direct-scatter-") + tag + "-" + std::to_string(::getpid()) + ".bin";
            const uint32_t n_ctx  = 512;
            const uint32_t k_row  = 544; // Q8_0 (512 elems)
            const uint32_t v_row  = 288; // Q4_0 (512 elems, asymmetric K/V)

            llama_qwen4_kv_streamer::config cfg{};
            cfg.n_fa_layers           = 2;
            cfg.n_ctx_max             = n_ctx;
            cfg.k_row_bytes           = k_row;
            cfg.v_row_bytes           = v_row;
            cfg.idx_row_bytes         = 0;
            cfg.n_slots               = 2;
            cfg.staging_cap_tokens    = 16; // deliberately tiny: direct scatter must NOT grow staging
            cfg.block_tokens          = 64;
            cfg.interleave_kv         = interleave;
            cfg.o_direct              = 0;
            cfg.n_io_threads          = 4;
            cfg.qsa_block_cache_bytes = 512u * 1024u;
            cfg.backing_path          = path;
            cfg.unlink_on_open        = true;
            cfg.unlink_on_close       = true;

            llama_qwen4_kv_streamer streamer(cfg);
            const size_t staging_before = streamer.staging_ram_bytes();

            const uint32_t n_tok = 300;
            std::vector<uint8_t> k_ref((size_t) n_tok * k_row);
            std::vector<uint8_t> v_ref((size_t) n_tok * v_row);
            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t b = 0; b < k_row; ++b) {
                    k_ref[(size_t) t * k_row + b] = (uint8_t) ((t * 37u + b * 5u + 17u) & 0xFFu);
                }
                for (uint32_t b = 0; b < v_row; ++b) {
                    v_ref[(size_t) t * v_row + b] = (uint8_t) ((t * 61u + b * 13u + 41u) & 0xFFu);
                }
            }
            // Write bulk + unflushed dirty tail to exercise cold pread + dirty tail block hit
            streamer.write_tokens(0, 0, 260, k_ref.data(), v_ref.data());
            streamer.write_tokens(0, 260, 40, k_ref.data() + 260u * k_row, v_ref.data() + 260u * v_row);

            // Unsorted + duplicate block IDs (r=4) + tail [288, 300) -> total 28 unique tokens (> staging_cap_tokens=16)
            const uint32_t blks[] = { 64u, 3u, 15u, 3u, 0u, 40u };
            const uint32_t unique_blks[] = { 0u, 3u, 15u, 40u, 64u };
            const uint8_t kSentinel = 0xEE;

            // Pass 1: cold miss + dirty tail hit (populates LRU); Pass 2: 100% LRU hit
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<uint8_t> dst_k((size_t) n_ctx * k_row, kSentinel);
                std::vector<uint8_t> dst_v((size_t) n_ctx * v_row, kSentinel);

                const uint32_t scattered = streamer.gather_qsa_blocks_direct(
                    0, blks, 6, 4, 288, 12,
                    dst_k.data(), dst_k.size(), dst_v.data(), dst_v.size(),
                    0, true);
                check(scattered == 5u * 4u + 12u,
                      (tag + " pass " + std::to_string(pass) + " direct scatter token count").c_str());

                std::vector<uint8_t> selected(n_ctx, 0);
                for (uint32_t b : unique_blks) {
                    for (uint32_t j = 0; j < 4u; ++j) {
                        selected[b * 4u + j] = 1;
                    }
                }
                for (uint32_t t = 288u; t < 300u; ++t) {
                    selected[t] = 1;
                }

                bool parity_ok = true;
                bool sentinel_ok = true;
                for (uint32_t t = 0; t < n_ctx; ++t) {
                    if (selected[t]) {
                        if (std::memcmp(dst_k.data() + (size_t) t * k_row, k_ref.data() + (size_t) t * k_row, k_row) != 0 ||
                            std::memcmp(dst_v.data() + (size_t) t * v_row, v_ref.data() + (size_t) t * v_row, v_row) != 0) {
                            parity_ok = false;
                            break;
                        }
                    } else {
                        for (uint32_t b = 0; b < k_row; ++b) {
                            if (dst_k[(size_t) t * k_row + b] != kSentinel) {
                                sentinel_ok = false;
                                break;
                            }
                        }
                        for (uint32_t b = 0; b < v_row && sentinel_ok; ++b) {
                            if (dst_v[(size_t) t * v_row + b] != kSentinel) {
                                sentinel_ok = false;
                                break;
                            }
                        }
                        if (!sentinel_ok) {
                            break;
                        }
                    }
                }
                check(parity_ok, (tag + " pass " + std::to_string(pass) + " direct scatter K/V byte-exact").c_str());
                check(sentinel_ok, (tag + " pass " + std::to_string(pass) + " unselected slots untouched").c_str());
            }

            check(streamer.staging_ram_bytes() == staging_before,
                  (tag + " direct scatter does not grow staging RAM").c_str());

            // Negative guards: null pointer & undersized destination buffer
            {
                std::vector<uint8_t> small_k((size_t) 10u * k_row, kSentinel);
                std::vector<uint8_t> small_v((size_t) 10u * v_row, kSentinel);
                bool caught_null = false;
                try {
                    streamer.gather_qsa_blocks_direct(
                        0, unique_blks, 1, 4, 0, 0, nullptr, small_k.size(), small_v.data(), small_v.size(), 0, false);
                } catch (const std::invalid_argument &) {
                    caught_null = true;
                }
                check(caught_null, (tag + " direct scatter rejects null dst_k").c_str());

                bool caught_oob = false;
                try {
                    streamer.gather_qsa_blocks_direct(
                        0, unique_blks, 5, 4, 0, 0, small_k.data(), small_k.size(), small_v.data(), small_v.size(), 0, false);
                } catch (const std::out_of_range &) {
                    caught_oob = true;
                }
                check(caught_oob, (tag + " direct scatter rejects undersized dst buffer").c_str());

                bool oob_untouched = true;
                for (uint8_t c : small_k) {
                    if (c != kSentinel) { oob_untouched = false; break; }
                }
                for (uint8_t c : small_v) {
                    if (c != kSentinel) { oob_untouched = false; break; }
                }
                check(oob_untouched, (tag + " rejected OOB direct scatter writes 0 bytes").c_str());
            }
        }
    }

    llama_backend_free();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
