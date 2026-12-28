// Host unit & stress test suite for Qwen4 KV-First Flash Offload 3-Tier Pressure Ladder
//
// Verifies:
//   1. Active Flash KV Streaming (B1 Dense 3:1 Async Prefetch) inside real llama_decode()
//      on 16-layer Qwen4 (F16 non-paged & Q8_0 paged, including paged growth while streaming)
//      with 0.000e+00 bit-exact logits vs non-offloaded reference.
//   2. Active Flash KV Streaming (B2 QSA Block-Sparse Top-K Gather) inside real llama_decode()
//      with streamer_qsa_gather_calls > 0 and 0.000e+00 bit-exact logits.
//   3. Idle/Background Full Offload (IDLE_EVICT) + transparent auto-restore on llama_decode()
//      (both lossless 0.000e+00 and COMPACT_RECURRENT FP16-S) + stale-snapshot invalidation on clear().
//   4. Strict Tier 1 -> Tier 2 -> Tier 3 pressure ladder ordering, MoE expert slot protection
//      during Tier 1 & Tier 2, and strict reverse restore order (MoE slots FIRST, Flash KV SECOND).
//   5. Flash I/O failure (unwritable/invalid directory) graceful fallback to Tier 3 with zero
//      crashes, zero dangling pointers, and 0.000e+00 preserved KV logits.
//   6. Repeated pressure oscillation (10 cycles of offload <-> decode <-> restore) with zero
//      leaked backing files and 0.000e+00 bit-exact logits.
//   7. Speculative multi-row verify (n_tokens=2..6) + partial rejection seq_rm rollback under
//      active B1+B2 streaming + K-shift get_can_shift() guard (0.000e+00).
//   8. IDLE_EVICT under seq_rm(0, -1, -1) snapshot invalidation & partial seq_rm(0, k, -1) == false.
//   9. Interior seq_rm hole reuse under active streaming decode (0.000e+00).
//  10. Cascade STREAMING -> IDLE_EVICT transition + live offloaded_bytes growth + transparent auto-restore.
//  11. Concurrent high-frequency get_pressure_stats() polling vs offload/decode/restore stress test.
//  12. Multi-chunk (>2048-token) enable_flash_streaming() transfer + streaming decode + restore
//      bit-exactness (verifies 128K OOM-spike fix across 2048-token chunk & 64-token block boundaries).
//  13. Explicit llama_context_kv_ensure_resident() auto-restore (update_slots pre-decode path),
//      STREAMING-mode preservation, and graceful recovery when IDLE_EVICT backing file is deleted
//      or truncated/corrupted mid-body.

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
#include "../src/llama-model-saver.h"
#include "../src/llama-moe-slot.h"
#include "../src/llama-moe-paging-pressure.h"
#include "../src/llama-moe-reclaim-policy.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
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

static bool silent_progress(float, void *) { return true; }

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

static gguf_context_ptr build_qwen4_gguf(uint32_t n_layer = 16, uint32_t n_ctx = 512, bool mixed_dense = false) {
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
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4)); // 3 GDN : 1 Full-Attn (16L -> 4 FA + 12 GDN)
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    // Hyper-connections & QSA Lightning Indexer (compress_ratio=4, top_k=16 -> dense_limit=19)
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
    if (mixed_dense) comp_ratios.at(3) = 0;
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    // MoE
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(4));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));

    // GDN linear attention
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
    return (llama_token) (std::max_element(logits.begin(), logits.end()) - logits.begin());
}

static std::pair<std::vector<llama_token>, std::vector<float>> greedy_continue(
        llama_context * ctx,
        const llama_model * model,
        llama_token first_tok,
        llama_pos pos_start,
        int n_steps) {
    std::vector<llama_token> generated;
    std::vector<float> all_logits;
    llama_token cur = first_tok;
    for (int i = 0; i < n_steps; ++i) {
        auto logits = decode_tokens_and_get_last_logits(ctx, model, {cur}, pos_start + i);
        all_logits.insert(all_logits.end(), logits.begin(), logits.end());
        cur = argmax_token(logits);
        generated.push_back(cur);
    }
    return { generated, all_logits };
}

static void compare_logits(const std::vector<float> & a, const std::vector<float> & b, float & max_diff, double & rms_diff) {
    check(a.size() == b.size(), "logit vector sizes match");
    max_diff = 0.0f;
    double sum_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) max_diff = d;
        sum_sq += (double) d * (double) d;
    }
    rms_diff = a.empty() ? 0.0 : std::sqrt(sum_sq / (double) a.size());
}

static llama_model_ptr init_cpu_model(gguf_context * gguf_ctx, size_t seed = 2026) {
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mparams.devices = devs;
    return llama_model_ptr(llama_model_init_from_user(gguf_ctx, set_tensor_data, &seed, mparams));
}

static llama_context_params make_qwen4_cparams(uint32_t n_ctx, ggml_type kv_type, bool paged, uint32_t page_size = 64) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = 256;
    cparams.n_ubatch = 64;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.type_k = kv_type;
    cparams.type_v = kv_type;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.kv_paged = paged;
    cparams.kv_page_size = paged ? page_size : 0;
    cparams.kv_paged_init_pages = paged ? 1 : 0;
    return cparams;
}

static size_t count_files_in_dir(const std::string & dir) {
    DIR * d = ::opendir(dir.c_str());
    if (!d) return 0;
    size_t count = 0;
    while (struct dirent * ent = ::readdir(d)) {
        if (std::strcmp(ent->d_name, ".") != 0 && std::strcmp(ent->d_name, "..") != 0) {
            ++count;
        }
    }
    ::closedir(d);
    return count;
}

static void reset_pressure_env() {
    unsetenv("LLAMA_KV_FIRST_PRESSURE");
    unsetenv("LLAMA_KV_OFFLOAD_DIR");
    unsetenv("LLAMA_KV_OFFLOAD_MIN_BYTES");
    unsetenv("LLAMA_KV_OFFLOAD_BLOCK_TOKENS");
    unsetenv("LLAMA_KV_OFFLOAD_MIN_MB");
    unsetenv("LLAMA_KV_OFFLOAD_MIN_TOKENS");
    unsetenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS");
    unsetenv("LLAMA_QWEN4_KV_QSA_CACHE_MB");
    unsetenv("LLAMA_KV_OFFLOAD_IDLE_COMPACT");
    unsetenv("LLAMA_KV_OFFLOAD_FORCE_MODE");
    unsetenv("LLAMA_KV_OFFLOAD_ALL_ARCH");
    unsetenv("LLAMA_MOE_TEST_MEMAVAIL_KB");
    unsetenv("LLAMA_MOE_TEST_NOW_MS");
    unsetenv("LLAMA_QWEN4_RS");
}

// ---------------------------------------------------------------------------
// Test 1: Active Flash KV Streaming (B1 Dense 3:1 Async Prefetch) in llama_decode
// ---------------------------------------------------------------------------
static void test_active_streaming_b1(const char * label, ggml_type kv_type, bool paged, const std::string & tmp_dir) {
    std::printf("\n=== Test 1 (%s): Active Flash KV Streaming (B1 3:1 Prefetch) ===\n", label);
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "16384", 1); // Force B1 dense 3:1 path

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 101);
    check(model != nullptr, "Test 1 model init ok");

    // Test 1: Check both n_threads=2 and n_threads=1 determinism
    auto cparams = make_qwen4_cparams(512, kv_type, paged, /*page_size=*/64);
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx_off(llama_init_from_model(model.get(), cparams));
    check(ctx_ref && ctx_off, "Test 1 contexts initialized");
    llama_context_set_kv_offload_dir(ctx_off.get(), tmp_dir.c_str());

    // 58-token prompt (in paged mode with page_size=64, 10 continuation tokens will cross page boundary 64!)
    std::vector<llama_token> prompt(58);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) ((i * 19 + 3) % 126 + 1);
    }

    auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    auto loff0 = decode_tokens_and_get_last_logits(ctx_off.get(), model.get(), prompt, 0);
    {
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(lref0, loff0, dmax, drms);
        check(dmax == 0.0f, "Test 1 baseline prefill logits match 0.000e+00");
    }

    const size_t backend_before = sum_memory_breakdown(ctx_off->get_memory());
    const size_t saved = llama_context_kv_flash_offload(ctx_off.get(), /*idle_full_evict=*/false);
    check(saved > 0, "Test 1 active Flash KV streaming activated and saved net RAM");

    const size_t backend_streaming = sum_memory_breakdown(ctx_off->get_memory());
    check(backend_streaming < backend_before, "Test 1 backend KV memory strictly reduced while streaming");

    const auto st_pre = llama_context_get_pressure_stats(ctx_off.get());
    check(st_pre.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING, "Test 1 mode == STREAMING");
    check(st_pre.kv_offloaded_bytes == saved, "Test 1 kv_offloaded_bytes matches saved");

    // Continue decoding 10 tokens while streaming (crosses page boundary in paged mode!)
    llama_pos cur_pos = (llama_pos) prompt.size();
    llama_token next_tok = argmax_token(lref0);
    auto [ref_t1, ref_l1] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 10);
    auto [off_t1, off_l1] = greedy_continue(ctx_off.get(), model.get(), next_tok, cur_pos, 10);

    float dmax1 = 0.0f; double drms1 = 0.0;
    compare_logits(ref_l1, off_l1, dmax1, drms1);
    const auto st_mid = llama_context_get_pressure_stats(ctx_off.get());
    std::printf("  [%s] saved=%.1f KiB | backend %.1f -> %.1f KiB | prefetch_reqs=%llu bytes_read=%llu io_us=%llu stall_us=%llu | max_diff=%.6g\n",
                label, saved / 1024.0, backend_before / 1024.0, backend_streaming / 1024.0,
                (unsigned long long) st_mid.streamer_prefetch_reqs,
                (unsigned long long) st_mid.streamer_bytes_read,
                (unsigned long long) st_mid.streamer_prefetch_io_us,
                (unsigned long long) st_mid.streamer_acquire_stall_us,
                (double) dmax1);
    check(dmax1 == 0.0f, "Test 1 B1 streaming decode logits are 0.000e+00 bit-exact");
    check(off_t1 == ref_t1, "Test 1 B1 streaming decode tokens 100% identical");
    check(st_mid.streamer_prefetch_reqs > 0, "Test 1 B1 streamer_prefetch_reqs > 0");
    check(st_mid.streamer_bytes_read > 0, "Test 1 B1 streamer_bytes_read > 0");

    // Restore back into full RAM and decode 6 more tokens!
    check(llama_context_kv_flash_restore(ctx_off.get()), "Test 1 restore from B1 streaming succeeded");
    const auto st_post = llama_context_get_pressure_stats(ctx_off.get());
    check(st_post.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE, "Test 1 mode == NONE after restore");
    check(st_post.kv_offloaded_bytes == 0, "Test 1 kv_offloaded_bytes == 0 after restore");

    cur_pos += 10;
    next_tok = ref_t1.back();
    auto [ref_t2, ref_l2] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 6);
    auto [off_t2, off_l2] = greedy_continue(ctx_off.get(), model.get(), next_tok, cur_pos, 6);
    float dmax2 = 0.0f; double drms2 = 0.0;
    compare_logits(ref_l2, off_l2, dmax2, drms2);
    check(dmax2 == 0.0f, "Test 1 post-restore decode logits are 0.000e+00 bit-exact");
    check(off_t2 == ref_t2, "Test 1 post-restore tokens 100% identical");
}

// ---------------------------------------------------------------------------
// Test 2: Active Flash KV Streaming (B2 QSA Block-Sparse Top-K Gather) in llama_decode
// ---------------------------------------------------------------------------
static void test_active_streaming_b2_qsa(const std::string & tmp_dir) {
    std::printf("\n=== Test 2: Active Flash KV Streaming (B2 QSA Block-Sparse Top-K Gather) ===\n");
    reset_pressure_env();
    // Lower B2 QSA threshold so 48-token prompt (> dense_limit=19, > 24) exercises real B2 sparse gather!
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "24", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 202);
    check(model != nullptr, "Test 2 model init ok");

    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);
    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx_off(llama_init_from_model(model.get(), cparams));
    check(ctx_ref && ctx_off, "Test 2 contexts initialized");
    llama_context_set_kv_offload_dir(ctx_off.get(), tmp_dir.c_str());

    std::vector<llama_token> prompt(48);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) ((i * 23 + 7) % 126 + 1);
    }

    auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    auto loff0 = decode_tokens_and_get_last_logits(ctx_off.get(), model.get(), prompt, 0);
    {
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(lref0, loff0, dmax, drms);
        check(dmax == 0.0f, "Test 2 baseline prefill logits match");
    }

    const size_t saved = llama_context_kv_flash_offload(ctx_off.get(), /*idle_full_evict=*/false);
    check(saved > 0, "Test 2 B2 streaming activated");

    llama_pos cur_pos = (llama_pos) prompt.size();
    llama_token next_tok = argmax_token(lref0);
    auto [ref_t, ref_l] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 10);
    auto [off_t, off_l] = greedy_continue(ctx_off.get(), model.get(), next_tok, cur_pos, 10);

    float dmax = 0.0f; double drms = 0.0;
    compare_logits(ref_l, off_l, dmax, drms);
    const auto st = llama_context_get_pressure_stats(ctx_off.get());
    std::printf("  [B2 QSA] qsa_gather_calls=%llu qsa_us=%llu bytes_read=%llu | max_diff=%.6g rms=%.6g\n",
                (unsigned long long) st.streamer_qsa_gather_calls,
                (unsigned long long) st.streamer_qsa_gather_us,
                (unsigned long long) st.streamer_bytes_read,
                (double) dmax, drms);
    check(st.streamer_qsa_gather_calls >= 40, "Test 2 B2 qsa_gather_calls exercised all 4 FA layers x 10 steps");
    check(dmax == 0.0f, "Test 2 B2 QSA block-sparse streaming achieves 0.000e+00 bit-exact logits");
    check(off_t == ref_t, "Test 2 B2 QSA tokens 100% identical");

    check(llama_context_kv_flash_restore(ctx_off.get()), "Test 2 restore from B2 streaming succeeded");
}

// ---------------------------------------------------------------------------
// Test 3: Idle/Background Full Offload + Transparent Auto-Restore on llama_decode
// ---------------------------------------------------------------------------
static void test_idle_offload_and_auto_restore(bool compact, const std::string & tmp_dir) {
    std::printf("\n=== Test 3 (compact=%d): Idle Full Offload + Transparent Auto-Restore ===\n", compact ? 1 : 0);
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_IDLE_COMPACT", compact ? "1" : "0", 1);
    setenv("LLAMA_KV_OFFLOAD_MIN_BYTES", "1024", 1);
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "500000", 1); // 488 MB < low_mb=1000
    setenv("LLAMA_MOE_TEST_NOW_MS", "1000", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 303);
    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx_off(llama_init_from_model(model.get(), cparams));
    llama_context_set_kv_offload_dir(ctx_off.get(), tmp_dir.c_str());

    std::vector<llama_token> prompt(48);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) ((i * 11 + 5) % 126 + 1);
    }

    auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    (void) decode_tokens_and_get_last_logits(ctx_off.get(), model.get(), prompt, 0);

    // Mark idle/background and invoke pressure_step
    llama_context_set_pressure_idle(ctx_off.get(), true);
    const int64_t freed = llama_moe_pressure_step(ctx_off.get(), 1000, 2200, 400, 500);
    const auto st = llama_context_get_pressure_stats(ctx_off.get());
    check(freed > 0, "Test 3 idle pressure_step freed memory");
    check(st.pressure_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD, "Test 3 pressure_tier == 2");
    check(st.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT, "Test 3 kv_offload_mode == IDLE_EVICT");
    check(llama_memory_is_evicted(llama_get_memory(ctx_off.get())), "Test 3 memory evicted to 0 bytes");
    check(sum_memory_breakdown(ctx_off->get_memory()) == 0, "Test 3 live memory breakdown == 0 B");

    // Call llama_decode() directly WITHOUT manually calling restore -> must transparently reload!
    llama_pos cur_pos = (llama_pos) prompt.size();
    llama_token next_tok = argmax_token(lref0);
    auto [ref_t, ref_l] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 8);
    auto [off_t, off_l] = greedy_continue(ctx_off.get(), model.get(), next_tok, cur_pos, 8);

    float dmax = 0.0f; double drms = 0.0;
    compare_logits(ref_l, off_l, dmax, drms);
    std::printf("  [idle compact=%d] freed=%.1f KiB | max_diff=%.6g rms=%.6g\n",
                compact ? 1 : 0, freed / 1024.0, (double) dmax, drms);
    if (!compact) {
        check(dmax == 0.0f, "Test 3 lossless idle offload auto-restore achieves 0.000e+00 bit-exact logits");
    } else {
        check(dmax < 1e-2f && drms < 1e-3, "Test 3 compact idle offload auto-restore keeps tight fidelity");
    }
    check(off_t == ref_t, "Test 3 idle offload auto-restore tokens 100% identical");
    check(llama_context_get_pressure_stats(ctx_off.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
          "Test 3 mode returned to NONE after transparent auto-restore");

    // Verify llama_memory_clear() while idle-evicted discards stale snapshot!
    const int64_t freed2 = llama_moe_pressure_step(ctx_off.get(), 1000, 2200, 400, 500);
    check(freed2 > 0 && llama_memory_is_evicted(llama_get_memory(ctx_off.get())), "Test 3 second idle offload ok");
    llama_memory_clear(llama_get_memory(ctx_off.get()), true);
    auto fresh_logits = decode_tokens_and_get_last_logits(ctx_off.get(), model.get(), prompt, 0);
    float dmax_fresh = 0.0f; double drms_fresh = 0.0;
    compare_logits(lref0, fresh_logits, dmax_fresh, drms_fresh);
    check(dmax_fresh == 0.0f, "Test 3 clear() while idle-evicted discarded stale snapshot cleanly");
}

// ---------------------------------------------------------------------------
// Test 4: Strict Tier 1 -> Tier 2 -> Tier 3 Ordering, MoE Protection & Reverse Restore
// ---------------------------------------------------------------------------
static void test_pressure_ladder_order_and_reverse_restore(const std::string & tmp_dir) {
    std::printf("\n=== Test 4: Strict Tier 1 -> Tier 2 -> Tier 3 & Reverse Restore (MoE First, KV Second) ===\n");
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_MIN_BYTES", "1024", 1);
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "16384", 1);

    // Step 0: Enable RS rollback ring (n_rs_seq=4) — exact Qwen4 speculative-decode setup!
    // Paged KV page_size minimum is lcm(n_pad, 256) = 256 cells.
    // Prefill 255 tokens (fits on Page 0 = 256 cells), then verify 4 tokens [255..258] (grows to Page 1 = 512 cells),
    // then rollback 3 rejected tokens via seq_rm(0, 256, -1) -> keeps 256 live cells on Page 0 and leaves Page 1
    // (256 cells) completely free (seq_rm auto-reclaim requires >=2 free pages), so Tier 1 trim() reclaims it!
    setenv("LLAMA_QWEN4_RS", "4", 1);
    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/1024);
    auto model = init_cpu_model(gguf_ctx.get(), 404);
    auto cparams = make_qwen4_cparams(1024, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/256);
    cparams.n_batch = 512;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    cparams.n_rs_seq = 4;

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());
    llama_context_set_pressure_idle(ctx.get(), false); // Active inference mode

    // Attach simulated Tier 3 MoE chunk_paging window (64 slots max, 16 slots/step = 32 MiB/step)
    struct MockMoe {
        int32_t slots_cur   = 64;
        int32_t slots_max   = 64;
        int32_t slots_floor = 16;
        int     shrink_calls = 0;
        int     restore_calls = 0;
        int64_t high_since_ms = 0;
    } mock_moe;

    llama_context::moe_pressure_test_delegate del;
    del.is_shrunk = [&]() { return mock_moe.slots_cur < mock_moe.slots_max; };
    del.slots     = [&]() { return std::make_pair(mock_moe.slots_cur, mock_moe.slots_max); };
    del.step      = [&](int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) -> int64_t {
        const long avail_kb = std::strtol(std::getenv("LLAMA_MOE_TEST_MEMAVAIL_KB"), nullptr, 10);
        const int64_t now_ms = std::strtoll(std::getenv("LLAMA_MOE_TEST_NOW_MS"), nullptr, 10);
        const int64_t avail_mb = avail_kb / 1024;
        if (avail_mb < low_mb) {
            mock_moe.high_since_ms = 0;
            if (mock_moe.slots_cur > mock_moe.slots_floor) {
                mock_moe.slots_cur -= 16;
                ++mock_moe.shrink_calls;
                return 32LL * 1024 * 1024;
            }
            return 0;
        }
        if (avail_mb >= high_mb + need_mb && mock_moe.slots_cur < mock_moe.slots_max) {
            if (mock_moe.high_since_ms == 0) {
                mock_moe.high_since_ms = now_ms;
                return 0;
            }
            if (now_ms - mock_moe.high_since_ms < cooldown_ms) {
                return 0;
            }
            mock_moe.slots_cur = std::min(mock_moe.slots_max, mock_moe.slots_cur + 16);
            mock_moe.high_since_ms = now_ms;
            ++mock_moe.restore_calls;
            return -(32LL * 1024 * 1024);
        }
        return 0;
    };
    ctx->set_moe_pressure_test_delegate(del);

    std::vector<llama_token> p255(255);
    for (size_t i = 0; i < p255.size(); ++i) p255[i] = (llama_token) ((i * 7 + 2) % 126 + 1);
    (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), p255, 0);
    std::vector<llama_token> spec4 = { 11, 22, 33, 44 };
    (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), spec4, 255);
    // Rollback last 3 tokens [256..258] -> keeps 256 live cells on Page 0, leaves Page 1 (256 cells) completely free!
    check(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 256, -1), "Test 4 RS seq_rm [256, -1) ok");

    // --- TIER 1: Small memory deficit (64 KiB < ~360 KiB trimmable page) ---
    // low_mb = 1000 (1024000 KiB), avail = 1023936 KiB -> deficit = 64 KiB!
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "1023936", 1);
    setenv("LLAMA_MOE_TEST_NOW_MS", "1000", 1);
    const int64_t rc_t1 = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    const auto st_t1 = llama_context_get_pressure_stats(ctx.get());
    std::printf("  [Tier 1] rc=%lld tier=%d kv_trim=%llu kv_off=%llu moe_slots=%d/%d\n",
                (long long) rc_t1, st_t1.pressure_tier,
                (unsigned long long) st_t1.kv_trimmed_bytes,
                (unsigned long long) st_t1.kv_offloaded_bytes,
                st_t1.moe_window_slots_cur, st_t1.moe_window_slots_max);
    check(rc_t1 > 0, "Tier 1 reclaimed unused KV page");
    check(st_t1.pressure_tier == LLAMA_PRESSURE_TIER_KV_TRIM, "Tier 1 reported pressure_tier == 1");
    check(st_t1.kv_trimmed_bytes > 0, "Tier 1 kv_trimmed_bytes > 0");
    check(st_t1.kv_offloaded_bytes == 0 && st_t1.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
          "Tier 1 did NOT trigger Tier 2 Flash KV offload");
    check(mock_moe.slots_cur == 64 && mock_moe.shrink_calls == 0,
          "Tier 1 kept MoE expert slots 100% untouched");

    // Re-sync ctx & ctx_ref to clean 48-token history so we can verify bit-exact logits after Tier 2+3+Restore!
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    std::vector<llama_token> p48(p255.begin(), p255.begin() + 48);
    auto lref0 = decode_tokens_and_get_last_logits(ctx.get(), model.get(), p48, 0);
    // Keep ctx_ref matching exact same prompt
    llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
    auto lref0_check = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), p48, 0);
    {
        float dm = 0.0f; double dr = 0.0;
        compare_logits(lref0, lref0_check, dm, dr);
        check(dm == 0.0f, "Test 4 synced 48-token baseline matches");
    }

    // --- TIER 2: Stronger pressure (avail = 800 MB < low_mb = 1000 MB), 0 trimmable pages ---
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "819200", 1); // 800 MB
    setenv("LLAMA_MOE_TEST_NOW_MS", "2000", 1);
    const int64_t rc_t2 = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    const auto st_t2 = llama_context_get_pressure_stats(ctx.get());
    std::printf("  [Tier 2] rc=%lld tier=%d mode=%d kv_off=%llu moe_slots=%d/%d\n",
                (long long) rc_t2, st_t2.pressure_tier, st_t2.kv_offload_mode,
                (unsigned long long) st_t2.kv_offloaded_bytes,
                st_t2.moe_window_slots_cur, st_t2.moe_window_slots_max);
    check(rc_t2 > 0, "Tier 2 freed Flash KV RAM");
    check(st_t2.pressure_tier == LLAMA_PRESSURE_TIER_KV_FLASH_OFFLOAD, "Tier 2 reported pressure_tier == 2");
    check(st_t2.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING, "Tier 2 activated STREAMING mode");
    check(st_t2.kv_offloaded_bytes > 0, "Tier 2 kv_offloaded_bytes > 0");
    check(mock_moe.slots_cur == 64 && mock_moe.shrink_calls == 0,
          "Tier 2 strictly protected MoE expert slots (shrunk KV FIRST!)");

    // Decode 4 tokens while under Tier 2 pressure!
    llama_pos cur_pos = 48;
    llama_token next_tok = argmax_token(lref0);
    auto [ref_a, ref_la] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 4);
    auto [got_a, got_la] = greedy_continue(ctx.get(), model.get(), next_tok, cur_pos, 4);
    {
        float dm = 0.0f; double dr = 0.0;
        compare_logits(ref_la, got_la, dm, dr);
        check(dm == 0.0f, "Tier 2 active decode logits are 0.000e+00 bit-exact");
    }
    cur_pos += 4;
    next_tok = ref_a.back();

    // --- TIER 3: Sustained pressure after Tier 1 + Tier 2 exhausted -> MoE expert slots shrink ---
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "700000", 1); // 683 MB < 1000 MB
    setenv("LLAMA_MOE_TEST_NOW_MS", "3000", 1);
    const int64_t rc_t3a = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    const auto st_t3a = llama_context_get_pressure_stats(ctx.get());
    std::printf("  [Tier 3a] rc=%lld tier=%d moe_slots=%d/%d kv_off=%llu\n",
                (long long) rc_t3a, st_t3a.pressure_tier,
                st_t3a.moe_window_slots_cur, st_t3a.moe_window_slots_max,
                (unsigned long long) st_t3a.kv_offloaded_bytes);
    check(rc_t3a == 32LL * 1024 * 1024, "Tier 3a shrunk MoE slots by 32 MiB");
    check(st_t3a.pressure_tier == LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK, "Tier 3a reported pressure_tier == 3");
    check(mock_moe.slots_cur == 48, "Tier 3a MoE slots dropped 64 -> 48");

    // Shrink one more MoE step (48 -> 32)
    setenv("LLAMA_MOE_TEST_NOW_MS", "4000", 1);
    const int64_t rc_t3b = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    check(rc_t3b == 32LL * 1024 * 1024 && mock_moe.slots_cur == 32, "Tier 3b MoE slots dropped 48 -> 32");

    // --- RESTORE: Pressure lifts (avail = 4000 MB >= high_mb + need_mb = 2600 MB) ---
    // Must restore MoE slots FIRST (32 -> 48 -> 64), NEVER restoring Flash KV until MoE == 64!
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "4096000", 1); // 4000 MB
    setenv("LLAMA_MOE_TEST_NOW_MS", "5000", 1);
    // First high call arms MoE cooldown -> returns 0, and Flash KV MUST NOT jump ahead!
    const int64_t rc_r0 = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    check(rc_r0 == 0, "Restore arming step returns 0 during MoE cooldown");
    check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Restore did NOT let Flash KV jump ahead of MoE during MoE cooldown");

    // After cooldown: MoE restores 32 -> 48 FIRST, KV still offloaded!
    setenv("LLAMA_MOE_TEST_NOW_MS", "5600", 1);
    const int64_t rc_r1 = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    check(rc_r1 == -(32LL * 1024 * 1024) && mock_moe.slots_cur == 48, "Restore R1 grew MoE 32 -> 48 FIRST");
    check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Restore R1 kept KV on Flash while MoE still < max");

    // Next cooldown: MoE restores 48 -> 64 (full!), KV still on Flash for this step!
    setenv("LLAMA_MOE_TEST_NOW_MS", "6200", 1);
    const int64_t rc_r2 = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    check(rc_r2 == -(32LL * 1024 * 1024) && mock_moe.slots_cur == 64, "Restore R2 grew MoE 48 -> 64 (FULL!)");
    check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Restore R2 completed MoE before touching KV");

    // Next high call: MoE is full -> arms KV restore cooldown (returns 0)
    setenv("LLAMA_MOE_TEST_NOW_MS", "6300", 1);
    const int64_t rc_r3_arm = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    check(rc_r3_arm == 0, "Restore R3 arms KV restore cooldown");

    // After KV restore cooldown: Flash KV restores back to RAM!
    setenv("LLAMA_MOE_TEST_NOW_MS", "6900", 1);
    const int64_t rc_r3 = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    const auto st_done = llama_context_get_pressure_stats(ctx.get());
    std::printf("  [Restore done] rc=%lld tier=%d mode=%d kv_off=%llu moe_slots=%d/%d\n",
                (long long) rc_r3, st_done.pressure_tier, st_done.kv_offload_mode,
                (unsigned long long) st_done.kv_offloaded_bytes,
                st_done.moe_window_slots_cur, st_done.moe_window_slots_max);
    check(rc_r3 < 0, "Restore R3 migrated Flash KV back to RAM");
    check(st_done.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE && st_done.kv_offloaded_bytes == 0,
          "Restore R3 cleared KV offload state");
    check(st_done.pressure_tier == LLAMA_PRESSURE_TIER_NONE, "Restore R3 returned pressure_tier == 0");

    // Decode 6 more tokens after complete Tier 1->2->3->Restore cycle and verify 0.000e+00 logits!
    auto [ref_b, ref_lb] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 6);
    auto [got_b, got_lb] = greedy_continue(ctx.get(), model.get(), next_tok, cur_pos, 6);
    float dmax_end = 0.0f; double drms_end = 0.0;
    compare_logits(ref_lb, got_lb, dmax_end, drms_end);
    check(dmax_end == 0.0f, "Test 4 post-full-cycle logits are 0.000e+00 bit-exact");
    check(got_b == ref_b, "Test 4 post-full-cycle tokens 100% identical");
}

// ---------------------------------------------------------------------------
// Test 5: Flash I/O Failure Graceful Fallback to Tier 3 (Zero Crash / Zero Corruption)
// ---------------------------------------------------------------------------
static void test_flash_io_failure_fallback() {
    std::printf("\n=== Test 5: Flash I/O Failure Graceful Fallback to Tier 3 ===\n");
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_MIN_BYTES", "1024", 1);
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "500000", 1);
    setenv("LLAMA_MOE_TEST_NOW_MS", "1000", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 505);
    auto cparams = make_qwen4_cparams(512, GGML_TYPE_F16, /*paged=*/false);

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));

    // Point offload dir to a guaranteed nonexistent / unwritable path!
    llama_context_set_kv_offload_dir(ctx.get(), "/nonexistent_kv_offload_dir_xyz_999/no_such_subdir");

    int32_t moe_slots_cur = 64;
    llama_context::moe_pressure_test_delegate del;
    del.is_shrunk = [&]() { return moe_slots_cur < 64; };
    del.slots     = [&]() { return std::make_pair(moe_slots_cur, 64); };
    del.step      = [&](int32_t, int32_t, int32_t, int32_t) -> int64_t {
        if (moe_slots_cur > 16) {
            moe_slots_cur -= 16;
            return 32LL * 1024 * 1024;
        }
        return 0;
    };
    ctx->set_moe_pressure_test_delegate(del);

    std::vector<llama_token> prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 13 + 4) % 126 + 1);
    auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), prompt, 0);

    // Try active streaming failure -> must fall straight through to Tier 3 without crashing!
    llama_context_set_pressure_idle(ctx.get(), false);
    const int64_t rc_act = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    const auto st_act = llama_context_get_pressure_stats(ctx.get());
    check(rc_act == 32LL * 1024 * 1024 && moe_slots_cur == 48, "Test 5 active I/O failure fell back to Tier 3");
    check(st_act.pressure_tier == LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK, "Test 5 active fallback reported tier == 3");
    check(st_act.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE && !llama_memory_is_evicted(llama_get_memory(ctx.get())),
          "Test 5 active I/O failure left KV intact in RAM");

    // Try idle full-evict failure -> must ALSO fall straight through to Tier 3 without corrupting KV!
    llama_context_set_pressure_idle(ctx.get(), true);
    const int64_t rc_idle = llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 500);
    check(rc_idle == 32LL * 1024 * 1024 && moe_slots_cur == 32, "Test 5 idle I/O failure fell back to Tier 3");
    check(!llama_memory_is_evicted(llama_get_memory(ctx.get())), "Test 5 idle I/O failure left KV intact in RAM");

    // Verify conversation KV is 100% uncorrupted!
    llama_token next_tok = argmax_token(lref0);
    auto [ref_t, ref_l] = greedy_continue(ctx_ref.get(), model.get(), next_tok, (llama_pos) prompt.size(), 6);
    auto [got_t, got_l] = greedy_continue(ctx.get(), model.get(), next_tok, (llama_pos) prompt.size(), 6);
    float dmax = 0.0f; double drms = 0.0;
    compare_logits(ref_l, got_l, dmax, drms);
    check(dmax == 0.0f && got_t == ref_t, "Test 5 KV preserved 0.000e+00 bit-exact after Flash I/O failures");
}

// ---------------------------------------------------------------------------
// Test 6: Repeated Pressure Oscillation Stress (10 Cycles, Zero File/Mem Leaks)
// ---------------------------------------------------------------------------
static void test_repeated_pressure_oscillation(const std::string & tmp_dir) {
    std::printf("\n=== Test 6: Repeated Pressure Oscillation (10 Cycles) ===\n");
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_IDLE_COMPACT", "0", 1);
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "36", 1); // Exercises B1 early and B2 once > 36 tokens!

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 606);
    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);

    {
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

        std::vector<llama_token> prompt(32);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 17 + 1) % 126 + 1);
        auto lref = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
        auto lgot = decode_tokens_and_get_last_logits(ctx.get(), model.get(), prompt, 0);
        llama_pos cur_pos = (llama_pos) prompt.size();
        llama_token next_tok = argmax_token(lref);

        for (int cycle = 0; cycle < 10; ++cycle) {
            const bool idle_mode = (cycle % 2 == 1);
            const size_t freed = llama_context_kv_flash_offload(ctx.get(), idle_mode);
            check(freed > 0, "Test 6 oscillation offload succeeded");

            // Decode 2 tokens during offloaded state (streaming runs on flash; idle auto-restores!)
            auto [rt, rl] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 2);
            auto [gt, gl] = greedy_continue(ctx.get(), model.get(), next_tok, cur_pos, 2);
            float dm = 0.0f; double dr = 0.0;
            compare_logits(rl, gl, dm, dr);
            check(dm == 0.0f && gt == rt, "Test 6 oscillation cycle logits 0.000e+00 bit-exact");

            if (!idle_mode) {
                check(llama_context_kv_flash_restore(ctx.get()), "Test 6 oscillation streaming restore ok");
            }
            cur_pos += 2;
            next_tok = rt.back();
        }
    }

    // After contexts are destroyed, verify ZERO leaked backing files in tmp_dir!
    const size_t leftover = count_files_in_dir(tmp_dir);
    std::printf("  [Oscillation] 10 cycles complete, leftover temp files = %zu\n", leftover);
    check(leftover == 0, "Test 6 zero leaked temp files after 10 oscillation cycles");
}

// Fail during or just after real hybrid apply, before any graph can write
// new KV or recurrent state. Exercise decode's own error path.
struct llama_context_test_access {
    // Enter just the admission or pressure branch in controlled CPU tests.
    // No DSP frame or real Ready pager is attached by this helper.
    static void set_window_memory_for_test(llama_memory_hybrid_idx & mem, bool enabled) {
        mem.unified_window = enabled;
    }

    static void set_window_for_test(llama_context * ctx, bool enabled) {
        ctx->runtime_cfg.unified_window_mib = enabled ? 64 : 0;
        if (auto * mem = dynamic_cast<llama_memory_hybrid_idx *>(ctx->get_memory())) {
            set_window_memory_for_test(*mem, enabled);
        }
    }

    struct reject_after_apply final : llama_memory_hybrid_idx_context {
        using llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context;

        bool applied = false;
        bool throw_after_apply = false;
        uint32_t attn_pages = 0;
        uint32_t idx_pages  = 0;
        bool apply() override {
            applied = llama_memory_hybrid_idx_context::apply();
            attn_pages = get_attn()->get_kv()->get_n_pages_alloc();
            idx_pages  = get_idx()->get_kv()->get_n_pages_alloc();
            if (throw_after_apply) throw std::bad_alloc{};
            return false;
        }
    };

    static std::pair<uint32_t, uint32_t> reject_before_submit(llama_context * ctx, const llama_batch & batch,
                                                             bool fail_idx_growth = false, bool throw_after_apply = false) {
        ctx->synchronize();
        const auto before = llama_perf_context(ctx);
        llama_context::decode_batch_info info{};
        llama_memory_context_ptr prepared;
        if (ctx->decode_prepare_input(batch, {}, info) != 0 ||
            ctx->decode_prepare_memory(batch, info.n_tokens_all, prepared) != 0) {
            throw std::runtime_error("could not prepare rejection test batch");
        }
        auto & step = dynamic_cast<llama_memory_hybrid_idx_context &>(*prepared);
        auto & mem = dynamic_cast<llama_memory_hybrid_idx &>(*ctx->get_memory());
        llama_kv_cache::slot_info_vec_t attn, idx;
        std::vector<llama_ubatch> ubatches;
        do {
            attn.push_back(step.get_attn()->get_current_sinfo());
            idx.push_back(step.get_idx()->get_current_sinfo());
            ubatches.push_back(step.get_ubatch());
        } while (step.next());
        if (fail_idx_growth) {
            // Only the lookahead is out of range. The first ubatch's real slots
            // remain valid for apply and rollback. No allocator failure needed.
            if (idx.size() < 2) throw std::runtime_error("expected a second ubatch for IDX lookahead");
            idx.back().idxs.at(0).back() = mem.get_mem_idx()->get_size();
        }
        reject_after_apply rejected(&mem, std::move(attn), std::move(idx), std::move(ubatches));
        rejected.throw_after_apply = throw_after_apply;
        set_window_for_test(ctx, true);
        int rc = 0;
        try {
            rc = ctx->decode_run_ubatches(&rejected, info, nullptr, nullptr);
        } catch (const std::bad_alloc &) {
            check(false, "Test 7 pre-submit allocation failure must not escape");
        }
        set_window_for_test(ctx, false);
        ctx->synchronize();
        const auto after = llama_perf_context(ctx);
        check(after.n_eval == before.n_eval && after.n_p_eval == before.n_p_eval,
              "Test 7 rejected tokens are not evaluated tokens");
        if (throw_after_apply) {
            check(rejected.applied && rc == -2, "Test 7 allocation failure preserves the allocation error");
        } else if (fail_idx_growth) {
            check(!rejected.applied && rc == -3, "Test 7 IDX capacity failure rejects hybrid apply");
        } else {
            check(rejected.applied && rc == -3, "Test 7 rejected after a successful hybrid apply");
        }
        return {rejected.attn_pages, rejected.idx_pages};
    }
};

static void test_presubmit_rejection(llama_model * model, const llama_context_params & params,
                                    const std::vector<llama_token> & prompt, const std::string & tmp_dir) {
    for (int rows : {1, 16}) {
        for (bool partial : {false, true}) {
            llama_context_ptr ref(llama_init_from_model(model, params));
            llama_context_ptr ctx(llama_init_from_model(model, params));
            llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());
            llama_pos pos = (llama_pos) prompt.size();
            for (auto * c : {ref.get(), ctx.get()}) {
                decode_tokens_and_get_last_logits(c, model, prompt, 0);
            }
            check(llama_context_kv_flash_offload(ctx.get(), false) > 0, "Test 7 rejection under streaming");
            if (partial) {
                for (auto * c : {ref.get(), ctx.get()}) {
                    decode_tokens_and_get_last_logits(c, model, {11, 22, 33, 44}, pos);
                    check(llama_memory_seq_rm(llama_get_memory(c), 0, pos + 2, -1), "Test 7 select earlier snapshot");
                }
                pos += 2;
            }
            auto & mem = dynamic_cast<llama_memory_hybrid_idx &>(*ctx->get_memory());
            const auto old_rs = mem.get_mem_recr()->rs_idx.at(0);
            llama_batch batch = llama_batch_init(rows, 0, 1);
            for (int i = 0; i < rows; ++i) {
                common_batch_add(batch, 55 + i, pos + i, {0}, i + 1 == rows);
            }
            llama_context_test_access::reject_before_submit(ctx.get(), batch, false, rows == 16 && partial);
            const auto attn = mem.get_mem_attn()->seq_pos_max(0);
            const auto idx  = mem.get_mem_idx()->seq_pos_max(0);
            const auto recr = mem.get_mem_recr()->seq_pos_max(0);
            check(attn == pos - 1 && idx == pos - 1 && recr == pos - 1, "Test 7 rejected rows leave all three positions intact");
            check(mem.get_mem_recr()->rs_idx.at(0) == old_rs, "Test 7 rejected rows preserve the selected snapshot");
            check(mem.get_qsa_identity_prefix_cells(0) <= (uint32_t) pos, "Test 7 QSA prefix excludes rejected rows");

            const int retry = llama_decode(ctx.get(), batch);
            const int control = llama_decode(ref.get(), batch);
            llama_batch_free(batch);
            std::printf("  [Pre-submit] rows=%d partial=%d expected=%d attn=%d idx=%d recr=%d retry=%d\n",
                        rows, (int) partial, pos - 1, attn, idx, recr, retry);
            check(control == 0 && retry == 0, "Test 7 retry at original position succeeds");
            if (control == 0 && retry == 0) {
                const size_t bytes = llama_vocab_n_tokens(llama_model_get_vocab(model)) * sizeof(float);
                check(std::memcmp(llama_get_logits_ith(ctx.get(), -1), llama_get_logits_ith(ref.get(), -1), bytes) == 0,
                      "Test 7 retry logits are bit-exact against an uninterrupted decode");
            }
        }
    }
}

static void test_presubmit_page_growth(llama_model * model, const llama_context_params & params,
                                       const std::vector<llama_token> & prompt) {
    const char * pin = std::getenv("LLAMA_Q4_PIN_KV_WIDTH");
    const bool had_pin = pin != nullptr;
    const std::string old_pin = pin ? pin : "";
    setenv("LLAMA_Q4_PIN_KV_WIDTH", "1", 1);
    for (bool fail_idx : {false, true}) {
        llama_context_ptr ref(llama_init_from_model(model, params));
        llama_context_ptr ctx(llama_init_from_model(model, params));
        const llama_pos pos = (llama_pos) prompt.size();
        for (auto * c : {ref.get(), ctx.get()}) {
            decode_tokens_and_get_last_logits(c, model, prompt, 0);
        }
        auto & mem = dynamic_cast<llama_memory_hybrid_idx &>(*ctx->get_memory());
        auto * attn = mem.get_mem_attn();
        auto * idx  = mem.get_mem_idx();
        for (auto * kv : {attn, idx}) {
            check(kv->get_page_size() == 256 && kv->get_n_pages_max() == 2 && kv->get_n_pages_alloc() == 1,
                  "Test 7 paged RAM starts with one of two 256-cell pages");
        }
        const auto old_prefix = mem.get_qsa_identity_prefix_cells(0);
        const auto old_bytes = attn->unified_bytes() + idx->unified_bytes();
        // With 32 committed tokens, the first 64-row ubatch only reaches
        // position 95. The last row of the lookahead requires page two.
        const int rows = (int) attn->get_page_size() + 1 - pos;
        llama_batch wide = llama_batch_init(rows, 0, 1);
        for (int i = 0; i < rows; ++i) {
            common_batch_add(wide, 55, pos + i, {0}, i + 1 == rows);
        }
        const auto [attn_pages, idx_pages] = llama_context_test_access::reject_before_submit(ctx.get(), wide, fail_idx);
        llama_batch_free(wide);
        std::printf("  [Pre-submit growth] fail_idx=%d pages=%u/%u -> %u/%u\n",
                    (int) fail_idx, attn_pages, idx_pages, attn->get_n_pages_alloc(), idx->get_n_pages_alloc());
        check(attn_pages == 2 && idx_pages == (fail_idx ? 1u : 2u), "Test 7 reached the intended KV growth boundary");
        check(attn->get_n_pages_alloc() == 1 && idx->get_n_pages_alloc() == 1 &&
              attn->unified_bytes() + idx->unified_bytes() == old_bytes, "Test 7 rejection releases extra KV backing");
        check(attn->seq_pos_max(0) == pos - 1 && idx->seq_pos_max(0) == pos - 1 &&
              mem.get_mem_recr()->seq_pos_max(0) == pos - 1 && mem.get_qsa_identity_prefix_cells(0) == old_prefix,
              "Test 7 paged rejection preserves the committed prefix");
        // A pinned-width graph asserts on inconsistent capacities. Report the
        // above failure without aborting the rest of the suite on a regression.
        const bool aligned = attn->get_alloc_size() == idx->get_alloc_size();
        check(aligned, "Test 7 pinned attention and indexer capacities match before retry");
        if (!aligned) continue;
        const auto retry = decode_tokens_and_get_last_logits(ctx.get(), model, {55}, pos);
        const auto control = decode_tokens_and_get_last_logits(ref.get(), model, {55}, pos);
        check(std::memcmp(retry.data(), control.data(), control.size() * sizeof(float)) == 0,
              "Test 7 short retry after rejected growth is bit-exact");

        // A backend can retain one extra page if a shrink fails. Reproduce each
        // layout without forcing a real allocation failure. Both full graph
        // reservation and a pinned decode must expose only the common padding.
        auto * larger = fail_idx ? attn : idx;
        auto * smaller = fail_idx ? idx : attn;
        check(larger->reserve(257) && larger->get_alloc_size() == 512 && smaller->get_alloc_size() == 256,
              "Test 7 created unequal capacities");
        {
            auto ordinary = mem.init_full();
            const auto & graph = dynamic_cast<const llama_memory_hybrid_idx_context &>(*ordinary);
            check(graph.get_attn()->get_n_kv() == attn->get_alloc_size() &&
                  graph.get_idx()->get_n_kv() == idx->get_alloc_size(),
                  "Test 7 disabled window preserves independent backed widths");
        }
        llama_context_test_access::set_window_memory_for_test(mem, true);
        {
            auto full = mem.init_full();
            const auto & graph = dynamic_cast<const llama_memory_hybrid_idx_context &>(*full);
            const auto n_attn = graph.get_attn()->get_n_kv();
            const auto n_idx  = graph.get_idx()->get_n_kv();
            check(n_attn == 256 && n_idx == 256, "Test 7 reservation uses the common backed width");
            if (n_attn != n_idx) continue;
        }
        const auto next = decode_tokens_and_get_last_logits(ctx.get(), model, {56}, pos + 1);
        const auto expected = decode_tokens_and_get_last_logits(ref.get(), model, {56}, pos + 1);
        check(std::memcmp(next.data(), expected.data(), expected.size() * sizeof(float)) == 0,
              "Test 7 decode with unequal spare capacity is bit-exact");
    }
    if (had_pin) setenv("LLAMA_Q4_PIN_KV_WIDTH", old_pin.c_str(), 1);
    else unsetenv("LLAMA_Q4_PIN_KV_WIDTH");
}

// ---------------------------------------------------------------------------
// Test 7: Active Streaming (B1+B2) Speculative Multi-Row Verify (n_tokens=2..6)
//         + Partial Rejection seq_rm Rollback + K-Shift Guard (0.000e+00)
// ---------------------------------------------------------------------------
static void test_streaming_speculative_verify_rollback(const std::string & tmp_dir) {
    std::printf("\n=== Test 7: Active Streaming Speculative Multi-Row Verify + Rollback ===\n");
    reset_pressure_env();
    setenv("LLAMA_QWEN4_RS", "6", 1);
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "28", 1); // B2 on 1-tok decode (>28), B1 on multi-row verify

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 707);
    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

    // Prefill 32 tokens (> QSA threshold 28)
    std::vector<llama_token> prompt(32);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 7 + 5) % 126 + 1);
    auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    auto lgot0 = decode_tokens_and_get_last_logits(ctx.get(), model.get(), prompt, 0);
    float dmax = 0.0f; double drms = 0.0;
    compare_logits(lref0, lgot0, dmax, drms);
    check(dmax == 0.0f, "Test 7 prefill logits identical");

    // Enable active streaming
    const size_t saved = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/false);
    check(saved > 0, "Test 7 active streaming enabled");
    check(!llama_memory_can_shift(llama_get_memory(ctx.get())), "Test 7 get_can_shift() == false during active streaming");

    llama_pos cur_pos = (llama_pos) prompt.size();

    // Round A: verify 4 speculative tokens (n_tokens=4 -> B1), reject last 2 via seq_rm, then 2 B2 decodes
    std::vector<llama_token> draft4 = { 11, 22, 33, 44 };
    auto lref_v4 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), draft4, cur_pos);
    auto lgot_v4 = decode_tokens_and_get_last_logits(ctx.get(), model.get(), draft4, cur_pos);
    compare_logits(lref_v4, lgot_v4, dmax, drms);
    check(dmax == 0.0f, "Test 7 verify(n_tokens=4) logits 0.000e+00");

    check(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, cur_pos + 2, -1), "Test 7 ref rollback 2 ok");
    check(llama_memory_seq_rm(llama_get_memory(ctx.get()),     0, cur_pos + 2, -1), "Test 7 streaming rollback 2 ok");
    cur_pos += 2;

    auto [rt_a, rl_a] = greedy_continue(ctx_ref.get(), model.get(), (llama_token) 55, cur_pos, 2);
    auto [gt_a, gl_a] = greedy_continue(ctx.get(),     model.get(), (llama_token) 55, cur_pos, 2);
    compare_logits(rl_a, gl_a, dmax, drms);
    check(dmax == 0.0f && gt_a == rt_a, "Test 7 post-rollback B2 decode (round A) 0.000e+00");
    cur_pos += 2;

    // Round B: verify 6 speculative tokens (n_tokens=6 -> B1), reject last 4, verify 2 (n_tokens=2), then 3 B2 decodes
    std::vector<llama_token> draft6 = { 12, 23, 34, 45, 56, 67 };
    auto lref_v6 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), draft6, cur_pos);
    auto lgot_v6 = decode_tokens_and_get_last_logits(ctx.get(), model.get(), draft6, cur_pos);
    compare_logits(lref_v6, lgot_v6, dmax, drms);
    check(dmax == 0.0f, "Test 7 verify(n_tokens=6) logits 0.000e+00");

    check(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, cur_pos + 2, -1), "Test 7 ref rollback 4 ok");
    check(llama_memory_seq_rm(llama_get_memory(ctx.get()),     0, cur_pos + 2, -1), "Test 7 streaming rollback 4 ok");
    cur_pos += 2;

    std::vector<llama_token> draft2 = { 78, 89 };
    auto lref_v2 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), draft2, cur_pos);
    auto lgot_v2 = decode_tokens_and_get_last_logits(ctx.get(), model.get(), draft2, cur_pos);
    compare_logits(lref_v2, lgot_v2, dmax, drms);
    check(dmax == 0.0f, "Test 7 verify(n_tokens=2) logits 0.000e+00");
    cur_pos += 2;

    auto [rt_b, rl_b] = greedy_continue(ctx_ref.get(), model.get(), argmax_token(lref_v2), cur_pos, 3);
    auto [gt_b, gl_b] = greedy_continue(ctx.get(),     model.get(), argmax_token(lgot_v2), cur_pos, 3);
    compare_logits(rl_b, gl_b, dmax, drms);
    check(dmax == 0.0f && gt_b == rt_b, "Test 7 post-rollback B2 decode (round B) 0.000e+00");

    const auto st = llama_context_get_pressure_stats(ctx.get());
    std::printf("  [SpecVerify] B1 prefetch_reqs=%llu B2 qsa_gather_calls=%llu max_diff=%.3e\n",
            (unsigned long long) st.streamer_prefetch_reqs,
            (unsigned long long) st.streamer_qsa_gather_calls, dmax);
    check(st.streamer_prefetch_reqs == 0,
          "Test 7 multi-row verify above QSA threshold uses B2 sparse gather instead of dense B1 sweeps");
    check(st.streamer_qsa_gather_calls >= 40,
          "Test 7 exercised B2 QSA path across multi-row speculative verify + post-rollback 1-tok decode");

    check(llama_context_kv_flash_restore(ctx.get()), "Test 7 restore back to RAM ok");
    test_presubmit_rejection(model.get(), cparams, prompt, tmp_dir);
    test_presubmit_page_growth(model.get(), cparams, prompt);
}

// ---------------------------------------------------------------------------
// Test 8: IDLE_EVICT seq_rm(0, -1, -1) Snapshot Invalidation & Partial seq_rm == false (P0-1)
// ---------------------------------------------------------------------------
static void test_idle_evict_seq_rm_invalidation(const std::string & tmp_dir) {
    std::printf("\n=== Test 8: IDLE_EVICT seq_rm(0,-1,-1) Invalidation & Partial Rejection ===\n");
    reset_pressure_env();
    setenv("LLAMA_QWEN4_RS", "4", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 808);
    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);

    {
        llama_context_ptr ctx_fresh(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

        // Populate conversation A
        std::vector<llama_token> prompt_a(32);
        for (size_t i = 0; i < prompt_a.size(); ++i) prompt_a[i] = (llama_token) ((i * 5 + 3) % 126 + 1);
        (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), prompt_a, 0);

        // Idle full-evict conversation A to Flash
        const size_t freed = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/true);
        check(freed > 0, "Test 8 IDLE_EVICT freed RAM");
        check(llama_memory_is_evicted(llama_get_memory(ctx.get())), "Test 8 memory is evicted");

        // Partial truncation while evicted MUST return false (never silently resurrect stale tail)
        const bool part_ok = llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 29, -1);
        check(!part_ok, "Test 8 partial seq_rm(0, k, -1) while IDLE_EVICT returns false");
        check(llama_memory_is_evicted(llama_get_memory(ctx.get())), "Test 8 remains evicted after rejected partial seq_rm");

        // Full sequence clear (Android New Chat: seq_rm(0, -1, -1)) MUST succeed and invalidate snapshot!
        const bool clear_ok = llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
        check(clear_ok, "Test 8 seq_rm(0, -1, -1) while IDLE_EVICT returns true");

        // Start brand-new conversation B at pos 0; compare against a completely fresh context!
        std::vector<llama_token> prompt_b(16);
        for (size_t i = 0; i < prompt_b.size(); ++i) prompt_b[i] = (llama_token) ((i * 19 + 7) % 126 + 1);
        auto l_fresh = decode_tokens_and_get_last_logits(ctx_fresh.get(), model.get(), prompt_b, 0);
        auto l_got   = decode_tokens_and_get_last_logits(ctx.get(),       model.get(), prompt_b, 0);

        float dmax = 0.0f; double drms = 0.0;
        compare_logits(l_fresh, l_got, dmax, drms);
        std::printf("  [IdleSeqRm] New Chat logits vs fresh ctx: max_diff=%.3e\n", dmax);
        check(dmax == 0.0f, "Test 8 New Chat after IDLE_EVICT seq_rm(0,-1,-1) has 0.000e+00 ghost state");

        const auto st = llama_context_get_pressure_stats(ctx.get());
        check(st.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE && st.kv_offloaded_bytes == 0,
              "Test 8 stale IDLE_EVICT metadata cleared on New Chat");
    }

    check(count_files_in_dir(tmp_dir) == 0, "Test 8 zero leaked snapshot files after New Chat invalidation");
}

// ---------------------------------------------------------------------------
// Test 9: Interior seq_rm Hole Reuse Under Active Streaming Decode (0.000e+00)
// ---------------------------------------------------------------------------
static gguf_context_ptr build_llama_gguf(uint32_t n_layer = 4, uint32_t n_ctx = 256) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, ret.get());

    const uint32_t n_vocab = 128;
    const uint32_t n_embd  = 128;
    const uint32_t n_head  = 4;
    const uint32_t n_head_kv = 2;
    const uint32_t n_ff    = 256;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");
    return ret;
}

enum class streamed_edit { reuse, rollback, keep };

static void test_streaming_interior_hole_reuse(const std::string & tmp_dir, streamed_edit edit) {
    const bool rollback = edit == streamed_edit::rollback;
    const bool keep     = edit == streamed_edit::keep;
    std::printf("\n=== Test 9: Interior seq_rm Hole Reuse Under Active Streaming ===\n");
    reset_pressure_env();

    auto gguf_ctx = build_llama_gguf(/*n_layer=*/6, /*n_ctx=*/256);
    auto model = init_cpu_model(gguf_ctx.get(), 909);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    if (keep) {
        cparams.n_seq_max = 2;
        cparams.kv_unified = true;
    }
    cparams.n_batch = 128;
    cparams.n_ubatch = 64;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    if (rollback) {
        setenv("LLAMA_KV_OFFLOAD_BLOCK_TOKENS", "8", 1);
    }
    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (rollback) {
        unsetenv("LLAMA_KV_OFFLOAD_BLOCK_TOKENS");
    }
    check(ctx_ref && ctx, "Test 9 reference and streaming contexts initialized");
    if (!ctx_ref || !ctx) {
        return;
    }
    llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

    const int n_prompt = keep ? 47 : (rollback ? 43 : 40);
    std::vector<llama_token> prompt(n_prompt);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 11 + 2) % 126 + 1);
    auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    auto lgot0 = decode_tokens_and_get_last_logits(ctx.get(), model.get(), prompt, 0);
    float dmax = 0.0f; double drms = 0.0;
    compare_logits(lref0, lgot0, dmax, drms);
    check(dmax == 0.0f, "Test 9 prefill logits match");

    // P0-3: standard 1D-RoPE attention model supports K-shift before streaming, must refuse it during streaming,
    // and re-enable it after restoring back to RAM!
    check(llama_memory_can_shift(llama_get_memory(ctx.get())), "Test 9 get_can_shift() == true before streaming");

    // Activate streaming (6 layers -> 1 backend + 2 host slots saves net RAM)
    const size_t saved = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/false);
    check(saved > 0, "Test 9 active streaming enabled on 6-layer attention model");
    check(!llama_memory_can_shift(llama_get_memory(ctx.get())), "Test 9 P0-3 get_can_shift() == false during active streaming");

    if (keep) {
        // Dropping seq 0 frees [0,16) and [43,47) around the rows shared with seq 1.
        // Both ranges are in the same dirty block as the retained rows.
        for (auto * mem : {llama_get_memory(ctx_ref.get()), llama_get_memory(ctx.get())}) {
            llama_memory_seq_cp(mem, 0, 1, 16, 43);
            llama_memory_seq_keep(mem, 1);
            check(llama_memory_seq_pos_min(mem, 1) == 16 && llama_memory_seq_pos_max(mem, 1) == 42,
                  "Test 9 seq_keep preserved the shared interval");
        }
        auto read_kept = [](llama_context * c) {
            std::vector<uint8_t> bytes(llama_state_seq_get_size(c, 1));
            check(!bytes.empty() && llama_state_seq_get_data(c, bytes.data(), bytes.size(), 1) == bytes.size(),
                  "Test 9 serialized retained KV");
            return bytes;
        };
        const auto expected = read_kept(ctx_ref.get());
        check(read_kept(ctx.get()) == expected, "Test 9 seq_keep retained live KV in the dirty block");
        check(llama_context_kv_flash_restore(ctx.get()), "Test 9 restore after seq_keep");
        check(read_kept(ctx.get()) == expected, "Test 9 retained KV matches after restore");
        return;
    }

    // Create an interior hole in both the reference and streaming contexts.
    check(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, 8, 16), "Test 9 ref interior seq_rm [8,16) ok");
    check(llama_memory_seq_rm(llama_get_memory(ctx.get()),     0, 8, 16), "Test 9 streaming interior seq_rm [8,16) ok");

    // Eight tokens reuse cells [8,16), then four extend the original prefix.
    auto [ref_toks, ref_logits] = greedy_continue(ctx_ref.get(), model.get(), argmax_token(lref0), n_prompt, 12);
    auto [got_toks, got_logits] = greedy_continue(ctx.get(),     model.get(), argmax_token(lgot0), n_prompt, 12);
    compare_logits(ref_logits, got_logits, dmax, drms);
    std::printf("  [HoleReuse] 12 decode steps (8 hole-reused + 4 extended): max_diff=%.3e\n", dmax);
    check(dmax == 0.0f && got_toks == ref_toks, "Test 9 interior hole reuse streaming logits 0.000e+00");

    int next_pos = n_prompt + 12;
    if (rollback) {
        // Positions [43,55) now occupy disjoint cells [8,16) and [43,47).
        // The dirty block at [40,48) still contains live KV rows [40,43).
        check(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, n_prompt, -1), "Test 9 ref rollback");
        check(llama_memory_seq_rm(llama_get_memory(ctx.get()),     0, n_prompt, -1), "Test 9 streaming rollback");
        auto ref = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), {37}, n_prompt);
        auto got = decode_tokens_and_get_last_logits(ctx.get(),     model.get(), {37}, n_prompt);
        compare_logits(ref, got, dmax, drms);
        std::printf("  [HoleReuseRollback] streaming max_diff=%.9e rms=%.9e\n", dmax, drms);
        check(dmax == 0.0f, "Test 9 streaming rollback preserved live cells");
        next_pos = n_prompt + 1;
    }

    // Restore back to RAM and decode 4 more tokens to verify writeback persistence on hole cells
    check(llama_context_kv_flash_restore(ctx.get()), "Test 9 restore back to RAM ok");
    check(llama_memory_can_shift(llama_get_memory(ctx.get())), "Test 9 P0-3 get_can_shift() == true after restore");
    auto [ref2, rl2] = greedy_continue(ctx_ref.get(), model.get(), ref_toks.back(), next_pos, 4);
    auto [got2, gl2] = greedy_continue(ctx.get(),     model.get(), got_toks.back(), next_pos, 4);
    compare_logits(rl2, gl2, dmax, drms);
    check(dmax == 0.0f && got2 == ref2, "Test 9 post-restore decode after hole reuse 0.000e+00");
}

static void test_unified_window_fallback() {
    reset_pressure_env();
    const char * prior = std::getenv("LLAMA_UNIFIED_WINDOW_MIB");
    const bool had_prior = prior != nullptr;
    const std::string old = prior ? prior : "";
    for (bool mixed : { false, true }) {
        auto gguf = build_qwen4_gguf(8, 512, mixed);
        auto model = init_cpu_model(gguf.get(), 709);
        auto params = make_qwen4_cparams(512, GGML_TYPE_Q8_0, true, 256);
        params.n_threads = params.n_threads_batch = 1;
        std::vector<float> reference;
        for (auto setting : { "0", "1", "8192" }) {
            setenv("LLAMA_UNIFIED_WINDOW_MIB", setting, 1);
            llama_context_ptr ctx(llama_init_from_model(model.get(), params));
            if (!ctx) throw std::runtime_error("non-Ready CPU context rejected");
            auto & mem = dynamic_cast<llama_memory_hybrid_idx &>(*ctx->get_memory());
            auto * kv = mem.get_mem_attn();
            check(!llama_unified_window_enabled(ctx.get()) && !kv->physical_pool && !mem.get_mem_idx()->physical_pool,
                  "a non-Ready Qwen4 context retains its own KV allocations");
            const auto logits = decode_tokens_and_get_last_logits(ctx.get(), model.get(), { 5, 4, 3, 2, 1 }, 0);
            if (reference.empty()) reference = logits;
            check(std::memcmp(logits.data(), reference.data(), logits.size() * sizeof(float)) == 0,
                  "a non-Ready Qwen4 context keeps bit-exact logits");
            check(kv->unified_staging_tokens(1048576, 16384, 1048576) == (mixed ? 1048576u : 16384u) &&
                  kv->unified_staging_tokens(32768, 32768, 33024) == 32768 &&
                  kv->unified_staging_tokens(32769, 32768, 33024) == (mixed ? 32769u : 16384u) &&
                  kv->unified_staging_tokens(1024, 8, 1024) == 1024,
                  "only an all-QSA graph can use bounded staging above the threshold");
        }
    }
    if (had_prior) setenv("LLAMA_UNIFIED_WINDOW_MIB", old.c_str(), 1);
    else unsetenv("LLAMA_UNIFIED_WINDOW_MIB");
}

static void test_streaming_trim_with_physical_pool(const std::string & tmp_dir) {
    reset_pressure_env();
    auto gguf_ctx = build_llama_gguf(/*n_layer=*/6, /*n_ctx=*/1024);
    auto model = init_cpu_model(gguf_ctx.get(), 910);
    if (!model) {
        throw std::runtime_error("failed to create Flash KV trim model");
    }

    // Use a real owner with no borrowed frames on CPU. The streaming K/V
    // buffers are exclusive even when a physical pool is attached.
    llama_moe_slot_runtime owner(*model);
    auto cparams = make_qwen4_cparams(1024, GGML_TYPE_F16, /*paged=*/true, /*page_size=*/256);
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    auto * kv = ctx ? dynamic_cast<llama_kv_cache *>(ctx->get_memory()) : nullptr;
    if (!kv || !kv->is_paged()) {
        throw std::runtime_error("expected a paged attention cache for Flash KV trim");
    }
    kv->physical_pool = &owner;
    check(kv->unified_bytes() == sum_memory_breakdown(kv), "resident window has no host streaming charge");
    llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());
    decode_tokens_and_get_last_logits(ctx.get(), model.get(), { 1, 2, 3, 4 }, 0);
    if (!llama_context_kv_flash_offload(ctx.get(), false) || !kv->is_flash_streaming()) {
        throw std::runtime_error("failed to activate Flash KV streaming for trim");
    }

    const size_t initial = sum_memory_breakdown(kv);
    check(kv->unified_bytes() == initial + kv->flash_streaming_host_bytes() && kv->unified_bytes() > initial,
          "unified window covers backend KV and host staging");
    check(kv->reserve(1024), "Flash KV staging reserve succeeded");
    const size_t grown = sum_memory_breakdown(kv);
    check(kv->unified_staging_tokens(32769, 32768, 33024) == 32769,
          "a dense graph above the QSA threshold still reads all history");
    const size_t stage_price = kv->unified_bytes(nullptr, 300);
    check(stage_price > kv->unified_bytes(), "admission charges pending staging growth");
    check(kv->reserve_unified_staging(300) && kv->flash_streaming_staging_cap_tokens() == 300 &&
          kv->unified_bytes() <= stage_price && kv->unified_bytes(nullptr, 300) == kv->unified_bytes(),
          "staging fits the admission price and the next graph does not pay twice");
    const size_t freed = kv->trim();
    const size_t remaining = sum_memory_breakdown(kv);
    check(grown > initial && remaining == initial, "Flash KV staging grew and shrank to its original size");
    check(freed > 0 && grown > remaining && freed == grown - remaining,
          "Tier 1 credits the exact streaming K/V bytes released with a physical pool");
    check(kv->trim() == 0, "repeated trim cannot credit the same streaming buffers twice");

    // A system-wide recovery is not permission to exceed the local window.
    const size_t extra = kv->flash_streaming_saved_bytes();
    check(extra > 0, "full resident KV needs additional space");
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "8000000", 1);
    llama_context_test_access::set_window_for_test(ctx.get(), true);
    kv->set_unified_qsa_limit(extra - 1);
    check(!llama_context_kv_flash_restore(ctx.get()) && kv->is_flash_streaming(),
          "manual restore respects the local window");
    check(!llama_context_kv_restore_streaming_if_unpinned(ctx.get()) && kv->is_flash_streaming(),
          "unpinned restore respects the local window");
    llama_context_set_kv_restore_priority(ctx.get(), true);
    check(llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 0) == 0 && kv->is_flash_streaming(),
          "full KV stays streamed while the published window is one byte short");
    llama_context_set_kv_restore_priority(ctx.get(), false);
    kv->set_unified_qsa_limit(extra);
    check(llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 0) == -(int64_t) extra && !kv->is_flash_streaming(),
          "full KV can recover at the published window boundary");
    llama_context_test_access::set_window_for_test(ctx.get(), false);
    reset_pressure_env();
}

// ---------------------------------------------------------------------------
// Test 10: Cascade STREAMING -> IDLE_EVICT + Live Growth Tracking (P1-2) + Auto-Restore
// ---------------------------------------------------------------------------
static void test_cascade_streaming_to_idle_evict(const std::string & tmp_dir) {
    std::printf("\n=== Test 10: Cascade STREAMING -> IDLE_EVICT + Live Savings Growth ===\n");
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_IDLE_COMPACT", "0", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/1024);
    auto model = init_cpu_model(gguf_ctx.get(), 1010);
    auto cparams = make_qwen4_cparams(1024, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/256);

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

    // Prefill 40 tokens (fits in 1 page = 256 cells)
    std::vector<llama_token> p1(40);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = (llama_token) ((i * 9 + 1) % 126 + 1);
    (void) decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), p1, 0);
    (void) decode_tokens_and_get_last_logits(ctx.get(),     model.get(), p1, 0);

    // Stage 1: Activate STREAMING (mode == 1)
    const size_t saved_initial = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/false);
    check(saved_initial > 0, "Test 10 active STREAMING enabled");
    const auto st1 = llama_context_get_pressure_stats(ctx.get());
    check(st1.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING && st1.kv_offloaded_bytes == saved_initial,
          "Test 10 initial STREAMING offloaded_bytes accurate");

    // Grow KV past the page boundary (40 + 232 = 272 > 256 cells).
    std::vector<llama_token> p2(232);
    for (size_t i = 0; i < p2.size(); ++i) p2[i] = (llama_token) ((i * 13 + 4) % 126 + 1);
    auto lref_grow = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), p2, 40);
    auto lgot_grow = decode_tokens_and_get_last_logits(ctx.get(),     model.get(), p2, 40);
    float dmax = 0.0f; double drms = 0.0;
    compare_logits(lref_grow, lgot_grow, dmax, drms);
    check(dmax == 0.0f, "Test 10 cross-page growth during STREAMING 0.000e+00");

    // P1-2: Verify get_pressure_stats().kv_offloaded_bytes tracks live post-growth savings!
    const auto st_grown = llama_context_get_pressure_stats(ctx.get());
    std::printf("  [Cascade] offloaded_bytes before_grow=%zu after_grow=%llu\n",
            saved_initial, (unsigned long long) st_grown.kv_offloaded_bytes);
    check(st_grown.kv_offloaded_bytes > saved_initial,
          "Test 10 P1-2 live kv_offloaded_bytes grew after paged KV expansion");

    // 272 Q8_0 rows of 136 bytes grow each aligned host slab from 36 to 40 KiB.
    // The fourth slab peaks at 3 * (40 - 36) + 40 = 52 KiB above current RAM.
    auto * kv = static_cast<llama_memory_hybrid_idx *>(ctx->get_memory())->get_mem_attn();
    const size_t full = sum_memory_breakdown(static_cast<llama_memory_hybrid_idx *>(ctx_ref->get_memory())->get_mem_attn());
    const size_t staging = kv->flash_streaming_host_bytes();
    const size_t current = sum_memory_breakdown(kv);
    check(kv->unified_bytes(nullptr, 272) == current + staging + 52 * 1024,
          "Test 10 unified admission charges the exact host allocation peak");
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", std::to_string(2600 * 1024 + full / 1024 + 51).c_str(), 1);
    check(llama_moe_pressure_step(ctx.get(), 1000, 2200, 400, 0) == 0 && kv->is_flash_streaming(),
          "Test 10 restore reserves additional staging growth at the allocation peak");
    const auto next = argmax_token(lref_grow);
    lref_grow = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), {next}, 272);
    lgot_grow = decode_tokens_and_get_last_logits(ctx.get(), model.get(), {next}, 272);
    const size_t grown_host = kv->flash_streaming_host_bytes();
    check(lgot_grow == lref_grow && grown_host > staging && sum_memory_breakdown(kv) == current,
          "Test 10 host staging grew with unchanged backend and exact logits");
    check(llama_context_get_pressure_stats(ctx.get()).kv_offloaded_bytes == full - current - grown_host,
          "Test 10 same-page staging growth updates live savings");

    // Stage 2: Cascade directly from STREAMING -> IDLE_EVICT!
    const size_t idle_freed = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/true);
    check(idle_freed > 0, "Test 10 cascade STREAMING -> IDLE_EVICT freed remaining staging + GDN RAM");
    check(llama_memory_is_evicted(llama_get_memory(ctx.get())), "Test 10 memory evicted after cascade");
    check(sum_memory_breakdown(llama_get_memory(ctx.get())) == 0, "Test 10 live memory breakdown == 0 after cascade");
    const auto st_idle = llama_context_get_pressure_stats(ctx.get());
    check(st_idle.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT &&
          st_idle.kv_offloaded_bytes == sum_memory_breakdown(ctx_ref->get_memory()),
          "Test 10 cascade IDLE_EVICT reports the equivalent resident allocation");

    // Stage 3: Transparent auto-restore directly via llama_decode()
    llama_token next_tok = argmax_token(lref_grow);
    auto [rt, rl] = greedy_continue(ctx_ref.get(), model.get(), next_tok, 273, 6);
    auto [gt, gl] = greedy_continue(ctx.get(),     model.get(), next_tok, 273, 6);
    compare_logits(rl, gl, dmax, drms);
    std::printf("  [Cascade] Post-cascade auto-restore 6 tokens: max_diff=%.3e\n", dmax);
    check(dmax == 0.0f && gt == rt, "Test 10 cascade auto-restore logits 0.000e+00");
    const auto st_after = llama_context_get_pressure_stats(ctx.get());
    check(st_after.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE && st_after.kv_offloaded_bytes == 0,
          "Test 10 mode and offloaded_bytes reset after auto-restore");
}

// ---------------------------------------------------------------------------
// Test 11: Concurrent High-Frequency Stats Polling vs Offload/Decode/Restore Stress (P0-2 + P1-5)
// ---------------------------------------------------------------------------
static void test_concurrent_stats_polling_stress(const std::string & tmp_dir) {
    std::printf("\n=== Test 11: Concurrent get_pressure_stats() Polling vs Offload/Restore Stress ===\n");
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_IDLE_COMPACT", "0", 1);
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "24", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 1111);
    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

    std::vector<llama_token> prompt(24);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 3 + 7) % 126 + 1);
    auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
    (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), prompt, 0);

    const size_t full_kv = sum_memory_breakdown(ctx_ref->get_memory());
    std::atomic<bool> stop_poller{ false };
    std::atomic<uint64_t> poll_count{ 0 };
    std::atomic<uint64_t> bad_reads{ 0 };

    std::thread poller([&] {
        while (!stop_poller.load(std::memory_order_acquire)) {
            const auto st = llama_context_get_pressure_stats(ctx.get());
            if (st.kv_offload_mode < LLAMA_KV_OFFLOAD_MODE_NONE ||
                st.kv_offload_mode > LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT ||
                st.pressure_tier < LLAMA_PRESSURE_TIER_NONE ||
                st.pressure_tier > LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK ||
                st.kv_offloaded_bytes > full_kv ||
                (st.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE && st.kv_offloaded_bytes != 0)) {
                bad_reads.fetch_add(1, std::memory_order_relaxed);
            }
            poll_count.fetch_add(1, std::memory_order_relaxed);
        }
    });

    llama_pos cur_pos = (llama_pos) prompt.size();
    llama_token next_tok = argmax_token(lref0);
    for (int cycle = 0; cycle < 6; ++cycle) {
        // Active streaming offload -> decode -> restore
        check(llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/false) > 0, "Test 11 streaming offload ok");
        auto [rt1, rl1] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 2);
        auto [gt1, gl1] = greedy_continue(ctx.get(),     model.get(), next_tok, cur_pos, 2);
        float dm = 0.0f; double dr = 0.0;
        compare_logits(rl1, gl1, dm, dr);
        check(dm == 0.0f && gt1 == rt1, "Test 11 concurrent streaming decode 0.000e+00");
        check(llama_context_kv_flash_restore(ctx.get()), "Test 11 streaming restore ok");
        cur_pos += 2;
        next_tok = rt1.back();

        // Idle full-evict -> auto-restore via decode
        check(llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/true) > 0, "Test 11 idle evict ok");
        auto [rt2, rl2] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 2);
        auto [gt2, gl2] = greedy_continue(ctx.get(),     model.get(), next_tok, cur_pos, 2);
        compare_logits(rl2, gl2, dm, dr);
        check(dm == 0.0f && gt2 == rt2, "Test 11 concurrent idle auto-restore decode 0.000e+00");
        cur_pos += 2;
        next_tok = rt2.back();
    }

    stop_poller.store(true, std::memory_order_release);
    poller.join();

    std::printf("  [ConcurrentStress] 6 full streaming+idle cycles completed, polls=%llu bad_reads=%llu\n",
            (unsigned long long) poll_count.load(), (unsigned long long) bad_reads.load());
    check(poll_count.load() > 100, "Test 11 background stats poller executed >100 concurrent snapshots");
    check(bad_reads.load() == 0, "Test 11 zero corrupt/out-of-range concurrent stats reads");
}

// ---------------------------------------------------------------------------
// Test 12: Multi-Chunk (>2048 tokens) enable_flash_streaming() Transfer Lossless
// ---------------------------------------------------------------------------
static void test_chunked_flash_streaming_transfer_lossless(const std::string & tmp_dir) {
    std::printf("\n=== Test 12: Multi-Chunk (>2048 tokens) Flash KV Transfer Bit-Exactness ===\n");
    reset_pressure_env();

    // 6-layer attention model with n_ctx=4096; prefill 2500 tokens (>2048 chunk size and
    // non-multiple of both 2048 and 64-token interleaved blocks) before enabling streaming.
    auto gguf_ctx = build_llama_gguf(/*n_layer=*/6, /*n_ctx=*/4096);
    auto model = init_cpu_model(gguf_ctx.get(), 1212);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx              = 4096;
    cparams.n_batch            = 512;
    cparams.n_ubatch           = 256;
    cparams.n_threads          = 2;
    cparams.n_threads_batch    = 2;
    cparams.type_k             = GGML_TYPE_Q8_0;
    cparams.type_v             = GGML_TYPE_Q8_0;
    cparams.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.kv_paged           = true;
    cparams.kv_page_size       = 512;
    cparams.kv_paged_init_pages = 1;

    {
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

        constexpr uint32_t kPromptTokens = 2500; // chunk 0: [0, 2048), chunk 1: [2048, 2500)
        std::vector<llama_token> prompt(kPromptTokens);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = (llama_token) ((i * 29 + 7) % 126 + 1);
        }

        std::vector<float> lref0;
        std::vector<float> lgot0;
        for (uint32_t pos = 0; pos < kPromptTokens; pos += 500) {
            const uint32_t n = std::min<uint32_t>(500, kPromptTokens - pos);
            std::vector<llama_token> slice(prompt.begin() + pos, prompt.begin() + pos + n);
            lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), slice, (llama_pos) pos);
            lgot0 = decode_tokens_and_get_last_logits(ctx.get(),     model.get(), slice, (llama_pos) pos);
        }

        float dmax = 0.0f;
        double drms = 0.0;
        compare_logits(lref0, lgot0, dmax, drms);
        check(dmax == 0.0f, "Test 12 2500-token prefill logits identical before flash offload");

        // Trigger Tier 2 active streaming: transfers 2500 tokens across 2 chunks (2048 + 452)
        const size_t saved = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/false);
        check(saved > 0, "Test 12 multi-chunk enable_flash_streaming saved net RAM");

        const auto st = llama_context_get_pressure_stats(ctx.get());
        check(st.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
              "Test 12 active STREAMING mode set after multi-chunk transfer");

        // Decode 4 tokens while streaming (attends over all 2500+ tokens transferred in chunks)
        llama_token next_tok = argmax_token(lref0);
        auto [rt1, rl1] = greedy_continue(ctx_ref.get(), model.get(), next_tok, (llama_pos) kPromptTokens, 4);
        auto [gt1, gl1] = greedy_continue(ctx.get(),     model.get(), next_tok, (llama_pos) kPromptTokens, 4);
        compare_logits(rl1, gl1, dmax, drms);
        std::printf("  [ChunkedTransfer] 2500-tok streaming decode max_diff=%.3e (saved=%.2f KiB)\n",
                dmax, saved / 1024.0);
        check(dmax == 0.0f && gt1 == rt1,
              "Test 12 multi-chunk streaming decode 0.000e+00 bit-exact across chunk boundary");

        // Restore full KV back to RAM and decode 4 more tokens
        check(llama_context_kv_flash_restore(ctx.get()), "Test 12 disable_flash_streaming restore ok");
        auto [rt2, rl2] = greedy_continue(ctx_ref.get(), model.get(), rt1.back(), (llama_pos) (kPromptTokens + 4), 4);
        auto [gt2, gl2] = greedy_continue(ctx.get(),     model.get(), gt1.back(), (llama_pos) (kPromptTokens + 4), 4);
        compare_logits(rl2, gl2, dmax, drms);
        std::printf("  [ChunkedTransfer] post-restore decode max_diff=%.3e\n", dmax);
        check(dmax == 0.0f && gt2 == rt2,
              "Test 12 post-restore decode 0.000e+00 bit-exact after multi-chunk transfer");
    }

    check(count_files_in_dir(tmp_dir) == 0, "Test 12 zero leaked backing files after multi-chunk transfer");
}

// ---------------------------------------------------------------------------
// Test 13: llama_context_kv_ensure_resident() Auto-Restore & Corrupt/Missing File Recovery
// ---------------------------------------------------------------------------
static std::string find_first_idle_file(const std::string & dir) {
    DIR * d = ::opendir(dir.c_str());
    if (!d) return "";
    std::string found;
    while (struct dirent * ent = ::readdir(d)) {
        if (std::strncmp(ent->d_name, "llama_kv_idle_", 14) == 0) {
            found = dir + "/" + ent->d_name;
            break;
        }
    }
    ::closedir(d);
    return found;
}

static void test_idle_evict_ensure_resident_and_failure_recovery(const std::string & tmp_dir) {
    std::printf("\n=== Test 13: llama_context_kv_ensure_resident() Auto-Restore & Failure Recovery ===\n");
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_IDLE_COMPACT", "0", 1); // lossless 0.000e+00 check

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 1313);
    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);

    std::vector<llama_token> turn1(48);
    std::vector<llama_token> turn2_suffix(16);
    for (size_t i = 0; i < turn1.size(); ++i) {
        turn1[i] = (llama_token) ((i * 7 + 11) % 126 + 1);
    }
    for (size_t i = 0; i < turn2_suffix.size(); ++i) {
        turn2_suffix[i] = (llama_token) ((i * 13 + 3) % 126 + 1);
    }
    std::vector<llama_token> full_turn2 = turn1;
    full_turn2.insert(full_turn2.end(), turn2_suffix.begin(), turn2_suffix.end());

    // Part A: Normal IDLE_EVICT -> llama_context_kv_ensure_resident() -> pos_min/pos_max + Turn 2 bit-exact
    {
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

        (void) decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), turn1, 0);
        (void) decode_tokens_and_get_last_logits(ctx.get(),     model.get(), turn1, 0);

        const size_t freed = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/true);
        check(freed > 0, "Test 13A IDLE_EVICT freed RAM");
        check(llama_memory_is_evicted(llama_get_memory(ctx.get())), "Test 13A memory evicted");
        check(llama_memory_seq_pos_min(llama_get_memory(ctx.get()), 0) == -1,
              "Test 13A pos_min == -1 while evicted (reproduces pre-fix abort condition)");

        // Simulate server update_slots() pre-decode resident check
        check(llama_context_kv_ensure_resident(ctx.get()), "Test 13A llama_context_kv_ensure_resident() restored OK");
        check(!llama_memory_is_evicted(llama_get_memory(ctx.get())), "Test 13A memory resident after ensure_resident");
        const auto st = llama_context_get_pressure_stats(ctx.get());
        check(st.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE && st.kv_offloaded_bytes == 0,
              "Test 13A kv_offload_mode reset to NONE after ensure_resident");
        check(st.pressure_tier == LLAMA_PRESSURE_TIER_NONE,
              "Test 13A pressure_tier reset to NONE after ensure_resident");
        const llama_pos ref_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_ref.get()), 0);
        const llama_pos ref_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_ref.get()), 0);
        check(ref_pos_min >= 0 && llama_memory_seq_pos_min(llama_get_memory(ctx.get()), 0) == ref_pos_min,
              "Test 13A pos_min matches pre-eviction reference immediately after ensure_resident");
        check(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == ref_pos_max &&
              ref_pos_max == (llama_pos) (turn1.size() - 1),
              "Test 13A pos_max == n_past - 1 immediately after ensure_resident");

        // Turn 2 continuation must match un-offloaded reference bit-exact (0.000e+00)
        auto lref = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), turn2_suffix, (llama_pos) turn1.size());
        auto lgot = decode_tokens_and_get_last_logits(ctx.get(),     model.get(), turn2_suffix, (llama_pos) turn1.size());
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(lref, lgot, dmax, drms);
        std::printf("  [EnsureResident] Turn 2 after IDLE_EVICT auto-restore max_diff=%.3e\n", (double) dmax);
        check(dmax == 0.0f, "Test 13A Turn 2 logits bit-exact 0.000e+00 vs un-offloaded reference");

        // Verify ensure_resident() preserves active STREAMING mode (must NOT tear down streaming!)
        const size_t saved = llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/false);
        check(saved > 0, "Test 13A active STREAMING enabled");
        check(llama_context_kv_ensure_resident(ctx.get()), "Test 13A ensure_resident() returns true in STREAMING");
        check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
              "Test 13A ensure_resident() did NOT disable active STREAMING mode");
        check(llama_context_kv_flash_restore(ctx.get()), "Test 13A explicit streaming restore ok");
    }

    // Part B1: Deleted backing file while IDLE_EVICT -> returns false without crash, clean recovery
    {
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

        (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), turn1, 0);
        check(llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/true) > 0,
              "Test 13B1 IDLE_EVICT ok");

        const std::string idle_file = find_first_idle_file(tmp_dir);
        check(!idle_file.empty(), "Test 13B1 found idle backing file");
        check(std::remove(idle_file.c_str()) == 0, "Test 13B1 deleted idle backing file");

        check(!llama_context_kv_ensure_resident(ctx.get()),
              "Test 13B1 ensure_resident returns false when backing file is missing");
        check(llama_memory_is_evicted(llama_get_memory(ctx.get())),
              "Test 13B1 memory stays cleanly evicted on missing file");

        // Graceful recovery: clear memory + flush stale metadata, then re-prefill full_turn2
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        check(llama_context_kv_ensure_resident(ctx.get()),
              "Test 13B1 ensure_resident flushes stale IDLE_EVICT metadata after clear");
        check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
              "Test 13B1 kv_offload_mode == NONE after recovery");

        auto lref = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), full_turn2, 0);
        auto lgot = decode_tokens_and_get_last_logits(ctx.get(),     model.get(), full_turn2, 0);
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(lref, lgot, dmax, drms);
        check(dmax == 0.0f, "Test 13B1 fresh re-prefill after missing file matches reference 0.000e+00");
    }

    // Part B2: Truncated/corrupted backing file mid-body -> returns false, wipes half-read cells
    {
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());

        (void) decode_tokens_and_get_last_logits(ctx.get(), model.get(), turn1, 0);
        check(llama_context_kv_flash_offload(ctx.get(), /*idle_full_evict=*/true) > 0,
              "Test 13B2 IDLE_EVICT ok");

        const std::string idle_file = find_first_idle_file(tmp_dir);
        check(!idle_file.empty(), "Test 13B2 found idle backing file");
        struct stat st_buf{};
        check(::stat(idle_file.c_str(), &st_buf) == 0 && st_buf.st_size > 256,
              "Test 13B2 idle file size > 256 bytes");
        // Truncate mid-body (after magic/version/n_tokens header, so ensure_buffers() runs before EOF)
        check(::truncate(idle_file.c_str(), st_buf.st_size / 2) == 0,
              "Test 13B2 truncated idle backing file mid-body");

        check(!llama_context_kv_ensure_resident(ctx.get()),
              "Test 13B2 ensure_resident returns false on truncated backing file");
        check(llama_memory_seq_pos_min(llama_get_memory(ctx.get()), 0) == -1,
              "Test 13B2 mid-read failure wiped partial cells cleanly (pos_min == -1)");
        check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
              "Test 13B2 mid-read failure cleared stale IDLE_EVICT mode");

        auto lref = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), full_turn2, 0);
        auto lgot = decode_tokens_and_get_last_logits(ctx.get(),     model.get(), full_turn2, 0);
        float dmax = 0.0f; double drms = 0.0;
        compare_logits(lref, lgot, dmax, drms);
        check(dmax == 0.0f, "Test 13B2 fresh re-prefill after corrupt file matches reference 0.000e+00");
    }

    check(count_files_in_dir(tmp_dir) == 0, "Test 13 zero leaked backing files");
}

// ---------------------------------------------------------------------------
// Test 14: B2 QSA Hot-Block RAM LRU Cache E2E in llama_decode + Speculative Rollback
//          Invalidation + Immediate Release to 0 Bytes under Extreme Pressure & IDLE_EVICT
// ---------------------------------------------------------------------------
static void test_b2_qsa_hot_block_cache_e2e_and_pressure_release(const std::string & tmp_dir) {
    std::printf("\n=== Test 14: B2 QSA Hot-Block LRU Cache E2E + Rollback + Pressure/IDLE_EVICT Release ===\n");
    reset_pressure_env();
    setenv("LLAMA_QWEN4_RS", "6", 1);
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "24", 1);
    setenv("LLAMA_KV_OFFLOAD_MIN_BYTES", "1024", 1);
    setenv("LLAMA_KV_OFFLOAD_IDLE_COMPACT", "0", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
    auto model = init_cpu_model(gguf_ctx.get(), 1414);
    check(model != nullptr, "Test 14 model init ok");

    auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;

    std::vector<llama_token> prompt(72);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (llama_token) ((i * 29 + 11) % 126 + 1);
    }

    // 1. Compare cache=0 vs cache=4 MiB on 12 B2 decode steps + speculative multi-row verify & rollback
    uint64_t bytes_read_no_cache = 0;
    {
        setenv("LLAMA_QWEN4_KV_QSA_CACHE_MB", "0", 1);
        llama_context_ptr ctx_nocache(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx_nocache.get(), tmp_dir.c_str());
        auto l0 = decode_tokens_and_get_last_logits(ctx_nocache.get(), model.get(), prompt, 0);
        check(llama_context_kv_flash_offload(ctx_nocache.get(), false) > 0, "Test 14 cache=0 streaming enabled");
        (void) greedy_continue(ctx_nocache.get(), model.get(), argmax_token(l0), (llama_pos) prompt.size(), 12);
        auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_nocache->get_memory());
        check(hmem && hmem->get_mem_attn(), "Test 14 cache=0 hybrid memory valid");
        if (hmem && hmem->get_mem_attn()) {
            const auto sst = hmem->get_mem_attn()->flash_streaming_stats();
            bytes_read_no_cache = sst.qsa_gather_bytes;
            check(sst.qsa_cache_hits == 0 && sst.qsa_cache_bytes == 0, "Test 14 cache=0 has 0 hits and 0 cache bytes");
        }
    }

    {
        setenv("LLAMA_QWEN4_KV_QSA_CACHE_MB", "4", 1);
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
        llama_context_ptr ctx_lru(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx_lru.get(), tmp_dir.c_str());

        auto lref0 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), prompt, 0);
        auto llru0 = decode_tokens_and_get_last_logits(ctx_lru.get(), model.get(), prompt, 0);
        {
            float dmax = 0.0f; double drms = 0.0;
            compare_logits(lref0, llru0, dmax, drms);
            check(dmax == 0.0f, "Test 14 prefill logits match 0.000e+00");
        }

        check(llama_context_kv_flash_offload(ctx_lru.get(), false) > 0, "Test 14 cache=4MB streaming enabled");

        llama_pos cur_pos = (llama_pos) prompt.size();
        llama_token next_tok = argmax_token(lref0);
        auto [rt1, rl1] = greedy_continue(ctx_ref.get(), model.get(), next_tok, cur_pos, 12);
        auto [lt1, ll1] = greedy_continue(ctx_lru.get(), model.get(), next_tok, cur_pos, 12);

        float dmax1 = 0.0f; double drms1 = 0.0;
        compare_logits(rl1, ll1, dmax1, drms1);
        auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_lru->get_memory());
        llama_kv_cache * attn_kv = hmem ? hmem->get_mem_attn() : nullptr;
        check(attn_kv != nullptr, "Test 14 cache=4MB attn_kv valid");
        if (attn_kv) {
            const auto sst = attn_kv->flash_streaming_stats();
            std::printf("  [QSA-LRU E2E] hits=%llu misses=%llu live=%.1f KiB | qsa_bytes %llu -> %llu | max_diff=%.3e\n",
                        (unsigned long long) sst.qsa_cache_hits,
                        (unsigned long long) sst.qsa_cache_misses,
                        sst.qsa_cache_bytes / 1024.0,
                        (unsigned long long) bytes_read_no_cache,
                        (unsigned long long) sst.qsa_gather_bytes,
                        (double) dmax1);
            check(dmax1 == 0.0f && lt1 == rt1, "Test 14 B2 QSA hot-block LRU decode is 0.000e+00 bit-exact");
            check(sst.qsa_cache_hits > 0, "Test 14 B2 QSA hot-block LRU recorded cache hits");
            check(sst.qsa_cache_bytes > 0, "Test 14 B2 QSA hot-block LRU holds live cached blocks");
            check(sst.qsa_gather_bytes < bytes_read_no_cache, "Test 14 B2 QSA hot-block LRU strictly reduced storage bytes read");
        }

        // 2. Speculative 4-token verify + partial seq_rm rollback (invalidates rolled-back cache blocks!)
        cur_pos += 12;
        std::vector<llama_token> spec_toks = { rt1.back(), 17, 42, 93 };
        (void) decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), spec_toks, cur_pos);
        (void) decode_tokens_and_get_last_logits(ctx_lru.get(), model.get(), spec_toks, cur_pos);
        // Reject last 2 tokens and rewrite with alternate tokens
        check(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, cur_pos + 2, -1), "Test 14 ref seq_rm ok");
        check(llama_memory_seq_rm(llama_get_memory(ctx_lru.get()), 0, cur_pos + 2, -1), "Test 14 lru seq_rm ok");
        auto [rt2, rl2] = greedy_continue(ctx_ref.get(), model.get(), (llama_token) 61, cur_pos + 2, 6);
        auto [lt2, ll2] = greedy_continue(ctx_lru.get(), model.get(), (llama_token) 61, cur_pos + 2, 6);
        float dmax2 = 0.0f; double drms2 = 0.0;
        compare_logits(rl2, ll2, dmax2, drms2);
        std::printf("  [QSA-LRU SpecRollback] max_diff=%.3e\n", (double) dmax2);
        check(dmax2 == 0.0f && lt2 == rt2, "Test 14 post-rollback B2 QSA hot-block LRU decode is 0.000e+00 bit-exact");

        // 3. Extreme memory pressure while streaming -> QSA hot-block cache immediately drops to 0 bytes!
        if (attn_kv) {
            check(attn_kv->flash_streaming_qsa_cache_bytes() > 0, "Test 14 cache populated before extreme pressure");
        }
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "400000", 1); // 390 MB < low_mb=1000
        setenv("LLAMA_MOE_TEST_NOW_MS", "2000", 1);
        const int64_t pressure_freed = llama_moe_pressure_step(ctx_lru.get(), 1000, 2200, 400, 500);
        check(pressure_freed > 0, "Test 14 extreme pressure reclaimed QSA hot-block cache RAM");
        if (attn_kv) {
            check(attn_kv->flash_streaming_qsa_cache_bytes() == 0,
                  "Test 14 extreme pressure released QSA hot-block cache immediately to 0 bytes");
            check(attn_kv->flash_streaming_stats().qsa_cache_bytes == 0,
                  "Test 14 stats.qsa_cache_bytes == 0 after extreme pressure");
        }
        // Further decode after pressure release stays 0.000e+00 bit-exact and does not regrow cache!
        auto [rt3, rl3] = greedy_continue(ctx_ref.get(), model.get(), rt2.back(), cur_pos + 8, 4);
        auto [lt3, ll3] = greedy_continue(ctx_lru.get(), model.get(), lt2.back(), cur_pos + 8, 4);
        float dmax3 = 0.0f; double drms3 = 0.0;
        compare_logits(rl3, ll3, dmax3, drms3);
        check(dmax3 == 0.0f && lt3 == rt3, "Test 14 post-pressure decode remains 0.000e+00 bit-exact");
        if (attn_kv) {
            check(attn_kv->flash_streaming_qsa_cache_bytes() == 0,
                  "Test 14 QSA cache stays at 0 bytes under sustained extreme pressure");
        }

        // 4. Restore -> re-enable streaming with cache warm -> IDLE_EVICT releases cache to 0 bytes immediately!
        check(llama_context_kv_flash_restore(ctx_lru.get()), "Test 14 restore before IDLE_EVICT check ok");
        check(llama_context_kv_flash_offload(ctx_lru.get(), false) > 0, "Test 14 re-enable streaming ok");
        auto [rt4, rl4] = greedy_continue(ctx_ref.get(), model.get(), rt3.back(), cur_pos + 12, 3);
        auto [lt4, ll4] = greedy_continue(ctx_lru.get(), model.get(), lt3.back(), cur_pos + 12, 3);
        float dmax4 = 0.0f; double drms4 = 0.0;
        compare_logits(rl4, ll4, dmax4, drms4);
        check(dmax4 == 0.0f && lt4 == rt4, "Test 14 re-warmed QSA cache decode 0.000e+00 bit-exact");
        if (attn_kv) {
            check(attn_kv->flash_streaming_qsa_cache_bytes() > 0, "Test 14 QSA cache re-warmed before IDLE_EVICT");
        }

        const size_t resident = sum_memory_breakdown(ctx_ref->get_memory());
        const size_t live = sum_memory_breakdown(ctx_lru->get_memory()) + attn_kv->flash_streaming_host_bytes();
        check(live > resident && llama_context_get_pressure_stats(ctx_lru.get()).kv_offloaded_bytes == 0,
              "Test 14 warm LRU can exceed the backend savings without unsigned wraparound");
        const size_t idle_freed = llama_context_kv_flash_offload(ctx_lru.get(), /*idle_full_evict=*/true);
        check(idle_freed == live, "Test 14 IDLE_EVICT frees streaming and live QSA bytes exactly once");
        check(llama_context_get_pressure_stats(ctx_lru.get()).kv_offloaded_bytes == resident,
              "Test 14 IDLE_EVICT reports full resident size even when streaming had negative savings");
        if (attn_kv) {
            check(attn_kv->flash_streaming_qsa_cache_bytes() == 0 && attn_kv->flash_streaming_stats().qsa_cache_bytes == 0,
                  "Test 14 IDLE_EVICT immediately zeroed QSA hot-block cache");
        }

        // Transparent auto-restore on llama_decode stays 0.000e+00 bit-exact
        auto [rt5, rl5] = greedy_continue(ctx_ref.get(), model.get(), rt4.back(), cur_pos + 15, 3);
        auto [lt5, ll5] = greedy_continue(ctx_lru.get(), model.get(), lt4.back(), cur_pos + 15, 3);
        float dmax5 = 0.0f; double drms5 = 0.0;
        compare_logits(rl5, ll5, dmax5, drms5);
        check(dmax5 == 0.0f && lt5 == rt5, "Test 14 post-IDLE_EVICT auto-restore decode 0.000e+00 bit-exact");
    }

    reset_pressure_env();
    check(count_files_in_dir(tmp_dir) == 0, "Test 14 zero leaked backing files");
}

// ---------------------------------------------------------------------------
// Test 15: Upfront Auto-Activation (>128K / 1M + LLAMA_KV_STREAMING), Step R2 Pin,
//          Mode B2 QSA Block-Sparse Prefill + Paged Growth & Zero Flash-File Leak
// ---------------------------------------------------------------------------
static void test_upfront_auto_streaming_1m_and_b2_prefill(const std::string & tmp_dir) {
    std::printf("\n=== Test 15: Upfront Auto-Streaming (1M / LLAMA_KV_STREAMING) + B2 Prefill + Zero Leak ===\n");
    reset_pressure_env();
    unsetenv("LLAMA_KV_STREAMING");
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "24", 1);

    // 15A: Auto-activation on Qwen4 hybrid when n_ctx > 131072 (full 1,048,576 = 1M!)
    {
        auto gguf_1m = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/1048576);
        auto model_1m = init_cpu_model(gguf_1m.get(), 1515);
        check(model_1m != nullptr, "Test 15A 1M synthetic Qwen4 model init ok");

        // Deferred dir path (simulates Android App where /tmp is absent/unwritable before set_kv_offload_dir):
        setenv("LLAMA_KV_OFFLOAD_DIR", "/nonexistent_android_tmp_dir_test_15", 1);
        auto cparams = make_qwen4_cparams(1048576, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/256);
        cparams.kv_paged_init_pages = 2;
        llama_context_ptr ctx_1m(llama_init_from_model(model_1m.get(), cparams));
        check(ctx_1m != nullptr, "Test 15A 1M context init ok");
        check(llama_context_get_pressure_stats(ctx_1m.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
              "Test 15A defers cleanly when initial offload dir is unwritable");

        // Streamer workers call getenv() at startup. Set the R2 memory override
        // before activation and defer all environment changes until they join.
        unsetenv("LLAMA_KV_OFFLOAD_DIR");
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "12288000", 1); // 12000 MiB
        llama_context_set_kv_offload_dir(ctx_1m.get(), tmp_dir.c_str());
        const auto st0 = llama_context_get_pressure_stats(ctx_1m.get());
        check(st0.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING && st0.kv_offloaded_bytes > 0,
              "Test 15A set_kv_offload_dir auto-activates Flash KV streaming upfront at n_ctx=1M");
        check(count_files_in_dir(tmp_dir) == 0,
              "Test 15A unlink_on_open leaves 0 visible .bin files even while 1M streaming is active");

        // Step R2 pin: pressure poll with huge MemAvailable MUST NOT disable 1M streaming!
        const int64_t r2_rc = llama_moe_pressure_step(ctx_1m.get(), 600, 1200, 256, 0);
        check(r2_rc == 0 && llama_context_get_pressure_stats(ctx_1m.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
              "Test 15A Step R2 keeps 1M auto-streaming pinned under abundant MemAvailable");
        ctx_1m.reset();
        unsetenv("LLAMA_MOE_TEST_MEMAVAIL_KB");

        // Opt-out via LLAMA_KV_STREAMING=0 keeps 1M resident if explicitly requested
        setenv("LLAMA_KV_OFFLOAD_DIR", tmp_dir.c_str(), 1);
        setenv("LLAMA_KV_STREAMING", "0", 1);
        llama_context_ptr ctx_optout(llama_init_from_model(model_1m.get(), cparams));
        check(ctx_optout != nullptr &&
              llama_context_get_pressure_stats(ctx_optout.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
              "Test 15A LLAMA_KV_STREAMING=0 cleanly opts out of 1M auto-activation");
        unsetenv("LLAMA_KV_STREAMING");
        unsetenv("LLAMA_KV_OFFLOAD_DIR");
    }

    // 15B: Explicit LLAMA_KV_STREAMING=1 upfront + Mode B2 QSA multi-chunk prefill + paged growth + clear()
    {
        auto gguf = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/1024);
        auto model = init_cpu_model(gguf.get(), 1516);
        check(model != nullptr, "Test 15B model init ok");

        auto cparams = make_qwen4_cparams(1024, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);
        cparams.kv_paged_init_pages = 1; // start at 64 cells, force multiple paged growths under streaming!

        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));

        setenv("LLAMA_KV_OFFLOAD_DIR", tmp_dir.c_str(), 1);
        setenv("LLAMA_KV_STREAMING", "1", 1);
        llama_context_ptr ctx_str(llama_init_from_model(model.get(), cparams));

        check(ctx_ref && ctx_str, "Test 15B contexts initialized");
        check(llama_context_get_pressure_stats(ctx_str.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
              "Test 15B LLAMA_KV_STREAMING=1 activates streaming upfront during context init");

        // Multi-chunk prefill (40 + 48 + 48 + 48 = 184 tokens, growing paged KV 64 -> 128 -> 192 -> 256!)
        // Chunks 2..4 all have n_live_before > 24 -> exercises Mode B2 QSA block-sparse prefill!
        llama_pos pos = 0;
        const int chunk_sizes[] = { 40, 48, 48, 48 };
        std::vector<float> last_ref, last_str;
        for (int ci = 0; ci < 4; ++ci) {
            std::vector<llama_token> chunk(chunk_sizes[ci]);
            for (int i = 0; i < chunk_sizes[ci]; ++i) {
                chunk[i] = (llama_token) (((pos + i) * 19 + 11) % 126 + 1);
            }
            last_ref = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), chunk, pos);
            last_str = decode_tokens_and_get_last_logits(ctx_str.get(), model.get(), chunk, pos);
            float dmax = 0.0f; double drms = 0.0;
            compare_logits(last_ref, last_str, dmax, drms);
            check(dmax == 0.0f, "Test 15B B2 QSA prefill chunk + paged growth logits 0.000e+00");
            pos += chunk_sizes[ci];
        }

        const auto st_pf = llama_context_get_pressure_stats(ctx_str.get());
        std::printf("  [Upfront B2 Prefill] qsa_gather_calls=%llu prefetch_reqs=%llu bytes_read=%llu saved=%zu\n",
                (unsigned long long) st_pf.streamer_qsa_gather_calls,
                (unsigned long long) st_pf.streamer_prefetch_reqs,
                (unsigned long long) st_pf.streamer_bytes_read,
                (size_t) st_pf.kv_offloaded_bytes);
        check(st_pf.streamer_qsa_gather_calls >= 12,
              "Test 15B B2 QSA prefill exercised all 4 FA layers across chunks 2..4");
        check(st_pf.streamer_prefetch_reqs == 0,
              "Test 15B upfront streaming avoided dense B1 prefill sweeps above qsa_min_tokens");

        // Continue 6 greedy decode steps
        auto [rt, rl] = greedy_continue(ctx_ref.get(), model.get(), argmax_token(last_ref), pos, 6);
        auto [st_toks, sl] = greedy_continue(ctx_str.get(), model.get(), argmax_token(last_str), pos, 6);
        float dmax_dec = 0.0f; double drms_dec = 0.0;
        compare_logits(rl, sl, dmax_dec, drms_dec);
        check(dmax_dec == 0.0f && st_toks == rt, "Test 15B post-B2-prefill decode 0.000e+00 bit-exact");

        // Clear (New Chat) -> reset_backing_storage() -> fresh decode still 0.000e+00!
        llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
        llama_memory_clear(llama_get_memory(ctx_str.get()), true);
        std::vector<llama_token> chat2 = { 5, 17, 29, 41, 53, 65, 77, 89 };
        auto r2 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), chat2, 0);
        auto s2 = decode_tokens_and_get_last_logits(ctx_str.get(), model.get(), chat2, 0);
        float dmax_c2 = 0.0f; double drms_c2 = 0.0;
        compare_logits(r2, s2, dmax_c2, drms_c2);
        check(dmax_c2 == 0.0f, "Test 15B post-clear() New Chat under streaming 0.000e+00 bit-exact");
    }

    unsetenv("LLAMA_KV_STREAMING");
    reset_pressure_env();
    check(count_files_in_dir(tmp_dir) == 0, "Test 15 zero leaked backing files");
}

// ---------------------------------------------------------------------------
// Test 16: Paged-KV Default QSA Cache Sizing (Q8_0 >= 64 MiB, F16 96-128 MiB),
//          Pressure-Release -> Recovery LRU Restore (incl. streaming_pinned &
//          explicit env=0 stay 0), B2 Prefill vs B<=16 LRU Gate, and Dirty
//          Write-Back Restore + Stats Aggregation
// ---------------------------------------------------------------------------
static gguf_context_ptr build_qwen4_fullscale_kv_gguf(uint32_t n_ctx) {
    // 40-layer Qwen4 geometry (10 Full-Attn layers, n_head_kv=2, head_dim=256, indexer_top_k=2048,
    // compress_ratio=4) with tiny FFN/GDN/vocab so host model init stays fast (<50 ms) while KV
    // row sizes match real Qwen4-35B-A3B byte-for-byte (Q8_0: 544+544 B/tok; F16: 1024+1024 B/tok)!
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, ret.get());

    const uint32_t n_layer     = 40;
    const uint32_t n_vocab     = 64;
    const uint32_t n_embd      = 512;
    const uint32_t n_head      = 2;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = 256; // 2 * 256 = 512 KV elems -> 544 B Q8_0 / 1024 B F16!
    const uint32_t n_ff        = 64;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4)); // 10 FA + 30 GDN
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({64, 64, 64, 64}));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(2048));
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) {
            comp_ratios[il] = 4;
        }
    }
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));

    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(16));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(64));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));

    return ret;
}

static void test_qsa_lru_sizing_restore_and_dirty_wb_e2e(const std::string & tmp_dir) {
    std::printf("\n=== Test 16: Paged-KV Default QSA Sizing, Pressure-Release Restore & Dirty WB E2E ===\n");
    reset_pressure_env();

    // 16A: Paged-KV 64K default QSA cache size (init_pages=1 -> 2.66 MiB allocated, MUST NOT collapse to 680 KiB!)
    {
        auto gguf_64k = build_qwen4_fullscale_kv_gguf(65536);
        auto model_64k = init_cpu_model(gguf_64k.get(), 1616);
        check(model_64k != nullptr, "Test 16A 40L Qwen4-geometry 64K model init ok");

        // Q8_0 paged 64K (1 initial page = 256 cells -> 2.66 MiB backend before streaming)
        auto cp_q8 = make_qwen4_cparams(65536, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/256);
        cp_q8.kv_paged_init_pages = 1;
        llama_context_ptr ctx_q8(llama_init_from_model(model_64k.get(), cp_q8));
        check(ctx_q8 != nullptr, "Test 16A Q8_0 paged 64K ctx init ok");
        llama_context_set_kv_offload_dir(ctx_q8.get(), tmp_dir.c_str());
        check(llama_context_kv_flash_offload(ctx_q8.get(), false) > 0, "Test 16A Q8_0 streaming enabled");
        auto * hmem_q8 = dynamic_cast<llama_memory_hybrid_idx *>(ctx_q8->get_memory());
        llama_kv_cache * kv_q8 = hmem_q8 ? hmem_q8->get_mem_attn() : nullptr;
        check(kv_q8 != nullptr, "Test 16A Q8_0 attn_kv valid");
        if (kv_q8) {
            const size_t cap_q8 = kv_q8->flash_streaming_qsa_cache_capacity_bytes();
            std::printf("  [16A Q8_0 64K paged init=1] qsa_cache_cap = %.2f MiB (old buggy value was 0.66 MiB)\n",
                        cap_q8 / (1024.0 * 1024.0));
            check(cap_q8 >= 64ull * 1024ull * 1024ull && cap_q8 <= 96ull * 1024ull * 1024ull,
                  "Test 16A Q8_0 paged 64K default QSA cache is in [64 MiB, 96 MiB] (never 680 KiB!)");
        }

        // F16 paged 64K (1 initial page) -> must size up to [96 MiB, 128 MiB] to prevent 64 MiB Belady thrashing!
        auto cp_f16 = make_qwen4_cparams(65536, GGML_TYPE_F16, /*paged=*/true, /*page_size=*/256);
        cp_f16.kv_paged_init_pages = 1;
        llama_context_ptr ctx_f16(llama_init_from_model(model_64k.get(), cp_f16));
        check(ctx_f16 != nullptr, "Test 16A F16 paged 64K ctx init ok");
        llama_context_set_kv_offload_dir(ctx_f16.get(), tmp_dir.c_str());
        check(llama_context_kv_flash_offload(ctx_f16.get(), false) > 0, "Test 16A F16 streaming enabled");
        auto * hmem_f16 = dynamic_cast<llama_memory_hybrid_idx *>(ctx_f16->get_memory());
        llama_kv_cache * kv_f16 = hmem_f16 ? hmem_f16->get_mem_attn() : nullptr;
        check(kv_f16 != nullptr, "Test 16A F16 attn_kv valid");
        if (kv_f16) {
            const size_t cap_f16 = kv_f16->flash_streaming_qsa_cache_capacity_bytes();
            std::printf("  [16A F16  64K paged init=1] qsa_cache_cap = %.2f MiB (solves 64 MiB Belady thrashing)\n",
                        cap_f16 / (1024.0 * 1024.0));
            check(cap_f16 >= 96ull * 1024ull * 1024ull && cap_f16 <= 128ull * 1024ull * 1024ull,
                  "Test 16A F16 paged 64K default QSA cache is in [96 MiB, 128 MiB]");
        }
    }

    // 16B: Pressure-release -> RAM recovery restores QSA LRU (including streaming_pinned==true),
    //      while explicit LLAMA_QWEN4_KV_QSA_CACHE_MB=0 stays 0!
    //      Also verifies B2 bulk prefill (u>=32) skips LRU insert while B=8 verify warms LRU,
    //      and dirty write-back disable_flash_streaming() + stats aggregation are 100% bit-exact!
    {
        auto gguf = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/512);
        auto model = init_cpu_model(gguf.get(), 1617);
        check(model != nullptr, "Test 16B model init ok");

        auto cparams = make_qwen4_cparams(512, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/64);
        cparams.n_threads = 1;
        cparams.n_threads_batch = 1;

        // Case 1: streaming_pinned == true (LLAMA_KV_STREAMING=1) + QSA cache = 4 MiB
        reset_pressure_env();
        setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "24", 1);
        llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));

        // Add all keys before each streamer starts. Subsequent pressure steps
        // only update existing values, without growing the environment array.
        setenv("LLAMA_KV_OFFLOAD_DIR", tmp_dir.c_str(), 1);
        setenv("LLAMA_KV_STREAMING", "1", 1);
        setenv("LLAMA_QWEN4_KV_QSA_CACHE_MB", "4", 1);
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "400000", 1); // 390 MiB < low_mb=1000
        setenv("LLAMA_MOE_TEST_NOW_MS", "1000", 1);
        llama_context_ptr ctx_pin(llama_init_from_model(model.get(), cparams));
        check(ctx_ref && ctx_pin, "Test 16B pinned & ref contexts init ok");

        auto * hmem_pin = dynamic_cast<llama_memory_hybrid_idx *>(ctx_pin->get_memory());
        llama_kv_cache * kv_pin = hmem_pin ? hmem_pin->get_mem_attn() : nullptr;
        check(kv_pin && kv_pin->is_flash_streaming(), "Test 16B streaming_pinned active upfront");
        const size_t cap_orig = kv_pin ? kv_pin->flash_streaming_qsa_cache_capacity_bytes() : 0;
        check(cap_orig == 4ull * 1024ull * 1024ull, "Test 16B initial QSA cache capacity == 4 MiB");
        check(!llama_context_can_restore_qsa_cache(ctx_pin.get(), 4096),
              "Test 16B a cold cache with capacity needs no restore poll");

        // Bulk prefill chunk 1 (40 toks) + chunk 2 (48 toks > 16 -> B2 bulk prefill MUST skip LRU insert!)
        std::vector<llama_token> p1(40), p2(48);
        for (size_t i = 0; i < p1.size(); ++i) p1[i] = (llama_token) ((i * 13 + 3) % 126 + 1);
        for (size_t i = 0; i < p2.size(); ++i) p2[i] = (llama_token) (((40 + i) * 13 + 3) % 126 + 1);
        (void) decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), p1, 0);
        (void) decode_tokens_and_get_last_logits(ctx_pin.get(), model.get(), p1, 0);
        auto lref_pf = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), p2, 40);
        auto lpin_pf = decode_tokens_and_get_last_logits(ctx_pin.get(), model.get(), p2, 40);
        {
            float dm = 0.0f; double dr = 0.0;
            compare_logits(lref_pf, lpin_pf, dm, dr);
            check(dm == 0.0f, "Test 16B B2 bulk prefill logits 0.000e+00 bit-exact");
        }
        check(kv_pin->flash_streaming_qsa_cache_bytes() == 0,
              "Test 16B B2 bulk prefill (u=48 > 16) bypassed LRU insertion (0 cached bytes)");
        const size_t cold_saved = llama_context_get_pressure_stats(ctx_pin.get()).kv_offloaded_bytes;

        // B=8 verify batch (n_tokens=8 <= 16 -> MUST warm LRU immediately!)
        std::vector<llama_token> b8(8);
        for (size_t i = 0; i < 8; ++i) b8[i] = (llama_token) ((i * 11 + 5) % 126 + 1);
        auto lref_b8 = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), b8, 88);
        auto lpin_b8 = decode_tokens_and_get_last_logits(ctx_pin.get(), model.get(), b8, 88);
        {
            float dm = 0.0f; double dr = 0.0;
            compare_logits(lref_b8, lpin_b8, dm, dr);
            check(dm == 0.0f, "Test 16B B=8 verify batch logits 0.000e+00 bit-exact");
        }
        check(kv_pin->flash_streaming_qsa_cache_bytes() > 0,
              "Test 16B B=8 verify batch (u=8 <= 16) warmed QSA LRU cache immediately");

        check(kv_pin->unified_bytes() == sum_memory_breakdown(kv_pin) + kv_pin->flash_streaming_host_bytes(),
              "unified window includes the live QSA entries exactly once");
        size_t evictable = 0;
        const size_t live_cost = kv_pin->unified_bytes(&evictable);
        check(evictable == kv_pin->flash_streaming_qsa_cache_bytes() && evictable > 0,
              "unified window distinguishes hot blocks from mandatory staging");
        check(kv_pin->set_unified_qsa_limit(evictable / 2) == evictable / 2 &&
              kv_pin->flash_streaming_qsa_cache_bytes() <= evictable / 2,
              "window contraction evicts excess QSA blocks");
        check(kv_pin->unified_bytes() - kv_pin->flash_streaming_qsa_cache_bytes() == live_cost - evictable,
              "contracting the LRU leaves staging and backend charges unchanged");
        check(kv_pin->set_unified_qsa_limit(SIZE_MAX) == cap_orig &&
              kv_pin->flash_streaming_qsa_cache_restore_bytes() == 0,
              "temporary window limits do not request system pressure recovery");

        // Pressure spike -> releases QSA LRU capacity to 0
        const size_t warm = kv_pin->flash_streaming_qsa_cache_bytes();
        check(cold_saved > 0 && kv_pin->flash_streaming_saved_bytes() == cold_saved - std::min(cold_saved, warm),
              "Test 16B account for live blocks without charging unused LRU capacity");
        check(llama_moe_pressure_step(ctx_pin.get(), 1000, 2200, 400, 500) == (int64_t) warm &&
              llama_context_get_pressure_stats(ctx_pin.get()).last_kv_trimmed_bytes == warm &&
              kv_pin->flash_streaming_saved_bytes() == cold_saved,
              "Test 16B pressure returns exactly the released QSA payload");
        check(kv_pin->flash_streaming_qsa_cache_capacity_bytes() == 0 &&
              kv_pin->flash_streaming_qsa_cache_bytes() == 0,
              "Test 16B pressure spike set QSA LRU capacity and live bytes to 0");
        check(kv_pin->set_unified_qsa_limit(SIZE_MAX) == 0,
              "a larger window cannot cancel system pressure");
        check(!llama_context_can_restore_qsa_cache(ctx_pin.get(), -1) &&
              !llama_context_can_restore_qsa_cache(ctx_pin.get(), 4095) &&
               llama_context_can_restore_qsa_cache(ctx_pin.get(), 4096),
              "Test 16B pinned QSA restore poll requires all 4 MiB above the watermark");

        // Partial RAM recovery: avail_kb >= reserve_kb (2600 MiB) but < reserve_kb + 4 MiB -> NOT restored yet!
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "2663424", 1); // 2601 MiB < 2604 MiB
        setenv("LLAMA_MOE_TEST_NOW_MS", "2000", 1);
        (void) llama_moe_pressure_step(ctx_pin.get(), 1000, 2200, 400, 500);
        check(kv_pin->flash_streaming_qsa_cache_capacity_bytes() == 0,
              "Test 16B QSA LRU stays 0 when headroom < reserve_kb + qsa_default_kb");

        // Full headroom recovery (2610 MiB >= 2604 MiB) -> restores QSA LRU even though streaming_pinned == true!
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "2672640", 1); // 2610 MiB >= 2604 MiB
        setenv("LLAMA_MOE_TEST_NOW_MS", "3000", 1);
        (void) llama_moe_pressure_step(ctx_pin.get(), 1000, 2200, 400, 500);
        check(llama_context_get_pressure_stats(ctx_pin.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
              "Test 16B streaming_pinned stayed in STREAMING mode");
        check(kv_pin->flash_streaming_qsa_cache_capacity_bytes() == cap_orig,
              "Test 16B RAM recovery restored QSA LRU capacity to 4 MiB even with streaming_pinned == true!");
        check(!llama_context_can_restore_qsa_cache(ctx_pin.get(), 4096),
              "Test 16B restoring the capacity stops polling before the first cache fill");
        check(kv_pin->flash_streaming_saved_bytes() == cold_saved && kv_pin->flash_streaming_qsa_cache_bytes() == 0,
              "Test 16B restoring capacity does not allocate cached blocks");

        // Next decode steps re-warm QSA LRU + leave dirty tail blocks, and remain 0.000e+00 bit-exact!
        auto [rt, rl] = greedy_continue(ctx_ref.get(), model.get(), argmax_token(lref_b8), 96, 5);
        auto [pt, pl] = greedy_continue(ctx_pin.get(), model.get(), argmax_token(lpin_b8), 96, 5);
        {
            float dm = 0.0f; double dr = 0.0;
            compare_logits(rl, pl, dm, dr);
            check(dm == 0.0f && pt == rt, "Test 16B post-QSA-restore decode logits 0.000e+00 bit-exact");
        }
        check(kv_pin->flash_streaming_qsa_cache_bytes() > 0,
              "Test 16B QSA LRU re-populated after Step R2 restore");
        check(llama_context_get_pressure_stats(ctx_pin.get()).kv_offloaded_bytes ==
              cold_saved - std::min(cold_saved, kv_pin->flash_streaming_qsa_cache_bytes()),
              "Test 16B rewarming changes live savings without a page resize");
        check(kv_pin->set_unified_qsa_limit(0) == 0 && kv_pin->flash_streaming_qsa_cache_bytes() == 0,
              "a tight window can reclaim the whole cache");
        kv_pin->release_flash_qsa_cache();
        check(kv_pin->set_unified_qsa_limit(cap_orig / 2) == 0,
              "pressure remains binding even when the local limit was zero");
        // Ready pager growth belongs to the next synchronized window step.
        // Its nominal maximum may stay unreachable while frames are on loan.
        llama_context::moe_pressure_test_delegate held;
        held.is_shrunk = []() { return true; };
        held.step = [](int32_t, int32_t, int32_t, int32_t) -> int64_t { return 0; };
        ctx_pin->set_moe_pressure_test_delegate(held);
        llama_context_test_access::set_window_for_test(ctx_pin.get(), true);
        check(llama_moe_pressure_step(ctx_pin.get(), 1000, 2200, 400, 0) == 0 &&
              kv_pin->flash_streaming_qsa_cache_capacity_bytes() == cap_orig / 2 &&
              kv_pin->is_flash_streaming(),
              "pending expert growth permits only the cache allowance published by the window");
        llama_context_test_access::set_window_for_test(ctx_pin.get(), false);
        check(kv_pin->set_unified_qsa_limit(SIZE_MAX) == cap_orig,
              "a later graph can repay the rest of the QSA allowance");
        kv_pin->release_flash_qsa_cache();
        check(llama_moe_pressure_step(ctx_pin.get(), 1000, 2200, 400, 0) == 0 &&
              kv_pin->flash_streaming_qsa_cache_capacity_bytes() == 0,
              "without a window, expert recovery still takes priority over QSA");
        ctx_pin->set_moe_pressure_test_delegate({});

        // Check pwrite_syscalls & fdatasync_calls stats aggregation before & after disable_flash_streaming()!
        const auto sst_before = kv_pin->flash_streaming_stats();
        check(sst_before.pwrite_syscalls > 0 && sst_before.fdatasync_calls == 0,
              "Test 16B flash_streaming_stats reports pwrite_syscalls > 0 and fdatasync_calls == 0");

        // disable_flash_streaming() with unflushed dirty tail blocks (101 tokens % 8 == 5!) MUST be 0.000e+00 bit-exact!
        check(llama_context_kv_flash_restore(ctx_pin.get()), "Test 16B disable_flash_streaming succeeded");
        const auto sst_after = kv_pin->flash_streaming_stats();
        check(sst_after.pwrite_syscalls >= sst_before.pwrite_syscalls &&
              sst_after.fdatasync_calls == sst_before.fdatasync_calls,
              "Test 16B teardown_flash_streamer_files preserved pwrite_syscalls & fdatasync_calls in accum_stream_stats");

        auto [rt2, rl2] = greedy_continue(ctx_ref.get(), model.get(), rt.back(), 101, 4);
        auto [pt2, pl2] = greedy_continue(ctx_pin.get(), model.get(), pt.back(), 101, 4);
        {
            float dm = 0.0f; double dr = 0.0;
            compare_logits(rl2, pl2, dm, dr);
            check(dm == 0.0f && pt2 == rt2,
                  "Test 16B post-disable_flash_streaming() after dirty tail blocks is 0.000e+00 bit-exact");
        }
        // The final decode can auto-enable streaming again after the restore.
        ctx_pin.reset();

        // Case 2: streaming_pinned == false where full resident KV restore cannot yet fit
        //         (avail_kb < reserve_kb + need_kv_kb), while avail_kb >= reserve_kb + qsa_default_kb:
        //         QSA LRU MUST still restore even though full KV remains in STREAMING mode!
        unsetenv("LLAMA_KV_STREAMING");
        reset_pressure_env();
        setenv("LLAMA_KV_OFFLOAD_MIN_BYTES", "1024", 1);
        setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "24", 1);
        setenv("LLAMA_QWEN4_KV_QSA_CACHE_MB", "1", 1); // 1 MiB QSA cap
        {
            // 4 FA layers * 4096 * (256 + 256) B = 8 MiB full KV -> streaming saves ~2 MiB (> 1 MiB QSA cap!)
            auto cp_np = make_qwen4_cparams(4096, GGML_TYPE_F16, /*paged=*/false);
            cp_np.n_threads = 1;
            cp_np.n_threads_batch = 1;
            llama_context_ptr ctx_unpin(llama_init_from_model(model.get(), cp_np));
            llama_context_set_kv_offload_dir(ctx_unpin.get(), tmp_dir.c_str());
            (void) decode_tokens_and_get_last_logits(ctx_unpin.get(), model.get(), p1, 0);
            setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "400000", 1);
            setenv("LLAMA_MOE_TEST_NOW_MS", "1000", 1);
            const size_t off_bytes = llama_context_kv_flash_offload(ctx_unpin.get(), false);
            check(off_bytes > 1ull * 1024ull * 1024ull, "Test 16B Case 2 unpinned streaming saved > 1 MiB");
            auto * hmem_unpin = dynamic_cast<llama_memory_hybrid_idx *>(ctx_unpin->get_memory());
            llama_kv_cache * kv_unpin = hmem_unpin ? hmem_unpin->get_mem_attn() : nullptr;
            check(kv_unpin && kv_unpin->flash_streaming_qsa_cache_capacity_bytes() == 1ull * 1024ull * 1024ull,
                  "Test 16B Case 2 initial QSA cap == 1 MiB");

            // Pressure spike releases QSA cache to 0
            check(llama_moe_pressure_step(ctx_unpin.get(), 1000, 2200, 400, 0) == 0,
                  "Test 16B releasing a cold cache returns no bytes");
            check(kv_unpin->flash_streaming_qsa_cache_capacity_bytes() == 0,
                  "Test 16B Case 2 pressure released QSA cap to 0");

            // Give headroom = reserve_kb (2600 MiB) + 1024 KiB (1 MiB):
            //   - Enough for QSA LRU (1 MiB <= 1 MiB headroom)
            //   - NOT enough for full KV resident restore (off_bytes ~2 MiB > 1 MiB headroom), even with cooldown=0!
            setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "2663424", 1); // 2601 MiB == reserve(2600) + 1 MiB
            setenv("LLAMA_MOE_TEST_NOW_MS", "2000", 1);
            (void) llama_moe_pressure_step(ctx_unpin.get(), 1000, 2200, 400, 0);
            check(llama_context_get_pressure_stats(ctx_unpin.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
                  "Test 16B Case 2 remains in STREAMING because full KV restore cannot yet fit");
            check(kv_unpin->flash_streaming_qsa_cache_capacity_bytes() == 1ull * 1024ull * 1024ull,
                  "Test 16B Case 2 restored QSA LRU capacity to 1 MiB even when full KV cannot yet fit!");

            (void) decode_tokens_and_get_last_logits(ctx_unpin.get(), model.get(), b8, 40);
            const size_t cached = kv_unpin->flash_streaming_qsa_cache_bytes();
            check(cached > 0 && cached < off_bytes &&
                  llama_context_get_pressure_stats(ctx_unpin.get()).kv_offloaded_bytes == off_bytes - cached,
                  "Test 16B warm unpinned cache reduces positive net savings");
            constexpr size_t restore_kb = (2600 + 8) * 1024;
            setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", std::to_string(restore_kb - 1).c_str(), 1);
            check(llama_moe_pressure_step(ctx_unpin.get(), 1000, 2200, 400, 0) == 0 && kv_unpin->is_flash_streaming(),
                  "Test 16B defer full restore one KiB below the 8 MiB peak");
            setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", std::to_string(restore_kb).c_str(), 1);
            check(llama_moe_pressure_step(ctx_unpin.get(), 1000, 2200, 400, 0) == -(int64_t) (off_bytes - cached) &&
                  !kv_unpin->is_flash_streaming(),
                  "Test 16B at the peak threshold return net consumption, not peak allocation");
        }

        // Case 3: Explicit LLAMA_QWEN4_KV_QSA_CACHE_MB=0 MUST stay 0 across pressure -> recovery!
        reset_pressure_env();
        setenv("LLAMA_KV_OFFLOAD_DIR", tmp_dir.c_str(), 1);
        setenv("LLAMA_KV_STREAMING", "1", 1);
        setenv("LLAMA_QWEN4_KV_QSA_CACHE_MB", "0", 1);
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "400000", 1);
        setenv("LLAMA_MOE_TEST_NOW_MS", "1000", 1);
        llama_context_ptr ctx_env0(llama_init_from_model(model.get(), cparams));

        auto * hmem_env0 = dynamic_cast<llama_memory_hybrid_idx *>(ctx_env0->get_memory());
        llama_kv_cache * kv_env0 = hmem_env0 ? hmem_env0->get_mem_attn() : nullptr;
        check(kv_env0 && kv_env0->is_flash_streaming(), "Test 16B env=0 streaming active");
        check(kv_env0->flash_streaming_qsa_cache_capacity_bytes() == 0, "Test 16B env=0 initial cap == 0");

        (void) llama_moe_pressure_step(ctx_env0.get(), 1000, 2200, 400, 500);
        check(!llama_context_can_restore_qsa_cache(ctx_env0.get(), 8192),
              "Test 16B a disabled QSA cache never requests a recovery poll");
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "8000000", 1);
        setenv("LLAMA_MOE_TEST_NOW_MS", "2000", 1);
        (void) llama_moe_pressure_step(ctx_env0.get(), 1000, 2200, 400, 500);
        check(kv_env0->flash_streaming_qsa_cache_capacity_bytes() == 0 &&
              kv_env0->flash_streaming_qsa_cache_bytes() == 0,
              "Test 16B explicit LLAMA_QWEN4_KV_QSA_CACHE_MB=0 stays strictly 0 after pressure -> recovery");
    }

    unsetenv("LLAMA_KV_STREAMING");
    reset_pressure_env();
    check(count_files_in_dir(tmp_dir) == 0, "Test 16 zero leaked backing files");
}

// ---------------------------------------------------------------------------
// Test 17: Speculative-Priority KV Restore (below 100% MoE) & Reset Unpinned Restore
// ---------------------------------------------------------------------------
static void test_speculative_priority_kv_restore_and_reset_unpinned(const std::string & tmp_dir) {
    std::printf("\n=== Test 17: Speculative-Priority KV Restore & Reset Unpinned Restore ===\n");
    reset_pressure_env();
    setenv("LLAMA_KV_OFFLOAD_MIN_BYTES", "1024", 1);
    setenv("LLAMA_KV_OFFLOAD_QSA_MIN_TOKENS", "16384", 1);

    auto gguf_ctx = build_qwen4_gguf(/*n_layer=*/16, /*n_ctx=*/1024);
    auto model = init_cpu_model(gguf_ctx.get(), 1701);
    auto cparams = make_qwen4_cparams(1024, GGML_TYPE_Q8_0, /*paged=*/true, /*page_size=*/256);
    cparams.n_batch = 512;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;

    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cparams));
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    llama_context_set_kv_offload_dir(ctx.get(), tmp_dir.c_str());
    llama_context_set_pressure_idle(ctx.get(), false);
    llama_context_set_kv_restore_priority(ctx.get(), true);

    // Simulate a 16 GB phone whose MoE window is below 100% (124/220 slots, floor=120).
    struct CappedMoe {
        int32_t slots_cur = 124;
        int32_t slots_max = 220;
        int     shrink_calls = 0;
        int     grow_calls = 0;
    } moe;

    llama_context::moe_pressure_test_delegate del;
    del.is_shrunk = [&]() { return moe.slots_cur < moe.slots_max; };
    del.slots     = [&]() { return std::make_pair(moe.slots_cur, moe.slots_max); };
    del.step      = [&](int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t) -> int64_t {
        const long avail_kb = std::strtol(std::getenv("LLAMA_MOE_TEST_MEMAVAIL_KB"), nullptr, 10);
        const int64_t avail_mb = avail_kb / 1024;
        if (avail_mb < low_mb && moe.slots_cur > 120) {
            moe.slots_cur -= 4;
            ++moe.shrink_calls;
            return 55LL * 1024 * 1024;
        }
        if (avail_mb >= high_mb + need_mb && moe.slots_cur < moe.slots_max) {
            moe.slots_cur = std::min(moe.slots_max, moe.slots_cur + 4);
            ++moe.grow_calls;
            return -(55LL * 1024 * 1024);
        }
        return 0;
    };
    ctx->set_moe_pressure_test_delegate(del);

    std::vector<llama_token> p48(48);
    for (size_t i = 0; i < p48.size(); ++i) p48[i] = (llama_token) ((i * 5 + 3) % 126 + 1);
    auto lref = decode_tokens_and_get_last_logits(ctx_ref.get(), model.get(), p48, 0);
    auto lgot = decode_tokens_and_get_last_logits(ctx.get(), model.get(), p48, 0);
    {
        float dm = 0.0f; double dr = 0.0;
        compare_logits(lref, lgot, dm, dr);
        check(dm == 0.0f, "Test 17 baseline logits match");
    }

    // Test 17A: Under speculative priority, a brief dip shrinks MoE chunks FIRST
    // (~55 MiB at <2% cost) while keeping KV resident so DSpine2 stays active!
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "921600", 1);
    setenv("LLAMA_MOE_TEST_NOW_MS", "1000", 1);
    const int64_t rc_moe_shrink = llama_moe_pressure_step(ctx.get(), 1200, 1550, 0, 500);
    check(rc_moe_shrink > 0 && moe.shrink_calls == 1 &&
          llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
          "Test 17A speculative-priority shrinks MoE before active STREAMING");

    // Once MoE hits its floor (120 slots), continued pressure falls back to Tier 2 STREAMING.
    setenv("LLAMA_MOE_TEST_NOW_MS", "1600", 1);
    const int64_t rc_off = llama_moe_pressure_step(ctx.get(), 1200, 1550, 0, 500);
    check(rc_off > 0 && llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Test 17A falls back to active STREAMING once MoE cannot shrink further");

    // Insufficient restore headroom above high=1550 MB (only +10 KiB) must NOT let MoE grow
    // and starve KV restore.
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", std::to_string(1550 * 1024 + 10).c_str(), 1);
    setenv("LLAMA_MOE_TEST_NOW_MS", "1800", 1);
    const int64_t rc_hold = llama_moe_pressure_step(ctx.get(), 1200, 1550, 0, 500);
    check(rc_hold == 0 && moe.grow_calls == 0 &&
          llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Test 17A insufficient restore headroom blocks MoE growth from starving KV restore");

    // Memory recovers above high=1550 MB + peak restore bytes while MoE is still 120/220 (< 100%).
    // Cooldown arming step must hold headroom and NOT grow MoE ahead of KV restore.
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "1800000", 1);
    setenv("LLAMA_MOE_TEST_NOW_MS", "2000", 1);
    const int64_t rc_arm = llama_moe_pressure_step(ctx.get(), 1200, 1550, 0, 500);
    check(rc_arm == 0 && moe.grow_calls == 0,
          "Test 17A speculative-priority cooldown holds headroom before MoE grows");

    // After 500ms cooldown: KV restores to resident BEFORE MoE reaches 220/220!
    setenv("LLAMA_MOE_TEST_NOW_MS", "2600", 1);
    const int64_t rc_res = llama_moe_pressure_step(ctx.get(), 1200, 1550, 0, 500);
    const auto st_res = llama_context_get_pressure_stats(ctx.get());
    check(rc_res < 0 && st_res.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE && moe.grow_calls == 0,
          "Test 17A speculative-priority restored resident KV even while MoE < 100%");

    // Next recovery tick proceeds to normal MoE growth.
    setenv("LLAMA_MOE_TEST_NOW_MS", "3200", 1);
    const int64_t rc_moe = llama_moe_pressure_step(ctx.get(), 1200, 1550, 0, 500);
    check(rc_moe < 0 && moe.grow_calls == 1,
          "Test 17A subsequent recovery tick resumes normal MoE growth");

    // Verify bit-exact logits after speculative-priority restore.
    auto [ref_t, ref_l] = greedy_continue(ctx_ref.get(), model.get(), argmax_token(lref), 48, 3);
    auto [got_t, got_l] = greedy_continue(ctx.get(), model.get(), argmax_token(lgot), 48, 3);
    {
        float dm = 0.0f; double dr = 0.0;
        compare_logits(ref_l, got_l, dm, dr);
        check(dm == 0.0f && ref_t == got_t, "Test 17A post-restore logits 0.000e+00 bit-exact");
    }

    // Test 17B: Conversation reset clears KV to 0 tokens and exits unpinned STREAMING immediately,
    // shrinking paged allocation back to n_pages_min with zero disk readback.
    // Force MoE at floor (120) so dip enters STREAMING cleanly.
    moe.slots_cur = 120;
    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "921600", 1);
    setenv("LLAMA_MOE_TEST_NOW_MS", "4000", 1);
    check(llama_moe_pressure_step(ctx.get(), 1200, 1550, 0, 500) > 0, "Test 17B re-entered STREAMING");
    check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Test 17B mode == STREAMING before reset");
    llama_memory_clear(llama_get_memory(ctx.get()), false);
    check(llama_context_kv_restore_streaming_if_unpinned(ctx.get()),
          "Test 17B unpinned empty KV restores from STREAMING -> NONE");
    check(llama_context_get_pressure_stats(ctx.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
          "Test 17B mode == NONE after unpinned reset restore");

    // Test 17C: Auto-pinned streaming (LLAMA_KV_STREAMING=1) stays pinned across reset restore.
    setenv("LLAMA_KV_STREAMING", "1", 1);
    llama_context_ptr ctx_pin(llama_init_from_model(model.get(), cparams));
    llama_context_set_kv_offload_dir(ctx_pin.get(), tmp_dir.c_str());
    check(llama_context_get_pressure_stats(ctx_pin.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Test 17C pinned streaming active");
    llama_memory_clear(llama_get_memory(ctx_pin.get()), false);
    check(llama_context_kv_restore_streaming_if_unpinned(ctx_pin.get()),
          "Test 17C call succeeds without error on pinned streaming");
    check(llama_context_get_pressure_stats(ctx_pin.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING,
          "Test 17C pinned streaming remains STREAMING");
    ctx_pin.reset();
    unsetenv("LLAMA_KV_STREAMING");

    // Test 17D: Explicit SHRINK_LOW_MB=1200 + urgent lazy-mmproj reclaim
    // (low_mb=1876, high_mb=2388, need_mb=980, cooldown_ms=0) at avail=1272 MiB
    // with prioritize_kv_restore_over_moe=true and an active release cooldown window.
    // Drives the real production decide_paging_pressure() + pressure_time_gate() inside
    // the Tier-3 delegate to ensure MoE shrinks to cover the deficit and KV stays resident.
    {
        llama_context_ptr ctx_urg(llama_init_from_model(model.get(), cparams));
        llama_context_set_kv_offload_dir(ctx_urg.get(), tmp_dir.c_str());
        llama_context_set_pressure_idle(ctx_urg.get(), false);
        llama_context_set_kv_restore_priority(ctx_urg.get(), true);
        (void) decode_tokens_and_get_last_logits(ctx_urg.get(), model.get(), p48, 0);

        constexpr size_t kChunkBytes = 55ULL * 1024ULL * 1024ULL;
        struct PagingSim {
            int32_t resident = 200;
            int32_t full_budget = 220;
            int32_t base_total = 120;
            llama_moe::pressure_gate_state gate;
            int step_calls = 0;
            int shrink_calls = 0;
        } sim;
        // Simulate an active release cooldown left behind by a recent routine poll.
        sim.gate.next_release_us = 2'000'000; // 2000 ms
        sim.gate.next_restore_us = 2'000'000;

        llama_context::moe_pressure_test_delegate urg_del;
        urg_del.is_shrunk = [&]() { return sim.resident < sim.full_budget; };
        urg_del.slots     = [&]() { return std::make_pair(sim.resident, sim.full_budget); };
        urg_del.step      = [&](int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) -> int64_t {
            ++sim.step_calls;
            const long avail_kb = std::strtol(std::getenv("LLAMA_MOE_TEST_MEMAVAIL_KB"), nullptr, 10);
            const int64_t now_us = std::strtoll(std::getenv("LLAMA_MOE_TEST_NOW_MS"), nullptr, 10) * 1000LL;
            llama_moe::paging_pressure_input in;
            in.avail_kb = avail_kb;
            in.low_mb = low_mb;
            in.high_mb = high_mb;
            in.need_mb = need_mb;
            in.current_bytes = (size_t) sim.resident * kChunkBytes;
            in.pressure_full_bytes = (size_t) sim.full_budget * kChunkBytes;
            in.pool_mode = false;
            in.full_budget = sim.full_budget;
            in.pager_budget = sim.full_budget;
            in.resident = sim.resident;
            in.base_total = sim.base_total;
            in.can_grow = sim.resident < sim.full_budget;
            in.shrink_low_explicit = true;
            in.grow_high_explicit = true;
            in.chunk_bytes = kChunkBytes;
            in.configured_watermarks.shrink_low_kb = 1200LL * 1024;
            in.configured_watermarks.grow_high_kb  = 1600LL * 1024;
            const auto plan = llama_moe::decide_paging_pressure(in);
            const bool bypass = llama_moe::pressure_should_bypass_release_cooldown(cooldown_ms, need_mb);
            const auto gate = llama_moe::pressure_time_gate(now_us, sim.gate,
                    llama_moe::paging_motion_releases(plan.motion),
                    llama_moe::paging_motion_restores(plan.motion),
                    bypass);
            if (gate == llama_moe::pressure_gate::release) {
                const size_t deficit_bytes = plan.low_eff_kb > avail_kb
                        ? (size_t) (plan.low_eff_kb - avail_kb) * 1024ULL : 0ULL;
                size_t freed = 0;
                while (sim.resident > sim.base_total) {
                    --sim.resident;
                    freed += kChunkBytes;
                    if (deficit_bytes == 0 || freed >= deficit_bytes) {
                        break;
                    }
                }
                const int64_t cooldown_us = (int64_t) std::max(0, cooldown_ms) * 1000LL;
                llama_moe::pressure_note_release(sim.gate, now_us, cooldown_us);
                if (freed > 0) {
                    llama_moe::pressure_note_restore(sim.gate, now_us, cooldown_us);
                    ++sim.shrink_calls;
                }
                return (int64_t) freed;
            }
            return 0;
        };
        ctx_urg->set_moe_pressure_test_delegate(urg_del);

        // 1) Routine steady-state poll at avail=1272 MiB (low_mb=1200, high_mb=1600, need_mb=0):
        //    stays in the hysteresis band (Tier-3 delegate not even called), no shrink, no KV offload.
        setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", std::to_string(1272L * 1024L).c_str(), 1);
        setenv("LLAMA_MOE_TEST_NOW_MS", "1500", 1);
        const int64_t rc_steady = llama_moe_pressure_step(ctx_urg.get(), 1200, 1600, 0, 500);
        check(rc_steady == 0 && sim.step_calls == 0 && sim.resident == 200 && sim.shrink_calls == 0 &&
              llama_context_get_pressure_stats(ctx_urg.get()).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
              "Test 17D steady-state poll holds in hysteresis at avail=1272 MiB");

        // 2) Urgent lazy-mmproj pre-load reclaim at avail=1272 MiB inside active release cooldown (1500ms < 2000ms):
        //    must invoke Tier-3 delegate, bypass cooldown, raise effective threshold to 1876 MiB, cover the 604 MiB
        //    deficit via MoE shrink, and keep KV resident (mode == NONE, NOT Flash KV Streaming)!
        const int64_t rc_urgent = llama_moe_pressure_step(ctx_urg.get(), 1876, 2388, 980, 0);
        const auto st_urgent = llama_context_get_pressure_stats(ctx_urg.get());
        const size_t expected_deficit = (size_t) (1876 - 1272) * 1024ULL * 1024ULL;
        check(rc_urgent >= (int64_t) expected_deficit && sim.step_calls == 1 && sim.shrink_calls == 1 &&
              sim.resident < 200,
              "Test 17D urgent reclaim invoked delegate and shrunk MoE chunks covering the 604 MiB deficit");
        check(st_urgent.pressure_tier == LLAMA_PRESSURE_TIER_MOE_EXPERT_SHRINK &&
              st_urgent.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE,
              "Test 17D urgent reclaim kept KV resident (did NOT fall into Flash KV Streaming)");
        // Prior later cooldown deadline must not have been rewound by cooldown_ms=0.
        check(sim.gate.next_release_us == 2'000'000 && sim.gate.next_restore_us == 2'000'000,
              "Test 17D urgent zero-cooldown bypass preserved prior cooldown deadlines");

        // 3) Contrast: non-urgent call with elevated low_mb=1876 but need_mb=0 after cooldown expiry (2500ms):
        //    actually invokes urg_del.step (step_calls == 2), where decide_paging_pressure() still respects
        //    explicit SHRINK_LOW_MB=1200 and does NOT shrink MoE chunks (resident unchanged, shrink_calls stays 1).
        const int32_t resident_after_urgent = sim.resident;
        setenv("LLAMA_MOE_TEST_NOW_MS", "2500", 1);
        (void) llama_moe_pressure_step(ctx_urg.get(), 1876, 2388, 0, 500);
        check(sim.step_calls == 2 && sim.shrink_calls == 1 && sim.resident == resident_after_urgent,
              "Test 17D steady-state need_mb==0 inside Tier-3 delegate still respects explicit SHRINK_LOW_MB=1200");
    }

    ctx.reset();
    ctx_ref.reset();
    reset_pressure_env();
    check(count_files_in_dir(tmp_dir) == 0, "Test 17 zero leaked backing files");
}

int main() {
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    const std::string tmp_dir = "/tmp/test_qwen4_pressure_ladder_" + std::to_string((long long) getpid());
    ::mkdir(tmp_dir.c_str(), 0700);

    try {
        test_active_streaming_b1("F16 non-paged", GGML_TYPE_F16, /*paged=*/false, tmp_dir);
        test_active_streaming_b1("Q8_0 paged",    GGML_TYPE_Q8_0, /*paged=*/true,  tmp_dir);
        test_active_streaming_b2_qsa(tmp_dir);
        test_idle_offload_and_auto_restore(/*compact=*/false, tmp_dir);
        test_idle_offload_and_auto_restore(/*compact=*/true,  tmp_dir);
        test_pressure_ladder_order_and_reverse_restore(tmp_dir);
        test_flash_io_failure_fallback();
        test_repeated_pressure_oscillation(tmp_dir);
        test_streaming_speculative_verify_rollback(tmp_dir);
        test_idle_evict_seq_rm_invalidation(tmp_dir);
        test_streaming_interior_hole_reuse(tmp_dir, streamed_edit::reuse);
        test_streaming_interior_hole_reuse(tmp_dir, streamed_edit::rollback);
        test_streaming_interior_hole_reuse(tmp_dir, streamed_edit::keep);
        test_unified_window_fallback();
        test_streaming_trim_with_physical_pool(tmp_dir);
        test_cascade_streaming_to_idle_evict(tmp_dir);
        test_concurrent_stats_polling_stress(tmp_dir);
        test_chunked_flash_streaming_transfer_lossless(tmp_dir);
        test_idle_evict_ensure_resident_and_failure_recovery(tmp_dir);
        test_b2_qsa_hot_block_cache_e2e_and_pressure_release(tmp_dir);
        test_upfront_auto_streaming_1m_and_b2_prefill(tmp_dir);
        test_qsa_lru_sizing_restore_and_dirty_wb_e2e(tmp_dir);
        test_speculative_priority_kv_restore_and_reset_unpinned(tmp_dir);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    reset_pressure_env();
    ::rmdir(tmp_dir.c_str());
    llama_backend_free();

    std::printf("\n=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
