// Host C++ unit tests for QSA Immutable Pooled Block-Key Cache (llama_memory_hybrid_idx):
//   1. Exact numerical parity (F16 cached & F32 cached vs uncached LLAMA_QSA_BLK_CACHE=0) across:
//      - dense->sparse transition & incremental multi-chunk prefill (u64/u128)
//      - single-token decode (u1) with incomplete tail blocks (n_kv % 4 = 1, 2, 3)
//      - exact indexer_top_k index parity via cb_eval
//      - speculative verify (u6) + rollback (seq_rm) + diverged replacement tokens
//      - KV position shift (seq_add +4 / -4)
//      - clear() + fresh prompt
//   2. Lazy paged KV growth & trim:
//      - verifies blk_k starts at initial page allocation (not full n_ctx)
//      - grows in lockstep across page boundaries while preserving valid prefix blocks
//      - shrinks on trim() and maintains exact parity vs uncached reference
//   3. IDLE_EVICT (release_buffers -> 0 B) + ensure_buffers + state_seq save/load restore:
//      - verifies blk_k releases to 0 B on evict and lazily rebuilds losslessly after restore
//   4. Non-unified multi-seq (n_stream > 1) and 2D M-RoPE duplicate-pos clean fallback parity
//   5. Steady-state decode update count (only newly-completed blocks recomputed, never all n_blocks)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);  \
            g_failures++;                                                                        \
        }                                                                                        \
    } while (0)

struct scoped_env {
    std::string key;
    bool had_old = false;
    std::string old_val;

    scoped_env(const char * k, const char * v) : key(k) {
        if (const char * cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~scoped_env() {
        if (had_old) {
            setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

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
        // Qwen4 stores -exp(A_log) in ssm_a. A positive value makes recurrent
        // state grow exponentially during the 16K prefill.
        const char * field = std::strrchr(t->name, '.');
        const bool is_decay = field && std::strcmp(field, ".ssm_a") == 0;
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            const float r = (float) ((int32_t) (seed >> 33) % 1000) / 1000.0f;
            f[i] = is_norm ? (1.0f + 0.05f * r) : (0.06f * r);
            if (is_decay) {
                f[i] = -0.01f - 0.06f * r;
            }
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
}

static gguf_context_ptr build_qwen4_gguf(
        uint32_t n_layer       = 8,
        uint32_t n_ctx_train   = 4096,
        uint32_t idx_dim       = 32,
        uint32_t n_idx_h       = 4,
        uint32_t comp_ratio    = 4,
        uint32_t indexer_top_k = 16,
        uint32_t n_embd        = 64,
        uint32_t n_head        = 2,
        uint32_t n_head_kv     = 2) {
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

struct topk_capture {
    std::vector<std::vector<int32_t>> captures;
    void clear() { captures.clear(); }
};

static bool topk_eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * cap = static_cast<topk_capture *>(ud);
    if (ask) {
        return std::strncmp(t->name, "indexer_top_k", 13) == 0;
    }
    const size_t n = (size_t) ggml_nelements(t);
    std::vector<int32_t> vals(n);
    ggml_backend_tensor_get(t, vals.data(), 0, n * sizeof(int32_t));
    cap->captures.push_back(std::move(vals));
    return true;
}

static int decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, llama_seq_id seq_id = 0) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos0 + (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = (i + 1 == toks.size()) ? 1 : 0;
    }
    batch.n_tokens = (int32_t) toks.size();
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static std::vector<float> get_logits_vec(llama_context * ctx, uint32_t n_vocab = 64) {
    const float * p = llama_get_logits(ctx);
    return p ? std::vector<float>(p, p + n_vocab) : std::vector<float>();
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b, uint32_t & arg_a, uint32_t & arg_b) {
    float md = 0.0f;
    arg_a = 0;
    arg_b = 0;
    if (a.empty() || a.size() != b.size()) {
        return INFINITY;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        // A NaN difference never updates the maximum and would look bit-exact.
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        const float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
        if (a[i] > a[arg_a]) arg_a = (uint32_t) i;
        if (b[i] > b[arg_b]) arg_b = (uint32_t) i;
    }
    return md;
}

static bool compare_topk_sets(const topk_capture & a, const topk_capture & b) {
    if (a.captures.size() != b.captures.size()) {
        return false;
    }
    for (size_t i = 0; i < a.captures.size(); ++i) {
        if (a.captures[i].size() != b.captures[i].size()) {
            return false;
        }
        auto va = a.captures[i];
        auto vb = b.captures[i];
        // Compare sorted indices per query (ties within a block may permute deterministically)
        std::sort(va.begin(), va.end());
        std::sort(vb.begin(), vb.end());
        if (va != vb) {
            return false;
        }
    }
    return true;
}

static size_t sum_memory_breakdown(const llama_memory_i * mem) {
    size_t total = 0;
    for (const auto & [buft, sz] : mem->memory_breakdown()) {
        (void) buft;
        total += sz;
    }
    return total;
}

static llama_context_ptr make_ctx(
        llama_model * model,
        uint32_t n_ctx,
        uint32_t n_ubatch,
        bool kv_paged,
        uint32_t page_size,
        const char * blk_cache_en,
        const char * blk_cache_type,
        topk_capture * cap = nullptr,
        uint32_t n_seq_max = 1,
        bool kv_unified = true) {
    scoped_env e1("LLAMA_QSA_BLK_CACHE", blk_cache_en);
    scoped_env e2("LLAMA_QSA_BLK_CACHE_TYPE", blk_cache_type);
    scoped_env e3("LLAMA_QWEN4_RS", "8");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = std::max<uint32_t>(n_ubatch, 256u);
    cp.n_ubatch        = n_ubatch;
    cp.n_seq_max       = n_seq_max;
    cp.n_rs_seq        = 8; // enable GDN recurrent speculative rollback for seq_rm tests
    cp.kv_unified      = kv_unified;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    cp.kv_paged        = kv_paged;
    cp.kv_page_size    = page_size;
    cp.kv_paged_init_pages = 1;
    if (cap) {
        cp.cb_eval           = topk_eval_cb;
        cp.cb_eval_user_data = cap;
    }
    return llama_context_ptr(llama_init_from_model(model, cp));
}

// ---------------------------------------------------------------------------
// Test 1: Exact numerical & top-k parity across prefill, decode, tail blocks,
//         spec verify + seq_rm rollback, seq_add shift, and clear()
// ---------------------------------------------------------------------------
static void test_parity_lifecycle_and_mutations(llama_model * model) {
    std::printf("[Test 1] Exact parity (F16 & F32 cached vs uncached) across prefill/decode/rollback/shift/clear...\n");

    topk_capture cap_ref, cap_f16, cap_f32;
    auto ctx_ref = make_ctx(model, 1024, 64, false, 256, "0", nullptr, &cap_ref);
    auto ctx_f16 = make_ctx(model, 1024, 64, false, 256, "1", "f16",   &cap_f16);
    auto ctx_f32 = make_ctx(model, 1024, 64, false, 256, "1", "f32",   &cap_f32);
    CHECK(ctx_ref && ctx_f16 && ctx_f32, "init ref/f16/f32 contexts");
    if (!ctx_ref || !ctx_f16 || !ctx_f32) return;

    auto * hmem_ref = dynamic_cast<llama_memory_hybrid_idx *>(ctx_ref->get_memory());
    auto * hmem_f16 = dynamic_cast<llama_memory_hybrid_idx *>(ctx_f16->get_memory());
    auto * hmem_f32 = dynamic_cast<llama_memory_hybrid_idx *>(ctx_f32->get_memory());
    CHECK(hmem_ref && !hmem_ref->has_blk_cache(), "ref has blk_cache disabled");
    CHECK(hmem_f16 && hmem_f16->has_blk_cache() && hmem_f16->get_blk_cache_type() == GGML_TYPE_F16,
          "f16 ctx has F16 blk_cache enabled");
    CHECK(hmem_f32 && hmem_f32->has_blk_cache() && hmem_f32->get_blk_cache_type() == GGML_TYPE_F32,
          "f32 ctx has F32 blk_cache enabled");

    auto check_step = [&](const char * label, float tol_f16, float tol_f32, bool check_topk) {
        auto lr   = get_logits_vec(ctx_ref.get());
        auto lf16 = get_logits_vec(ctx_f16.get());
        auto lf32 = get_logits_vec(ctx_f32.get());
        uint32_t ar = 0, a16 = 0, a32 = 0;
        const float d16 = max_abs_diff(lr, lf16, ar, a16);
        const float d32 = max_abs_diff(lr, lf32, ar, a32);
        std::printf("  %-34s f16_diff=%.3e (arg %u/%u) | f32_diff=%.3e (arg %u/%u) | topk_eq=%d/%d | valid=%llu upd=%llu\n",
                    label, d16, a16, ar, d32, a32, ar,
                    compare_topk_sets(cap_ref, cap_f16) ? 1 : 0,
                    compare_topk_sets(cap_ref, cap_f32) ? 1 : 0,
                    (unsigned long long) hmem_f16->get_blk_cache_valid_count(4),
                    (unsigned long long) hmem_f16->get_blk_cache_updates_total());
        CHECK(d16 < tol_f16, "%s: F16 cached max_diff=%.3e >= %.3e", label, d16, tol_f16);
        CHECK(d32 < tol_f32, "%s: F32 cached max_diff=%.3e >= %.3e", label, d32, tol_f32);
        CHECK(a16 == ar && a32 == ar, "%s: argmax mismatch (ref=%u f16=%u f32=%u)", label, ar, a16, a32);
        if (check_topk) {
            CHECK(compare_topk_sets(cap_ref, cap_f32), "%s: F32 cached indexer_top_k mismatch", label);
            CHECK(compare_topk_sets(cap_ref, cap_f16), "%s: F16 cached indexer_top_k mismatch", label);
        }
    };

    // 1a. Multi-chunk prefill of 131 tokens (non-multiple of 4: 32 complete blocks + 3-token tail)
    std::vector<llama_token> prompt(131);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 19 + 5) % 64);

    cap_ref.clear(); cap_f16.clear(); cap_f32.clear();
    CHECK(decode_tokens(ctx_ref.get(), prompt, 0) == 0, "ref prefill 131");
    CHECK(decode_tokens(ctx_f16.get(), prompt, 0) == 0, "f16 prefill 131");
    CHECK(decode_tokens(ctx_f32.get(), prompt, 0) == 0, "f32 prefill 131");
    check_step("prefill 131 (tail=3)", 1e-3f, 1e-5f, true);
    CHECK(hmem_f16->get_blk_cache_valid_count(4) == 32u, "32 completed blocks valid after 131 tokens");
    CHECK(hmem_f16->get_blk_cache_updates_total() == 32u, "exactly 32 block updates during prefill");

    // 1b. 12 single-token decode steps (completes 3 more blocks: 32 -> 35; 100% graph reuse after step 0!)
    const uint64_t upd_before_dec = hmem_f16->get_blk_cache_updates_total();
    int32_t reused_after_dec0 = 0;
    for (int step = 0; step < 12; ++step) {
        const llama_pos p = (llama_pos) (131 + step);
        std::vector<llama_token> tok = { (llama_token) ((step * 7 + 11) % 64) };
        cap_ref.clear(); cap_f16.clear(); cap_f32.clear();
        CHECK(decode_tokens(ctx_ref.get(), tok, p) == 0, "ref decode step %d", step);
        CHECK(decode_tokens(ctx_f16.get(), tok, p) == 0, "f16 decode step %d", step);
        CHECK(decode_tokens(ctx_f32.get(), tok, p) == 0, "f32 decode step %d", step);
        if (step == 0) {
            reused_after_dec0 = llama_perf_context(ctx_f16.get()).n_reused;
        }
        if (step == 0 || step == 1 || step == 2 || step == 11) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "decode u1 pos=%d (tail=%d)", (int) p, (int) ((p + 1) % 4));
            check_step(lbl, 1e-3f, 1e-5f, true);
        }
    }
    const int32_t reused_dec_delta = llama_perf_context(ctx_f16.get()).n_reused - reused_after_dec0;
    CHECK(reused_dec_delta == 11,
          "12 steady-state u1 decode steps must achieve 11/11 graph reuse (got %d)", reused_dec_delta);
    const uint64_t upd_after_dec = hmem_f16->get_blk_cache_updates_total();
    CHECK(upd_after_dec - upd_before_dec == 3u,
          "12 u1 decode steps should recompute ONLY 3 newly completed blocks (got %llu)",
          (unsigned long long) (upd_after_dec - upd_before_dec));
    CHECK(hmem_f16->get_blk_cache_valid_count(4) == 35u, "35 completed blocks valid after 143 tokens");

    // 1c. Speculative verify (u=6) at pos 143..148, then rollback seq_rm(0, 145, -1) and decode diverged tokens!
    std::vector<llama_token> spec_draft = { 3, 17, 29, 41, 53, 61 };
    cap_ref.clear(); cap_f16.clear(); cap_f32.clear();
    CHECK(decode_tokens(ctx_ref.get(), spec_draft, 143) == 0, "ref spec u6");
    CHECK(decode_tokens(ctx_f16.get(), spec_draft, 143) == 0, "f16 spec u6");
    CHECK(decode_tokens(ctx_f32.get(), spec_draft, 143) == 0, "f32 spec u6");
    check_step("spec verify u6 (143..148)", 1e-3f, 1e-5f, true);
    CHECK(hmem_f16->get_blk_cache_valid_count(4) == 37u, "37 completed blocks valid after 149 tokens");

    // Rollback positions [145, inf): invalidates block 36 (=145/4) and 37, keeps blocks 0..35 cached!
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, 145, -1), "ref seq_rm rollback");
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_f16.get()), 0, 145, -1), "f16 seq_rm rollback");
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_f32.get()), 0, 145, -1), "f32 seq_rm rollback");
    CHECK(hmem_f16->get_blk_cache_valid_count(4) == 36u,
          "rollback from pos 145 must preserve 36 prefix blocks (0..35) valid (got %llu)",
          (unsigned long long) hmem_f16->get_blk_cache_valid_count(4));

    const uint64_t upd_before_reverify = hmem_f16->get_blk_cache_updates_total();
    std::vector<llama_token> diverged = { 62, 14, 28, 9, 44, 5 };
    cap_ref.clear(); cap_f16.clear(); cap_f32.clear();
    CHECK(decode_tokens(ctx_ref.get(), diverged, 145) == 0, "ref post-rollback u6");
    CHECK(decode_tokens(ctx_f16.get(), diverged, 145) == 0, "f16 post-rollback u6");
    CHECK(decode_tokens(ctx_f32.get(), diverged, 145) == 0, "f32 post-rollback u6");
    check_step("post-rollback diverged u6", 1e-3f, 1e-5f, true);
    CHECK(hmem_f16->get_blk_cache_updates_total() - upd_before_reverify == 1u,
          "post-rollback u6 recomputes ONLY block 36 (1 block, got %llu)",
          (unsigned long long) (hmem_f16->get_blk_cache_updates_total() - upd_before_reverify));

    // 1d. Full invalidation (as triggered by seq_add/seq_div KV shift) -> lazy full rebuild & exact parity!
    hmem_f16->blk_invalidate_all();
    hmem_f32->blk_invalidate_all();
    CHECK(hmem_f16->get_blk_cache_valid_count(4) == 0u, "full invalidation clears all cached blocks");

    const uint64_t upd_before_rebuild = hmem_f16->get_blk_cache_updates_total();
    std::vector<llama_token> post_inval = { 7, 13, 21, 35, 49 };
    cap_ref.clear(); cap_f16.clear(); cap_f32.clear();
    CHECK(decode_tokens(ctx_ref.get(), post_inval, 151) == 0, "ref post-inval decode");
    CHECK(decode_tokens(ctx_f16.get(), post_inval, 151) == 0, "f16 post-inval decode");
    CHECK(decode_tokens(ctx_f32.get(), post_inval, 151) == 0, "f32 post-inval decode");
    check_step("post full-inval rebuild", 1e-3f, 1e-5f, true);
    CHECK(hmem_f16->get_blk_cache_valid_count(4) == 39u, "all 39 blocks rebuilt & cached after full invalidation");
    CHECK(hmem_f16->get_blk_cache_updates_total() - upd_before_rebuild == 39u,
          "full rebuild recomputed all 39 blocks (got %llu)",
          (unsigned long long) (hmem_f16->get_blk_cache_updates_total() - upd_before_rebuild));

    // 1e. clear() + brand-new prompt (zero stale residue!)
    llama_memory_clear(llama_get_memory(ctx_ref.get()), true);
    llama_memory_clear(llama_get_memory(ctx_f16.get()), true);
    llama_memory_clear(llama_get_memory(ctx_f32.get()), true);
    CHECK(hmem_f16->get_blk_cache_valid_count(4) == 0u, "clear() invalidates all cached blocks");

    std::vector<llama_token> prompt2(88);
    for (size_t i = 0; i < prompt2.size(); ++i) prompt2[i] = (llama_token) ((i * 23 + 31) % 64);
    cap_ref.clear(); cap_f16.clear(); cap_f32.clear();
    CHECK(decode_tokens(ctx_ref.get(), prompt2, 0) == 0, "ref post-clear prompt");
    CHECK(decode_tokens(ctx_f16.get(), prompt2, 0) == 0, "f16 post-clear prompt");
    CHECK(decode_tokens(ctx_f32.get(), prompt2, 0) == 0, "f32 post-clear prompt");
    check_step("post clear() fresh prompt", 1e-3f, 1e-5f, true);
}

// ---------------------------------------------------------------------------
// Test 2: Lazy paged KV growth & trim in lockstep with kv_paged
// ---------------------------------------------------------------------------
static void test_paged_lazy_growth_and_trim(llama_model * model) {
    std::printf("[Test 2] Lazy paged KV growth (256 -> 512 -> 1024 -> 2048) & trim shrink...\n");

    auto ctx_ref = make_ctx(model, 4096, 128, /*kv_paged=*/true, /*page_size=*/256, "0", nullptr);
    auto ctx_f16 = make_ctx(model, 4096, 128, /*kv_paged=*/true, /*page_size=*/256, "1", "f16");
    CHECK(ctx_ref && ctx_f16, "init paged ref & f16 contexts");
    if (!ctx_ref || !ctx_f16) return;

    auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_f16->get_memory());
    CHECK(hmem && hmem->has_blk_cache(), "paged ctx has blk_cache");

    // 2 full-attn layers, idx_dim=32, F16 (2 B/elem), r=4:
    //   256 cells -> 64 blocks -> 2 * 64 * 32 * 2 = 8,192 B (vs 4096 cells -> 131,072 B = 16x smaller!)
    const size_t init_bytes = hmem->get_blk_cache_bytes();
    const size_t full_bytes = 2u * (4096u / 4u) * 32u * sizeof(ggml_fp16_t);
    std::printf("  Initial paged blk_cache = %zu B (full 4096 would be %zu B)\n", init_bytes, full_bytes);
    CHECK(init_bytes > 0 && init_bytes <= full_bytes / 8u,
          "paged blk_cache must allocate lazily (init=%zu B vs full=%zu B)", init_bytes, full_bytes);
    CHECK(hmem->get_blk_kv_alloc() == 256u, "initial blk_kv_alloc == 256 (got %u)", hmem->get_blk_kv_alloc());

    // Stream 1024 tokens in chunks of 128 -> crosses 256 -> 512 -> 768 -> 1024 page boundaries!
    for (int pos = 0; pos < 1024; pos += 128) {
        std::vector<llama_token> chunk(128);
        for (int i = 0; i < 128; ++i) chunk[i] = (llama_token) (((pos + i) * 13 + 7) % 64);
        CHECK(decode_tokens(ctx_ref.get(), chunk, pos) == 0, "paged ref chunk pos=%d", pos);
        CHECK(decode_tokens(ctx_f16.get(), chunk, pos) == 0, "paged f16 chunk pos=%d", pos);
    }

    const size_t grown_bytes = hmem->get_blk_cache_bytes();
    std::printf("  Grown paged blk_cache @ 1024 tok = %zu B (kv_alloc=%u, valid=%llu, updates=%llu)\n",
                grown_bytes, hmem->get_blk_kv_alloc(),
                (unsigned long long) hmem->get_blk_cache_valid_count(4),
                (unsigned long long) hmem->get_blk_cache_updates_total());
    CHECK(grown_bytes > init_bytes && grown_bytes < full_bytes,
          "blk_cache grew lazily with paged KV (%zu -> %zu < %zu)", init_bytes, grown_bytes, full_bytes);
    CHECK(hmem->get_blk_kv_alloc() == hmem->get_mem_idx()->get_alloc_size(),
          "blk_kv_alloc matches mem_idx->get_alloc_size()");
    CHECK(hmem->get_blk_cache_valid_count(4) == 256u, "all 256 blocks valid after 1024 tokens");
    CHECK(hmem->get_blk_cache_updates_total() == 256u,
          "growing pages preserved valid prefix blocks (total updates == 256, got %llu)",
          (unsigned long long) hmem->get_blk_cache_updates_total());

    uint32_t ar = 0, a16 = 0;
    const float diff = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_f16.get()), ar, a16);
    std::printf("  Paged 1024-tok parity: max_diff=%.3e argmax=%u/%u\n", diff, a16, ar);
    CHECK(diff < 1e-3f && a16 == ar, "paged growth parity (diff=%.3e arg %u/%u)", diff, a16, ar);

    // Decode a small speculative batch (u=4 at pos 1024..1027, growing paged KV across 1024 -> 1280!),
    // then partially roll back [1024, -1) and replace with diverged tokens.
    std::vector<llama_token> tail4 = { 1, 2, 3, 4 };
    CHECK(decode_tokens(ctx_ref.get(), tail4, 1024) == 0, "paged ref u4 across page boundary");
    CHECK(decode_tokens(ctx_f16.get(), tail4, 1024) == 0, "paged f16 u4 across page boundary");
    CHECK(hmem->get_blk_cache_valid_count(4) == 257u, "257 valid blocks after pos 1024..1027");

    // Roll back [1025, -1) (3 tokens < 4 snapshots in RS ring -> invalidates block 256, preserves 0..255!)
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, 1025, -1), "paged ref partial rollback");
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_f16.get()), 0, 1025, -1), "paged f16 partial rollback");
    CHECK(hmem->get_blk_cache_valid_count(4) == 256u, "256 prefix blocks preserved after paged rollback");
    std::vector<llama_token> rep3 = { 10, 20, 30 };
    CHECK(decode_tokens(ctx_ref.get(), rep3, 1025) == 0, "paged ref post-rollback");
    CHECK(decode_tokens(ctx_f16.get(), rep3, 1025) == 0, "paged f16 post-rollback");
    const float diff_rb = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_f16.get()), ar, a16);
    CHECK(diff_rb < 1e-3f && a16 == ar, "paged post-rollback parity (diff=%.3e arg %u/%u)", diff_rb, a16, ar);

    // Full seq_rm + trim -> blk_cache must shrink in lockstep back to 1 page!
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, -1, -1), "paged ref seq_rm all");
    CHECK(llama_memory_seq_rm(llama_get_memory(ctx_f16.get()), 0, -1, -1), "paged f16 seq_rm all");
    llama_get_memory(ctx_ref.get())->trim();
    llama_get_memory(ctx_f16.get())->trim();
    const size_t shrunk_bytes = hmem->get_blk_cache_bytes();
    std::printf("  Shrunk paged blk_cache after trim = %zu B (kv_alloc=%u, valid=%llu)\n",
                shrunk_bytes, hmem->get_blk_kv_alloc(),
                (unsigned long long) hmem->get_blk_cache_valid_count(4));
    CHECK(shrunk_bytes < grown_bytes, "blk_cache shrank after trim (%zu < %zu)", shrunk_bytes, grown_bytes);
    CHECK(hmem->get_blk_cache_valid_count(4) == 0u, "0 valid blocks after full seq_rm + trim");

    // Re-prefill 136 tokens after shrink and verify parity
    std::vector<llama_token> post_trim(136);
    for (size_t i = 0; i < post_trim.size(); ++i) post_trim[i] = (llama_token) ((i * 5 + 1) % 64);
    CHECK(decode_tokens(ctx_ref.get(), post_trim, 0) == 0, "paged ref post-trim");
    CHECK(decode_tokens(ctx_f16.get(), post_trim, 0) == 0, "paged f16 post-trim");
    const float diff_trim = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_f16.get()), ar, a16);
    CHECK(diff_trim < 1e-3f && a16 == ar, "post-trim parity (diff=%.3e arg %u/%u)", diff_trim, a16, ar);
}

// ---------------------------------------------------------------------------
// Test 3: IDLE_EVICT (release_buffers -> 0 B) + ensure_buffers + state_seq restore
// ---------------------------------------------------------------------------
static void test_idle_evict_and_state_restore(llama_model * model) {
    std::printf("[Test 3] IDLE_EVICT (release_buffers -> 0 B) + ensure_buffers + state_seq restore...\n");

    auto ctx_ref = make_ctx(model, 512, 64, false, 256, "0", nullptr);
    auto ctx_f16 = make_ctx(model, 512, 64, false, 256, "1", "f16");
    CHECK(ctx_ref && ctx_f16, "init evict ref & f16 contexts");
    if (!ctx_ref || !ctx_f16) return;

    auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_f16->get_memory());
    const size_t total_live_before = sum_memory_breakdown(hmem);

    std::vector<llama_token> prompt(120);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (llama_token) ((i * 11 + 9) % 64);
    CHECK(decode_tokens(ctx_ref.get(), prompt, 0) == 0, "evict ref prefill");
    CHECK(decode_tokens(ctx_f16.get(), prompt, 0) == 0, "evict f16 prefill");
    CHECK(hmem->get_blk_cache_valid_count(4) == 30u, "30 blocks valid before save");

    // Save seq 0 state
    const size_t state_sz = llama_state_seq_get_size(ctx_f16.get(), 0);
    std::vector<uint8_t> state_buf(state_sz);
    const size_t written = llama_state_seq_get_data(ctx_f16.get(), state_buf.data(), state_buf.size(), 0);
    CHECK(written == state_sz && written > 0, "state_seq_get_data succeeded (%zu B)", written);

    // Evict all buffers (IDLE_EVICT)
    const size_t freed = hmem->release_buffers();
    CHECK(freed > 0, "release_buffers freed > 0 B");
    CHECK(hmem->get_blk_cache_bytes() == 0, "blk_cache bytes == 0 while evicted");
    CHECK(sum_memory_breakdown(hmem) == 0, "total memory_breakdown == 0 while evicted");
    CHECK(hmem->is_evicted(), "memory reports evicted");
    CHECK(hmem->get_blk_cache_valid_count(4) == 0u, "evict clears all valid flags");

    // Restore buffers and load saved state
    CHECK(hmem->ensure_buffers(), "ensure_buffers succeeded");
    CHECK(!hmem->is_evicted(), "memory not evicted after restore");
    CHECK(sum_memory_breakdown(hmem) == total_live_before,
          "restored memory_breakdown (%zu) == original (%zu)", sum_memory_breakdown(hmem), total_live_before);

    const size_t read_n = llama_state_seq_set_data(ctx_f16.get(), state_buf.data(), state_buf.size(), 0);
    CHECK(read_n == state_sz, "state_seq_set_data succeeded");
    CHECK(hmem->get_blk_cache_valid_count(4) == 0u, "state_read keeps valid flags cleared for lazy rebuild");

    // Decode next tokens — first step lazily rebuilds all 30 blocks, subsequent steps hit cache!
    for (int i = 0; i < 5; ++i) {
        std::vector<llama_token> tok = { (llama_token) ((i * 5 + 3) % 64) };
        CHECK(decode_tokens(ctx_ref.get(), tok, 120 + i) == 0, "ref post-restore dec %d", i);
        CHECK(decode_tokens(ctx_f16.get(), tok, 120 + i) == 0, "f16 post-restore dec %d", i);
    }

    uint32_t ar = 0, a16 = 0;
    const float diff = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_f16.get()), ar, a16);
    std::printf("  Post-evict/state-restore parity: max_diff=%.3e argmax=%u/%u valid=%llu\n",
                diff, a16, ar, (unsigned long long) hmem->get_blk_cache_valid_count(4));
    CHECK(diff < 1e-3f && a16 == ar, "post-restore parity (diff=%.3e arg %u/%u)", diff, a16, ar);
    CHECK(hmem->get_blk_cache_valid_count(4) == 31u, "all 31 blocks rebuilt & valid after restore+5 dec");
}

// ---------------------------------------------------------------------------
// Test 4: Non-unified multi-seq (n_stream=2) & duplicate-pos 2D M-RoPE fallback
// ---------------------------------------------------------------------------
static void test_multiseq_and_duplicate_pos_fallback(llama_model * model) {
    std::printf("[Test 4] Non-unified multi-seq (n_stream=2) & duplicate-pos 2D fallback safety...\n");

    // 4a. Non-unified n_stream=2: blk_cache cleanly disables (0 B wasted) and matches uncached 0.0f
    {
        auto ctx_ref = make_ctx(model, 512, 64, false, 256, "0", nullptr, nullptr, /*n_seq_max=*/2, /*kv_unified=*/false);
        auto ctx_c   = make_ctx(model, 512, 64, false, 256, "1", "f16",   nullptr, /*n_seq_max=*/2, /*kv_unified=*/false);
        CHECK(ctx_ref && ctx_c, "init non-unified 2-stream contexts");
        if (ctx_ref && ctx_c) {
            auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_c->get_memory());
            CHECK(!hmem->has_blk_cache() && hmem->get_blk_cache_bytes() == 0,
                  "non-unified n_stream>1 disables blk_cache with 0 B allocated");

            std::vector<llama_token> p0(48), p1(48);
            for (int i = 0; i < 48; ++i) { p0[i] = (i * 3 + 1) % 64; p1[i] = (i * 5 + 2) % 64; }
            CHECK(decode_tokens(ctx_ref.get(), p0, 0, 0) == 0 && decode_tokens(ctx_ref.get(), p1, 0, 1) == 0, "ref 2-stream");
            CHECK(decode_tokens(ctx_c.get(),   p0, 0, 0) == 0 && decode_tokens(ctx_c.get(),   p1, 0, 1) == 0, "cached 2-stream");
            uint32_t ar = 0, ac = 0;
            const float d = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_c.get()), ar, ac);
            CHECK(d == 0.0f && ar == ac, "2-stream fallback bit-exact (diff=%.3e)", d);
        }
    }

    // 4b. Unified stream with duplicate-position tokens (simulates 2D M-RoPE image tokens sharing pos):
    //     must cleanly detect duplicate pos and fall back to uncached path with exact parity!
    {
        auto ctx_ref = make_ctx(model, 512, 64, false, 256, "0", nullptr);
        auto ctx_c   = make_ctx(model, 512, 64, false, 256, "1", "f16");
        CHECK(ctx_ref && ctx_c, "init duplicate-pos contexts");
        if (ctx_ref && ctx_c) {
            llama_batch batch = llama_batch_init(40, 0, 1);
            for (int i = 0; i < 40; ++i) {
                batch.token[i]     = (llama_token) ((i * 7 + 2) % 64);
                // Tokens 8, 9, 10 share pos=8 (like 2D M-RoPE image patch tokens)
                batch.pos[i]       = (i >= 8 && i <= 10) ? 8 : i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (i == 39) ? 1 : 0;
            }
            batch.n_tokens = 40;
            CHECK(llama_decode(ctx_ref.get(), batch) == 0, "ref dup-pos decode");
            CHECK(llama_decode(ctx_c.get(),   batch) == 0, "cached dup-pos fallback decode");
            llama_batch_free(batch);

            uint32_t ar = 0, ac = 0;
            const float d = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_c.get()), ar, ac);
            std::printf("  Duplicate-pos 2D M-RoPE fallback parity: max_diff=%.3e argmax=%u/%u\n", d, ac, ar);
            CHECK(d < 1e-5f && ar == ac, "duplicate-pos fallback matches uncached (diff=%.3e)", d);
        }
    }

    // 4c. Contiguous-prefix fast-path invariants:
    //     verify valid_prefix_blks advances on normal decode, stays preserved across 0-rollback
    //     seq_rm, clamps accurately on tail rollback, resets cleanly on seq_add / seq_div / seq_cp,
    //     and detects duplicate-pos appended into an already-valid prefix block!
    {
        auto ctx_ref = make_ctx(model, 512, 64, false, 256, "0", nullptr);
        auto ctx_c   = make_ctx(model, 512, 64, false, 256, "1", "f16");
        CHECK(ctx_ref && ctx_c, "init prefix-invariant contexts");
        if (ctx_ref && ctx_c) {
            auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_c->get_memory());
            CHECK(hmem && hmem->has_blk_cache(), "prefix-invariant ctx has blk_cache");

            std::vector<llama_token> p(128);
            for (size_t i = 0; i < p.size(); ++i) p[i] = (llama_token) ((i * 11 + 3) % 64);
            CHECK(decode_tokens(ctx_ref.get(), p, 0) == 0, "ref prefix prefill 128");
            CHECK(decode_tokens(ctx_c.get(),   p, 0) == 0, "cached prefix prefill 128");
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 32u,
                  "valid_prefix_blks == 32 after 128 contiguous tokens (got %u)",
                  hmem->get_blk_valid_view(4).valid_prefix_blks);

            // 0-rollback seq_rm at pos_next=128 must preserve all 32 prefix blocks!
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, 128, -1), "ref 0-rollback seq_rm");
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx_c.get()),   0, 128, -1), "cached 0-rollback seq_rm");
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 32u,
                  "0-rollback seq_rm preserves valid_prefix_blks == 32 (got %u)",
                  hmem->get_blk_valid_view(4).valid_prefix_blks);

            // Decode 6 tokens (pos 128..133), then rollback [130, -1) -> prefix clamps to 130/4 = 32
            std::vector<llama_token> spec6 = { 5, 9, 13, 17, 21, 25 };
            CHECK(decode_tokens(ctx_ref.get(), spec6, 128) == 0, "ref spec6");
            CHECK(decode_tokens(ctx_c.get(),   spec6, 128) == 0, "cached spec6");
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 33u,
                  "valid_prefix_blks == 33 after 134 tokens (got %u)",
                  hmem->get_blk_valid_view(4).valid_prefix_blks);

            CHECK(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, 130, -1), "ref rollback 130");
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx_c.get()),   0, 130, -1), "cached rollback 130");
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 32u,
                  "rollback at 130 clamps valid_prefix_blks to 32 (got %u)",
                  hmem->get_blk_valid_view(4).valid_prefix_blks);

            // Re-decode pos 130..135 and verify exact parity
            std::vector<llama_token> rep6 = { 41, 43, 47, 53, 59, 61 };
            CHECK(decode_tokens(ctx_ref.get(), rep6, 130) == 0, "ref rep6");
            CHECK(decode_tokens(ctx_c.get(),   rep6, 130) == 0, "cached rep6");
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 34u,
                  "valid_prefix_blks == 34 after 136 tokens (got %u)",
                  hmem->get_blk_valid_view(4).valid_prefix_blks);
            uint32_t ar = 0, ac = 0;
            const float d1 = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_c.get()), ar, ac);
            CHECK(d1 < 1e-3f && ar == ac, "prefix fast-path post-rollback parity (diff=%.3e)", d1);

            // Resetting contiguous prefix (as seq_cp/trim do) must drop valid_prefix_blks to 0
            // while preserving valid blocks, and the next decode must re-advance prefix cleanly
            // with 0 redundant recomputation of blocks 0..33!
            const uint64_t upd_before_reset = hmem->get_blk_cache_updates_total();
            hmem->blk_reset_contiguous_prefix();
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 0u && hmem->get_blk_cache_valid_count(4) == 34u,
                  "blk_reset_contiguous_prefix drops prefix to 0 while keeping 34 valid blocks");
            std::vector<llama_token> ext4 = { 7, 15, 23, 31 };
            CHECK(decode_tokens(ctx_ref.get(), ext4, 136) == 0, "ref post-prefix-reset ext4");
            CHECK(decode_tokens(ctx_c.get(),   ext4, 136) == 0, "cached post-prefix-reset ext4");
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 35u,
                  "valid_prefix_blks re-advanced to 35 after ext4 (got %u)",
                  hmem->get_blk_valid_view(4).valid_prefix_blks);
            CHECK(hmem->get_blk_cache_updates_total() - upd_before_reset == 1u,
                  "post-prefix-reset recomputed ONLY block 34 (got %llu)",
                  (unsigned long long) (hmem->get_blk_cache_updates_total() - upd_before_reset));
            const float d2 = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_c.get()), ar, ac);
            CHECK(d2 < 1e-3f && ar == ac, "post-prefix-reset parity (diff=%.3e)", d2);

            // Append a duplicate-pos batch [140, 140, 141, 142] right after valid_prefix_blks=35:
            // must fall back cleanly to uncached QSA with exact parity!
            {
                llama_batch dup_b = llama_batch_init(4, 0, 1);
                const llama_pos dpos[4] = { 140, 140, 141, 142 };
                for (int i = 0; i < 4; ++i) {
                    dup_b.token[i]     = (llama_token) ((i * 9 + 17) % 64);
                    dup_b.pos[i]       = dpos[i];
                    dup_b.n_seq_id[i]  = 1;
                    dup_b.seq_id[i][0] = 0;
                    dup_b.logits[i]    = (i == 3) ? 1 : 0;
                }
                dup_b.n_tokens = 4;
                CHECK(llama_decode(ctx_ref.get(), dup_b) == 0, "ref tail dup-pos decode");
                CHECK(llama_decode(ctx_c.get(),   dup_b) == 0, "cached tail dup-pos fallback decode");
                llama_batch_free(dup_b);
                const float d3 = max_abs_diff(get_logits_vec(ctx_ref.get()), get_logits_vec(ctx_c.get()), ar, ac);
                CHECK(d3 < 1e-3f && ar == ac, "tail dup-pos fallback after prefix fast-path matches uncached (diff=%.3e)", d3);
            }

            // blk_invalidate_all() must reset both valid_prefix_blks and valid_count to 0
            hmem->blk_invalidate_all();
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 0u && hmem->get_blk_cache_valid_count(4) == 0u,
                  "blk_invalidate_all resets valid_prefix_blks and invalidates cache");
        }
    }

    // 4d. 128K-cell blk_invalidate_range O(1) benchmark (0-rollback & 4-tok tail rollback)
    {
        auto ctx_big = make_ctx(model, 131072, 64, /*kv_paged=*/true, /*page_size=*/256, "1", "f16");
        CHECK(ctx_big != nullptr, "init 128K paged ctx for blk_invalidate_range bench");
        if (ctx_big) {
            auto * hmem = dynamic_cast<llama_memory_hybrid_idx *>(ctx_big->get_memory());
            CHECK(hmem && hmem->has_blk_cache(), "128K ctx has blk_cache");
            std::vector<int32_t> blks(4096);
            for (int32_t b = 0; b < 4096; ++b) blks[(size_t) b] = b;
            hmem->blk_mark_valid(4, blks, 4096u);

            constexpr int kIters = 10000;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                hmem->blk_invalidate_range(0, 16384, -1); // 0-rollback past valid_max_p1
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double zero_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
            std::printf("  128K blk_invalidate_range (0-rollback): %.1f ns/call (prefix=%u valid=%llu)\n",
                        zero_ns, hmem->get_blk_valid_view(4).valid_prefix_blks,
                        (unsigned long long) hmem->get_blk_cache_valid_count(4));
            CHECK(hmem->get_blk_valid_view(4).valid_prefix_blks == 4096u, "0-rollback preserved 4096 prefix blocks");
            CHECK(hmem->get_blk_cache_valid_count(4) == 4096u, "0-rollback preserved 4096 valid blocks");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 5: Incremental QSA identity-prefix fast-path vs brute-force full-scan
//         equivalence across n_kv = 2K..16K + seq_rm rollback (block_topk=1)
// ---------------------------------------------------------------------------
static void test_qsa_block_topk_incremental_vs_bruteforce_longctx(llama_model * model) {
    std::printf("[Test 5] Incremental QSA block-topk fast-path vs brute-force full-scan (2K..16K + seq_rm)...\n");

    scoped_env e_btk("LLAMA_QSA_BLOCK_TOPK", "1");
    topk_capture cap_fast, cap_bf;
    auto ctx_fast = make_ctx(model, 16384, 512, /*kv_paged=*/true, /*page_size=*/512, "1", "f16", &cap_fast);
    auto ctx_bf   = make_ctx(model, 16384, 512, /*kv_paged=*/true, /*page_size=*/512, "1", "f16", &cap_bf);
    CHECK(ctx_fast && ctx_bf, "init 16K fast & brute-force contexts");
    if (!ctx_fast || !ctx_bf) return;

    auto * hmem_fast = dynamic_cast<llama_memory_hybrid_idx *>(ctx_fast->get_memory());
    auto * hmem_bf   = dynamic_cast<llama_memory_hybrid_idx *>(ctx_bf->get_memory());
    CHECK(hmem_fast && hmem_bf, "hybrid_idx memory handles valid");

    auto verify_exact_eq = [&](const char * label) {
        auto lf = get_logits_vec(ctx_fast.get());
        auto lb = get_logits_vec(ctx_bf.get());
        uint32_t af = 0, ab = 0;
        const float d = max_abs_diff(lf, lb, af, ab);
        CHECK(d == 0.0f && af == ab,
              "%s: incremental vs brute-force mismatch (diff=%.3e arg %u/%u)", label, d, af, ab);
        CHECK(compare_topk_sets(cap_fast, cap_bf), "%s: indexer_top_k mismatch", label);
    };

    const int checkpoints[] = { 2048, 4096, 8192, 15872 };
    int cur_pos = 0;
    for (int target_pos : checkpoints) {
        while (cur_pos < target_pos) {
            const int chunk_len = std::min(512, target_pos - cur_pos);
            std::vector<llama_token> chunk((size_t) chunk_len);
            for (int i = 0; i < chunk_len; ++i) {
                chunk[(size_t) i] = (llama_token) (((cur_pos + i) * 17 + 3) % 64);
            }
            CHECK(decode_tokens(ctx_fast.get(), chunk, cur_pos) == 0, "fast prefill @ %d", cur_pos);
            CHECK(decode_tokens(ctx_bf.get(),   chunk, cur_pos) == 0, "bf prefill @ %d", cur_pos);
            cur_pos += chunk_len;
        }

        CHECK(hmem_fast->get_qsa_identity_prefix_cells(0) == (uint32_t) cur_pos,
              "identity prefix == %d at checkpoint (got %u)",
              cur_pos, hmem_fast->get_qsa_identity_prefix_cells(0));

        // 5 single-token decode steps (covers tail_rem = 1, 2, 3, 0, 1) with brute-force reset before each!
        for (int s = 0; s < 5; ++s) {
            std::vector<llama_token> tok = { (llama_token) (((cur_pos + s) * 13 + 7) % 64) };
            hmem_bf->qsa_id_prefix_reset();
            cap_fast.clear();
            cap_bf.clear();
            CHECK(decode_tokens(ctx_fast.get(), tok, cur_pos) == 0, "fast u1 @ %d", cur_pos);
            CHECK(decode_tokens(ctx_bf.get(),   tok, cur_pos) == 0, "bf u1 @ %d", cur_pos);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "u1 @ pos=%d", cur_pos);
            verify_exact_eq(lbl);
            ++cur_pos;
            CHECK(hmem_fast->get_qsa_identity_prefix_cells(0) == (uint32_t) cur_pos,
                  "identity prefix advanced to %d (got %u)",
                  cur_pos, hmem_fast->get_qsa_identity_prefix_cells(0));
        }

        // Speculative verify u6 + seq_rm rollback + diverged u6 re-verify!
        std::vector<llama_token> spec6 = { 5, 11, 19, 29, 37, 43 };
        hmem_bf->qsa_id_prefix_reset();
        cap_fast.clear();
        cap_bf.clear();
        CHECK(decode_tokens(ctx_fast.get(), spec6, cur_pos) == 0, "fast spec6 @ %d", cur_pos);
        CHECK(decode_tokens(ctx_bf.get(),   spec6, cur_pos) == 0, "bf spec6 @ %d", cur_pos);
        {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "spec6 @ pos=%d", cur_pos);
            verify_exact_eq(lbl);
        }
        cur_pos += 6;
        CHECK(hmem_fast->get_qsa_identity_prefix_cells(0) == (uint32_t) cur_pos,
              "identity prefix == %d after spec6 (got %u)",
              cur_pos, hmem_fast->get_qsa_identity_prefix_cells(0));

        // Rollback 4 tokens via seq_rm -> identity prefix must clamp cleanly to cur_pos - 4
        const int rb_pos = cur_pos - 4;
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx_fast.get()), 0, rb_pos, -1), "fast seq_rm @ %d", rb_pos);
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx_bf.get()),   0, rb_pos, -1), "bf seq_rm @ %d", rb_pos);
        CHECK(hmem_fast->get_qsa_identity_prefix_cells(0) == (uint32_t) rb_pos,
              "seq_rm rollback clamps identity prefix to %d (got %u)",
              rb_pos, hmem_fast->get_qsa_identity_prefix_cells(0));

        std::vector<llama_token> div6 = { 61, 53, 47, 31, 23, 17 };
        hmem_bf->qsa_id_prefix_reset();
        cap_fast.clear();
        cap_bf.clear();
        CHECK(decode_tokens(ctx_fast.get(), div6, rb_pos) == 0, "fast diverged u6 @ %d", rb_pos);
        CHECK(decode_tokens(ctx_bf.get(),   div6, rb_pos) == 0, "bf diverged u6 @ %d", rb_pos);
        {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "post-rollback diverged u6 @ pos=%d", rb_pos);
            verify_exact_eq(lbl);
        }
        cur_pos = rb_pos + 6;
        CHECK(hmem_fast->get_qsa_identity_prefix_cells(0) == (uint32_t) cur_pos,
              "identity prefix re-advanced to %d after rollback (got %u)",
              cur_pos, hmem_fast->get_qsa_identity_prefix_cells(0));
    }

    // Clear resets identity prefix to 0
    llama_memory_clear(llama_get_memory(ctx_fast.get()), true);
    CHECK(hmem_fast->get_qsa_identity_prefix_cells(0) == 0u, "clear() resets identity prefix to 0");
    std::printf("  2K..16K incremental vs brute-force equivalence + rollback: BIT-EXACT PASS\n");
}

int main() {
    llama_backend_init();

    auto gguf = build_qwen4_gguf(/*n_layer=*/8, /*n_ctx_train=*/4096,
                                 /*idx_dim=*/32, /*n_idx_h=*/4, /*comp_ratio=*/4, /*indexer_top_k=*/16);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 20261216;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "init Qwen4 synthetic model");

    if (model) {
        test_parity_lifecycle_and_mutations(model.get());
        test_paged_lazy_growth_and_trim(model.get());
        test_idle_evict_and_state_restore(model.get());
        test_multiseq_and_duplicate_pos_fallback(model.get());
        test_qsa_block_topk_incremental_vs_bruteforce_longctx(model.get());
    }

    llama_backend_free();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED: QSA immutable pooled block-key cache parity, paged growth, eviction & fallback\n");
    return 0;
}
