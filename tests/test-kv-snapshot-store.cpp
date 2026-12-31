// Host C++ unit tests for llama_kv_snapshot_store:
//   1. Bit-exact save/restore round-trip on a synthetic Qwen4 Hybrid model
//      (Full-Attn + GDN recurrent + QSA Indexer-K + pooled block-key cache),
//      verifying 0.000e+00 logit diff after restore across fresh contexts and
//      re-opened store instances.
//   2. Strict LRU eviction under tight byte budget & entry cap (oldest evicted,
//      MRU load refreshes recency, total_bytes <= max_bytes, oversized snapshot
//      refused without evicting valid entries).
//   3. Strict compatibility fingerprint rejection (model_id, n_ctx, type_k,
//      type_v, format_ver, and expected_tokens mismatch).
//   4. Crash-safety & security: orphan .tmp and untracked snap_*.bin sweep on
//      open, corrupt/truncated snapshot & corrupt index.bin rejection + cleanup,
//      symlink & path-traversal rejection, and clear_all().

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-snapshot-store.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                                       \
        }                                                                                       \
    } while (0)

// These fixtures request one output row. Keep its actual width for comparisons.
static std::vector<float> last_logits(llama_context * ctx) {
    if (!ctx) {
        return {};
    }
    const int32_t width = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * values = llama_get_logits_ith(ctx, -1);
    if (!values || width <= 0) {
        return {};
    }
    return std::vector<float>(values, values + width);
}

static bool finite_logits(const std::vector<float> & values) {
    return !values.empty() && std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    // std::max can silently discard NaNs, including the result of Inf - Inf.
    if (a.size() != b.size() || !finite_logits(a) || !finite_logits(b)) {
        return std::numeric_limits<float>::infinity();
    }
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

static void test_logit_comparison() {
    CHECK(max_abs_diff({1, -2}, {1, -2}) == 0.0f && max_abs_diff({1, -2}, {1, 3}) == 5.0f,
          "logit comparison preserves finite differences");
    CHECK(std::isinf(max_abs_diff({}, {})) && std::isinf(max_abs_diff({1}, {1, 2})) &&
          std::isinf(max_abs_diff({1, 2}, {1})), "reject empty and mismatched logit vectors");
    const float inf = std::numeric_limits<float>::infinity();
    for (float x : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
        CHECK(std::isinf(max_abs_diff({1, x}, {1, x})) && std::isinf(max_abs_diff({1, x}, {1, 0})) &&
              std::isinf(max_abs_diff({1, 0}, {1, x})), "reject non-finite logits on either side");
    }
}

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
        // Qwen4 stores -exp(A_log) in ssm_a. A positive recurrent gate
        // amplifies state until the long paged prefill overflows.
        const char * field = std::strrchr(t->name, '.');
        const bool is_decay = field && std::strcmp(field, ".ssm_a") == 0;
        for (size_t i = 0; i < n; ++i) {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            const float r = (float) ((int32_t) (seed >> 33) % 1000) / 1000.0f;
            f[i] = is_norm ? (1.0f + 0.02f * r) : (0.04f * r);
            if (is_decay) {
                f[i] = -0.01f - 0.04f * r;
            }
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
}

static gguf_context_ptr build_qwen4_hybrid_gguf(uint32_t n_ctx_train = 4096) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, ret.get());

    const uint32_t n_vocab     = 64;
    const uint32_t n_layer     = 4; // 3 GDN + 1 Full-Attn+QSA
    const uint32_t n_embd      = 64;
    const uint32_t n_head      = 2;
    const uint32_t n_head_kv   = 2;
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
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(32));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));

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

struct temp_dir_guard {
    std::filesystem::path path;
    explicit temp_dir_guard(const char * tag) {
        std::error_code ec;
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path(ec) /
               (std::string("llama_kv_snap_test_") + tag + "_" + std::to_string((long long) now_ns));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~temp_dir_guard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

static llama_context_ptr make_qwen4_ctx(
        llama_model * model,
        uint32_t      n_ctx,
        ggml_type     type_k = GGML_TYPE_F16,
        ggml_type     type_v = GGML_TYPE_F16) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = 256;
    cp.n_ubatch        = 256;
    cp.n_seq_max       = 1;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = type_k;
    cp.type_v          = type_v;
    cp.kv_paged        = false;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

static std::vector<llama_token> make_prompt(size_t n, uint32_t salt) {
    std::vector<llama_token> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = (llama_token) (((i * 23 + salt * 13 + 7)) % 64);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Test 1: Bit-exact Qwen4 Hybrid (Full-Attn + GDN + QSA Indexer-K) round-trip
// ---------------------------------------------------------------------------
static void test_qwen4_hybrid_roundtrip(llama_model * model) {
    std::printf("[Test 1] Qwen4 Hybrid (Full-Attn + GDN + QSA Indexer-K) bit-exact save/restore...\n");
    temp_dir_guard dir("roundtrip");

    const std::vector<llama_token> prefix = make_prompt(64, 1); // > dense_limit=19 -> exercises QSA + blk cache
    const std::vector<llama_token> suffix = make_prompt(8, 99);

    auto ctx_ref = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
    CHECK(ctx_ref != nullptr, "init ref ctx");
    if (!ctx_ref) return;

    CHECK(decode_tokens(ctx_ref.get(), prefix, 0) == 0, "ref decode prefix");

    const auto spec = llama_kv_snapshot_store::make_spec(ctx_ref.get(), "qwen4-test-v1", GGML_TYPE_F16, GGML_TYPE_F16);
    std::string key;
    uint64_t saved_bytes = 0;

    {
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open(), "store opened");
        CHECK(store.save_session_snapshot(ctx_ref.get(), 0, prefix.data(), prefix.size(), spec, &key, &saved_bytes),
              "save_session_snapshot succeeded");
        CHECK(key.size() == 64 && saved_bytes > 0, "valid key & size (%llu B)", (unsigned long long) saved_bytes);
        CHECK(store.has_snapshot(key, spec), "has_snapshot true immediately after save");
    }

    // Continue decoding suffix on reference context to obtain ground-truth logits.
    CHECK(decode_tokens(ctx_ref.get(), suffix, (int) prefix.size()) == 0, "ref decode suffix");
    const auto ref_copy = last_logits(ctx_ref.get());

    // Re-open store from disk and restore into a brand-new context.
    {
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open(), "reopened store");
        CHECK(store.has_snapshot(key, spec), "snapshot persisted across store reopen");

        auto ctx_restored = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
        CHECK(ctx_restored != nullptr, "init restored ctx");
        if (!ctx_restored) return;

        std::vector<llama_token> restored_tokens;
        const bool ok = store.load_session_snapshot(
                ctx_restored.get(), 0, key, spec, &restored_tokens, prefix.data(), prefix.size());
        CHECK(ok, "load_session_snapshot succeeded");
        CHECK(restored_tokens == prefix, "restored token sequence matches prefix");

        const auto st = store.stats();
        CHECK(st.hits == 1 && st.misses == 0 && st.entry_count == 1 && st.total_bytes == saved_bytes,
              "stats after load hit (hits=%llu misses=%llu entries=%zu bytes=%llu)",
              (unsigned long long) st.hits, (unsigned long long) st.misses,
              st.entry_count, (unsigned long long) st.total_bytes);

        CHECK(decode_tokens(ctx_restored.get(), suffix, (int) prefix.size()) == 0, "restored decode suffix");
        const float max_diff = max_abs_diff(ref_copy, last_logits(ctx_restored.get()));
        std::printf("  Qwen4 Hybrid restore vs fresh prefill: max_diff=%.3e (saved=%llu B)\n",
                    max_diff, (unsigned long long) saved_bytes);
        CHECK(max_diff == 0.0f, "bit-exact restore max_diff=%.3e", max_diff);
    }
}

// ---------------------------------------------------------------------------
// Test 2: Strict LRU eviction under tight byte budget & entry cap
// ---------------------------------------------------------------------------
static void test_lru_eviction(llama_model * model) {
    std::printf("[Test 2] Strict LRU byte budget & entry cap eviction...\n");
    temp_dir_guard dir("lru");

    auto ctx = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
    CHECK(ctx != nullptr, "init lru ctx");
    if (!ctx) return;

    const auto spec = llama_kv_snapshot_store::make_spec(ctx.get(), "qwen4-lru", GGML_TYPE_F16, GGML_TYPE_F16);

    // Measure exact size of one 40-token snapshot.
    const auto p1 = make_prompt(40, 1);
    const auto p2 = make_prompt(40, 2);
    const auto p3 = make_prompt(40, 3);
    const auto p4 = make_prompt(40, 4);

    CHECK(decode_tokens(ctx.get(), p1, 0) == 0, "decode p1");
    uint64_t one_snap_bytes = 0;
    {
        temp_dir_guard probe_dir("lru_probe");
        llama_kv_snapshot_store_config pcfg;
        pcfg.snapshot_dir = probe_dir.path.string();
        pcfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        llama_kv_snapshot_store pstore(pcfg);
        CHECK(pstore.save_session_snapshot(ctx.get(), 0, p1.data(), p1.size(), spec, nullptr, &one_snap_bytes),
              "probe save");
    }
    CHECK(one_snap_bytes > 0, "measured snapshot size=%llu B", (unsigned long long) one_snap_bytes);

    // Budget fits at most 2 snapshots (2.4x one snapshot), max_entries = 8.
    llama_kv_snapshot_store_config cfg;
    cfg.snapshot_dir = dir.path.string();
    cfg.max_bytes    = one_snap_bytes * 2u + one_snap_bytes / 2u;
    cfg.max_entries  = 8;
    llama_kv_snapshot_store store(cfg);
    CHECK(store.is_open(), "lru store open");

    std::string k1, k2, k3;
    CHECK(store.save_session_snapshot(ctx.get(), 0, p1.data(), p1.size(), spec, &k1), "save k1");

    llama_memory_clear(llama_get_memory(ctx.get()), true);
    CHECK(decode_tokens(ctx.get(), p2, 0) == 0, "decode p2");
    CHECK(store.save_session_snapshot(ctx.get(), 0, p2.data(), p2.size(), spec, &k2), "save k2");

    // Touch k1 via load so k2 becomes the LRU victim and k1 becomes MRU!
    CHECK(store.load_session_snapshot(ctx.get(), 0, k1, spec, nullptr, p1.data(), p1.size()), "load k1 to refresh MRU");

    // Save k3 -> must evict k2 (LRU) and retain k1 (MRU) + k3!
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    CHECK(decode_tokens(ctx.get(), p3, 0) == 0, "decode p3");
    CHECK(store.save_session_snapshot(ctx.get(), 0, p3.data(), p3.size(), spec, &k3), "save k3");

    CHECK(store.has_snapshot(k1, spec), "k1 retained (refreshed MRU)");
    CHECK(!store.has_snapshot(k2, spec), "k2 evicted (oldest LRU)");
    CHECK(store.has_snapshot(k3, spec), "k3 retained (newest)");

    const auto st = store.stats();
    CHECK(st.entry_count == 2 && st.total_bytes <= cfg.max_bytes && st.evictions == 1,
          "post-evict stats (entries=%zu bytes=%llu/%llu evictions=%llu)",
          st.entry_count, (unsigned long long) st.total_bytes, (unsigned long long) cfg.max_bytes,
          (unsigned long long) st.evictions);

    // Explicitly tighten budget via evict_to_budget(max_entries=1) -> evicts k1, keeps k3.
    const size_t n_ev = store.evict_to_budget(cfg.max_bytes, 1);
    CHECK(n_ev == 1 && !store.has_snapshot(k1, spec) && store.has_snapshot(k3, spec),
          "evict_to_budget(max_entries=1) evicted k1 and kept k3");

    // Tight tiny-budget store must refuse oversized snapshot WITHOUT evicting existing valid entries.
    {
        temp_dir_guard tight_dir("lru_oversize");
        llama_kv_snapshot_store_config tcfg;
        tcfg.snapshot_dir = tight_dir.path.string();
        tcfg.max_bytes    = one_snap_bytes / 2u; // smaller than a single snapshot
        tcfg.max_entries  = 4;
        llama_kv_snapshot_store tstore(tcfg);
        CHECK(!tstore.save_session_snapshot(ctx.get(), 0, p4.data(), p4.size(), spec),
              "oversized snapshot cleanly refused");
        CHECK(tstore.stats().entry_count == 0 && tstore.stats().total_bytes == 0,
              "oversized refusal leaves store clean");
    }
}

// ---------------------------------------------------------------------------
// Test 3: Fingerprint mismatch rejection (model_id, n_ctx, type_k, type_v, tokens)
// ---------------------------------------------------------------------------
static void test_fingerprint_mismatch(llama_model * model) {
    std::printf("[Test 3] Compatibility fingerprint mismatch rejection...\n");
    temp_dir_guard dir("mismatch");

    auto ctx = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
    CHECK(ctx != nullptr, "init mismatch ctx");
    if (!ctx) return;

    const auto p = make_prompt(32, 7);
    CHECK(decode_tokens(ctx.get(), p, 0) == 0, "decode p");

    const auto spec_ok = llama_kv_snapshot_store::make_spec(ctx.get(), "model-A-q2k", GGML_TYPE_F16, GGML_TYPE_F16);
    llama_kv_snapshot_store_config cfg;
    cfg.snapshot_dir = dir.path.string();
    llama_kv_snapshot_store store(cfg);

    std::string key;
    CHECK(store.save_session_snapshot(ctx.get(), 0, p.data(), p.size(), spec_ok, &key), "save spec_ok");

    // Different model_id -> rejected even if caller passes the original key
    const auto spec_bad_model = llama_kv_snapshot_store::make_spec(ctx.get(), "model-B-q40", GGML_TYPE_F16, GGML_TYPE_F16);
    CHECK(!store.has_snapshot(key, spec_bad_model), "has_snapshot rejects model mismatch");
    CHECK(!store.load_session_snapshot(ctx.get(), 0, key, spec_bad_model), "load rejects model mismatch");

    // Different type_k / type_v -> rejected
    const auto spec_bad_kv = llama_kv_snapshot_store::make_spec(ctx.get(), "model-A-q2k", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    CHECK(!store.has_snapshot(key, spec_bad_kv), "has_snapshot rejects KV quant mismatch");
    CHECK(!store.load_session_snapshot(ctx.get(), 0, key, spec_bad_kv), "load rejects KV quant mismatch");

    // Different n_ctx -> rejected
    auto spec_bad_ctx = spec_ok;
    spec_bad_ctx.n_ctx = 1024;
    CHECK(!store.has_snapshot(key, spec_bad_ctx), "has_snapshot rejects n_ctx mismatch");
    CHECK(!store.load_session_snapshot(ctx.get(), 0, key, spec_bad_ctx), "load rejects n_ctx mismatch");

    // Different expected_tokens -> rejected upfront without touching or removing valid snapshot
    auto wrong_p = p;
    wrong_p[0] = (wrong_p[0] + 1) % 64;
    CHECK(!store.load_session_snapshot(ctx.get(), 0, key, spec_ok, nullptr, wrong_p.data(), wrong_p.size()),
          "load rejects wrong expected_tokens");

    // Original spec + tokens still loads cleanly after all mismatch checks (valid snapshot untouched).
    CHECK(store.has_snapshot(key, spec_ok), "valid snapshot untouched after mismatch checks");
    CHECK(store.load_session_snapshot(ctx.get(), 0, key, spec_ok, nullptr, p.data(), p.size()),
          "valid snapshot loads cleanly");
}

// ---------------------------------------------------------------------------
// Test 4: Crash safety, orphan .tmp sweep, corruption, symlink/path traversal, clear_all
// ---------------------------------------------------------------------------
static void test_safety_and_recovery(llama_model * model) {
    std::printf("[Test 4] Orphan .tmp sweep, corruption, symlink/traversal rejection & clear_all...\n");
    namespace fs = std::filesystem;
    temp_dir_guard dir("safety");

    auto ctx = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
    CHECK(ctx != nullptr, "init safety ctx");
    if (!ctx) return;

    const auto p = make_prompt(32, 42);
    CHECK(decode_tokens(ctx.get(), p, 0) == 0, "decode p");
    const auto spec = llama_kv_snapshot_store::make_spec(ctx.get(), "safety-model", GGML_TYPE_F16, GGML_TYPE_F16);

    // 4a. Orphan .tmp and untracked snap_*.bin are swept on open.
    const fs::path orphan_tmp  = dir.path / "snap_deadbeef.bin.tmp";
    const fs::path orphan_snap = dir.path / ("snap_" + std::string(64, 'a') + ".bin");
    {
        std::ofstream(orphan_tmp) << "partial";
        std::ofstream(orphan_snap) << "untracked";
    }

    std::string key;
    {
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open(), "safety store open");
        std::error_code ec;
        CHECK(!fs::exists(orphan_tmp, ec), "orphan .tmp removed on open");
        CHECK(!fs::exists(orphan_snap, ec), "untracked snap_*.bin removed on open");

        // Path traversal keys must be rejected.
        CHECK(!store.has_snapshot("../etc/passwd", spec), "traversal key rejected in has_snapshot");
        CHECK(!store.load_session_snapshot(ctx.get(), 0, "../../evil", spec), "traversal key rejected in load");
        CHECK(!store.remove_snapshot("../index.bin"), "traversal key rejected in remove");

        CHECK(store.save_session_snapshot(ctx.get(), 0, p.data(), p.size(), spec, &key), "save valid snapshot");
    }

    // 4b. Truncated snapshot file is detected, rejected, and cleaned up on load.
    {
        const fs::path snap_path = dir.path / ("snap_" + key + ".bin");
        {
            std::ofstream trunc(snap_path, std::ios::binary | std::ios::trunc);
            trunc << "TRUNCATED";
        }
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        llama_kv_snapshot_store store(cfg);
        // Reconcile on open detects size mismatch and drops corrupt entry.
        CHECK(!store.has_snapshot(key, spec), "truncated snapshot dropped on reopen");
        CHECK(store.stats().corrupt_removed >= 1 && store.stats().total_bytes == 0,
              "corrupt_removed incremented & total_bytes reset");
    }

    // 4c. Same-size corrupted payload (bad magic) is detected and cleaned up on load.
    {
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        llama_kv_snapshot_store store(cfg);
        uint64_t sz = 0;
        CHECK(store.save_session_snapshot(ctx.get(), 0, p.data(), p.size(), spec, &key, &sz), "save for bad-magic test");

        const fs::path snap_path = dir.path / ("snap_" + key + ".bin");
        {
            std::vector<char> junk((size_t) sz, '\x55');
            std::ofstream f(snap_path, std::ios::binary | std::ios::trunc);
            f.write(junk.data(), (std::streamsize) junk.size());
        }
        CHECK(!store.load_session_snapshot(ctx.get(), 0, key, spec), "bad-magic snapshot rejected");
        CHECK(!store.has_snapshot(key, spec), "bad-magic snapshot removed after failed load");
        std::error_code ec;
        CHECK(!fs::exists(snap_path, ec), "bad-magic file deleted from disk");
    }

    // 4d. Corrupt index.bin (bad checksum) recovers cleanly without crashing.
    {
        const fs::path idx_path = dir.path / "index.bin";
        {
            std::ofstream f(idx_path, std::ios::binary | std::ios::trunc);
            f << "MKVSIDX1CORRUPTED_GARBAGE_BYTES_012345678901234567890123456789";
        }
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open() && store.stats().entry_count == 0 && store.stats().total_bytes == 0,
              "corrupt index.bin safely recovered to empty store");
    }

#if !defined(_WIN32)
    // 4e. Symlink snapshot_dir and symlink snap_*.bin are strictly rejected.
    {
        temp_dir_guard target_dir("sym_target");
        const fs::path sym_dir = dir.path / "symlinked_root";
        std::error_code ec;
        fs::create_directory_symlink(target_dir.path, sym_dir, ec);
        if (!ec) {
            llama_kv_snapshot_store_config cfg;
            cfg.snapshot_dir = sym_dir.string();
            llama_kv_snapshot_store sym_store(cfg);
            CHECK(!sym_store.is_open(), "symlink snapshot_dir rejected");
        }
    }

    {
        temp_dir_guard outside_dir("sym_outside");
        const fs::path outside_file = outside_dir.path / "outside.bin";
        {
            llama_kv_snapshot_store_config cfg;
            cfg.snapshot_dir = dir.path.string();
            llama_kv_snapshot_store store(cfg);
            CHECK(store.save_session_snapshot(ctx.get(), 0, p.data(), p.size(), spec, &key), "save before symlink swap");
            const fs::path snap_path = dir.path / ("snap_" + key + ".bin");
            std::error_code ec;
            fs::rename(snap_path, outside_file, ec);
            fs::create_symlink(outside_file, snap_path, ec);
            if (!ec) {
                CHECK(!store.load_session_snapshot(ctx.get(), 0, key, spec), "symlinked snapshot file rejected on load");
                // Outside target file must NOT be deleted when rejecting a symlink!
                CHECK(fs::exists(outside_file, ec), "symlink target outside root was NOT deleted");
            }
            fs::remove(snap_path, ec);
        }
    }
#endif

    // 4f. clear_all() deletes everything and resets counters/bytes cleanly.
    {
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        llama_kv_snapshot_store store(cfg);
        CHECK(store.save_session_snapshot(ctx.get(), 0, p.data(), p.size(), spec, &key), "save before clear_all");
        CHECK(store.stats().entry_count == 1 && store.stats().total_bytes > 0, "pre-clear non-empty");
        store.clear_all();
        CHECK(store.stats().entry_count == 0 && store.stats().total_bytes == 0 && !store.has_snapshot(key, spec),
              "clear_all emptied store and deleted files");
    }
}

// ---------------------------------------------------------------------------
// Test 5: Review regressions — trailing-slash symlink root, .tmp symlink
//         rejection, UINT64_MAX budget overwrite, failed-save preserving
//         existing entries, and flash_attn/kv_unified/YaRN fingerprint bits.
// ---------------------------------------------------------------------------
static void test_review_regressions(llama_model * model) {
    std::printf("[Test 5] Review regressions (trailing-slash symlink, .tmp symlink, UINT64_MAX, write-before-evict, spec bits)...\n");
    namespace fs = std::filesystem;

    auto ctx = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
    CHECK(ctx != nullptr, "init regression ctx");
    if (!ctx) return;

    const auto p1 = make_prompt(32, 101);
    const auto p2 = make_prompt(32, 202);
    CHECK(decode_tokens(ctx.get(), p1, 0) == 0, "decode p1");
    const auto spec = llama_kv_snapshot_store::make_spec(ctx.get(), "reg-model", GGML_TYPE_F16, GGML_TYPE_F16);

    // 5a. flash_attn / kv_unified / YaRN differences produce distinct make_spec() fingerprints.
    {
        llama_context_params cp_no_fa = llama_context_default_params();
        cp_no_fa.n_ctx           = 512;
        cp_no_fa.n_batch         = 256;
        cp_no_fa.n_ubatch        = 256;
        cp_no_fa.n_seq_max       = 1;
        cp_no_fa.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp_no_fa.type_k          = GGML_TYPE_F16;
        cp_no_fa.type_v          = GGML_TYPE_F16;
        cp_no_fa.kv_paged        = false;
        llama_context_ptr ctx_no_fa(llama_init_from_model(model, cp_no_fa));
        CHECK(ctx_no_fa != nullptr, "init no-FA ctx");
        if (ctx_no_fa) {
            const auto spec_no_fa = llama_kv_snapshot_store::make_spec(
                    ctx_no_fa.get(), "reg-model", GGML_TYPE_F16, GGML_TYPE_F16);
            CHECK(spec_no_fa.model_fingerprint != spec.model_fingerprint,
                  "flash_attn toggle changes make_spec() fingerprint");
        }

        llama_context_params cp_yarn = llama_context_default_params();
        cp_yarn.n_ctx           = 512;
        cp_yarn.n_batch         = 256;
        cp_yarn.n_ubatch        = 256;
        cp_yarn.n_seq_max       = 1;
        cp_yarn.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp_yarn.type_k          = GGML_TYPE_F16;
        cp_yarn.type_v          = GGML_TYPE_F16;
        cp_yarn.kv_paged        = false;
        cp_yarn.yarn_ext_factor = 1.0f;
        cp_yarn.yarn_orig_ctx   = 2048;
        llama_context_ptr ctx_yarn(llama_init_from_model(model, cp_yarn));
        CHECK(ctx_yarn != nullptr, "init YaRN ctx");
        if (ctx_yarn) {
            const auto spec_yarn = llama_kv_snapshot_store::make_spec(
                    ctx_yarn.get(), "reg-model", GGML_TYPE_F16, GGML_TYPE_F16);
            CHECK(spec_yarn.model_fingerprint != spec.model_fingerprint,
                  "YaRN params change make_spec() fingerprint");
        }
    }

    // 5b. UINT64_MAX budget overwrite must NOT wrap around and wipe other valid entries.
    {
        temp_dir_guard dir("u64max");
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = (std::numeric_limits<uint64_t>::max)();
        cfg.max_entries  = 8;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open(), "u64max store open");

        std::string k1, k2;
        CHECK(store.save_session_snapshot(ctx.get(), 0, p1.data(), p1.size(), spec, &k1), "u64max save k1");

        llama_memory_clear(llama_get_memory(ctx.get()), true);
        CHECK(decode_tokens(ctx.get(), p2, 0) == 0, "u64max decode p2");
        CHECK(store.save_session_snapshot(ctx.get(), 0, p2.data(), p2.size(), spec, &k2), "u64max save k2");

        // Overwrite k1 under UINT64_MAX budget -> k2 MUST survive with 0 evictions!
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        CHECK(decode_tokens(ctx.get(), p1, 0) == 0, "u64max re-decode p1");
        CHECK(store.save_session_snapshot(ctx.get(), 0, p1.data(), p1.size(), spec), "u64max overwrite k1");
        CHECK(store.has_snapshot(k1, spec) && store.has_snapshot(k2, spec),
              "u64max overwrite preserved both k1 and k2");
        CHECK(store.stats().evictions == 0 && store.stats().entry_count == 2,
              "u64max overwrite had 0 evictions (got %llu)", (unsigned long long) store.stats().evictions);
    }

    // 5c. Failed save (oversized or write error) preserves existing cached entries (write-before-evict).
    {
        temp_dir_guard dir("wbe");
        // Measure size of a 32-token snapshot and set max_bytes to fit 32 tokens but reject 96 tokens.
        uint64_t sz32 = 0;
        {
            llama_kv_snapshot_store_config cfg;
            cfg.snapshot_dir = dir.path.string();
            cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
            cfg.max_entries  = 1;
            llama_kv_snapshot_store store(cfg);
            CHECK(store.save_session_snapshot(ctx.get(), 0, p1.data(), p1.size(), spec, nullptr, &sz32), "wbe measure sz32");
        }

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = sz32 + 1024u; // fits k1 (32 tok), rejects 96-tok snapshot
        cfg.max_entries  = 1;            // tight 1-slot cap: evict-before-write would lose k1!
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open(), "wbe store open");

        std::string k1;
        CHECK(store.save_session_snapshot(ctx.get(), 0, p1.data(), p1.size(), spec, &k1), "wbe save k1");

        // 1) Oversized new snapshot must fail WITHOUT evicting k1.
        const auto p_big = make_prompt(96, 303);
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        CHECK(decode_tokens(ctx.get(), p_big, 0) == 0, "wbe decode p_big");
        CHECK(!store.save_session_snapshot(ctx.get(), 0, p_big.data(), p_big.size(), spec),
              "wbe oversized p_big refused");
        CHECK(store.has_snapshot(k1, spec) && store.stats().entry_count == 1 && store.stats().evictions == 0,
              "wbe oversized save preserved k1 with 0 evictions");

        // 2) Restore small 32-token state, make dir read-only so llama_state_seq_save_file fails mid-write,
        //    and verify k1 is STILL preserved with 0 evictions.
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        CHECK(decode_tokens(ctx.get(), p2, 0) == 0, "wbe decode p2");
#if !defined(_WIN32)
        std::error_code ec;
        fs::permissions(dir.path, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace, ec);
        if (!ec) {
            const bool write_ok = store.save_session_snapshot(ctx.get(), 0, p2.data(), p2.size(), spec);
            fs::permissions(dir.path, fs::perms::owner_all, fs::perm_options::replace, ec);
            if (!write_ok) {
                CHECK(store.has_snapshot(k1, spec) && store.stats().entry_count == 1 && store.stats().evictions == 0,
                      "wbe write-error failed save preserved k1 with 0 evictions");
            }
        }
#endif
    }

#if !defined(_WIN32)
    // 5d. Trailing-slash symlink root directory MUST be rejected.
    {
        temp_dir_guard dir("trail_sym");
        temp_dir_guard target("trail_sym_target");
        const fs::path sym_dir = dir.path / "link_root";
        std::error_code ec;
        fs::create_directory_symlink(target.path, sym_dir, ec);
        if (!ec) {
            llama_kv_snapshot_store_config cfg1;
            cfg1.snapshot_dir = sym_dir.string() + "/";
            llama_kv_snapshot_store store1(cfg1);
            CHECK(!store1.is_open(), "trailing-slash symlink root rejected");

            llama_kv_snapshot_store_config cfg2;
            cfg2.snapshot_dir = sym_dir.string() + "///";
            llama_kv_snapshot_store store2(cfg2);
            CHECK(!store2.is_open(), "multi-trailing-slash symlink root rejected");
        }
    }

    // 5e. Pre-planted .tmp symlinks (stage.tmp, stage.tmp.tmp, bin.tmp) MUST be rejected
    //     without touching the external target or evicting existing entries.
    {
        temp_dir_guard dir("tmp_sym");
        temp_dir_guard outside("tmp_sym_outside");
        const fs::path target_file = outside.path / "sentinel.txt";
        {
            std::ofstream(target_file) << "DO_NOT_TOUCH";
        }

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 1;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open(), "tmp_sym store open");

        std::string k1;
        CHECK(store.save_session_snapshot(ctx.get(), 0, p1.data(), p1.size(), spec, &k1), "tmp_sym save k1");

        const std::string k2_expected = llama_kv_snapshot_store::compute_key(spec, p2.data(), p2.size());
        const std::vector<std::string> bad_names = {
            "snap_" + k2_expected + ".stage.tmp",
            "snap_" + k2_expected + ".stage.tmp.tmp",
            "snap_" + k2_expected + ".bin.tmp",
        };
        for (const auto & bad : bad_names) {
            const fs::path link_path = dir.path / bad;
            std::error_code ec;
            fs::create_symlink(target_file, link_path, ec);
            if (!ec) {
                CHECK(!store.save_session_snapshot(ctx.get(), 0, p2.data(), p2.size(), spec),
                      "symlinked %s rejected on save", bad.c_str());
                // Verify outside sentinel file untouched and k1 preserved!
                std::ifstream rf(target_file);
                std::string content;
                std::getline(rf, content);
                CHECK(content == "DO_NOT_TOUCH", "outside sentinel untouched for %s", bad.c_str());
                CHECK(store.has_snapshot(k1, spec), "existing k1 preserved after %s symlink rejection", bad.c_str());
                fs::remove(link_path, ec);
            }
        }
    }
#endif
}

static void set_env_var(const char * name, const char * val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static int decode_chunked(llama_context * ctx, const std::vector<llama_token> & toks, int pos0, llama_seq_id seq_id = 0, size_t chunk = 256) {
    for (size_t off = 0; off < toks.size(); off += chunk) {
        const size_t n = std::min(chunk, toks.size() - off);
        llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = toks[off + i];
            batch.pos[i]       = pos0 + (llama_pos) (off + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq_id;
            batch.logits[i]    = (off + i + 1 == toks.size()) ? 1 : 0;
        }
        batch.n_tokens = (int32_t) n;
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Test 6: Fast-IO parallel pread parity, paged KV reuse, multi-seq, truncation
// ---------------------------------------------------------------------------
static void test_fast_io_parity_and_paged_reuse(llama_model * model) {
    std::printf("[Test 6] Fast-IO parallel pread parity, paged KV reuse, multi-seq, and truncation rollback...\n");
    temp_dir_guard dir("fast_io");

    // 1. Paged KV restore parity across LLAMA_STATE_IO_THREADS=1 vs 4, cold grow,
    //    in-place reuse (A -> B), and large-to-small restore (B -> C).
    {
        auto make_paged_ctx = [&](uint32_t n_ctx) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = n_ctx;
            cp.n_batch         = 256;
            cp.n_ubatch        = 256;
            cp.n_seq_max       = 1;
            cp.n_threads       = 2;
            cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k          = GGML_TYPE_F16;
            cp.type_v          = GGML_TYPE_F16;
            cp.kv_paged        = true;
            return llama_context_ptr(llama_init_from_model(model, cp));
        };

        const auto pA = make_prompt(768, 11); // > 256-cell initial page -> triggers paged grow + >= 64 KiB parallel pread
        const auto pB = make_prompt(700, 29); // similar size -> in-place paged buffer reuse
        const auto pC = make_prompt(64,  47); // small -> restore after large
        const auto sfx = make_prompt(8, 101);

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 256ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 8;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open(), "fast_io store open");

        auto save_and_ref = [&](const std::vector<llama_token> & p, std::string & out_key, std::vector<float> & out_logits) {
            auto ctx = make_paged_ctx(2048);
            CHECK(ctx != nullptr, "init paged ref ctx");
            if (!ctx) return;
            CHECK(decode_chunked(ctx.get(), p, 0) == 0, "ref decode %zu tokens", p.size());
            const auto spec = llama_kv_snapshot_store::make_spec(ctx.get(), "qwen4-paged-fastio", GGML_TYPE_F16, GGML_TYPE_F16);
            uint64_t bytes = 0;
            CHECK(store.save_session_snapshot(ctx.get(), 0, p.data(), p.size(), spec, &out_key, &bytes),
                  "save paged snapshot (%zu toks)", p.size());
            CHECK(decode_chunked(ctx.get(), sfx, (int) p.size()) == 0, "ref suffix decode");
            out_logits = last_logits(ctx.get());
        };

        std::string kA, kB, kC;
        std::vector<float> refA, refB, refC;
        save_and_ref(pA, kA, refA);
        save_and_ref(pB, kB, refB);
        save_and_ref(pC, kC, refC);

        // Cold paged restore with LLAMA_STATE_IO_THREADS=1
        {
            set_env_var("LLAMA_STATE_IO_THREADS", "1");
            auto ctx = make_paged_ctx(2048);
            const auto spec = llama_kv_snapshot_store::make_spec(ctx.get(), "qwen4-paged-fastio", GGML_TYPE_F16, GGML_TYPE_F16);
            std::vector<llama_token> loaded;
            CHECK(store.load_session_snapshot(ctx.get(), 0, kA, spec, &loaded, pA.data(), pA.size()), "load A (T=1)");
            CHECK(loaded == pA, "tokens A match (T=1)");
            CHECK(decode_chunked(ctx.get(), sfx, (int) pA.size()) == 0, "suffix decode A (T=1)");
            const float diff = max_abs_diff(refA, last_logits(ctx.get()));
            CHECK(diff == 0.0f, "bit-exact A (T=1) max_diff=%g", diff);
        }

        // Cold paged restore with LLAMA_STATE_IO_THREADS=4 -> then in-place reuse B -> then small C
        {
            set_env_var("LLAMA_STATE_IO_THREADS", "4");
            auto ctx = make_paged_ctx(2048);
            const auto spec = llama_kv_snapshot_store::make_spec(ctx.get(), "qwen4-paged-fastio", GGML_TYPE_F16, GGML_TYPE_F16);
            std::vector<llama_token> loaded;

            CHECK(store.load_session_snapshot(ctx.get(), 0, kA, spec, &loaded, pA.data(), pA.size()), "load A (T=4)");
            CHECK(decode_chunked(ctx.get(), sfx, (int) pA.size()) == 0, "suffix decode A (T=4)");
            const float diffA = max_abs_diff(refA, last_logits(ctx.get()));
            CHECK(diffA == 0.0f, "bit-exact A (T=4) max_diff=%g", diffA);

            // In-place reuse (768 -> 700 tokens without shrink/regrow thrash)
            loaded.clear();
            CHECK(store.load_session_snapshot(ctx.get(), 0, kB, spec, &loaded, pB.data(), pB.size()), "in-place load B (T=4)");
            CHECK(loaded == pB, "tokens B match");
            CHECK(decode_chunked(ctx.get(), sfx, (int) pB.size()) == 0, "suffix decode B (T=4)");
            const float diffB = max_abs_diff(refB, last_logits(ctx.get()));
            CHECK(diffB == 0.0f, "bit-exact in-place B (T=4) max_diff=%g", diffB);

            // Large -> small restore (700 -> 64 tokens)
            loaded.clear();
            CHECK(store.load_session_snapshot(ctx.get(), 0, kC, spec, &loaded, pC.data(), pC.size()), "large->small load C (T=4)");
            CHECK(loaded == pC, "tokens C match");
            CHECK(decode_chunked(ctx.get(), sfx, (int) pC.size()) == 0, "suffix decode C (T=4)");
            const float diffC = max_abs_diff(refC, last_logits(ctx.get()));
            CHECK(diffC == 0.0f, "bit-exact large->small C (T=4) max_diff=%g", diffC);

            set_env_var("LLAMA_STATE_IO_THREADS", nullptr);
        }

        // Mid-tensor truncation during deferred parallel pread must fail cleanly & roll back seq 0
        {
            namespace fs = std::filesystem;
            const fs::path src_snap = dir.path / ("snap_" + kA + ".bin");
            const fs::path trunc_snap = dir.path / "truncated_mid_tensor.bin";
            std::error_code ec;
            fs::copy_file(src_snap, trunc_snap, fs::copy_options::overwrite_existing, ec);
            const uintmax_t orig_sz = fs::file_size(trunc_snap, ec);
            CHECK(!ec && orig_sz > 64u * 1024u, "copied snap A for truncation test (%llu B)", (unsigned long long) orig_sz);
            if (!ec && orig_sz > 64u * 1024u) {
                fs::resize_file(trunc_snap, orig_sz - 1024u, ec);
                CHECK(!ec, "truncated snap A by 1024 B");

                set_env_var("LLAMA_STATE_IO_THREADS", "4");
                auto ctx = make_paged_ctx(2048);
                std::vector<llama_token> tok_buf(pA.size());
                size_t n_tok = 0;
                const size_t nread = llama_state_seq_load_file(
                        ctx.get(), trunc_snap.string().c_str(), 0, tok_buf.data(), tok_buf.size(), &n_tok);
                CHECK(nread == 0, "truncated snapshot rejected cleanly (nread=%zu)", nread);
                CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == -1,
                      "seq 0 cleanly rolled back after mid-tensor truncation");
                set_env_var("LLAMA_STATE_IO_THREADS", nullptr);
                fs::remove(trunc_snap, ec);
            }
        }

        // Shrink-to-n_pages_min (> 64 spare pages) followed by mid-restore failure must
        // leave backing KV buffers cleanly zeroed so subsequent short decode matches reference.
        {
            namespace fs = std::filesystem;
            const fs::path src_c   = dir.path / ("snap_" + kC + ".bin");
            const fs::path trunc_c = dir.path / "truncated_shrink_min.bin";
            std::error_code ec;
            fs::copy_file(src_c, trunc_c, fs::copy_options::overwrite_existing, ec);
            const uintmax_t orig_c = fs::file_size(trunc_c, ec);
            CHECK(!ec && orig_c > 2048u, "copied snap C for shrink-fail test (%llu B)", (unsigned long long) orig_c);
            if (!ec && orig_c > 2048u) {
                fs::resize_file(trunc_c, orig_c - 1024u, ec);
                CHECK(!ec, "truncated snap C by 1024 B");

                auto ctx_big = make_paged_ctx(17408); // 68 pages (page_size=256, n_pages_min=1)
                CHECK(ctx_big != nullptr, "init 68-page ctx for shrink-fail test");
                if (ctx_big) {
                    // Grow paged KV to >= 66 pages (> 2x + >= 64 spare pages over needed_pages=1)
                    const auto fill = make_prompt(16896, 83);
                    CHECK(decode_chunked(ctx_big.get(), fill, 0, /*seq_id=*/ 0, /*chunk=*/ 256) == 0,
                          "grow paged ctx to 66 pages");
                    CHECK(finite_logits(last_logits(ctx_big.get())), "long prefill must produce finite logits");

                    std::vector<llama_token> tok_buf(pC.size());
                    size_t n_tok = 0;
                    const size_t nread = llama_state_seq_load_file(
                            ctx_big.get(), trunc_c.string().c_str(), 0, tok_buf.data(), tok_buf.size(), &n_tok);
                    CHECK(nread == 0, "shrink-to-min truncated restore rejected (nread=%zu)", nread);
                    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_big.get()), 0) == -1,
                          "seq 0 empty after shrink-to-min failed restore");

                    // Fresh 16-token decode must match clean reference context bit-for-bit
                    const auto short_p = make_prompt(16, 137);
                    CHECK(decode_chunked(ctx_big.get(), short_p, 0) == 0, "post-rollback short decode");
                    const auto got_lg = last_logits(ctx_big.get());

                    auto ctx_clean = make_paged_ctx(17408);
                    CHECK(ctx_clean != nullptr && decode_chunked(ctx_clean.get(), short_p, 0) == 0,
                          "clean reference short decode");
                    const float diff = max_abs_diff(last_logits(ctx_clean.get()), got_lg);
                    CHECK(diff == 0.0f, "post-shrink-fail zeroing parity max_diff=%g", diff);
                }
                fs::remove(trunc_c, ec);
            }
        }
    }

    // 2. Multi-sequence (n_seq_max = 2) + non-flash-attn (v_trans = true) isolation test
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 1024;
        cp.n_batch         = 256;
        cp.n_ubatch        = 256;
        cp.n_seq_max       = 2;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; // exercises v_trans = true
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.kv_paged        = true;

        auto ctx = llama_context_ptr(llama_init_from_model(model, cp));
        CHECK(ctx != nullptr, "init multi-seq v_trans ctx");
        if (ctx) {
            const auto p0 = make_prompt(96, 5);
            const auto p1 = make_prompt(80, 9);
            const auto sfx = make_prompt(4, 77);
            CHECK(decode_chunked(ctx.get(), p0, 0, /*seq_id=*/ 0) == 0, "decode seq 0");
            const std::string f0 = (dir.path / "seq0_vtrans.bin").string();
            const size_t saved = llama_state_seq_save_file(ctx.get(), f0.c_str(), 0, p0.data(), p0.size());
            CHECK(saved > 0, "saved seq 0 v_trans snapshot");

            // Reference logits for seq 0
            std::vector<float> ref0;
            {
                auto ctx_r0 = llama_context_ptr(llama_init_from_model(model, cp));
                CHECK(decode_chunked(ctx_r0.get(), p0, 0, 0) == 0, "ref0 prefill");
                CHECK(decode_chunked(ctx_r0.get(), sfx, (int) p0.size(), 0) == 0, "ref0 suffix");
                ref0 = last_logits(ctx_r0.get());
            }

            // Fresh multi-seq context: populate seq 1 first, then restore seq 0 into slot 0
            auto ctx2 = llama_context_ptr(llama_init_from_model(model, cp));
            CHECK(decode_chunked(ctx2.get(), p1, 0, /*seq_id=*/ 1) == 0, "decode seq 1");
            std::vector<llama_token> tok_out(p0.size());
            size_t n_tok = 0;
            CHECK(llama_state_seq_load_file(ctx2.get(), f0.c_str(), 0, tok_out.data(), tok_out.size(), &n_tok) == saved,
                  "restored seq 0 alongside live seq 1");
            CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx2.get()), 1) == (llama_pos) (p1.size() - 1),
                  "seq 1 remained intact after restoring seq 0");
            CHECK(decode_chunked(ctx2.get(), sfx, (int) p0.size(), 0) == 0, "suffix decode restored seq 0");
            const float diff0 = max_abs_diff(ref0, last_logits(ctx2.get()));
            CHECK(diff0 == 0.0f, "bit-exact multi-seq v_trans seq 0 max_diff=%g", diff0);
        }
    }

    // 3. SHA-256 bulk block-boundary determinism (0, 1, 15, 16, 17, 63, 64, 65, 1025 tokens)
    {
        llama_kv_snapshot_context_spec spec;
        spec.model_fingerprint = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        spec.n_ctx = 4096;
        spec.type_k = GGML_TYPE_F16;
        spec.type_v = GGML_TYPE_F16;
        const size_t lens[] = { 0, 1, 15, 16, 17, 63, 64, 65, 1025 };
        std::vector<std::string> keys;
        for (size_t n : lens) {
            const auto p = make_prompt(n, 3);
            const std::string k1 = llama_kv_snapshot_store::compute_key(spec, p.empty() ? nullptr : p.data(), n);
            const std::string k2 = llama_kv_snapshot_store::compute_key(spec, p.empty() ? nullptr : p.data(), n);
            const bool is_hex64 = k1.size() == 64u && std::all_of(k1.begin(), k1.end(), [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            });
            CHECK(is_hex64 && k1 == k2, "valid deterministic key for n=%zu", n);
            for (const auto & prev : keys) {
                CHECK(prev != k1, "distinct key across block boundary n=%zu", n);
            }
            keys.push_back(k1);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 7: Paired Draft Sidecar (`.dft.bin`) Save/Restore, Spec Validation & LRU
// ---------------------------------------------------------------------------
static void test_draft_sidecar_roundtrip_and_safety(llama_model * model) {
    std::printf("[Test 7] Paired target+draft sidecar save/restore, require_draft, spec mismatch, corrupt cleanup & LRU...\n");
    temp_dir_guard dir("draft_sidecar");

    const std::vector<llama_token> prefix = make_prompt(64, 17);
    const std::vector<llama_token> suffix = make_prompt(8, 29);

    auto ctx_tgt_ref = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
    auto ctx_dft_ref = make_qwen4_ctx(model, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    CHECK(ctx_tgt_ref != nullptr && ctx_dft_ref != nullptr, "init target & draft ref contexts");
    if (!ctx_tgt_ref || !ctx_dft_ref) return;

    CHECK(decode_tokens(ctx_tgt_ref.get(), prefix, 0) == 0, "ref target prefill");
    CHECK(decode_tokens(ctx_dft_ref.get(), prefix, 0) == 0, "ref draft prefill");

    const auto spec_tgt = llama_kv_snapshot_store::make_spec(ctx_tgt_ref.get(), "tgt-v1", GGML_TYPE_F16, GGML_TYPE_F16);
    const auto spec_dft = llama_kv_snapshot_store::make_spec(ctx_dft_ref.get(), "dft-v1", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    const auto spec_dft_wrong_type = llama_kv_snapshot_store::make_spec(ctx_dft_ref.get(), "dft-v1", GGML_TYPE_F16, GGML_TYPE_F16);

    std::string key;
    uint64_t tgt_bytes = 0, dft_bytes = 0;

    // 7A: Save target-only first -> require_draft=true MUST reject as miss without deleting target
    {
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.save_session_snapshot(ctx_tgt_ref.get(), 0, prefix.data(), prefix.size(), spec_tgt, &key, &tgt_bytes),
              "save target-only snapshot");
        CHECK(store.has_snapshot(key, spec_tgt), "has_snapshot true for target-only");
        CHECK(!store.has_snapshot(key, spec_tgt, &spec_dft, /*require_draft=*/true),
              "has_snapshot(require_draft=true) false when .dft.bin absent");

        auto ctx_t = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
        auto ctx_d = make_qwen4_ctx(model, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        bool dft_restored = true;
        CHECK(!store.load_session_snapshot(ctx_t.get(), 0, key, spec_tgt, nullptr, prefix.data(), prefix.size(),
                                           ctx_d.get(), &spec_dft, /*require_draft=*/true, &dft_restored),
              "load with require_draft=true rejects target-only snapshot cleanly");
        CHECK(!dft_restored, "dft_restored false on rejected load");
        CHECK(store.has_snapshot(key, spec_tgt), "target-only snapshot preserved after require_draft miss");

        // Same target-only snapshot with require_draft=false succeeds and clears ctx_d.
        CHECK(decode_tokens(ctx_d.get(), make_prompt(16, 3), 0) == 0, "pollute ctx_d before target-only restore");
        CHECK(store.load_session_snapshot(ctx_t.get(), 0, key, spec_tgt, nullptr, prefix.data(), prefix.size(),
                                          ctx_d.get(), &spec_dft, /*require_draft=*/false, &dft_restored),
              "load with require_draft=false succeeds on target-only snapshot");
        CHECK(!dft_restored, "dft_restored false when no draft sidecar existed");
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_d.get()), 0) == -1,
              "ctx_d cleared on target-only restore");

        // Upgrade same key in-place with paired target + draft snapshot!
        CHECK(store.save_session_snapshot(ctx_tgt_ref.get(), 0, prefix.data(), prefix.size(), spec_tgt,
                                          &key, &tgt_bytes, ctx_dft_ref.get(), &spec_dft, &dft_bytes),
              "upgrade snapshot with paired draft sidecar");
        CHECK(tgt_bytes > 0 && dft_bytes > 0, "both target (%llu B) and draft (%llu B) non-zero",
              (unsigned long long) tgt_bytes, (unsigned long long) dft_bytes);
        CHECK(store.has_snapshot(key, spec_tgt, &spec_dft, /*require_draft=*/true),
              "has_snapshot(require_draft=true) true after upgrade");
        CHECK(!store.has_snapshot(key, spec_tgt, &spec_dft_wrong_type, /*require_draft=*/true),
              "has_snapshot(require_draft=true) false on draft KV type mismatch");

        // The background-writer API must produce the same paired sequence files.
        std::vector<uint8_t> target(llama_state_seq_get_size(ctx_tgt_ref.get(), 0));
        std::vector<uint8_t> draft(llama_state_seq_get_size(ctx_dft_ref.get(), 0));
        CHECK(llama_state_seq_get_data(ctx_tgt_ref.get(), target.data(), target.size(), 0) == target.size(), "capture target");
        CHECK(llama_state_seq_get_data(ctx_dft_ref.get(), draft.data(), draft.size(), 0) == draft.size(), "capture draft");
        CHECK(!store.save_captured_snapshot({}, prefix, spec_tgt), "empty capture rejected");
        CHECK(!store.save_captured_snapshot(target, prefix, spec_tgt, draft), "missing draft spec rejected");
        auto bad_capture = target;
        bad_capture[0] ^= 1;
        CHECK(!store.save_captured_snapshot(bad_capture, prefix, spec_tgt), "invalid capture header rejected");
        CHECK(store.save_captured_snapshot(target, prefix, spec_tgt, draft, &spec_dft), "save captured pair");

        const auto st = store.stats();
        CHECK(st.entry_count == 1 && st.total_bytes == tgt_bytes + dft_bytes,
              "total_bytes accounts for target + draft (%llu vs %llu)",
              (unsigned long long) st.total_bytes, (unsigned long long) (tgt_bytes + dft_bytes));
        const auto entries = store.list_entries();
        CHECK(entries.size() == 1 && entries[0].has_draft() && entries[0].dft_size_bytes == dft_bytes,
              "list_entries reports draft metadata");
    }

    // Obtain reference suffix logits for BOTH target and draft
    CHECK(decode_tokens(ctx_tgt_ref.get(), suffix, (int) prefix.size()) == 0, "ref target suffix");
    CHECK(decode_tokens(ctx_dft_ref.get(), suffix, (int) prefix.size()) == 0, "ref draft suffix");
    const auto ref_tgt_logits = last_logits(ctx_tgt_ref.get());
    const auto ref_dft_logits = last_logits(ctx_dft_ref.get());

    // 7B: Reopen store from disk (v2 index persistence), restore BOTH target & draft bit-exact!
    for (bool retain_capture : {false, true}) {
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.is_open() && store.stats().entry_count == 1 && store.stats().total_bytes == tgt_bytes + dft_bytes,
              "reopened v2 store preserves entry & target+draft total_bytes");

        auto ctx_t = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
        auto ctx_d = make_qwen4_ctx(model, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        bool dft_restored = false;
        llama_kv_snapshot_capture capture;
        std::vector<llama_token> out_toks;
        CHECK(store.load_session_snapshot(ctx_t.get(), 0, key, spec_tgt, &out_toks, prefix.data(), prefix.size(),
                                          ctx_d.get(), &spec_dft, /*require_draft=*/true, &dft_restored, retain_capture ? &capture : nullptr),
              "reopened store restores target + draft cleanly");
        CHECK(dft_restored && out_toks == prefix, "dft_restored=true and tokens match");
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_d.get()), 0) == (llama_pos) (prefix.size() - 1),
              "restored ctx_dft has full prefix cells");

        if (retain_capture) {
            for (const auto & pair : {std::make_pair(ctx_t.get(), &capture.target), std::make_pair(ctx_d.get(), &capture.draft)}) {
                std::vector<uint8_t> fresh(llama_state_seq_get_size(pair.first, 0));
                CHECK(llama_state_seq_get_data(pair.first, fresh.data(), fresh.size(), 0) == fresh.size(), "recapture");
                CHECK(fresh == *pair.second, "disk capture equals fresh target/draft serialization");
                llama_memory_clear(llama_get_memory(pair.first), true);
                CHECK(llama_state_seq_set_data(pair.first, pair.second->data(), pair.second->size(), 0) == pair.second->size(),
                      "reuse retained capture after clearing context");
            }
        }
        CHECK(decode_tokens(ctx_t.get(), suffix, (int) prefix.size()) == 0, "restored target suffix");
        CHECK(decode_tokens(ctx_d.get(), suffix, (int) prefix.size()) == 0, "restored draft suffix");
        CHECK(max_abs_diff(ref_tgt_logits, last_logits(ctx_t.get())) == 0.0f,
              "bit-exact target logits after paired restore");
        CHECK(max_abs_diff(ref_dft_logits, last_logits(ctx_d.get())) == 0.0f,
              "bit-exact draft logits after paired restore");

        // Mismatched draft KV type rejected cleanly under require_draft=true
        auto ctx_d_f16 = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
        bool dft_restored_bad = true;
        CHECK(!store.load_session_snapshot(ctx_t.get(), 0, key, spec_tgt, nullptr, prefix.data(), prefix.size(),
                                           ctx_d_f16.get(), &spec_dft_wrong_type, /*require_draft=*/true, &dft_restored_bad, &capture),
              "require_draft rejects mismatched draft KV type");
        CHECK(capture.target.empty() && capture.draft.empty(), "failed load clears capture outputs");
        CHECK(!dft_restored_bad, "dft_restored_bad false on type mismatch");
    }

    // 7C: Corrupt/truncated `.dft.bin` sidecar -> auto-detected & cleaned up on load
    {
        const auto dft_file = dir.path / ("snap_" + key + ".dft.bin");
        CHECK(std::filesystem::exists(dft_file), "snap_<key>.dft.bin exists on disk");
        std::filesystem::resize_file(dft_file, 16);

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.stats().entry_count == 0 && store.stats().corrupt_removed == 1,
              "truncated .dft.bin detected and evicted on reopen");
        CHECK(!std::filesystem::exists(dir.path / ("snap_" + key + ".bin")),
              "primary .bin removed alongside corrupt .dft.bin");
        CHECK(!std::filesystem::exists(dft_file),
              "corrupt .dft.bin removed on reopen");
    }

    // Minimal FIPS 180-4 SHA-256 helper to synthesize an authentic legacy v1 index.bin.
    auto sha256_bytes = [](const uint8_t * data, size_t len) -> std::array<uint8_t, 32> {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
        uint32_t s[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        std::vector<uint8_t> msg(data, data + len);
        const uint64_t bit_len = (uint64_t) len * 8ULL;
        msg.push_back(0x80u);
        while ((msg.size() % 64u) != 56u) {
            msg.push_back(0u);
        }
        for (int i = 7; i >= 0; --i) {
            msg.push_back((uint8_t) ((bit_len >> (i * 8)) & 0xffu));
        }
        for (size_t off = 0; off < msg.size(); off += 64u) {
            uint32_t w[64];
            for (int i = 0; i < 16; ++i) {
                w[i] = ((uint32_t) msg[off + i * 4] << 24) | ((uint32_t) msg[off + i * 4 + 1] << 16) |
                       ((uint32_t) msg[off + i * 4 + 2] << 8) | (uint32_t) msg[off + i * 4 + 3];
            }
            for (int i = 16; i < 64; ++i) {
                const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16] + s0 + w[i - 7] + s1;
            }
            uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
            for (int i = 0; i < 64; ++i) {
                const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                const uint32_t ch = (e & f) ^ ((~e) & g);
                const uint32_t t1 = h + S1 + ch + k[i] + w[i];
                const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                const uint32_t t2 = S0 + maj;
                h = g; g = f; f = e; e = d + t1;
                d = c; c = b; b = a; a = t1 + t2;
            }
            s[0] += a; s[1] += b; s[2] += c; s[3] += d;
            s[4] += e; s[5] += f; s[6] += g; s[7] += h;
        }
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t) ((s[i] >> 24) & 0xffu);
            out[i * 4 + 1] = (uint8_t) ((s[i] >> 16) & 0xffu);
            out[i * 4 + 2] = (uint8_t) ((s[i] >> 8) & 0xffu);
            out[i * 4 + 3] = (uint8_t) (s[i] & 0xffu);
        }
        return out;
    };

    // Re-prepare clean prefix-only reference contexts for 7D/7E/7F.
    auto ctx_tgt_p = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
    auto ctx_dft_p = make_qwen4_ctx(model, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    CHECK(ctx_tgt_p != nullptr && ctx_dft_p != nullptr, "init 7D/7E/7F ref contexts");
    if (!ctx_tgt_p || !ctx_dft_p) return;
    CHECK(decode_tokens(ctx_tgt_p.get(), prefix, 0) == 0, "7D/7E/7F target prefill");
    CHECK(decode_tokens(ctx_dft_p.get(), prefix, 0) == 0, "7D/7E/7F draft prefill");

    // 7D: Legacy v1 index.bin (168 B record) loads cleanly and upgrades to v2 (252 B record).
    {
        temp_dir_guard dir_v1("v1_upgrade");
        std::string k_v1;
        uint64_t sz_v1_tgt = 0;
        {
            llama_kv_snapshot_store_config cfg;
            cfg.snapshot_dir = dir_v1.path.string();
            cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
            cfg.max_entries  = 4;
            llama_kv_snapshot_store store(cfg);
            CHECK(store.save_session_snapshot(ctx_tgt_p.get(), 0, prefix.data(), prefix.size(), spec_tgt, &k_v1, &sz_v1_tgt),
                  "7D save target-only snapshot");
        }
        // Rewrite index.bin from v2 (48 + 252 = 300 B) down to authentic v1 (48 + 168 = 216 B).
        const auto idx_path = dir_v1.path / "index.bin";
        std::vector<uint8_t> raw_v2;
        {
            std::ifstream in(idx_path, std::ios::binary);
            raw_v2.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        CHECK(raw_v2.size() == 48u + 252u, "7D initial v2 index size is 300 B (got %zu)", raw_v2.size());
        if (raw_v2.size() == 48u + 252u) {
            std::vector<uint8_t> hdr_v1(raw_v2.begin(), raw_v2.begin() + 16u);
            hdr_v1[8] = 1u; hdr_v1[9] = 0u; hdr_v1[10] = 0u; hdr_v1[11] = 0u; // ver = 1 (LE)
            std::vector<uint8_t> body_v1(raw_v2.begin() + 48u, raw_v2.begin() + 48u + 168u);
            std::vector<uint8_t> to_hash = hdr_v1;
            to_hash.insert(to_hash.end(), body_v1.begin(), body_v1.end());
            const auto dig = sha256_bytes(to_hash.data(), to_hash.size());
            std::ofstream out(idx_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char *>(hdr_v1.data()), (std::streamsize) hdr_v1.size());
            out.write(reinterpret_cast<const char *>(dig.data()), (std::streamsize) dig.size());
            out.write(reinterpret_cast<const char *>(body_v1.data()), (std::streamsize) body_v1.size());
        }

        uint64_t sz_v2_dft = 0;
        {
            llama_kv_snapshot_store_config cfg;
            cfg.snapshot_dir = dir_v1.path.string();
            cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
            cfg.max_entries  = 4;
            llama_kv_snapshot_store store(cfg);
            CHECK(store.is_open() && store.stats().entry_count == 1 && store.stats().total_bytes == sz_v1_tgt,
                  "7D legacy v1 index loaded cleanly");
            CHECK(store.has_snapshot(k_v1, spec_tgt), "7D v1 target-only entry visible");
            CHECK(!store.has_snapshot(k_v1, spec_tgt, &spec_dft, /*require_draft=*/true),
                  "7D v1 entry lacks draft sidecar");

            // Upgrade same key in-place with paired draft sidecar -> persists v2 index.
            uint64_t sz_v2_tgt = 0;
            CHECK(store.save_session_snapshot(ctx_tgt_p.get(), 0, prefix.data(), prefix.size(), spec_tgt,
                                              &k_v1, &sz_v2_tgt, ctx_dft_p.get(), &spec_dft, &sz_v2_dft),
                  "7D upgrade legacy v1 entry in-place to v2 paired snapshot");
            CHECK(sz_v2_dft > 0, "7D upgraded draft bytes > 0");
        }
        // Verify on-disk index.bin is now v2 (version == 2, size == 48 + 252) and reopens intact.
        {
            std::ifstream in(idx_path, std::ios::binary);
            std::vector<uint8_t> raw_upgraded((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            CHECK(raw_upgraded.size() == 48u + 252u && raw_upgraded[8] == 2u,
                  "7D index.bin upgraded to v2 on disk (size=%zu ver=%u)",
                  raw_upgraded.size(), raw_upgraded.size() > 8u ? (unsigned) raw_upgraded[8] : 0u);

            llama_kv_snapshot_store_config cfg;
            cfg.snapshot_dir = dir_v1.path.string();
            cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
            cfg.max_entries  = 4;
            llama_kv_snapshot_store store(cfg);
            CHECK(store.has_snapshot(k_v1, spec_tgt, &spec_dft, /*require_draft=*/true),
                  "7D reopened upgraded v2 store serves paired target+draft snapshot");
            CHECK(store.stats().total_bytes == sz_v1_tgt + sz_v2_dft,
                  "7D reopened upgraded v2 total_bytes accounts for target+draft");
        }
    }

    // 7E: Post-open `.dft.bin` token-payload corruption under BOTH require_draft=false and require_draft=true.
    // Mutates a token inside snap_<key>.dft.bin after store open (preserving file size/magic/version/count)
    // so validate_header(expected_tokens==nullptr) passes and llama_state_seq_load_file() catches the
    // token mismatch — verifying zero UAF, full target+draft rollback, and corrupt entry eviction.
    for (int pass = 0; pass < 2; ++pass) {
        const bool req_dft = (pass == 1);
        temp_dir_guard dir_corrupt(req_dft ? "dft_corrupt_req1" : "dft_corrupt_req0");
        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir_corrupt.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);

        std::string k_c;
        uint64_t sz_t = 0, sz_d = 0;
        CHECK(store.save_session_snapshot(ctx_tgt_p.get(), 0, prefix.data(), prefix.size(), spec_tgt,
                                          &k_c, &sz_t, ctx_dft_p.get(), &spec_dft, &sz_d),
              "7E[%d] save paired snapshot", pass);

        // Corrupt the first token stored inside snap_<k_c>.dft.bin (immediately after 12 B magic/ver/count header).
        const auto dft_path = dir_corrupt.path / ("snap_" + k_c + ".dft.bin");
        const auto tgt_path = dir_corrupt.path / ("snap_" + k_c + ".bin");
        {
            std::fstream f(dft_path, std::ios::binary | std::ios::in | std::ios::out);
            CHECK(f.good(), "7E[%d] open .dft.bin for token corruption", pass);
            f.seekg(12);
            llama_token tok0 = 0;
            f.read(reinterpret_cast<char *>(&tok0), sizeof(tok0));
            tok0 ^= 1;
            f.seekp(12);
            f.write(reinterpret_cast<const char *>(&tok0), sizeof(tok0));
            f.flush();
        }

        auto ctx_t = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
        auto ctx_d = make_qwen4_ctx(model, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        bool dft_restored = true;
        CHECK(!store.load_session_snapshot(ctx_t.get(), 0, k_c, spec_tgt, nullptr, nullptr, 0,
                                           ctx_d.get(), &spec_dft, req_dft, &dft_restored),
              "7E[%d] post-open corrupt .dft.bin token payload rejected cleanly (require_draft=%d)",
              pass, req_dft ? 1 : 0);
        CHECK(!dft_restored, "7E[%d] dft_restored stays false", pass);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_t.get()), 0) == -1,
              "7E[%d] target context rolled back cleanly on corrupt draft payload", pass);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_d.get()), 0) == -1,
              "7E[%d] draft context cleared cleanly on corrupt draft payload", pass);
        CHECK(!store.has_snapshot(k_c, spec_tgt) && store.stats().entry_count == 0 &&
              store.stats().total_bytes == 0 && store.stats().corrupt_removed >= 1,
              "7E[%d] corrupt entry removed and stats updated cleanly", pass);
        CHECK(!std::filesystem::exists(tgt_path) && !std::filesystem::exists(dft_path),
              "7E[%d] both .bin and .dft.bin deleted from disk", pass);
    }

    // 7F: Paired target+draft LRU eviction byte accounting & paired file cleanup.
    {
        temp_dir_guard dir_lru("dft_lru");
        const auto p1 = make_prompt(64, 31);
        const auto p2 = make_prompt(64, 67);
        const auto p3 = make_prompt(64, 103);

        auto prep_pair = [&](const std::vector<llama_token> & p) {
            llama_memory_clear(llama_get_memory(ctx_tgt_p.get()), true);
            llama_memory_clear(llama_get_memory(ctx_dft_p.get()), true);
            CHECK(decode_tokens(ctx_tgt_p.get(), p, 0) == 0, "7F decode target");
            CHECK(decode_tokens(ctx_dft_p.get(), p, 0) == 0, "7F decode draft");
        };

        // Measure exact single paired snapshot size first, then set max_bytes to fit exactly 2 paired entries.
        uint64_t one_tgt = 0, one_dft = 0;
        {
            temp_dir_guard dir_probe("dft_lru_probe");
            llama_kv_snapshot_store_config probe_cfg;
            probe_cfg.snapshot_dir = dir_probe.path.string();
            probe_cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
            probe_cfg.max_entries  = 4;
            llama_kv_snapshot_store probe(probe_cfg);
            prep_pair(p1);
            CHECK(probe.save_session_snapshot(ctx_tgt_p.get(), 0, p1.data(), p1.size(), spec_tgt,
                                              nullptr, &one_tgt, ctx_dft_p.get(), &spec_dft, &one_dft),
                  "7F probe single paired entry size");
        }
        const uint64_t pair_bytes = one_tgt + one_dft;
        CHECK(one_tgt > 0 && one_dft > 0, "7F probe sizes positive");

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir_lru.path.string();
        cfg.max_bytes    = pair_bytes * 2u + 512u; // fits 2 paired entries, must evict LRU on 3rd
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);

        std::string k1, k2, k3;
        uint64_t t1 = 0, d1 = 0, t2 = 0, d2 = 0, t3 = 0, d3 = 0;
        prep_pair(p1);
        CHECK(store.save_session_snapshot(ctx_tgt_p.get(), 0, p1.data(), p1.size(), spec_tgt,
                                          &k1, &t1, ctx_dft_p.get(), &spec_dft, &d1), "7F save k1");
        prep_pair(p2);
        CHECK(store.save_session_snapshot(ctx_tgt_p.get(), 0, p2.data(), p2.size(), spec_tgt,
                                          &k2, &t2, ctx_dft_p.get(), &spec_dft, &d2), "7F save k2");
        CHECK(store.stats().entry_count == 2 && store.stats().total_bytes == (t1 + d1 + t2 + d2),
              "7F 2 paired entries accounted in total_bytes");

        // Touch k1 so k2 becomes LRU.
        auto ctx_t = make_qwen4_ctx(model, 512, GGML_TYPE_F16, GGML_TYPE_F16);
        auto ctx_d = make_qwen4_ctx(model, 512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        bool dft_ok = false;
        CHECK(store.load_session_snapshot(ctx_t.get(), 0, k1, spec_tgt, nullptr, p1.data(), p1.size(),
                                          ctx_d.get(), &spec_dft, /*require_draft=*/true, &dft_ok) && dft_ok,
              "7F touch k1 to promote over k2");

        // Saving k3 exceeds max_bytes -> must evict k2 (both .bin and .dft.bin) while keeping k1 & k3.
        prep_pair(p3);
        CHECK(store.save_session_snapshot(ctx_tgt_p.get(), 0, p3.data(), p3.size(), spec_tgt,
                                          &k3, &t3, ctx_dft_p.get(), &spec_dft, &d3), "7F save k3");
        CHECK(store.stats().entry_count == 2 && store.stats().evictions >= 1,
              "7F LRU evicted 1 paired entry on byte budget overflow");
        CHECK(store.stats().total_bytes == (t1 + d1 + t3 + d3),
              "7F total_bytes matches remaining paired entries k1+k3 (%llu vs %llu)",
              (unsigned long long) store.stats().total_bytes, (unsigned long long) (t1 + d1 + t3 + d3));
        CHECK(store.has_snapshot(k1, spec_tgt, &spec_dft, /*require_draft=*/true), "7F k1 survived");
        CHECK(!store.has_snapshot(k2, spec_tgt), "7F LRU k2 evicted");
        CHECK(store.has_snapshot(k3, spec_tgt, &spec_dft, /*require_draft=*/true), "7F k3 present");
        CHECK(!std::filesystem::exists(dir_lru.path / ("snap_" + k2 + ".bin")) &&
              !std::filesystem::exists(dir_lru.path / ("snap_" + k2 + ".dft.bin")),
              "7F evicted k2 target and draft files both deleted");
    }
}

// ---------------------------------------------------------------------------
// Test 8: Hadamard KV rotation (LLAMA_ATTN_ROT_DISABLE=0 vs 1) fingerprint +
//         LLAMA_KV_PAGED=1 Q8_0 round-trip + non-zero head reset on restore
// ---------------------------------------------------------------------------
static void test_attn_rot_fingerprint_and_paged_head_reset() {
    std::printf("[Test 8] Hadamard attn_rot fingerprint & paged Q8_0 KV restore...\n");

    struct scoped_env_var {
        std::string name;
        bool had_prev = false;
        std::string prev;
        scoped_env_var(const char * k, const char * v) : name(k) {
            if (const char * old = std::getenv(k)) {
                had_prev = true;
                prev = old;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~scoped_env_var() {
            if (had_prev) {
                setenv(name.c_str(), prev.c_str(), 1);
            } else {
                unsetenv(name.c_str());
            }
        }
    };

    // Build a Qwen4 Hybrid model with n_embd_head = 64 so Q8_0 KV enables Hadamard rotation (rot_k=64, rot_v=64).
    gguf_context_ptr gguf(gguf_init_empty());
    {
        llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());
        const uint32_t n_layer     = 4;
        const uint32_t n_embd      = 128;
        const uint32_t n_head      = 2;
        const uint32_t n_head_kv   = 2;
        const uint32_t n_embd_head = 64; // % 64 == 0 -> enables attn_rot_k & attn_rot_v for Q8_0
        const uint32_t n_ff        = 64;
        const uint32_t s_dim       = n_embd_head / 4;

        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                   uint32_t(64));
        ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(1024));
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
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));
        ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
        ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(32));
        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(2));
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(64));
        ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));
    }

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 88421;
    llama_model_ptr rot_model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(rot_model != nullptr, "8: init 64-dim head Qwen4 model");
    if (!rot_model) {
        return;
    }

    auto make_paged_q8_ctx = [&](uint32_t n_ctx) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = 512;
        cp.n_ubatch        = 256;
        cp.n_seq_max       = 1;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = GGML_TYPE_Q8_0;
        cp.type_v          = GGML_TYPE_Q8_0;
        cp.kv_paged            = true;
        cp.kv_paged_explicit   = true;
        cp.kv_page_size        = 256;
        cp.kv_paged_init_pages = 1;
        return llama_context_ptr(llama_init_from_model(rot_model.get(), cp));
    };

    const auto prefix = make_prompt(300, 17); // > 1 page (256) so restore forces paged growth
    const auto suffix = make_prompt(12, 91);
    temp_dir_guard dir("attn_rot_paged");

    std::string key_rot;
    std::vector<float> ref_logits_rot;
    llama_kv_snapshot_context_spec spec_rot{};

    // 8A: Save under LLAMA_ATTN_ROT_DISABLE=0 (Hadamard rotated Q8_0 paged KV)
    {
        scoped_env_var env_rot("LLAMA_ATTN_ROT_DISABLE", "0");
        auto ctx_ref = make_paged_q8_ctx(1024);
        CHECK(ctx_ref != nullptr, "8A: init rotated paged Q8_0 ctx");
        int32_t rk = -1, rv = -1;
        llama_kv_attn_rot_dims(ctx_ref.get(), &rk, &rv);
        CHECK(rk == 64 && rv == 64, "8A: llama_kv_attn_rot_dims reports (64, 64), got (%d, %d)", rk, rv);

        CHECK(decode_tokens(ctx_ref.get(), prefix, 0) == 0, "8A: rotated prefix prefill");
        spec_rot = llama_kv_snapshot_store::make_spec(ctx_ref.get(), "qwen4-rot-paged", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        CHECK(store.save_session_snapshot(ctx_ref.get(), 0, prefix.data(), prefix.size(), spec_rot, &key_rot),
              "8A: save rotated paged Q8_0 snapshot");

        CHECK(decode_tokens(ctx_ref.get(), suffix, (int) prefix.size()) == 0, "8A: rotated suffix ref");
        ref_logits_rot = last_logits(ctx_ref.get());
    }

    // 8B: Reopen under LLAMA_ATTN_ROT_DISABLE=1 (unrotated Q8_0) -> MUST produce distinct spec & REJECT rotated snapshot!
    {
        scoped_env_var env_norot("LLAMA_ATTN_ROT_DISABLE", "1");
        auto ctx_norot = make_paged_q8_ctx(1024);
        CHECK(ctx_norot != nullptr, "8B: init unrotated paged Q8_0 ctx");
        int32_t rk = -1, rv = -1;
        llama_kv_attn_rot_dims(ctx_norot.get(), &rk, &rv);
        CHECK(rk == 0 && rv == 0, "8B: llama_kv_attn_rot_dims reports (0, 0), got (%d, %d)", rk, rv);

        const auto spec_norot = llama_kv_snapshot_store::make_spec(ctx_norot.get(), "qwen4-rot-paged", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        CHECK(llama_kv_snapshot_store::compute_spec_hash(spec_norot) != llama_kv_snapshot_store::compute_spec_hash(spec_rot),
              "8B: LLAMA_ATTN_ROT_DISABLE toggle changes make_spec() fingerprint");
        CHECK(llama_kv_snapshot_store::compute_key(spec_norot, prefix.data(), prefix.size()) != key_rot,
              "8B: LLAMA_ATTN_ROT_DISABLE toggle changes snapshot key");

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        CHECK(!store.has_snapshot(key_rot, spec_norot),
              "8B: unrotated context rejects rotated snapshot via has_snapshot()");
        CHECK(!store.load_session_snapshot(ctx_norot.get(), 0, key_rot, spec_norot, nullptr, prefix.data(), prefix.size()),
              "8B: unrotated context rejects rotated snapshot via load_session_snapshot()");
    }

    // 8C: Restore into a fresh rotated paged context with non-zero prior v_heads[0] ->
    //     verifies head=0 reset, paged growth 256->512, and 0.0f bit-exact parity!
    {
        scoped_env_var env_rot("LLAMA_ATTN_ROT_DISABLE", "0");
        auto ctx_rest = make_paged_q8_ctx(1024);
        CHECK(ctx_rest != nullptr, "8C: init fresh rotated paged Q8_0 ctx");

        // Advance v_heads[0] past 0 via an unrelated short turn, then leave seq 0 empty with non-zero head.
        const auto prior = make_prompt(64, 5);
        CHECK(decode_tokens(ctx_rest.get(), prior, 0) == 0, "8C: advance prior head");
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx_rest.get()), 0, -1, -1), "8C: clear seq 0 before restore");

        llama_kv_snapshot_store_config cfg;
        cfg.snapshot_dir = dir.path.string();
        cfg.max_bytes    = 64ULL * 1024ULL * 1024ULL;
        cfg.max_entries  = 4;
        llama_kv_snapshot_store store(cfg);
        std::vector<llama_token> loaded;
        CHECK(store.load_session_snapshot(ctx_rest.get(), 0, key_rot, spec_rot, &loaded, prefix.data(), prefix.size()),
              "8C: restore rotated paged Q8_0 snapshot");
        CHECK(loaded == prefix, "8C: restored tokens match prefix");
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx_rest.get()), 0) == (llama_pos) (prefix.size() - 1),
              "8C: restored pos_max matches prefix");

        CHECK(decode_tokens(ctx_rest.get(), suffix, (int) prefix.size()) == 0, "8C: decode suffix after restore");
        const float diff = max_abs_diff(ref_logits_rot, last_logits(ctx_rest.get()));
        CHECK(diff == 0.0f, "8C: bit-exact rotated paged Q8_0 logits after restore (diff=%.6g)", diff);
    }
}

int main() {
    test_logit_comparison();
    llama_backend_init();

    auto gguf = build_qwen4_hybrid_gguf(4096);
    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    mp.devices = devs.data();
    size_t seed = 314159;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mp));
    CHECK(model != nullptr, "init synthetic Qwen4 Hybrid model");

    if (model) {
        test_qwen4_hybrid_roundtrip(model.get());
        test_lru_eviction(model.get());
        test_fingerprint_mismatch(model.get());
        test_safety_and_recovery(model.get());
        test_review_regressions(model.get());
        test_fast_io_parity_and_paged_reuse(model.get());
        test_draft_sidecar_roundtrip_and_safety(model.get());
    }
    test_attn_rot_fingerprint_and_paged_head_reset();

    llama_backend_free();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED: llama_kv_snapshot_store (Qwen4 Hybrid roundtrip, LRU, fingerprint, safety)\n");
    return 0;
}
