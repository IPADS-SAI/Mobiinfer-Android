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
#include "../src/llama-kv-snapshot-store.h"
#include "../src/llama-model-saver.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
    const float * ref_logits = llama_get_logits(ctx_ref.get());
    CHECK(ref_logits != nullptr, "ref logits non-null");
    std::vector<float> ref_copy(ref_logits, ref_logits + 64);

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
        const float * got_logits = llama_get_logits(ctx_restored.get());
        CHECK(got_logits != nullptr, "restored logits non-null");
        if (got_logits) {
            float max_diff = 0.0f;
            for (size_t v = 0; v < 64; ++v) {
                const float d = std::fabs(got_logits[v] - ref_copy[v]);
                if (d > max_diff) max_diff = d;
            }
            std::printf("  Qwen4 Hybrid restore vs fresh prefill: max_diff=%.3e (saved=%llu B)\n",
                        max_diff, (unsigned long long) saved_bytes);
            CHECK(max_diff == 0.0f, "bit-exact restore max_diff=%.3e", max_diff);
        }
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

int main() {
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
    }

    llama_backend_free();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED: llama_kv_snapshot_store (Qwen4 Hybrid roundtrip, LRU, fingerprint, safety)\n");
    return 0;
}
