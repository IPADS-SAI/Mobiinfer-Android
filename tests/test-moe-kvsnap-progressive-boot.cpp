// Host C++ unit & E2E regression tests for:
//   - Feature #3A: System Prompt `.kvsnap` persistence (SHA-256 fingerprint,
//     atomic commit, integrity validation, corrupt/truncated fallback, LRU/byte
//     quota eviction, Hybrid GDN exact_recr_tail SLOT_RESTORE parity, IDLE_EVICT
//     compatibility, and speculative ctx_dft alignment).
//   - Feature #3B: Progressive Cold Boot (`W_boot=64 -> 176` chunk split
//     equivalence for uniform and non-uniform entropy-weighted layouts,
//     bounded slicing, RAM-guard cutoff, env parsing, and thread safety).

#include "moe_kvsnap.h"
#include "llama-moe-env.h"
#include "llama-moe-progressive-boot.h"

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "server-common.h"
#include "server-context.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char * expr, const std::string & detail, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s%s%s\n",
                     line, expr, detail.empty() ? "" : " -- ", detail.c_str());
        std::fflush(stderr);
    }
}

#define CHECK(expr) check_cond((expr), #expr, "", __LINE__)
#define CHECK_MSG(expr, msg) check_cond((expr), #expr, (msg), __LINE__)
#define REQUIRE(expr, msg) \
    do { \
        const bool _req_ok = static_cast<bool>(expr); \
        check_cond(_req_ok, #expr, (msg), __LINE__); \
        if (!_req_ok) { \
            std::fprintf(stderr, "FATAL [line %d]: %s\n", __LINE__, std::string(msg).c_str()); \
            std::exit(1); \
        } \
    } while (0)

struct TempDirGuard {
    std::string path;
    explicit TempDirGuard(const char * prefix) {
        std::string tmpl = std::string("/tmp/") + prefix + "-XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * created = mkdtemp(buf.data());
        REQUIRE(created != nullptr, "mkdtemp failed");
        path = created;
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct EnvRestoreGuard {
    std::string name;
    bool had_old = false;
    std::string old_val;

    EnvRestoreGuard(const char * key, const char * val) : name(key) {
        if (const char * cur = std::getenv(key)) {
            had_old = true;
            old_val = cur;
        }
        if (val) {
            setenv(key, val, 1);
        } else {
            unsetenv(key);
        }
    }
    ~EnvRestoreGuard() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

static bool silent_progress(float, void *) { return true; }

static void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    const size_t base_seed = *static_cast<const size_t *>(userdata);
    size_t seed = base_seed;
    for (const char * p = tensor->name; *p; ++p) {
        seed = seed * 131u + static_cast<unsigned char>(*p);
    }
    std::mt19937 gen(static_cast<uint32_t>(seed));
    std::uniform_real_distribution<float> dis(-0.08f, 0.08f);
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) tmp[static_cast<size_t>(i)] = dis(gen);
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) tmp[static_cast<size_t>(i)] = ggml_fp32_to_fp16(dis(gen));
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

static void populate_vocab_and_template(gguf_context * gguf, llama_model_saver & ms) {
    constexpr size_t kVocabSize = 128;
    ms.add_kv(LLM_KV_VOCAB_SIZE,        static_cast<uint32_t>(kVocabSize));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,   "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID,  static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID,  static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID,  static_cast<uint32_t>(0));
    ms.add_kv(LLM_KV_TOKENIZER_CHAT_TEMPLATE,
              "{% for message in messages %}"
              "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
              "{% endfor %}"
              "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    std::vector<std::string> tok_strs(kVocabSize);
    std::vector<const char *> tok_ptrs(kVocabSize);
    std::vector<float> tok_scores(kVocabSize, 0.0f);
    std::vector<int32_t> tok_types(kVocabSize, 1);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    tok_strs[3] = "\xe2\x96\x81";
    for (int ch = 33; ch <= 126; ++ch) {
        tok_strs[static_cast<size_t>(4 + (ch - 33))] = std::string(1, static_cast<char>(ch));
    }
    tok_strs[98] = "\n";
    static const char * kExtra[29] = {
        "<|im_start|>", "<|im_end|>", "user", "assistant", "system",
        "hello", "world", "alpha", "beta", "gamma",
        "delta", "turn", "cache", "prefix", "paged",
        "spec", "smoke", "token", "query", "reply",
        "context", "memory", "server", "client", "status",
        "health", "metric", "stream", "check",
    };
    for (size_t i = 0; i < 29; ++i) {
        tok_strs[99 + i]   = kExtra[i];
        tok_scores[99 + i] = 1.0f;
    }
    tok_types[99]  = 3;
    tok_types[100] = 3;
    for (size_t i = 0; i < kVocabSize; ++i) tok_ptrs[i] = tok_strs[i].c_str();
    gguf_set_arr_str(gguf,  "tokenizer.ggml.tokens",     tok_ptrs.data(),   tok_ptrs.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  tok_types.size());
}

static llama_model_ptr init_cpu_model(gguf_context * gguf, size_t seed) {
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
    return llama_model_ptr(llama_model_init_from_user(gguf, set_tensor_data_det, &seed, mparams));
}

static std::string write_synthetic_qwen4_gguf(const std::string & path, uint32_t n_layer, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());
    const uint32_t n_embd = 64, n_head = 4, n_head_kv = 2, n_embd_head = 16, n_ff = 64;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({4, 4, 4, 4}));
    populate_vocab_and_template(gguf.get(), ms);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      static_cast<uint32_t>(8));
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) comp_ratios[il] = 4;
    }
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    static_cast<uint32_t>(2));

    llama_model_ptr model = init_cpu_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic qwen4 init failed");
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

static std::string write_synthetic_llama_gguf(const std::string & path, uint32_t n_layer, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    populate_vocab_and_template(gguf.get(), ms);

    llama_model_ptr model = init_cpu_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic llama init failed");
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

// ── Test 1: SHA-256 NIST vectors & Fingerprint Invalidation Matrix ───────────
static void test_kvsnap_sha256_and_fingerprint() {
    std::printf("[1/5] Testing SHA-256 NIST vectors & KvSnapFingerprint invalidation...\n");
    CHECK(mobiinfer::kvsnap_sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(mobiinfer::kvsnap_sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(mobiinfer::kvsnap_sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(mobiinfer::kvsnap_sha256_hex(
              "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
              "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu") ==
          "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
    {
        // NIST FIPS 180-4 1,000,000 x 'a' vector (exercises multi-block streaming path)
        std::string million_a(1000000, 'a');
        CHECK(mobiinfer::kvsnap_sha256_hex(million_a) ==
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

        // Multi-MiB unaligned file vs in-memory hash parity + empty file + directory rejection
        TempDirGuard sha_tmp("test-kvsnap-sha256");
        const std::string empty_path = sha_tmp.path + "/empty.bin";
        { std::ofstream ofs(empty_path, std::ios::binary | std::ios::trunc); }
        uint64_t empty_sz = 999;
        CHECK(mobiinfer::kvsnap_sha256_file(empty_path, &empty_sz) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        CHECK(empty_sz == 0);
        CHECK(mobiinfer::kvsnap_sha256_file(sha_tmp.path).empty());

        const size_t multi_len = 2 * 1024 * 1024 + 137; // > 1 MiB read buffer + odd tail
        std::vector<uint8_t> payload(multi_len + 3);
        for (size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
        }
        // Test unaligned pointer (offset +3) vs file hashing
        const std::string mem_digest = mobiinfer::kvsnap_sha256_hex(payload.data() + 3, multi_len);
        // Independent reference for this exact payload, including its +3 offset.
        CHECK(mem_digest == "cc7795deb5e4455d1d612c7718185ee53e1d82211303e30572d3c25d3579b11e");
        const std::string big_path = sha_tmp.path + "/multi.kvsnap";
        {
            std::ofstream ofs(big_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char *>(payload.data() + 3),
                      static_cast<std::streamsize>(multi_len));
        }
        uint64_t file_sz = 0;
        const std::string file_digest = mobiinfer::kvsnap_sha256_file(big_path, &file_sz);
        CHECK(file_sz == multi_len);
        CHECK(file_digest == mem_digest);
    }

    mobiinfer::KvSnapFingerprint base{};
    base.model_path = "/models/qwen4.gguf";
    base.model_size = 123456789ULL;
    base.model_mtime_ns = 1700000000123456789LL;
    base.n_ctx = 4096;
    base.draft_model_path = "/models/draft-dflash2-q4_0.gguf";
    base.draft_model_size = 987654321ULL;
    base.draft_model_mtime_ns = 1700000000987654321LL;
    base.speculative_mode = "d1:5:3,";
    base.kv_type_k = "f16";
    base.kv_type_v = "f16";
    base.kv_paged = false;
    base.system_prompt = "You are a helpful assistant.";
    base.chat_template_hash = mobiinfer::kvsnap_sha256_hex("tmpl-v1");

    const std::string k0 = base.compute_key();
    CHECK(mobiinfer::KvSnapStore::is_valid_key(k0));
    CHECK(k0 == base.compute_key());

    auto diff_check = [&](auto mutator, const char * field) {
        auto m = base;
        mutator(m);
        CHECK_MSG(m.compute_key() != k0, std::string("fingerprint did not change when mutating ") + field);
    };
    diff_check([](auto & f) { f.model_path = "/models/other.gguf"; }, "model_path");
    diff_check([](auto & f) { f.model_size += 1; }, "model_size");
    diff_check([](auto & f) { f.model_mtime_ns += 1; }, "model_mtime_ns");
    diff_check([](auto & f) { f.draft_model_path = "/models/draft-other.gguf"; }, "draft_model_path");
    diff_check([](auto & f) { f.draft_model_path.clear(); }, "draft_model_path_cleared");
    diff_check([](auto & f) { f.draft_model_size += 1; }, "draft_model_size");
    diff_check([](auto & f) { f.draft_model_mtime_ns += 1; }, "draft_model_mtime_ns");
    diff_check([](auto & f) { f.speculative_mode = "d0:0:"; }, "speculative_mode");
    diff_check([](auto & f) { f.n_ctx = 8192; }, "n_ctx");
    diff_check([](auto & f) { f.kv_type_k = "q8_0"; }, "kv_type_k");
    diff_check([](auto & f) { f.kv_type_v = "q8_0"; }, "kv_type_v");
    diff_check([](auto & f) { f.kv_paged = true; }, "kv_paged");
    diff_check([](auto & f) { f.attn_rot_k = 256; }, "attn_rot_k");
    diff_check([](auto & f) { f.attn_rot_v = 64; }, "attn_rot_v");
    diff_check([](auto & f) { f.system_prompt += " "; }, "system_prompt");
    diff_check([](auto & f) { f.chat_template_hash = mobiinfer::kvsnap_sha256_hex("tmpl-v2"); }, "chat_template_hash");

    // Length-prefix collision immunity: ("ab","c") vs ("a","bc")
    auto c1 = base; c1.kv_type_k = "ab"; c1.kv_type_v = "c";
    auto c2 = base; c2.kv_type_k = "a";  c2.kv_type_v = "bc";
    CHECK(c1.compute_key() != c2.compute_key());
}

// ── Test 2: KvSnapStore Atomic Commit, Corruption Fallback & LRU Quotas ──────
static void test_kvsnap_store_integrity_and_lru() {
    std::printf("[2/5] Testing KvSnapStore atomic commit, corruption cleanup & LRU eviction...\n");
    TempDirGuard tmp("test-kvsnap-store");
    mobiinfer::KvSnapConfig cfg{};
    cfg.max_entries = 3;
    cfg.max_total_bytes = 4096; // 4 KiB cap for deterministic byte-quota testing
    mobiinfer::KvSnapStore store(tmp.path + "/kvsnap", cfg);

    auto write_file = [](const std::string & p, const std::string & content) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
    };

    const std::string kA = mobiinfer::kvsnap_sha256_hex("snap-A");
    const std::string kB = mobiinfer::kvsnap_sha256_hex("snap-B");
    const std::string kC = mobiinfer::kvsnap_sha256_hex("snap-C");
    const std::string kD = mobiinfer::kvsnap_sha256_hex("snap-D");
    const std::string kBig = mobiinfer::kvsnap_sha256_hex("snap-BIG");

    // Reject path traversal & invalid keys
    mobiinfer::KvSnapEntry e{};
    CHECK(!mobiinfer::KvSnapStore::is_valid_key("../etc/passwd"));
    CHECK(!mobiinfer::KvSnapStore::is_valid_key("ABCDEF" + std::string(58, '0')));
    CHECK(!store.lookup_and_validate("../bad", e));

    // Commit A, B, C (each 1000 B -> total 3000 B <= 4096 B, count=3 <= 3)
    auto sA = store.make_staging_path(kA);
    write_file(sA, std::string(1000, 'A'));
    CHECK(store.commit_staged(kA, sA, 32, /*now_ms=*/100));

    auto sB = store.make_staging_path(kB);
    write_file(sB, std::string(1000, 'B'));
    CHECK(store.commit_staged(kB, sB, 40, /*now_ms=*/200));

    auto sC = store.make_staging_path(kC);
    write_file(sC, std::string(1000, 'C'));
    CHECK(store.commit_staged(kC, sC, 48, /*now_ms=*/300));

    auto st = store.stats();
    CHECK(st.entry_count == 3);
    CHECK(st.total_bytes == 3000);

    // Oversized single snapshot (> 4096 B) must be rejected WITHOUT evicting A/B/C
    auto sBig = store.make_staging_path(kBig);
    write_file(sBig, std::string(5000, 'X'));
    CHECK(!store.commit_staged(kBig, sBig, 100, /*now_ms=*/320));
    CHECK(!std::filesystem::exists(sBig));
    CHECK(store.stats().entry_count == 3);

    // Touch A at t=350 -> B (t=200) is now the LRU victim!
    CHECK(store.lookup_and_validate(kA, e, /*now_ms=*/350));
    CHECK(e.n_tokens == 32 && e.file_size == 1000);

    // Commit D at t=400 -> B must be evicted; A, C, D remain!
    auto sD = store.make_staging_path(kD);
    write_file(sD, std::string(1000, 'D'));
    CHECK(store.commit_staged(kD, sD, 56, /*now_ms=*/400));

    CHECK(!store.lookup_and_validate(kB, e, 410));
    CHECK(store.lookup_and_validate(kA, e, 410));
    CHECK(store.lookup_and_validate(kC, e, 410));
    CHECK(store.lookup_and_validate(kD, e, 410));
    CHECK(store.stats().entry_count == 3);

    // Byte quota eviction: insert 2500 B entry E at t=500 -> must evict oldest until total <= 4096 B
    const std::string kE = mobiinfer::kvsnap_sha256_hex("snap-E");
    auto sE = store.make_staging_path(kE);
    write_file(sE, std::string(2500, 'E'));
    CHECK(store.commit_staged(kE, sE, 80, /*now_ms=*/500));
    st = store.stats();
    CHECK(st.total_bytes <= cfg.max_total_bytes);
    CHECK(st.entry_count <= 2);
    CHECK(store.lookup_and_validate(kE, e, 510));

    // Bit-flip corruption detection & silent auto-delete
    {
        std::fstream fs(e.snap_path, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(123);
        char flipped = 'Z';
        fs.write(&flipped, 1);
        fs.flush();
    }
    CHECK(!store.lookup_and_validate(kE, e, 520));
    CHECK(!std::filesystem::exists(tmp.path + "/kvsnap/" + kE + ".kvsnap"));
    CHECK(!std::filesystem::exists(tmp.path + "/kvsnap/" + kE + ".meta"));

    // Truncation corruption detection & silent auto-delete
    const std::string kF = mobiinfer::kvsnap_sha256_hex("snap-F");
    auto sF = store.make_staging_path(kF);
    write_file(sF, std::string(800, 'F'));
    CHECK(store.commit_staged(kF, sF, 24, /*now_ms=*/600));
    CHECK(store.lookup_and_validate(kF, e, 610));
    std::filesystem::resize_file(e.snap_path, 400);
    CHECK(!store.lookup_and_validate(kF, e, 620));
    CHECK(!std::filesystem::exists(tmp.path + "/kvsnap/" + kF + ".kvsnap"));
    CHECK(!std::filesystem::exists(tmp.path + "/kvsnap/" + kF + ".meta"));

    // Leftover temp sweep (including `.tmp*.dft`)
    const std::string stray_tmp = tmp.path + "/kvsnap/" + kF + ".kvsnap.tmp.999.1";
    const std::string stray_dft_tmp = stray_tmp + ".dft";
    write_file(stray_tmp, "half-written");
    write_file(stray_dft_tmp, "half-dft");
    store.sweep_temp_files();
    CHECK(!std::filesystem::exists(stray_tmp));
    CHECK(!std::filesystem::exists(stray_dft_tmp));

    // Draft sidecar (`.dft`) commit, validation, corruption auto-delete & quota accounting
    const std::string kG = mobiinfer::kvsnap_sha256_hex("snap-G-with-dft");
    auto sG = store.make_staging_path(kG);
    write_file(sG, std::string(1000, 'G'));
    write_file(sG + ".dft", std::string(300, 'd'));
    CHECK(store.commit_staged(kG, sG, 41, /*now_ms=*/700));
    CHECK(store.lookup_and_validate(kG, e, 710));
    CHECK(e.file_size == 1000 && e.dft_size == 300 && e.total_size() == 1300);
    CHECK(std::filesystem::exists(e.snap_path + ".dft"));
    // Corrupt `.dft` sidecar -> must silently delete primary + sidecar + meta
    {
        std::fstream fs(e.snap_path + ".dft", std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(10);
        char bad = 'X';
        fs.write(&bad, 1);
        fs.flush();
    }
    CHECK(!store.lookup_and_validate(kG, e, 720));
    CHECK(!std::filesystem::exists(tmp.path + "/kvsnap/" + kG + ".kvsnap"));
    CHECK(!std::filesystem::exists(tmp.path + "/kvsnap/" + kG + ".kvsnap.dft"));
    CHECK(!std::filesystem::exists(tmp.path + "/kvsnap/" + kG + ".meta"));
}

// Helper to run server_context tasks synchronously in tests.
struct EmbeddedServerContext {
    server_context srv;
    std::thread worker;

    EmbeddedServerContext(const std::string & model_path,
                          const std::string & draft_path,
                          int n_ctx,
                          bool kv_paged) {
        common_params p{};
        p.model.path = model_path;
        p.n_ctx = n_ctx;
        p.n_batch = 128;
        p.n_ubatch = 128;
        p.n_parallel = 1;
        p.n_gpu_layers = 0;
        p.n_ctx_checkpoints = 1;
        p.warmup = false;
        p.ctx_shift = false;
        p.kv_paged = kv_paged;
        p.kv_paged_explicit = true;
        p.kv_page_size = 64;
        p.kv_paged_init_pages = 1;
        p.cpuparams.n_threads = 2;
        p.cpuparams_batch.n_threads = 2;
        p.sampling.temp = 0.0f;
        p.sampling.seed = 42;
        if (!draft_path.empty()) {
            p.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE};
            p.speculative.draft.mparams.path = draft_path;
            p.speculative.draft.n_gpu_layers = 0;
            p.speculative.draft.n_max = 3;
            p.speculative.draft.cpuparams.n_threads = 2;
            p.speculative.draft.cpuparams_batch.n_threads = 2;
        }
        REQUIRE(srv.load_model(p), "server_context::load_model failed");
        worker = std::thread([this] { srv.start_loop(); });
    }

    ~EmbeddedServerContext() {
        srv.terminate();
        if (worker.joinable()) worker.join();
    }

    struct CmplOut {
        bool ok = false;
        std::string content;
        int32_t cache_n = 0;
        int32_t prompt_n = 0;
        int32_t predicted_n = 0;
    };

    CmplOut complete(const std::string & prompt, int n_predict, bool cache_prompt) {
        CmplOut out{};
        auto rd = srv.get_response_reader();
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        task.cli = true;
        task.cli_prompt = prompt;
        task.params.n_predict = n_predict;
        task.params.stream = false;
        task.params.cache_prompt = cache_prompt;
        task.params.sampling.temp = 0.0f;
        task.params.sampling.seed = 42;
        task.params.sampling.ignore_eos = true;
        rd.post_task(std::move(task));
        while (auto res = rd.next([] { return false; })) {
            if (res->is_error()) {
                return out;
            }
            if (auto * fin = dynamic_cast<server_task_result_cmpl_final *>(res.get())) {
                out.ok = true;
                out.content = fin->content;
                out.cache_n = fin->timings.cache_n;
                out.prompt_n = fin->timings.prompt_n;
                out.predicted_n = fin->timings.predicted_n;
                break;
            }
        }
        return out;
    }

    bool slot_erase() {
        auto rd = srv.get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = 0;
        rd.post_task(std::move(task));
        auto res = rd.next([] { return false; });
        return res && !res->is_error();
    }

    bool slot_save(const std::string & filepath, size_t & out_tokens, size_t & out_bytes) {
        auto rd = srv.get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = 0;
        task.slot_action.filename = "snap.kvsnap";
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
        auto res = rd.next([] { return false; });
        if (!res || res->is_error()) return false;
        auto * sl = dynamic_cast<server_task_result_slot_save_load *>(res.get());
        if (!sl) return false;
        out_tokens = sl->n_tokens;
        out_bytes = sl->n_bytes;
        return out_tokens > 0 && out_bytes > 0;
    }

    bool slot_restore(const std::string & filepath, size_t & out_tokens, size_t & out_bytes) {
        auto rd = srv.get_response_reader();
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = 0;
        task.slot_action.filename = "snap.kvsnap";
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
        auto res = rd.next([] { return false; });
        if (!res || res->is_error()) return false;
        auto * sl = dynamic_cast<server_task_result_slot_save_load *>(res.get());
        if (!sl) return false;
        out_tokens = sl->n_tokens;
        out_bytes = sl->n_bytes;
        return out_tokens > 0 && out_bytes > 0;
    }
};

// ── Test 3: Hybrid GDN (Qwen4) SLOT_RESTORE exact_recr_tail + IDLE_EVICT ─────
static void test_hybrid_gdn_kvsnap_e2e_parity() {
    std::printf("[3/5] Testing Hybrid GDN (Qwen4) .kvsnap save/restore exact parity & IDLE_EVICT...\n");
    TempDirGuard tmp("test-kvsnap-hybrid");
    const std::string qwen4_gguf = write_synthetic_qwen4_gguf(tmp.path + "/qwen4.gguf", 4, 512, 1337);
    const std::string offload_dir = tmp.path + "/offload";
    std::filesystem::create_directories(offload_dir);
    EnvRestoreGuard evict_dir_guard("LLAMA_KV_OFFLOAD_DIR", offload_dir.c_str());

    mobiinfer::KvSnapStore store(tmp.path + "/kvsnap", {3, 32ULL * 1024ULL * 1024ULL});
    EmbeddedServerContext esc(qwen4_gguf, "", 512, /*kv_paged=*/true);

    const std::string sys_prefix =
        "<|im_start|>system\n"
        "alpha beta gamma delta context memory server client status health metric stream check "
        "alpha beta gamma delta context memory server client status\n"
        "<|im_end|>\n";
    const std::string user_suffix =
        "<|im_start|>user\nhello world query reply check<|im_end|>\n<|im_start|>assistant\n";
    const std::string full_prompt = sys_prefix + user_suffix;

    // 1. Cold baseline (cache_prompt = false)
    const auto baseline = esc.complete(full_prompt, 12, /*cache_prompt=*/false);
    REQUIRE(baseline.ok, "hybrid baseline completion failed");
    CHECK(baseline.cache_n == 0);
    CHECK(baseline.predicted_n == 12);

    // 2. Capture system-prompt-only snapshot (n_predict = 0 -> SLOT_SAVE -> commit_staged)
    CHECK(esc.slot_erase());
    const auto pre = esc.complete(sys_prefix, 0, /*cache_prompt=*/false);
    REQUIRE(pre.ok && pre.prompt_n >= 4, "sys_prefix n_predict=0 prefill failed");
    const int32_t expected_sys_tokens = pre.prompt_n;

    const std::string key = mobiinfer::kvsnap_sha256_hex("qwen4-sys");
    const std::string staged = store.make_staging_path(key);
    size_t saved_toks = 0, saved_bytes = 0;
    REQUIRE(esc.slot_save(staged, saved_toks, saved_bytes), "SLOT_SAVE failed");
    CHECK(static_cast<int32_t>(saved_toks) == expected_sys_tokens);
    REQUIRE(store.commit_staged(key, staged, saved_toks), "commit_staged failed");

    // 3. Erase slot completely, restore from `.kvsnap`, and verify 100% cache hit & logits parity!
    CHECK(esc.slot_erase());
    mobiinfer::KvSnapEntry entry{};
    REQUIRE(store.lookup_and_validate(key, entry), "lookup_and_validate failed");
    size_t rest_toks = 0, rest_bytes = 0;
    REQUIRE(esc.slot_restore(entry.snap_path, rest_toks, rest_bytes), "SLOT_RESTORE failed");
    CHECK(static_cast<int32_t>(rest_toks) == expected_sys_tokens);

    const auto restored = esc.complete(full_prompt, 12, /*cache_prompt=*/true);
    REQUIRE(restored.ok, "hybrid restored completion failed");
    CHECK_MSG(restored.cache_n == expected_sys_tokens,
              "expected full sys_prefix cache hit=" + std::to_string(expected_sys_tokens) +
              ", got cache_n=" + std::to_string(restored.cache_n));
    CHECK(restored.prompt_n == baseline.prompt_n - expected_sys_tokens);
    CHECK_MSG(restored.content == baseline.content,
              "hybrid restored output diverged from cold baseline!");

    // 4. IDLE_EVICT after SLOT_RESTORE must auto-restore cleanly with exact parity
    CHECK(esc.slot_erase());
    REQUIRE(esc.slot_restore(entry.snap_path, rest_toks, rest_bytes), "second SLOT_RESTORE failed");
    const size_t evicted_bytes = esc.srv.kv_flash_offload(/*idle_full_evict=*/true);
    CHECK(evicted_bytes > 0);
    const auto post_evict = esc.complete(full_prompt, 12, /*cache_prompt=*/true);
    REQUIRE(post_evict.ok, "post-IDLE_EVICT completion failed");
    CHECK_MSG(post_evict.cache_n == expected_sys_tokens,
              "post-IDLE_EVICT cache_n=" + std::to_string(post_evict.cache_n));
    CHECK(post_evict.content == baseline.content);

    // 4b. Dirty-slot in-session New Chat restore (NO SLOT_ERASE before SLOT_RESTORE!)
    // Pollute slot 0 past the first KV page boundary (> 64 tokens) with an unrelated conversation,
    // then SLOT_RESTORE directly on Hybrid GDN + paged KV + indexer cache and assert bit-exact parity.
    {
        const auto dirty_turn = esc.complete(
                "<|im_start|>system\nstatus health metric stream request response client server<|im_end|>\n"
                "<|im_start|>user\nalpha beta gamma delta epsilon zeta eta theta iota kappa<|im_end|>\n"
                "<|im_start|>assistant\n",
                64, /*cache_prompt=*/false);
        REQUIRE(dirty_turn.ok, "dirty turn before in-session SLOT_RESTORE failed");
        size_t rtoks_dirty = 0, rbytes_dirty = 0;
        REQUIRE(esc.slot_restore(entry.snap_path, rtoks_dirty, rbytes_dirty),
                "dirty-slot in-session SLOT_RESTORE failed");
        const auto restored_dirty = esc.complete(full_prompt, 12, /*cache_prompt=*/true);
        REQUIRE(restored_dirty.ok, "completion after dirty-slot SLOT_RESTORE failed");
        CHECK(restored_dirty.cache_n == expected_sys_tokens);
        CHECK_MSG(restored_dirty.content == baseline.content,
                  "dirty-slot in-session SLOT_RESTORE diverged from cold baseline!");
    }

    // 5. Corrupted .kvsnap file -> safe delete + seamless fallback to cold prefill
    {
        std::fstream fs(entry.snap_path, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(16);
        char bad = 0x5A;
        fs.write(&bad, 1);
        fs.flush();
    }
    mobiinfer::KvSnapEntry missing{};
    CHECK(!store.lookup_and_validate(key, missing));
    CHECK(!std::filesystem::exists(entry.snap_path));
    const auto fallback = esc.complete(full_prompt, 12, /*cache_prompt=*/false);
    REQUIRE(fallback.ok, "fallback completion after corrupt kvsnap failed");
    CHECK(fallback.content == baseline.content);

    std::printf("  Hybrid GDN .kvsnap E2E: sys_toks=%d cache_n=%d (100%% hit), exact parity + IDLE_EVICT + corrupt fallback PASS\n",
                expected_sys_tokens, restored.cache_n);
}

// ── Test 4: Speculative Draft (`ctx_dft`) Alignment on SLOT_RESTORE ──────────
static void test_speculative_kvsnap_alignment() {
    std::printf("[4/5] Testing speculative ctx_dft alignment after SLOT_RESTORE...\n");
    TempDirGuard tmp("test-kvsnap-spec");
    const std::string tgt_gguf = write_synthetic_llama_gguf(tmp.path + "/tgt.gguf", 2, 512, 2025);
    const std::string dft_gguf = write_synthetic_llama_gguf(tmp.path + "/dft.gguf", 1, 512, 2026);

    EmbeddedServerContext esc(tgt_gguf, dft_gguf, 512, /*kv_paged=*/false);
    const std::string sys_prefix = "<|im_start|>system\nalpha beta gamma delta context memory server client<|im_end|>\n";
    const std::string full_prompt = sys_prefix + "<|im_start|>user\nhello world check<|im_end|>\n<|im_start|>assistant\n";

    // Cold baseline with speculative decoding
    const auto baseline = esc.complete(full_prompt, 10, /*cache_prompt=*/false);
    REQUIRE(baseline.ok && baseline.predicted_n == 10, "spec baseline failed");

    // Save sys_prefix snapshot
    CHECK(esc.slot_erase());
    const auto pre = esc.complete(sys_prefix, 0, /*cache_prompt=*/false);
    REQUIRE(pre.ok && pre.prompt_n >= 4, "spec sys prefill failed");
    const std::string snap_path = tmp.path + "/spec.kvsnap";
    size_t stoks = 0, sbytes = 0;
    REQUIRE(esc.slot_save(snap_path, stoks, sbytes), "spec SLOT_SAVE failed");
    CHECK(std::filesystem::exists(snap_path + ".dft"));

    // Pollute slot with an unrelated conversation (fills both ctx_tgt & ctx_dft)
    const auto noise = esc.complete("<|im_start|>user\nstatus health metric stream<|im_end|>\n<|im_start|>assistant\n",
                                    8, /*cache_prompt=*/false);
    REQUIRE(noise.ok, "noise turn failed");

    // 1) Restore WITH `.dft` sidecar -> both ctx_tgt & ctx_dft restored cleanly
    size_t rtoks = 0, rbytes = 0;
    REQUIRE(esc.slot_restore(snap_path, rtoks, rbytes), "spec SLOT_RESTORE with .dft failed");
    const auto restored = esc.complete(full_prompt, 10, /*cache_prompt=*/true);
    REQUIRE(restored.ok, "spec restored completion failed");
    CHECK(restored.cache_n == pre.prompt_n);
    CHECK_MSG(restored.content == baseline.content, "spec restored output diverged from cold baseline!");

    // 2) Restore WITHOUT `.dft` sidecar -> must safely clear stale ctx_dft and still match baseline
    std::error_code ec;
    std::filesystem::remove(snap_path + ".dft", ec);
    REQUIRE(esc.slot_restore(snap_path, rtoks, rbytes), "spec SLOT_RESTORE without .dft failed");
    const auto restored_no_dft = esc.complete(full_prompt, 10, /*cache_prompt=*/true);
    REQUIRE(restored_no_dft.ok, "spec restored (no .dft) completion failed");
    CHECK(restored_no_dft.cache_n == pre.prompt_n);
    CHECK_MSG(restored_no_dft.content == baseline.content, "spec restored (no .dft) output diverged!");
}

// ── Test 5: Progressive Boot Planning, Equivalence, RAM Guard & Thread Safety ─
static void test_progressive_boot_planner_and_concurrency() {
    std::printf("[5/5] Testing Progressive Boot planner (W=64->176), env parsing & concurrency...\n");

    // 5A. Env parsing verification
    {
        EnvRestoreGuard g1("LLAMA_MOE_PROGRESSIVE_BOOT", "1");
        EnvRestoreGuard g2("LLAMA_MOE_BOOT_WINDOW", "64");
        EnvRestoreGuard g3("LLAMA_MOE_BOOT_STEP_CHUNKS", "6");
        const auto env = llama_moe_env_config::from_env();
        CHECK(env.chunk_progressive_boot == true);
        CHECK(env.chunk_boot_window() == 64);
        CHECK(env.chunk_boot_step_chunks() == 6);
    }

    // 5B. Non-uniform entropy-weighted 40-layer Qwen4 plan equivalence (W_boot=64 -> W_full=176)
    const int32_t n_pl = 40;
    const int32_t base_n = 1;
    const int32_t chunks = 4; // 4 * 48 = 192 virtual slots, budget = 148 chunks (~177.6 avg)
    const int32_t chunk_slots = 48;
    const int32_t cap_chunks = 148;
    std::vector<int32_t> order(n_pl), target_wt(n_pl), evict_prio(n_pl);
    for (int32_t i = 0; i < n_pl; ++i) {
        order[i] = i;
        target_wt[i] = (i < 10 || i >= 35) ? 190 : 140;
        evict_prio[i] = 1000 - target_wt[i];
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return evict_prio[a] < evict_prio[b];
    });

    llama_moe::progressive_boot_config sync_cfg{};
    sync_cfg.enabled = false;
    const auto full_plan = llama_moe::plan_progressive_boot(
            n_pl, base_n, chunks, chunk_slots, cap_chunks,
            order, target_wt, evict_prio, /*any_evict_weight=*/true, sync_cfg);

    llama_moe::progressive_boot_config pb_cfg{};
    pb_cfg.enabled = true;
    pb_cfg.boot_window_slots = 64; // ceil(64/48) = 2 chunks/layer -> sync_cap = 80 chunks (40 growth)
    pb_cfg.step_chunks = 8;
    const auto pb_plan = llama_moe::plan_progressive_boot(
            n_pl, base_n, chunks, chunk_slots, cap_chunks,
            order, target_wt, evict_prio, /*any_evict_weight=*/true, pb_cfg);

    CHECK(pb_plan.boot_chunks_per_layer == 2);
    CHECK(pb_plan.sync_cap_chunks == 80);
    CHECK(pb_plan.target_chunks == cap_chunks);
    CHECK(pb_plan.sync_ops.size() == 40);
    CHECK(pb_plan.deferred_ops.size() == static_cast<size_t>(cap_chunks - 80));
    CHECK(pb_plan.sync_ops.size() + pb_plan.deferred_ops.size() == full_plan.sync_ops.size());

    // Exact element-by-element sequence identity (sync + deferred == full sync prealloc!)
    for (size_t i = 0; i < pb_plan.sync_ops.size(); ++i) {
        CHECK(pb_plan.sync_ops[i].pl == full_plan.sync_ops[i].pl);
        CHECK(pb_plan.sync_ops[i].chunk == full_plan.sync_ops[i].chunk);
    }
    for (size_t i = 0; i < pb_plan.deferred_ops.size(); ++i) {
        const size_t fi = pb_plan.sync_ops.size() + i;
        CHECK(pb_plan.deferred_ops[i].pl == full_plan.sync_ops[fi].pl);
        CHECK(pb_plan.deferred_ops[i].chunk == full_plan.sync_ops[fi].chunk);
    }

    // 5C. Multi-threaded race test: 4 concurrent observer threads + 1 sole owner stepping
    llama_moe::progressive_boot_state state;
    state.arm(pb_plan.deferred_ops, pb_plan.target_chunks, /*now_ns=*/1000);
    CHECK(state.pending());

    std::set<std::pair<int32_t, int32_t>> resident;
    for (int32_t pl = 0; pl < n_pl; ++pl) {
        for (int32_t g = 0; g < base_n; ++g) resident.insert({pl, g});
    }
    for (const auto & op : pb_plan.sync_ops) resident.insert({op.pl, op.chunk});
    // Pre-mark 3 deferred chunks as already allocated by shortage to verify duplicate skip
    resident.insert({pb_plan.deferred_ops[0].pl, pb_plan.deferred_ops[0].chunk});
    resident.insert({pb_plan.deferred_ops[5].pl, pb_plan.deferred_ops[5].chunk});
    resident.insert({pb_plan.deferred_ops[10].pl, pb_plan.deferred_ops[10].chunk});

    std::atomic<bool> stop_observers{false};
    std::atomic<bool> observer_err{false};
    std::vector<std::thread> observers;
    for (int t = 0; t < 4; ++t) {
        observers.emplace_back([&] {
            size_t prev_rem = pb_plan.deferred_ops.size() + 1;
            while (!stop_observers.load(std::memory_order_acquire)) {
                const bool p = state.pending();
                const size_t rem = state.remaining();
                if (rem > prev_rem) {
                    observer_err.store(true, std::memory_order_release);
                }
                prev_rem = rem;
                if (!p && rem != 0) {
                    observer_err.store(true, std::memory_order_release);
                }
                std::this_thread::yield();
            }
        });
    }

    int64_t fake_ns = 1000;
    int32_t steps = 0;
    while (state.pending()) {
        const auto sr = state.run_step(
                /*max_chunks=*/6, /*max_ms=*/25,
                [&](int32_t pl, int32_t g) { return resident.count({pl, g}) > 0; },
                [&]() { return true; },
                [&](int32_t pl, int32_t g) -> size_t {
                    if (resident.count({pl, g}) > 0) return 0; // must never double-alloc!
                    resident.insert({pl, g});
                    fake_ns += 1000000LL;
                    return 48ULL * 1024ULL * 1024ULL;
                },
                [&]() { return fake_ns; });
        CHECK(!sr.ram_stopped);
        CHECK(sr.allocated_chunks <= 6);
        ++steps;
        REQUIRE(steps < 100, "progressive_boot_state failed to terminate");
    }

    stop_observers.store(true, std::memory_order_release);
    for (auto & th : observers) th.join();

    CHECK(!observer_err.load());
    CHECK(!state.pending());
    CHECK(state.remaining() == 0);
    CHECK(static_cast<int32_t>(resident.size()) == cap_chunks);
    CHECK(state.total_allocated_chunks() == static_cast<int32_t>(pb_plan.deferred_ops.size() - 3));

    // 5D. RAM-guard cutoff test: stops cleanly when can_alloc_more() returns false
    llama_moe::progressive_boot_state ram_state;
    ram_state.arm(pb_plan.deferred_ops, pb_plan.target_chunks, 0);
    int32_t budget_left = 5;
    const auto ram_res = ram_state.run_step(
            /*max_chunks=*/16, /*max_ms=*/0,
            [](int32_t, int32_t) { return false; },
            [&]() { return budget_left > 0; },
            [&](int32_t, int32_t) -> size_t {
                --budget_left;
                return 1024;
            },
            []() { return int64_t(0); });
    CHECK(ram_res.allocated_chunks == 5);
    CHECK(ram_res.ram_stopped);
    CHECK(ram_res.completed_now);
    CHECK(!ram_state.pending());

    // 5E. Elastic shrink vs Progressive Boot thrash-prevention test:
    // Simulate pressure shrink cancelling pending boot + live pager->budget() clamp;
    // verify zero chunks are re-allocated after shrink (no alloc<->evict thrash).
    {
        llama_moe::progressive_boot_state shrink_state;
        shrink_state.arm(pb_plan.deferred_ops, pb_plan.target_chunks, 0);
        int32_t live_resident = pb_plan.sync_cap_chunks;
        int32_t live_budget = pb_plan.target_chunks;

        // First partial step expands 4 chunks normally (capture target_chunks before run_step,
        // mirroring llama-moe-slot-pool.cpp::progressive_boot_step)
        const int32_t shrink_target = shrink_state.target_chunks();
        const auto s1 = shrink_state.run_step(
                /*max_chunks=*/4, /*max_ms=*/0,
                [](int32_t, int32_t) { return false; },
                [&]() {
                    const int32_t cap = std::min(shrink_target, live_budget);
                    return live_resident < cap;
                },
                [&](int32_t, int32_t) -> size_t {
                    ++live_resident;
                    return 1024;
                },
                []() { return int64_t(0); });
        CHECK(s1.allocated_chunks == 4);
        CHECK(shrink_state.pending());

        // Elastic pressure_step() shrinks 6 chunks, lowers live_budget = live_resident, and cancels boot
        live_resident -= 6;
        live_budget = live_resident;
        shrink_state.cancel();
        CHECK(!shrink_state.pending());

        // Subsequent boot_pacer / tick call must allocate 0 chunks (no thrash!)
        int32_t post_shrink_allocs = 0;
        const auto s2 = shrink_state.run_step(
                /*max_chunks=*/8, /*max_ms=*/0,
                [](int32_t, int32_t) { return false; },
                [&]() { return live_resident < std::min(shrink_target, live_budget); },
                [&](int32_t, int32_t) -> size_t {
                    ++post_shrink_allocs;
                    return 1024;
                },
                []() { return int64_t(0); });
        CHECK(s2.allocated_chunks == 0);
        CHECK(post_shrink_allocs == 0);
        CHECK(!shrink_state.pending());

        // Also test live_budget clamping alone (even before cancel): never exceeds shrunk live_budget
        llama_moe::progressive_boot_state clamp_state;
        clamp_state.arm(pb_plan.deferred_ops, pb_plan.target_chunks, 0);
        const int32_t clamp_target = clamp_state.target_chunks();
        int32_t clamped_resident = 90;
        const int32_t shrunk_budget = 92; // only 2 chunks below shrunk live budget
        const auto s3 = clamp_state.run_step(
                /*max_chunks=*/16, /*max_ms=*/0,
                [](int32_t, int32_t) { return false; },
                [&]() { return clamped_resident < std::min(clamp_target, shrunk_budget); },
                [&](int32_t, int32_t) -> size_t {
                    ++clamped_resident;
                    return 1024;
                },
                []() { return int64_t(0); });
        CHECK(s3.allocated_chunks == 2);
        CHECK(clamped_resident == shrunk_budget);
        CHECK(s3.ram_stopped);
        CHECK(!clamp_state.pending());
    }
}

} // namespace

int main() {
    llama_backend_init();
    test_kvsnap_sha256_and_fingerprint();
    test_kvsnap_store_integrity_and_lru();
    test_hybrid_gdn_kvsnap_e2e_parity();
    test_speculative_kvsnap_alignment();
    test_progressive_boot_planner_and_concurrency();
    llama_backend_free();

    std::printf("test-moe-kvsnap-progressive-boot: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
