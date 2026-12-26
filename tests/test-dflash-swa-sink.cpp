// Host C++ unit & integration tests for DFlash2 / SWA Attention-Sink (`n_swa_sink`).
//
// Verifies:
//   1. `llama_hparams::is_masked_swa` truth table for n_swa_sink = 0, (2048, 128), and (4096, 128)
//      across all boundary positions (0, 127, 128, p1-local_win, p1-local_win+1, p1, p1+1).
//   2. Real `llama_kv_cache_iswa` / `llama_kv_cache` over 8192 tokens with n_swa=2048, n_swa_sink=128:
//      - Sink positions [0, 128) are NEVER evicted across 8192 tokens.
//      - Middle positions [128, 6272) ARE evicted.
//      - Tail positions [6272, 8192) ARE retained.
//      - Total active cells <= 2048 (+0 MiB extra KV memory vs n_swa_sink=0!).
//      - Real `set_input_kq_mask` output matches exact sink+local attention mask (causal & non-causal).
//   3. `server_dflash_swa_*` chunk-selection logic across n_prompt = 512, 2048, 2100 (split chunk 0!),
//      4096, 8192, 16384:
//      - Kept positions are strictly sorted, unique, equal to
//        [0, n_swa_sink) U [max(n_swa_sink, n_prompt - local_win), n_prompt).
//      - End-to-end skipped prefill on real `llama_kv_cache_iswa` succeeds (via `allow_pos_gap`)
//        and produces identical retained positions & kq_mask to full token-by-token eviction!
//   4. Backward compatibility (`n_swa_sink == 0`), GGUF metadata loading
//      (`dflash.attention.sliding_window_sink`), `LLAMA_DFLASH_SWA_SINK` / `LLAMA_DFLASH_SWA`
//      env overrides + invalid-value clamping/rejection, and multi-turn `seq_rm` rollback safety.

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-hparams.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-kv-cache-iswa.h"
#include "../src/llama-kv-snapshot-store.h"
#include "../src/llama-model-config.h"
#include "../src/llama-model-saver.h"
#include "server-dflash-swa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

struct ScopedEnv {
    std::string key;
    bool        had_old = false;
    std::string old_val;

    ScopedEnv(const char * k, const char * v) : key(k) {
        if (const char * cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        set(v);
    }

    ~ScopedEnv() {
        if (had_old) {
            set(old_val.c_str());
        } else {
            set(nullptr);
        }
    }

    void set(const char * v) {
#ifdef _WIN32
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) {
            setenv(key.c_str(), v, 1);
        } else {
            unsetenv(key.c_str());
        }
#endif
    }
};

static bool silent_progress(float, void *) {
    return true;
}

static void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen((uint32_t) (hasher(tensor->name) + *(const size_t *) userdata));
    std::normal_distribution<float> dis(0.0f, 0.02f);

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
    } else if (tensor->type == GGML_TYPE_I32) {
        std::vector<int32_t> tmp((size_t) ne, 0);
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

static std::vector<ggml_backend_dev_t> cpu_only_devices() {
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

// Synthetic Gemma3 model, all-SWA unless a mixed pattern is requested.
static llama_model_ptr make_synthetic_all_swa_model(
        uint32_t n_ctx_train,
        uint32_t n_swa,
        uint32_t n_swa_sink,
        size_t   seed = 1337,
        uint32_t pattern = 0) {
    gguf_context_ptr gguf_ctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_GEMMA3, gguf_ctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_embd  = 32;
    const uint32_t n_head  = 2;
    const uint32_t n_layer = 2;
    const uint32_t n_ff    = 64;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_GEMMA3));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          n_embd / n_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        n_embd / n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                10000.0f);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,      n_swa);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    if (n_swa_sink > 0) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_SINK, n_swa_sink);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");

    auto devs = cpu_only_devices();
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs.data();

    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data_det, &seed, mparams));
    CHECK(model != nullptr);
    return model;
}

// Synthetic DFlash model for testing DFlash GGUF metadata & LLAMA_DFLASH_SWA* env overrides.
static llama_model_ptr make_synthetic_dflash_model(
        uint32_t n_ctx_train,
        uint32_t n_swa,
        uint32_t n_swa_sink,
        size_t   seed = 4242,
        uint32_t n_embd = 32,
        uint32_t n_head = 2) {
    gguf_context_ptr gguf_ctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DFLASH, gguf_ctx.get());

    const uint32_t n_vocab = 64;
    const uint32_t n_layer = 2;
    const uint32_t n_ff    = n_embd * 2;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,          llm_arch_name(LLM_ARCH_DFLASH));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                    n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,                n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,              n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                   n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,           n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,          n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,       n_head);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,          n_embd / n_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,        n_embd / n_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                10000.0f);
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,             uint32_t(8));
    std::vector<int32_t> target_layers = { 0, 1 };
    ms.add_kv(LLM_KV_TARGET_LAYERS,                 target_layers);
    if (n_swa > 0) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,      n_swa);
        std::vector<uint32_t> swa_pat(n_layer, 1u);
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, swa_pat);
    }
    if (n_swa_sink > 0) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_SINK, n_swa_sink);
    }
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,               "no_vocab");

    auto devs = cpu_only_devices();
    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    mparams.devices           = devs.data();

    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data_det, &seed, mparams));
    CHECK(model != nullptr);
    return model;
}

static size_t get_kv_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [buft, data] : llama_get_memory_breakdown(ctx)) {
        (void) buft;
        total += data.context;
    }
    return total;
}

static std::set<llama_pos> collect_kv_positions(const llama_kv_cache * kv, llama_seq_id seq_id) {
    std::set<llama_pos> out;
    const auto & cells = kv->get_cells(seq_id);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            const llama_pos p = cells.pos_get(i);
            CHECK(out.insert(p).second); // no duplicate positions in KV!
        }
    }
    return out;
}

static int decode_pos_list(llama_context * ctx, const std::vector<llama_pos> & positions, llama_seq_id seq_id) {
    if (positions.empty()) {
        return 0;
    }
    llama_batch batch = llama_batch_init((int32_t) positions.size(), 0, 1);
    batch.n_tokens = (int32_t) positions.size();
    for (size_t i = 0; i < positions.size(); ++i) {
        batch.token[i]     = (llama_token) ((positions[i] * 17 + 3) % 64);
        batch.pos[i]       = positions[i];
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = (i + 1 == positions.size()) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

// ---------------------------------------------------------------------------
// Test 1: `is_masked_swa` truth table
// ---------------------------------------------------------------------------
static void test_is_masked_swa_truth_table() {
    std::printf("[Test 1] is_masked_swa truth table...\n");

    // 1a. n_swa_sink = 0 (legacy SWA=2048): 100% bit-identical to 4-arg call
    for (llama_pos p1 : { 0, 1, 127, 128, 2047, 2048, 2049, 4096, 8191 }) {
        for (llama_pos p0 : { 0, 1, 127, 128, std::max(0, p1 - 2048), std::max(0, p1 - 2047), p1, p1 + 1 }) {
            const bool ref = llama_hparams::is_masked_swa(2048, LLAMA_SWA_TYPE_STANDARD, p0, p1);
            const bool got = llama_hparams::is_masked_swa(2048, LLAMA_SWA_TYPE_STANDARD, p0, p1, 0);
            CHECK(ref == got);
            CHECK(got == (p1 - p0 >= 2048));
        }
    }

    // 1b. n_swa = 2048, n_swa_sink = 128 -> local_win = 1920
    {
        const uint32_t n_swa      = 2048;
        const uint32_t n_swa_sink = 128;
        const llama_pos local_win = (llama_pos) (n_swa - n_swa_sink); // 1920

        // Sink positions [0, 127] are NEVER masked by SWA for any p1 >= 0
        for (llama_pos p1 : { 0, 127, 128, 2047, 2048, 4096, 8191, 32768 }) {
            CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 0,   p1, n_swa_sink));
            CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 127, p1, n_swa_sink));
        }

        // First non-sink position p0 = 128
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 128, 128,  n_swa_sink));
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 128, 2047, n_swa_sink)); // 2047 - 128 = 1919 < 1920
        CHECK( llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 128, 2048, n_swa_sink)); // 2048 - 128 = 1920 >= 1920

        // Boundary sweep at p1 = 8191
        const llama_pos p1 = 8191;
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 0,              p1, n_swa_sink));
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 127,            p1, n_swa_sink));
        CHECK( llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 128,            p1, n_swa_sink));
        CHECK( llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p1 - local_win, p1, n_swa_sink));     // 6271 masked
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p1 - local_win + 1, p1, n_swa_sink)); // 6272 visible
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p1,             p1, n_swa_sink));
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p1 + 1,         p1, n_swa_sink));     // non-causal SWA check

        // Exact count of causal visible keys for p1 = 8191 is 128 + 1920 = 2048 == n_swa
        uint32_t visible = 0;
        for (llama_pos p0 = 0; p0 <= p1; ++p0) {
            if (!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p0, p1, n_swa_sink)) {
                ++visible;
            }
        }
        CHECK(visible == n_swa);
    }

    // 1c. n_swa = 4096, n_swa_sink = 128 -> local_win = 3968
    {
        const uint32_t n_swa      = 4096;
        const uint32_t n_swa_sink = 128;
        const llama_pos local_win = (llama_pos) (n_swa - n_swa_sink); // 3968

        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 128, 4095, n_swa_sink)); // 3967 < 3968
        CHECK( llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 128, 4096, n_swa_sink)); // 3968 >= 3968

        const llama_pos p1 = 16383;
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 0,                  p1, n_swa_sink));
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 127,                p1, n_swa_sink));
        CHECK( llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, 128,                p1, n_swa_sink));
        CHECK( llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p1 - local_win,     p1, n_swa_sink));
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p1 - local_win + 1, p1, n_swa_sink));
        CHECK(!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p1,                 p1, n_swa_sink));

        uint32_t visible = 0;
        for (llama_pos p0 = 0; p0 <= p1; ++p0) {
            if (!llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD, p0, p1, n_swa_sink)) {
                ++visible;
            }
        }
        CHECK(visible == n_swa);
    }

    // 1d. LLAMA_SWA_TYPE_NONE never masks
    CHECK(!llama_hparams::is_masked_swa(2048, LLAMA_SWA_TYPE_NONE, 0, 10000, 128));
    CHECK(!llama_hparams::is_masked_swa(2048, LLAMA_SWA_TYPE_NONE, 500, 10000, 128));

    std::printf("[Test 1] PASS\n");
}

// ---------------------------------------------------------------------------
// Test 2: Real llama_kv_cache_iswa + llama_kv_cache over 8192 tokens
//         (n_swa = 2048, n_swa_sink = 128, +0 MiB RAM vs n_swa_sink = 0)
// ---------------------------------------------------------------------------
static void test_real_kv_cache_8192_eviction_and_mask() {
    std::printf("[Test 2] Real llama_kv_cache over 8192 tokens (n_swa=2048, n_swa_sink=128)...\n");

    const uint32_t n_ctx      = 16384;
    const uint32_t n_swa      = 2048;
    const uint32_t n_swa_sink = 128;
    const uint32_t local_win  = n_swa - n_swa_sink; // 1920
    const uint32_t n_ubatch   = 512;

    auto model_sink = make_synthetic_all_swa_model(n_ctx, n_swa, n_swa_sink);
    auto model_base = make_synthetic_all_swa_model(n_ctx, n_swa, 0);

    CHECK(llama_model_is_all_swa(model_sink.get()));
    CHECK(llama_model_n_swa(model_sink.get())      == (int32_t) n_swa);
    CHECK(llama_model_n_swa_sink(model_sink.get()) == (int32_t) n_swa_sink);
    CHECK(llama_model_n_swa_sink(model_base.get()) == 0);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = 512;
    cp.n_ubatch        = n_ubatch;
    cp.n_seq_max       = 1;
    cp.swa_full        = false;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context_ptr ctx_sink(llama_init_from_model(model_sink.get(), cp));
    llama_context_ptr ctx_base(llama_init_from_model(model_base.get(), cp));
    CHECK(ctx_sink != nullptr && ctx_base != nullptr);

    // +0 MiB extra KV memory guarantee!
    const size_t kv_bytes_sink = get_kv_bytes(ctx_sink.get());
    const size_t kv_bytes_base = get_kv_bytes(ctx_base.get());
    CHECK(kv_bytes_sink == kv_bytes_base);

    auto * iswa_sink = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx_sink.get()));
    CHECK(iswa_sink != nullptr);
    const llama_kv_cache * kv_swa = iswa_sink->get_swa();
    CHECK(kv_swa != nullptr);
    CHECK(kv_swa->get_size() == GGML_PAD(n_swa + n_ubatch, 256)); // 2560 cells

    // Feed 8192 tokens in 512-token chunks (16 chunks), verifying invariants after every chunk!
    const uint32_t total_tokens = 8192;
    for (uint32_t start = 0; start < total_tokens; start += n_ubatch) {
        std::vector<llama_pos> chunk(n_ubatch);
        for (uint32_t k = 0; k < n_ubatch; ++k) {
            chunk[k] = (llama_pos) (start + k);
        }
        CHECK(decode_pos_list(ctx_sink.get(), chunk, 0) == 0);

        const auto & cells = kv_swa->get_cells(0);
        // Physical buffer never overflows size_swa
        CHECK(cells.get_used() <= kv_swa->get_size());

        const auto positions = collect_kv_positions(kv_swa, 0);
        const llama_pos cur_max = (llama_pos) (start + n_ubatch - 1);
        CHECK(kv_swa->seq_pos_max(0) == cur_max);
        CHECK(kv_swa->seq_pos_min(0) == 0); // sink 0 is ALWAYS present!

        // All sink tokens [0, min(n_swa_sink, cur_max + 1)) are NEVER evicted!
        const llama_pos sink_end = std::min<llama_pos>((llama_pos) n_swa_sink, cur_max + 1);
        for (llama_pos p = 0; p < sink_end; ++p) {
            CHECK(positions.count(p) == 1);
        }

        // All local window tokens [max(n_swa_sink, cur_max - local_win + 1), cur_max] are retained!
        const llama_pos local_beg = std::max<llama_pos>((llama_pos) n_swa_sink, cur_max - (llama_pos) local_win + 1);
        for (llama_pos p = local_beg; p <= cur_max; ++p) {
            CHECK(positions.count(p) == 1);
        }
    }

    // Now decode 16 single tokens (8192..8207) to exercise steady-state single-token eviction
    for (uint32_t p = total_tokens; p < total_tokens + 16; ++p) {
        CHECK(decode_pos_list(ctx_sink.get(), { (llama_pos) p }, 0) == 0);
    }

    // Verify exact post-8192+16 state and inspect kq_mask directly!
    {
        const llama_pos p_query = (llama_pos) (total_tokens + 15); // 8207
        const auto & cells = kv_swa->get_cells(0);
        const auto positions = collect_kv_positions(kv_swa, 0);

        // Sink [0, 128) MUST be present
        for (llama_pos p = 0; p < (llama_pos) n_swa_sink; ++p) {
            CHECK(positions.count(p) == 1);
        }
        // Evicted middle [128, p_query - (size_swa - n_swa_sink)] MUST be physically evicted
        // (kv_swa has size_swa = n_swa + n_ubatch = 2560 cells, so up to n_ubatch=512 recently-masked
        // tokens wait in the ring buffer until overwritten, and are strictly -INF masked in kq_mask below).
        const llama_pos phys_evicted_end = p_query - (llama_pos) (kv_swa->get_size() - n_swa_sink) + 1;
        CHECK(phys_evicted_end > (llama_pos) n_swa_sink);
        for (llama_pos p = (llama_pos) n_swa_sink; p < phys_evicted_end; ++p) {
            CHECK(positions.count(p) == 0);
        }
        // Tail [p_query - local_win + 1, p_query] = [6288, 8207] MUST be present
        for (llama_pos p = p_query - (llama_pos) local_win + 1; p <= p_query; ++p) {
            CHECK(positions.count(p) == 1);
        }

        // Inspect real `set_input_kq_mask` for query at p_query (both causal and non-causal)!
        const int64_t n_kv = (int64_t) kv_swa->get_size();
        ggml_init_params gp = { /*mem_size=*/ 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
        ggml_context_ptr gctx(ggml_init(gp));
        ggml_tensor * mask_t = ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, n_kv, 1, 1, 1);
        ggml_backend_buffer_ptr mask_buf(ggml_backend_alloc_ctx_tensors(gctx.get(), ggml_backend_cpu_init()));
        CHECK(mask_buf != nullptr);

        llama_pos q_pos = p_query;
        int32_t   q_ns  = 1;
        llama_seq_id q_sid_val = 0;
        llama_seq_id * q_sid_ptr = &q_sid_val;
        llama_seq_id q_sid_unq = 0;
        int32_t q_seq_idx[LLAMA_MAX_SEQ];
        std::fill(q_seq_idx, q_seq_idx + LLAMA_MAX_SEQ, -1);
        q_seq_idx[0] = 0;
        int8_t q_out = 1;

        llama_ubatch ub = {};
        ub.b_equal_seqs = true;
        ub.n_tokens     = 1;
        ub.n_seq_tokens = 1;
        ub.n_seqs       = 1;
        ub.n_seqs_unq   = 1;
        ub.n_pos        = 1;
        ub.pos          = &q_pos;
        ub.n_seq_id     = &q_ns;
        ub.seq_id       = &q_sid_ptr;
        ub.seq_id_unq   = &q_sid_unq;
        ub.seq_idx      = q_seq_idx;
        ub.output       = &q_out;

        for (bool causal : { true, false }) {
            kv_swa->set_input_kq_mask(mask_t, &ub, causal);
            const float * mdata = (const float *) mask_t->data;
            uint32_t n_unmasked = 0;
            uint32_t n_sink_unmasked = 0;
            uint32_t n_local_unmasked = 0;
            for (int64_t j = 0; j < n_kv; ++j) {
                const bool empty = cells.is_empty((uint32_t) j) || !cells.seq_has((uint32_t) j, 0);
                const bool expect_visible = !empty &&
                    (!causal || cells.pos_get((uint32_t) j) <= p_query) &&
                    !llama_hparams::is_masked_swa(n_swa, LLAMA_SWA_TYPE_STANDARD,
                                                  cells.pos_get((uint32_t) j), p_query, n_swa_sink);
                const bool got_visible = (mdata[j] == 0.0f);
                CHECK(got_visible == expect_visible);
                if (!got_visible) {
                    CHECK(std::isinf(mdata[j]) && mdata[j] < 0.0f);
                } else {
                    ++n_unmasked;
                    const llama_pos p = cells.pos_get((uint32_t) j);
                    if (p < (llama_pos) n_swa_sink) {
                        ++n_sink_unmasked;
                    } else {
                        ++n_local_unmasked;
                    }
                }
            }
            CHECK(n_sink_unmasked  == n_swa_sink); // exactly 128 sink tokens visible!
            CHECK(n_local_unmasked == local_win);  // exactly 1920 local tokens visible!
            CHECK(n_unmasked       == n_swa);      // total == 2048 (<= n_swa)!
        }
    }

    // Verify 0-sink baseline DOES evict pos 0..127 (confirming sink is what protected them!)
    for (uint32_t start = 0; start < 4096; start += n_ubatch) {
        std::vector<llama_pos> chunk(n_ubatch);
        for (uint32_t k = 0; k < n_ubatch; ++k) {
            chunk[k] = (llama_pos) (start + k);
        }
        CHECK(decode_pos_list(ctx_base.get(), chunk, 0) == 0);
    }
    auto * iswa_base = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx_base.get()));
    const auto base_positions = collect_kv_positions(iswa_base->get_swa(), 0);
    for (llama_pos p = 0; p < (llama_pos) n_swa_sink; ++p) {
        CHECK(base_positions.count(p) == 0);
    }
    CHECK(iswa_base->get_swa()->seq_pos_min(0) >= (llama_pos) n_swa_sink);

    std::printf("[Test 2] PASS (kv_bytes=%zu == baseline %zu, +0 MiB RAM)\n", kv_bytes_sink, kv_bytes_base);
}

// ---------------------------------------------------------------------------
// Test 3: `dflash_swa_skip` chunk-selection logic + split chunk 0 + parity
//         with token-by-token eviction!
// ---------------------------------------------------------------------------
static void test_dflash_swa_skip_chunk_selection() {
    std::printf("[Test 3] dflash_swa_skip chunk selection (512, 2048, 2100 split-chunk-0, 4096, 8192, 16384)...\n");

    const int32_t n_swa      = 2048;
    const int32_t n_swa_sink = 128;
    const int32_t local_win  = n_swa - n_swa_sink; // 1920
    const int32_t chunk_sz   = 512;

    const std::vector<int32_t> prompt_lens = { 512, 2048, 2100, 4096, 8192, 16384 };

    for (int32_t n_prompt : prompt_lens) {
        const server_dflash_swa_plan plan = server_dflash_swa_make_plan(
            (llama_pos) n_prompt, n_swa, n_swa_sink, /*extra_margin=*/ 0);

        std::vector<llama_pos> kept_all;
        int n_full_skip = 0;
        int n_partial   = 0;
        int n_keep_all  = 0;

        for (int32_t start = 0; start < n_prompt; start += chunk_sz) {
            const int32_t len = std::min(chunk_sz, n_prompt - start);
            std::vector<llama_pos> pos((size_t) len);
            for (int32_t k = 0; k < len; ++k) {
                pos[(size_t) k] = (llama_pos) (start + k);
            }

            const auto action = server_dflash_swa_classify_chunk(plan, pos.data(), len);
            if (action == SERVER_DFLASH_SWA_CHUNK_SKIP_ALL) {
                ++n_full_skip;
            } else if (action == SERVER_DFLASH_SWA_CHUNK_KEEP_ALL) {
                ++n_keep_all;
                for (llama_pos p : pos) {
                    kept_all.push_back(p);
                }
            } else {
                ++n_partial;
                std::vector<int32_t> rows;
                server_dflash_swa_filter_rows(plan, pos.data(), len, rows);
                CHECK(!rows.empty() && (int32_t) rows.size() < len);
                for (int32_t r : rows) {
                    CHECK(r >= 0 && r < len);
                    kept_all.push_back(pos[(size_t) r]);
                }
            }
        }

        // Assert strictly sorted & unique
        for (size_t i = 1; i < kept_all.size(); ++i) {
            CHECK(kept_all[i] > kept_all[i - 1]);
        }

        // Assert exact equality to [0, n_swa_sink) U [max(n_swa_sink, n_prompt - local_win), n_prompt)
        const llama_pos expected_tail_beg = std::max<llama_pos>((llama_pos) n_swa_sink, (llama_pos) (n_prompt - local_win));
        std::vector<llama_pos> expected;
        for (llama_pos p = 0; p < std::min<llama_pos>((llama_pos) n_swa_sink, (llama_pos) n_prompt); ++p) {
            expected.push_back(p);
        }
        for (llama_pos p = expected_tail_beg; p < (llama_pos) n_prompt; ++p) {
            expected.push_back(p);
        }
        CHECK(kept_all == expected);

        // Verify split-chunk-0 specifically for n_prompt = 2100!
        // keep_from = 2100 - 1920 = 180, which falls inside chunk 0 [0, 512):
        // chunk 0 must keep [0..127] AND [180..511] (skipping [128..179] = 52 tokens)!
        if (n_prompt == 2100) {
            CHECK(plan.keep_from == 180);
            CHECK(n_full_skip == 0);
            CHECK(n_partial == 1);
            CHECK(kept_all.size() == (size_t) n_swa); // 128 + 1920 = 2048
        } else if (n_prompt <= n_swa) {
            CHECK(!plan.has_skip_gap());
            CHECK(n_full_skip == 0);
            CHECK(n_partial == 0);
        } else if (n_prompt == 8192) {
            CHECK(n_full_skip > 0);
            CHECK(kept_all.size() == (size_t) n_swa);
        }

        // Verify exact match with token-by-token SWA masking at p1 = n_prompt - 1!
        const llama_pos p1 = (llama_pos) (n_prompt - 1);
        std::vector<llama_pos> mask_visible;
        for (llama_pos p0 = 0; p0 <= p1; ++p0) {
            if (!llama_hparams::is_masked_swa((uint32_t) n_swa, LLAMA_SWA_TYPE_STANDARD, p0, p1, (uint32_t) n_swa_sink)) {
                mask_visible.push_back(p0);
            }
        }
        CHECK(kept_all == mask_visible);
    }

    // End-to-end real KV cache parity: skipped prefill vs full token-by-token prefill
    // across BOTH split-chunk-0 (n_prompt = 2100) AND multi-chunk skip (n_prompt = 4096)!
    {
        auto model = make_synthetic_all_swa_model(8192, (uint32_t) n_swa, (uint32_t) n_swa_sink);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 8192;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.n_seq_max       = 1;
        cp.swa_full        = false;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        for (int32_t n_prompt : { 2100, 4096 }) {
            llama_context_ptr ctx_full(llama_init_from_model(model.get(), cp));
            llama_context_ptr ctx_skip(llama_init_from_model(model.get(), cp));
            CHECK(ctx_full != nullptr && ctx_skip != nullptr);

            const auto plan = server_dflash_swa_make_plan((llama_pos) n_prompt, n_swa, n_swa_sink, 0);

            for (int32_t start = 0; start < n_prompt; start += chunk_sz) {
                const int32_t len = std::min(chunk_sz, n_prompt - start);
                std::vector<llama_pos> full_pos((size_t) len);
                for (int32_t k = 0; k < len; ++k) {
                    full_pos[(size_t) k] = (llama_pos) (start + k);
                }
                CHECK(decode_pos_list(ctx_full.get(), full_pos, 0) == 0);

                const auto act = server_dflash_swa_classify_chunk(plan, full_pos.data(), len);
                if (act == SERVER_DFLASH_SWA_CHUNK_KEEP_ALL) {
                    CHECK(decode_pos_list(ctx_skip.get(), full_pos, 0) == 0);
                } else if (act == SERVER_DFLASH_SWA_CHUNK_PARTIAL) {
                    std::vector<int32_t> rows;
                    server_dflash_swa_filter_rows(plan, full_pos.data(), len, rows);
                    std::vector<llama_pos> sub_pos;
                    sub_pos.reserve(rows.size());
                    for (int32_t r : rows) {
                        sub_pos.push_back(full_pos[(size_t) r]);
                    }
                    CHECK(decode_pos_list(ctx_skip.get(), sub_pos, 0) == 0);
                }
            }

            // Now decode 1 query token at pos = n_prompt on BOTH contexts:
            // logits must match! (Every token dropped by skip was strictly masked at pos = n_prompt.)
            CHECK(decode_pos_list(ctx_full.get(), { (llama_pos) n_prompt }, 0) == 0);
            CHECK(decode_pos_list(ctx_skip.get(), { (llama_pos) n_prompt }, 0) == 0);

            const float * l_full = llama_get_logits(ctx_full.get());
            const float * l_skip = llama_get_logits(ctx_skip.get());
            CHECK(l_full != nullptr && l_skip != nullptr);
            float max_diff = 0.0f;
            for (int v = 0; v < 64; ++v) {
                max_diff = std::max(max_diff, std::fabs(l_full[v] - l_skip[v]));
            }
            CHECK(max_diff < 1e-4f);
        }
    }

    std::printf("[Test 3] PASS\n");
}

// ---------------------------------------------------------------------------
// Test 4: Backward compatibility (n_swa_sink == 0), DFlash GGUF/env overrides,
//         validation, and multi-turn seq_rm rollback safety.
// ---------------------------------------------------------------------------
static void test_compat_env_overrides_and_rollback() {
    std::printf("[Test 4] Backward compat, DFlash GGUF/env overrides & rollback safety...\n");

    // 4a. n_swa_sink == 0 chunk-selection backward compatibility
    {
        const auto plan = server_dflash_swa_make_plan(4096, 2048, 0, 1);
        CHECK(plan.n_swa_sink == 0);
        CHECK(plan.keep_from == 2047);
        CHECK(plan.has_skip_gap());

        std::vector<llama_pos> c0(512);
        for (int i = 0; i < 512; ++i) c0[(size_t) i] = i;
        CHECK(server_dflash_swa_classify_chunk(plan, c0.data(), 512) == SERVER_DFLASH_SWA_CHUNK_SKIP_ALL);

        std::vector<llama_pos> c3(512);
        for (int i = 0; i < 512; ++i) c3[(size_t) i] = 1536 + i; // 1536..2047
        CHECK(server_dflash_swa_classify_chunk(plan, c3.data(), 512) == SERVER_DFLASH_SWA_CHUNK_PARTIAL);
        std::vector<int32_t> rows;
        server_dflash_swa_filter_rows(plan, c3.data(), 512, rows);
        CHECK(rows.size() == 1 && rows[0] == 511); // pos 2047 only
    }

    // 4b. DFlash GGUF metadata loading + env overrides (LLAMA_DFLASH_SWA_SINK & LLAMA_DFLASH_SWA)
    {
        ScopedEnv e_swa ("LLAMA_DFLASH_SWA",      nullptr);
        ScopedEnv e_sink("LLAMA_DFLASH_SWA_SINK", nullptr);

        // Default GGUF: n_swa=2048, n_swa_sink=0
        {
            auto m = make_synthetic_dflash_model(16384, 2048, 0);
            CHECK(llama_model_n_swa(m.get())      == 2048);
            CHECK(llama_model_n_swa_sink(m.get()) == 0);
            CHECK(llama_model_is_all_swa(m.get()));
        }

        // GGUF metadata dflash.attention.sliding_window_sink = 128
        {
            auto m = make_synthetic_dflash_model(16384, 2048, 128);
            CHECK(llama_model_n_swa(m.get())      == 2048);
            CHECK(llama_model_n_swa_sink(m.get()) == 128);
            CHECK(llama_model_is_all_swa(m.get()));
        }

        // Env override LLAMA_DFLASH_SWA_SINK=128 on 0-sink GGUF
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA_SINK", "128");
            auto m = make_synthetic_dflash_model(16384, 2048, 0);
            CHECK(llama_model_n_swa(m.get())      == 2048);
            CHECK(llama_model_n_swa_sink(m.get()) == 128);
        }

        // Env override LLAMA_DFLASH_SWA_SINK=0 disables GGUF sink=128
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA_SINK", "0");
            auto m = make_synthetic_dflash_model(16384, 2048, 128);
            CHECK(llama_model_n_swa(m.get())      == 2048);
            CHECK(llama_model_n_swa_sink(m.get()) == 0);
        }

        // Invalid LLAMA_DFLASH_SWA_SINK >= n_swa rejected cleanly -> 0
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA_SINK", "2048");
            auto m = make_synthetic_dflash_model(16384, 2048, 0);
            CHECK(llama_model_n_swa(m.get())      == 2048);
            CHECK(llama_model_n_swa_sink(m.get()) == 0);
        }
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA_SINK", "9999");
            auto m = make_synthetic_dflash_model(16384, 2048, 0);
            CHECK(llama_model_n_swa_sink(m.get()) == 0);
        }

        // n_swa == 0 forces n_swa_sink == 0
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA_SINK", "128");
            auto m = make_synthetic_dflash_model(16384, 0, 0);
            CHECK(llama_model_n_swa(m.get())      == 0);
            CHECK(llama_model_n_swa_sink(m.get()) == 0);
        }

        // LLAMA_DFLASH_SWA=4096 + LLAMA_DFLASH_SWA_SINK=128
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA",      "4096");
            ScopedEnv s2("LLAMA_DFLASH_SWA_SINK", "128");
            auto m = make_synthetic_dflash_model(16384, 2048, 0);
            CHECK(llama_model_n_swa(m.get())      == 4096);
            CHECK(llama_model_n_swa_sink(m.get()) == 128);
            CHECK(llama_model_is_all_swa(m.get()));
        }

        // LLAMA_DFLASH_SWA clamped to >= n_swa_sink + 64 and <= n_ctx_train
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA",      "100");
            ScopedEnv s2("LLAMA_DFLASH_SWA_SINK", "128");
            auto m = make_synthetic_dflash_model(16384, 2048, 0);
            CHECK(llama_model_n_swa(m.get())      == 192); // 128 + 64
            CHECK(llama_model_n_swa_sink(m.get()) == 128);
        }
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA", "99999");
            auto m = make_synthetic_dflash_model(8192, 2048, 0);
            CHECK(llama_model_n_swa(m.get()) == 8192);
        }
        // Bogus LLAMA_DFLASH_SWA_SINK >= n_ctx_train must NOT inflate LLAMA_DFLASH_SWA!
        {
            ScopedEnv s1("LLAMA_DFLASH_SWA",      "4096");
            ScopedEnv s2("LLAMA_DFLASH_SWA_SINK", "999999");
            auto m = make_synthetic_dflash_model(8192, 2048, 0);
            CHECK(llama_model_n_swa(m.get())      == 4096);
            CHECK(llama_model_n_swa_sink(m.get()) == 0);
        }

        // llama_model_config format_summary() stays empty at defaults and logs non-defaults
        {
            const auto cfg_def = llama_model_config::from_lookup([](const char *) -> const char * { return nullptr; });
            CHECK(cfg_def.format_summary().empty());
            CHECK(!cfg_def.dflash_swa_present && cfg_def.dflash_swa == -1);
            CHECK(!cfg_def.dflash_swa_sink_present && cfg_def.dflash_swa_sink == -1);

            const auto cfg_set = llama_model_config::from_lookup([](const char * k) -> const char * {
                if (std::strcmp(k, "LLAMA_DFLASH_SWA") == 0)      return "4096";
                if (std::strcmp(k, "LLAMA_DFLASH_SWA_SINK") == 0) return "128";
                return nullptr;
            });
            CHECK(cfg_set.dflash_swa_present && cfg_set.dflash_swa == 4096);
            CHECK(cfg_set.dflash_swa_sink_present && cfg_set.dflash_swa_sink == 128);
            const std::string summary = cfg_set.format_summary();
            CHECK(summary.find("dflash_swa=4096") != std::string::npos);
            CHECK(summary.find("dflash_swa_sink=128") != std::string::npos);
        }
    }

    // 4c. Multi-turn seq_rm rollback safety: pos_cut < n_swa_sink vs inside gap vs inside local window
    {
        auto model = make_synthetic_all_swa_model(8192, 2048, 128);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 8192;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.n_seq_max       = 1;
        cp.swa_full        = false;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx != nullptr);
        llama_memory_t mem = llama_get_memory(ctx.get());

        // Populate 4096 tokens -> KV holds [0, 128) and [2176, 4096) (gap [128, 2176))
        for (int32_t start = 0; start < 4096; start += 512) {
            std::vector<llama_pos> chunk(512);
            for (int i = 0; i < 512; ++i) chunk[(size_t) i] = start + i;
            CHECK(decode_pos_list(ctx.get(), chunk, 0) == 0);
        }

        // Rollback inside local window (pos_cut = 3500): sinks [0,128) + [2176,3500) intact, pos_max == 3499
        CHECK(llama_memory_seq_rm(mem, 0, 3500, -1));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 3499);
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0);
        CHECK(decode_pos_list(ctx.get(), { 3500, 3501 }, 0) == 0);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 3501);

        // Rollback into evicted gap (pos_cut = 1500): seq_rm leaves only sinks [0, 128) so pos_max == 127 < 1499
        // Server detects dft_max < p0 - 1 and clears cleanly; verify full clear + fresh decode works cleanly.
        CHECK(llama_memory_seq_rm(mem, 0, 1500, -1));
        const llama_pos after_gap_rm = llama_memory_seq_pos_max(mem, 0);
        CHECK(after_gap_rm == 127 && after_gap_rm < 1500 - 1);
        CHECK(llama_memory_seq_rm(mem, 0, -1, -1));
        CHECK(llama_memory_seq_pos_max(mem, 0) == -1);

        // Rebuild and rollback inside sink prefix (pos_cut = 64 < 128)
        std::vector<llama_pos> p512(512);
        for (int i = 0; i < 512; ++i) p512[(size_t) i] = i;
        CHECK(decode_pos_list(ctx.get(), p512, 0) == 0);
        CHECK(llama_memory_seq_rm(mem, 0, 64, -1));
        CHECK(llama_memory_seq_pos_max(mem, 0) == 63);
        CHECK(llama_memory_seq_pos_min(mem, 0) == 0);
        CHECK(decode_pos_list(ctx.get(), { 64, 65, 66 }, 0) == 0);
        CHECK(llama_memory_seq_pos_max(mem, 0) == 66);
    }

    std::printf("[Test 4] PASS\n");
}

// ---------------------------------------------------------------------------
// Test 5: Review-driven regression tests:
//   (a) llama_memory_can_shift() == false when n_swa_sink > 0 (both swa_full=false and swa_full=true)
//   (b) split-chunk-0 across n_ubatch < n_batch (n_batch=1024, n_ubatch=256)
//   (c) SWA-sink target eff_pos_min, continuation vs rollback, and is_checkpoint_usable
// ---------------------------------------------------------------------------
static void test_shift_split_ubatch_and_checkpoint_helpers() {
    std::printf("[Test 5] get_can_shift, split-chunk-0 multi-ubatch, and checkpoint usability...\n");

    // 5a. llama_memory_can_shift() == false whenever n_swa_sink > 0 (even with swa_full = true!)
    for (uint32_t pattern : { 2u, 0u }) {
        auto model_sink = make_synthetic_all_swa_model(4096, 2048, 128, 1337, pattern);
        auto model_base = make_synthetic_all_swa_model(4096, 2048,   0, 1337, pattern);

        for (bool swa_full : { false, true }) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = 4096;
            cp.n_batch         = 512;
            cp.n_ubatch        = 512;
            cp.n_seq_max       = 1;
            cp.swa_full        = swa_full;
            cp.n_threads       = 2;
            cp.n_threads_batch = 2;

            llama_context_ptr ctx_sink(llama_init_from_model(model_sink.get(), cp));
            llama_context_ptr ctx_base(llama_init_from_model(model_base.get(), cp));
            CHECK(ctx_sink != nullptr && ctx_base != nullptr);

            // SWA-sink must NEVER report shiftable (even when swa_full = true!)
            CHECK(!llama_memory_can_shift(llama_get_memory(ctx_sink.get())));
            // Non-sink baseline is shiftable when swa_full = true (kv_base->size == kv_swa->size)
            CHECK(llama_memory_can_shift(llama_get_memory(ctx_base.get())) == swa_full);

            // The public seq_add API queues shifts even if the caller missed can_shift().
            auto shift = [](llama_context * ctx, bool supported) {
                auto * mem = llama_get_memory(ctx);
                std::vector<llama_pos> pos(160);
                for (int i = 0; i < 160; ++i) {
                    pos[i] = i;
                }
                CHECK(decode_pos_list(ctx, pos, 0) == 0);
                CHECK(llama_memory_seq_rm(mem, 0, 128, 144));
                llama_memory_seq_add(mem, 0, 144, -1, -16);
                CHECK(llama_memory_seq_pos_max(mem, 0) == 143);
                if (!supported) {
                    std::vector<uint8_t> saved(llama_state_seq_get_size(ctx, 0));
                    CHECK(!saved.empty());
                    CHECK(llama_state_seq_get_data(ctx, saved.data(), saved.size(), 0) == 0);
                    CHECK(llama_memory_seq_pos_max(mem, 0) == 143);
                }
                const int rc = decode_pos_list(ctx, { 144 }, 0);
                CHECK(supported ? rc == 0 : rc < -1);
                CHECK(llama_memory_seq_pos_max(mem, 0) == (supported ? 144 : 143));
                llama_memory_clear(mem, true);
                CHECK(decode_pos_list(ctx, { 0 }, 0) == 0);
            };
            shift(ctx_sink.get(), false);
            if (swa_full) {
                shift(ctx_base.get(), true);
            }
        }
    }

    // A failed base shift short-circuits the SWA component after preparation.
    // Its pending cross-stream copy must still run when decode retries.
    {
        auto model = make_synthetic_all_swa_model(4096, 2048, 0, 1337, 2);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_seq_max = 2;
        cp.kv_unified = false;
        cp.swa_full = true;
        cp.n_threads = cp.n_threads_batch = 1;
        auto run = [&](bool interrupt) {
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            CHECK(ctx != nullptr);
            auto * mem = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx.get()));
            CHECK(mem != nullptr && mem->get_can_shift());
            CHECK(decode_pos_list(ctx.get(), { 0, 1, 2, 3, 4, 5, 6, 7 }, 0) == 0);
            llama_memory_seq_cp(mem, 0, 1, 0, -1);
            CHECK(llama_memory_seq_rm(mem, 1, 2, 4));
            llama_memory_seq_add(mem, 1, 4, -1, -2);
            if (interrupt) {
                // Simulate destruction of the unused SWA context without a backend fault hook.
                auto unused = mem->get_swa()->init_update(ctx.get(), false);
                CHECK(unused->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
            }
            CHECK(decode_pos_list(ctx.get(), { 6 }, 1) == 0);
            CHECK(mem->init_update(ctx.get(), false)->get_status() == LLAMA_MEMORY_STATUS_NO_UPDATE);
            const float * logits = llama_get_logits(ctx.get());
            CHECK(logits != nullptr);
            return std::vector<float>(logits, logits + 64);
        };
        const auto control = run(false);
        CHECK(run(true) == control);
    }

    // 5b. Split-chunk-0 spanning multiple ubatches (n_batch = 1024, n_ubatch = 256, n_prompt = 2100)
    {
        const int32_t n_swa      = 2048;
        const int32_t n_swa_sink = 128;
        const int32_t n_prompt   = 2100;
        const int32_t n_batch    = 1024;
        const int32_t n_ubatch   = 256;

        auto model = make_synthetic_all_swa_model(4096, (uint32_t) n_swa, (uint32_t) n_swa_sink);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 4096;
        cp.n_batch         = (uint32_t) n_batch;
        cp.n_ubatch        = (uint32_t) n_ubatch;
        cp.n_seq_max       = 1;
        cp.swa_full        = false;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        llama_context_ptr ctx_full(llama_init_from_model(model.get(), cp));
        llama_context_ptr ctx_skip(llama_init_from_model(model.get(), cp));
        CHECK(ctx_full != nullptr && ctx_skip != nullptr);

        const auto plan = server_dflash_swa_make_plan((llama_pos) n_prompt, n_swa, n_swa_sink, 0);
        CHECK(plan.keep_from == 180);

        for (int32_t start = 0; start < n_prompt; start += n_batch) {
            const int32_t len = std::min(n_batch, n_prompt - start);
            std::vector<llama_pos> full_pos((size_t) len);
            for (int32_t k = 0; k < len; ++k) {
                full_pos[(size_t) k] = (llama_pos) (start + k);
            }
            CHECK(decode_pos_list(ctx_full.get(), full_pos, 0) == 0);

            const auto act = server_dflash_swa_classify_chunk(plan, full_pos.data(), len);
            if (start == 0) {
                CHECK(act == SERVER_DFLASH_SWA_CHUNK_PARTIAL);
            }
            if (act == SERVER_DFLASH_SWA_CHUNK_KEEP_ALL) {
                CHECK(decode_pos_list(ctx_skip.get(), full_pos, 0) == 0);
            } else if (act == SERVER_DFLASH_SWA_CHUNK_PARTIAL) {
                std::vector<int32_t> rows;
                server_dflash_swa_filter_rows(plan, full_pos.data(), len, rows);
                // Chunk 0 has 128 + (1024 - 180) = 972 rows across 4 ubatches of 256!
                if (start == 0) {
                    CHECK(rows.size() == 972u);
                }
                std::vector<llama_pos> sub_pos;
                sub_pos.reserve(rows.size());
                for (int32_t r : rows) {
                    sub_pos.push_back(full_pos[(size_t) r]);
                }
                CHECK(decode_pos_list(ctx_skip.get(), sub_pos, 0) == 0);
            }
        }

        CHECK(decode_pos_list(ctx_full.get(), { (llama_pos) n_prompt }, 0) == 0);
        CHECK(decode_pos_list(ctx_skip.get(), { (llama_pos) n_prompt }, 0) == 0);
        const float * l_full = llama_get_logits(ctx_full.get());
        const float * l_skip = llama_get_logits(ctx_skip.get());
        float max_diff = 0.0f;
        for (int v = 0; v < 64; ++v) {
            max_diff = std::max(max_diff, std::fabs(l_full[v] - l_skip[v]));
        }
        CHECK(max_diff < 1e-4f);
    }

    // 5c. SWA-sink target eff_pos_min, continuation vs rollback, and is_checkpoint_usable
    {
        const int32_t n_swa      = 2048;
        const int32_t n_swa_sink = 128;

        // Pre-eviction (pos_max < n_swa): eff_pos_min stays 0; neither append nor rollback needs reset
        CHECK(server_swa_sink_eff_pos_min(0, 1000, n_swa, n_swa_sink) == 0);
        CHECK(!server_swa_sink_needs_ckpt_or_reset(0, 1000, 1001, n_swa, n_swa_sink));
        CHECK(!server_swa_sink_needs_ckpt_or_reset(0, 1000,  500, n_swa, n_swa_sink));

        // Post-eviction (pos_max = 4095 >= n_swa): eff_pos_min = 4095 - 1920 + 1 = 2176
        CHECK(server_swa_sink_eff_pos_min(0, 4095, n_swa, n_swa_sink) == 2176);
        // Exact append-only continuation (pos_next == pos_max + 1 == 4096) MUST NOT invalidate!
        CHECK(!server_swa_sink_needs_ckpt_or_reset(0, 4095, 4096, n_swa, n_swa_sink));
        // Rollback by even 1 token (pos_next == 4095) or deep rollback (pos_next == 3000) MUST trigger ckpt/reset!
        CHECK( server_swa_sink_needs_ckpt_or_reset(0, 4095, 4095, n_swa, n_swa_sink));
        CHECK( server_swa_sink_needs_ckpt_or_reset(0, 4095, 3000, n_swa, n_swa_sink));
        CHECK( server_swa_sink_needs_ckpt_or_reset(0, 4095, 1500, n_swa, n_swa_sink));

        // Checkpoint usability under SWA-sink:
        // - Pre-eviction checkpoint [0, 1000] usable for pos_next > 1000, rejected if pos_max >= pos_next or pos_min != 0
        CHECK( server_swa_sink_checkpoint_usable(0,  1000, 1500, n_swa, n_swa_sink));
        CHECK(!server_swa_sink_checkpoint_usable(0,  1000, 1000, n_swa, n_swa_sink));
        CHECK(!server_swa_sink_checkpoint_usable(10, 1000, 1500, n_swa, n_swa_sink));
        // - Post-eviction checkpoint [0, 3000] (evicted [128, 1081)):
        //   usable for pos_next = 3001 (1081 <= 1081) and pos_next = 3500 (1081 <= 1580),
        //   rejected for pos_next = 3000 (pos_max >= pos_next) and pos_next = 2500!
        CHECK( server_swa_sink_checkpoint_usable(0, 3000, 3001, n_swa, n_swa_sink));
        CHECK( server_swa_sink_checkpoint_usable(0, 3000, 3500, n_swa, n_swa_sink));
        CHECK(!server_swa_sink_checkpoint_usable(0, 3000, 3000, n_swa, n_swa_sink));
        CHECK(!server_swa_sink_checkpoint_usable(0, 3000, 2500, n_swa, n_swa_sink));
        // - Post-eviction checkpoint [0, 4094] usable for rollback to pos_next = 4095 (2175 <= 2175)
        CHECK( server_swa_sink_checkpoint_usable(0, 4094, 4095, n_swa, n_swa_sink));
        // - Evicted checkpoint [0, 4095] MUST be rejected for rollback to pos_next = 4095 or 3000
        CHECK(!server_swa_sink_checkpoint_usable(0, 4095, 4095, n_swa, n_swa_sink));
        CHECK(!server_swa_sink_checkpoint_usable(0, 4095, 3000, n_swa, n_swa_sink));
    }

    std::printf("[Test 5] PASS\n");
}

// ---------------------------------------------------------------------------
// Test 6: Multi-chunk dflash_swa_skip Chunk-1 sink preservation & seq_rm
//         gap-clear invariant (regression test for PR #374 chunk-1 sink wipe)
// ---------------------------------------------------------------------------
static void test_chunk1_sink_preservation_and_seq_rm_guard() {
    std::printf("[Test 6] Multi-chunk dflash_swa_skip sink preservation & seq_rm gap guard...\n");

    // 6a. Pure truth table for `server_dflash_swa_should_clear_after_seq_rm`
    {
        const int32_t sink = 128;
        const auto plan_4k_w2k = server_dflash_swa_make_plan(4096, 2048, sink, 0); // keep_from = 2176
        const auto plan_8k_w4k = server_dflash_swa_make_plan(8192, 4096, sink, 0); // keep_from = 4224
        const auto plan_short  = server_dflash_swa_make_plan(600,  2048, sink, 0); // !has_skip_gap()
        const auto plan_med    = server_dflash_swa_make_plan(2200, 2048, sink, 0); // keep_from = 280
        const server_dflash_swa_plan plan_empty;

        CHECK(plan_4k_w2k.has_skip_gap() && plan_4k_w2k.keep_from == 2176);
        CHECK(plan_8k_w4k.has_skip_gap() && plan_8k_w4k.keep_from == 4224);
        CHECK(!plan_short.has_skip_gap());
        CHECK(plan_med.has_skip_gap() && plan_med.keep_from == 280);

        // Normal forward multi-chunk dflash_swa_skip: MUST NOT clear on Chunk 1..k up to keep_from!
        for (llama_pos p0 : { 512, 1024, 1536, 2048, 2176 }) {
            CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink, p0, 127, 127, plan_4k_w2k));
        }
        // Past keep_from with missing tail -> MUST clear
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 2177, 127, 127, plan_4k_w2k));

        // Multi-turn long extension (Turn 1 ended at 300 or 3000 -> Turn 2 8192 w/ keep_from=4224):
        // forward continuation inside [n_swa_sink, keep_from] preserves sink + cached prefix!
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink,  812,  299,  299, plan_8k_w4k));
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink, 3512, 2999, 2999, plan_8k_w4k));
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink, 4224,  127,  127, plan_8k_w4k));

        // True backward rollback into evicted gap (dft_max_before = 4095 >= p0 = 1000, dft_max_after = 127):
        // MUST clear regardless of whether Turn 2 has a skip plan or not!
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 1000, 4095, 127, plan_empty));
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 1000, 4095, 127, plan_short));
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 1000, 4095, 127, plan_8k_w4k));

        // Aborted mid-prefill (dft_max_before = 127, tgt = 511) followed by:
        //  - Short prompt (n_prompt = 600 <= n_swa, !has_skip_gap()) -> MUST clear!
        //  - Medium prompt (keep_from = 280 < p0 = 512) -> MUST clear!
        //  - Inactive skip plan (e.g. multi-slot or dflash_swa_skip=0) -> MUST clear!
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 512, 127, 127, plan_short));
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 512, 127, 127, plan_med));
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 512, 127, 127, plan_empty));

        // Partial/corrupt sink (dft_max_after = 63 < n_swa_sink - 1 = 127) -> MUST clear!
        CHECK(server_dflash_swa_should_clear_after_seq_rm(sink, 512, 63, 63, plan_4k_w2k));

        // Contiguous KV (no gap), empty KV (-1), p0 == 0, or sink == 0 -> NEVER clear!
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink, 512,  511, 511, plan_short));
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink, 2560, 2559, 2559, plan_4k_w2k));
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink, 512,  -1,  -1,  plan_short));
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(sink, 0,    127, -1,  plan_short));
        CHECK(!server_dflash_swa_should_clear_after_seq_rm(0,    512,  127, 127, plan_empty));
    }

    // 6b. Real llama_kv_cache_iswa chunk-by-chunk server update_slots() simulation:
    //     Step through every chunk p0 = 0, n_batch, 2*n_batch, ... running seq_rm(p0, -1) +
    //     server_dflash_swa_should_clear_after_seq_rm(...) BEFORE every chunk, verifying:
    //       - Sink [0..127] is NEVER wiped across Chunk 1..N!
    //       - Final KV positions & logits match full token-by-token prefill!
    struct CaseCfg {
        int32_t n_prompt;
        int32_t n_swa;
        int32_t n_swa_sink;
        int32_t n_batch;
    };
    const std::vector<CaseCfg> cases = {
        { 4096, 2048, 128, 512 }, // standard 4K @ W=2048 (keep_from = 2176)
        { 3968, 2048, 128, 512 }, // exact boundary p0 == keep_from == 2048
        { 8192, 4096, 128, 512 }, // 8K @ W=4096 (keep_from = 4224)
        { 4346, 4096, 128, 256 }, // real-silicon 4346 @ W=4096, chunk=256 (keep_from = 378)
    };

    for (const auto & tc : cases) {
        const uint32_t n_ctx = (uint32_t) std::max(tc.n_prompt + 256, 8192);
        auto model = make_synthetic_all_swa_model(n_ctx, (uint32_t) tc.n_swa, (uint32_t) tc.n_swa_sink);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = (uint32_t) tc.n_batch;
        cp.n_ubatch        = (uint32_t) tc.n_batch;
        cp.n_seq_max       = 1;
        cp.swa_full        = false;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        llama_context_ptr ctx_full(llama_init_from_model(model.get(), cp));
        llama_context_ptr ctx_skip(llama_init_from_model(model.get(), cp));
        CHECK(ctx_full != nullptr && ctx_skip != nullptr);

        auto * iswa_skip = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx_skip.get()));
        CHECK(iswa_skip != nullptr);
        const llama_kv_cache * kv_skip = iswa_skip->get_swa();
        llama_memory_t mem_skip = llama_get_memory(ctx_skip.get());

        const auto plan = server_dflash_swa_make_plan((llama_pos) tc.n_prompt, tc.n_swa, tc.n_swa_sink, 0);
        CHECK(plan.has_skip_gap());

        for (int32_t p0 = 0; p0 < tc.n_prompt; p0 += tc.n_batch) {
            // Exact server update_slots() pre-chunk seq_rm + gap-clear guard!
            const llama_pos dft_max_before = llama_memory_seq_pos_max(mem_skip, 0);
            CHECK(llama_memory_seq_rm(mem_skip, 0, (llama_pos) p0, -1));
            const llama_pos dft_max_after = llama_memory_seq_pos_max(mem_skip, 0);
            CHECK(!server_dflash_swa_should_clear_after_seq_rm(
                tc.n_swa_sink, (llama_pos) p0, dft_max_before, dft_max_after, plan));

            // After Chunk 0, sink [0..n_swa_sink) MUST stay alive before every subsequent chunk!
            if (p0 > 0) {
                const auto cur_pos = collect_kv_positions(kv_skip, 0);
                for (llama_pos s = 0; s < (llama_pos) tc.n_swa_sink; ++s) {
                    CHECK(cur_pos.count(s) == 1);
                }
            }

            const int32_t len = std::min(tc.n_batch, tc.n_prompt - p0);
            std::vector<llama_pos> chunk_pos((size_t) len);
            for (int32_t k = 0; k < len; ++k) {
                chunk_pos[(size_t) k] = (llama_pos) (p0 + k);
            }
            CHECK(decode_pos_list(ctx_full.get(), chunk_pos, 0) == 0);

            const auto act = server_dflash_swa_classify_chunk(plan, chunk_pos.data(), len);
            if (act == SERVER_DFLASH_SWA_CHUNK_KEEP_ALL) {
                CHECK(decode_pos_list(ctx_skip.get(), chunk_pos, 0) == 0);
            } else if (act == SERVER_DFLASH_SWA_CHUNK_PARTIAL) {
                std::vector<int32_t> rows;
                server_dflash_swa_filter_rows(plan, chunk_pos.data(), len, rows);
                std::vector<llama_pos> sub_pos;
                sub_pos.reserve(rows.size());
                for (int32_t r : rows) {
                    sub_pos.push_back(chunk_pos[(size_t) r]);
                }
                CHECK(decode_pos_list(ctx_skip.get(), sub_pos, 0) == 0);
            }
        }

        // Verify all 128 sinks are intact at prompt end and logits match full token-by-token prefill!
        const auto final_pos = collect_kv_positions(kv_skip, 0);
        for (llama_pos s = 0; s < (llama_pos) tc.n_swa_sink; ++s) {
            CHECK(final_pos.count(s) == 1);
        }
        CHECK(decode_pos_list(ctx_full.get(), { (llama_pos) tc.n_prompt }, 0) == 0);
        CHECK(decode_pos_list(ctx_skip.get(), { (llama_pos) tc.n_prompt }, 0) == 0);
        const float * l_full = llama_get_logits(ctx_full.get());
        const float * l_skip = llama_get_logits(ctx_skip.get());
        float max_diff = 0.0f;
        for (int v = 0; v < 64; ++v) {
            max_diff = std::max(max_diff, std::fabs(l_full[v] - l_skip[v]));
        }
        CHECK(max_diff < 1e-4f);
    }

    // 6c. Real llama_context tests for BOTH true backward rollback AND aborted mid-prefill -> short prompt
    {
        const int32_t n_swa = 2048;
        const int32_t n_swa_sink = 128;
        auto model = make_synthetic_all_swa_model(8192, (uint32_t) n_swa, (uint32_t) n_swa_sink);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 8192;
        cp.n_batch         = 512;
        cp.n_ubatch        = 512;
        cp.n_seq_max       = 1;
        cp.swa_full        = false;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;

        // (i) True backward rollback into evicted gap: Turn 1 (4096) -> Turn 2 diverges at p0 = 1000
        {
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            CHECK(ctx != nullptr);
            llama_memory_t mem = llama_get_memory(ctx.get());

            const auto plan_t1 = server_dflash_swa_make_plan(4096, n_swa, n_swa_sink, 0);
            for (int32_t p0 = 0; p0 < 4096; p0 += 512) {
                std::vector<llama_pos> pos(512);
                for (int k = 0; k < 512; ++k) pos[(size_t) k] = p0 + k;
                const auto act = server_dflash_swa_classify_chunk(plan_t1, pos.data(), 512);
                if (act == SERVER_DFLASH_SWA_CHUNK_KEEP_ALL) {
                    CHECK(decode_pos_list(ctx.get(), pos, 0) == 0);
                } else if (act == SERVER_DFLASH_SWA_CHUNK_PARTIAL) {
                    std::vector<int32_t> rows;
                    server_dflash_swa_filter_rows(plan_t1, pos.data(), 512, rows);
                    std::vector<llama_pos> sub_pos;
                    for (int32_t r : rows) sub_pos.push_back(pos[(size_t) r]);
                    CHECK(decode_pos_list(ctx.get(), sub_pos, 0) == 0);
                }
            }
            const llama_pos dft_max_before = llama_memory_seq_pos_max(mem, 0);
            CHECK(dft_max_before == 4095);

            // Turn 2 diverges at p0 = 1000 (inside evicted gap [128, 2176))
            CHECK(llama_memory_seq_rm(mem, 0, 1000, -1));
            const llama_pos dft_max_after = llama_memory_seq_pos_max(mem, 0);
            CHECK(dft_max_after == 127);

            const auto plan_t2 = server_dflash_swa_make_plan(1500, n_swa, n_swa_sink, 0);
            CHECK(server_dflash_swa_should_clear_after_seq_rm(n_swa_sink, 1000, dft_max_before, dft_max_after, plan_t2));
            CHECK(llama_memory_seq_rm(mem, 0, -1, -1));
            CHECK(llama_memory_seq_pos_max(mem, 0) == -1);
        }

        // (ii) Aborted mid-prefill after Chunk 0 (dft_max_before = 127, tgt = 511)
        //      followed by a SHORT prompt (n_prompt = 600 <= n_swa) resuming at p0 = 512
        {
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            CHECK(ctx != nullptr);
            llama_memory_t mem = llama_get_memory(ctx.get());

            // Chunk 0 of an 8192-token prompt: feeds only [0..127]
            std::vector<llama_pos> sink_pos(128);
            for (int k = 0; k < 128; ++k) sink_pos[(size_t) k] = k;
            CHECK(decode_pos_list(ctx.get(), sink_pos, 0) == 0);

            const llama_pos dft_max_before = llama_memory_seq_pos_max(mem, 0);
            CHECK(dft_max_before == 127);
            CHECK(llama_memory_seq_rm(mem, 0, 512, -1));
            const llama_pos dft_max_after = llama_memory_seq_pos_max(mem, 0);
            CHECK(dft_max_after == 127);

            // Turn 2 is short (n_prompt = 600 <= n_swa) -> plan has NO skip gap -> MUST clear!
            const auto plan_short = server_dflash_swa_make_plan(600, n_swa, n_swa_sink, 0);
            CHECK(!plan_short.has_skip_gap());
            CHECK(server_dflash_swa_should_clear_after_seq_rm(n_swa_sink, 512, dft_max_before, dft_max_after, plan_short));
            CHECK(llama_memory_seq_rm(mem, 0, -1, -1));
            CHECK(llama_memory_seq_pos_max(mem, 0) == -1);
        }
    }

    std::printf("[Test 6] PASS\n");
}

// ---------------------------------------------------------------------------
// Test 7: Wide-SWA Q8_0 draft KV auto-selection policy & Hadamard-rotated
//         Q8_0 + n_swa_sink + dflash_swa_skip end-to-end parity & snapshot spec
// ---------------------------------------------------------------------------
static int decode_embd_pos_list(
        llama_context * ctx,
        const std::vector<llama_pos> & positions,
        uint32_t n_embd,
        llama_seq_id seq_id) {
    if (positions.empty()) {
        return 0;
    }
    llama_batch batch = llama_batch_init((int32_t) positions.size(), (int32_t) n_embd, 1);
    batch.n_tokens = (int32_t) positions.size();
    for (size_t i = 0; i < positions.size(); ++i) {
        const llama_pos p = positions[i];
        for (uint32_t d = 0; d < n_embd; ++d) {
            batch.embd[i * n_embd + d] = 0.05f * std::sin((float) (p * 13 + (int) d * 7));
        }
        batch.pos[i]       = p;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static void test_wide_swa_q8_draft_kv_policy_and_parity() {
    std::printf("[Test 7] Wide-SWA Q8_0 draft KV policy, Hadamard+sink+skip parity & snapshot spec...\n");

    // 7a. server_dflash_should_auto_q8_draft_kv() policy matrix
    {
        // Wide-SWA (n_swa >= 8192) with slot_ctx >= 8192 + Q8_0 target -> auto Q8_0!
        CHECK( server_dflash_should_auto_q8_draft_kv(
            true, 8192,  8192,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK( server_dflash_should_auto_q8_draft_kv(
            true, 8192,  16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK( server_dflash_should_auto_q8_draft_kv(
            true, 16384, 32768, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 64,  64));

        // Narrow-SWA (n_swa = 2048 / 4096) stays F16 even at 16K/32K!
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 2048,  16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 4096,  16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 4096,  32768, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));

        // Wide-SWA with short context (slot_ctx = 4096 < 8192 -> effective span < 8192) stays F16!
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 8192,  4096,  GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));

        // Explicit -ctkd/-ctvd override, F16 target, non-DFlash arch, or non-64-aligned head dim -> false!
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 8192,  16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true,  false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 8192,  16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, true,  GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 8192,  16384, GGML_TYPE_F16,  GGML_TYPE_F16,  false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            false, 8192, 16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 128, 128));
        CHECK(!server_dflash_should_auto_q8_draft_kv(
            true, 8192,  16384, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, false, GGML_TYPE_F16, GGML_TYPE_F16, 32,  32));
    }

    // 7b. Real DFlash model (head_dim = 64 -> Hadamard rotation active!) with Q8_0 KV,
    //     n_swa_sink > 0, and dflash_swa_skip:
    //     - Verify Q8_0 KV cuts draft KV RAM by ~46.9% vs F16.
    //     - Verify Hadamard-rotated Q8_0 dflash_swa_skip (sink + gap + tail) produces bit/float
    //       identical logits to full token-by-token Q8_0 KV injection (< 1e-4f).
    //     - Verify Q8_0 Hadamard logits match F16 reference within bounded quantization tolerance.
    //     - Verify llama_kv_snapshot_store::make_spec separates F16 vs Q8_0 draft specs cleanly.
    {
        const uint32_t n_embd     = 128;
        const uint32_t n_head     = 2;    // head_dim = 64 (multiple of 64 -> Hadamard enabled!)
        const uint32_t n_ctx      = 2048;
        const uint32_t n_swa      = 512;
        const uint32_t n_swa_sink = 64;
        const int32_t  n_prompt   = 1024;
        const int32_t  chunk_sz   = 256;

        // Target model (provides shared tok_embd + output via ctx_other)
        gguf_context_ptr tgt_gguf(gguf_init_empty());
        llama_model_saver ms_tgt(LLM_ARCH_GEMMA3, tgt_gguf.get());
        ms_tgt.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_GEMMA3));
        ms_tgt.add_kv(LLM_KV_VOCAB_SIZE,                  uint32_t(64));
        ms_tgt.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx);
        ms_tgt.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
        ms_tgt.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
        ms_tgt.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(256));
        ms_tgt.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
        ms_tgt.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
        ms_tgt.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        n_embd / n_head);
        ms_tgt.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      n_embd / n_head);
        ms_tgt.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
        ms_tgt.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
        ms_tgt.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    n_swa);
        ms_tgt.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(0));
        ms_tgt.add_kv(LLM_KV_TOKENIZER_MODEL,             "no_vocab");

        auto devs = cpu_only_devices();
        llama_model_params mparams = llama_model_default_params();
        mparams.progress_callback = silent_progress;
        mparams.devices           = devs.data();
        size_t tgt_seed = 777;
        llama_model_ptr model_tgt(llama_model_init_from_user(tgt_gguf.get(), set_tensor_data_det, &tgt_seed, mparams));
        CHECK(model_tgt != nullptr);

        llama_context_params cp_tgt = llama_context_default_params();
        cp_tgt.n_ctx           = n_ctx;
        cp_tgt.n_batch         = (uint32_t) chunk_sz;
        cp_tgt.n_ubatch        = (uint32_t) chunk_sz;
        cp_tgt.n_seq_max       = 1;
        cp_tgt.n_threads       = 2;
        cp_tgt.n_threads_batch = 2;
        llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cp_tgt));
        CHECK(ctx_tgt != nullptr);

        auto model_dft = make_synthetic_dflash_model(n_ctx, n_swa, n_swa_sink, /*seed=*/ 888, n_embd, n_head);
        CHECK(llama_model_is_all_swa(model_dft.get()));
        CHECK(llama_model_n_swa(model_dft.get())      == (int32_t) n_swa);
        CHECK(llama_model_n_swa_sink(model_dft.get()) == (int32_t) n_swa_sink);

        auto make_dft_ctx = [&](ggml_type tk, ggml_type tv) -> llama_context_ptr {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = n_ctx;
            cp.n_batch         = (uint32_t) chunk_sz;
            cp.n_ubatch        = (uint32_t) chunk_sz;
            cp.n_seq_max       = 1;
            cp.swa_full        = false;
            cp.type_k          = tk;
            cp.type_v          = tv;
            cp.n_threads       = 2;
            cp.n_threads_batch = 2;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.ctx_other       = ctx_tgt.get();
            llama_context_ptr c(llama_init_from_model(model_dft.get(), cp));
            CHECK(c != nullptr);
            return c;
        };

        auto ctx_f16_full = make_dft_ctx(GGML_TYPE_F16,  GGML_TYPE_F16);
        auto ctx_q8_full  = make_dft_ctx(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        auto ctx_q8_skip  = make_dft_ctx(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);

        // Verify ~46.9% KV RAM reduction on Q8_0 vs F16
        const size_t kv_f16 = get_kv_bytes(ctx_f16_full.get());
        const size_t kv_q8  = get_kv_bytes(ctx_q8_full.get());
        CHECK(kv_f16 > 0 && kv_q8 > 0);
        CHECK(kv_q8 * 100 <= kv_f16 * 56); // 17/32 = 53.125%

        // Verify snapshot specs distinguish F16 vs Q8_0 draft KV types (zero collision!)
        const auto spec_f16 = llama_kv_snapshot_store::make_spec(
            ctx_f16_full.get(), "dflash_wide_swa", GGML_TYPE_F16, GGML_TYPE_F16);
        const auto spec_q8  = llama_kv_snapshot_store::make_spec(
            ctx_q8_full.get(),  "dflash_wide_swa", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        CHECK(spec_f16.type_k == GGML_TYPE_F16  && spec_f16.type_v == GGML_TYPE_F16);
        CHECK(spec_q8.type_k  == GGML_TYPE_Q8_0 && spec_q8.type_v  == GGML_TYPE_Q8_0);
        CHECK(llama_kv_snapshot_store::compute_spec_hash(spec_f16) !=
              llama_kv_snapshot_store::compute_spec_hash(spec_q8));

        // Run ubatch.embd KV injection: full token-by-token vs dflash_swa_skip (sink + gap + tail)
        const auto plan = server_dflash_swa_make_plan((llama_pos) n_prompt, (int32_t) n_swa, (int32_t) n_swa_sink, 0);
        CHECK(plan.has_skip_gap());

        for (int32_t p0 = 0; p0 < n_prompt; p0 += chunk_sz) {
            const int32_t len = std::min(chunk_sz, n_prompt - p0);
            std::vector<llama_pos> pos((size_t) len);
            for (int32_t k = 0; k < len; ++k) {
                pos[(size_t) k] = (llama_pos) (p0 + k);
            }
            CHECK(decode_embd_pos_list(ctx_f16_full.get(), pos, n_embd, 0) == 0);
            CHECK(decode_embd_pos_list(ctx_q8_full.get(),  pos, n_embd, 0) == 0);

            const auto act = server_dflash_swa_classify_chunk(plan, pos.data(), len);
            if (act == SERVER_DFLASH_SWA_CHUNK_KEEP_ALL) {
                CHECK(decode_embd_pos_list(ctx_q8_skip.get(), pos, n_embd, 0) == 0);
            } else if (act == SERVER_DFLASH_SWA_CHUNK_PARTIAL) {
                std::vector<int32_t> rows;
                server_dflash_swa_filter_rows(plan, pos.data(), len, rows);
                std::vector<llama_pos> sub_pos;
                sub_pos.reserve(rows.size());
                for (int32_t r : rows) {
                    sub_pos.push_back(pos[(size_t) r]);
                }
                CHECK(decode_embd_pos_list(ctx_q8_skip.get(), sub_pos, n_embd, 0) == 0);
            }
        }

        // Verify sink [0..n_swa_sink) + local tail are intact in Q8_0 skipped cache
        auto * iswa_q8_skip = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx_q8_skip.get()));
        CHECK(iswa_q8_skip != nullptr);
        const auto q8_skip_pos = collect_kv_positions(iswa_q8_skip->get_swa(), 0);
        for (llama_pos s = 0; s < (llama_pos) n_swa_sink; ++s) {
            CHECK(q8_skip_pos.count(s) == 1);
        }
        for (llama_pos t = n_prompt - (llama_pos) (n_swa - n_swa_sink); t < n_prompt; ++t) {
            CHECK(q8_skip_pos.count(t) == 1);
        }

        // Noise-block token decode attending over Hadamard-rotated sink + tail KV cache!
        const std::vector<llama_pos> query_block = {
            (llama_pos) n_prompt, (llama_pos) (n_prompt + 1),
            (llama_pos) (n_prompt + 2), (llama_pos) (n_prompt + 3),
        };
        CHECK(decode_pos_list(ctx_f16_full.get(), query_block, 0) == 0);
        CHECK(decode_pos_list(ctx_q8_full.get(),  query_block, 0) == 0);
        CHECK(decode_pos_list(ctx_q8_skip.get(),  query_block, 0) == 0);

        const float * l_f16     = llama_get_logits(ctx_f16_full.get());
        const float * l_q8_full = llama_get_logits(ctx_q8_full.get());
        const float * l_q8_skip = llama_get_logits(ctx_q8_skip.get());
        CHECK(l_f16 != nullptr && l_q8_full != nullptr && l_q8_skip != nullptr);

        float max_skip_diff = 0.0f;
        float max_q8_diff   = 0.0f;
        for (int v = 0; v < 64; ++v) {
            CHECK(std::isfinite(l_f16[v]));
            CHECK(std::isfinite(l_q8_full[v]));
            CHECK(std::isfinite(l_q8_skip[v]));
            max_skip_diff = std::max(max_skip_diff, std::fabs(l_q8_full[v] - l_q8_skip[v]));
            max_q8_diff   = std::max(max_q8_diff,   std::fabs(l_f16[v]     - l_q8_skip[v]));
        }
        CHECK(max_skip_diff < 1e-4f);
        CHECK(max_q8_diff   < 2e-2f);
        std::printf("[Test 7] PASS (kv_f16=%zu -> kv_q8=%zu [-%.1f%%], skip_diff=%.2e, q8_vs_f16=%.2e)\n",
                    kv_f16, kv_q8, 100.0 * (1.0 - (double) kv_q8 / (double) kv_f16),
                    (double) max_skip_diff, (double) max_q8_diff);
    }
}

} // namespace

int main() {
    llama_backend_init();

    test_is_masked_swa_truth_table();
    test_real_kv_cache_8192_eviction_and_mask();
    test_dflash_swa_skip_chunk_selection();
    test_compat_env_overrides_and_rollback();
    test_shift_split_ubatch_and_checkpoint_helpers();
    test_chunk1_sink_preservation_and_seq_rm_guard();
    test_wide_swa_q8_draft_kv_policy_and_parity();

    llama_backend_free();
    std::printf("ALL test-dflash-swa-sink TESTS PASSED!\n");
    return 0;
}
