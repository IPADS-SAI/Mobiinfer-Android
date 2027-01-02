// Server-level end-to-end regression suite for LRU session KV disk snapshots
// (server_context + llama_kv_snapshot_store on a synthetic Qwen4 Hybrid model:
// Full-Attn + GDN recurrent + QSA Indexer-K).
//
// Zero external model files required: synthesizes tiny (< 2 MiB) Qwen4 Hybrid
// and 1-layer Llama draft GGUF fixtures in a temporary directory cleaned via RAII.
//
// Coverage:
//   1. Cold long prompt -> auto-SAVED to llama_kv_snapshot_store (entry_count == 1, total_bytes > 0).
//   2. Cold reopened conversation (cache_prompt = false) with same prefix + new question ->
//      disk snapshot HIT, prefix skipped in prefill, 0-diff bit-exact greedy generation.
//   3. Follow-up turn in same conversation -> hits live RAM KV cache (no redundant disk read).
//   4. Speculative decoding (ctx_dft attached) -> clean ctx_dft clear/resync on snapshot restore,
//      zero crash, bit-exact greedy generation, and clean cold save under speculative mode.
//   5. Multimodal-to-text slot transition: input_tokens.has_mtmd safely skips disk snapshot
//      restore/save, while a subsequent text-only long-doc turn on the same slot hits disk
//      snapshot cleanly (both cache_prompt=false and cache_prompt=true).
//   6. Runtime set_kv_snapshot_enabled(false/true) and clear_kv_snapshots() work cleanly
//      with zero crash or UAF.

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "server-context.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-snapshot-store.h"
#include "../src/llama-model.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Pure KV snapshot gating helpers exported by `server-context` (`server-context-kvsnap.cpp`).
size_t server_kv_snapshot_parse_resave_delta_override(const char * raw);
size_t server_kv_snapshot_effective_resave_delta(
        size_t n_tokens,
        size_t base_delta,
        size_t override_delta);
size_t server_kv_snapshot_resolve_resave_delta(size_t n_tokens, size_t base_delta);
uint64_t server_kv_snapshot_min_bytes_from_geometry(
        size_t    n_tokens,
        size_t    live_kv_cells,
        uint32_t  n_kv_layers,
        uint32_t  n_head_kv,
        uint32_t  head_dim_k,
        uint32_t  head_dim_v,
        ggml_type type_k,
        ggml_type type_v,
        uint32_t  n_idx_layers,
        uint32_t  indexer_head_size);
uint64_t server_kv_snapshot_estimate_context_min_bytes(
        const llama_context * ctx,
        llama_seq_id          seq_id,
        size_t                n_tokens,
        ggml_type             type_k,
        ggml_type             type_v,
        bool                  allow_kv_payload);
bool server_kv_snapshot_parse_moe_shrink_low_mb(const char * raw, int32_t & out_mb);
int32_t server_kv_snapshot_compute_restore_reclaim_low_mb(
        uint64_t restore_bytes,
        bool     kv_needs_alloc,
        bool     kv_streaming,
        int32_t  base_low_mb);
int32_t server_kv_snapshot_resolve_restore_reclaim_low_mb(
        uint64_t restore_bytes,
        bool     kv_needs_alloc,
        bool     kv_streaming);

bool server_kv_snapshot_requires_strict_prefix(
        common_context_seq_rm_type tgt_seq_rm_type,
        bool                       require_dft,
        common_context_seq_rm_type dft_seq_rm_type);
bool server_kv_snapshot_allow_draft_restore_at_length(
        bool                       has_dft_ctx,
        common_context_seq_rm_type dft_seq_rm_type,
        size_t                     entry_n_tokens,
        size_t                     prompt_n_tokens);
std::string server_kv_snapshot_file_identity(const std::string & path);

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

#define CHECK(cond) check_cond((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_cond((cond), #cond, (msg), __LINE__)
#define REQUIRE(cond, msg)                                                     \
    do {                                                                       \
        const bool _ok = (cond);                                               \
        check_cond(_ok, #cond, (msg), __LINE__);                               \
        if (!_ok) {                                                            \
            throw std::runtime_error(std::string("REQUIRE failed: ") + (msg)); \
        }                                                                      \
    } while (0)

struct temp_dir_guard {
    std::filesystem::path path;

    explicit temp_dir_guard(const char * tag) {
        std::error_code ec;
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path(ec) /
               (std::string("test_server_kv_snapshot_") + tag + "_" + std::to_string((long long) now_ns));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~temp_dir_guard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

bool silent_progress(float, void *) {
    return true;
}

struct tensor_init_cfg {
    size_t seed  = 0;
    float  stdev = 0.15f;
};

void set_tensor_data_det_cfg(struct ggml_tensor * tensor, void * userdata) {
    const auto & cfg = *static_cast<const tensor_init_cfg *>(userdata);
    std::hash<std::string> hasher;
    std::mt19937 gen(static_cast<uint32_t>(hasher(tensor->name) + cfg.seed));
    std::normal_distribution<float> dis(0.0f, cfg.stdev);

    const int64_t ne = ggml_nelements(tensor);
    const bool is_norm = std::strstr(tensor->name, "norm") != nullptr;
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = is_norm ? (1.0f + 0.05f * dis(gen)) : dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            const float v = is_norm ? (1.0f + 0.05f * dis(gen)) : dis(gen);
            tmp[static_cast<size_t>(i)] = ggml_fp32_to_fp16(v);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    tensor_init_cfg cfg{ *static_cast<const size_t *>(userdata), 0.15f };
    set_tensor_data_det_cfg(tensor, &cfg);
}

void populate_vocab(gguf_context * gguf, llama_model_saver & ms) {
    constexpr size_t kVocabSize = 128;

    ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(kVocabSize));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));

    std::vector<std::string> tok_strs(kVocabSize);
    std::vector<const char *> tok_ptrs(kVocabSize);
    std::vector<float> tok_scores(kVocabSize, 0.0f);
    std::vector<int32_t> tok_types(kVocabSize, 1);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    for (size_t i = 3; i < kVocabSize; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
    }
    for (size_t i = 0; i < kVocabSize; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }

    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
}

llama_model_ptr init_cpu_model(gguf_context * gguf, size_t seed, float stdev = 0.15f) {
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
    tensor_init_cfg cfg{ seed, stdev };
    return llama_model_ptr(llama_model_init_from_user(gguf, set_tensor_data_det_cfg, &cfg, mparams));
}

std::string write_synthetic_qwen4_hybrid_gguf(const std::string & path, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());

    const uint32_t n_layer     = 4; // 3 GDN recurrent + 1 Full-Attn + QSA Indexer-K
    const uint32_t n_embd      = 64;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_ff        = 64;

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
    populate_vocab(gguf.get(), ms);

    // Hyper-connections & QSA Lightning Indexer
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      static_cast<uint32_t>(8));
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));

    // Tiny MoE
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 static_cast<uint32_t>(1));

    // Tiny GDN linear attention
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    static_cast<uint32_t>(2));

    llama_model_ptr model = init_cpu_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic Qwen4 Hybrid model init failed");
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

std::string write_synthetic_llama_draft_gguf(const std::string & path, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    populate_vocab(gguf.get(), ms);

    llama_model_ptr model = init_cpu_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic Llama draft model init failed");
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

std::string write_synthetic_dflash2_draft_gguf(const std::string & path, uint32_t n_ctx_train, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DFLASH, gguf.get());

    const uint32_t n_layer     = 1;
    const uint32_t n_embd      = 64;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head; // 16
    const uint32_t n_ff        = 64;
    const uint32_t sel_rank    = 16;
    const uint32_t sel_top_k   = 4;
    const uint32_t vocab_size  = 128;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_DFLASH));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,      n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,        n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,     std::vector<uint32_t>({n_embd_head / 2, 0, 0, 0}));
    ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE,           static_cast<uint32_t>(8));
    ms.add_kv(LLM_KV_DFLASH_CONV_KERNEL_SIZE,     static_cast<uint32_t>(3));
    ms.add_kv(LLM_KV_DFLASH_CONV_GROUP_SIZE,      static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_DFLASH_SELECTOR_RANK,        sel_rank);
    ms.add_kv(LLM_KV_DFLASH_SELECTOR_TOP_K,       sel_top_k);
    const std::vector<int32_t> target_layers = { 0, 2 };
    gguf_set_arr_data(gguf.get(), "dflash.target_layers", GGUF_TYPE_INT32, target_layers.data(), target_layers.size());
    populate_vocab(gguf.get(), ms);
    ms.add_kv(LLM_KV_TOKENIZER_MASK_ID,           static_cast<uint32_t>(0));

    const uint32_t n_embd_inp  = 2 * n_embd;
    const uint32_t n_embd_gqa  = n_embd_head * n_head_kv;
    const uint32_t conv_k      = 3;
    const uint32_t conv_g      = 4;
    const uint32_t conv_proj   = 2 * conv_k * (n_embd / conv_g);

    const size_t ctx_bytes = 8u * 1024u * 1024u;
    std::vector<uint8_t> mem_buf(ctx_bytes);
    ggml_init_params gip = { /*mem_size=*/ ctx_bytes, /*mem_buffer=*/ mem_buf.data(), /*no_alloc=*/ false };
    ggml_context * gctx = ggml_init(gip);
    REQUIRE(gctx != nullptr, "ggml_init for synthetic dflash2 tensors failed");

    auto fill_det = [&](const char * name, float * data, int64_t n, bool is_norm) {
        if (is_norm) {
            std::fill(data, data + n, 1.0f);
            return;
        }
        std::hash<std::string> h;
        std::mt19937 gen(static_cast<uint32_t>(h(name) + seed));
        std::normal_distribution<float> dis(0.0f, 0.12f);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = dis(gen);
        }
    };
    auto add_1d = [&](const char * name, int64_t ne0, bool is_norm) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        fill_det(name, static_cast<float *>(t->data), ne0, is_norm);
        gguf_add_tensor(gguf.get(), t);
    };
    auto add_2d = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        fill_det(name, static_cast<float *>(t->data), ne0 * ne1, false);
        gguf_add_tensor(gguf.get(), t);
    };
    auto add_3d = [&](const char * name, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, name);
        fill_det(name, static_cast<float *>(t->data), ne0 * ne1 * ne2, false);
        gguf_add_tensor(gguf.get(), t);
    };

    add_2d("output.weight",               n_embd,     vocab_size);
    add_2d("selector_predecessor.weight", sel_rank,   vocab_size);
    add_2d("selector_successor.weight",   sel_rank,   vocab_size);
    add_2d("selector_hidden.weight",      n_embd,     sel_rank);
    add_2d("fc.weight",                   n_embd_inp, n_embd);
    add_1d("enc.output_norm.weight",      n_embd,     true);
    add_1d("output_norm.weight",          n_embd,     true);

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_1d((p + "attn_norm.weight").c_str(),      n_embd,      true);
        add_2d((p + "attn_q.weight").c_str(),         n_embd,      n_embd_head * n_head);
        add_2d((p + "attn_k.weight").c_str(),         n_embd,      n_embd_gqa);
        add_2d((p + "attn_v.weight").c_str(),         n_embd,      n_embd_gqa);
        add_2d((p + "attn_output.weight").c_str(),    n_embd_head * n_head, n_embd);
        add_1d((p + "attn_q_norm.weight").c_str(),    n_embd_head, true);
        add_1d((p + "attn_k_norm.weight").c_str(),    n_embd_head, true);
        add_1d((p + "ffn_norm.weight").c_str(),       n_embd,      true);
        add_2d((p + "ffn_gate.weight").c_str(),       n_embd,      n_ff);
        add_2d((p + "ffn_down.weight").c_str(),       n_ff,        n_embd);
        add_2d((p + "ffn_up.weight").c_str(),         n_embd,      n_ff);
        add_3d((p + "attn_conv_base").c_str(),        n_embd,      conv_k, 2);
        add_2d((p + "attn_conv_proj.weight").c_str(), n_embd,      conv_proj);
        add_3d((p + "ffn_conv_base").c_str(),         n_embd,      conv_k, 2);
        add_2d((p + "ffn_conv_proj.weight").c_str(),  n_embd,      conv_proj);
    }

    REQUIRE(gguf_write_to_file(gguf.get(), path.c_str(), false), "gguf_write_to_file failed for synthetic dflash2");
    ggml_free(gctx);
    return path;
}

std::vector<char *> to_argv(std::vector<std::string> & args) {
    std::vector<char *> out;
    out.reserve(args.size());
    for (auto & s : args) {
        out.push_back(s.data());
    }
    return out;
}

struct server_harness {
    server_context ctx;
    std::thread    worker;
    bool           running = false;

    bool start(std::vector<std::string> argv) {
        common_params params;
        if (!common_params_parse(static_cast<int>(argv.size()), to_argv(argv).data(), params, LLAMA_EXAMPLE_SERVER)) {
            return false;
        }
        params.fit_params = false;
        if (!ctx.load_model(params)) {
            return false;
        }
        worker = std::thread([this]() { ctx.start_loop(); });
        running = true;
        return true;
    }

    void stop() {
        if (running) {
            ctx.terminate();
            if (worker.joinable()) {
                worker.join();
            }
            running = false;
        }
    }

    ~server_harness() {
        stop();
    }
};

struct completion_outcome {
    llama_tokens            tokens;
    int32_t                 n_prompt_tokens_cache = 0;
    int32_t                 n_decoded             = 0;
    int32_t                 n_drafted             = 0;
    int32_t                 n_drafted_accepted    = 0;
    double                  prompt_restore_ms     = 0.0;
    result_mobi_diagnostics mobi_diag;
    nlohmann::ordered_json  oaicompat_json;
};

completion_outcome run_completion(
        server_context & ctx_server,
        const std::vector<llama_token> & prompt_tokens,
        int n_predict,
        bool cache_prompt,
        bool mark_input_mtmd = false,
        bool return_progress = false,
        task_response_type res_type = TASK_RESPONSE_TYPE_NONE,
        int32_t n_before_user = 0,
        int id_slot = 0) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id                     = rd.get_new_id();
    task.id_slot                = id_slot;
    task.params.n_predict           = n_predict;
    task.params.cache_prompt        = cache_prompt;
    task.params.n_before_user       = n_before_user;
    task.params.stream              = false;
    task.params.return_tokens       = true;
    task.params.return_progress     = return_progress;
    task.params.res_type            = res_type;
    task.params.sampling.ignore_eos = true;
    task.params.sampling.logit_bias.push_back({ 2, -INFINITY }); // EOS token id = 2 in populate_vocab()
    task.params.sampling.temp       = 0.0f;
    task.params.sampling.seed       = 42;
    task.tokens.has_mtmd            = mark_input_mtmd;
    task.tokens.insert(prompt_tokens);

    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    REQUIRE(res != nullptr, "completion response was null");
    REQUIRE(!res->is_error(), "completion response returned error");
    auto * cmpl = dynamic_cast<server_task_result_cmpl_final *>(res.get());
    REQUIRE(cmpl != nullptr, "unexpected response type");
    REQUIRE(cmpl->n_decoded == n_predict, "unexpected n_decoded count");
    nlohmann::ordered_json oai_json;
    if (res_type != TASK_RESPONSE_TYPE_NONE) {
        oai_json = cmpl->to_json();
    }
    return {
        cmpl->tokens,
        cmpl->n_prompt_tokens_cache,
        cmpl->n_decoded,
        cmpl->timings.draft_n,
        cmpl->timings.draft_n_accepted,
        cmpl->timings.prompt_restore_ms,
        cmpl->mobi_diag,
        std::move(oai_json),
    };
}

void sync_server_idle(server_context & ctx_server) {
    auto rd = ctx_server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_METRICS);
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));
    auto res = rd.next([]() { return false; });
    REQUIRE(res != nullptr && !res->is_error(), "metrics sync failed");
    auto * metrics = dynamic_cast<server_task_result_metrics *>(res.get());
    REQUIRE(metrics != nullptr && metrics->n_processing_slots == 0, "slot still processing after metrics sync");
}

std::vector<llama_token> make_prompt(size_t n, uint32_t salt) {
    std::vector<llama_token> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<llama_token>(3 + ((i * 29u + salt * 17u + 5u) % 120u));
    }
    return out;
}

std::vector<llama_token> concat_tokens(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    std::vector<llama_token> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();

    temp_dir_guard tmp("e2e");
    const std::string qwen4_gguf = write_synthetic_qwen4_hybrid_gguf(
        (tmp.path / "tiny-qwen4-hybrid.gguf").string(), /*n_ctx_train=*/512, /*seed=*/2026);
    const std::string draft_gguf = write_synthetic_llama_draft_gguf(
        (tmp.path / "tiny-llama-draft.gguf").string(), /*n_ctx_train=*/512, /*seed=*/77);
    const std::string snap_dir = (tmp.path / "kv_snapshots").string();

    const std::vector<llama_token> doc_prefix  = make_prompt(96, 1);
    const std::vector<llama_token> doc2_prefix = make_prompt(104, 2);
    const std::vector<llama_token> doc3_prefix = make_prompt(96, 3);
    const std::vector<llama_token> doc4_prefix = make_prompt(96, 4);
    const std::vector<llama_token> q2_suffix   = make_prompt(16, 11);
    const std::vector<llama_token> q3_suffix   = make_prompt(12, 23);
    const std::vector<llama_token> other_turn  = make_prompt(48, 37);

    const std::vector<llama_token> doc_plus_q2  = concat_tokens(doc_prefix, q2_suffix);
    const std::vector<llama_token> doc2_plus_q2 = concat_tokens(doc2_prefix, q2_suffix);
    const std::vector<llama_token> doc4_plus_q2 = concat_tokens(doc4_prefix, q2_suffix);
    constexpr int kPredict = 8;

    try {
        // ── Baseline reference (no snapshot store) ───────────────────────────
        llama_tokens ref_q2_tokens;
        llama_tokens ref_doc2_q2_tokens;
        llama_tokens ref_doc4_q2_tokens;
        {
            server_harness ref_srv;
            REQUIRE(ref_srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "reference server start failed");

            const auto r1 = run_completion(ref_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
            const auto r2 = run_completion(ref_srv.ctx, doc2_plus_q2, kPredict, /*cache_prompt=*/false);
            const auto r4 = run_completion(ref_srv.ctx, doc4_plus_q2, kPredict, /*cache_prompt=*/false);
            ref_q2_tokens      = r1.tokens;
            ref_doc2_q2_tokens = r2.tokens;
            ref_doc4_q2_tokens = r4.tokens;
            REQUIRE((int) ref_q2_tokens.size() == kPredict, "ref_q2 token count");
            REQUIRE((int) ref_doc2_q2_tokens.size() == kPredict, "ref_doc2_q2 token count");
            REQUIRE((int) ref_doc4_q2_tokens.size() == kPredict, "ref_doc4_q2 token count");
            ref_srv.stop();
        }

        // ── Scenarios 1, 2, 3, 5, 6 on Qwen4 Hybrid server_context ───────────
        {
            server_harness srv;
            REQUIRE(srv.start({
                "llama-server", "-m", qwen4_gguf,
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "subject server start failed");

            srv.ctx.configure_kv_snapshot_store(
                snap_dir,
                /*enabled=*/true,
                /*max_bytes=*/64ull * 1024ull * 1024ull,
                /*max_entries=*/8u,
                /*min_tokens=*/64u);

            // Scenario 1: Cold long prompt -> auto-SAVED to llama_kv_snapshot_store
            {
                const auto r1 = run_completion(srv.ctx, doc_prefix, 4, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                CHECK(r1.n_prompt_tokens_cache == 0);
                const auto st = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st.entry_count == 1u, "expected 1 saved snapshot after cold long prompt");
                CHECK_MSG(st.saves == 1u, "expected 1 snapshot save recorded");
                CHECK_MSG(st.total_bytes > 0u, "expected non-zero saved snapshot bytes");
                CHECK_MSG(st.hits == 0u, "expected 0 disk hits on cold save");
                std::printf("[Scenario 1] PASS: cold 96-tok Qwen4 Hybrid prompt auto-saved (%llu bytes)\n",
                            (unsigned long long) st.total_bytes);
            }

            // Scenario 2: Cold reopened conversation (cache_prompt = false, simulating MoeRuntime::restore())
            completion_outcome r_reopen;
            {
                r_reopen = run_completion(srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                const auto st = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st.hits == 1u, "expected disk snapshot HIT on reopened cache_prompt=false turn");
                CHECK_MSG(r_reopen.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "expected all 96 prefix tokens skipped in prefill");
                CHECK_MSG(r_reopen.tokens == ref_q2_tokens,
                          "expected bit-exact greedy generation after disk snapshot restore");
                std::printf("[Scenario 2] PASS: reopened cache_prompt=false HIT (cached=%d/%zu, bit-exact greedy)\n",
                            r_reopen.n_prompt_tokens_cache, doc_plus_q2.size());
            }

            // Scenario 3: Follow-up turn in same conversation hits live RAM KV cache (no redundant disk read)
            {
                const auto turn3_prompt = concat_tokens(concat_tokens(doc_plus_q2, r_reopen.tokens), q3_suffix);
                const auto r3 = run_completion(srv.ctx, turn3_prompt, 4, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                const auto st = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(r3.n_prompt_tokens_cache >= (int32_t) doc_plus_q2.size(),
                          "expected follow-up turn to hit live RAM KV cache");
                CHECK_MSG(st.hits == 1u, "expected no redundant disk snapshot read when RAM KV hits");
                std::printf("[Scenario 3] PASS: follow-up turn hit live RAM KV (cached=%d, disk hits still %llu)\n",
                            r3.n_prompt_tokens_cache, (unsigned long long) st.hits);
            }

            // Scenario 5: VLM pure-text (has_mtmd=true, has_media=false) MUST save & hit cleanly
            // without GGML_ASSERT(!has_mtmd); actual media (has_media=true / LLAMA_TOKEN_NULL)
            // MUST skip disk snapshot restore & save; subsequent text-only turn hits cleanly.
            {
                const auto st_before = srv.ctx.get_kv_snapshot_stats();

                // 5A: Pure-text prompt with has_mtmd=true, has_media()=false (simulates VLM with
                //     mctx != nullptr and empty cli_files) -> auto-SAVES cleanly!
                const auto r_vlm_save = run_completion(
                    srv.ctx, doc4_prefix, 4, /*cache_prompt=*/false, /*mark_input_mtmd=*/true);
                sync_server_idle(srv.ctx);
                const auto st_after_vlm_save = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(r_vlm_save.n_prompt_tokens_cache == 0,
                          "cold VLM pure-text prompt should prefill from scratch");
                CHECK_MSG(st_after_vlm_save.entry_count == st_before.entry_count + 1u,
                          "pure-text prompt with has_mtmd=true & has_media=false must auto-SAVE");
                CHECK_MSG(st_after_vlm_save.saves == st_before.saves + 1u,
                          "pure-text prompt with has_mtmd=true & has_media=false must increment saves");

                // 5B: Reopened pure-text prompt with has_mtmd=true, has_media()=false -> HITS disk snapshot
                //     bit-exact without hitting GGML_ASSERT(!has_mtmd)!
                const auto r_vlm_hit = run_completion(
                    srv.ctx, doc4_plus_q2, kPredict, /*cache_prompt=*/false, /*mark_input_mtmd=*/true);
                sync_server_idle(srv.ctx);
                const auto st_after_vlm_hit = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_after_vlm_hit.hits == st_before.hits + 1u,
                          "pure-text prompt with has_mtmd=true & has_media=false must HIT disk snapshot");
                CHECK_MSG(r_vlm_hit.n_prompt_tokens_cache == (int32_t) doc4_prefix.size(),
                          "VLM pure-text snapshot restore must skip full 96-tok prefix");
                CHECK_MSG(r_vlm_hit.tokens == ref_doc4_q2_tokens,
                          "VLM pure-text snapshot restore must match reference greedy tokens");

                // 5C: Prompt containing media sentinel token (LLAMA_TOKEN_NULL after matching
                //     doc_prefix) must NOT hit or save disk snapshots and must leave slot healthy.
                {
                    auto rd = srv.ctx.get_response_reader();
                    server_task media_task(SERVER_TASK_TYPE_COMPLETION);
                    media_task.id                     = rd.get_new_id();
                    media_task.id_slot                = 0;
                    media_task.params.n_predict       = 4;
                    media_task.params.cache_prompt    = false;
                    media_task.params.stream          = false;
                    media_task.params.return_tokens   = true;
                    media_task.params.sampling.temp   = 0.0f;
                    media_task.tokens.has_mtmd        = true;
                    media_task.tokens.insert(doc_prefix);
                    media_task.tokens.insert(llama_tokens{ LLAMA_TOKEN_NULL });
                    CHECK(media_task.tokens.get_text_tokens().size() == doc_prefix.size());
                    CHECK(media_task.tokens.size() == doc_prefix.size() + 1u);

                    rd.post_task(std::move(media_task));
                    auto media_res = rd.next([]() { return false; });
                    REQUIRE(media_res != nullptr, "media task response was null");
                    CHECK_MSG(media_res->is_error(), "unmapped media sentinel prompt must be rejected cleanly");
                    sync_server_idle(srv.ctx);

                    const auto st_after_media = srv.ctx.get_kv_snapshot_stats();
                    CHECK_MSG(st_after_media.hits == st_after_vlm_hit.hits,
                              "prompt with LLAMA_TOKEN_NULL must NOT hit disk snapshot");
                    CHECK_MSG(st_after_media.saves == st_after_vlm_hit.saves,
                              "prompt with LLAMA_TOKEN_NULL must NOT save disk snapshot");
                    CHECK_MSG(st_after_media.entry_count == st_after_vlm_hit.entry_count,
                              "prompt with LLAMA_TOKEN_NULL must leave entry_count unchanged");
                }

                // 5D: Immediately switch to text-only doc_plus_q2 (both cache_prompt=false & true) -> HIT!
                const auto r_text_after_media = run_completion(
                    srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false, /*mark_input_mtmd=*/false);
                sync_server_idle(srv.ctx);
                const auto st_after_text = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_after_text.hits == st_after_vlm_hit.hits + 1u,
                          "text-only prompt after media turn must hit disk snapshot");
                CHECK_MSG(r_text_after_media.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "text-only prompt after media turn must restore full prefix");
                CHECK_MSG(r_text_after_media.tokens == ref_q2_tokens,
                          "text-only prompt after media turn must match reference greedy tokens");

                (void) run_completion(srv.ctx, other_turn, 2, /*cache_prompt=*/false, /*mark_input_mtmd=*/true);
                sync_server_idle(srv.ctx);
                const auto r_text_cached = run_completion(
                    srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/true, /*mark_input_mtmd=*/false);
                sync_server_idle(srv.ctx);
                const auto st_after_cached = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_after_cached.hits == st_after_vlm_hit.hits + 2u,
                          "text-only cache_prompt=true turn after different has_mtmd turn must hit disk snapshot");
                CHECK_MSG(r_text_cached.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "restored prefix length mismatch on has_mtmd->text cache_prompt=true transition");
                CHECK_MSG(r_text_cached.tokens == ref_q2_tokens,
                          "greedy tokens mismatch on has_mtmd->text cache_prompt=true transition");
                std::printf("[Scenario 5] PASS: VLM pure-text (has_mtmd=true, has_media=false) SAVED & HIT; has_media()=true skipped; transition HIT bit-exact\n");
            }

            // Scenario 6: Runtime set_kv_snapshot_enabled(false/true) and clear_kv_snapshots()
            {
                const auto st0 = srv.ctx.get_kv_snapshot_stats();
                srv.ctx.set_kv_snapshot_enabled(false);

                // While disabled: neither restore nor save should trigger.
                const auto r_dis = run_completion(srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(r_dis.n_prompt_tokens_cache == 0, "disabled snapshot store must not restore");
                CHECK_MSG(r_dis.tokens == ref_q2_tokens, "disabled snapshot generation must remain exact");
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().hits == st0.hits, "disabled snapshot must not count hit");

                (void) run_completion(srv.ctx, doc3_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().entry_count == st0.entry_count,
                          "disabled snapshot store must not save new entries");
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().saves == st0.saves,
                          "disabled snapshot store must not increment saves");

                // Re-enable and clear_kv_snapshots().
                srv.ctx.set_kv_snapshot_enabled(true);
                srv.ctx.clear_kv_snapshots();
                const auto st_cleared = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st_cleared.entry_count == 0u, "clear_kv_snapshots must reset entry_count to 0");
                CHECK_MSG(st_cleared.total_bytes == 0u, "clear_kv_snapshots must reset total_bytes to 0");

                // Re-populate doc_prefix cleanly after clear for Scenario 4 (speculative).
                (void) run_completion(srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "re-save after clear_kv_snapshots succeeded");
                std::printf("[Scenario 6] PASS: set_kv_snapshot_enabled(false/true) and clear_kv_snapshots() clean\n");
            }

            // Scenario 7: Cumulative multi-turn crossing of kv_snapshot_min_tokens
            // Turn 1 (60 tok < min_tokens=80) -> not saved.
            // Turn 2 (+30 tok -> 90 tok >= 80, cache=60 > 0, processed=30 < 2048) -> MUST save!
            // Turn 3 (+20 tok -> 110 tok < 90 + 2048) -> MUST NOT redundantly re-save!
            {
                srv.ctx.clear_kv_snapshots();
                const auto mt_t1 = make_prompt(60, 701);
                const auto mt_t2 = concat_tokens(mt_t1, make_prompt(30, 702));
                const auto mt_t3 = concat_tokens(mt_t2, make_prompt(20, 703));

                const auto st0 = srv.ctx.get_kv_snapshot_stats();
                (void) run_completion(srv.ctx, mt_t1, 2, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().saves == st0.saves,
                          "Scenario 7 Turn 1 (< min_tokens) must not save");

                (void) run_completion(srv.ctx, mt_t2, 2, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                const auto st2 = srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(st2.saves == st0.saves + 1u && st2.entry_count == 1u,
                          "Scenario 7 Turn 2 crossing min_tokens with cache>0 & small delta must auto-SAVE");

                (void) run_completion(srv.ctx, mt_t3, 2, /*cache_prompt=*/true);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().saves == st2.saves,
                          "Scenario 7 Turn 3 small delta after save must skip redundant re-save");

                // Restore doc_prefix snapshot for Scenario 4 (speculative) below
                srv.ctx.clear_kv_snapshots();
                (void) run_completion(srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(srv.ctx);
                CHECK_MSG(srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "re-save doc_prefix after Scenario 7 succeeded");
                std::printf("[Scenario 7] PASS: cumulative multi-turn crossing of min_tokens auto-saves once and skips tiny follow-up delta\n");
            }

            srv.stop();
        }

        auto check_slot_pair = [&](server_context & ctx, const std::string & store, bool require_draft) {
            // A stale draft can have exactly the same length as the restored target.
            // Use normal slot saves for two independent prompts, then swap the draft.
            const auto file_a = tmp.path / "prompt-a.bin";
            const auto file_b = tmp.path / "prompt-b.bin";
            auto slot_action = [&](server_task_type type, const std::filesystem::path & path,
                                   bool reject = false, size_t expected_tokens = 0, server_context * source = nullptr) {
                auto rd = (source ? *source : ctx).get_response_reader();
                server_task task(type);
                task.id = rd.get_new_id();
                task.slot_action.id_slot = 0;
                task.slot_action.filename = path.filename().string();
                task.slot_action.filepath = path.string();
                rd.post_task(std::move(task));
                auto result = rd.next([]() { return false; });
                if (reject) {
                    auto * err = dynamic_cast<server_task_result_error *>(result.get());
                    const auto expected = type == SERVER_TASK_TYPE_SLOT_SAVE ? ERROR_TYPE_SERVER : ERROR_TYPE_INVALID_REQUEST;
                    CHECK_MSG(err && err->err_type == expected, "expected a failed slot action");
                    return;
                }
                REQUIRE(result && !result->is_error(), "slot action failed");
                auto * saved = dynamic_cast<server_task_result_slot_save_load *>(result.get());
                REQUIRE(saved && saved->n_tokens == (expected_tokens ? expected_tokens : doc_prefix.size()),
                        "unexpected slot size");
            };
            ctx.configure_kv_snapshot_store(store, false, 0, 0, 0);
            (void) run_completion(ctx, doc_prefix, 1, /*cache_prompt=*/true);
            sync_server_idle(ctx);
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, file_a);
            (void) run_completion(ctx, doc3_prefix, 1, /*cache_prompt=*/true);
            sync_server_idle(ctx);
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, file_b);
            auto contents = [](const std::filesystem::path & file) {
                std::ifstream input(file, std::ios::binary);
                return std::string(std::istreambuf_iterator<char>(input), {});
            };
            if (require_draft) {
                // Fail the draft's atomic write while overwriting A with B.
                // Both original files must remain usable, even if the target fit.
                const auto old_target = contents(file_a);
                const auto old_draft = contents(file_a.string() + ".dft");
                REQUIRE(!old_target.empty() && !old_draft.empty(), "missing original pair");
                const auto blocker = file_a.string() + ".dft.tmp";
                std::filesystem::create_directory(blocker);
                std::ofstream(blocker + "/keep") << "occupied";
                slot_action(SERVER_TASK_TYPE_SLOT_SAVE, file_a, /*reject=*/true);
                CHECK_MSG(contents(file_a) == old_target, "failed overwrite replaced original target");
                CHECK_MSG(contents(file_a.string() + ".dft") == old_draft, "failed overwrite lost original draft");
                std::filesystem::remove(blocker + "/keep");
                std::filesystem::remove(blocker);
            }
            auto * dft_ctx = ctx.get_draft_context();
            REQUIRE(dft_ctx, "slot restore: missing draft context");
            const auto draft_pos = [&]() {
                return llama_memory_seq_pos_max(llama_get_memory(dft_ctx), 0);
            };
            slot_action(SERVER_TASK_TYPE_SLOT_RESTORE, file_a);
            REQUIRE(draft_pos() == (llama_pos) doc_prefix.size() - 1, "slot restore: paired draft did not load");
            std::filesystem::copy_file(file_b.string() + ".dft", file_a.string() + ".dft",
                                       std::filesystem::copy_options::overwrite_existing);
            slot_action(SERVER_TASK_TYPE_SLOT_RESTORE, file_a, /*reject=*/true);
            CHECK_MSG(llama_memory_seq_pos_max(llama_get_memory(ctx.get_llama_context()), 0) == -1,
                      "slot restore: an incomplete pair must clear the target");
            CHECK_MSG(draft_pos() == -1, "slot restore: stale equal-length draft must be discarded");
            const auto after_stale = run_completion(ctx, doc_plus_q2, kPredict, /*cache_prompt=*/true);
            sync_server_idle(ctx);
            CHECK_MSG(after_stale.n_prompt_tokens_cache == 0,
                      "slot restore: replay must start at the beginning after rejection");
            CHECK_MSG(after_stale.tokens == ref_q2_tokens, "slot restore: continuation differs after stale draft");
            CHECK_MSG(after_stale.n_drafted > 0, "slot restore: draft should rebuild after stale sidecar");
            CHECK_MSG(llama_memory_seq_pos_min(llama_get_memory(dft_ctx), 0) == 0,
                      "slot restore: the draft must cover the entire prefix after continuation");

            // A legacy target-only save is still usable with an optional draft.
            std::filesystem::remove(file_a.string() + ".dft");
            slot_action(SERVER_TASK_TYPE_SLOT_RESTORE, file_a, require_draft);
            CHECK_MSG(draft_pos() == -1, "slot restore: previous draft leaked after missing sidecar");
            slot_action(SERVER_TASK_TYPE_SLOT_RESTORE, file_b);
            CHECK_MSG(draft_pos() == (llama_pos) doc3_prefix.size() - 1, "slot restore: valid pair retry failed");

            // The target is writable even though its required sidecar cannot be opened.
            const auto failed = tmp.path / "blocked.bin";
            if (require_draft) {
                const auto blocked = failed.string() + ".dft";
                std::filesystem::create_directory(blocked);
                slot_action(SERVER_TASK_TYPE_SLOT_SAVE, failed, /*reject=*/true);
                CHECK_MSG(std::filesystem::is_directory(blocked), "failed save removed a directory");
                CHECK_MSG(draft_pos() == (llama_pos) doc3_prefix.size() - 1, "failed save modified live KV");
            }

            // Matching token metadata can still accompany an empty draft cache.
            llama_memory_clear(llama_get_memory(dft_ctx), true);
            if (require_draft) {
                slot_action(SERVER_TASK_TYPE_SLOT_SAVE, tmp.path / "incomplete.bin", /*reject=*/true);
                CHECK_MSG(!std::filesystem::exists(tmp.path / "incomplete.bin"), "incomplete state wrote a target");
            }
            REQUIRE(llama_state_seq_save_file(dft_ctx, (file_b.string() + ".dft").c_str(), 0,
                        doc3_prefix.data(), doc3_prefix.size()) > 0, "empty draft setup");
            slot_action(SERVER_TASK_TYPE_SLOT_RESTORE, file_b, /*reject=*/true);
            CHECK_MSG(llama_memory_seq_pos_max(llama_get_memory(ctx.get_llama_context()), 0) == -1,
                      "slot restore: empty matching draft must invalidate target");

            // A regular save after decoding must still work, not just a prefill-only save.
            const auto gen = run_completion(ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
            sync_server_idle(ctx);
            const auto gen_file = tmp.path / "answer.bin";
            const size_t n_saved = doc_plus_q2.size() + gen.tokens.size() - 1;
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, gen_file, /*reject=*/false, n_saved);
            slot_action(SERVER_TASK_TYPE_SLOT_RESTORE, gen_file, /*reject=*/false, n_saved);
            CHECK_MSG(draft_pos() == (llama_pos) n_saved - 1, "draft must include decoded tokens");

            // Reusing a filename across server restarts without speculation
            // must not leave the previous draft next to the new target.
            server_harness plain;
            REQUIRE(plain.start({
                "llama-server", "-m", qwen4_gguf, "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on", "--no-warmup", "-ngl", "0", "-t", "1",
            }), "target-only slot server start failed");
            (void) run_completion(plain.ctx, doc_prefix, 1, /*cache_prompt=*/true);
            sync_server_idle(plain.ctx);
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, gen_file, false, doc_prefix.size(), &plain.ctx);
            const auto separate = tmp.path / "separate.bin";
            const auto neighbor = separate.string() + ".dft";
            auto adjacent = make_prompt(300, 7);
            (void) run_completion(plain.ctx, adjacent, 1, /*cache_prompt=*/false);
            sync_server_idle(plain.ctx);
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, separate, false, adjacent.size(), &plain.ctx);
            const auto original = contents(separate);
            std::ofstream(neighbor) << "unrelated";
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, separate, /*reject=*/true, 0, &plain.ctx);
            CHECK_MSG(contents(neighbor) == "unrelated", "target-only save changed an unrelated file");
            CHECK_MSG(contents(separate) == original, "failed save changed the original target");

            // The first 256 tokens match, but token 257 differs in the independent slot.
            adjacent[256] = adjacent[257];
            (void) run_completion(plain.ctx, adjacent, 1, /*cache_prompt=*/false);
            sync_server_idle(plain.ctx);
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, neighbor, false, adjacent.size(), &plain.ctx);
            const auto independent = contents(neighbor);
            REQUIRE(!independent.empty() && independent != original, "missing independent target");
            slot_action(SERVER_TASK_TYPE_SLOT_SAVE, separate, /*reject=*/true, 0, &plain.ctx);
            CHECK_MSG(contents(separate) == original, "overwrite replaced the original beside an independent target");
            CHECK_MSG(contents(neighbor) == independent, "overwrite removed an independent slot file");
            std::filesystem::remove(separate);
            std::filesystem::remove(neighbor);
            plain.stop();
            CHECK_MSG(!std::filesystem::exists(gen_file.string() + ".dft"), "target-only overwrite retained a stale draft");
            slot_action(SERVER_TASK_TYPE_SLOT_RESTORE, gen_file, require_draft);
            CHECK_MSG(draft_pos() == -1, "target-only overwrite restored an unrelated draft");
        };

        // ── Scenario 4: Speculative decoding (ctx_dft attached) ──────────────
        {
            server_harness spec_srv;
            REQUIRE(spec_srv.start({
                "llama-server", "-m", qwen4_gguf,
                "--spec-draft-model", draft_gguf,
                "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                "-c", "512", "--parallel", "1",
                "-b", "128", "-ub", "128", "-fa", "on",
                "--no-warmup", "-ngl", "0", "-t", "1",
            }), "speculative server start failed");

            spec_srv.ctx.configure_kv_snapshot_store(
                snap_dir,
                /*enabled=*/true,
                /*max_bytes=*/64ull * 1024ull * 1024ull,
                /*max_entries=*/8u,
                /*min_tokens=*/64u);

            // 4A: Restore an existing target-only prefix with draft suspended.
            const auto r_spec_hit = run_completion(spec_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
            sync_server_idle(spec_srv.ctx);
            const auto st_spec_hit = spec_srv.ctx.get_kv_snapshot_stats();
            CHECK_MSG(st_spec_hit.hits == 1u, "speculative server must HIT pre-saved disk snapshot");
            CHECK_MSG(r_spec_hit.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                      "speculative server must skip restored prefix");
            CHECK_MSG(r_spec_hit.n_drafted == 0, "target-only restore must suspend the draft with missing history");
            CHECK_MSG(r_spec_hit.tokens == ref_q2_tokens,
                      "speculative generation after snapshot restore must be bit-exact greedy");

            // 4B: Cold save under speculative mode (doc2_prefix) + restore hit on doc2_plus_q2
            (void) run_completion(spec_srv.ctx, doc2_prefix, 4, /*cache_prompt=*/false);
            sync_server_idle(spec_srv.ctx);
            CHECK_MSG(spec_srv.ctx.get_kv_snapshot_stats().entry_count == 2u,
                      "speculative server must auto-save new long prefix");

            const auto r_spec_hit2 = run_completion(spec_srv.ctx, doc2_plus_q2, kPredict, /*cache_prompt=*/false);
            sync_server_idle(spec_srv.ctx);
            CHECK_MSG(spec_srv.ctx.get_kv_snapshot_stats().hits == 2u,
                      "speculative server must HIT newly saved doc2 snapshot");
            CHECK_MSG(r_spec_hit2.n_prompt_tokens_cache == (int32_t) doc2_prefix.size(),
                      "speculative server must skip doc2 prefix");
            CHECK_MSG(r_spec_hit2.n_drafted > 0, "speculative server must draft on doc2 restore");
            CHECK_MSG(r_spec_hit2.tokens == ref_doc2_q2_tokens,
                      "speculative doc2 restore must match reference greedy tokens");

            check_slot_pair(spec_srv.ctx, snap_dir, /*require_draft=*/false);

            std::printf("[Scenario 4] PASS: speculative ctx_dft clear/resync on snapshot restore (drafted=%d/%d, bit-exact)\n",
                        r_spec_hit.n_drafted, r_spec_hit2.n_drafted);
            spec_srv.stop();
        }

        // ── Scenario 8: Feature-conditioned DFlash/DSpark draft KV snapshot restore ─
        // Regression for disk kv_snapshots leaving ctx_dft almost empty on snapshot-hit turns
        // (collapsing DSpark/DFlash acceptance to AL~1.04-1.41).
        {
            const std::string dflash_gguf = write_synthetic_dflash2_draft_gguf(
                (tmp.path / "tiny-dflash2-draft.gguf").string(), /*n_ctx_train=*/512, /*seed=*/303);
            const std::string dflash_gguf_v2 = write_synthetic_dflash2_draft_gguf(
                (tmp.path / "tiny-dflash2-draft-v2.gguf").string(), /*n_ctx_train=*/512, /*seed=*/404);
            const std::string dflash_snap_dir = (tmp.path / "kv_snapshots_dflash").string();

            // 8A: Pre-seed a legacy target-only snapshot (no .dft.bin) for doc_prefix
            {
                server_harness tgt_only;
                REQUIRE(tgt_only.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "target-only pre-seed server start failed");
                tgt_only.ctx.configure_kv_snapshot_store(dflash_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                (void) run_completion(tgt_only.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(tgt_only.ctx);
                CHECK_MSG(tgt_only.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "Scenario 8A: pre-seeded target-only snapshot saved");
                tgt_only.stop();
            }

            // 8B: Start DFlash server against the same store:
            //  - Turn 1 on doc_prefix MUST treat target-only snapshot as MISS (never restore blind empty ctx_dft)
            //    and MUST upgrade the on-disk entry with a `.dft.bin` sidecar!
            //  - Turn 2 on reopened doc_plus_q2 (cache_prompt=false) MUST HIT both ctx_tgt & ctx_dft,
            //    preserving full draft KV state (pos_max + size matching cold prefill, NOT near-empty!).
            size_t dft_state_bytes_after_hit = 0;
            {
                server_harness df_srv;
                REQUIRE(df_srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "--spec-type", "draft-dflash",
                    "--spec-draft-model", dflash_gguf,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "DFlash server start failed");
                df_srv.ctx.configure_kv_snapshot_store(dflash_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                // First turn sees target-only snapshot without .dft.bin -> MISS, prefills & upgrades with .dft.bin
                const auto r_upgrade = run_completion(df_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(df_srv.ctx);
                CHECK_MSG(r_upgrade.n_prompt_tokens_cache == 0,
                          "Scenario 8B: DFlash must not restore target-only snapshot without draft sidecar");
                CHECK_MSG(df_srv.ctx.get_kv_snapshot_stats().hits == 0u,
                          "Scenario 8B: target-only snapshot must count as miss for DFlash");
                CHECK_MSG(df_srv.ctx.get_kv_snapshot_stats().saves == 1u,
                          "Scenario 8B: DFlash must upgrade snapshot on disk with draft sidecar");

                int dft_sidecar_files = 0;
                for (const auto & item : std::filesystem::directory_iterator(dflash_snap_dir)) {
                    const std::string fn = item.path().filename().string();
                    if (fn.size() > 8u && fn.compare(fn.size() - 8u, 8u, ".dft.bin") == 0) {
                        ++dft_sidecar_files;
                    }
                }
                CHECK_MSG(dft_sidecar_files == 1,
                          "Scenario 8B: expected 1 .dft.bin sidecar in kv_snapshots_dflash");

                llama_context * ctx_dft = df_srv.ctx.get_draft_context();
                REQUIRE(ctx_dft != nullptr, "Scenario 8B: get_draft_context must be non-null");
                const size_t cold_dft_bytes = llama_state_seq_get_size(ctx_dft, 0);
                CHECK_MSG(cold_dft_bytes > 0u, "Scenario 8B: cold ctx_dft state non-empty");

                // Pollute slot with unrelated short turn, then reopen doc_plus_q2 with cache_prompt=false -> HIT!
                (void) run_completion(df_srv.ctx, other_turn, 2, /*cache_prompt=*/false);
                sync_server_idle(df_srv.ctx);

                const auto r_df_hit = run_completion(df_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(df_srv.ctx);
                CHECK_MSG(df_srv.ctx.get_kv_snapshot_stats().hits == 1u,
                          "Scenario 8B: DFlash reopened turn must HIT upgraded target+draft snapshot");
                CHECK_MSG(r_df_hit.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "Scenario 8B: DFlash hit must skip full 96-tok prefix");
                CHECK_MSG(r_df_hit.n_drafted > 0, "Scenario 8B: DFlash must draft after snapshot restore");
                CHECK_MSG(r_df_hit.tokens == ref_q2_tokens,
                          "Scenario 8B: DFlash snapshot restore must produce bit-exact greedy tokens");

                // Verify ctx_dft holds ALL prefix + suffix cells (NOT just the 16-tok suffix!).
                const llama_pos dft_pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_dft), 0);
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0);
                dft_state_bytes_after_hit = llama_state_seq_get_size(ctx_dft, 0);
                CHECK_MSG(dft_pos_min == 0,
                          "Scenario 8B: restored ctx_dft pos_min must be 0 (got " + std::to_string(dft_pos_min) + ")");
                CHECK_MSG(dft_pos_max >= (llama_pos) (doc_plus_q2.size() - 1),
                          "Scenario 8B: restored ctx_dft pos_max must cover full prompt");
                CHECK_MSG(dft_state_bytes_after_hit >= cold_dft_bytes,
                          "Scenario 8B: restored ctx_dft bytes (" + std::to_string(dft_state_bytes_after_hit) +
                          ") must cover full prefix (>= cold " + std::to_string(cold_dft_bytes) + ")");
                check_slot_pair(df_srv.ctx, dflash_snap_dir, /*require_draft=*/true);
                df_srv.stop();
            }

            // 8C: Switching to a different DFlash draft model GGUF must reject the old .dft.bin cleanly!
            {
                server_harness df_srv2;
                REQUIRE(df_srv2.start({
                    "llama-server", "-m", qwen4_gguf,
                    "--spec-type", "draft-dflash",
                    "--spec-draft-model", dflash_gguf_v2,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "DFlash v2 server start failed");
                df_srv2.ctx.configure_kv_snapshot_store(dflash_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                const auto r_mismatch = run_completion(df_srv2.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(df_srv2.ctx);
                CHECK_MSG(df_srv2.ctx.get_kv_snapshot_stats().hits == 0u,
                          "Scenario 8C: mismatched DFlash draft model must NOT hit old .dft.bin");
                CHECK_MSG(r_mismatch.n_prompt_tokens_cache == 0,
                          "Scenario 8C: mismatched DFlash draft model must cold-prefill cleanly");
                CHECK_MSG(r_mismatch.tokens == ref_q2_tokens,
                          "Scenario 8C: mismatched DFlash fallback must stay bit-exact greedy");
                df_srv2.stop();
            }

            std::printf("[Scenario 8] PASS: DFlash/DSpark draft sidecar upgrade, full ctx_dft restore (%zu B), & draft-model mismatch rejection\n",
                        dft_state_bytes_after_hit);
        }

        // ── Scenario 9: Per-request prefill & KV-reuse diagnostics (Issue #536) ─
        // Verifies structured result_mobi_diagnostics, opt-in OAICompat JSON gating,
        // repeated-prompt RAM hit (eval_tokens=1), disk snapshot HIT/SKIP/CORRUPT,
        // context-overflow diagnostics, and kv_diag_log_cb forwarding.
        {
            const std::string diag_snap_dir = (tmp.path / "kv_snapshots_diag").string();

            // 9A: Standard Transformer KV (tiny Llama): exact 100% repeat RAM hit (eval=1),
            //     disk snapshot HIT + opt-in mobi_diagnostics JSON gating, skip_below_min_tokens,
            //     skip_disabled, corrupt-file invalidation, and overflow recording.
            {
                server_harness diag_srv;
                REQUIRE(diag_srv.start({
                    "llama-server", "-m", draft_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 9A server start failed");

                std::mutex log_mtx;
                std::vector<std::string> diag_logs;
                diag_srv.ctx.set_kv_diag_log_cb([&](const char * line) {
                    if (line && line[0] != '\0') {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        diag_logs.emplace_back(line);
                    }
                });
                diag_srv.ctx.configure_kv_snapshot_store(
                    diag_snap_dir,
                    /*enabled=*/true,
                    /*max_bytes=*/64ull * 1024ull * 1024ull,
                    /*max_entries=*/8u,
                    /*min_tokens=*/64u);

                // Cold long prompt (return_progress=false -> mobi_diagnostics omitted from OAICompat JSON)
                const auto r_cold = run_completion(
                    diag_srv.ctx, doc_prefix, 4, /*cache_prompt=*/true,
                    /*mark_input_mtmd=*/false, /*return_progress=*/false, TASK_RESPONSE_TYPE_OAI_CHAT);
                sync_server_idle(diag_srv.ctx);
                CHECK_MSG(!r_cold.oaicompat_json.contains("mobi_diagnostics"),
                          "Scenario 9A: standard OAICompat response must omit mobi_diagnostics without opt-in");
                CHECK_MSG(r_cold.mobi_diag.present, "Scenario 9A: cold diag present");
                CHECK_MSG(r_cold.mobi_diag.prompt_tokens_total == (int32_t) doc_prefix.size(),
                          "Scenario 9A: cold prompt_tokens_total");
                CHECK_MSG(r_cold.mobi_diag.cached_tokens == 0 && r_cold.mobi_diag.eval_tokens == (int32_t) doc_prefix.size(),
                          "Scenario 9A: cold cached=0 eval=96");
                CHECK_MSG(r_cold.mobi_diag.prefix_cache_source == "none", "Scenario 9A: cold prefix_cache_source=none");
                CHECK_MSG(r_cold.mobi_diag.kv_snap_restore_status == "skip_no_entries",
                          "Scenario 9A: empty store reports skip_no_entries (got " + r_cold.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_cold.mobi_diag.kv_snap_save_status == "saved",
                          "Scenario 9A: cold long prompt reports save_status=saved (got " + r_cold.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(r_cold.mobi_diag.kv_snap_enabled && r_cold.mobi_diag.kv_snap_propagated,
                          "Scenario 9A: snapshot store enabled and propagated");
                CHECK_MSG(r_cold.mobi_diag.kv_capacity_tokens == 512 && r_cold.mobi_diag.kv_used_tokens >= (int32_t) doc_prefix.size(),
                          "Scenario 9A: kv_used/kv_capacity populated");
                CHECK_MSG(r_cold.mobi_diag.ttft_ms > 0.0 && r_cold.mobi_diag.prefill_ms > 0.0,
                          "Scenario 9A: ttft_ms and prefill_ms positive");

                // Exact 100% repeated prompt in live RAM slot -> cached=95, eval=1, prefix_src=ram_slot!
                const auto r_repeat = run_completion(
                    diag_srv.ctx, doc_prefix, 4, /*cache_prompt=*/true,
                    /*mark_input_mtmd=*/false, /*return_progress=*/true, TASK_RESPONSE_TYPE_OAI_CHAT);
                sync_server_idle(diag_srv.ctx);
                CHECK_MSG(r_repeat.oaicompat_json.contains("mobi_diagnostics"),
                          "Scenario 9A: opt-in return_progress=true must emit mobi_diagnostics in OAICompat JSON");
                CHECK_MSG(r_repeat.mobi_diag.cached_tokens == (int32_t) doc_prefix.size() - 1,
                          "Scenario 9A: 100% repeat RAM hit must cache N-1 tokens");
                CHECK_MSG(r_repeat.mobi_diag.eval_tokens == 1,
                          "Scenario 9A: 100% repeat RAM hit must evaluate 1 logits token");
                CHECK_MSG(r_repeat.mobi_diag.prefix_cache_source == "ram_slot",
                          "Scenario 9A: 100% repeat prefix_cache_source=ram_slot");
                CHECK_MSG(r_repeat.mobi_diag.slot_kv_reused && !r_repeat.mobi_diag.slot_reset_forced,
                          "Scenario 9A: 100% repeat reused slot KV without reset");
                CHECK_MSG(r_repeat.mobi_diag.kv_snap_restore_status == "skip_ram_covered",
                          "Scenario 9A: RAM-covered repeat reports skip_ram_covered (got " + r_repeat.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_repeat.oaicompat_json.at("mobi_diagnostics").at("eval_tokens") == 1,
                          "Scenario 9A: serialized mobi_diagnostics.eval_tokens == 1");

                // Short prompt (< min_tokens=64) -> skip_below_min_tokens
                const auto r_short = run_completion(
                    diag_srv.ctx, other_turn, 2, /*cache_prompt=*/false,
                    /*mark_input_mtmd=*/false, /*return_progress=*/true, TASK_RESPONSE_TYPE_OAI_CHAT);
                sync_server_idle(diag_srv.ctx);
                CHECK_MSG(r_short.mobi_diag.kv_snap_restore_status == "skip_below_min_tokens",
                          "Scenario 9A: short prompt reports restore=skip_below_min_tokens");
                CHECK_MSG(r_short.mobi_diag.kv_snap_save_status == "skip_below_min_tokens",
                          "Scenario 9A: short prompt reports save=skip_below_min_tokens");
                CHECK_MSG(r_short.mobi_diag.slot_reset_forced && r_short.mobi_diag.slot_reset_reason == "cache_prompt_false",
                          "Scenario 9A: cache_prompt=false miss reports slot_reset_forced(cache_prompt_false)");

                // Reopened long prompt -> disk snapshot HIT + timings.prompt_restore_ms > 0
                const auto r_disk = run_completion(
                    diag_srv.ctx, doc_plus_q2, 4, /*cache_prompt=*/false,
                    /*mark_input_mtmd=*/false, /*return_progress=*/true, TASK_RESPONSE_TYPE_OAI_CHAT);
                sync_server_idle(diag_srv.ctx);
                CHECK_MSG(r_disk.mobi_diag.prefix_cache_source == "disk_snapshot",
                          "Scenario 9A: disk hit reports prefix_cache_source=disk_snapshot");
                CHECK_MSG(r_disk.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 9A: disk hit reports kv_snap_restore_status=hit");
                CHECK_MSG(r_disk.mobi_diag.kv_snap_restored_tokens == (int32_t) doc_prefix.size(),
                          "Scenario 9A: disk hit restored_tokens == 96");
                CHECK_MSG(r_disk.mobi_diag.snapshot_restore_ms > 0.0 && r_disk.prompt_restore_ms > 0.0,
                          "Scenario 9A: disk hit sets positive snapshot_restore_ms and timings.prompt_restore_ms");
                CHECK_MSG(r_disk.oaicompat_json.at("timings").contains("prompt_restore_ms"),
                          "Scenario 9A: serialized timings contains prompt_restore_ms on disk hit");
                CHECK_MSG(r_disk.mobi_diag.kv_snap_store_hits == 1u,
                          "Scenario 9A: cumulative store_hits == 1");
                const auto last_d = diag_srv.ctx.get_last_request_diagnostics();
                CHECK_MSG(last_d.present && last_d.kv_snap_restore_status == "hit" &&
                          last_d.cached_tokens == (int32_t) doc_prefix.size(),
                          "Scenario 9A: get_last_request_diagnostics() matches last turn");

                // Fault injection: corrupt the saved snap_*.bin file -> failed_invalidated + restore_corrupt_cleared!
                int corrupted_files = 0;
                for (const auto & item : std::filesystem::directory_iterator(diag_snap_dir)) {
                    const std::string fn = item.path().filename().string();
                    if (fn.rfind("snap_", 0) == 0 &&
                        fn.size() > 9u && fn.compare(fn.size() - 4u, 4u, ".bin") == 0 &&
                        !(fn.size() > 13u && fn.compare(fn.size() - 8u, 8u, ".dft.bin") == 0)) {
                        std::ofstream ofs(item.path(), std::ios::binary | std::ios::trunc);
                        const char junk[16] = "CORRUPT_KV_SNAP";
                        ofs.write(junk, sizeof(junk));
                        ++corrupted_files;
                    }
                }
                REQUIRE(corrupted_files == 1, "Scenario 9A: expected 1 snapshot .bin file to corrupt");

                const auto before_corrupt = diag_srv.ctx.get_kv_snapshot_stats();
                const auto r_corrupt = run_completion(
                    diag_srv.ctx, doc_plus_q2, 4, /*cache_prompt=*/false,
                    /*mark_input_mtmd=*/false, /*return_progress=*/true, TASK_RESPONSE_TYPE_OAI_CHAT);
                sync_server_idle(diag_srv.ctx);
                CHECK_MSG(r_corrupt.mobi_diag.kv_snap_restore_status == "failed_invalidated",
                          "Scenario 9A: corrupt snapshot reports failed_invalidated (got " + r_corrupt.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_corrupt.mobi_diag.kv_snap_invalidation == "restore_corrupt_cleared",
                          "Scenario 9A: corrupt snapshot reports invalidation=restore_corrupt_cleared (got " + r_corrupt.mobi_diag.kv_snap_invalidation + ")");
                CHECK_MSG(r_corrupt.mobi_diag.kv_snap_store_corrupt >= 1u,
                          "Scenario 9A: corrupt snapshot increments store_corrupt");
                CHECK_MSG(r_corrupt.mobi_diag.slot_reset_forced && r_corrupt.mobi_diag.slot_reset_reason == "restore_failed",
                          "Scenario 9A: corrupt snapshot records slot_reset_reason=restore_failed");
                const auto after_corrupt = diag_srv.ctx.get_kv_snapshot_stats();
                CHECK_MSG(r_corrupt.mobi_diag.kv_snap_restored_tokens == 0 &&
                          r_corrupt.mobi_diag.kv_snap_save_status == "saved" &&
                          r_corrupt.mobi_diag.kv_snap_saved_tokens == (int32_t) doc_plus_q2.size() &&
                          after_corrupt.corrupt_removed == before_corrupt.corrupt_removed + 1 &&
                          after_corrupt.hits == before_corrupt.hits &&
                          after_corrupt.saves == before_corrupt.saves + 1 && after_corrupt.entry_count == 1,
                          "An invalidated prefix must not suppress saving its replacement");
                CHECK_MSG(r_corrupt.tokens == r_disk.tokens,
                          "Scenario 9A: cold prefill fallback after corrupt snapshot stays bit-exact");

                // Disabled snapshot store -> skip_disabled
                diag_srv.ctx.set_kv_snapshot_enabled(false);
                const auto r_dis = run_completion(diag_srv.ctx, doc_prefix, 2, /*cache_prompt=*/false);
                sync_server_idle(diag_srv.ctx);
                CHECK_MSG(r_dis.mobi_diag.kv_snap_restore_status == "skip_disabled" &&
                          r_dis.mobi_diag.kv_snap_save_status == "skip_disabled" &&
                          !r_dis.mobi_diag.kv_snap_enabled,
                          "Scenario 9A: disabled snapshot reports skip_disabled");

                // B2 regression: evicted KV backing buffers (pos_min == -1 && is_evicted)
                // on a cached slot must report slot_reset_forced=true + kv_evicted_no_snapshot
                // (never misclassified as prefix_mismatch).
                {
                    llama_context * ctx_tgt = diag_srv.ctx.get_llama_context();
                    REQUIRE(ctx_tgt != nullptr, "Scenario 9A: get_llama_context non-null");
                    const size_t released = llama_memory_release_buffers(llama_get_memory(ctx_tgt));
                    CHECK_MSG(released > 0u && llama_memory_is_evicted(llama_get_memory(ctx_tgt)),
                              "Scenario 9A: llama_memory_release_buffers evicted KV buffers");
                    const auto r_evict = run_completion(diag_srv.ctx, doc_prefix, 2, /*cache_prompt=*/true);
                    sync_server_idle(diag_srv.ctx);
                    CHECK_MSG(r_evict.mobi_diag.cached_tokens == 0 &&
                              r_evict.mobi_diag.slot_reset_forced &&
                              r_evict.mobi_diag.slot_reset_reason == "kv_evicted_no_snapshot",
                              "Scenario 9A: evicted slot reset reports kv_evicted_no_snapshot (got forced=" +
                              std::to_string(r_evict.mobi_diag.slot_reset_forced) + " reason=" +
                              r_evict.mobi_diag.slot_reset_reason + ")");
                }

                // B1 regression: clear_last_request_diagnostics() clears Turn N-1 state so a
                // subsequent pre-slot failure never leaks prior turn counts; cancelling a
                // streaming task records the cancelled turn instead of Turn N-1.
                {
                    CHECK_MSG(diag_srv.ctx.get_last_request_diagnostics().present,
                              "Scenario 9A: last diag present before clear");
                    diag_srv.ctx.clear_last_request_diagnostics();
                    const auto cleared = diag_srv.ctx.get_last_request_diagnostics();
                    CHECK_MSG(!cleared.present && cleared.eval_tokens == 0 && cleared.cached_tokens == 0,
                              "Scenario 9A: clear_last_request_diagnostics() wipes Turn N-1 state");

                    auto rd = diag_srv.ctx.get_response_reader();
                    server_task cancel_task(SERVER_TASK_TYPE_COMPLETION);
                    cancel_task.id = rd.get_new_id();
                    cancel_task.id_slot = 0;
                    cancel_task.params.n_predict = 256;
                    cancel_task.params.cache_prompt = false;
                    cancel_task.params.stream = true;
                    cancel_task.params.sampling.ignore_eos = true;
                    cancel_task.params.sampling.temp = 0.0f;
                    cancel_task.tokens.insert(other_turn);
                    rd.post_task(std::move(cancel_task));
                    auto first_chunk = rd.next([]() { return false; });
                    REQUIRE(first_chunk != nullptr && !first_chunk->is_error(),
                            "Scenario 9A: streaming task produced initial token before cancel");
                    rd.stop();
                    sync_server_idle(diag_srv.ctx);
                    const auto cancel_diag = diag_srv.ctx.get_last_request_diagnostics();
                    CHECK_MSG(cancel_diag.present &&
                              cancel_diag.prompt_tokens_total == (int32_t) other_turn.size(),
                              "Scenario 9A: cancelled turn records its own prompt_tokens_total (got " +
                              std::to_string(cancel_diag.prompt_tokens_total) + ")");
                }

                // Context overflow (> 512 tokens) -> error response + exceed_context_error recorded
                {
                    auto rd = diag_srv.ctx.get_response_reader();
                    server_task ov_task(SERVER_TASK_TYPE_COMPLETION);
                    ov_task.id = rd.get_new_id();
                    ov_task.id_slot = 0;
                    ov_task.params.n_predict = 4;
                    ov_task.params.cache_prompt = false;
                    ov_task.params.stream = false;
                    ov_task.tokens.insert(make_prompt(600, 999));
                    rd.post_task(std::move(ov_task));
                    auto ov_res = rd.next([]() { return false; });
                    REQUIRE(ov_res != nullptr && ov_res->is_error(), "Scenario 9A: overflow prompt must error");
                    sync_server_idle(diag_srv.ctx);
                    const auto ov_diag = diag_srv.ctx.get_last_request_diagnostics();
                    CHECK_MSG(ov_diag.present && ov_diag.kv_overflow == "exceed_context_error",
                              "Scenario 9A: overflow recorded in get_last_request_diagnostics()");
                    CHECK_MSG(ov_diag.prompt_tokens_total == 600 && ov_diag.kv_capacity_tokens == 512,
                              "Scenario 9A: overflow prompt_tokens_total=600, kv_capacity_tokens=512");
                }

                // Verify kv_diag_log_cb captured SAVED, HIT restored, and RESTORE FAILED
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    bool saw_saved = false, saw_hit = false, saw_failed = false;
                    for (const auto & l : diag_logs) {
                        if (l.find("[kv-snapshot] SAVED ") != std::string::npos) saw_saved = true;
                        if (l.find("[kv-snapshot] HIT restored ") != std::string::npos) saw_hit = true;
                        if (l.find("[kv-snapshot] RESTORE FAILED ") != std::string::npos) saw_failed = true;
                    }
                    CHECK_MSG(saw_saved && saw_hit && saw_failed,
                              "Scenario 9A: kv_diag_log_cb received SAVED, HIT restored, and RESTORE FAILED lines");
                }

                diag_srv.stop();
            }

            // 9B: Qwen4 hybrid exact-length reopened prompt -> skip_strict_prefix
            {
                const std::string hybrid_diag_dir = (tmp.path / "kv_snapshots_diag_hybrid").string();
                server_harness hyb_srv;
                REQUIRE(hyb_srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 9B server start failed");
                hyb_srv.ctx.configure_kv_snapshot_store(
                    hybrid_diag_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                (void) run_completion(hyb_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                const auto r_exact = run_completion(hyb_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                CHECK_MSG(r_exact.mobi_diag.kv_snap_restore_status == "skip_strict_prefix",
                          "Scenario 9B: Qwen4 hybrid exact-length repeat reports skip_strict_prefix (got " +
                          r_exact.mobi_diag.kv_snap_restore_status + ")");
                hyb_srv.stop();
            }

            std::printf("[Scenario 9] PASS: per-request mobi_diagnostics, RAM hit eval=1, disk HIT/SKIP/CORRUPT, overflow & log callback\n");
        }

        // ── Scenario 10: DSpine2 (`draft-dspine`) + Paged Q8_0 Hadamard-rotated KV ─
        // Verifies:
        //   1. `SLOT_SAVE` with stateless `draft-dspine` does NOT write a bogus `.dft` file,
        //      and `SLOT_RESTORE` succeeds cleanly while resetting DSpine's per-sequence state.
        //   2. `kv_snapshot_store` HIT with 1-token suffix (after an unrelated conversation of
        //      equal/longer length polluted `seq_states[0]`) resets DSpine cleanly, activates
        //      `draft-dspine` (`n_drafted > 0`), and produces 100% bit-exact greedy continuation.
        //   3. Toggling `LLAMA_ATTN_ROT_DISABLE=1` against a store populated under `=0`
        //      rejects the rotated Q8_0 snapshot cleanly (0 hits, bit-exact cold prefill).
        {
            struct scoped_env_10 {
                std::string k;
                bool had = false;
                std::string prev;
                scoped_env_10(const char * key, const char * val) : k(key) {
                    if (const char * old = std::getenv(key)) { had = true; prev = old; }
                    if (val) setenv(key, val, 1); else unsetenv(key);
                }
                ~scoped_env_10() {
                    if (had) setenv(k.c_str(), prev.c_str(), 1); else unsetenv(k.c_str());
                }
            };

            // Build a small 4-layer Qwen4 Hybrid model with head_dim = 64 (triggers Hadamard Q8_0 rotation)
            // and a matching 2-layer stateless DSpine2 draft model (gdn_modes = {0, 0}).
            const std::string qwen4_rot_gguf = (tmp.path / "tiny-qwen4-rot64.gguf").string();
            const std::string dspine_gguf    = (tmp.path / "tiny-dspine-rot64.gguf").string();
            {
                gguf_context_ptr gguf(gguf_init_empty());
                llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());
                const uint32_t n_layer = 4, n_embd = 128, n_head = 2, n_head_kv = 2, n_hd = 64, n_ff = 64;
                ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
                ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(512));
                ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
                ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
                ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
                ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4));
                ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
                ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
                ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_hd);
                ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_hd);
                ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
                ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_hd);
                ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
                populate_vocab(gguf.get(), ms);
                ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(2));
                ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(4));
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(8));
                ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));
                ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
                ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
                ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
                ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));
                ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
                ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(16));
                ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4));
                ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(64));
                ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));
                llama_model_ptr m = init_cpu_model(gguf.get(), 9101);
                REQUIRE(m != nullptr, "Scenario 10: synthetic Qwen4 rot64 model init failed");
                llama_model_save_to_file(m.get(), qwen4_rot_gguf.c_str());
            }
            {
                constexpr int32_t n_layer = 2, H = 128, n_ff = 64, n_head = 2, n_head_kv = 2, n_hd = 64, B = 5;
                constexpr int32_t n_vocab = 128, n_sl = 64;
                gguf_context_ptr g(gguf_init_empty());
                llama_model_saver ms(LLM_ARCH_DSPINE, g.get());
                gguf_set_val_str(g.get(), "general.architecture", "dspine");
                gguf_set_val_str(g.get(), "general.name", "tiny-dspine-rot64");
                gguf_set_val_u32(g.get(), "dspine.context_length", 512);
                gguf_set_val_u32(g.get(), "dspine.embedding_length", H);
                gguf_set_val_u32(g.get(), "dspine.block_count", n_layer);
                gguf_set_val_u32(g.get(), "dspine.feed_forward_length", n_ff);
                gguf_set_val_u32(g.get(), "dspine.attention.head_count", n_head);
                gguf_set_val_u32(g.get(), "dspine.attention.head_count_kv", n_head_kv);
                gguf_set_val_u32(g.get(), "dspine.attention.key_length", n_hd);
                gguf_set_val_u32(g.get(), "dspine.attention.value_length", n_hd);
                gguf_set_val_u32(g.get(), "dspine.rope.dimension_count", n_hd);
                gguf_set_val_f32(g.get(), "dspine.rope.freq_base", 10000000.0f);
                gguf_set_val_f32(g.get(), "dspine.attention.layer_norm_rms_epsilon", 1e-5f);
                gguf_set_val_u32(g.get(), "dspine.block_size", B + 1);
                gguf_set_val_u32(g.get(), "dspine.conv_kernel_size", 2);
                gguf_set_val_u32(g.get(), "dspine.conv_group_size", 4);
                gguf_set_val_u32(g.get(), "dspine.bridge.hops", 0);
                gguf_set_val_u32(g.get(), "dspine.tail.steps", 0);
                gguf_set_val_u32(g.get(), "dspine.aux_fusion_rank", 16);
                gguf_set_val_u32(g.get(), "dspine.ctx_slot_rank", 16);
                gguf_set_val_u32(g.get(), "dspine.k_sel", 128);
                gguf_set_val_u32(g.get(), "dspine.w_loc", 64);
                const int32_t tgt_lids[5] = { 0, 1, 2, 0, 1 };
                const int32_t qsa_lids[2] = { 3, 3 };
                const int32_t gdn_lids[2] = { 1, 2 };
                const int32_t gdn_modes[2] = { 0, 0 };
                gguf_set_arr_data(g.get(), "dspine.target_layers", GGUF_TYPE_INT32, tgt_lids, 5);
                gguf_set_arr_data(g.get(), "dspine.qsa_target_layers", GGUF_TYPE_INT32, qsa_lids, 2);
                gguf_set_arr_data(g.get(), "dspine.gdn_target_layers", GGUF_TYPE_INT32, gdn_lids, 2);
                gguf_set_arr_data(g.get(), "dspine.gdn_modes", GGUF_TYPE_INT32, gdn_modes, 2);
                populate_vocab(g.get(), ms);

                ggml_init_params gip = { 32u * 1024u * 1024u, nullptr, /*no_alloc=*/ true };
                ggml_context * gctx = ggml_init(gip);
                REQUIRE(gctx != nullptr, "Scenario 10: ggml_init failed");
                std::vector<std::vector<uint8_t>> storage;
                std::mt19937 gen(9202);
                auto add_f32 = [&](const char * name, std::initializer_list<int64_t> dims, float val_or_std, bool constant) {
                    int64_t ne[4] = {1, 1, 1, 1};
                    int nd = 0;
                    for (int64_t d : dims) ne[nd++] = d;
                    ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, nd, ne);
                    ggml_set_name(t, name);
                    storage.emplace_back(ggml_nbytes(t));
                    float * p = reinterpret_cast<float *>(storage.back().data());
                    const int64_t n = ggml_nelements(t);
                    if (constant) {
                        std::fill(p, p + n, val_or_std);
                    } else {
                        std::normal_distribution<float> dis(0.0f, val_or_std);
                        for (int64_t i = 0; i < n; ++i) p[i] = dis(gen);
                    }
                    t->data = p;
                    gguf_add_tensor(g.get(), t);
                };
                auto add_i32 = [&](const char * name, const std::vector<int32_t> & vals) {
                    ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, (int64_t) vals.size());
                    ggml_set_name(t, name);
                    storage.emplace_back(ggml_nbytes(t));
                    std::memcpy(storage.back().data(), vals.data(), ggml_nbytes(t));
                    t->data = storage.back().data();
                    gguf_add_tensor(g.get(), t);
                };
                std::vector<int32_t> sl_ids(n_sl);
                for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = 3 + ((i * 2) % (n_vocab - 3));
                add_i32("dspine_shortlist.ids", sl_ids);
                add_f32("output.weight",               { H, n_sl },     0.08f, false);
                add_f32("aux_fusion_norm.weight",      { H, 5 },        1.0f,  true);
                add_f32("aux_fusion_down.weight",      { 5 * H, 16 },   0.04f, false);
                add_f32("aux_fusion_up.weight",        { 16, H },       0.04f, false);
                add_f32("mtp_slot0_enorm.weight",      { H },           1.0f,  true);
                add_f32("mtp_slot0_hnorm.weight",      { H },           1.0f,  true);
                add_f32("mtp_slot0_eh_proj.weight",    { 2 * H, H },    0.04f, false);
                add_f32("mtp_slot0_gate",              { H },           0.5f,  true);
                add_f32("slot_init_enorm.weight",      { H },           1.0f,  true);
                add_f32("slot_init_hnorm.weight",      { H },           1.0f,  true);
                add_f32("slot_init_down.weight",       { 2 * H, (B - 1) * 16 }, 0.04f, false);
                add_f32("slot_init_up.weight",         { 16, H, B - 1 },        0.04f, false);
                add_f32("slot_init_embed",             { H, B - 1 },    0.1f,  false);
                add_f32("fc.weight",                   { 6 * H, H },    0.04f, false);
                add_f32("enc.output_norm.weight",      { H },           1.0f,  true);
                add_f32("layer_fusion_weights",        { 6, n_layer },  0.2f,  false);
                add_f32("output_norm.weight",          { H },           1.0f,  true);
                const int64_t conv_proj = 2 * 2 * (H / 4);
                for (int i = 0; i < n_layer; ++i) {
                    const std::string p = "blk." + std::to_string(i) + ".";
                    add_f32((p + "attn_norm.weight").c_str(),       { H },               1.0f,  true);
                    add_f32((p + "ffn_norm.weight").c_str(),        { H },               1.0f,  true);
                    add_f32((p + "ctx_inject_proj.weight").c_str(), { H, H },            0.04f, false);
                    add_f32((p + "ctx_inject_gate").c_str(),        { H },               0.25f, true);
                    add_f32((p + "attn_conv_base").c_str(),         { H, 2, 2 },         0.2f,  false);
                    add_f32((p + "attn_conv_proj.weight").c_str(),  { H, conv_proj },    0.04f, false);
                    add_f32((p + "ffn_conv_base").c_str(),          { H, 2, 2 },         0.2f,  false);
                    add_f32((p + "ffn_conv_proj.weight").c_str(),   { H, conv_proj },    0.04f, false);
                    add_f32((p + "attn_q.weight").c_str(),          { H, n_head * n_hd * 2 }, 0.04f, false);
                    add_f32((p + "attn_k.weight").c_str(),          { H, n_head_kv * n_hd },  0.04f, false);
                    add_f32((p + "attn_v.weight").c_str(),          { H, n_head_kv * n_hd },  0.04f, false);
                    add_f32((p + "attn_output.weight").c_str(),     { n_head * n_hd, H },     0.04f, false);
                    add_f32((p + "attn_q_norm.weight").c_str(),     { n_hd },            1.0f,  true);
                    add_f32((p + "attn_k_norm.weight").c_str(),     { n_hd },            1.0f,  true);
                    add_f32((p + "attn_sinks.weight").c_str(),      { n_head },         -1.5f,  true);
                    add_f32((p + "qsa_q_scale").c_str(),            { n_hd, n_head },    1.0f,  true);
                    add_f32((p + "qsa_oadapt_down.weight").c_str(), { H, 256 },          0.04f, false);
                    add_f32((p + "qsa_oadapt_up.weight").c_str(),   { 256, H },          0.04f, false);
                    add_f32((p + "ffn_gate.weight").c_str(),        { H, n_ff },         0.04f, false);
                    add_f32((p + "ffn_up.weight").c_str(),          { H, n_ff },         0.04f, false);
                    add_f32((p + "ffn_down.weight").c_str(),        { n_ff, H },         0.04f, false);
                }
                REQUIRE(gguf_write_to_file(g.get(), dspine_gguf.c_str(), false), "Scenario 10: write dspine gguf failed");
                ggml_free(gctx);
            }

            const std::string dspine_snap_dir = (tmp.path / "kv_snapshots_dspine").string();
            const std::string slot_save_dir   = (tmp.path / "slot_saves_dspine").string();
            std::filesystem::create_directories(slot_save_dir);
            const std::vector<llama_token> suffix_1tok = { 42 }; // 1-token suffix tests stale gdn_bnd ring leakage!
            const auto doc_plus_1tok = concat_tokens(doc_prefix, suffix_1tok);
            llama_tokens ref_dspine_1tok;

            // 10A: Reference uninterrupted greedy continuation under LLAMA_ATTN_ROT_DISABLE=0 + paged Q8_0 KV + draft-dspine
            {
                scoped_env_10 env_rot("LLAMA_ATTN_ROT_DISABLE", "0");
                server_harness ref_srv;
                REQUIRE(ref_srv.start({
                    "llama-server", "-m", qwen4_rot_gguf,
                    "-c", "512", "--parallel", "1",
                    "-ctk", "q8_0", "-ctv", "q8_0", "--kv-paged",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 10A ref server start failed");
                int32_t rk = 0, rv = 0;
                llama_kv_attn_rot_dims(ref_srv.ctx.get_llama_context(), &rk, &rv);
                CHECK_MSG(rk == 64 && rv == 64, "Scenario 10A: Hadamard rotation active (64, 64)");
                ref_dspine_1tok = run_completion(ref_srv.ctx, doc_plus_1tok, 8, /*cache_prompt=*/false).tokens;
                ref_srv.stop();
            }

            // 10B: DSpine + paged Q8_0 + Hadamard rot=0:
            //  - SLOT_SAVE must NOT write a bogus `.dft` file
            //  - Pollute slot with unrelated doc2 (longer than doc_prefix) so DSpine seq_states[0] is dirty
            //  - SLOT_RESTORE + 1-token suffix -> bit-exact greedy + active drafting
            //  - kv_snapshot_store HIT + 1-token suffix -> bit-exact greedy + active drafting
            {
                scoped_env_10 env_rot("LLAMA_ATTN_ROT_DISABLE", "0");
                server_harness ds_srv;
                REQUIRE(ds_srv.start({
                    "llama-server", "-m", qwen4_rot_gguf,
                    "--spec-type", "draft-dspine",
                    "--spec-draft-model", dspine_gguf,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-ctk", "q8_0", "-ctv", "q8_0", "--kv-paged",
                    "--slot-save-path", slot_save_dir,
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 10B dspine server start failed");
                ds_srv.ctx.configure_kv_snapshot_store(dspine_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                // Cold prefill doc_prefix (saves into kv_snapshot_store too; n_predict=1 leaves exact doc_prefix in slot KV)
                (void) run_completion(ds_srv.ctx, doc_prefix, 1, /*cache_prompt=*/true);
                sync_server_idle(ds_srv.ctx);
                CHECK_MSG(ds_srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "Scenario 10B: DSpine cold prefill saved target snapshot cleanly");

                // The directory can disappear between configuring the slot and saving it.
                // Report the failed write to the caller and keep the live prefix retryable.
                {
                    auto rd = ds_srv.ctx.get_response_reader();
                    server_task st(SERVER_TASK_TYPE_SLOT_SAVE);
                    st.id = rd.get_new_id();
                    st.slot_action.id_slot = 0;
                    st.slot_action.filename = "failed.bin";
                    st.slot_action.filepath = (std::filesystem::path(slot_save_dir) / "missing" / "failed.bin").string();
                    rd.post_task(std::move(st));
                    auto res = rd.next([]() { return false; });
                    REQUIRE(res != nullptr, "Scenario 10B: no SLOT_SAVE result");
                    auto * err = dynamic_cast<server_task_result_error *>(res.get());
                    CHECK_MSG(err && err->err_type == ERROR_TYPE_SERVER,
                              "Scenario 10B: failed SLOT_SAVE must return a server error");
                }

                // Explicit SLOT_SAVE: must NOT write a bogus `.dft` sidecar for stateless DSpine!
                const std::string slot_file = (std::filesystem::path(slot_save_dir) / "dspine_prefix.bin").string();
                {
                    auto rd = ds_srv.ctx.get_response_reader();
                    server_task st(SERVER_TASK_TYPE_SLOT_SAVE);
                    st.id = rd.get_new_id();
                    st.slot_action.id_slot = 0;
                    st.slot_action.filename = "dspine_prefix.bin";
                    st.slot_action.filepath = slot_file;
                    rd.post_task(std::move(st));
                    auto res = rd.next([]() { return false; });
                    REQUIRE(res != nullptr && !res->is_error(), "Scenario 10B: SLOT_SAVE failed");
                }
                CHECK_MSG(std::filesystem::is_regular_file(slot_file),
                          "Scenario 10B: SLOT_SAVE created target snapshot file");
                CHECK_MSG(!std::filesystem::exists(slot_file + ".dft"),
                          "Scenario 10B: SLOT_SAVE must NOT create bogus .dft sidecar for stateless draft-dspine");

                // Pollute slot 0 & DSpine seq_states[0] with an unrelated longer document
                (void) run_completion(ds_srv.ctx, doc2_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(ds_srv.ctx);

                // Explicit SLOT_RESTORE + 1-token suffix -> bit-exact greedy + active DSpine drafting
                {
                    auto rd = ds_srv.ctx.get_response_reader();
                    server_task rt(SERVER_TASK_TYPE_SLOT_RESTORE);
                    rt.id = rd.get_new_id();
                    rt.slot_action.id_slot = 0;
                    rt.slot_action.filename = "dspine_prefix.bin";
                    rt.slot_action.filepath = slot_file;
                    rd.post_task(std::move(rt));
                    auto res = rd.next([]() { return false; });
                    REQUIRE(res != nullptr && !res->is_error(), "Scenario 10B: SLOT_RESTORE failed");
                }
                const auto r_slot_rest = run_completion(ds_srv.ctx, doc_plus_1tok, 8, /*cache_prompt=*/true);
                sync_server_idle(ds_srv.ctx);
                CHECK_MSG(r_slot_rest.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "Scenario 10B: SLOT_RESTORE skipped full doc_prefix");
                CHECK_MSG(r_slot_rest.n_drafted > 0,
                          "Scenario 10B: draft-dspine drafted after SLOT_RESTORE + 1-tok suffix");
                CHECK_MSG(r_slot_rest.tokens == ref_dspine_1tok,
                          "Scenario 10B: SLOT_RESTORE + draft-dspine 1-tok suffix matches reference bit-exact");

                // Pollute slot again, then trigger automatic kv_snapshot_store HIT with cache_prompt=false + 1-tok suffix
                (void) run_completion(ds_srv.ctx, doc2_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(ds_srv.ctx);
                const auto r_snap_hit = run_completion(ds_srv.ctx, doc_plus_1tok, 8, /*cache_prompt=*/false);
                sync_server_idle(ds_srv.ctx);
                CHECK_MSG(r_snap_hit.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 10B: kv_snapshot_store HIT for draft-dspine (got " + r_snap_hit.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_snap_hit.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                          "Scenario 10B: kv_snapshot_store HIT skipped full doc_prefix");
                CHECK_MSG(r_snap_hit.n_drafted > 0,
                          "Scenario 10B: draft-dspine drafted after kv_snapshot_store HIT + 1-tok suffix");
                CHECK_MSG(r_snap_hit.tokens == ref_dspine_1tok,
                          "Scenario 10B: kv_snapshot_store HIT + draft-dspine 1-tok suffix matches reference bit-exact");

                ds_srv.stop();
            }

            // 10C: Restart with LLAMA_ATTN_ROT_DISABLE=1 against the rotated snapshot store -> MUST MISS cleanly!
            {
                scoped_env_10 env_norot("LLAMA_ATTN_ROT_DISABLE", "1");
                server_harness norot_srv;
                REQUIRE(norot_srv.start({
                    "llama-server", "-m", qwen4_rot_gguf,
                    "--spec-type", "draft-dspine",
                    "--spec-draft-model", dspine_gguf,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-ctk", "q8_0", "-ctv", "q8_0", "--kv-paged",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 10C unrotated dspine server start failed");
                norot_srv.ctx.configure_kv_snapshot_store(dspine_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                const auto r_miss = run_completion(norot_srv.ctx, doc_plus_1tok, 8, /*cache_prompt=*/false);
                sync_server_idle(norot_srv.ctx);
                CHECK_MSG(norot_srv.ctx.get_kv_snapshot_stats().hits == 0u,
                          "Scenario 10C: LLAMA_ATTN_ROT_DISABLE=1 must NOT hit rotated Q8_0 snapshot");
                CHECK_MSG(r_miss.n_prompt_tokens_cache == 0,
                          "Scenario 10C: unrotated server must cold-prefill cleanly on rotation mismatch");
                norot_srv.stop();
            }

            // 10D: P0-1 ASan+UBSan regression: LLAMA_KV_PAGED=1 page growth across 256-cell boundary
            //      (250 -> 265 tokens, with k_sel=128 holding dspine_qsa_n_kv constant at bucket 249!)
            //      AND IDLE_EVICT buffer release/reallocate while draft-dspine reuses its graph cache.
            //      Before P0-1 fix, DSpine's cached graph dereferenced freed target KV buffers (UAF).
            {
                scoped_env_10 env_rot("LLAMA_ATTN_ROT_DISABLE", "0");
                const auto p_250 = make_prompt(250, 71);
                const auto p_250_ref_ext = concat_tokens(p_250, make_prompt(16, 72));
                llama_tokens ref_266_tokens;
                {
                    server_harness ref_pg;
                    REQUIRE(ref_pg.start({
                        "llama-server", "-m", qwen4_rot_gguf,
                        "-c", "512", "--parallel", "1",
                        "-ctk", "q8_0", "-ctv", "q8_0", "--kv-paged",
                        "-b", "128", "-ub", "128", "-fa", "on",
                        "--no-warmup", "-ngl", "0", "-t", "1",
                    }), "Scenario 10D ref server start failed");
                    ref_266_tokens = run_completion(ref_pg.ctx, p_250_ref_ext, 8, /*cache_prompt=*/false).tokens;
                    ref_pg.stop();
                }

                server_harness pg_srv;
                REQUIRE(pg_srv.start({
                    "llama-server", "-m", qwen4_rot_gguf,
                    "--spec-type", "draft-dspine",
                    "--spec-draft-model", dspine_gguf,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-ctk", "q8_0", "-ctv", "q8_0", "--kv-paged",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 10D paged dspine server start failed");

                // Step 1: 250 tokens fit inside page 1 (256 cells). Decode 4 tokens (250..253) so DSpine
                //         builds and caches its graph pointing at page-1 storage_groups[g].buf (k_sel=128).
                const auto r_pg1 = run_completion(pg_srv.ctx, p_250, 4, /*cache_prompt=*/true);
                sync_server_idle(pg_srv.ctx);
                CHECK_MSG(r_pg1.n_drafted > 0, "Scenario 10D: DSpine drafted within page 1 (250 cells)");

                // Step 2: Continue same conversation across the 256-cell boundary (250 -> 266 tokens -> page 2!).
                //         resize_storage() frees page-1 buffers while k_sel=128 keeps qsa_n_kv_cap constant!
                //         DSpine MUST rebuild its graph against page-2 buffers with zero UAF and bit-exact tokens.
                const auto r_pg2 = run_completion(pg_srv.ctx, p_250_ref_ext, 8, /*cache_prompt=*/true);
                sync_server_idle(pg_srv.ctx);
                CHECK_MSG(r_pg2.n_drafted > 0, "Scenario 10D: DSpine drafted cleanly across 256->512 page growth");
                CHECK_MSG(r_pg2.tokens == ref_266_tokens,
                          "Scenario 10D: DSpine across paged KV growth produced bit-exact greedy tokens");

                // Step 3: Trigger IDLE_EVICT buffer release & reallocation on target memory, then run
                //         two DSpine turns (with ON_DEVICE speculative checkpoint save/restore) to verify
                //         zero stale target-KV/GDN pointer reuse AND zero llama_io_write_device UAF.
                llama_context * tgt_ctx = pg_srv.ctx.get_llama_context();
                REQUIRE(tgt_ctx != nullptr, "Scenario 10D: get_llama_context non-null");
                const size_t freed = llama_memory_release_buffers(llama_get_memory(tgt_ctx));
                CHECK_MSG(freed > 0u && llama_memory_is_evicted(llama_get_memory(tgt_ctx)),
                          "Scenario 10D: target memory buffers evicted cleanly");
                const auto r_post_evict = run_completion(pg_srv.ctx, p_250_ref_ext, 8, /*cache_prompt=*/false);
                sync_server_idle(pg_srv.ctx);
                CHECK_MSG(r_post_evict.n_drafted > 0, "Scenario 10D: DSpine drafted cleanly after IDLE_EVICT reload");
                CHECK_MSG(r_post_evict.tokens == ref_266_tokens,
                          "Scenario 10D: DSpine after IDLE_EVICT reload produced bit-exact greedy tokens");
                const auto r_post_evict2 = run_completion(pg_srv.ctx, p_250_ref_ext, 8, /*cache_prompt=*/false);
                sync_server_idle(pg_srv.ctx);
                CHECK_MSG(r_post_evict2.tokens == ref_266_tokens,
                          "Scenario 10D: second DSpine turn after IDLE_EVICT reload stays bit-exact");

                pg_srv.stop();
            }

            std::printf("[Scenario 10] PASS: draft-dspine + paged Q8_0 Hadamard KV SLOT_SAVE/RESTORE & kv_snapshot_store parity + rotation mismatch guard + P0-1 paged-growth/evict ASan guard\n");
        }

        // ── Scenario 11: Adaptive resave delta (pure matrix, env override, saved_prefix, multi-slot, LRU) ─
        {
            struct scoped_env_11 {
                std::string k;
                bool had = false;
                std::string prev;
                scoped_env_11(const char * key, const char * val) : k(key) {
                    if (const char * old = std::getenv(key)) { had = true; prev = old; }
                    if (val) setenv(key, val, 1); else unsetenv(key);
                }
                ~scoped_env_11() {
                    if (had) setenv(k.c_str(), prev.c_str(), 1); else unsetenv(k.c_str());
                }
            };

            // 11.0: Deterministic pure-function matrix for effective_resave_delta & env parsing
            {
                // <= 16K tokens: strictly unchanged 2048 (zero short-context behavior change)
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(0u,     2048u, 0u) == 2048u, "0 tok -> 2048");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(1u,     2048u, 0u) == 2048u, "1 tok -> 2048");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(4096u,  2048u, 0u) == 2048u, "4K tok -> 2048");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(8192u,  2048u, 0u) == 2048u, "8K tok -> 2048");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(16383u, 2048u, 0u) == 2048u, "16K-1 -> 2048");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(16384u, 2048u, 0u) == 2048u, "16K -> 2048");

                // Smooth ramp above 16K: 32K -> 4K, 64K -> 8K, 128K -> 16K, 256K -> 32K, 1M -> 128K
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(16392u,  2048u, 0u) == 2049u,   "16K+8 -> 2049");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(32768u,  2048u, 0u) == 4096u,   "32K -> 4096");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(65536u,  2048u, 0u) == 8192u,   "64K -> 8192");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(131072u, 2048u, 0u) == 16384u,  "128K -> 16384");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(262144u, 2048u, 0u) == 32768u,  "256K -> 32768");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(1048576u,2048u, 0u) == 131072u, "1M -> 131072");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(
                              (std::numeric_limits<size_t>::max)(), 2048u, 0u) ==
                              ((std::numeric_limits<size_t>::max)() / 8u),
                          "SIZE_MAX must not overflow");

                // Explicit override takes precedence (allows pinning to legacy 2048 or custom delta)
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(131072u, 2048u, 2048u) == 2048u, "override 2048");
                CHECK_MSG(server_kv_snapshot_effective_resave_delta(4096u,   2048u, 32u)   == 32u,   "override 32");

                // Simulated multi-turn resave frequency reduction: 128K..256K & 256K..384K (+2048 tok/turn)
                auto count_resaves = [](size_t start_tok, size_t turns, size_t step_tok, size_t fixed_override) {
                    size_t last_saved = start_tok;
                    size_t resaves = 0;
                    for (size_t t = 1; t <= turns; ++t) {
                        const size_t cur = start_tok + t * step_tok;
                        const size_t delta = server_kv_snapshot_effective_resave_delta(cur, 2048u, fixed_override);
                        if (cur - last_saved >= delta) {
                            ++resaves;
                            last_saved = cur;
                        }
                    }
                    return resaves;
                };
                const size_t legacy_128k   = count_resaves(131072u, 64u, 2048u, 2048u);
                const size_t adaptive_128k = count_resaves(131072u, 64u, 2048u, 0u);
                const size_t legacy_256k   = count_resaves(262144u, 64u, 2048u, 2048u);
                const size_t adaptive_256k = count_resaves(262144u, 64u, 2048u, 0u);
                CHECK_MSG(legacy_128k == 64u && adaptive_128k > 0u && adaptive_128k * 8u <= legacy_128k,
                          "128K-256K multi-turn resaves must drop >= 8x (legacy=" +
                          std::to_string(legacy_128k) + ", adaptive=" + std::to_string(adaptive_128k) + ")");
                CHECK_MSG(legacy_256k == 64u && adaptive_256k > 0u && adaptive_256k * 16u <= legacy_256k,
                          "256K-384K multi-turn resaves must drop >= 16x (legacy=" +
                          std::to_string(legacy_256k) + ", adaptive=" + std::to_string(adaptive_256k) + ")");

                // Env parser boundary protection
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override(nullptr) == 0u, "nullptr -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("") == 0u, "empty -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("   \t ") == 0u, "spaces -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("0") == 0u, "0 -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("-1") == 0u, "-1 -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("-2048") == 0u, "-2048 -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("abc") == 0u, "alpha -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("1024ms") == 0u, "trailing suffix -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("2048 4096") == 0u, "two ints -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("-99999999999999999999999") == 0u, "underflow -> 0");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("99999999999999999999999") == 1048576u, "overflow clamps to 1M");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("2000000") == 1048576u, "above cap clamps to 1M");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override("1") == 1u, "1 -> 1");
                CHECK_MSG(server_kv_snapshot_parse_resave_delta_override(" 4096 ") == 4096u, "trimmed 4096 -> 4096");

                // Live resolve_resave_delta tracks process env dynamically (no static caching)
                {
                    scoped_env_11 env_unset("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", nullptr);
                    CHECK_MSG(server_kv_snapshot_resolve_resave_delta(131072u, 2048u) == 16384u, "unset env -> adaptive 16384");
                }
                {
                    scoped_env_11 env_pin("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", "2048");
                    CHECK_MSG(server_kv_snapshot_resolve_resave_delta(131072u, 2048u) == 2048u, "env=2048 -> 2048");
                }
                {
                    scoped_env_11 env_bad("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", "not_a_number");
                    CHECK_MSG(server_kv_snapshot_resolve_resave_delta(131072u, 2048u) == 16384u, "invalid env -> adaptive 16384");
                }
            }

            const std::string adapt_snap_dir = (tmp.path / "kv_snapshots_adaptive").string();
            const auto t1_96  = make_prompt(96, 1101);
            const auto t2_112 = concat_tokens(t1_96,  make_prompt(16, 1102));
            const auto t3_128 = concat_tokens(t2_112, make_prompt(16, 1103));
            const auto t4_152 = concat_tokens(t3_128, make_prompt(24, 1104));
            const auto reopen_128_q = concat_tokens(t3_128, make_prompt(12, 1105));
            const auto conv_b_112   = make_prompt(112, 1109);

            // Reference greedy continuation for reopen_128_q on draft_gguf
            llama_tokens ref_128_q;
            {
                server_harness ref_11;
                REQUIRE(ref_11.start({
                    "llama-server", "-m", draft_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 11 ref start failed");
                ref_128_q = run_completion(ref_11.ctx, reopen_128_q, 6, /*cache_prompt=*/false).tokens;
                ref_11.stop();
            }

            // 11A: Multi-turn with LLAMA_KV_SNAPSHOT_RESAVE_DELTA=32 + saved_prefix + multi-slot + LRU
            {
                scoped_env_11 env_delta("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", "32");
                server_harness srv11;
                REQUIRE(srv11.start({
                    "llama-server", "-m", draft_gguf,
                    "-c", "1024", "--parallel", "2",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 11A server start failed");
                srv11.ctx.configure_kv_snapshot_store(
                    adapt_snap_dir, true, 64ull * 1024ull * 1024ull, /*max_entries=*/3u, /*min_tokens=*/64u);

                // Turn 1: 96 tokens -> cold save
                const auto r1 = run_completion(srv11.ctx, t1_96, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(r1.mobi_diag.kv_snap_save_status == "saved",
                          "Scenario 11A Turn 1 must save (got " + r1.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == 1u, "Scenario 11A Turn 1 saves == 1");

                // Turn 2: +16 tok (112 < 96 + 32) -> skip_resave_delta
                const auto r2 = run_completion(srv11.ctx, t2_112, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(r2.mobi_diag.kv_snap_save_status == "skip_resave_delta",
                          "Scenario 11A Turn 2 (+16 < 32) must skip_resave_delta (got " + r2.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == 1u, "Scenario 11A Turn 2 saves still 1");

                // Turn 3: +32 tok (128 == 96 + 32) -> MUST resave!
                const auto r3 = run_completion(srv11.ctx, t3_128, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(r3.mobi_diag.kv_snap_save_status == "saved",
                          "Scenario 11A Turn 3 (+32 >= 32) must resave (got " + r3.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == 2u, "Scenario 11A Turn 3 saves == 2");

                // Turn 4: +24 tok (152 < 128 + 32) -> skip_resave_delta
                const auto r4 = run_completion(srv11.ctx, t4_152, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(r4.mobi_diag.kv_snap_save_status == "skip_resave_delta",
                          "Scenario 11A Turn 4 (+24 < 32) must skip_resave_delta (got " + r4.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == 2u, "Scenario 11A Turn 4 saves still 2");

                // Reopen on slot 1 with cache_prompt=false -> hits the 128-tok snapshot bit-exact!
                const auto r_reopen = run_completion(srv11.ctx, reopen_128_q, 6, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, 0, 1);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(r_reopen.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 11A reopen must HIT 128-tok snapshot");
                CHECK_MSG(r_reopen.n_prompt_tokens_cache == (int32_t) t3_128.size(),
                          "Scenario 11A reopen must skip full 128-tok prefix");
                CHECK_MSG(r_reopen.tokens == ref_128_q,
                          "Scenario 11A reopen must produce bit-exact greedy tokens");

                // Different conversation of length 112 on slot 1 -> NOT suppressed by Conv A's entries!
                const auto r_other = run_completion(srv11.ctx, conv_b_112, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, 0, 1);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(r_other.mobi_diag.kv_snap_save_status == "saved",
                          "Scenario 11A independent conversation must save cleanly (got " + r_other.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == 3u, "Scenario 11A Conv B saves == 3");

                // 11B: saved_prefix (n_before_user) + full prompt observe the exact same resave_delta=32
                srv11.ctx.clear_kv_snapshots();
                const auto pfx_96  = make_prompt(96, 1120);
                const auto pfx_112 = concat_tokens(pfx_96,  make_prompt(16, 1121));
                const auto pfx_120 = concat_tokens(pfx_112, make_prompt(8,  1122));
                const auto pfx_128 = concat_tokens(pfx_120, make_prompt(8,  1123));
                const auto pfx_144 = concat_tokens(pfx_128, make_prompt(16, 1124));

                const auto st_p0 = srv11.ctx.get_kv_snapshot_stats();
                // Turn P1: n_before_user=96, total=112 (+16 < 32) -> saved_prefix only, skips redundant full save
                const auto rp1 = run_completion(srv11.ctx, pfx_112, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, /*n_before_user=*/96, 0);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(rp1.mobi_diag.kv_snap_save_status == "saved_prefix",
                          "Scenario 11B Turn P1 must report saved_prefix (got " + rp1.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(rp1.mobi_diag.kv_snap_saved_tokens == 96, "Scenario 11B Turn P1 saved_tokens == 96");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == st_p0.saves + 1u,
                          "Scenario 11B Turn P1 must save prefix once without redundant full save");

                // Turn P2: n_before_user=112 (+16 < 32), total=120 (+24 < 32) -> skip both prefix & full
                const auto rp2 = run_completion(srv11.ctx, pfx_120, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, /*n_before_user=*/112, 0);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(rp2.mobi_diag.kv_snap_save_status == "skip_resave_delta",
                          "Scenario 11B Turn P2 must skip_resave_delta (got " + rp2.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == st_p0.saves + 1u,
                          "Scenario 11B Turn P2 must not rewrite prefix or full snapshot");

                // Turn P3: n_before_user=128 (+32 >= 32), total=144 (+16 < 32) -> saves new 128 prefix!
                const auto rp3 = run_completion(srv11.ctx, pfx_144, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, /*n_before_user=*/128, 0);
                sync_server_idle(srv11.ctx);
                CHECK_MSG(rp3.mobi_diag.kv_snap_save_status == "saved_prefix",
                          "Scenario 11B Turn P3 (+32 prefix) must report saved_prefix (got " + rp3.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(rp3.mobi_diag.kv_snap_saved_tokens == 128, "Scenario 11B Turn P3 saved_tokens == 128");
                CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().saves == st_p0.saves + 2u,
                          "Scenario 11B Turn P3 must save updated 128 prefix once");

                // 11C: Invalid env falls back safely to default 2048 (<=16K behavior unchanged)
                {
                    scoped_env_11 env_bad("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", "-42");
                    const auto pfx_180 = concat_tokens(pfx_144, make_prompt(36, 1125));
                    const auto rp_bad = run_completion(srv11.ctx, pfx_180, 2, /*cache_prompt=*/true, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                    sync_server_idle(srv11.ctx);
                    CHECK_MSG(rp_bad.mobi_diag.kv_snap_save_status == "skip_resave_delta",
                              "Scenario 11C invalid env must fall back to default 2048 and skip +52 delta (got " + rp_bad.mobi_diag.kv_snap_save_status + ")");
                }

                // 11D: LRU eviction compatibility — once earlier snapshot is evicted, re-running
                // a small extension of it MUST re-save cleanly (never fooled by stale state).
                {
                    srv11.ctx.clear_kv_snapshots();
                    const auto lru_a  = make_prompt(96, 1140);
                    const auto lru_a2 = concat_tokens(lru_a, make_prompt(16, 1141));
                    const auto lru_b  = make_prompt(96, 1142);
                    const auto lru_c  = make_prompt(96, 1143);
                    const auto lru_d  = make_prompt(96, 1144);
                    // max_entries=3: save A, B, C, D -> A is evicted by LRU
                    (void) run_completion(srv11.ctx, lru_a, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                    sync_server_idle(srv11.ctx);
                    (void) run_completion(srv11.ctx, lru_b, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                    sync_server_idle(srv11.ctx);
                    (void) run_completion(srv11.ctx, lru_c, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                    sync_server_idle(srv11.ctx);
                    (void) run_completion(srv11.ctx, lru_d, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                    sync_server_idle(srv11.ctx);
                    CHECK_MSG(srv11.ctx.get_kv_snapshot_stats().evictions >= 1u,
                              "Scenario 11D LRU eviction triggered at max_entries=3");

                    // Now lru_a2 (+16 < 32) arrives: since lru_a was evicted, it MUST save cleanly!
                    const auto r_lru_resave = run_completion(srv11.ctx, lru_a2, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, 0, 0);
                    sync_server_idle(srv11.ctx);
                    CHECK_MSG(r_lru_resave.mobi_diag.kv_snap_save_status == "saved",
                              "Scenario 11D evicted prefix must re-save cleanly despite small delta (got " + r_lru_resave.mobi_diag.kv_snap_save_status + ")");
                }

                srv11.stop();
            }

            std::printf("[Scenario 11] PASS: adaptive resave delta, env override/fallback, saved_prefix, multi-slot & LRU parity\n");
        }

        // ── Scenario 12: Zero-IO pre-budget fast reject (skip_over_budget) ───
        {
            // 12.0: Pure geometry lower-bound matrix across Qwen4-35B-A3B & 32L Transformer x quant types
            {
                constexpr uint64_t kBudget2560MiB = 2560ULL * 1024ULL * 1024ULL;
                // Qwen4-35B-A3B: 10 FA layers (n_head_kv=2, hd=256) + 10 QSA Indexer-K layers (hd=128)
                const uint64_t q4_256k_q8 = server_kv_snapshot_min_bytes_from_geometry(
                    262144u, 262144u, 10u, 2u, 256u, 256u, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 10u, 128u);
                const uint64_t q4_128k_q8 = server_kv_snapshot_min_bytes_from_geometry(
                    131072u, 131072u, 10u, 2u, 256u, 256u, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 10u, 128u);
                const uint64_t q4_128k_f16 = server_kv_snapshot_min_bytes_from_geometry(
                    131072u, 131072u, 10u, 2u, 256u, 256u, GGML_TYPE_F16, GGML_TYPE_F16, 10u, 128u);
                const uint64_t q4_256k_k8v4 = server_kv_snapshot_min_bytes_from_geometry(
                    262144u, 262144u, 10u, 2u, 256u, 256u, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 10u, 128u);
                const uint64_t q4_256k_q4 = server_kv_snapshot_min_bytes_from_geometry(
                    262144u, 262144u, 10u, 2u, 256u, 256u, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 10u, 128u);
                CHECK_MSG(q4_256k_q8  > kBudget2560MiB, "Qwen4 256K Q8_0 min bound must exceed 2560 MiB");
                CHECK_MSG(q4_128k_q8  < kBudget2560MiB, "Qwen4 128K Q8_0 min bound must fit 2560 MiB");
                CHECK_MSG(q4_128k_f16 > kBudget2560MiB, "Qwen4 128K F16 min bound must exceed 2560 MiB");
                CHECK_MSG(q4_256k_k8v4 < kBudget2560MiB, "Qwen4 256K K8V4 min bound must fit 2560 MiB (no false reject)");
                CHECK_MSG(q4_256k_q4  < q4_256k_k8v4 && q4_256k_k8v4 < q4_256k_q8, "quant ordering Q4_0 < K8V4 < Q8_0");

                // 32L Standard Transformer (n_head_kv=8, hd=128)
                const uint64_t tf_64k_q8 = server_kv_snapshot_min_bytes_from_geometry(
                    65536u, 65536u, 32u, 8u, 128u, 128u, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                const uint64_t tf_32k_q8 = server_kv_snapshot_min_bytes_from_geometry(
                    32768u, 32768u, 32u, 8u, 128u, 128u, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                CHECK_MSG(tf_64k_q8 > kBudget2560MiB && tf_32k_q8 < kBudget2560MiB,
                          "32L Transformer 64K Q8_0 exceeds 2560 MiB while 32K fits");

                // Edge cases: non-block-aligned ne (must not assert), invalid ggml_type, zero cells, overflow saturation
                const uint64_t unaligned_q8 = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 4u, 1u, 17u, 17u, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                CHECK_MSG(unaligned_q8 == 12ULL + 100ULL * sizeof(llama_token),
                          "non-block-aligned Q8_0 dim falls back cleanly to header+tokens");
                const uint64_t invalid_type = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 4u, 2u, 64u, 64u, GGML_TYPE_COUNT, GGML_TYPE_COUNT, 0u, 0u);
                CHECK_MSG(invalid_type == 12ULL + 100ULL * sizeof(llama_token),
                          "invalid ggml_type falls back cleanly to header+tokens");
                const uint64_t sat_max = server_kv_snapshot_min_bytes_from_geometry(
                    (std::numeric_limits<size_t>::max)() / 2u,
                    (std::numeric_limits<size_t>::max)() / 2u,
                    64u, 8u, 128u, 128u, GGML_TYPE_F16, GGML_TYPE_F16, 0u, 0u);
                CHECK_MSG(sat_max == (std::numeric_limits<uint64_t>::max)(),
                          "huge geometry saturates uint64_t without wraparound");

                // Large-dimension saturation & monotonicity (no 64-bit row-size wraparound or INT64_MAX cliff)
                const uint64_t f32_wrap = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 4u, 0x80000000u, 0x80000000u, 0x80000000u,
                    GGML_TYPE_F32, GGML_TYPE_F32, 0u, 0u);
                CHECK_MSG(f32_wrap == (std::numeric_limits<uint64_t>::max)(),
                          "F32 ne=2^62 must saturate to UINT64_MAX (got " + std::to_string(f32_wrap) + ")");

                const uint64_t q8_mono_small_1 = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 1u, 1u, 0x04000000u, 0x40000000u, 0u,
                    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                const uint64_t q8_mono_large_1 = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 1u, 1u, 0x40000000u, 0x40000000u, 0u,
                    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                CHECK_MSG(q8_mono_large_1 > q8_mono_small_1,
                          "Q8_0 large single-cell row must stay strictly monotonic (small=" +
                          std::to_string(q8_mono_small_1) + ", large=" + std::to_string(q8_mono_large_1) + ")");

                const uint64_t q8_mono_small_4 = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 4u, 0x04000000u, 0x40000000u, 0x40000000u,
                    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                const uint64_t q8_mono_large_4 = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 4u, 0x40000000u, 0x40000000u, 0x40000000u,
                    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                CHECK_MSG(q8_mono_small_4 == (std::numeric_limits<uint64_t>::max)() &&
                          q8_mono_large_4 == (std::numeric_limits<uint64_t>::max)(),
                          "Q8_0 multi-layer huge dims must saturate monotonically (small=" +
                          std::to_string(q8_mono_small_4) + ", large=" + std::to_string(q8_mono_large_4) + ")");

                const uint64_t f16_gt_i64max = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 4u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                    GGML_TYPE_F16, GGML_TYPE_F16, 0u, 0u);
                CHECK_MSG(f16_gt_i64max == (std::numeric_limits<uint64_t>::max)(),
                          "F16 ne>INT64_MAX must saturate to UINT64_MAX (got " + std::to_string(f16_gt_i64max) + ")");

                const uint64_t q8_gt_i64max = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 4u, 0xFFFFFFFFu, 0xFFFFFFE0u, 0xFFFFFFE0u,
                    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0u, 0u);
                CHECK_MSG(q8_gt_i64max == (std::numeric_limits<uint64_t>::max)(),
                          "Q8_0 aligned ne>INT64_MAX must saturate to UINT64_MAX (got " + std::to_string(q8_gt_i64max) + ")");

                const uint64_t idx_sat = server_kv_snapshot_min_bytes_from_geometry(
                    100u, 100u, 0u, 0u, 0u, 0u,
                    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 0xFFFFFFFFu, 0xFFFFFFE0u);
                CHECK_MSG(idx_sat == (std::numeric_limits<uint64_t>::max)(),
                          "huge indexer geometry must saturate to UINT64_MAX");

                // K-only geometry (head_dim_v == 0) must count K without double-counting V
                const uint64_t k_only_geom = server_kv_snapshot_min_bytes_from_geometry(
                    96u, 96u, 2u, 2u, 64u, 0u, GGML_TYPE_F16, GGML_TYPE_F16, 0u, 0u);
                const uint64_t kv_full_geom = server_kv_snapshot_min_bytes_from_geometry(
                    96u, 96u, 2u, 2u, 64u, 64u, GGML_TYPE_F16, GGML_TYPE_F16, 0u, 0u);
                CHECK_MSG(k_only_geom > 12ULL + 96ULL * sizeof(llama_token) && k_only_geom < kv_full_geom,
                          "K-only geometry (head_dim_v=0) stays strictly between header+tokens and full K+V");

                CHECK_MSG(server_kv_snapshot_estimate_context_min_bytes(
                              nullptr, 0, 100u, GGML_TYPE_F16, GGML_TYPE_F16, true) ==
                              12ULL + 100ULL * sizeof(llama_token),
                          "null ctx returns header+tokens lower bound safely");
            }

            const std::string budget_snap_dir = (tmp.path / "kv_snapshots_budget").string();
            const auto p_96  = make_prompt(96, 1201);
            const auto p_160 = concat_tokens(p_96, make_prompt(64, 1202));

            // 12A: Standard Transformer (F16) exact boundary & pre-budget fast-reject without touching disk
            {
                // Let both 96 -> 160 cases reach the budget gate and the exact store check.
                struct scoped_env_seam {
                    bool had = false;
                    std::string prev;
                    scoped_env_seam() {
                        if (const char * old = std::getenv("LLAMA_KV_SNAPSHOT_RESAVE_DELTA")) { had = true; prev = old; }
                        setenv("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", "32", 1);
                    }
                    ~scoped_env_seam() {
                        if (had) setenv("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", prev.c_str(), 1);
                        else unsetenv("LLAMA_KV_SNAPSHOT_RESAVE_DELTA");
                    }
                } env_seam;

                server_harness b_srv;
                REQUIRE(b_srv.start({
                    "llama-server", "-m", draft_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 12A server start failed");

                std::mutex log_mtx;
                std::vector<std::string> logs;
                b_srv.ctx.set_kv_diag_log_cb([&](const char * line) {
                    if (line && line[0] != '\0') {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        logs.emplace_back(line);
                    }
                });

                // Measure actual saved size + verify live lower bound <= actual saved size
                b_srv.ctx.configure_kv_snapshot_store(budget_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                const auto r_ok = run_completion(b_srv.ctx, p_96, 4, /*cache_prompt=*/false);
                sync_server_idle(b_srv.ctx);
                const uint64_t exact_96_bytes = b_srv.ctx.get_kv_snapshot_stats().total_bytes;
                const uint64_t min_est_96 = server_kv_snapshot_estimate_context_min_bytes(
                    b_srv.ctx.get_llama_context(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                REQUIRE(exact_96_bytes > 0u, "Scenario 12A exact 96-tok size must be > 0");
                CHECK_MSG(min_est_96 > 12ULL + p_96.size() * sizeof(llama_token) &&
                          min_est_96 <= exact_96_bytes,
                          "Scenario 12A live F16 min_est (" + std::to_string(min_est_96) +
                          ") must include KV payload and stay <= exact (" + std::to_string(exact_96_bytes) + ")");

                // Configure tight over-budget store at min_est_96 - 1 (tests tightest possible fast-reject!)
                const std::string tight_dir = (tmp.path / "kv_snapshots_tight").string();
                b_srv.ctx.configure_kv_snapshot_store(tight_dir, true, /*max_bytes=*/min_est_96 - 1ULL, 8u, 64u);
                const auto r_skip = run_completion(b_srv.ctx, p_96, 4, /*cache_prompt=*/false);
                sync_server_idle(b_srv.ctx);
                CHECK_MSG(r_skip.mobi_diag.kv_snap_save_status == "skip_over_budget",
                          "Scenario 12A over-budget prompt must report skip_over_budget (got " + r_skip.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(r_skip.mobi_diag.snapshot_save_ms == 0.0,
                          "Scenario 12A fast-rejected save must not spend time in save_session_snapshot");
                CHECK_MSG(r_skip.tokens == r_ok.tokens,
                          "Scenario 12A fast-rejected turn must produce bit-exact greedy tokens");
                CHECK_MSG(b_srv.ctx.get_kv_snapshot_stats().saves == 0u &&
                          b_srv.ctx.get_kv_snapshot_stats().entry_count == 0u,
                          "Scenario 12A fast-rejected store must record 0 saves and 0 entries");

                // Confirm zero snap_*.bin or *.tmp files were written to tight_dir
                int snap_or_tmp_files = 0;
                for (const auto & item : std::filesystem::directory_iterator(tight_dir)) {
                    const std::string fn = item.path().filename().string();
                    if (fn.rfind("snap_", 0) == 0 || (fn.size() >= 4u && fn.compare(fn.size() - 4u, 4u, ".tmp") == 0)) {
                        ++snap_or_tmp_files;
                    }
                }
                CHECK_MSG(snap_or_tmp_files == 0,
                          "Scenario 12A fast-reject must not create any snap_* or *.tmp files on disk");

                // Prefix over-budget fast-reject (try_save_kv_snapshot_prefix): n_before_user=96 also exceeds min_est_96 - 1
                const auto r_pfx_over = run_completion(
                    b_srv.ctx, p_160, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, /*n_before_user=*/96, 0);
                sync_server_idle(b_srv.ctx);
                CHECK_MSG(r_pfx_over.mobi_diag.kv_snap_save_status == "skip_over_budget",
                          "Scenario 12A over-budget prefix+full must report skip_over_budget");
                CHECK_MSG(b_srv.ctx.get_kv_snapshot_stats().saves == 0u,
                          "Scenario 12A over-budget prefix+full must record 0 saves");

                // Verify diagnostic log recorded SKIP over budget & SKIP prefix over budget (and NEVER SAVE FAILED)
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    bool saw_skip_budget = false;
                    bool saw_skip_prefix = false;
                    bool saw_save_failed = false;
                    for (const auto & l : logs) {
                        if (l.find("[kv-snapshot] SKIP over budget ") != std::string::npos) saw_skip_budget = true;
                        if (l.find("[kv-snapshot] SKIP prefix over budget ") != std::string::npos) saw_skip_prefix = true;
                        if (l.find("[kv-snapshot] SAVE FAILED ") != std::string::npos) saw_save_failed = true;
                    }
                    CHECK_MSG(saw_skip_budget && saw_skip_prefix && !saw_save_failed,
                              "Scenario 12A log callback must emit SKIP over budget + SKIP prefix over budget and never SAVE FAILED");
                }

                // Exact-budget boundary: save_session_snapshot checks state_seq_get_size + 12 + tok_bytes
                // (= exact_96_bytes + 8 due to state_seq_get_size's 8B io_magic+seq_id header).
                const uint64_t exact_96_budget = exact_96_bytes + 8ULL;
                const std::string exact_dir = (tmp.path / "kv_snapshots_exact").string();
                b_srv.ctx.configure_kv_snapshot_store(exact_dir, true, exact_96_budget, 8u, 64u);
                const auto r_exact = run_completion(b_srv.ctx, p_96, 4, /*cache_prompt=*/false);
                sync_server_idle(b_srv.ctx);
                CHECK_MSG(r_exact.mobi_diag.kv_snap_save_status == "saved",
                          "Scenario 12A exact-budget boundary must save cleanly without false reject (got " + r_exact.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(b_srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "Scenario 12A exact-budget entry_count == 1");

                // Run an independent 160-tok prompt against exact_96_budget:
                // - Existing 96-tok entry must remain intact (zero eviction!)
                // - 160-tok prompt must fast-reject with skip_over_budget!
                const auto p_other_160 = make_prompt(160, 1255);
                const auto r_160_skip = run_completion(b_srv.ctx, p_other_160, 4, /*cache_prompt=*/false);
                sync_server_idle(b_srv.ctx);
                CHECK_MSG(r_160_skip.mobi_diag.kv_snap_save_status == "skip_over_budget",
                          "Scenario 12A independent 160-tok prompt must fast-reject with skip_over_budget (got " + r_160_skip.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(b_srv.ctx.get_kv_snapshot_stats().entry_count == 1u &&
                          b_srv.ctx.get_kv_snapshot_stats().evictions == 0u,
                          "Scenario 12A over-budget fast-reject must preserve existing entries without evicting");

                // Clear exact_dir, run 160-tok prompt with n_before_user=96:
                // 96-tok prefix fits exact_96_budget -> saved_prefix; 160-tok full exceeds -> fast-reject preserves saved_prefix!
                b_srv.ctx.clear_kv_snapshots();
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    logs.clear();
                }
                const auto r_pfx_ok_full_over = run_completion(
                    b_srv.ctx, p_160, 4, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, /*n_before_user=*/96, 0);
                sync_server_idle(b_srv.ctx);
                CHECK_MSG(r_pfx_ok_full_over.mobi_diag.kv_snap_save_status == "saved_prefix",
                          "Scenario 12A saved_prefix must be preserved when full prompt exceeds budget (got " + r_pfx_ok_full_over.mobi_diag.kv_snap_save_status + ")");
                CHECK_MSG(r_pfx_ok_full_over.mobi_diag.kv_snap_saved_tokens == 96 &&
                          b_srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "Scenario 12A saved_prefix entry retained when full prompt fast-rejected");
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    CHECK_MSG(std::any_of(logs.begin(), logs.end(), [](const std::string & line) {
                        return line.find("[kv-snapshot] SKIP over budget 160 tokens") != std::string::npos;
                    }), "The full save reached the budget gate after saving its prefix");
                }

                // Narrow-seam transaction test: budget sits strictly in [min_est_160, exact_160_bytes + 8),
                // so 96-tok prefix saves cleanly while 160-tok full enters save_session_snapshot() and fails
                // on exact size check; diagnostic status must keep "saved_prefix" (not overwrite with "failed").
                {
                    const std::string seam_probe_dir = (tmp.path / "kv_snapshots_seam_probe").string();
                    b_srv.ctx.configure_kv_snapshot_store(seam_probe_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                    (void) run_completion(b_srv.ctx, p_160, 2, /*cache_prompt=*/false);
                    sync_server_idle(b_srv.ctx);
                    const uint64_t exact_160_bytes = b_srv.ctx.get_kv_snapshot_stats().total_bytes;
                    const uint64_t min_est_160 = server_kv_snapshot_estimate_context_min_bytes(
                        b_srv.ctx.get_llama_context(), 0, p_160.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                    REQUIRE(exact_96_budget < min_est_160 && min_est_160 + 4ULL < exact_160_bytes + 8ULL,
                            "Scenario 12A narrow seam bounds valid for 96->160");

                    const std::string seam_dir = (tmp.path / "kv_snapshots_seam").string();
                    b_srv.ctx.configure_kv_snapshot_store(seam_dir, true, min_est_160 + 4ULL, 8u, 64u);
                    const auto r_seam = run_completion(
                        b_srv.ctx, p_160, 2, /*cache_prompt=*/false, false, false, TASK_RESPONSE_TYPE_NONE, /*n_before_user=*/96, 0);
                    sync_server_idle(b_srv.ctx);
                    CHECK_MSG(r_seam.mobi_diag.kv_snap_save_status == "saved_prefix",
                              "Scenario 12A narrow-seam full-save failure must preserve saved_prefix (got " + r_seam.mobi_diag.kv_snap_save_status + ")");
                    CHECK_MSG(r_seam.mobi_diag.kv_snap_saved_tokens == 96 &&
                              b_srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                              "Scenario 12A narrow-seam keeps 96-tok saved_prefix intact on disk");
                }

                // Zero max_bytes / zero max_entries fast-reject cleanly
                b_srv.ctx.configure_kv_snapshot_store(tight_dir, true, /*max_bytes=*/0u, 8u, 64u);
                const auto r_zero_b = run_completion(b_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                sync_server_idle(b_srv.ctx);
                CHECK_MSG(r_zero_b.mobi_diag.kv_snap_save_status == "skip_over_budget",
                          "Scenario 12A max_bytes=0 must fast-reject with skip_over_budget");

                b_srv.ctx.configure_kv_snapshot_store(tight_dir, true, 64ull * 1024ull * 1024ull, /*max_entries=*/0u, 64u);
                const auto r_zero_e = run_completion(b_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                sync_server_idle(b_srv.ctx);
                CHECK_MSG(r_zero_e.mobi_diag.kv_snap_save_status == "skip_over_budget",
                          "Scenario 12A max_entries=0 must fast-reject with skip_over_budget");

                b_srv.stop();
            }

            // 12B: Heterogeneous quant config (Q8_0 K + Q4_0 V) on Standard Transformer (head_dim=64)
            const std::string llama64_gguf = (tmp.path / "tiny-llama-hd64.gguf").string();
            {
                {
                    gguf_context_ptr g(gguf_init_empty());
                    llama_model_saver ms(LLM_ARCH_LLAMA, g.get());
                    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
                    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              uint32_t(512));
                    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            uint32_t(128));
                    ms.add_kv(LLM_KV_BLOCK_COUNT,                 uint32_t(2));
                    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         uint32_t(128));
                    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        uint32_t(2));
                    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     uint32_t(2));
                    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
                    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
                    populate_vocab(g.get(), ms);
                    llama_model_ptr m = init_cpu_model(g.get(), 1208);
                    REQUIRE(m != nullptr, "Scenario 12B synthetic Llama hd64 init failed");
                    llama_model_save_to_file(m.get(), llama64_gguf.c_str());
                }

                const std::string q8q4_dir = (tmp.path / "kv_snapshots_q8q4").string();
                server_harness q_srv;
                REQUIRE(q_srv.start({
                    "llama-server", "-m", llama64_gguf,
                    "-c", "512", "--parallel", "1",
                    "-ctk", "q8_0", "-ctv", "q4_0",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 12B Q8_0/Q4_0 server start failed");

                q_srv.ctx.configure_kv_snapshot_store(q8q4_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                (void) run_completion(q_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                sync_server_idle(q_srv.ctx);
                const uint64_t exact_q8q4 = q_srv.ctx.get_kv_snapshot_stats().total_bytes;
                const uint64_t min_q8q4 = server_kv_snapshot_estimate_context_min_bytes(
                    q_srv.ctx.get_llama_context(), 0, p_96.size(), GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, true);
                CHECK_MSG(min_q8q4 > 12ULL + p_96.size() * sizeof(llama_token) && min_q8q4 <= exact_q8q4,
                          "Scenario 12B Q8_0/Q4_0 min_est (" + std::to_string(min_q8q4) +
                          ") <= exact (" + std::to_string(exact_q8q4) + ")");

                const std::string q8q4_tight = (tmp.path / "kv_snapshots_q8q4_tight").string();
                q_srv.ctx.configure_kv_snapshot_store(q8q4_tight, true, min_q8q4 - 1ULL, 8u, 64u);
                const auto r_q_skip = run_completion(q_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                sync_server_idle(q_srv.ctx);
                CHECK_MSG(r_q_skip.mobi_diag.kv_snap_save_status == "skip_over_budget",
                          "Scenario 12B Q8_0/Q4_0 min_est-1 must fast-reject (got " + r_q_skip.mobi_diag.kv_snap_save_status + ")");

                q_srv.ctx.configure_kv_snapshot_store(q8q4_tight, true, exact_q8q4 + 8ULL, 8u, 64u);
                const auto r_q_ok = run_completion(q_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                sync_server_idle(q_srv.ctx);
                CHECK_MSG(r_q_ok.mobi_diag.kv_snap_save_status == "saved",
                          "Scenario 12B Q8_0/Q4_0 exact budget must save cleanly (got " + r_q_ok.mobi_diag.kv_snap_save_status + ")");
                q_srv.stop();
            }

            // 12C: Qwen4 Hybrid (Full-Attn + GDN + QSA Indexer-K, head_dim=64) with scalar full_attention_interval=4
            //      AND fallback Qwen4 Hybrid without scalar full_attention_interval (zero false reject)
            {
                const std::string qwen4_interval_gguf = (tmp.path / "tiny-qwen4-interval.gguf").string();
                {
                    gguf_context_ptr gguf(gguf_init_empty());
                    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());
                    const uint32_t n_layer = 4, n_embd = 128, n_head = 2, n_head_kv = 2, n_hd = 64, n_ff = 64;
                    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
                    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(512));
                    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
                    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
                    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
                    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4));
                    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
                    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
                    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_hd);
                    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_hd);
                    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
                    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_hd);
                    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
                    populate_vocab(gguf.get(), ms);
                    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(2));
                    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(4));
                    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
                    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
                    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(8));
                    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));
                    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
                    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
                    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
                    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));
                    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
                    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(16));
                    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4));
                    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(64));
                    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));
                    llama_model_ptr m = init_cpu_model(gguf.get(), 1209);
                    REQUIRE(m != nullptr, "Scenario 12C synthetic Qwen4 hd64 init failed");
                    llama_model_saver out_saver(m.get());
                    out_saver.add_kv_from_model();
                    out_saver.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(4));
                    out_saver.add_tensors_from_model();
                    out_saver.save(qwen4_interval_gguf);
                }

                // Qwen4 Hybrid with full_attention_interval=4 + Q8_0 KV + QSA Indexer-K
                {
                    server_harness q4_srv;
                    REQUIRE(q4_srv.start({
                        "llama-server", "-m", qwen4_interval_gguf,
                        "-c", "512", "--parallel", "1",
                        "-ctk", "q8_0", "-ctv", "q8_0", "--kv-paged",
                        "-b", "128", "-ub", "128", "-fa", "on",
                        "--no-warmup", "-ngl", "0", "-t", "1",
                    }), "Scenario 12C Qwen4 interval server start failed");

                    const std::string q4_dir = (tmp.path / "kv_snapshots_q4_int").string();
                    q4_srv.ctx.configure_kv_snapshot_store(q4_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                    (void) run_completion(q4_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(q4_srv.ctx);
                    const uint64_t exact_q4 = q4_srv.ctx.get_kv_snapshot_stats().total_bytes;
                    const uint64_t min_q4 = server_kv_snapshot_estimate_context_min_bytes(
                        q4_srv.ctx.get_llama_context(), 0, p_96.size(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true);
                    CHECK_MSG(min_q4 > 12ULL + p_96.size() * sizeof(llama_token) && min_q4 <= exact_q4,
                              "Scenario 12C Qwen4 hybrid min_est (" + std::to_string(min_q4) +
                              ") must cover FA+Idx KV and stay <= exact (" + std::to_string(exact_q4) + ")");

                    const std::string q4_tight = (tmp.path / "kv_snapshots_q4_tight").string();
                    q4_srv.ctx.configure_kv_snapshot_store(q4_tight, true, min_q4 - 1ULL, 8u, 64u);
                    const auto r_q4_skip = run_completion(q4_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(q4_srv.ctx);
                    CHECK_MSG(r_q4_skip.mobi_diag.kv_snap_save_status == "skip_over_budget",
                              "Scenario 12C Qwen4 hybrid over-budget must fast-reject (got " + r_q4_skip.mobi_diag.kv_snap_save_status + ")");
                    CHECK_MSG(r_q4_skip.mobi_diag.snapshot_save_ms == 0.0,
                              "Scenario 12C Qwen4 hybrid fast-reject must not invoke save_session_snapshot");

                    q4_srv.ctx.configure_kv_snapshot_store(q4_tight, true, exact_q4 + 8ULL, 8u, 64u);
                    const auto r_q4_ok = run_completion(q4_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(q4_srv.ctx);
                    CHECK_MSG(r_q4_ok.mobi_diag.kv_snap_save_status == "saved",
                              "Scenario 12C Qwen4 hybrid exact budget must save cleanly (got " + r_q4_ok.mobi_diag.kv_snap_save_status + ")");
                    q4_srv.stop();
                }

                // Qwen4 Hybrid with explicit attention.recurrent_layers overriding full_attention_interval:
                // 8 layers with full_attention_interval=4 AND recurrent_layers=[1,1,1,1,1,1,1,0] (only 1 FA layer).
                // Estimator must honor recurrent_layers (1 FA + 1 Idx) instead of 8/4 = 2 FA layers, so
                // min_est <= exact_bytes and exact budget saves cleanly without false reject!
                {
                    const std::string qwen4_override_gguf = (tmp.path / "tiny-qwen4-recr-override.gguf").string();
                    {
                        gguf_context_ptr gguf(gguf_init_empty());
                        llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());
                        const uint32_t n_layer = 8, n_embd = 128, n_head = 2, n_head_kv = 2, n_hd = 64, n_ff = 64;
                        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
                        ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(512));
                        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
                        ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
                        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
                        ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4));
                        ms.add_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS,   std::vector<uint32_t>({1, 1, 1, 1, 1, 1, 1, 0}));
                        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
                        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
                        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_hd);
                        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_hd);
                        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
                        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_hd);
                        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
                        populate_vocab(gguf.get(), ms);
                        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(2));
                        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(4));
                        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
                        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
                        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(8));
                        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 0, 0, 0, 0, 4}));
                        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
                        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
                        ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
                        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));
                        ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
                        ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(16));
                        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4));
                        ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(64));
                        ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));
                        llama_model_ptr m = init_cpu_model(gguf.get(), 1219, 0.04f);
                        REQUIRE(m != nullptr, "Scenario 12C synthetic 8L Qwen4 recurrent_layers override init failed");
                        llama_model_saver out_saver(m.get());
                        out_saver.add_kv_from_model();
                        out_saver.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(4));
                        out_saver.add_tensors_from_model();
                        out_saver.save(qwen4_override_gguf);
                    }

                    server_harness ov_srv;
                    REQUIRE(ov_srv.start({
                        "llama-server", "-m", qwen4_override_gguf,
                        "-c", "512", "--parallel", "1",
                        "-ctk", "q8_0", "-ctv", "q8_0", "--kv-paged",
                        "-b", "128", "-ub", "128", "-fa", "on",
                        "--no-warmup", "-ngl", "0", "-t", "1",
                    }), "Scenario 12C 8L Qwen4 override server start failed");

                    const auto p_320 = make_prompt(320, 1291);
                    const std::string ov_dir = (tmp.path / "kv_snapshots_q4_ov").string();
                    ov_srv.ctx.configure_kv_snapshot_store(ov_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                    (void) run_completion(ov_srv.ctx, p_320, 2, /*cache_prompt=*/false);
                    sync_server_idle(ov_srv.ctx);
                    const uint64_t exact_ov = ov_srv.ctx.get_kv_snapshot_stats().total_bytes;
                    const uint64_t min_ov = server_kv_snapshot_estimate_context_min_bytes(
                        ov_srv.ctx.get_llama_context(), 0, p_320.size(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true);
                    const uint64_t base_320 = 12ULL + p_320.size() * sizeof(llama_token);
                    CHECK_MSG(min_ov > base_320 && min_ov <= exact_ov,
                              "Scenario 12C 8L Qwen4 recurrent_layers override min_est (" + std::to_string(min_ov) +
                              ") must cover 1 FA+Idx layer and stay <= exact (" + std::to_string(exact_ov) + ")");

                    const std::string ov_exact_dir = (tmp.path / "kv_snapshots_q4_ov_exact").string();
                    ov_srv.ctx.configure_kv_snapshot_store(ov_exact_dir, true, exact_ov + 8ULL, 8u, 64u);
                    const auto r_ov_ok = run_completion(ov_srv.ctx, p_320, 2, /*cache_prompt=*/false);
                    sync_server_idle(ov_srv.ctx);
                    CHECK_MSG(r_ov_ok.mobi_diag.kv_snap_save_status == "saved",
                              "Scenario 12C 8L Qwen4 recurrent_layers override must save at exact budget (got " + r_ov_ok.mobi_diag.kv_snap_save_status + ")");

                    const std::string ov_tight_dir = (tmp.path / "kv_snapshots_q4_ov_tight").string();
                    ov_srv.ctx.configure_kv_snapshot_store(ov_tight_dir, true, min_ov - 1ULL, 8u, 64u);
                    const auto r_ov_skip = run_completion(ov_srv.ctx, p_320, 2, /*cache_prompt=*/false);
                    sync_server_idle(ov_srv.ctx);
                    CHECK_MSG(r_ov_skip.mobi_diag.kv_snap_save_status == "skip_over_budget" &&
                              r_ov_skip.mobi_diag.snapshot_save_ms == 0.0,
                              "Scenario 12C 8L Qwen4 override must still fast-reject at min_est-1 (got " + r_ov_skip.mobi_diag.kv_snap_save_status + ")");
                    ov_srv.stop();

                    // With the worker joined, remove interior rows from both the attention
                    // and indexer caches. The recurrent tail still reports the same end.
                    auto * ov_ctx = ov_srv.ctx.get_llama_context();
                    const auto ov_mem = llama_get_memory(ov_ctx);
                    const auto ov_last = llama_memory_seq_pos_max(ov_mem, 0);
                    REQUIRE(llama_memory_seq_rm(ov_mem, 0, 16, 304), "remove hybrid KV rows");
                    CHECK(llama_memory_seq_pos_max(ov_mem, 0) == ov_last);
                    const uint64_t sparse_ov = server_kv_snapshot_estimate_context_min_bytes(
                        ov_ctx, 0, p_320.size(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true);
                    CHECK_MSG(sparse_ov > base_320 && sparse_ov < min_ov &&
                              sparse_ov <= base_320 + llama_state_seq_get_size(ov_ctx, 0),
                              "Sparse paged hybrid budget excludes removed attention and indexer rows");
                }

                // Qwen4 Hybrid saved via llama_model_save_to_file (no scalar full_attention_interval,
                // recurrent_layers array only): engine hparams still resolve exact 1 FA + 1 Idx lower bound!
                {
                    server_harness fb_srv;
                    REQUIRE(fb_srv.start({
                        "llama-server", "-m", qwen4_gguf,
                        "-c", "512", "--parallel", "1",
                        "-b", "128", "-ub", "128", "-fa", "on",
                        "--no-warmup", "-ngl", "0", "-t", "1",
                    }), "Scenario 12C array-only hybrid server start failed");

                    const std::string fb_dir = (tmp.path / "kv_snapshots_fb").string();
                    fb_srv.ctx.configure_kv_snapshot_store(fb_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                    (void) run_completion(fb_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(fb_srv.ctx);
                    const uint64_t exact_fb = fb_srv.ctx.get_kv_snapshot_stats().total_bytes;
                    const uint64_t min_fb = server_kv_snapshot_estimate_context_min_bytes(
                        fb_srv.ctx.get_llama_context(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                    CHECK_MSG(min_fb > 12ULL + p_96.size() * sizeof(llama_token) && min_fb <= exact_fb,
                              "Scenario 12C array-only hybrid resolves exact FA+Idx lower bound (" +
                              std::to_string(min_fb) + " <= " + std::to_string(exact_fb) + ")");

                    const std::string fb_tight = (tmp.path / "kv_snapshots_fb_tight").string();
                    fb_srv.ctx.configure_kv_snapshot_store(fb_tight, true, min_fb - 1ULL, 8u, 64u);
                    const auto r_fb_skip = run_completion(fb_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(fb_srv.ctx);
                    CHECK_MSG(r_fb_skip.mobi_diag.kv_snap_save_status == "skip_over_budget",
                              "Scenario 12C array-only hybrid fast-rejects below min_est");

                    fb_srv.ctx.configure_kv_snapshot_store(fb_tight, true, exact_fb + 8ULL, 8u, 64u);
                    const auto r_fb_ok = run_completion(fb_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(fb_srv.ctx);
                    CHECK_MSG(r_fb_ok.mobi_diag.kv_snap_save_status == "saved",
                              "Scenario 12C array-only hybrid saves cleanly at exact budget (got " + r_fb_ok.mobi_diag.kv_snap_save_status + ")");
                    fb_srv.stop();
                }

                // 12D: Target + Draft combined budget pre-check (when target fits alone, but target+draft exceeds)
                {
                    server_harness td_srv;
                    REQUIRE(td_srv.start({
                        "llama-server", "-m", draft_gguf,
                        "--spec-draft-model", draft_gguf,
                        "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                        "-c", "512", "--parallel", "1",
                        "-b", "128", "-ub", "128", "-fa", "on",
                        "--no-warmup", "-ngl", "0", "-t", "1",
                    }), "Scenario 12D target+draft server start failed");

                    const std::string td_dir = (tmp.path / "kv_snapshots_td").string();
                    td_srv.ctx.configure_kv_snapshot_store(td_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                    (void) run_completion(td_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(td_srv.ctx);
                    const uint64_t tgt_min = server_kv_snapshot_estimate_context_min_bytes(
                        td_srv.ctx.get_llama_context(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                    const uint64_t dft_min = server_kv_snapshot_estimate_context_min_bytes(
                        td_srv.ctx.get_draft_context(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                    REQUIRE(tgt_min > 0u && dft_min > 0u, "Scenario 12D target and draft min_est positive");

                    // Set budget strictly between tgt_min and tgt_min + dft_min: target alone fits, pair exceeds!
                    const std::string td_tight = (tmp.path / "kv_snapshots_td_tight").string();
                    td_srv.ctx.configure_kv_snapshot_store(td_tight, true, tgt_min + dft_min / 2ULL, 8u, 64u);
                    const auto r_td_skip = run_completion(td_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                    sync_server_idle(td_srv.ctx);
                    CHECK_MSG(r_td_skip.mobi_diag.kv_snap_save_status == "skip_over_budget",
                              "Scenario 12D target+draft combined budget must fast-reject (got " + r_td_skip.mobi_diag.kv_snap_save_status + ")");
                    CHECK_MSG(td_srv.ctx.get_kv_snapshot_stats().saves == 0u,
                              "Scenario 12D combined budget fast-reject records 0 saves");
                    td_srv.stop();
                }

                // 12E: Conservative fallback for SWA + attention-sink gaps, K-only value_length==0,
                //      key_length==0, and evicted KV buffers (zero false reject invariants)
                {
                    const uint64_t base_96 = 12ULL + p_96.size() * sizeof(llama_token);

                    // 12E-1: Real Gemma2 all-SWA + attention-sink (n_swa=64, n_swa_sink=4)
                    const std::string gemma2_sink_gguf = (tmp.path / "tiny-gemma2-swa-sink.gguf").string();
                    {
                        gguf_context_ptr g(gguf_init_empty());
                        llama_model_saver ms(LLM_ARCH_GEMMA2, g.get());
                        ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,            llm_arch_name(LLM_ARCH_GEMMA2));
                        ms.add_kv(LLM_KV_CONTEXT_LENGTH,                  uint32_t(512));
                        ms.add_kv(LLM_KV_EMBEDDING_LENGTH,                uint32_t(64));
                        ms.add_kv(LLM_KV_BLOCK_COUNT,                     uint32_t(2));
                        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,             uint32_t(64));
                        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,            uint32_t(2));
                        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,         uint32_t(2));
                        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,            uint32_t(32));
                        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,          uint32_t(32));
                        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,     1e-5f);
                        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,        uint32_t(64));
                        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_SINK,   uint32_t(4));
                        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN,uint32_t(0)); // all SWA
                        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                  10000.0f);
                        populate_vocab(g.get(), ms);
                        llama_model_ptr m = init_cpu_model(g.get(), 1242);
                        REQUIRE(m != nullptr, "Scenario 12E synthetic Gemma2 SWA-sink init failed");
                        llama_model_save_to_file(m.get(), gemma2_sink_gguf.c_str());
                    }

                    // 12E-1a: Active SWA+sink (no --swa-full): after 160 tokens, sink 0..3 stay pinned
                    // (pos_min=0) while middle 4..99 are evicted (pos_max=159 -> only ~64 live cells).
                    // Estimator must conservatively return base_160 <= exact serialized size (never 160-cell overestimate)!
                    {
                        const uint64_t base_160 = 12ULL + p_160.size() * sizeof(llama_token);
                        llama_model_params mparams = llama_model_default_params();
                        mparams.n_gpu_layers = 0;
                        llama_model_ptr m_g2(llama_model_load_from_file(gemma2_sink_gguf.c_str(), mparams));
                        REQUIRE(m_g2 != nullptr, "Scenario 12E-1a load Gemma2 SWA-sink failed");
                        CHECK_MSG(llama_model_n_swa(m_g2.get()) == 64 && llama_model_n_swa_sink(m_g2.get()) == 4,
                                  "Scenario 12E-1a model loaded n_swa=64, n_swa_sink=4");

                        llama_context_params cparams = llama_context_default_params();
                        cparams.n_ctx      = 512;
                        cparams.n_batch    = 32;
                        cparams.n_ubatch   = 32;
                        cparams.n_seq_max  = 1;
                        cparams.n_threads  = 1;
                        cparams.n_threads_batch = 1;
                        cparams.swa_full   = false;
                        cparams.type_k     = GGML_TYPE_F16;
                        cparams.type_v     = GGML_TYPE_F16;
                        llama_context_ptr ctx_g2(llama_init_from_model(m_g2.get(), cparams));
                        REQUIRE(ctx_g2 != nullptr, "Scenario 12E-1a init Gemma2 SWA-sink ctx failed");

                        // Decode 160 tokens in 32-tok chunks so SWA evicts middle cells while pinning sink [0..3]
                        for (size_t off = 0; off < p_160.size(); off += 32u) {
                            const int32_t chunk = (int32_t) std::min<size_t>(32u, p_160.size() - off);
                            llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(p_160.data() + off), chunk);
                            REQUIRE(llama_decode(ctx_g2.get(), batch) == 0, "Scenario 12E-1a decode chunk failed");
                        }
                        const llama_pos g2_min = llama_memory_seq_pos_min(llama_get_memory(ctx_g2.get()), 0);
                        const llama_pos g2_max = llama_memory_seq_pos_max(llama_get_memory(ctx_g2.get()), 0);
                        const uint64_t g2_state_total = base_160 + (uint64_t) llama_state_seq_get_size(ctx_g2.get(), 0);
                        const uint64_t g2_min_est = server_kv_snapshot_estimate_context_min_bytes(
                            ctx_g2.get(), 0, p_160.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                        CHECK_MSG(g2_min == 0 && g2_max == 159,
                                  "Scenario 12E-1a sink keeps pos_min=0..pos_max=159 despite middle eviction");
                        CHECK_MSG(g2_min_est == base_160 && g2_min_est <= g2_state_total,
                                  "Scenario 12E-1a SWA-sink gap must fall back to base_bytes (" +
                                  std::to_string(g2_min_est) + " <= " + std::to_string(g2_state_total) + ")");
                    }

                    // 12E-1b: Server with --swa-full on Gemma2 SWA-sink -> conservative base_bytes, exact budget saves!
                    {
                        server_harness g2_srv;
                        REQUIRE(g2_srv.start({
                            "llama-server", "-m", gemma2_sink_gguf,
                            "-c", "512", "--parallel", "1", "--swa-full",
                            "-b", "128", "-ub", "128", "-fa", "on",
                            "--no-warmup", "-ngl", "0", "-t", "1",
                        }), "Scenario 12E-1b Gemma2 --swa-full server start failed");

                        const std::string g2_dir = (tmp.path / "kv_snapshots_g2_swa").string();
                        g2_srv.ctx.configure_kv_snapshot_store(g2_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);
                        (void) run_completion(g2_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                        sync_server_idle(g2_srv.ctx);
                        const uint64_t exact_g2 = g2_srv.ctx.get_kv_snapshot_stats().total_bytes;
                        const uint64_t min_g2 = server_kv_snapshot_estimate_context_min_bytes(
                            g2_srv.ctx.get_llama_context(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                        CHECK_MSG(min_g2 == base_96 && min_g2 <= exact_g2,
                                  "Scenario 12E-1b Gemma2 --swa-full returns conservative base_bytes (" +
                                  std::to_string(min_g2) + ")");

                        const std::string g2_exact = (tmp.path / "kv_snapshots_g2_exact").string();
                        g2_srv.ctx.configure_kv_snapshot_store(g2_exact, true, exact_g2 + 8ULL, 8u, 64u);
                        const auto r_g2_ok = run_completion(g2_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                        sync_server_idle(g2_srv.ctx);
                        CHECK_MSG(r_g2_ok.mobi_diag.kv_snap_save_status == "saved",
                                  "Scenario 12E-1b Gemma2 --swa-full saves cleanly at exact budget");

                        g2_srv.ctx.configure_kv_snapshot_store(g2_exact, true, base_96 - 1ULL, 8u, 64u);
                        const auto r_g2_skip = run_completion(g2_srv.ctx, p_96, 2, /*cache_prompt=*/false);
                        sync_server_idle(g2_srv.ctx);
                        CHECK_MSG(r_g2_skip.mobi_diag.kv_snap_save_status == "skip_over_budget",
                                  "Scenario 12E-1b Gemma2 --swa-full still fast-rejects below header+tokens");
                        g2_srv.stop();
                    }

                    // 12E-2: K-only (value_length == 0), key_length == 0, and evicted KV buffer fallback
                    {
                        llama_model_params mparams = llama_model_default_params();
                        mparams.n_gpu_layers = 0;
                        llama_model_ptr m_k(llama_model_load_from_file(llama64_gguf.c_str(), mparams));
                        REQUIRE(m_k != nullptr, "Scenario 12E-2 load llama64 failed");

                        llama_context_params cparams = llama_context_default_params();
                        cparams.n_ctx      = 512;
                        cparams.n_batch    = 128;
                        cparams.n_ubatch   = 128;
                        cparams.n_seq_max  = 1;
                        cparams.n_threads  = 1;
                        cparams.n_threads_batch = 1;
                        cparams.type_k     = GGML_TYPE_F16;
                        cparams.type_v     = GGML_TYPE_F16;
                        llama_context_ptr ctx_k(llama_init_from_model(m_k.get(), cparams));
                        REQUIRE(ctx_k != nullptr, "Scenario 12E-2 init llama64 ctx failed");

                        llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(p_96.data()), (int32_t) p_96.size());
                        REQUIRE(llama_decode(ctx_k.get(), batch) == 0, "Scenario 12E-2 decode 96 tokens failed");

                        const uint64_t expected_kv = server_kv_snapshot_min_bytes_from_geometry(
                            p_96.size(), p_96.size(), 2u, 2u, 64u, 64u, GGML_TYPE_F16, GGML_TYPE_F16, 0u, 0u);
                        const uint64_t expected_k_only = server_kv_snapshot_min_bytes_from_geometry(
                            p_96.size(), p_96.size(), 2u, 2u, 64u, 0u, GGML_TYPE_F16, GGML_TYPE_F16, 0u, 0u);

                        const uint64_t est_kv = server_kv_snapshot_estimate_context_min_bytes(
                            ctx_k.get(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                        CHECK_MSG(est_kv == expected_kv,
                                  "Scenario 12E-2 full K+V estimate matches geometry (" + std::to_string(est_kv) + ")");

                        // Simulate K-only (attention.value_length == 0): must NOT double-count V!
                        const uint32_t saved_hd_k_full = m_k->hparams.n_embd_head_k_full;
                        const uint32_t saved_hd_k_swa  = m_k->hparams.n_embd_head_k_swa;
                        const uint32_t saved_hd_v_full = m_k->hparams.n_embd_head_v_full;
                        const uint32_t saved_hd_v_swa  = m_k->hparams.n_embd_head_v_swa;
                        const auto     saved_gguf_kv   = m_k->gguf_kv;

                        m_k->hparams.n_embd_head_v_full = 0u;
                        m_k->hparams.n_embd_head_v_swa  = 0u;
                        m_k->gguf_kv["llama.attention.value_length"] = "0";
                        const uint64_t est_k_only = server_kv_snapshot_estimate_context_min_bytes(
                            ctx_k.get(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                        CHECK_MSG(est_k_only == expected_k_only && est_k_only < expected_kv,
                                  "Scenario 12E-2 value_length==0 must estimate K-only (" +
                                  std::to_string(est_k_only) + " vs expected " + std::to_string(expected_k_only) + ")");

                        // Simulate key_length == 0: must fall back cleanly to base_bytes!
                        m_k->hparams.n_embd_head_k_full = 0u;
                        m_k->hparams.n_embd_head_k_swa  = 0u;
                        m_k->gguf_kv["llama.attention.key_length"] = "0";
                        const uint64_t est_k_zero = server_kv_snapshot_estimate_context_min_bytes(
                            ctx_k.get(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                        CHECK_MSG(est_k_zero == base_96,
                                  "Scenario 12E-2 key_length==0 must fall back to base_bytes (" +
                                  std::to_string(est_k_zero) + ")");

                        // Restore hparams before eviction check and teardown
                        m_k->hparams.n_embd_head_k_full = saved_hd_k_full;
                        m_k->hparams.n_embd_head_k_swa  = saved_hd_k_swa;
                        m_k->hparams.n_embd_head_v_full = saved_hd_v_full;
                        m_k->hparams.n_embd_head_v_swa  = saved_hd_v_swa;
                        m_k->gguf_kv                    = saved_gguf_kv;

                        const uint32_t heads = m_k->hparams.n_head_kv_arr[0];
                        m_k->hparams.n_head_kv_arr[0] = (std::numeric_limits<uint32_t>::max)();
                        CHECK_MSG(server_kv_snapshot_estimate_context_min_bytes(
                            ctx_k.get(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true) == base_96,
                            "GQA width exceeding the writer's uint32_t must fall back to header and tokens");
                        m_k->hparams.n_head_kv_arr[0] = heads;
                        CHECK(server_kv_snapshot_estimate_context_min_bytes(
                            ctx_k.get(), -1, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true) == base_96);

                        // Removing interior cells leaves the bounds unchanged, even without SWA.
                        // The budget gate must count the live rows that the snapshot writer sees.
                        const auto mem = llama_get_memory(ctx_k.get());
                        REQUIRE(llama_memory_seq_rm(mem, 0, 16, 80), "remove interior KV cells");
                        CHECK(llama_memory_seq_pos_min(mem, 0) == 0 && llama_memory_seq_pos_max(mem, 0) == 95);
                        const uint64_t sparse_est = server_kv_snapshot_estimate_context_min_bytes(
                            ctx_k.get(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                        const uint64_t sparse_budget = base_96 + llama_state_seq_get_size(ctx_k.get(), 0);
                        CHECK_MSG(sparse_est > base_96 && sparse_est <= sparse_budget,
                                  "sparse KV lower bound must fit the store budget (" +
                                  std::to_string(sparse_est) + " <= " + std::to_string(sparse_budget) + ")");

                        // Real production IDLE_EVICT buffer release -> estimator must fall back to base_bytes
                        const size_t released = llama_memory_release_buffers(llama_get_memory(ctx_k.get()));
                        CHECK_MSG(released > 0u && llama_memory_is_evicted(llama_get_memory(ctx_k.get())),
                                  "Scenario 12E-2 KV buffers evicted via llama_memory_release_buffers");
                        const uint64_t est_evicted = server_kv_snapshot_estimate_context_min_bytes(
                            ctx_k.get(), 0, p_96.size(), GGML_TYPE_F16, GGML_TYPE_F16, true);
                        CHECK_MSG(est_evicted == base_96,
                                  "Scenario 12E-2 evicted KV memory must fall back to base_bytes (" +
                                  std::to_string(est_evicted) + ")");
                    }
                }
            }

            std::printf("[Scenario 12] PASS: zero-IO pre-budget fast-reject across F16/Q8_0/Q4_0, Transformer/Qwen4-Hybrid/RecurrentOverride/SWA-Sink/K-only & Target+Draft\n");
        }

        // ── Scenario 13: Pre-restore MoE growth reclaim before KV snapshot load ─
        // Verifies:
        //   13.0: Pure watermark parser & compute/resolve matrix (12 GB 16K/32K, streaming cap,
        //         non-paged no-op, zero-byte no-op, overflow saturation, env precedence/validation).
        //   13A:  Real external-experts Qwen4 Hybrid + baseless MoE pool + --kv-paged:
        //         - Abundant RAM -> zero MoE reclaim on restore HIT (bit-exact greedy).
        //         - Miss / skip_below_min_tokens / skip_disabled under tight RAM -> zero MoE reclaim.
        //         - Tight RAM (avail == base_low_mb < base_low_mb + restore_headroom) ->
        //           reclaims MoE pool growth BEFORE load_session_snapshot() (log order + pool_bytes/
        //           resident_chunks strictly decrease + bit-exact greedy continuation).
        //         - Corrupt snapshot failure under tight RAM -> reclaim + clean invalidation +
        //           bit-exact cold prefill fallback without corrupting subsequent turns.
        //   13B:  Non-paged resident KV (kv_paged=false) with same MoE pool under tight RAM ->
        //         strict no-op (zero MoE pool reclaim, bit-exact restore), whereas evicted KV
        //         (llama_memory_release_buffers) triggers pre-restore reclaim cleanly before
        //         ensure_kv_resident_for_server() and falls back bit-exact.
        //   13C:  Non-MoE model (Llama) with --kv-paged under tight RAM -> clean O(1) no-op
        //         with bit-exact restore and zero pre-restore reclaim log.
        {
            struct scoped_env_13 {
                std::string k;
                bool had = false;
                std::string prev;
                scoped_env_13(const char * key, const char * val) : k(key) {
                    if (const char * old = std::getenv(key)) { had = true; prev = old; }
                    if (val) setenv(key, val, 1); else unsetenv(key);
                }
                ~scoped_env_13() {
                    if (had) setenv(k.c_str(), prev.c_str(), 1); else unsetenv(k.c_str());
                }
            };

            // 13.0: Pure watermark parser & compute/resolve boundary matrix
            {
                int32_t out = 777;
                CHECK_MSG(!server_kv_snapshot_parse_moe_shrink_low_mb(nullptr, out) && out == 777,
                          "13.0 nullptr keeps out unchanged");
                CHECK_MSG(!server_kv_snapshot_parse_moe_shrink_low_mb("", out) && out == 777,
                          "13.0 empty keeps out unchanged");
                CHECK_MSG(!server_kv_snapshot_parse_moe_shrink_low_mb("  \t ", out) && out == 777,
                          "13.0 whitespace keeps out unchanged");
                CHECK_MSG(!server_kv_snapshot_parse_moe_shrink_low_mb("-1", out) && out == 777,
                          "13.0 negative rejected");
                CHECK_MSG(!server_kv_snapshot_parse_moe_shrink_low_mb("65537", out) && out == 777,
                          "13.0 > 65536 rejected");
                CHECK_MSG(!server_kv_snapshot_parse_moe_shrink_low_mb("950mb", out) && out == 777,
                          "13.0 trailing suffix rejected");
                CHECK_MSG(!server_kv_snapshot_parse_moe_shrink_low_mb("99999999999999999999999", out) && out == 777,
                          "13.0 overflow rejected");
                CHECK_MSG(server_kv_snapshot_parse_moe_shrink_low_mb("0", out) && out == 0,
                          "13.0 explicit 0 accepted");
                CHECK_MSG(server_kv_snapshot_parse_moe_shrink_low_mb(" 950 ", out) && out == 950,
                          "13.0 trimmed 950 accepted");
                CHECK_MSG(server_kv_snapshot_parse_moe_shrink_low_mb("65536", out) && out == 65536,
                          "13.0 upper bound 65536 accepted");

                constexpr uint64_t kMiB = 1024ULL * 1024ULL;
                // Non-paged / zero-byte no-op invariants
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(300ULL * kMiB, false, false, 950) == 0,
                          "13.0 non-paged resident KV returns 0");
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(0ULL, true, false, 950) == 0,
                          "13.0 zero restore_bytes returns 0");

                // Sub-1 MiB snapshot rounds up to 1 MiB headroom (950 + 1 = 951)
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(1ULL, true, false, 950) == 951,
                          "13.0 1 byte rounds up to +1 MiB");
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(512ULL * 1024ULL, true, false, 1000) == 1001,
                          "13.0 512 KiB rounds up to +1 MiB");

                // Realistic 12 GB Android 16K (~190 MiB) and 32K (~376 MiB) snapshots with +25% quantum margin
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(190ULL * kMiB, true, false, 950) == 1187,
                          "13.0 12 GB 16K (190 MiB) -> 950 + 190 + 47 = 1187");
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(376ULL * kMiB, true, false, 950) == 1420,
                          "13.0 12 GB 32K (376 MiB) -> 950 + 376 + 94 = 1420");

                // Streaming KV caps headroom at 256 MiB even for a 2 GiB file on disk
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(2048ULL * kMiB, true, true, 1600) == 1856,
                          "13.0 streaming 2 GiB caps headroom at +256 MiB (1600+256=1856)");
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(64ULL * kMiB, true, true, 1600) == 1664,
                          "13.0 streaming 64 MiB uses exact 64 MiB headroom");

                // Overflow saturation and upper clamp
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(
                              (std::numeric_limits<uint64_t>::max)(), true, false, 950) == 950 + 4096,
                          "13.0 UINT64_MAX saturates headroom at 4096 MiB");
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(
                              (std::numeric_limits<uint64_t>::max)(), true, false, 65000) == 65536,
                          "13.0 total low_mb clamps cleanly at 65536");
                CHECK_MSG(server_kv_snapshot_compute_restore_reclaim_low_mb(100ULL * kMiB, true, false, -500) == 125,
                          "13.0 negative base clamps to 0");

                // Dynamic env resolution precedence: LLAMA_MOE_CHUNK_SHRINK_LOW_MB > LLAMA_MOE_AUTO_LOW_MB > 1200
                {
                    scoped_env_13 e_chunk("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", nullptr);
                    scoped_env_13 e_auto("LLAMA_MOE_AUTO_LOW_MB", nullptr);
                    CHECK_MSG(server_kv_snapshot_resolve_restore_reclaim_low_mb(100ULL * kMiB, true, false) == 1325,
                              "13.0 default base 1200 + 125 = 1325");
                    CHECK_MSG(server_kv_snapshot_resolve_restore_reclaim_low_mb(100ULL * kMiB, false, false) == 0,
                              "13.0 resolve returns 0 when kv_needs_alloc=false");
                }
                {
                    scoped_env_13 e_chunk("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", nullptr);
                    scoped_env_13 e_auto("LLAMA_MOE_AUTO_LOW_MB", "1800");
                    CHECK_MSG(server_kv_snapshot_resolve_restore_reclaim_low_mb(100ULL * kMiB, true, false) == 1925,
                              "13.0 LLAMA_MOE_AUTO_LOW_MB fallback 1800 + 125 = 1925");
                }
                {
                    scoped_env_13 e_chunk("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", "950");
                    scoped_env_13 e_auto("LLAMA_MOE_AUTO_LOW_MB", "1800");
                    CHECK_MSG(server_kv_snapshot_resolve_restore_reclaim_low_mb(100ULL * kMiB, true, false) == 1075,
                              "13.0 LLAMA_MOE_CHUNK_SHRINK_LOW_MB wins over AUTO_LOW_MB (950 + 125 = 1075)");
                }
                {
                    scoped_env_13 e_chunk("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", "0");
                    scoped_env_13 e_auto("LLAMA_MOE_AUTO_LOW_MB", "1800");
                    CHECK_MSG(server_kv_snapshot_resolve_restore_reclaim_low_mb(100ULL * kMiB, true, false) == 125,
                              "13.0 explicit LLAMA_MOE_CHUNK_SHRINK_LOW_MB=0 respected (0 + 125 = 125)");
                }
                {
                    scoped_env_13 e_chunk("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", "bad_val");
                    scoped_env_13 e_auto("LLAMA_MOE_AUTO_LOW_MB", "bad_val");
                    CHECK_MSG(server_kv_snapshot_resolve_restore_reclaim_low_mb(100ULL * kMiB, true, false) == 1325,
                              "13.0 invalid env falls back to default 1200 + 125 = 1325");
                }
            }

            // Synthesize a tiny 4-layer Qwen4 Hybrid model with 16 routed experts + matching
            // external expert pack (manifest.json + expert0..3.bin) so real llama_moe_slot_runtime
            // baseless chunk pool executes on CPU without external model files.
            const std::string ext_gguf    = (tmp.path / "tiny-qwen4-ext-moe.gguf").string();
            const std::string ext_dir     = (tmp.path / "qwen4_ext_experts").string();
            std::filesystem::create_directories(ext_dir);
            {
                gguf_context_ptr gguf(gguf_init_empty());
                llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());
                const uint32_t n_layer = 4, n_embd = 64, n_head = 4, n_head_kv = 2, n_hd = 16, n_ff = 64;
                const uint32_t n_expert = 16, n_expert_used = 2;
                ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
                ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(512));
                ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
                ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
                ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
                ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4));
                ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
                ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
                ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_hd);
                ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_hd);
                ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
                ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_hd);
                ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({4, 4, 4, 4}));
                populate_vocab(gguf.get(), ms);
                ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(2));
                ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(4));
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(16));
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(8));
                ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,    std::vector<uint32_t>({0, 0, 0, 4}));
                ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
                ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
                ms.add_kv(LLM_KV_EXPERT_COUNT,                      n_expert);
                ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 n_expert_used);
                ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
                ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(16));
                ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(4));
                ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(64));
                ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));

                llama_model_ptr m = init_cpu_model(gguf.get(), 1301);
                REQUIRE(m != nullptr, "Scenario 13 synthetic Qwen4 ext-MoE init failed");
                llama_model_save_to_file(m.get(), ext_gguf.c_str());

                nlohmann::json manifest = {
                    {"schema_version", 1},
                    {"experts_kind", "omni_moe_gguf"},
                    {"layout", "layer_major_expert"},
                    {"model", {{"arch", "qwen4exp"}, {"expert_count", n_expert}, {"expert_used_count", n_expert_used}}},
                };
                std::vector<int> identity_order(n_expert);
                for (uint32_t ei = 0; ei < n_expert; ++ei) {
                    identity_order[ei] = static_cast<int>(ei);
                }
                manifest["expert_order"]["direction"] = "position_to_logical";

                for (uint32_t il = 0; il < n_layer; ++il) {
                    const auto & layer = m->layers[il];
                    struct role_spec {
                        const char    * family;
                        ggml_tensor   * tensor;
                    };
                    std::vector<role_spec> roles;
                    if (layer.ffn_gate_up_exps) {
                        roles.push_back({ "ffn_gate_up_exps", layer.ffn_gate_up_exps });
                    } else {
                        roles.push_back({ "ffn_gate_exps", layer.ffn_gate_exps });
                        roles.push_back({ "ffn_up_exps",   layer.ffn_up_exps });
                    }
                    roles.push_back({ "ffn_down_exps", layer.ffn_down_exps });

                    size_t stride_bytes = 0;
                    std::vector<size_t> role_bpe;
                    std::vector<size_t> role_off;
                    for (const auto & rs : roles) {
                        REQUIRE(rs.tensor != nullptr, "Scenario 13 missing routed expert tensor");
                        const size_t total = ggml_nbytes(rs.tensor);
                        REQUIRE(total > 0 && (total % n_expert) == 0, "Scenario 13 invalid expert tensor size");
                        role_off.push_back(stride_bytes);
                        role_bpe.push_back(total / n_expert);
                        stride_bytes += total / n_expert;
                    }

                    std::vector<uint8_t> shard_data(n_expert * stride_bytes, 0);
                    const std::string shard_name = "expert" + std::to_string(il) + ".bin";
                    for (size_t ri = 0; ri < roles.size(); ++ri) {
                        ggml_tensor * t = roles[ri].tensor;
                        std::vector<uint8_t> raw(ggml_nbytes(t));
                        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                        for (uint32_t ei = 0; ei < n_expert; ++ei) {
                            std::memcpy(
                                shard_data.data() + ei * stride_bytes + role_off[ri],
                                raw.data() + ei * role_bpe[ri],
                                role_bpe[ri]);
                        }
                        const std::string qtype = (t->type == GGML_TYPE_F16) ? "F16" : "F32";
                        manifest["entries"].push_back({
                            {"layer", il},
                            {"tensor_family", roles[ri].family},
                            {"tensor_name", std::string(t->name)},
                            {"quant_type", qtype},
                            {"shape", {t->ne[0], t->ne[1], t->ne[2]}},
                            {"exact_byte_length", raw.size()},
                            {"bytes_per_expert", role_bpe[ri]},
                            {"repacked_file", shard_name},
                            {"repacked_offset", role_off[ri]},
                            {"expert_stride", stride_bytes},
                        });
                    }
                    manifest["expert_order"]["orders"][std::to_string(il)] = identity_order;
                    std::ofstream sf(std::filesystem::path(ext_dir) / shard_name, std::ios::binary | std::ios::trunc);
                    sf.write(reinterpret_cast<const char *>(shard_data.data()), (std::streamsize) shard_data.size());
                    REQUIRE(sf.good(), "Scenario 13 failed to write expert shard");
                }
                std::ofstream mf(std::filesystem::path(ext_dir) / "manifest.json", std::ios::binary | std::ios::trunc);
                mf << manifest.dump(2);
                REQUIRE(mf.good(), "Scenario 13 failed to write manifest.json");
            }

            // Embedded baseline reference greedy tokens for doc_plus_q2 on ext_gguf
            llama_tokens ref_ext_q2;
            {
                server_harness ref_ext;
                REQUIRE(ref_ext.start({
                    "llama-server", "-m", ext_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 13 reference server start failed");
                ref_ext_q2 = run_completion(ref_ext.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false).tokens;
                REQUIRE((int) ref_ext_q2.size() == kPredict, "Scenario 13 ref token count");
                ref_ext.stop();
            }

            // Scoped MoE dynamic-window + idle fallback-pool env (100% real CPU production path
            // matching test-moe-pressure-idle-pool configure_nonpaging -> llama_moe_reclaim_growth).
            scoped_env_13 e_dyn("LLAMA_MOE_DYNAMIC_WINDOW", "1");
            scoped_env_13 e_fp("LLAMA_MOE_DSP_SLOT_FASTPATH", "0");
            scoped_env_13 e_dw("LLAMA_MOE_DECODE_WINDOW", "16");
            scoped_env_13 e_og("LLAMA_MOE_OWNERSHIP_GROUP", "1");
            scoped_env_13 e_se("LLAMA_MOE_SLAB_EXPERIMENT", "1");
            scoped_env_13 e_fw("LLAMA_MOE_SLAB_FALLBACK_W", "4");
            scoped_env_13 e_sp("LLAMA_MOE_SLAB_POOL", "1");
            scoped_env_13 e_pt("LLAMA_MOE_SLAB_POOL_TRIM_MB", "768");
            scoped_env_13 e_pl("LLAMA_MOE_SLAB_POOL_PRELOW_MB", "0");
            scoped_env_13 e_rs("LLAMA_MOE_SLAB_RESTORE_STEP_MB", "1");
            scoped_env_13 e_rg("LLAMA_MOE_SLAB_RESTORE_GAP_MS", "500");
            scoped_env_13 e_rd("LLAMA_MOE_SLAB_RESTORE_DELAY_MS", "0");
            scoped_env_13 e_cp("LLAMA_MOE_CHUNK_PAGING", nullptr);
            scoped_env_13 e_bp("LLAMA_MOE_BASELESS_POOL", nullptr);
            scoped_env_13 e_gp("LLAMA_MOE_GLOBAL_POOL", nullptr);
            scoped_env_13 e_lo("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", "1000");
            scoped_env_13 e_hi("LLAMA_MOE_CHUNK_GROW_HIGH_MB", "2000");
            scoped_env_13 e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
            scoped_env_13 e_laa("LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "0");
            scoped_env_13 e_io("LLAMA_MOE_IO_THREADS", "2");
            scoped_env_13 e_wr("LLAMA_MOE_WINDOW_MAX_ROWS", "1");
            scoped_env_13 e_lu("LLAMA_MOE_LIVE_UNION", "0");
            scoped_env_13 e_sd("LLAMA_MOE_SHARED_DECODE", "0");
            scoped_env_13 e_er("LLAMA_MOE_EXPERT_READY", "0");
            scoped_env_13 e_kf("LLAMA_KV_FIRST_PRESSURE", "0");
            scoped_env_13 e_clk("LLAMA_MOE_TEST_CLOCK_MS", "0");
            scoped_env_13 e_now("LLAMA_MOE_TEST_NOW_MS", "0");
            scoped_env_13 e_mem("LLAMA_MOE_TEST_MEMAVAIL_KB", "4096000"); // 4000 MiB (abundant)

            auto seed_idle_moe_pool = [](llama_context * lctx, long long & clock_ms) {
                if (llama_moe_pool_bytes(lctx) > 0u) {
                    return;
                }
                // Step 1: release one layer into an active fallback arena.
                clock_ms += 1000;
                std::string clk_str = std::to_string(clock_ms);
                setenv("LLAMA_MOE_TEST_CLOCK_MS", clk_str.c_str(), 1);
                setenv("LLAMA_MOE_TEST_NOW_MS", clk_str.c_str(), 1);
                setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "1022976", 1); // 999 MiB < low=1000
                const int64_t rc_rel = llama_moe_pressure_step(lctx, 1000, 2000, 200, 500);
                REQUIRE(rc_rel > 0 && llama_moe_pool_bytes(lctx) > 0u,
                        "Scenario 13 expected pressure_step release to allocate fallback arena");

                // Step 2: restore the layer back to full window so the fallback arena moves
                // into the idle fallback_pool (above pool_base_depth=0) without triggering trim.
                clock_ms += 1000;
                clk_str = std::to_string(clock_ms);
                setenv("LLAMA_MOE_TEST_CLOCK_MS", clk_str.c_str(), 1);
                setenv("LLAMA_MOE_TEST_NOW_MS", clk_str.c_str(), 1);
                setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "4096000", 1); // 4000 MiB >= high+need
                const int64_t rc_rest = llama_moe_pressure_step(lctx, 1000, 2000, 200, 500);
                REQUIRE(rc_rest < 0 && llama_moe_pool_bytes(lctx) > 0u,
                        "Scenario 13 expected pressure_step restore to retain idle fallback_pool slab");
            };

            // 13A: Paged KV + external MoE dynamic window & idle fallback pool
            {
                const std::string moe_snap_dir = (tmp.path / "kv_snapshots_moe_reclaim").string();
                server_harness moe_srv;
                REQUIRE(moe_srv.start({
                    "llama-server", "-m", ext_gguf,
                    "--moe-experts", ext_dir,
                    "--moe-slot-bank", "16",
                    "--no-mmap", "--no-repack",
                    "-c", "512", "--parallel", "1",
                    "--kv-paged",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 13A MoE paged server start failed");

                std::mutex log_mtx;
                std::vector<std::string> diag_logs;
                moe_srv.ctx.set_kv_diag_log_cb([&](const char * line) {
                    if (line && line[0] != '\0') {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        diag_logs.emplace_back(line);
                    }
                });
                moe_srv.ctx.configure_kv_snapshot_store(
                    moe_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                llama_context * lctx = moe_srv.ctx.get_llama_context();
                REQUIRE(lctx != nullptr, "Scenario 13A get_llama_context non-null");

                // Turn 1: cold save doc_prefix, then seed idle MoE pool slabs
                (void) run_completion(moe_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(moe_srv.ctx);
                CHECK_MSG(moe_srv.ctx.get_kv_snapshot_stats().entry_count == 1u,
                          "Scenario 13A Turn 1 saved snapshot");
                (void) run_completion(moe_srv.ctx, other_turn, 4, /*cache_prompt=*/false);
                sync_server_idle(moe_srv.ctx);

                long long clock_ms = 0;
                seed_idle_moe_pool(lctx, clock_ms);
                const size_t pool_abundant_before = llama_moe_pool_bytes(lctx);
                REQUIRE(pool_abundant_before > 0u,
                        "Scenario 13A expected idle MoE pool slabs before restore");

                // 13A-1: Abundant RAM (4000 MiB >= reclaim_low_mb ~1001) -> restore HIT without reclaiming MoE pool
                {
                    const auto r_abund = run_completion(moe_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                    sync_server_idle(moe_srv.ctx);
                    CHECK_MSG(r_abund.mobi_diag.kv_snap_restore_status == "hit",
                              "Scenario 13A-1 abundant RAM restore HIT");
                    CHECK_MSG(r_abund.tokens == ref_ext_q2,
                              "Scenario 13A-1 abundant RAM bit-exact greedy");
                    CHECK_MSG(llama_moe_pool_bytes(lctx) == pool_abundant_before,
                              "Scenario 13A-1 abundant RAM must not shrink MoE pool");
                    std::lock_guard<std::mutex> lk(log_mtx);
                    bool saw_reclaim = false;
                    for (const auto & l : diag_logs) {
                        if (l.find("[kv-snapshot] pre-restore reclaimed ") != std::string::npos) {
                            saw_reclaim = true;
                        }
                    }
                    CHECK_MSG(!saw_reclaim, "Scenario 13A-1 abundant RAM must not log pre-restore reclaim");
                }

                // 13A-2: Snapshot MISS / skip_below_min_tokens / skip_disabled under tight RAM -> zero pre-restore reclaim
                {
                    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "1024000", 1); // 1000 MiB == base_low_mb
                    const size_t pool_before_miss = llama_moe_pool_bytes(lctx);
                    (void) run_completion(moe_srv.ctx, other_turn, 2, /*cache_prompt=*/false);
                    sync_server_idle(moe_srv.ctx);
                    CHECK_MSG(llama_moe_pool_bytes(lctx) == pool_before_miss,
                              "Scenario 13A-2 short-prompt skip must not trigger pre-restore MoE reclaim");

                    // Unmatched long prompt (>= min_tokens) -> restore status "miss", zero reclaim
                    const auto miss_prompt = make_prompt(104, 1399);
                    const auto r_miss = run_completion(moe_srv.ctx, miss_prompt, 2, /*cache_prompt=*/false);
                    sync_server_idle(moe_srv.ctx);
                    CHECK_MSG(r_miss.mobi_diag.kv_snap_restore_status == "miss",
                              "Scenario 13A-2 unmatched long prompt reports miss (got " +
                              r_miss.mobi_diag.kv_snap_restore_status + ")");
                    CHECK_MSG(llama_moe_pool_bytes(lctx) == pool_before_miss,
                              "Scenario 13A-2 snapshot miss must not trigger pre-restore MoE reclaim");

                    // Disabled store -> skip_disabled, zero reclaim
                    moe_srv.ctx.set_kv_snapshot_enabled(false);
                    const auto r_dis = run_completion(moe_srv.ctx, doc_plus_q2, 2, /*cache_prompt=*/false);
                    sync_server_idle(moe_srv.ctx);
                    CHECK_MSG(r_dis.mobi_diag.kv_snap_restore_status == "skip_disabled",
                              "Scenario 13A-2 disabled store reports skip_disabled");
                    CHECK_MSG(llama_moe_pool_bytes(lctx) == pool_before_miss,
                              "Scenario 13A-2 disabled store must not trigger pre-restore MoE reclaim");
                    moe_srv.ctx.set_kv_snapshot_enabled(true);
                }

                // 13A-3: Tight RAM (avail == 1000 MiB == base_low_mb, so steady-state shrink would NOT fire,
                //        but base_low_mb + restore_headroom >= 1001 MiB > avail!) -> MUST reclaim BEFORE restore!
                {
                    {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        diag_logs.clear();
                    }
                    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "1024000", 1);
                    CHECK_MSG(llama_moe_reclaim_growth(lctx, 1000) == 0u,
                              "Scenario 13A-3 steady-state low_mb=1000 must be no-op at avail=1000 MiB");

                    const size_t pool_before = llama_moe_pool_bytes(lctx);
                    const size_t win_before  = llama_moe_window_bytes(lctx);
                    REQUIRE(pool_before > 0u,
                            "Scenario 13A-3 MoE pool must be populated prior to tight-RAM restore");

                    const auto r_tight = run_completion(moe_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                    sync_server_idle(moe_srv.ctx);
                    CHECK_MSG(r_tight.mobi_diag.kv_snap_restore_status == "hit",
                              "Scenario 13A-3 tight-RAM restore must HIT");
                    CHECK_MSG(r_tight.n_prompt_tokens_cache == (int32_t) doc_prefix.size(),
                              "Scenario 13A-3 tight-RAM restore must skip full 96-tok prefix");
                    CHECK_MSG(r_tight.tokens == ref_ext_q2,
                              "Scenario 13A-3 tight-RAM restore must stay bit-exact greedy");

                    // Verify pre-restore reclaim fired AND happened strictly BEFORE HIT restore
                    int reclaim_idx = -1;
                    int hit_idx = -1;
                    {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        for (int i = 0; i < (int) diag_logs.size(); ++i) {
                            if (reclaim_idx < 0 &&
                                diag_logs[i].find("[kv-snapshot] pre-restore reclaimed ") != std::string::npos) {
                                reclaim_idx = i;
                            }
                            if (hit_idx < 0 &&
                                diag_logs[i].find("[kv-snapshot] HIT restored ") != std::string::npos) {
                                hit_idx = i;
                            }
                        }
                    }
                    CHECK_MSG(reclaim_idx >= 0,
                              "Scenario 13A-3 tight-RAM restore must trigger pre-restore MoE reclaim");
                    CHECK_MSG(reclaim_idx >= 0 && hit_idx > reclaim_idx,
                              "Scenario 13A-3 pre-restore MoE reclaim must execute BEFORE snapshot HIT");
                    CHECK_MSG(llama_moe_pool_bytes(lctx) == 0u &&
                              llama_moe_window_bytes(lctx) == win_before - pool_before,
                              "Scenario 13A-3 idle MoE pool must be reclaimed while preserving base window (" +
                              std::to_string(pool_before) + " -> " + std::to_string(llama_moe_pool_bytes(lctx)) + ")");
                }

                // 13A-4: Corrupt snapshot under tight RAM -> pre-restore reclaim + clean invalidation + bit-exact fallback
                {
                    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "4096000", 1);
                    seed_idle_moe_pool(lctx, clock_ms);
                    const size_t pool_before_corrupt = llama_moe_pool_bytes(lctx);
                    REQUIRE(pool_before_corrupt > 0u, "Scenario 13A-4 expected idle MoE pool before corrupt restore");

                    // Corrupt every snap_*.bin in moe_snap_dir
                    int corrupted = 0;
                    for (const auto & item : std::filesystem::directory_iterator(moe_snap_dir)) {
                        const std::string fn = item.path().filename().string();
                        if (fn.rfind("snap_", 0) == 0 &&
                            fn.size() > 9u && fn.compare(fn.size() - 4u, 4u, ".bin") == 0) {
                            std::ofstream ofs(item.path(), std::ios::binary | std::ios::trunc);
                            ofs.write("BAD_MOE_SNAP", 12);
                            ++corrupted;
                        }
                    }
                    REQUIRE(corrupted >= 1, "Scenario 13A-4 expected >= 1 snapshot file to corrupt");

                    {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        diag_logs.clear();
                    }
                    setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "1024000", 1);
                    const auto r_fail = run_completion(moe_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                    sync_server_idle(moe_srv.ctx);
                    CHECK_MSG(r_fail.mobi_diag.kv_snap_restore_status == "failed_invalidated",
                              "Scenario 13A-4 corrupt snapshot reports failed_invalidated (got " +
                              r_fail.mobi_diag.kv_snap_restore_status + ")");
                    CHECK_MSG(r_fail.mobi_diag.slot_reset_forced &&
                              r_fail.mobi_diag.slot_reset_reason == "restore_failed",
                              "Scenario 13A-4 corrupt snapshot cleanly resets slot");
                    CHECK_MSG(llama_moe_pool_bytes(lctx) == 0u,
                              "Scenario 13A-4 pre-restore reclaim still freed idle MoE pool before failed load");
                    {
                        int reclaim_idx = -1;
                        int fail_idx = -1;
                        std::lock_guard<std::mutex> lk(log_mtx);
                        for (int i = 0; i < (int) diag_logs.size(); ++i) {
                            if (reclaim_idx < 0 &&
                                diag_logs[i].find("[kv-snapshot] pre-restore reclaimed ") != std::string::npos) {
                                reclaim_idx = i;
                            }
                            if (fail_idx < 0 &&
                                diag_logs[i].find("[kv-snapshot] RESTORE FAILED ") != std::string::npos) {
                                fail_idx = i;
                            }
                        }
                        CHECK_MSG(reclaim_idx >= 0 && fail_idx > reclaim_idx,
                                  "Scenario 13A-4 pre-restore reclaim must precede RESTORE FAILED log");
                    }
                    CHECK_MSG(r_fail.tokens == ref_ext_q2,
                              "Scenario 13A-4 cold prefill fallback after reclaim + corrupt failure stays bit-exact");
                    // Follow-up turn stays completely healthy
                    const auto r_followup = run_completion(moe_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/true);
                    sync_server_idle(moe_srv.ctx);
                    CHECK_MSG(r_followup.tokens == ref_ext_q2,
                              "Scenario 13A-4 follow-up turn after failed restore remains bit-exact");
                }

                moe_srv.stop();
            }

            // 13B: Non-paged KV (kv_paged=false) with same external MoE pool:
            //      - Resident non-paged KV -> strict no-op (zero reclaim even at low avail_mb)
            //      - Evicted non-paged KV (llama_memory_release_buffers) -> triggers pre-restore reclaim
            //        before ensure_kv_resident_for_server() and falls back cleanly bit-exact!
            {
                setenv("LLAMA_MOE_TEST_CLOCK_MS", "0", 1);
                setenv("LLAMA_MOE_TEST_NOW_MS", "0", 1);
                setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "4096000", 1);
                const std::string nonpaged_snap_dir = (tmp.path / "kv_snapshots_moe_nonpaged").string();
                server_harness np_srv;
                REQUIRE(np_srv.start({
                    "llama-server", "-m", ext_gguf,
                    "--moe-experts", ext_dir,
                    "--moe-slot-bank", "16",
                    "--no-mmap", "--no-repack",
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 13B MoE non-paged server start failed");

                std::mutex log_mtx;
                std::vector<std::string> diag_logs;
                np_srv.ctx.set_kv_diag_log_cb([&](const char * line) {
                    if (line && line[0] != '\0') {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        diag_logs.emplace_back(line);
                    }
                });
                np_srv.ctx.configure_kv_snapshot_store(
                    nonpaged_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                llama_context * lctx = np_srv.ctx.get_llama_context();
                REQUIRE(lctx != nullptr, "Scenario 13B get_llama_context non-null");

                (void) run_completion(np_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(np_srv.ctx);
                (void) run_completion(np_srv.ctx, other_turn, 4, /*cache_prompt=*/false);
                sync_server_idle(np_srv.ctx);

                long long clock_ms = 0;
                seed_idle_moe_pool(lctx, clock_ms);
                const size_t pool_before_np = llama_moe_pool_bytes(lctx);
                REQUIRE(pool_before_np > 0u,
                        "Scenario 13B expected idle MoE pool slabs");

                // Low RAM (500 MiB << base_low_mb=1000) with resident non-paged KV -> strict no-op!
                setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "512000", 1);
                const auto r_np_hit = run_completion(np_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(np_srv.ctx);
                CHECK_MSG(r_np_hit.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 13B non-paged resident restore must HIT");
                CHECK_MSG(r_np_hit.tokens == ref_ext_q2,
                          "Scenario 13B non-paged resident restore bit-exact greedy");
                CHECK_MSG(llama_moe_pool_bytes(lctx) == pool_before_np,
                          "Scenario 13B non-paged resident KV must NOT reclaim MoE pool");
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    bool saw_reclaim = false;
                    for (const auto & l : diag_logs) {
                        if (l.find("[kv-snapshot] pre-restore reclaimed ") != std::string::npos) {
                            saw_reclaim = true;
                        }
                    }
                    CHECK_MSG(!saw_reclaim, "Scenario 13B non-paged resident KV must not log pre-restore reclaim");
                }

                // Evicted non-paged KV -> kv_needs_alloc=true -> MUST reclaim before ensure_kv_resident_for_server()!
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    diag_logs.clear();
                }
                const size_t pool_before_evict = llama_moe_pool_bytes(lctx);
                const size_t kv_evicted_bytes = llama_memory_release_buffers(llama_get_memory(lctx));
                REQUIRE(kv_evicted_bytes > 0u && llama_memory_is_evicted(llama_get_memory(lctx)),
                        "Scenario 13B llama_memory_release_buffers evicted KV");

                const auto r_evict = run_completion(np_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(np_srv.ctx);
                CHECK_MSG(r_evict.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 13B evicted KV reallocates buffers and restores snapshot HIT (got " +
                          r_evict.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_evict.tokens == ref_ext_q2,
                          "Scenario 13B evicted KV restore stays bit-exact");
                CHECK_MSG(llama_moe_pool_bytes(lctx) == 0u && pool_before_evict > 0u,
                          "Scenario 13B evicted KV must trigger pre-restore MoE reclaim");
                {
                    int reclaim_idx = -1;
                    int hit_idx = -1;
                    std::lock_guard<std::mutex> lk(log_mtx);
                    for (int i = 0; i < (int) diag_logs.size(); ++i) {
                        if (reclaim_idx < 0 &&
                            diag_logs[i].find("[kv-snapshot] pre-restore reclaimed ") != std::string::npos) {
                            reclaim_idx = i;
                        }
                        if (hit_idx < 0 &&
                            diag_logs[i].find("[kv-snapshot] HIT restored ") != std::string::npos) {
                            hit_idx = i;
                        }
                    }
                    CHECK_MSG(reclaim_idx >= 0 && hit_idx > reclaim_idx,
                              "Scenario 13B evicted KV must reclaim MoE pool BEFORE snapshot HIT");
                }

                np_srv.stop();
            }

            // 13C: Non-MoE model (Llama) with --kv-paged under tight RAM -> clean O(1) no-op
            {
                const std::string nonmoe_snap_dir = (tmp.path / "kv_snapshots_nonmoe_paged").string();
                server_harness nm_srv;
                REQUIRE(nm_srv.start({
                    "llama-server", "-m", draft_gguf,
                    "-c", "512", "--parallel", "1",
                    "--kv-paged",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 13C non-MoE paged server start failed");

                std::mutex log_mtx;
                std::vector<std::string> diag_logs;
                nm_srv.ctx.set_kv_diag_log_cb([&](const char * line) {
                    if (line && line[0] != '\0') {
                        std::lock_guard<std::mutex> lk(log_mtx);
                        diag_logs.emplace_back(line);
                    }
                });
                nm_srv.ctx.configure_kv_snapshot_store(
                    nonmoe_snap_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                const auto r_nm_cold = run_completion(nm_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(nm_srv.ctx);
                (void) run_completion(nm_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(nm_srv.ctx);
                (void) run_completion(nm_srv.ctx, other_turn, 2, /*cache_prompt=*/false);
                sync_server_idle(nm_srv.ctx);

                setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "512000", 1);
                const auto r_nm_hit = run_completion(nm_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(nm_srv.ctx);
                CHECK_MSG(r_nm_hit.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 13C non-MoE paged restore must HIT");
                CHECK_MSG(r_nm_hit.tokens == r_nm_cold.tokens,
                          "Scenario 13C non-MoE paged restore bit-exact greedy");
                {
                    std::lock_guard<std::mutex> lk(log_mtx);
                    bool saw_reclaim = false;
                    for (const auto & l : diag_logs) {
                        if (l.find("[kv-snapshot] pre-restore reclaimed ") != std::string::npos) {
                            saw_reclaim = true;
                        }
                    }
                    CHECK_MSG(!saw_reclaim, "Scenario 13C non-MoE model must never reclaim");
                }
                nm_srv.stop();
            }

            std::printf("[Scenario 13] PASS: pre-restore MoE growth reclaim (paged/evicted HIT & failure rollback, non-paged & non-MoE no-ops)\n");
        }

        // ── Scenario 14: Exact-length restart reuse, strict-prefix safety & diagnostics, and busy reset_conversation ─
        {
            // 14A: Pure-function policy matrix covering all target/draft seq_rm_type combinations
            {
                const common_context_seq_rm_type all_types[] = {
                    COMMON_CONTEXT_SEQ_RM_TYPE_NO,
                    COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                    COMMON_CONTEXT_SEQ_RM_TYPE_FULL,
                    COMMON_CONTEXT_SEQ_RM_TYPE_RS,
                };
                for (auto tgt : all_types) {
                    for (auto dft : all_types) {
                        for (bool req_dft : { false, true }) {
                            const bool expected_strict =
                                (tgt != COMMON_CONTEXT_SEQ_RM_TYPE_PART) ||
                                (req_dft && dft != COMMON_CONTEXT_SEQ_RM_TYPE_PART);
                            CHECK_MSG(server_kv_snapshot_requires_strict_prefix(tgt, req_dft, dft) == expected_strict,
                                      "Scenario 14A strict-prefix matrix mismatch");

                            const bool expected_exact_dft =
                                (dft == COMMON_CONTEXT_SEQ_RM_TYPE_PART);
                            CHECK_MSG(server_kv_snapshot_allow_draft_restore_at_length(true, dft, 96u, 96u) == expected_exact_dft,
                                      "Scenario 14A exact-length draft restore policy mismatch");
                            CHECK_MSG(server_kv_snapshot_allow_draft_restore_at_length(true, dft, 97u, 96u) == expected_exact_dft,
                                      "Scenario 14A over-length draft restore must fail closed for non-PART draft");
                            CHECK_MSG(server_kv_snapshot_allow_draft_restore_at_length(true, dft, 95u, 96u) == true,
                                      "Scenario 14A strict-prefix draft restore must remain allowed");
                            CHECK_MSG(server_kv_snapshot_allow_draft_restore_at_length(false, dft, 96u, 96u) == false,
                                      "Scenario 14A no draft ctx -> false");
                        }
                    }
                }
            }

            const std::string llama64_gguf = (tmp.path / "tiny-llama-hd64.gguf").string();
            REQUIRE(std::filesystem::exists(llama64_gguf), "Scenario 14: tiny-llama-hd64.gguf fixture present");

            llama_tokens target_only_tokens;
            // 14B: Standard Transformer (F16 & heterogeneous Q8_0/Q4_0) cold restart exact-length
            //      prompt_len == saved_tokens -> disk snapshot HIT with minimal 1-token replay & 100% bit-exact greedy.
            {
                const std::string tf_f16_dir = (tmp.path / "kv_snapshots_s14_tf_f16").string();
                server_harness tf_srv;
                REQUIRE(tf_srv.start({
                    "llama-server", "-m", draft_gguf,
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 14B F16 server start failed");
                tf_srv.ctx.configure_kv_snapshot_store(tf_f16_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                const auto r_cold = run_completion(tf_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(tf_srv.ctx);
                CHECK_MSG(r_cold.mobi_diag.kv_snap_save_status == "saved",
                          "Scenario 14B F16 cold prompt saved");

                (void) run_completion(tf_srv.ctx, other_turn, 2, /*cache_prompt=*/false);
                sync_server_idle(tf_srv.ctx);

                // Cold restart (cache_prompt=false) with exact same 96-token prompt
                const auto r_exact = run_completion(tf_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(tf_srv.ctx);
                CHECK_MSG(r_exact.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 14B F16 exact-length restart must HIT disk snapshot (got " +
                          r_exact.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_exact.mobi_diag.prefix_cache_source == "disk_snapshot",
                          "Scenario 14B F16 exact-length restart prefix_cache_source=disk_snapshot");
                CHECK_MSG(r_exact.mobi_diag.cached_tokens == (int32_t) doc_prefix.size() - 1 &&
                          r_exact.mobi_diag.eval_tokens == 1,
                          "Scenario 14B F16 exact-length restart must skip N-1 tokens and replay 1 token (cached=" +
                          std::to_string(r_exact.mobi_diag.cached_tokens) + ", eval=" +
                          std::to_string(r_exact.mobi_diag.eval_tokens) + ")");
                CHECK_MSG(r_exact.tokens == r_cold.tokens,
                          "Scenario 14B F16 exact-length restart must produce bit-exact greedy tokens");
                target_only_tokens = r_cold.tokens;
                tf_srv.stop();

                // Heterogeneous quant matrix: Q8_0 K + Q4_0 V on llama64_gguf
                const std::string tf_q8q4_dir = (tmp.path / "kv_snapshots_s14_tf_q8q4").string();
                server_harness tf_q_srv;
                REQUIRE(tf_q_srv.start({
                    "llama-server", "-m", llama64_gguf,
                    "-c", "512", "--parallel", "1",
                    "-ctk", "q8_0", "-ctv", "q4_0",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 14B Q8_0/Q4_0 server start failed");
                tf_q_srv.ctx.configure_kv_snapshot_store(tf_q8q4_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                const auto rq_cold = run_completion(tf_q_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(tf_q_srv.ctx);
                (void) run_completion(tf_q_srv.ctx, other_turn, 2, /*cache_prompt=*/false);
                sync_server_idle(tf_q_srv.ctx);
                const auto rq_exact = run_completion(tf_q_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(tf_q_srv.ctx);
                CHECK_MSG(rq_exact.mobi_diag.kv_snap_restore_status == "hit" &&
                          rq_exact.mobi_diag.cached_tokens == (int32_t) doc_prefix.size() - 1 &&
                          rq_exact.mobi_diag.eval_tokens == 1,
                          "Scenario 14B Q8_0/Q4_0 exact-length restart HIT with 1-token replay");
                CHECK_MSG(rq_exact.tokens == rq_cold.tokens,
                          "Scenario 14B Q8_0/Q4_0 exact-length restart bit-exact greedy");
                tf_q_srv.stop();
            }

            // 14C: Standard Transformer + Speculative Draft (PART draft AND non-PART Hybrid GDN draft!)
            //      Exact-length restart with optional non-PART draft MUST NOT hit common_context_seq_rm GGML_ABORT!
            {
                const std::string spec_part_dir = (tmp.path / "kv_snapshots_s14_spec_part").string();
                server_harness sp_srv;
                REQUIRE(sp_srv.start({
                    "llama-server", "-m", draft_gguf,
                    "--spec-draft-model", draft_gguf,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 14C PART+PART server start failed");
                sp_srv.ctx.configure_kv_snapshot_store(spec_part_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                const auto rsp_cold = run_completion(sp_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(sp_srv.ctx);
                (void) run_completion(sp_srv.ctx, other_turn, 2, /*cache_prompt=*/false);
                sync_server_idle(sp_srv.ctx);
                const auto rsp_exact = run_completion(sp_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(sp_srv.ctx);
                CHECK_MSG(rsp_exact.mobi_diag.kv_snap_restore_status == "hit" &&
                          rsp_exact.mobi_diag.cached_tokens == (int32_t) doc_prefix.size() - 1 &&
                          rsp_exact.mobi_diag.eval_tokens == 1 &&
                          rsp_exact.n_drafted_accepted > 0,
                          "Scenario 14C PART+PART exact-length restart HIT with 1-token replay and draft acceptance");
                CHECK_MSG(rsp_exact.tokens == rsp_cold.tokens,
                          "Scenario 14C PART+PART exact-length restart bit-exact greedy");
                sp_srv.stop();

                // A distinct draft model proposes different tokens after exact
                // restore. Verify rollback against the target-only continuation.
                const std::string rollback_draft = write_synthetic_llama_draft_gguf(
                    (tmp.path / "tiny-llama-rollback-draft.gguf").string(), 512, 78);
                server_harness rollback_srv;
                REQUIRE(rollback_srv.start({
                    "llama-server", "-m", draft_gguf,
                    "--spec-draft-model", rollback_draft,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 14C rollback server start failed");
                rollback_srv.ctx.configure_kv_snapshot_store(
                    (tmp.path / "kv_snapshots_s14_rollback").string(), true, 64ull * 1024ull * 1024ull, 8u, 64u);
                (void) run_completion(rollback_srv.ctx, doc_prefix, 1, /*cache_prompt=*/false);
                sync_server_idle(rollback_srv.ctx);
                const auto rsp_rollback = run_completion(rollback_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(rollback_srv.ctx);
                CHECK_MSG(rsp_rollback.mobi_diag.kv_snap_restore_status == "hit" &&
                          rsp_rollback.n_drafted > rsp_rollback.n_drafted_accepted,
                          "Scenario 14C paired exact-length restore rolls back rejected draft tokens");
                CHECK_MSG(rsp_rollback.tokens == target_only_tokens,
                          "Scenario 14C rollback preserves the target-only continuation");
                rollback_srv.stop();

                // Critical regression: PART target (draft_gguf) + non-PART Hybrid GDN draft (qwen4_gguf).
                // Save paired state at prefill, then generate a multi-token continuation
                // after exact-length restore skips the non-PART draft sidecar.
                const std::string spec_hyb_dft_dir = (tmp.path / "kv_snapshots_s14_spec_hyb_dft").string();
                server_harness sh_srv;
                REQUIRE(sh_srv.start({
                    "llama-server", "-m", draft_gguf,
                    "--spec-draft-model", qwen4_gguf,
                    "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
                    "-c", "512", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 14C PART+HybridDraft server start failed");
                (void) run_completion(sh_srv.ctx, doc_prefix, 1, /*cache_prompt=*/false);
                sync_server_idle(sh_srv.ctx);

                // Seed the paired entry directly. The normal save policy requires
                // draft pos_min == 0, whereas recurrent memory reports its tail.
                auto * tgt_ctx = sh_srv.ctx.get_llama_context();
                auto * dft_ctx = sh_srv.ctx.get_draft_context();
                REQUIRE(tgt_ctx && dft_ctx, "Scenario 14C target and draft contexts exist");
                REQUIRE(common_context_can_seq_rm(dft_ctx) != COMMON_CONTEXT_SEQ_RM_TYPE_PART,
                        "Scenario 14C draft needs strict-prefix restore");
                REQUIRE(llama_memory_seq_pos_max(llama_get_memory(dft_ctx), 0) == (llama_pos) doc_prefix.size() - 1,
                        "Scenario 14C draft has prefilled the full prompt");
                constexpr uint64_t snapshot_budget = 64ull * 1024ull * 1024ull;
                {
                    llama_kv_snapshot_store store({spec_hyb_dft_dir, snapshot_budget, 8u});
                    const auto tgt_spec = llama_kv_snapshot_store::make_spec(
                        tgt_ctx, draft_gguf + "|paged=0" + server_kv_snapshot_file_identity(draft_gguf), GGML_TYPE_F16, GGML_TYPE_F16);
                    const auto dft_spec = llama_kv_snapshot_store::make_spec(dft_ctx,
                        qwen4_gguf + "|paged=0" + server_kv_snapshot_file_identity(qwen4_gguf) + "|ctx_type=" + std::to_string((int) LLAMA_CONTEXT_TYPE_DEFAULT) +
                            "|swa=0|all_swa=0|sink=0|swa_full=0",
                        GGML_TYPE_F16, GGML_TYPE_F16);
                    uint64_t draft_bytes = 0;
                    REQUIRE(store.save_session_snapshot(tgt_ctx, 0, doc_prefix.data(), doc_prefix.size(), tgt_spec,
                                nullptr, nullptr, dft_ctx, &dft_spec, &draft_bytes) && draft_bytes > 0,
                            "Scenario 14C seeded a matching non-PART draft sidecar");
                }
                sh_srv.ctx.configure_kv_snapshot_store(spec_hyb_dft_dir, true, snapshot_budget, 8u, 64u);
                (void) run_completion(sh_srv.ctx, other_turn, 1, /*cache_prompt=*/false);
                sync_server_idle(sh_srv.ctx);
                llama_synchronize(dft_ctx);
                const auto draft_perf_before = llama_perf_context(dft_ctx);
                const auto rsh_exact = run_completion(sh_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(sh_srv.ctx);
                CHECK_MSG(rsh_exact.mobi_diag.kv_snap_restore_status == "hit" &&
                          rsh_exact.mobi_diag.cached_tokens == (int32_t) doc_prefix.size() - 1 &&
                          rsh_exact.mobi_diag.eval_tokens == 1,
                          "Scenario 14C PART+HybridDraft exact-length restart must HIT target cleanly without GGML_ABORT");
                CHECK_MSG(rsh_exact.n_drafted == 0 && rsh_exact.tokens == target_only_tokens,
                          "Scenario 14C skipped draft stays suspended through the bit-exact continuation");
                llama_synchronize(dft_ctx);
                const auto draft_perf_after = llama_perf_context(dft_ctx);
                CHECK_MSG(draft_perf_after.n_p_eval == draft_perf_before.n_p_eval &&
                          draft_perf_after.n_eval == draft_perf_before.n_eval,
                          "Scenario 14C target-only continuation sends zero decode rows to the draft");
                // The same sidecar is usable when the next request extends the
                // saved prefix. That request can prefill the draft suffix.
                const auto rsh_extended = run_completion(sh_srv.ctx, doc_plus_q2, 1, /*cache_prompt=*/false);
                sync_server_idle(sh_srv.ctx);
                CHECK_MSG(rsh_extended.mobi_diag.kv_snap_restore_status == "hit" &&
                          rsh_extended.mobi_diag.cached_tokens == (int32_t) doc_prefix.size() &&
                          llama_memory_seq_pos_max(llama_get_memory(dft_ctx), 0) == (llama_pos) doc_plus_q2.size() - 1,
                          "Scenario 14C shorter paired restore re-aligns the draft for the next request");
                sh_srv.stop();
            }

            // 14D: Hybrid Qwen4 exact-length diagnostics & multi-entry strict-prefix fallthrough
            {
                struct scoped_env_14d {
                    std::string k;
                    bool had = false;
                    std::string prev;
                    scoped_env_14d(const char * key, const char * val) : k(key) {
                        if (const char * old = std::getenv(key)) { had = true; prev = old; }
                        if (val) setenv(key, val, 1); else unsetenv(key);
                    }
                    ~scoped_env_14d() {
                        if (had) setenv(k.c_str(), prev.c_str(), 1); else unsetenv(k.c_str());
                    }
                } env_delta("LLAMA_KV_SNAPSHOT_RESAVE_DELTA", "16");

                const std::string hyb_s14_dir = (tmp.path / "kv_snapshots_s14_hybrid").string();
                const auto unrelated_72 = make_prompt(72, 1401);

                server_harness hyb_srv;
                REQUIRE(hyb_srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "512", "--parallel", "1",
                    "--ctx-checkpoints", "0",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 14D hybrid server start failed");
                hyb_srv.ctx.configure_kv_snapshot_store(hyb_s14_dir, true, 64ull * 1024ull * 1024ull, 8u, 64u);

                // Save ONLY doc_prefix (96 tok) first to verify unrelated same-length prompt
                // (doc3_prefix, 96 tok) reports "miss" and NOT false-positive "skip_strict_prefix".
                const auto r_doc_cold = run_completion(hyb_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                const auto r_doc3_cold = run_completion(hyb_srv.ctx, doc3_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                hyb_srv.ctx.clear_kv_snapshots();
                (void) run_completion(hyb_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                REQUIRE(hyb_srv.ctx.get_kv_snapshot_stats().entry_count == 1u, "Scenario 14D single entry populated");

                // 1) Unrelated prompt of exact same length (doc3_prefix, 96 != doc_prefix, 96) with
                //    ONLY doc_prefix in store: MUST report "miss" (NOT false-positive "skip_strict_prefix"!).
                const auto r_unrel_same_len = run_completion(hyb_srv.ctx, doc3_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                CHECK_MSG(r_unrel_same_len.mobi_diag.kv_snap_restore_status == "miss",
                          "Scenario 14D unrelated prompt with same length as saved snapshot must report miss (got " +
                          r_unrel_same_len.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_unrel_same_len.tokens == r_doc3_cold.tokens,
                          "Scenario 14D unrelated same-length prompt must stay bit-exact greedy");

                // Now keep doc_prefix (96) + unrelated_72 (72) in store
                hyb_srv.ctx.clear_kv_snapshots();
                (void) run_completion(hyb_srv.ctx, doc_prefix, 4, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                (void) run_completion(hyb_srv.ctx, unrelated_72, 4, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                REQUIRE(hyb_srv.ctx.get_kv_snapshot_stats().entry_count == 2u, "Scenario 14D two entries populated");

                // 2) Exact-length match on doc_prefix (96) while unrelated_72 (72) is also in store:
                //    MUST report skip_strict_prefix (NOT masked as "miss" by unrelated_72!) and stay bit-exact.
                const auto r_exact_match = run_completion(hyb_srv.ctx, doc_prefix, kPredict, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                CHECK_MSG(r_exact_match.mobi_diag.kv_snap_restore_status == "skip_strict_prefix",
                          "Scenario 14D exact-length hybrid match with unrelated entry in store must report skip_strict_prefix (got " +
                          r_exact_match.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_exact_match.tokens == r_doc_cold.tokens,
                          "Scenario 14D exact-length hybrid fallback must stay bit-exact greedy");

                // 3) Multi-turn store holds BOTH S(96)=doc_prefix AND S(112)=doc_plus_q2:
                //    Exact-length restart of doc_plus_q2 (112) skips S(112) (GDN invariant) and
                //    AUTOMATICALLY falls through to S(96) HIT (cached=96, eval=16, bit-exact greedy)!
                (void) run_completion(hyb_srv.ctx, doc_plus_q2, 4, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                (void) run_completion(hyb_srv.ctx, other_turn, 2, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);

                const auto r_fallthrough = run_completion(hyb_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/false);
                sync_server_idle(hyb_srv.ctx);
                CHECK_MSG(r_fallthrough.mobi_diag.kv_snap_restore_status == "hit",
                          "Scenario 14D exact-length hybrid restart with shorter strict prefix must HIT S(96) (got " +
                          r_fallthrough.mobi_diag.kv_snap_restore_status + ")");
                CHECK_MSG(r_fallthrough.mobi_diag.cached_tokens == (int32_t) doc_prefix.size() &&
                          r_fallthrough.mobi_diag.eval_tokens == (int32_t) q2_suffix.size(),
                          "Scenario 14D hybrid fallthrough must skip 96 tokens and replay only 16 tail tokens");
                CHECK_MSG(r_fallthrough.tokens == ref_q2_tokens,
                          "Scenario 14D hybrid fallthrough must produce bit-exact greedy tokens");

                // 4) Live-RAM repeat (cache_prompt=true) with --ctx-checkpoints 0 (Android Qwen4 config):
                //    RAM cannot roll back exact tail -> disk restore rescues via S(96) HIT!
                const auto r_ram_rescue = run_completion(hyb_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/true);
                sync_server_idle(hyb_srv.ctx);
                CHECK_MSG(r_ram_rescue.mobi_diag.kv_snap_restore_status == "hit" &&
                          r_ram_rescue.mobi_diag.cached_tokens == (int32_t) doc_prefix.size(),
                          "Scenario 14D live-RAM repeat with ctx-checkpoints=0 rescued by disk strict-prefix HIT");
                CHECK_MSG(r_ram_rescue.tokens == ref_q2_tokens,
                          "Scenario 14D live-RAM rescue must produce bit-exact greedy tokens");

                hyb_srv.stop();
            }

            // A ready response must still be rejected if the caller's deadline
            // expires between the stop check and the receive.
            {
                server_queue tasks;
                server_response results;
                server_response_reader reader(tasks, results, /*polling_interval_seconds=*/10);
                server_task task(SERVER_TASK_TYPE_RESET_CONVERSATION);
                const int task_id = task.id = reader.get_new_id();
                reader.post_task(std::move(task));
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
                const auto res = reader.next([&]() {
                    std::this_thread::sleep_until(deadline);
                    auto reply = std::make_unique<server_task_result_reset_conversation>();
                    reply->id = task_id;
                    reply->ok = true;
                    results.send(std::move(reply));
                    return false;
                }, deadline);
                CHECK_MSG(!res, "Scenario 14E rejects a successful reset acknowledgment after the deadline");
            }

            // 14E: Real server_context::reset_conversation timeout while slot busy -> clean retry clears KV/GDN
            {
                server_harness rst_srv;
                REQUIRE(rst_srv.start({
                    "llama-server", "-m", qwen4_gguf,
                    "-c", "2048", "--parallel", "1",
                    "-b", "128", "-ub", "128", "-fa", "on",
                    "--no-warmup", "-ngl", "0", "-t", "1",
                }), "Scenario 14E reset server start failed");

                // Pause the worker inside the first-token snapshot save while
                // the slot is generating. The next queue drain handles the reset
                // before another decode can complete the two-token request.
                std::promise<void> slot_busy;
                auto entered_save = slot_busy.get_future();
                std::promise<void> release_slot;
                auto resume = release_slot.get_future().share();
                rst_srv.ctx.configure_kv_snapshot_store(
                    (tmp.path / "kv_snapshots_s14_reset").string(), true, 64ull * 1024ull * 1024ull, 8u, 64u);
                rst_srv.ctx.set_kv_diag_log_cb([&slot_busy, resume](const char * line) {
                    if (std::strncmp(line, "[kv-snapshot] SAVED ", 20) == 0) {
                        slot_busy.set_value();
                        resume.wait();
                    }
                });

                auto busy_rd = rst_srv.ctx.get_response_reader();
                server_task busy_task(SERVER_TASK_TYPE_COMPLETION);
                busy_task.id = busy_rd.get_new_id();
                busy_task.id_slot = 0;
                busy_task.params.n_predict = 2;
                busy_task.params.stream = false;
                busy_task.params.cache_prompt = true;
                busy_task.params.sampling.ignore_eos = true;
                busy_task.params.sampling.logit_bias.push_back({2, -INFINITY});
                busy_task.params.sampling.temp = 0.0f;
                busy_task.tokens.insert(doc_prefix);
                busy_rd.post_task(std::move(busy_task));
                if (entered_save.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
                    release_slot.set_value();
                    rst_srv.stop();
                    REQUIRE(false, "Scenario 14E slot did not reach the snapshot-save barrier");
                }
                rst_srv.ctx.set_kv_diag_log_cb({});

                const auto reset_start = std::chrono::steady_clock::now();
                const auto reset_deadline = reset_start + std::chrono::milliseconds(500);
                const auto res_timeout = rst_srv.ctx.reset_conversation(
                    0, 0, /*wait_if_busy=*/true, {}, reset_deadline);
                const auto reset_end = std::chrono::steady_clock::now();
                CHECK_MSG(!res_timeout.ok && !res_timeout.skipped_busy,
                          "Scenario 14E busy reset_conversation must time out with ok=false");
                CHECK_MSG(reset_end >= reset_deadline && reset_end - reset_start < std::chrono::seconds(2),
                          "Scenario 14E reset honors the 500 ms deadline without waiting for a response poll");

                // reset_conversation posts its task before it calls should_stop.
                bool resume_signaled = false;
                const auto res_nonwait = rst_srv.ctx.reset_conversation(
                    0, 0, /*wait_if_busy=*/false, [&]() {
                        if (!resume_signaled) {
                            resume_signaled = true;
                            release_slot.set_value();
                        }
                        return false;
                    });
                CHECK_MSG(!res_nonwait.ok && res_nonwait.skipped_busy,
                          "Scenario 14E non-waiting reset while busy reports skipped_busy=true");

                auto busy_final = busy_rd.next([]() { return false; }, 10);
                REQUIRE(dynamic_cast<server_task_result_cmpl_final *>(busy_final.get()) != nullptr,
                        "Scenario 14E active request finishes after busy reset probe");
                rst_srv.ctx.clear_kv_snapshots();

                // Retry after the busy slot drains and verify all hybrid state is cleared.
                const auto dl2 = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
                const auto res_ok = rst_srv.ctx.reset_conversation(
                    0, 0, /*wait_if_busy=*/true, {}, dl2);
                CHECK_MSG(res_ok.ok, "Scenario 14E retry reset_conversation after drain must succeed");
                llama_context * rctx = rst_srv.ctx.get_llama_context();
                REQUIRE(rctx != nullptr, "Scenario 14E get_llama_context non-null");
                CHECK_MSG(llama_memory_seq_pos_max(llama_get_memory(rctx), 0) == -1,
                          "Scenario 14E Qwen4 hybrid KV+GDN cleared after successful retry reset");
                const auto r_after = run_completion(rst_srv.ctx, doc_plus_q2, kPredict, /*cache_prompt=*/true);
                sync_server_idle(rst_srv.ctx);
                CHECK_MSG(r_after.n_prompt_tokens_cache == 0 && r_after.tokens == ref_q2_tokens,
                          "Scenario 14E post-reset completion prefills cleanly and matches bit-exact greedy");
                rst_srv.stop();
            }

            std::printf("[Scenario 14] PASS: exact-length restart reuse, non-PART draft crash guard, strict-prefix diagnostics & busy reset_conversation\n");
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();
    std::printf("test-server-kv-snapshot: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
