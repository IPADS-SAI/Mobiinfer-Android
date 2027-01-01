// Regression test: a persisted session KV snapshot must not be restored after the
// model's weights change in place (same path, architecture, shape and file size,
// e.g. an in-app model/expert bundle update). Before the fix the snapshot key
// identified the model only by path + shape, so stale KV was reused silently.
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

// mode 0: weights replaced between runs (in-app update, then restart)
// mode 1: weights replaced by rename while v1 is still loaded, before v1's snapshot is saved
// mode 2: control, weights unchanged: the snapshot must still be reused
static int run_scenario(const std::filesystem::path & dir, int mode) {
    std::filesystem::create_directories(dir);
    const std::string model_path = (dir / "model.gguf").string();
    const std::string snap_dir   = (dir / "kv_snapshots").string();
    const auto doc  = make_prompt(96, 1);
    const auto q2   = make_prompt(16, 11);
    const auto full = concat_tokens(doc, q2);
    const std::vector<std::string> args = {
        "llama-server", "-m", model_path, "-c", "512", "--parallel", "1",
        "-b", "128", "-ub", "128", "-fa", "on", "--no-warmup", "-ngl", "0", "-t", "2",
    };
    auto write_v2 = [&]() {
        const std::string tmp_path = (dir / "model.gguf.new").string();
        write_synthetic_qwen4_hybrid_gguf(tmp_path, 512, /*seed=*/9090);
        std::filesystem::rename(tmp_path, model_path);
    };
    int rc = 0;
    write_synthetic_qwen4_hybrid_gguf(model_path, 512, /*seed=*/2026);
    const auto size_v1 = std::filesystem::file_size(model_path);
    {
        server_harness srv;
        REQUIRE(srv.start(args), "v1 start");
        srv.ctx.configure_kv_snapshot_store(snap_dir, true, 64ull << 20, 8u, 64u);
        if (mode == 1) {
            write_v2();
        }
        run_completion(srv.ctx, doc, 4, /*cache_prompt=*/true);
        sync_server_idle(srv.ctx);
        if (srv.ctx.get_kv_snapshot_stats().entry_count == 0) {
            std::fprintf(stderr, "mode %d: v1 did not persist a snapshot; test would be vacuous\n", mode);
            rc = 3;
        }
    }
    if (mode == 0) {
        write_v2();
    }
    std::printf("mode %d: model file size v1=%llu now=%llu\n", mode,
                (unsigned long long) size_v1, (unsigned long long) std::filesystem::file_size(model_path));
    llama_tokens ref;
    {
        server_harness srv;
        REQUIRE(srv.start(args), "ref start");
        ref = run_completion(srv.ctx, full, 8, false).tokens;
    }
    {
        server_harness srv;
        REQUIRE(srv.start(args), "restart");
        srv.ctx.configure_kv_snapshot_store(snap_dir, true, 64ull << 20, 8u, 64u);
        const auto r = run_completion(srv.ctx, full, 8, /*cache_prompt=*/false);
        sync_server_idle(srv.ctx);
        const auto st = srv.ctx.get_kv_snapshot_stats();
        std::printf("mode %d: snapshot hits=%llu n_prompt_tokens_cache=%d output %s fresh prefill\n", mode,
                    (unsigned long long) st.hits, r.n_prompt_tokens_cache, r.tokens == ref ? "==" : "!=");
        if (mode == 2) {
            if (st.hits == 0) {
                std::printf("FAIL: unchanged weights but the snapshot was not reused\n");
                rc = 1;
            }
        } else if (st.hits > 0 || r.tokens != ref) {
            std::printf("FAIL: a KV snapshot of the old weights was restored into the updated model\n");
            rc = 1;
        }
        if (r.tokens != ref) {
            rc = 1;
        }
    }
    return rc;
}

int main() {
    ggml_backend_load_all();
    llama_backend_init();
    temp_dir_guard tmp("test-kv-snapshot-stale-weights");
    int rc = 0;
    try {
        for (int mode : {0, 1, 2}) {
            const int r = run_scenario(tmp.path / ("mode" + std::to_string(mode)), mode);
            rc = rc ? rc : r;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        rc = 2;
    }
    std::printf("test-server-kv-snapshot-stale-weights: %s\n", rc == 0 ? "PASS" : "FAIL");
    llama_backend_free();
    return rc;
}
