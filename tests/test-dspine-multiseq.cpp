// Host C++ unit & server integration tests for multi-concurrency draft-dspine fixes:
//   1. Multi-stream target KV cache (`kv_unified=false`, `n_seq_max=4`) in `llama_kv_cache` + `dspine.cpp`:
//      - `get_seq_stream(seq_id)` returns stream `s` for `kv_unified=false` and `0` for `kv_unified=true`
//        (plus safe 0 fallback on out-of-range seq_id).
//      - `k_raw` / `v_raw` views span all `kv_alloc * n_stream` cells (for BOTH `v_trans=false` and `v_trans=true`)
//        and `qsa_sel_slots` are offset by `get_seq_stream(seq_id) * kv_alloc` on BOTH implicit `get_seq_cells()`
//        and explicit `qsa_sel_slots` paths.
//      - `seq_id = 1..3` match independent single-stream golden outputs (`cosine_sim > 0.9999`, identical tokens)
//        and do NOT read stream 0's KV cache.
//      - `LLAMA_KV_PAGED=1` multi-stream growth (`kv_alloc` 256 -> 512) cleanly invalidates DSpine2's graph cache
//        via `tgt_kv_gen` / `tgt_kv_alloc` / `tgt_kv_n_stream` with exact post-growth parity.
//   2. Multi-slot deferred `common_speculative_process_rows()` in `tools/server/server-context.cpp`:
//      - Direct `common_speculative` test verifying `can_defer_process() == true`, `tail_rows == 0` when `n_seq > 1`,
//        and deferred accepted-row processing prevents rejected draft rows from polluting `seq_states[sid]`.
//      - Real loopback HTTP `server_context` E2E tests (`--parallel 1` vs `--parallel 2` / `--parallel 4`,
//        both `--no-kv-unified` and `--kv-unified`, plus staggered mixed spec+prefill batches and process-failure
//        no-hang recovery) verifying exact greedy output & acceptance parity.

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "log.h"
#include "server-common.h"
#include "server-context.h"
#include "server-http.h"
#include "speculative.h"

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model-saver.h"
#include "../src/llama-model.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

struct ScopedEnv {
    std::string key;
    bool        had_prev = false;
    std::string prev;

    ScopedEnv(const char * k, const char * v) : key(k) {
        const char * old = std::getenv(k);
        if (old != nullptr) {
            had_prev = true;
            prev = old;
        }
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedEnv() {
        if (had_prev) {
            setenv(key.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

struct TempDirGuard {
    std::string path;

    explicit TempDirGuard(const std::string & p) : path(p) {
        ::mkdir(path.c_str(), 0755);
    }

    static void remove_recursive(const std::string & dir) {
        DIR * d = ::opendir(dir.c_str());
        if (!d) {
            std::remove(dir.c_str());
            return;
        }
        while (struct dirent * ent = ::readdir(d)) {
            if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            const std::string child = dir + "/" + ent->d_name;
            struct stat st{};
            if (::lstat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                remove_recursive(child);
            } else {
                std::remove(child.c_str());
            }
        }
        ::closedir(d);
        ::rmdir(dir.c_str());
    }

    ~TempDirGuard() {
        if (!path.empty()) {
            remove_recursive(path);
        }
    }
};

static bool silent_progress(float, void *) { return true; }

static void populate_spm_vocab(gguf_context * gguf, llama_model_saver & ms) {
    constexpr size_t kVocabSize = 128;

    ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(kVocabSize));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));

    std::vector<std::string>  tok_strs(kVocabSize);
    std::vector<const char *> tok_ptrs(kVocabSize);
    std::vector<float>        tok_scores(kVocabSize, 0.0f);
    std::vector<int32_t>      tok_types(kVocabSize, 1);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    tok_strs[3] = "\xe2\x96\x81";

    for (int ch = 33; ch <= 126; ++ch) {
        tok_strs[static_cast<size_t>(4 + (ch - 33))] = std::string(1, static_cast<char>(ch));
    }
    tok_strs[98] = "\n";

    static const char * kExtraTokens[29] = {
        "<|im_start|>", "<|im_end|>", "user", "assistant", "system",
        "hello", "world", "alpha", "beta", "gamma",
        "delta", "turn", "cache", "prefix", "paged",
        "spec", "smoke", "token", "query", "reply",
        "context", "memory", "server", "client", "status",
        "health", "<think>", "</think>", "tool",
    };
    for (size_t i = 0; i < 29; ++i) {
        tok_strs[99 + i]   = kExtraTokens[i];
        tok_scores[99 + i] = 1.0f;
    }
    tok_types[99]  = 3;
    tok_types[100] = 3;
    tok_types[125] = 3;
    tok_types[126] = 3;

    for (size_t i = 0; i < kVocabSize; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }

    gguf_set_arr_str(gguf,  "tokenizer.ggml.tokens",     tok_ptrs.data(),   tok_ptrs.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  tok_types.size());
}

static void set_qwen4_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen((uint32_t) (hasher(tensor->name) + *(const size_t *) userdata));
    // Distinct well-separated weights so greedy argmax logits have wide margins across batch sizes.
    std::normal_distribution<float> dis(0.0f, 8.0e-2f);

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

static llama_model_ptr build_and_save_synth_qwen4(const std::string & path, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());

    const uint32_t n_embd      = 2048;
    const uint32_t n_layer     = 8;
    const uint32_t n_head      = 8;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = 256;
    const uint32_t n_ff        = 64;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(2048));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      uint32_t(4)); // layers 3, 7 are full-attn QSA
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         uint32_t(64));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({16, 16, 16, 16}));
    populate_spm_vocab(gguf.get(), ms);

    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       uint32_t(4));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(16));
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    comp_ratios[3] = 4;
    comp_ratios[7] = 4;
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
    ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(1));

    // Match DSpine2 GDN state shape: [128, 128, 32]
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, uint32_t(32));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     uint32_t(4096));
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(16));

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mp.devices = devs;

    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_qwen4_tensor_data, &seed, mp));
    CHECK(model != nullptr);
    llama_model_save_to_file(model.get(), path.c_str());
    return model;
}

struct gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params p = { 64 * 1024 * 1024, nullptr, /*no_alloc=*/ true };
        gctx = ggml_init(p);
    }
    ~gguf_builder() {
        if (ctx)  gguf_free(ctx);
        if (gctx) ggml_free(gctx);
    }

    ggml_tensor * add_f32(const char * name, std::initializer_list<int64_t> ne, const std::vector<float> & vals) {
        int64_t dims[4] = { 1, 1, 1, 1 };
        int nd = 0;
        for (int64_t d : ne) dims[nd++] = d;
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, nd, dims);
        ggml_set_name(t, name);
        CHECK((int64_t) vals.size() == ggml_nelements(t));
        storage.emplace_back(ggml_nbytes(t));
        std::memcpy(storage.back().data(), vals.data(), ggml_nbytes(t));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
        return t;
    }

    ggml_tensor * add_i32(const char * name, std::initializer_list<int64_t> ne, const std::vector<int32_t> & vals) {
        int64_t dims[4] = { 1, 1, 1, 1 };
        int nd = 0;
        for (int64_t d : ne) dims[nd++] = d;
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_I32, nd, dims);
        ggml_set_name(t, name);
        CHECK((int64_t) vals.size() == ggml_nelements(t));
        storage.emplace_back(ggml_nbytes(t));
        std::memcpy(storage.back().data(), vals.data(), ggml_nbytes(t));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
        return t;
    }

    void write(const std::string & path) {
        CHECK(gguf_write_to_file(ctx, path.c_str(), /*only_meta=*/ false));
    }
};

enum synth_dspine_variant {
    SYNTH_DSPINE_BASE = 0,
    SYNTH_DSPINE_SELECTOR = 1,
    SYNTH_DSPINE_MINIMAL_SPINE_TAIL = 2,
    SYNTH_DSPINE_MINITAIL_GRU = 3,
    SYNTH_DSPINE_FULL_BRIDGE_TAIL_PFX = 4,
};

static void write_synth_dspine_gguf(
        const std::string & path,
        uint32_t seed,
        synth_dspine_variant variant = SYNTH_DSPINE_BASE) {
    const bool use_selector    = (variant == SYNTH_DSPINE_SELECTOR);
    const bool use_min_spine   = (variant == SYNTH_DSPINE_MINIMAL_SPINE_TAIL);
    const bool use_minitail    = (variant == SYNTH_DSPINE_MINITAIL_GRU);
    const bool use_full_bridge = (variant == SYNTH_DSPINE_FULL_BRIDGE_TAIL_PFX);

    const int32_t n_layer   = use_full_bridge ? 3 : 2;
    constexpr int32_t H         = 2048;
    constexpr int32_t n_ff      = 128;
    constexpr int32_t n_head    = 16;
    constexpr int32_t n_head_kv = 2;
    constexpr int32_t n_hd      = 256;
    constexpr int32_t B         = 7;
    constexpr int32_t n_vocab   = 128;
    constexpr int32_t n_sl      = 64;
    constexpr int32_t d_mt      = 64;

    const std::vector<int32_t> qsa_layers = use_full_bridge ? std::vector<int32_t>{ 3, 7, 7 } : std::vector<int32_t>{ 3, 7 };
    const std::vector<int32_t> gdn_layers = use_full_bridge ? std::vector<int32_t>{ 2, 6, 6 } : std::vector<int32_t>{ 2, 6 };
    const std::vector<int32_t> gdn_modes  = use_full_bridge
            ? std::vector<int32_t>{ 0, 1, 2 }
            : (use_min_spine ? std::vector<int32_t>{ 1, 2 } : std::vector<int32_t>{ 0, 2 });
    const uint32_t n_bridge_hops = use_full_bridge ? 2u : (use_min_spine ? 1u : 0u);
    const bool has_bridge_tail   = use_min_spine || use_full_bridge;

    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "dspine");
    gguf_set_val_str(b.ctx, "general.name", "test-dspine-multiseq");
    gguf_set_val_u32(b.ctx, "dspine.context_length", 2048);
    gguf_set_val_u32(b.ctx, "dspine.embedding_length", H);
    gguf_set_val_u32(b.ctx, "dspine.block_count", (uint32_t) n_layer);
    gguf_set_val_u32(b.ctx, "dspine.feed_forward_length", n_ff);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count", n_head);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(b.ctx, "dspine.attention.key_length", n_hd);
    gguf_set_val_u32(b.ctx, "dspine.attention.value_length", n_hd);
    gguf_set_val_u32(b.ctx, "dspine.rope.dimension_count", 64);
    gguf_set_val_f32(b.ctx, "dspine.rope.freq_base", 10000000.0f);
    gguf_set_val_f32(b.ctx, "dspine.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_u32(b.ctx, "dspine.block_size", B + 1);
    gguf_set_val_u32(b.ctx, "dspine.conv_kernel_size", 2);
    gguf_set_val_u32(b.ctx, "dspine.conv_group_size", 16);
    gguf_set_val_u32(b.ctx, "dspine.bridge.hops", n_bridge_hops);
    gguf_set_val_u32(b.ctx, "dspine.tail.steps",  has_bridge_tail ? (uint32_t) B : 0u);
    gguf_set_val_u32(b.ctx, "dspine.aux_fusion_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.ctx_slot_rank", 64);
    gguf_set_val_u32(b.ctx, "dspine.k_sel", 1024);
    gguf_set_val_u32(b.ctx, "dspine.w_loc", 256);
    if (use_selector) {
        gguf_set_val_u32(b.ctx, "dspine.selector_rank", 64);
        gguf_set_val_u32(b.ctx, "dspine.selector.top_k", 16);
    }
    if (use_minitail) {
        gguf_set_val_str(b.ctx, "dspine.minitail.type", "gru");
        gguf_set_val_u32(b.ctx, "dspine.minitail.dim", (uint32_t) d_mt);
        gguf_set_val_u32(b.ctx, "dspine.minitail.top_k", 16);
    }
    if (has_bridge_tail) {
        gguf_set_val_u32(b.ctx, "dspine.qsp_core_k", 32);
        gguf_set_val_u32(b.ctx, "dspine.qsp_num_clusters", 4);
        gguf_set_val_u32(b.ctx, "dspine.qsp_cluster_cap", 8);
        gguf_set_val_u32(b.ctx, "dspine.qsp_top_clusters", 2);
        gguf_set_val_u32(b.ctx, "dspine.qsp_translator_rank", 32);
        gguf_set_val_u32(b.ctx, "dspine.qsp_spine_dim", 128);
        gguf_set_val_u32(b.ctx, "dspine.qsp_num_heads", 4);
        gguf_set_val_u32(b.ctx, "dspine.tail_intermediate_size", 128);
        gguf_set_val_u32(b.ctx, "dspine.tail_num_heads", 8);
        gguf_set_val_u32(b.ctx, "dspine.pass1_topk_cand", 32);
    }

    const int32_t tgt_lids[5] = { 0, 1, 2, 4, 5 };
    gguf_set_arr_data(b.ctx, "dspine.target_layers",     GGUF_TYPE_INT32, tgt_lids, 5);
    gguf_set_arr_data(b.ctx, "dspine.qsa_target_layers", GGUF_TYPE_INT32, qsa_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_target_layers", GGUF_TYPE_INT32, gdn_layers.data(), n_layer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_modes",         GGUF_TYPE_INT32, gdn_modes.data(), n_layer);

    {
        llama_model_saver ms_tok(LLM_ARCH_DSPINE, b.ctx);
        populate_spm_vocab(b.ctx, ms_tok);
    }

    std::mt19937 gen(seed);
    auto rvec = [&](int64_t n, float stdv = 0.04f) {
        std::normal_distribution<float> d(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = d(gen);
        return v;
    };

    if (!has_bridge_tail) {
        std::vector<int32_t> sl_ids(n_sl);
        for (int32_t i = 0; i < n_sl; ++i) sl_ids[i] = (i * 2) % n_vocab;
        b.add_i32("dspine_shortlist.ids", { n_sl }, sl_ids);
        b.add_f32("output.weight", { H, n_sl }, rvec((int64_t) H * n_sl, 0.12f));
    }
    if (use_selector) {
        b.add_f32("selector_predecessor.weight", { 64, n_vocab }, rvec(64LL * n_vocab, 0.15f));
        b.add_f32("selector_successor.weight",   { 64, n_vocab }, rvec(64LL * n_vocab, 0.15f));
        b.add_f32("selector_hidden.weight",      { H, 64 },       rvec((int64_t) H * 64, 0.08f));
        b.add_f32("selector_decay_logit",        { 64 },          rvec(64, 0.5f));
    }
    if (use_minitail) {
        b.add_f32("minitail.h_proj.weight",   { H, d_mt },        rvec((int64_t) H * d_mt, 0.08f));
        b.add_f32("minitail.emb_proj.weight", { H, d_mt },        rvec((int64_t) H * d_mt, 0.12f));
        b.add_f32("minitail.in_norm.weight",  { d_mt },           std::vector<float>(d_mt, 1.0f));
        b.add_f32("minitail.gru_ih.weight",   { d_mt, 3 * d_mt }, rvec((int64_t) d_mt * 3 * d_mt, 0.10f));
        b.add_f32("minitail.gru_ih.bias",     { 3 * d_mt },       rvec(3LL * d_mt, 0.05f));
        b.add_f32("minitail.gru_hh.weight",   { d_mt, 3 * d_mt }, rvec((int64_t) d_mt * 3 * d_mt, 0.10f));
        b.add_f32("minitail.gru_hh.bias",     { 3 * d_mt },       rvec(3LL * d_mt, 0.05f));
        b.add_f32("minitail.out_norm.weight", { d_mt },           std::vector<float>(d_mt, 1.0f));
        b.add_f32("minitail.out_proj.weight", { d_mt, H },        rvec((int64_t) d_mt * H, 0.08f));
        b.add_f32("minitail.alpha",           { 1 },              { 0.5f });
    }

    b.add_f32("aux_fusion_norm.weight",   { H, 5 },         std::vector<float>(5 * H, 1.0f));
    b.add_f32("aux_fusion_down.weight",   { 5 * H, 64 },    rvec(5LL * H * 64));
    b.add_f32("aux_fusion_up.weight",     { 64, H },        rvec(64LL * H));
    b.add_f32("mtp_slot0_enorm.weight",   { H },            std::vector<float>(H, 1.0f));
    b.add_f32("mtp_slot0_hnorm.weight",   { H },            std::vector<float>(H, 1.0f));
    b.add_f32("mtp_slot0_eh_proj.weight", { 2 * H, H },     rvec(2LL * H * H));
    b.add_f32("mtp_slot0_gate",           { H },            std::vector<float>(H, 0.5f));
    b.add_f32("slot_init_enorm.weight",   { H },            std::vector<float>(H, 1.0f));
    b.add_f32("slot_init_hnorm.weight",   { H },            std::vector<float>(H, 1.0f));
    b.add_f32("slot_init_down.weight",    { 2 * H, 6 * 64 }, rvec(2LL * H * 6 * 64));
    b.add_f32("slot_init_up.weight",      { 64, H, 6 },     rvec(64LL * H * 6));
    b.add_f32("slot_init_embed",          { H, 6 },         rvec(6LL * H, 0.15f));
    b.add_f32("fc.weight",                { 6 * H, H },     rvec(6LL * H * H));
    b.add_f32("enc.output_norm.weight",   { H },            std::vector<float>(H, 1.0f));
    b.add_f32("layer_fusion_weights",     { 6, n_layer },   rvec(6LL * n_layer, 0.2f));
    b.add_f32("output_norm.weight",       { H },            std::vector<float>(H, 1.0f));

    for (int i = 0; i < n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        b.add_f32((p + "attn_norm.weight").c_str(),       { H },       std::vector<float>(H, 1.0f));
        b.add_f32((p + "ffn_norm.weight").c_str(),        { H },       std::vector<float>(H, 1.0f));
        b.add_f32((p + "ctx_inject_proj.weight").c_str(), { H, H },    rvec((int64_t) H * H));
        b.add_f32((p + "ctx_inject_gate").c_str(),        { H },       std::vector<float>(H, 0.25f));
        b.add_f32((p + "attn_conv_base").c_str(),         { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "attn_conv_proj.weight").c_str(),  { H, 512 },  rvec((int64_t) H * 512));
        b.add_f32((p + "ffn_conv_base").c_str(),          { H, 2, 2 }, rvec(4LL * H, 0.5f));
        b.add_f32((p + "ffn_conv_proj.weight").c_str(),   { H, 512 },  rvec((int64_t) H * 512));

        // Strong QSA weights so reading the wrong KV stream immediately diverges h_raw & logits!
        b.add_f32((p + "attn_q.weight").c_str(),      { H, n_head * n_hd * 2 }, rvec((int64_t) H * n_head * n_hd * 2, 0.05f));
        b.add_f32((p + "attn_k.weight").c_str(),      { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.05f));
        b.add_f32((p + "attn_v.weight").c_str(),      { H, n_head_kv * n_hd },  rvec((int64_t) H * n_head_kv * n_hd, 0.05f));
        b.add_f32((p + "attn_output.weight").c_str(), { n_head * n_hd, H },     rvec((int64_t) n_head * n_hd * H, 0.05f));
        b.add_f32((p + "attn_q_norm.weight").c_str(), { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_k_norm.weight").c_str(), { n_hd }, std::vector<float>(n_hd, 1.0f));
        b.add_f32((p + "attn_sinks.weight").c_str(),  { n_head }, std::vector<float>(n_head, -1.5f));

        auto qs = rvec(n_hd * n_head, 0.25f);
        for (float & x : qs) x += 1.0f;
        b.add_f32((p + "qsa_q_scale").c_str(), { n_hd, n_head }, qs);

        b.add_f32((p + "qsa_oadapt_down.weight").c_str(), { H, 256 }, rvec((int64_t) H * 256));
        b.add_f32((p + "qsa_oadapt_up.weight").c_str(),   { 256, H }, rvec(256LL * H));
        b.add_f32((p + "ffn_gate.weight").c_str(),        { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_up.weight").c_str(),          { H, n_ff }, rvec((int64_t) H * n_ff));
        b.add_f32((p + "ffn_down.weight").c_str(),        { n_ff, H }, rvec((int64_t) n_ff * H));

        if (gdn_modes[i] > 0) {
            b.add_f32((p + "gdn_q_proj.weight").c_str(),    { H, 2048 }, rvec((int64_t) H * 2048, 0.02f));
            b.add_f32((p + "gdn_conv_q").c_str(),           { 4, 2048 }, rvec(4LL * 2048, 0.2f));
            b.add_f32((p + "gdn_in_proj_z.weight").c_str(), { H, 4096 }, rvec((int64_t) H * 4096, 0.02f));
            b.add_f32((p + "gdn_norm.weight").c_str(),      { 128 },     std::vector<float>(128, 1.0f));
            b.add_f32((p + "gdn_out_proj.weight").c_str(),  { 4096, H }, rvec(4096LL * H, 0.02f));
            if (gdn_modes[i] == 2) {
                b.add_f32((p + "gdn_kv_proj.weight").c_str(),   { H, 6144 }, rvec((int64_t) H * 6144, 0.02f));
                b.add_f32((p + "gdn_conv_kv").c_str(),          { 4, 6144 }, rvec(4LL * 6144, 0.2f));
                b.add_f32((p + "gdn_in_proj_a.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
                b.add_f32((p + "gdn_in_proj_b.weight").c_str(), { H, 32 },   rvec((int64_t) H * 32, 0.02f));
                b.add_f32((p + "gdn_dt_bias").c_str(),          { 32 },      std::vector<float>(32, 0.0f));
                b.add_f32((p + "gdn_a").c_str(),                { 32 },      std::vector<float>(32, -0.5f));
            }
            b.add_f32((p + "clsm_base_scale").c_str(),      { H },       std::vector<float>(H, 0.25f));
            if (!use_min_spine) {
                b.add_f32((p + "clsm_h_down.weight").c_str(),   { H, 128 },  rvec((int64_t) H * 128));
                b.add_f32((p + "clsm_s_down.weight").c_str(),   { 32, 128 }, rvec(32LL * 128, 0.25f));
                b.add_f32((p + "clsm_s_down.bias").c_str(),     { 128 },     std::vector<float>(128, 0.0f));
                b.add_f32((p + "clsm_gate_up.weight").c_str(),  { 128, H },  rvec(128LL * H, 0.15f));
            }
        }
        if ((use_min_spine && i == 1) || (use_full_bridge && i < (int) n_bridge_hops)) {
            b.add_f32((p + "bridge_read_norm.weight").c_str(),  { H },      std::vector<float>(H, 1.0f));
            b.add_f32((p + "bridge_read_gate.weight").c_str(),  { H, 32 },  rvec((int64_t) H * 32, 0.04f));
            b.add_f32((p + "bridge_read_down.weight").c_str(),  { H, 32 },  rvec((int64_t) H * 32, 0.04f));
            b.add_f32((p + "bridge_read_up.weight").c_str(),    { 32, H },  rvec(32LL * H, 0.04f));
            b.add_f32((p + "bridge_emb_norm.weight").c_str(),   { H },      std::vector<float>(H, 1.0f));
            b.add_f32((p + "bridge_state_norm.weight").c_str(), { H },      std::vector<float>(H, 1.0f));
            b.add_f32((p + "bridge_write_proj.weight").c_str(), { 128, H }, rvec(128LL * H, 0.04f));
            if (use_full_bridge) {
                b.add_f32((p + "bridge_router.weight").c_str(),    { H, 4 },   rvec((int64_t) H * 4, 0.04f));
                b.add_f32((p + "bridge_ctx_mod.weight").c_str(),   { H, 128 }, rvec((int64_t) H * 128, 0.04f));
                b.add_f32((p + "bridge_steer_e.weight").c_str(),   { H, 128 }, rvec((int64_t) H * 128, 0.04f));
                b.add_f32((p + "bridge_steer_out.weight").c_str(), { 256, H }, rvec(256LL * H, 0.04f));
            }
        }
    }
    if (has_bridge_tail) {
        std::vector<int32_t> core_ids(32);
        for (int32_t i = 0; i < 32; ++i) core_ids[i] = (i * 3) % n_vocab;
        b.add_i32("bridge_core_ids",         { 32 },      core_ids);
        b.add_f32("bridge_pfx_q.weight",     { H, 128 },  rvec((int64_t) H * 128, 0.04f));
        b.add_f32("bridge_pfx_k.weight",     { H, 128 },  rvec((int64_t) H * 128, 0.04f));
        b.add_f32("bridge_pfx_v.weight",     { H, 128 },  rvec((int64_t) H * 128, 0.04f));
        b.add_f32("bridge_raw_inv_temp",     { (int64_t) n_bridge_hops }, std::vector<float>(n_bridge_hops, 0.3f));
        b.add_f32("bridge_read_res_scales",  { (int64_t) n_bridge_hops }, std::vector<float>(n_bridge_hops, 0.5f));
        b.add_f32("bridge_write_scales",     { (int64_t) n_bridge_hops }, std::vector<float>(n_bridge_hops, 0.3f));

        if (use_full_bridge) {
            std::vector<int32_t> cl_toks(8 * 4);
            std::vector<float>   cl_mask(8 * 4, 0.0f);
            for (int32_t c = 0; c < 4; ++c) {
                for (int32_t k = 0; k < 8; ++k) {
                    cl_toks[(size_t) (c * 8 + k)] = (1 + c * 17 + k * 5) % n_vocab;
                    if (k == 7) cl_mask[(size_t) (c * 8 + k)] = -1.0e4f;
                }
            }
            b.add_i32("bridge_cluster_tok_ids",    { 8, 4 }, cl_toks);
            b.add_f32("bridge_cluster_novel_mask", { 8, 4 }, cl_mask);
            b.add_f32("bridge_adj_v.weight",       { H, 128 }, rvec((int64_t) H * 128, 0.04f));
            b.add_f32("bridge_gate_q.weight",      { H, 128 }, rvec((int64_t) H * 128, 0.04f));
            b.add_f32("bridge_gate_e.weight",      { H, 128 }, rvec((int64_t) H * 128, 0.04f));
            b.add_f32("bridge_gate_biases",        { 128, (int64_t) n_bridge_hops }, rvec(128LL * n_bridge_hops, 0.1f));
            if (n_bridge_hops > 1) {
                b.add_f32("bridge_rec_gate_biases", { 128, (int64_t) (n_bridge_hops - 1) },
                        rvec(128LL * (n_bridge_hops - 1), 0.1f));
            }
            b.add_f32("bridge_steer_scales",      { (int64_t) n_bridge_hops }, std::vector<float>(n_bridge_hops, 0.25f));
            b.add_f32("bridge_innov_norm.weight", { H },      std::vector<float>(H, 1.0f));
            b.add_f32("bridge_spine_norm.weight", { 128 },    std::vector<float>(128, 1.0f));
            b.add_f32("bridge_innov_down.weight", { H + 128, 32 }, rvec((int64_t) (H + 128) * 32, 0.04f));
            b.add_f32("bridge_innov_up.weight",   { 32, H },  rvec(32LL * H, 0.04f));
        }

        const int64_t tail_in_dim = use_full_bridge ? (3 * H) : (2 * H);
        b.add_f32("tail_h_norm.weight",      { H },                std::vector<float>(H, 1.0f));
        b.add_f32("tail_embed_norm.weight",  { H },                std::vector<float>(H, 1.0f));
        if (use_full_bridge) {
            b.add_f32("tail_lm_norm.weight", { H },                std::vector<float>(H, 1.0f));
        }
        b.add_f32("tail_gate_proj.weight",   { tail_in_dim, 128 }, rvec(tail_in_dim * 128, 0.04f));
        b.add_f32("tail_up_proj.weight",     { tail_in_dim, 128 }, rvec(tail_in_dim * 128, 0.04f));
        b.add_f32("tail_down_proj.weight",   { 128, H },           rvec(128LL * H, 0.04f));
        if (use_full_bridge) {
            b.add_f32("tail_pfx_norm.weight", { H },    std::vector<float>(H, 1.0f));
            b.add_f32("tail_pfx_q.weight",    { H, H }, rvec((int64_t) H * H, 0.03f));
            b.add_f32("tail_pfx_k.weight",    { H, H }, rvec((int64_t) H * H, 0.03f));
            b.add_f32("tail_pfx_v.weight",    { H, H }, rvec((int64_t) H * H, 0.03f));
            b.add_f32("tail_pfx_o.weight",    { H, H }, rvec((int64_t) H * H, 0.03f));
        }
    }
    b.write(path);
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

struct dspine_out {
    std::vector<llama_token> tokens;
    std::vector<float>       h_raw;
    std::vector<float>       p1_logits;
};

static dspine_out run_dspine_step(
        llama_context * ctx_dft,
        llama_seq_id    seq_id,
        llama_token     anc_tok,
        int32_t         anc_pos,
        const std::vector<float> & h_prev,
        const std::vector<float> & aux_prev,
        const std::vector<float> & bnd34,
        const std::vector<float> & bnd38,
        int32_t         explicit_n_kv = -1,
        const int32_t * explicit_slots_0 = nullptr,
        const int32_t * explicit_slots_1 = nullptr) {
    llama_dspine_step_input inp = {};
    inp.anc_tok        = anc_tok;
    inp.anc_pos        = anc_pos;
    inp.seq_id         = seq_id;
    inp.valid_prev     = true;
    inp.h_prev         = h_prev.data();
    inp.aux_prev       = aux_prev.data();
    inp.gdn_bnd_34     = bnd34.data();
    inp.gdn_bnd_38     = bnd38.data();
    inp.gdn_bnd_valid[0] = inp.gdn_bnd_valid[1] = inp.gdn_bnd_valid[2] = 1;
    inp.use_ext_clsm   = false;
    inp.qsa_n_kv       = explicit_n_kv;
    if (explicit_n_kv > 0) {
        inp.qsa_sel_slots[0] = explicit_slots_0;
        inp.qsa_sel_slots[1] = explicit_slots_1;
    }
    inp.no_selector    = true;
    inp.capture_debug  = true;

    dspine_out out;
    out.tokens.assign(7, -1);
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, out.tokens.data(), 7) == 7);

    size_t n_h = 0, n_l = 0;
    const float * h_raw = llama_dspine_get_debug_h_raw(ctx_dft, &n_h);
    const float * p1_l  = llama_dspine_get_debug_p1_logits(ctx_dft, &n_l);
    CHECK(h_raw != nullptr && n_h == 7u * 2048u);
    CHECK(p1_l  != nullptr && n_l == 7u * 64u);
    out.h_raw.assign(h_raw, h_raw + n_h);
    out.p1_logits.assign(p1_l, p1_l + n_l);
    return out;
}

static void decode_seq_prompt(llama_context * ctx, llama_seq_id sid, const std::vector<llama_token> & prompt, llama_pos pos0 = 0) {
    const int32_t chunk = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx));
    for (size_t off = 0; off < prompt.size(); off += (size_t) chunk) {
        const size_t n = std::min<size_t>((size_t) chunk, prompt.size() - off);
        llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            common_batch_add(batch, prompt[off + i], pos0 + (llama_pos) (off + i), { sid }, off + i + 1 == prompt.size());
        }
        CHECK(llama_decode(ctx, batch) == 0);
        llama_batch_free(batch);
    }
}

// ---------------------------------------------------------------------------
// Part A: Multi-stream target KV cache (`kv_unified=false` & `true`,
//         `v_trans=false` & `true`, explicit & implicit QSA, paged growth)
// ---------------------------------------------------------------------------
static void test_part_a_multistream_kv(
        const llama_model * model_tgt,
        const llama_model * model_dft) {
    std::printf("[Part A] Multi-stream KV cache & DSpine2 QSA cell offset tests...\n");

    constexpr int64_t H = 2048;
    std::mt19937 gen(9001);
    auto rvec = [&](int64_t n, float stdv = 0.35f) {
        std::normal_distribution<float> d(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = d(gen);
        return v;
    };
    const auto h_prev   = rvec(H);
    const auto aux_prev = rvec(5 * H);
    const auto bnd34    = rvec(3 * H);
    const auto bnd38    = rvec(3 * H);

    const std::vector<std::vector<llama_token>> prompts = {
        { 5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27 },
        { 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62 },
        { 70, 73, 76, 79, 82, 85, 88, 91, 94, 97, 100, 103 },
        { 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126 },
    };
    // Shared anchor so any difference in output across seq_id 0..3 comes PURELY from live target KV + GDN!
    const llama_token shared_anc = 31;
    const int32_t     shared_pos = 12;

    auto compute_single_seq_goldens = [&](bool tgt_fa, int qsa_fa_mode) {
        const std::string fa_str = std::to_string(qsa_fa_mode);
        ScopedEnv e_fa("LLAMA_DSPINE_QSA_FA", fa_str.c_str());

        std::vector<dspine_out> goldens(prompts.size());
        for (size_t s = 0; s < prompts.size(); ++s) {
            llama_context_params ct_p = llama_context_default_params();
            ct_p.n_ctx           = 256;
            ct_p.n_batch         = 64;
            ct_p.n_ubatch        = 64;
            ct_p.n_seq_max       = 1;
            ct_p.kv_unified      = false;
            ct_p.n_threads       = 4;
            ct_p.n_threads_batch = 4;
            ct_p.type_k          = GGML_TYPE_F16;
            ct_p.type_v          = GGML_TYPE_F16;
            ct_p.flash_attn_type = tgt_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
            llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
            CHECK(ctx_tgt != nullptr);
            decode_seq_prompt(ctx_tgt.get(), 0, prompts[s]);

            llama_context_params cd_p = llama_context_default_params();
            cd_p.n_ctx           = 256;
            cd_p.n_batch         = 16;
            cd_p.n_ubatch        = 16;
            cd_p.n_threads       = 4;
            cd_p.n_threads_batch = 4;
            cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cd_p.ctx_other       = ctx_tgt.get();
            llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
            CHECK(ctx_dft != nullptr);
            const bool warmup_ok = llama_dspine_warmup(ctx_dft.get());
        if (!ctx_dft->dspine_step().env_cfg.core_cache_off) {
            CHECK(warmup_ok);
        } else {
            CHECK(ctx_dft->dspine_step().t_lm_core == nullptr && ctx_dft->dspine_step().t_emb_core_t == nullptr);
        }

            goldens[s] = run_dspine_step(ctx_dft.get(), 0, shared_anc, shared_pos, h_prev, aux_prev, bnd34, bnd38);
        }
        return goldens;
    };

    const auto goldens_fa_t_qsa2 = compute_single_seq_goldens(true,  2);
    const auto goldens_fa_t_qsa0 = compute_single_seq_goldens(true,  0);
    const auto goldens_fa_f_qsa2 = compute_single_seq_goldens(false, 2);

    auto verify_multistream_mode = [&](const char * label, bool kv_unified, bool tgt_fa, int qsa_fa_mode,
                                       const std::vector<dspine_out> & goldens) {
        const std::string fa_str = std::to_string(qsa_fa_mode);
        ScopedEnv e_fa("LLAMA_DSPINE_QSA_FA", fa_str.c_str());

        llama_context_params ct_p = llama_context_default_params();
        ct_p.n_ctx           = 1024; // 256 cells per stream when n_seq_max=4, kv_unified=false
        ct_p.n_batch         = 64;
        ct_p.n_ubatch        = 64;
        ct_p.n_seq_max       = 4;
        ct_p.kv_unified      = kv_unified;
        ct_p.n_threads       = 4;
        ct_p.n_threads_batch = 4;
        ct_p.type_k          = GGML_TYPE_F16;
        ct_p.type_v          = GGML_TYPE_F16;
        ct_p.flash_attn_type = tgt_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
        CHECK(ctx_tgt != nullptr);

        auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(ctx_tgt->get_memory());
        CHECK(mem_hyb != nullptr && mem_hyb->get_mem_attn() != nullptr);
        const llama_kv_cache * tgt_kv = mem_hyb->get_mem_attn();

        const uint32_t expected_streams = kv_unified ? 1u : 4u;
        CHECK(tgt_kv->get_n_stream() == expected_streams);
        CHECK(tgt_kv->get_v_trans() == !tgt_fa);
        CHECK(tgt_kv->get_seq_stream(-1) == 0u);
        CHECK(tgt_kv->get_seq_stream(99) == 0u);
        for (llama_seq_id sid = 0; sid < 4; ++sid) {
            CHECK(tgt_kv->get_seq_stream(sid) == (kv_unified ? 0u : (uint32_t) sid));
            decode_seq_prompt(ctx_tgt.get(), sid, prompts[(size_t) sid]);
        }

        llama_context_params cd_p = llama_context_default_params();
        cd_p.n_ctx           = 256;
        cd_p.n_batch         = 16;
        cd_p.n_ubatch        = 16;
        cd_p.n_threads       = 4;
        cd_p.n_threads_batch = 4;
        cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cd_p.ctx_other       = ctx_tgt.get();
        llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
        CHECK(ctx_dft != nullptr);
        const bool warmup_ok = llama_dspine_warmup(ctx_dft.get());
        if (!ctx_dft->dspine_step().env_cfg.core_cache_off) {
            CHECK(warmup_ok);
        } else {
            CHECK(ctx_dft->dspine_step().t_lm_core == nullptr && ctx_dft->dspine_step().t_emb_core_t == nullptr);
        }

        std::vector<dspine_out> got(4);
        for (llama_seq_id sid = 0; sid < 4; ++sid) {
            got[(size_t) sid] = run_dspine_step(ctx_dft.get(), sid, shared_anc, shared_pos, h_prev, aux_prev, bnd34, bnd38);
            const auto & st = ctx_dft->dspine_step();
            CHECK(st.tgt_kv_n_stream == expected_streams);

            const double cos_h = cosine_sim(got[(size_t) sid].h_raw, goldens[(size_t) sid].h_raw);
            const double cos_l = cosine_sim(got[(size_t) sid].p1_logits, goldens[(size_t) sid].p1_logits);
            const float  dh    = max_abs_diff(got[(size_t) sid].h_raw, goldens[(size_t) sid].h_raw);
            CHECK(cos_h > 0.9999);
            CHECK(cos_l > 0.9999);
            CHECK(dh < 5e-3f);
            CHECK(got[(size_t) sid].tokens == goldens[(size_t) sid].tokens);

            // Verify explicit qsa_sel_slots (stream-local cell indices) ALSO offset by stream * kv_alloc!
            std::vector<int32_t> cells;
            tgt_kv->get_seq_cells(sid, cells);
            CHECK(cells.size() == prompts[(size_t) sid].size());
            const auto got_exp = run_dspine_step(
                    ctx_dft.get(), sid, shared_anc, shared_pos, h_prev, aux_prev, bnd34, bnd38,
                    (int32_t) cells.size(), cells.data(), cells.data());
            CHECK(got_exp.tokens == got[(size_t) sid].tokens);
            CHECK(max_abs_diff(got_exp.h_raw, got[(size_t) sid].h_raw) == 0.0f);
            CHECK(max_abs_diff(got_exp.p1_logits, got[(size_t) sid].p1_logits) == 0.0f);
        }

        // Verify streams 1..3 produce genuinely distinct h_raw vs stream 0 (not aliasing stream 0!)
        for (size_t sid = 1; sid < 4; ++sid) {
            const float diff_vs_s0 = max_abs_diff(got[sid].h_raw, got[0].h_raw);
            CHECK(diff_vs_s0 > 1e-2f);
        }

        std::printf("  %s: PASS (4/4 streams match single-seq golden, explicit+implicit QSA exact, distinct from stream 0)\n", label);
    };

    verify_multistream_mode("A1a kv_unified=false v_trans=false QSA_FA=2", false, true,  2, goldens_fa_t_qsa2);
    verify_multistream_mode("A1b kv_unified=false v_trans=false QSA_FA=0", false, true,  0, goldens_fa_t_qsa0);
    verify_multistream_mode("A2  kv_unified=false v_trans=true  QSA_FA=2", false, false, 2, goldens_fa_f_qsa2);
    verify_multistream_mode("A3  kv_unified=true  v_trans=false QSA_FA=2", true,  true,  2, goldens_fa_t_qsa2);

    // Case A4: LLAMA_KV_PAGED=1 multi-stream dynamic page growth (kv_alloc 256 -> 512)
    {
        ScopedEnv e_paged("LLAMA_KV_PAGED", "1");
        ScopedEnv e_fa("LLAMA_DSPINE_QSA_FA", "2");

        llama_context_params ct_p = llama_context_default_params();
        ct_p.n_ctx           = 2048; // 512 logical cells/stream across 4 streams; starts at 1 page (256 cells)
        ct_p.n_batch         = 128;
        ct_p.n_ubatch        = 128;
        ct_p.n_seq_max       = 4;
        ct_p.kv_unified      = false;
        ct_p.n_threads       = 4;
        ct_p.n_threads_batch = 4;
        ct_p.type_k          = GGML_TYPE_F16;
        ct_p.type_v          = GGML_TYPE_F16;
        ct_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
        CHECK(ctx_tgt != nullptr);

        auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(ctx_tgt->get_memory());
        const llama_kv_cache * tgt_kv = mem_hyb->get_mem_attn();
        CHECK(tgt_kv->is_paged());
        CHECK(tgt_kv->get_n_stream() == 4u);
        const uint32_t alloc_before = tgt_kv->get_kv_alloc_size();
        const uint64_t gen_before   = tgt_kv->get_storage_gen();
        CHECK(alloc_before == 256u);

        for (llama_seq_id sid = 0; sid < 4; ++sid) {
            decode_seq_prompt(ctx_tgt.get(), sid, prompts[(size_t) sid]);
        }

        llama_context_params cd_p = llama_context_default_params();
        cd_p.n_ctx           = 512;
        cd_p.n_batch         = 16;
        cd_p.n_ubatch        = 16;
        cd_p.n_threads       = 4;
        cd_p.n_threads_batch = 4;
        cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cd_p.ctx_other       = ctx_tgt.get();
        llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
        CHECK(ctx_dft != nullptr);
        const bool warmup_ok = llama_dspine_warmup(ctx_dft.get());
        if (!ctx_dft->dspine_step().env_cfg.core_cache_off) {
            CHECK(warmup_ok);
        } else {
            CHECK(ctx_dft->dspine_step().t_lm_core == nullptr && ctx_dft->dspine_step().t_emb_core_t == nullptr);
        }

        // Run before growth on stream 2 (caches graph for kv_alloc=256)
        const auto pre_s2 = run_dspine_step(ctx_dft.get(), 2, shared_anc, shared_pos, h_prev, aux_prev, bnd34, bnd38);
        CHECK(ctx_dft->dspine_step().tgt_kv_alloc == 256u);
        CHECK(ctx_dft->dspine_step().tgt_kv_gen   == gen_before);
        CHECK(ctx_dft->dspine_step().tgt_kv_n_stream == 4u);

        // Extend stream 2 past 256 tokens so paged KV resizes (256 -> 512) and bumps storage_gen
        std::vector<llama_token> ext_s2;
        ext_s2.reserve(260);
        for (int i = 0; i < 260; ++i) {
            ext_s2.push_back((llama_token) (10 + (i * 7) % 110));
        }
        decode_seq_prompt(ctx_tgt.get(), 2, ext_s2, (llama_pos) prompts[2].size());

        const uint32_t alloc_after = tgt_kv->get_kv_alloc_size();
        const uint64_t gen_after   = tgt_kv->get_storage_gen();
        CHECK(alloc_after == 512u);
        CHECK(gen_after > gen_before);

        // Run after growth on stream 2 AND stream 1 (must invalidate graph cache cleanly and match single-seq goldens!)
        const auto post_s2 = run_dspine_step(ctx_dft.get(), 2, shared_anc, (int32_t) (prompts[2].size() + ext_s2.size()), h_prev, aux_prev, bnd34, bnd38);
        CHECK(ctx_dft->dspine_step().tgt_kv_alloc == 512u);
        CHECK(ctx_dft->dspine_step().tgt_kv_gen   == gen_after);
        CHECK(ctx_dft->dspine_step().tgt_kv_n_stream == 4u);

        const auto post_s1 = run_dspine_step(ctx_dft.get(), 1, shared_anc, shared_pos, h_prev, aux_prev, bnd34, bnd38);

        // Compare post-growth stream 2 against a clean single-stream golden with the exact same long prompt
        std::vector<llama_token> full_s2 = prompts[2];
        full_s2.insert(full_s2.end(), ext_s2.begin(), ext_s2.end());
        {
            llama_context_params gt_p = llama_context_default_params();
            gt_p.n_ctx           = 512;
            gt_p.n_batch         = 128;
            gt_p.n_ubatch        = 128;
            gt_p.n_seq_max       = 1;
            gt_p.kv_unified      = false;
            gt_p.n_threads       = 4;
            gt_p.n_threads_batch = 4;
            gt_p.type_k          = GGML_TYPE_F16;
            gt_p.type_v          = GGML_TYPE_F16;
            gt_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context_ptr ctx_g(llama_init_from_model(const_cast<llama_model *>(model_tgt), gt_p));
            CHECK(ctx_g != nullptr);
            decode_seq_prompt(ctx_g.get(), 0, full_s2);

            llama_context_params gd_p = cd_p;
            gd_p.ctx_other = ctx_g.get();
            llama_context_ptr ctx_dg(llama_init_from_model(const_cast<llama_model *>(model_dft), gd_p));
            CHECK(ctx_dg != nullptr);
            CHECK(llama_dspine_warmup(ctx_dg.get()));

            const auto gold_s2 = run_dspine_step(ctx_dg.get(), 0, shared_anc, (int32_t) full_s2.size(), h_prev, aux_prev, bnd34, bnd38);
            CHECK(cosine_sim(post_s2.h_raw, gold_s2.h_raw) > 0.9999);
            CHECK(cosine_sim(post_s2.p1_logits, gold_s2.p1_logits) > 0.9999);
            CHECK(post_s2.tokens == gold_s2.tokens);
        }

        // Stream 1 (which did not grow itself) must still match single-seq golden for prompts[1] after resize!
        CHECK(cosine_sim(post_s1.h_raw, goldens_fa_t_qsa2[1].h_raw) > 0.9999);
        CHECK(post_s1.tokens == goldens_fa_t_qsa2[1].tokens);
        CHECK(max_abs_diff(post_s2.h_raw, pre_s2.h_raw) > 1e-2f);

        std::printf("  A4  LLAMA_KV_PAGED=1 multi-stream growth (256->512): PASS (gen %llu->%llu, post-growth parity exact)\n",
                (unsigned long long) gen_before, (unsigned long long) gen_after);
    }
}

// ---------------------------------------------------------------------------
// Part B1: Direct `common_speculative` multi-slot deferred `process_rows`
//          (verifies rejected draft rows do NOT pollute `seq_states[sid]`
//           and `embeddings_layer_inp_tail_rows == 0` for `n_seq > 1`)
// ---------------------------------------------------------------------------
static void test_part_b1_speculative_deferred_rows(
        const llama_model * model_tgt,
        const llama_model * model_dft) {
    std::printf("[Part B1] Direct common_speculative multi-slot deferred process_rows (no rejected-row pollution)...\n");

    ScopedEnv e_rs("LLAMA_QWEN4_RS", "6");
    ScopedEnv e_io("LLAMA_DSPINE_IO_ADAPTIVE", "0");
    ScopedEnv e_conf("LLAMA_DSPINE_CONF_MODE", "off");

    const std::vector<llama_token> p0 = { 5, 9, 13, 17, 21, 25, 29, 33 };
    const std::vector<llama_token> p1 = { 41, 45, 49, 53, 57, 61, 65, 69 };

    // Accepted vs rejected draft tokens for a 2-slot verify step:
    //   slot 0: anchor=37, draft=[39(acc), 41(REJ), 43(REJ)] -> accepted prefix = 2 rows [0, 1]
    //   slot 1: anchor=73, draft=[75(REJ), 77(REJ), 79(REJ)] -> accepted prefix = 1 row  [4]
    const llama_token anc0 = 37, acc0 = 39, rej0a = 41, rej0b = 43, next0 = 51;
    const llama_token anc1 = 73, rej1a = 75, rej1b = 77, rej1c = 79, next1 = 81;

    struct SpecPair {
        // Members destroy in reverse declaration order: spec -> ctx_dft -> ctx_tgt.
        llama_context_ptr      ctx_tgt;
        llama_context_ptr      ctx_dft;
        common_speculative_ptr spec;
    };

    auto make_spec_pair = [&](uint32_t n_seq, bool kv_unified) -> SpecPair {
        llama_context_params ct_p = llama_context_default_params();
        ct_p.n_ctx           = 256 * n_seq;
        ct_p.n_batch         = 64;
        ct_p.n_ubatch        = 64;
        ct_p.n_seq_max       = n_seq;
        ct_p.kv_unified      = kv_unified;
        ct_p.n_threads       = 2;
        ct_p.n_threads_batch = 2;
        ct_p.type_k          = GGML_TYPE_F16;
        ct_p.type_v          = GGML_TYPE_F16;
        ct_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
        CHECK(ctx_tgt != nullptr);

        llama_context_params cd_p = llama_context_default_params();
        cd_p.n_ctx           = 256;
        cd_p.n_batch         = 16;
        cd_p.n_ubatch        = 16;
        cd_p.n_threads       = 2;
        cd_p.n_threads_batch = 2;
        cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cd_p.ctx_other       = ctx_tgt.get();
        llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
        CHECK(ctx_dft != nullptr);

        common_params_speculative sp = {};
        sp.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
        sp.draft.n_max   = 4;
        sp.draft.n_min   = 1;
        sp.draft.p_min   = 0.0f;
        sp.draft.ctx_tgt = ctx_tgt.get();
        sp.draft.ctx_dft = ctx_dft.get();

        common_speculative_ptr spec(common_speculative_init(sp, n_seq));
        CHECK(spec != nullptr);
        CHECK(common_speculative_can_defer_process(spec.get()));
        return SpecPair{ std::move(ctx_tgt), std::move(ctx_dft), std::move(spec) };
    };

    // Single-seq goldens: only accepted tokens are ever decoded & fed to process_rows
    auto run_golden = [&](const std::vector<llama_token> & prompt, const std::vector<llama_token> & acc_rows, llama_token bonus_tok) {
        auto [ctx_tgt, ctx_dft, spec] = make_spec_pair(1, false);
        CHECK(ctx_tgt->get_cparams().embeddings_layer_inp_tail_rows > 0u);

        // Prefill prompt
        llama_batch bp = llama_batch_init((int32_t) prompt.size(), 0, 1);
        for (size_t i = 0; i < prompt.size(); ++i) {
            common_batch_add(bp, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
        }
        CHECK(llama_decode(ctx_tgt.get(), bp) == 0);
        CHECK(common_speculative_process(spec.get(), bp));
        llama_batch_free(bp);
        common_speculative_begin(spec.get(), 0, prompt);

        // Decode ONLY accepted rows
        llama_batch ba = llama_batch_init((int32_t) acc_rows.size(), 0, 1);
        for (size_t i = 0; i < acc_rows.size(); ++i) {
            common_batch_add(ba, acc_rows[i], (llama_pos) (prompt.size() + i), { 0 }, true);
        }
        CHECK(llama_decode(ctx_tgt.get(), ba) == 0);
        CHECK(common_speculative_process(spec.get(), ba));
        llama_batch_free(ba);

        llama_tokens full_prompt = prompt;
        full_prompt.insert(full_prompt.end(), acc_rows.begin(), acc_rows.end());
        llama_tokens draft_out;
        common_speculative_get_draft_params(spec.get(), 0) = {
            /* .drafting = */ true,
            /* .n_max    = */ 4,
            /* .n_past   = */ (int32_t) full_prompt.size(),
            /* .id_last  = */ bonus_tok,
            /* .prompt   = */ &full_prompt,
            /* .result   = */ &draft_out,
        };
        common_speculative_draft(spec.get());
        CHECK(draft_out.size() == 4u);
        return draft_out;
    };

    const auto gold0 = run_golden(p0, { anc0, acc0 }, next0);
    const auto gold1 = run_golden(p1, { anc1 },       next1);

    // Multi-slot (n_seq=2, kv_unified=false): decode combined verify batch WITH rejected rows,
    // then feed ONLY accepted rows via process_rows(sub_batch, src_rows) + seq_rm rejected KV.
    {
        auto [ctx_tgt, ctx_dft, spec] = make_spec_pair(2, false);
        // PR #570 safety invariant: embeddings_layer_inp_tail_rows MUST be 0 when n_seq > 1!
        CHECK(ctx_tgt->get_cparams().embeddings_layer_inp_tail_rows == 0u);
        CHECK(llama_get_embeddings_layer_inp_row_offset(ctx_tgt.get()) == 0u);

        // Prefill both sequences in a combined batch
        llama_batch bp = llama_batch_init((int32_t) (p0.size() + p1.size()), 0, 1);
        for (size_t i = 0; i < p0.size(); ++i) {
            common_batch_add(bp, p0[i], (llama_pos) i, { 0 }, i + 1 == p0.size());
        }
        for (size_t i = 0; i < p1.size(); ++i) {
            common_batch_add(bp, p1[i], (llama_pos) i, { 1 }, i + 1 == p1.size());
        }
        CHECK(llama_decode(ctx_tgt.get(), bp) == 0);
        CHECK(common_speculative_process(spec.get(), bp));
        llama_batch_free(bp);
        common_speculative_begin(spec.get(), 0, p0);
        common_speculative_begin(spec.get(), 1, p1);

        // Combined 2-slot verify batch:
        //   rows [0..3]: seq 0 = [anc0, acc0, rej0a, rej0b]
        //   rows [4..7]: seq 1 = [anc1, rej1a, rej1b, rej1c]
        llama_batch bv = llama_batch_init(8, 0, 1);
        const llama_token s0_toks[4] = { anc0, acc0, rej0a, rej0b };
        const llama_token s1_toks[4] = { anc1, rej1a, rej1b, rej1c };
        for (int k = 0; k < 4; ++k) {
            common_batch_add(bv, s0_toks[k], (llama_pos) (p0.size() + (size_t) k), { 0 }, true);
        }
        for (int k = 0; k < 4; ++k) {
            common_batch_add(bv, s1_toks[k], (llama_pos) (p1.size() + (size_t) k), { 1 }, true);
        }
        CHECK(llama_decode(ctx_tgt.get(), bv) == 0);

        // Deferred per-slot accepted-prefix process_rows() (exact server-context protocol):
        auto process_subset = [&](const std::vector<int32_t> & src_rows) {
            const size_t n = src_rows.size();
            std::vector<llama_token>    toks(n);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_sid(n);
            std::vector<llama_seq_id *> sid(n);
            std::vector<int8_t>         logits(n);
            for (size_t i = 0; i < n; ++i) {
                const int32_t r = src_rows[i];
                toks[i]   = bv.token[r];
                pos[i]    = bv.pos[r];
                n_sid[i]  = bv.n_seq_id[r];
                sid[i]    = bv.seq_id[r];
                logits[i] = bv.logits[r];
            }
            llama_batch sub = {
                (int32_t) n, toks.data(), nullptr, pos.data(), n_sid.data(), sid.data(), logits.data()
            };
            CHECK(common_speculative_process_rows(spec.get(), sub, src_rows.data()));
        };

        process_subset({ 0, 1 }); // seq 0 accepted prefix
        process_subset({ 4 });    // seq 1 accepted prefix
        llama_batch_free(bv);

        // Roll back target KV & GDN RS state past accepted positions (just as server-context does)
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, (llama_pos) (p0.size() + 2), -1));
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 1, (llama_pos) (p1.size() + 1), -1));

        llama_tokens full0 = p0; full0.push_back(anc0); full0.push_back(acc0);
        llama_tokens full1 = p1; full1.push_back(anc1);
        llama_tokens draft0, draft1;
        common_speculative_get_draft_params(spec.get(), 0) = {
            true, 4, (int32_t) full0.size(), next0, &full0, &draft0
        };
        common_speculative_get_draft_params(spec.get(), 1) = {
            true, 4, (int32_t) full1.size(), next1, &full1, &draft1
        };
        common_speculative_draft(spec.get());

        CHECK(draft0 == gold0);
        CHECK(draft1 == gold1);
    }

    std::printf("  Part B1 PASS: tail_rows==0 for n_seq>1, deferred process_rows matches single-seq golden 100%%\n");
}

// ---------------------------------------------------------------------------
// Part B1b: DDTree winning-path `process_rows(batch_acc, path_nodes)`
//           verifies `acc_logits[k] = 1` updates `DFlashSpine` `h_prev`
//           for non-contiguous winning tree branches (regression for
//           `was_tree_verify` `acc_logits[k] = 0` leaving `h_prev` stale).
// ---------------------------------------------------------------------------
static void test_part_b1b_tree_verify_process_rows_logits(
        const llama_model * model_tgt,
        const llama_model * model_dft) {
    std::printf("[Part B1b] Tree-verify winning-path process_rows acc_logits=1 (DFlashSpine h_prev update)...\n");

    ScopedEnv e_rs("LLAMA_QWEN4_RS", "6");
    ScopedEnv e_io("LLAMA_DSPINE_IO_ADAPTIVE", "0");
    ScopedEnv e_conf("LLAMA_DSPINE_CONF_MODE", "off");

    const std::vector<llama_token> prompt = { 5, 9, 13, 17, 21, 25, 29, 33 };
    // Tree nodes (5 nodes):
    //   0: root (parent -1, depth 0) -> tok 37
    //   1: child of 0 (depth 1)      -> tok 39 (rejected branch)
    //   2: child of 0 (depth 1)      -> tok 41 (winning branch step 1)
    //   3: child of 1 (depth 2)      -> tok 43 (rejected branch)
    //   4: child of 2 (depth 2)      -> tok 45 (winning branch step 2)
    // Winning path: path_nodes = { 0, 2, 4 } with tokens { 37, 41, 45 }.
    const llama_token node_toks[5]    = { 37, 39, 41, 43, 45 };
    const int8_t      node_parents[5] = { -1,  0,  0,  1,  2 };
    const int32_t     node_depths[5]  = {  0,  1,  1,  2,  2 };
    const int32_t     win_path[3]     = {  0,  2,  4 };
    const llama_token bonus_tok       = 51;

    struct SpecPair {
        // Members destroy in reverse declaration order: spec -> ctx_dft -> ctx_tgt.
        llama_context_ptr      ctx_tgt;
        llama_context_ptr      ctx_dft;
        common_speculative_ptr spec;
    };

    auto make_pair = [&]() -> SpecPair {
        llama_context_params ct_p = llama_context_default_params();
        ct_p.n_ctx           = 256;
        ct_p.n_batch         = 64;
        ct_p.n_ubatch        = 64;
        ct_p.n_seq_max       = 1;
        ct_p.n_threads       = 2;
        ct_p.n_threads_batch = 2;
        ct_p.type_k          = GGML_TYPE_F16;
        ct_p.type_v          = GGML_TYPE_F16;
        ct_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
        CHECK(ctx_tgt != nullptr);

        llama_context_params cd_p = llama_context_default_params();
        cd_p.n_ctx           = 256;
        cd_p.n_batch         = 16;
        cd_p.n_ubatch        = 16;
        cd_p.n_threads       = 2;
        cd_p.n_threads_batch = 2;
        cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cd_p.ctx_other       = ctx_tgt.get();
        llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
        CHECK(ctx_dft != nullptr);

        common_params_speculative sp = {};
        sp.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
        sp.draft.n_max   = 4;
        sp.draft.n_min   = 1;
        sp.draft.p_min   = 0.0f;
        sp.draft.ctx_tgt = ctx_tgt.get();
        sp.draft.ctx_dft = ctx_dft.get();
        common_speculative_ptr spec(common_speculative_init(sp, 1));
        CHECK(spec != nullptr);
        return SpecPair{ std::move(ctx_tgt), std::move(ctx_dft), std::move(spec) };
    };

    // 1. Linear golden over winning path { 37, 41, 45 }
    llama_tokens gold_draft;
    {
        auto [ctx_tgt, ctx_dft, spec] = make_pair();
        llama_batch bp = llama_batch_init((int32_t) prompt.size(), 0, 1);
        for (size_t i = 0; i < prompt.size(); ++i) {
            common_batch_add(bp, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
        }
        CHECK(llama_decode(ctx_tgt.get(), bp) == 0);
        CHECK(common_speculative_process(spec.get(), bp));
        llama_batch_free(bp);
        common_speculative_begin(spec.get(), 0, prompt);

        llama_batch ba = llama_batch_init(3, 0, 1);
        for (int k = 0; k < 3; ++k) {
            common_batch_add(ba, node_toks[win_path[k]], (llama_pos) (prompt.size() + k), { 0 }, true);
        }
        CHECK(llama_decode(ctx_tgt.get(), ba) == 0);
        CHECK(common_speculative_process(spec.get(), ba));
        llama_batch_free(ba);

        llama_tokens full_prompt = prompt;
        for (int k = 0; k < 3; ++k) full_prompt.push_back(node_toks[win_path[k]]);
        common_speculative_get_draft_params(spec.get(), 0) = {
            true, 4, (int32_t) full_prompt.size(), bonus_tok, &full_prompt, &gold_draft
        };
        common_speculative_draft(spec.get());
        CHECK(gold_draft.size() == 4u);
    }

    // 2. Tree-verify decode + gathered batch_acc with acc_logits = 1 vs acc_logits = 0
    auto run_tree = [&](int8_t acc_logit_val) -> llama_tokens {
        auto [ctx_tgt, ctx_dft, spec] = make_pair();
        llama_batch bp = llama_batch_init((int32_t) prompt.size(), 0, 1);
        for (size_t i = 0; i < prompt.size(); ++i) {
            common_batch_add(bp, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
        }
        CHECK(llama_decode(ctx_tgt.get(), bp) == 0);
        CHECK(common_speculative_process(spec.get(), bp));
        llama_batch_free(bp);
        common_speculative_begin(spec.get(), 0, prompt);

        const llama_pos anchor_pos = (llama_pos) prompt.size();
        llama_batch bt = llama_batch_init(5, 0, 1);
        for (int u = 0; u < 5; ++u) {
            // Mirrors server_slot::update_batch(): logits=1 on all tree nodes.
            common_batch_add(bt, node_toks[u], anchor_pos + node_depths[u], { 0 }, true);
        }
        CHECK(llama_set_tree_verify(ctx_tgt.get(), node_parents, 5));
        CHECK(llama_decode(ctx_tgt.get(), bt) == 0);
        llama_batch_free(bt);

        CHECK(llama_memory_seq_commit_tree(llama_get_memory(ctx_tgt.get()), 0, anchor_pos, win_path, 3));

        llama_token  acc_tokens[3];
        llama_pos    acc_pos[3];
        int32_t      acc_n_seq[3];
        llama_seq_id acc_seq_storage[3];
        llama_seq_id * acc_seq_ptrs[3];
        int8_t       acc_logits[3];
        for (int k = 0; k < 3; ++k) {
            acc_tokens[k]      = node_toks[win_path[k]];
            acc_pos[k]         = anchor_pos + k;
            acc_n_seq[k]       = 1;
            acc_seq_storage[k] = 0;
            acc_seq_ptrs[k]    = &acc_seq_storage[k];
            acc_logits[k]      = acc_logit_val;
        }
        llama_batch batch_acc = {
            3, acc_tokens, nullptr, acc_pos, acc_n_seq, acc_seq_ptrs, acc_logits
        };
        CHECK(common_speculative_process_rows(spec.get(), batch_acc, win_path));

        llama_tokens full_prompt = prompt;
        for (int k = 0; k < 3; ++k) full_prompt.push_back(node_toks[win_path[k]]);
        llama_tokens draft_out;
        common_speculative_get_draft_params(spec.get(), 0) = {
            true, 4, (int32_t) full_prompt.size(), bonus_tok, &full_prompt, &draft_out
        };
        common_speculative_draft(spec.get());
        CHECK(draft_out.size() == 4u);
        return draft_out;
    };

    const llama_tokens tree_fixed = run_tree(1);
    const llama_tokens tree_stale = run_tree(0);
    CHECK(tree_fixed == gold_draft);
    CHECK(tree_stale != gold_draft);

    std::printf("  Part B1b PASS: tree_verify acc_logits=1 matches linear golden 100%% (acc_logits=0 detected stale)\n");
}

// ---------------------------------------------------------------------------
// Minimal embedded loopback HTTP server (mirrors test-server-e2e-smoke.cpp)
// ---------------------------------------------------------------------------
static std::vector<char *> to_argv(std::vector<std::string> & args) {
    std::vector<char *> out;
    out.reserve(args.size());
    for (auto & s : args) out.push_back(s.data());
    return out;
}

class EmbeddedHttpServer {
public:
    common_params params;
    server_context ctx_server;
    std::unique_ptr<server_routes> routes;
    std::unique_ptr<httplib::Server> http_srv;
    std::thread worker_thread;
    std::thread http_thread;
    int port = -1;

    explicit EmbeddedHttpServer(std::vector<std::string> argv_strs) {
        auto argv = to_argv(argv_strs);
        CHECK(common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER));
        params.fit_params = false;
        CHECK(ctx_server.load_model(params));

        routes = std::make_unique<server_routes>(params, ctx_server);
        routes->update_meta(ctx_server);

        http_srv = std::make_unique<httplib::Server>();
        http_srv->set_read_timeout(60, 0);
        http_srv->set_write_timeout(60, 0);

        register_get("/health",      routes->get_health);
        register_post("/completion", routes->post_completions);

        port = http_srv->bind_to_any_port("127.0.0.1");
        CHECK(port > 0);

        worker_thread = std::thread([this]() { ctx_server.start_loop(); });
        http_thread   = std::thread([this]() { http_srv->listen_after_bind(); });
        http_srv->wait_until_ready();
    }

    ~EmbeddedHttpServer() { stop(); }

    void stop() {
        if (http_srv) http_srv->stop();
        if (http_thread.joinable()) http_thread.join();
        ctx_server.terminate();
        if (worker_thread.joinable()) worker_thread.join();
    }

    httplib::Client make_client() const {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(60, 0);
        cli.set_write_timeout(30, 0);
        return cli;
    }

private:
    static void dispatch_route(
            const server_http_context::handler_t & handler,
            const httplib::Request & req,
            httplib::Response & res) {
        std::map<std::string, std::string> pmap;
        for (const auto & [k, v] : req.params)      pmap[k] = v;
        for (const auto & [k, v] : req.path_params) pmap[k] = v;
        std::map<std::string, std::string> hmap;
        for (const auto & [k, v] : req.headers)     hmap[k] = v;
        auto request = std::make_unique<server_http_req>(server_http_req{
            std::move(pmap), std::move(hmap), req.path, "", req.body, {}, req.is_connection_closed
        });
        server_http_res_ptr response = handler(*request);
        CHECK(response != nullptr);
        res.status = response->status;
        for (const auto & [k, v] : response->headers) res.set_header(k, v);
        res.set_content(response->data, response->content_type);
    }

    void register_get(const std::string & path, const server_http_context::handler_t & handler) {
        http_srv->Get(path, [handler](const httplib::Request & req, httplib::Response & res) {
            dispatch_route(handler, req, res);
        });
    }
    void register_post(const std::string & path, const server_http_context::handler_t & handler) {
        http_srv->Post(path, [handler](const httplib::Request & req, httplib::Response & res) {
            dispatch_route(handler, req, res);
        });
    }
};

struct completion_res {
    int status = 0;
    std::vector<int32_t> tokens;
    int draft_n = 0;
    int draft_acc = 0;
};

static completion_res post_completion(
        const EmbeddedHttpServer & srv,
        const std::string & prompt,
        int n_predict,
        int id_slot = -1) {
    auto cli = srv.make_client();
    json req = {
        {"prompt", prompt},
        {"n_predict", n_predict},
        {"temperature", 0.0},
        {"seed", 42},
        {"cache_prompt", false},
        {"return_tokens", true},
        {"ignore_eos", true},
    };
    if (id_slot >= 0) {
        req["id_slot"] = id_slot;
    }
    auto res = cli.Post("/completion", req.dump(), "application/json");
    CHECK(res != nullptr);
    completion_res out;
    out.status = res->status;
    if (res->status == 200) {
        json j = json::parse(res->body);
        if (j.contains("tokens") && j["tokens"].is_array()) {
            for (const auto & t : j["tokens"]) {
                out.tokens.push_back(t.get<int32_t>());
            }
        }
        if (j.contains("timings") && j["timings"].is_object()) {
            out.draft_n   = j["timings"].value("draft_n", 0);
            out.draft_acc = j["timings"].value("draft_n_accepted", 0);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Part B2: Server E2E `--parallel 1` vs `--parallel 2` / `--parallel 4`
//          with `draft-dspine` (both `--no-kv-unified` and `--kv-unified`)
// ---------------------------------------------------------------------------
static void test_part_b2_server_multislot_e2e(
        const std::string & tgt_path,
        const std::string & dft_path) {
    std::printf("[Part B2] Server E2E --parallel 1 vs --parallel 2/4 draft-dspine parity...\n");

    ScopedEnv e_rs("LLAMA_QWEN4_RS", "6");
    ScopedEnv e_io("LLAMA_DSPINE_IO_ADAPTIVE", "0");
    ScopedEnv e_conf("LLAMA_DSPINE_CONF_MODE", "off");
    ScopedEnv e_fa("LLAMA_DSPINE_QSA_FA", "2");

    const std::vector<std::string> prompts = {
        "alpha beta gamma delta server context memory query ",
        "hello world prefix cache token reply status health ",
        "spec smoke client turn paged alpha delta world ",
        "memory context server beta gamma hello query token ",
    };
    constexpr int kPredict = 10;

    // 1. Single-slot (--parallel 1) golden baselines for all 4 prompts
    std::vector<completion_res> b1_gold(4);
    {
        EmbeddedHttpServer srv_b1({
            "llama-server",
            "-m", tgt_path,
            "--spec-draft-model", dft_path,
            "--spec-type", "draft-dspine",
            "--spec-draft-n-max", "4",
            "--spec-draft-n-min", "1",
            "--spec-draft-p-min", "0.0",
            "-c", "256",
            "--parallel", "1",
            "-b", "64",
            "-ub", "64",
            "-fa", "on",
            "--no-warmup",
            "-ngl", "0",
            "-t", "4",
        });
        for (size_t i = 0; i < prompts.size(); ++i) {
            b1_gold[i] = post_completion(srv_b1, prompts[i], kPredict, 0);
            CHECK(b1_gold[i].status == 200);
            CHECK((int) b1_gold[i].tokens.size() == kPredict);
            CHECK(b1_gold[i].draft_n > 0);
        }
    }

    auto run_concurrent = [&](const char * label, int parallel, bool kv_unified, bool stagger_last) {
        std::vector<std::string> argv = {
            "llama-server",
            "-m", tgt_path,
            "--spec-draft-model", dft_path,
            "--spec-type", "draft-dspine",
            "--spec-draft-n-max", "4",
            "--spec-draft-n-min", "1",
            "--spec-draft-p-min", "0.0",
            "-c", std::to_string(256 * parallel),
            "--parallel", std::to_string(parallel),
            "-b", "128",
            "-ub", "128",
            "-fa", "on",
            "--no-warmup",
            "-ngl", "0",
            "-t", "4",
        };
        argv.push_back(kv_unified ? "--kv-unified" : "--no-kv-unified");

        EmbeddedHttpServer srv(std::move(argv));

        std::mutex mtx;
        std::condition_variable cv;
        int ready = 0;
        const int barrier_n = stagger_last ? (parallel - 1) : parallel;

        std::vector<completion_res> results((size_t) parallel);
        std::vector<std::thread> threads;
        threads.reserve((size_t) parallel);
        for (int s = 0; s < parallel; ++s) {
            threads.emplace_back([&, s]() {
                if (stagger_last && s == parallel - 1) {
                    // Arrive slightly after peers start generating so prefill rows share a batch
                    // with active speculative verify slots (exercises non_spec_rows + deferred_spec_seqs).
                    std::this_thread::sleep_for(std::chrono::milliseconds(40));
                } else {
                    std::unique_lock<std::mutex> lk(mtx);
                    ++ready;
                    if (ready == barrier_n) {
                        cv.notify_all();
                    } else {
                        cv.wait(lk, [&]() { return ready == barrier_n; });
                    }
                }
                results[(size_t) s] = post_completion(srv, prompts[(size_t) s], kPredict, s);
            });
        }
        for (auto & th : threads) th.join();

        for (int s = 0; s < parallel; ++s) {
            CHECK(results[(size_t) s].status == 200);
            CHECK(results[(size_t) s].tokens == b1_gold[(size_t) s].tokens);
            CHECK(results[(size_t) s].draft_n > 0);
            // Exact acceptance & draft count parity vs B=1 proves zero rejected-row pollution and exact KV stream isolation!
            CHECK(results[(size_t) s].draft_n == b1_gold[(size_t) s].draft_n);
            CHECK(results[(size_t) s].draft_acc == b1_gold[(size_t) s].draft_acc);
        }
        std::printf("  %s: PASS (%d/%d slots exact tokens + exact draft_n/draft_acc parity vs B=1)\n",
                label, parallel, parallel);
    };

    run_concurrent("B2a --parallel 2 --no-kv-unified", 2, false, false);
    run_concurrent("B2b --parallel 2 --kv-unified",    2, true,  false);
    run_concurrent("B2c --parallel 4 --no-kv-unified (mixed spec+prefill)", 4, false, true);

    // B2d: Multi-slot deferred process_rows failure must return error cleanly and never hang!
    {
        struct SpecFailGuard {
            ~SpecFailGuard() { common_speculative_set_test_fail_process_count(0, 0); }
        } guard;

        EmbeddedHttpServer srv({
            "llama-server",
            "-m", tgt_path,
            "--spec-draft-model", dft_path,
            "--spec-type", "draft-dspine",
            "--spec-draft-n-max", "4",
            "--spec-draft-n-min", "1",
            "--spec-draft-p-min", "0.0",
            "-c", "512",
            "--parallel", "2",
            "--no-kv-unified",
            "-b", "128",
            "-ub", "128",
            "-fa", "on",
            "--no-warmup",
            "-ngl", "0",
            "-t", "4",
        });

        // Skip prefill process calls, then fail one deferred process_rows call
        common_speculative_set_test_fail_process_count(1, 2);
        std::vector<completion_res> res(2);
        std::thread t0([&]() { res[0] = post_completion(srv, prompts[0], 8, 0); });
        std::thread t1([&]() { res[1] = post_completion(srv, prompts[1], 8, 1); });
        t0.join();
        t1.join();
        CHECK(res[0].status == 500 || res[1].status == 500);

        // Verify server stays healthy and serves subsequent requests normally
        common_speculative_set_test_fail_process_count(0, 0);
        const auto rec = post_completion(srv, prompts[0], kPredict, 0);
        CHECK(rec.status == 200);
        CHECK(rec.tokens == b1_gold[0].tokens);
        std::printf("  B2d --parallel 2 deferred process_rows failure recovery: PASS\n");
    }
}

// ---------------------------------------------------------------------------
// Part C: Batched Multi-Seq (`LLAMA_DSPINE_BATCH_MULTI_SEQ=1`) vs Serial (`=0`)
//         numerical, probability, and server E2E parity tests
// ---------------------------------------------------------------------------
static void test_part_c_batched_multiseq_parity(
        const llama_model * model_tgt,
        const llama_model * model_dft_base,
        const std::string & tgt_path,
        const std::string & dft_base_path,
        const std::string & tmp_dir) {
    std::printf("[Part C] Batched multi-seq draft-dspine vs serial parity tests...\n");

    constexpr int64_t H = 2048;
    constexpr int32_t B = 7;
    constexpr int32_t N = 4;

    std::mt19937 gen(20261226);
    auto rvec = [&](int64_t n, float stdv = 0.35f) {
        std::normal_distribution<float> d(0.0f, stdv);
        std::vector<float> v((size_t) n);
        for (float & x : v) x = d(gen);
        return v;
    };

    // Distinct per-slot target states, anc_pos, valid_prev, gdn_bnd_valid, and prompt lengths
    std::vector<std::vector<float>> h_prev(N), aux_prev(N), bnd34(N), bnd38(N);
    for (int32_t b = 0; b < N; ++b) {
        h_prev[b]   = rvec(H);
        aux_prev[b] = rvec(5 * H);
        bnd34[b]    = rvec(3 * H);
        bnd38[b]    = rvec(3 * H);
    }

    const std::vector<std::vector<llama_token>> prompts = {
        { 5, 7, 9, 11 },                                                                              // 4 toks (will test explicit qsa_n_kv = 0!)
        { 15, 17, 19, 21, 23, 25 },                                                                   // 6 toks
        { 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52 },                                           // 12 toks
        { 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102 }, // 22 toks
    };
    const llama_token anc_toks[N]  = { 13, 27, 54, 104 };
    const int32_t     anc_pos[N]   = { 12, 37, 5, 104 };       // distinct RoPE positions per slot
    const bool        valid_vp[N]  = { true, false, true, false }; // mixed valid_prev in ONE batch
    const int32_t     bnd_v[N][3]  = {
        { 1, 1, 1 },
        { 0, 0, 0 },
        { 0, 1, 1 },
        { 0, 0, 1 },
    };

    // Reuse two read-only populated target contexts (`kv_unified=false` and `kv_unified=true`) across
    // all Part C1..C6 checks so we don't redundantly re-init & re-decode 8-layer Qwen4 11 times.
    auto make_populated_tgt = [&](bool kv_unified) {
        llama_context_params ct_p = llama_context_default_params();
        ct_p.n_ctx           = 1024;
        ct_p.n_batch         = 64;
        ct_p.n_ubatch        = 64;
        ct_p.n_seq_max       = N;
        ct_p.kv_unified      = kv_unified;
        ct_p.n_threads       = 4;
        ct_p.n_threads_batch = 4;
        ct_p.type_k          = GGML_TYPE_F16;
        ct_p.type_v          = GGML_TYPE_F16;
        ct_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
        CHECK(ctx_tgt != nullptr);
        for (llama_seq_id sid = 0; sid < N; ++sid) {
            decode_seq_prompt(ctx_tgt.get(), sid, prompts[(size_t) sid]);
        }
        return ctx_tgt;
    };
    llama_context_ptr ctx_tgt_sep = make_populated_tgt(false);
    llama_context_ptr ctx_tgt_uni = make_populated_tgt(true);

    auto run_direct_batch_vs_serial = [&](
            const char        * label,
            const llama_model * model_dft,
            bool                kv_unified,
            int                 qsa_fa_mode,
            bool                use_selector,
            int32_t             tail_steps_arg,
            int64_t             v_head) {
        const std::string fa_str = std::to_string(qsa_fa_mode);
        ScopedEnv e_fa("LLAMA_DSPINE_QSA_FA", fa_str.c_str());

        llama_context * ctx_tgt = kv_unified ? ctx_tgt_uni.get() : ctx_tgt_sep.get();

        llama_context_params cd_p = llama_context_default_params();
        cd_p.n_ctx           = 256;
        cd_p.n_batch         = 16;
        cd_p.n_ubatch        = 16;
        cd_p.n_threads       = 4;
        cd_p.n_threads_batch = 4;
        cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cd_p.ctx_other       = ctx_tgt;
        llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft), cd_p));
        CHECK(ctx_dft != nullptr);
        const bool warmup_ok = llama_dspine_warmup(ctx_dft.get());
        if (!ctx_dft->dspine_step().env_cfg.core_cache_off) {
            CHECK(warmup_ok);
        } else {
            CHECK(ctx_dft->dspine_step().t_lm_core == nullptr && ctx_dft->dspine_step().t_emb_core_t == nullptr);
        }

        // Build 4 heterogeneous inputs: slot 0 forces explicit qsa_n_kv = 0 while slots 1..3 auto-collect (6, 12, 22)
        std::vector<llama_dspine_step_input> inps(N);
        for (int32_t b = 0; b < N; ++b) {
            inps[b]               = {};
            inps[b].anc_tok       = anc_toks[b];
            inps[b].anc_pos       = anc_pos[b];
            inps[b].seq_id        = (llama_seq_id) b;
            inps[b].valid_prev    = valid_vp[b];
            inps[b].h_prev        = valid_vp[b] ? h_prev[b].data() : nullptr;
            inps[b].aux_prev      = valid_vp[b] ? aux_prev[b].data() : nullptr;
            inps[b].gdn_bnd_34    = bnd34[b].data();
            inps[b].gdn_bnd_38    = bnd38[b].data();
            for (int t = 0; t < 3; ++t) inps[b].gdn_bnd_valid[t] = bnd_v[b][t];
            inps[b].qsa_n_kv      = (b == 0) ? 0 : -1;
            inps[b].use_ext_clsm  = false;
            inps[b].no_selector   = !use_selector;
            inps[b].tail_steps    = tail_steps_arg;
            inps[b].capture_debug = true;
        }

        // 1. Serial reference (LLAMA_DSPINE_BATCH_MULTI_SEQ=0)
        std::vector<std::vector<llama_token>> ser_toks(N, std::vector<llama_token>(B, -1));
        std::vector<std::vector<float>>       ser_probs(N, std::vector<float>(B, -1.0f));
        std::vector<std::vector<float>>       ser_h(N), ser_l(N);
        {
            ScopedEnv e_ser("LLAMA_DSPINE_BATCH_MULTI_SEQ", "0");
            for (int32_t b = 0; b < N; ++b) {
                CHECK(llama_dspine_draft_step(ctx_dft.get(), &inps[b], ser_toks[b].data(), B) == B);
                size_t np = 0, nh = 0, nl = 0;
                const float * p  = llama_dspine_get_last_probs(ctx_dft.get(), &np);
                const float * hr = llama_dspine_get_debug_h_raw(ctx_dft.get(), &nh);
                const float * pl = llama_dspine_get_debug_p1_logits(ctx_dft.get(), &nl);
                CHECK(p != nullptr && np == (size_t) B);
                CHECK(hr != nullptr && nh == (size_t) (B * H));
                CHECK(pl != nullptr && nl == (size_t) (B * v_head));
                ser_probs[b].assign(p, p + B);
                ser_h[b].assign(hr, hr + nh);
                ser_l[b].assign(pl, pl + nl);
            }
        }

        // 2. Batched execution (LLAMA_DSPINE_BATCH_MULTI_SEQ=1) — run TWICE to verify graph-cache reuse!
        std::vector<std::vector<llama_token>> bat_toks(N, std::vector<llama_token>(B, -1));
        std::vector<std::vector<float>>       bat_probs(N, std::vector<float>(B, -1.0f));
        std::vector<llama_token *>            tok_ptrs(N);
        std::vector<float *>                  prob_ptrs(N);
        std::vector<int32_t>                  max_outs(N, B);
        std::vector<int32_t>                  out_counts(N, 0);
        for (int32_t b = 0; b < N; ++b) {
            tok_ptrs[b]  = bat_toks[b].data();
            prob_ptrs[b] = bat_probs[b].data();
        }

        {
            ScopedEnv e_bat("LLAMA_DSPINE_BATCH_MULTI_SEQ", "1");
            const bool minitail_fa = qsa_fa_mode > 0 && use_selector && llama_model_dspine_has_minitail(model_dft);
            for (int iter = 0; iter < 2; ++iter) {
                CHECK(llama_dspine_draft_batch(
                        ctx_dft.get(), N, inps.data(), tok_ptrs.data(),
                        max_outs.data(), out_counts.data(), prob_ptrs.data()) == N);
                // Verify no dangling raw pointers linger in persistent batch_seqs after process_ubatch()!
                for (const auto & bseq : ctx_dft->dspine_step().batch_seqs) {
                    CHECK(bseq.h_prev     == nullptr);
                    CHECK(bseq.aux_prev   == nullptr);
                    CHECK(bseq.gdn_bnd_34 == nullptr);
                    CHECK(bseq.gdn_bnd_38 == nullptr);
                }
                if (use_selector && llama_model_dspine_has_minitail(model_dft)) {
                    CHECK(ctx_dft->dspine_step().use_minitail);
                }
                if (model_dft->hparams.dspine_bridge_hops > 0 && !ctx_dft->dspine_step().env_cfg.core_cache_off) {
                    CHECK(ctx_dft->dspine_step().t_lm_core != nullptr);
                    if (model_dft->dspine.bridge_cluster_toks == nullptr) {
                        // Minimal spine MUST skip unused emb_core_t allocation/upload!
                        CHECK(ctx_dft->dspine_step().t_emb_core_t == nullptr);
                    } else {
                        CHECK(ctx_dft->dspine_step().t_emb_core_t != nullptr);
                    }
                }
                size_t nh = 0, nl = 0;
                const float * hr_all = llama_dspine_get_debug_h_raw(ctx_dft.get(), &nh);
                const float * pl_all = llama_dspine_get_debug_p1_logits(ctx_dft.get(), &nl);
                CHECK(hr_all != nullptr && nh == (size_t) (N * B * H));
                CHECK(pl_all != nullptr && nl == (size_t) (N * B * v_head));

                auto max_abs_val = [](const std::vector<float> & v) {
                    float m = 1.0f;
                    for (float x : v) m = std::max(m, std::fabs(x));
                    return m;
                };
                float  max_rdh = 0.0f, max_rdl = 0.0f;
                double min_ch = 1.0,  min_cl = 1.0;
                for (int32_t b = 0; b < N; ++b) {
                    CHECK(out_counts[b] == B);
                    CHECK(bat_toks[b] == ser_toks[b]);
                    const float dp = max_abs_diff(bat_probs[b], ser_probs[b]);
                    // The CPU FA path rounds K/V and accumulates V in FP16. Tiny
                    // graph-shape differences can move a single MiniTail GRU
                    // probability by several FP16 epsilons. Bound both the peak
                    // and the mean, and check permutation invariance below.
                    const float prob_tol = minitail_fa ? 4.0f / 1024 : (qsa_fa_mode > 0 ? 1e-3f : 1e-4f);
                    if (minitail_fa) {
                        float sum_dp = 0.0f;
                        for (int i = 0; i < B; ++i) {
                            sum_dp += std::fabs(bat_probs[b][i] - ser_probs[b][i]);
                        }
                        CHECK(sum_dp < B * 1e-3f);
                    }
                    if (!(dp < prob_tol)) {
                        std::fprintf(stderr, "  PROB MISMATCH %s iter=%d b=%d: max_dp=%.6e (tol=%.1e)\n", label, iter, b, dp, prob_tol);
                        for (int s = 0; s < B; ++s) {
                            std::fprintf(stderr, "    slot %d: bat_p=%.7f ser_p=%.7f bat_tok=%d ser_tok=%d\n",
                                    s, bat_probs[b][s], ser_probs[b][s], bat_toks[b][s], ser_toks[b][s]);
                        }
                    }
                    CHECK(dp < prob_tol);

                    std::vector<float> hb(hr_all + (size_t) b * B * H, hr_all + (size_t) (b + 1) * B * H);
                    std::vector<float> lb(pl_all + (size_t) b * B * v_head, pl_all + (size_t) (b + 1) * B * v_head);
                    const double ch  = cosine_sim(hb, ser_h[b]);
                    const double cl  = cosine_sim(lb, ser_l[b]);
                    const float  rdh = max_abs_diff(hb, ser_h[b]) / max_abs_val(ser_h[b]);
                    const float  rdl = max_abs_diff(lb, ser_l[b]) / max_abs_val(ser_l[b]);
                    min_ch  = std::min(min_ch, ch);
                    min_cl  = std::min(min_cl, cl);
                    max_rdh = std::max(max_rdh, rdh);
                    max_rdl = std::max(max_rdl, rdl);
                    const double cos_tol = (qsa_fa_mode > 0) ? 0.99999 : 0.999999;
                    const float  rel_tol = (qsa_fa_mode > 0) ? 5e-3f   : 1e-3f;
                    if (!(ch > cos_tol && cl > cos_tol && rdh < rel_tol && rdl < rel_tol)) {
                        std::fprintf(stderr, "  MISMATCH %s iter=%d b=%d: cos_h=%.8f cos_l=%.8f rel_dh=%.6e rel_dl=%.6e\n",
                                label, iter, b, ch, cl, rdh, rdl);
                    }
                    CHECK(ch > cos_tol);
                    CHECK(cl > cos_tol);
                    CHECK(rdh < rel_tol);
                    CHECK(rdl < rel_tol);
                }
                if (iter == 1) {
                    std::printf("    [%s] min_cos_h=%.8f min_cos_l=%.8f max_rel_dh=%.3e max_rel_dl=%.3e\n",
                            label, min_ch, min_cl, max_rdh, max_rdl);
                }
            }

            if (minitail_fa) {
                // Keep the graph shape fixed and rotate the requests across
                // output rows. The KV stream and GRU state belong to the request.
                const auto expected_toks  = bat_toks;
                const auto expected_probs = bat_probs;
                auto rotated = inps;
                std::rotate(rotated.begin(), rotated.begin() + 1, rotated.end());
                for (int b = 0; b < N; ++b) {
                    std::fill(bat_toks[b].begin(), bat_toks[b].end(), -1);
                    std::fill(bat_probs[b].begin(), bat_probs[b].end(), -1.0f);
                    out_counts[b] = 0;
                }
                CHECK(llama_dspine_draft_batch(
                        ctx_dft.get(), N, rotated.data(), tok_ptrs.data(),
                        max_outs.data(), out_counts.data(), prob_ptrs.data()) == N);
                for (int b = 0; b < N; ++b) {
                    const int original = (b + 1) % N;
                    CHECK(out_counts[b] == B);
                    CHECK(bat_toks[b] == expected_toks[original]);
                    CHECK(max_abs_diff(bat_probs[b], expected_probs[original]) == 0.0f);
                }
            }

            // Also verify N == 1 fastpath through llama_dspine_draft_batch matches serial bit-for-bit!
            std::vector<llama_token> one_tok(B, -1);
            std::vector<float>       one_prob(B, -1.0f);
            llama_token * one_tp = one_tok.data();
            float *       one_pp = one_prob.data();
            int32_t       one_mo = B;
            int32_t       one_cnt = 0;
            CHECK(llama_dspine_draft_batch(ctx_dft.get(), 1, &inps[2], &one_tp, &one_mo, &one_cnt, &one_pp) == 1);
            CHECK(one_cnt == B);
            CHECK(one_tok == ser_toks[2]);
            CHECK(max_abs_diff(one_prob, ser_probs[2]) == 0.0f);
        }

        std::printf("  %s: PASS (4/4 mixed slots exact tokens, bounded probabilities, h_raw/logits cos>0.99999, cache reuse + N=1 fastpath OK)\n", label);
    };

    // C1: Base DSpine (no bridge, no tail, no selector) across FA modes & KV layouts
    run_direct_batch_vs_serial("C1a Base kv_unified=false QSA_FA=2", model_dft_base, false, 2, false, -1, 64);
    run_direct_batch_vs_serial("C1b Base kv_unified=false QSA_FA=0", model_dft_base, false, 0, false, -1, 64);
    run_direct_batch_vs_serial("C1c Base kv_unified=true  QSA_FA=2", model_dft_base, true,  2, false, -1, 64);

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mp.devices = devs;

    // C2: MarkovR256 Recurrent Selector (DFlashSpine architecture)
    {
        const std::string sel_path = tmp_dir + "/synth_dspine_sel.gguf";
        write_synth_dspine_gguf(sel_path, 7777, SYNTH_DSPINE_SELECTOR);
        llama_model_ptr m_sel(llama_model_load_from_file(sel_path.c_str(), mp));
        CHECK(m_sel != nullptr && llama_model_dspine_has_selector(m_sel.get()));
        run_direct_batch_vs_serial("C2  MarkovR256 Selector kv_unified=false QSA_FA=0", m_sel.get(), false, 0, true, -1, 64);
    }

    // C3: Official DSpine2 v2 (Pre-MLP Top-16 Minimal Spine + static CLSM + single-E CausalTail, shared 128-vocab lm_head)
    {
        const std::string ms_path = tmp_dir + "/synth_dspine_minspine.gguf";
        write_synth_dspine_gguf(ms_path, 8888, SYNTH_DSPINE_MINIMAL_SPINE_TAIL);
        llama_model_ptr m_ms(llama_model_load_from_file(ms_path.c_str(), mp));
        CHECK(m_ms != nullptr);
        run_direct_batch_vs_serial("C3a Official DSpine2 v2 (MinimalSpine+Tail=7) QSA_FA=0", m_ms.get(), false, 0, false, -1, 128);
        run_direct_batch_vs_serial("C3b Official DSpine2 v2 (MinimalSpine+Tail=3) QSA_FA=2", m_ms.get(), false, 2, false,  3, 128);
        {
            ScopedEnv e_core_off("LLAMA_DSPINE_CORE_TYPE", "off");
            run_direct_batch_vs_serial("C3c Official DSpine2 v2 (MinimalSpine uncached fallback) QSA_FA=2", m_ms.get(), false, 2, false, 0, 128);
        }
    }

    // C5: Batched MiniTail-GRU (`dspine_run_minitail_walk`) parity (N=4 vs N=1)
    {
        const std::string mt_path = tmp_dir + "/synth_dspine_minitail.gguf";
        write_synth_dspine_gguf(mt_path, 9999, SYNTH_DSPINE_MINITAIL_GRU);
        llama_model_ptr m_mt(llama_model_load_from_file(mt_path.c_str(), mp));
        CHECK(m_mt != nullptr && llama_model_dspine_has_minitail(m_mt.get()));
        run_direct_batch_vs_serial("C5a Batched MiniTail-GRU kv_unified=false QSA_FA=0", m_mt.get(), false, 0, true, -1, 64);
        run_direct_batch_vs_serial("C5b Batched MiniTail-GRU kv_unified=false QSA_FA=2", m_mt.get(), false, 2, true, -1, 64);
    }

    // C6: Full QSP-Bridge (2 recurrent hops + cluster novelty mask + innovation) + tail_has_lm + tail_has_pfx parity
    //     tail=4 exercises s=0 & s=1..3 prefix attention AND partial-tail Pass-1 p1_buf fallback in one pass.
    {
        const std::string fb_path = tmp_dir + "/synth_dspine_fullbridge.gguf";
        write_synth_dspine_gguf(fb_path, 6666, SYNTH_DSPINE_FULL_BRIDGE_TAIL_PFX);
        llama_model_ptr m_fb(llama_model_load_from_file(fb_path.c_str(), mp));
        CHECK(m_fb != nullptr && m_fb->dspine.bridge_cluster_toks != nullptr && m_fb->dspine.tail_pfx_q != nullptr);
        run_direct_batch_vs_serial("C6  Full QSP-Bridge + tail_has_pfx (Tail=4) QSA_FA=0", m_fb.get(), false, 0, false, 4, 128);
    }

    // C7: Dynamic batch-size transitions (N=4 -> N=2 -> N=4) + LLAMA_KV_PAGED=1 multi-stream page growth
    //     during batched execution (verifies PR #585 graph-cache invalidation + zero UAF under ASan!)
    {
        ScopedEnv e_paged("LLAMA_KV_PAGED", "1");
        ScopedEnv e_fa("LLAMA_DSPINE_QSA_FA", "2");

        llama_context_params ct_p = llama_context_default_params();
        ct_p.n_ctx           = 2048; // 512 logical cells/stream across 4 streams; starts at 1 page (256 cells)
        ct_p.n_batch         = 128;
        ct_p.n_ubatch        = 128;
        ct_p.n_seq_max       = N;
        ct_p.kv_unified      = false;
        ct_p.n_threads       = 4;
        ct_p.n_threads_batch = 4;
        ct_p.type_k          = GGML_TYPE_F16;
        ct_p.type_v          = GGML_TYPE_F16;
        ct_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr ctx_tgt(llama_init_from_model(const_cast<llama_model *>(model_tgt), ct_p));
        CHECK(ctx_tgt != nullptr);

        auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(ctx_tgt->get_memory());
        CHECK(mem_hyb != nullptr && mem_hyb->get_mem_attn() != nullptr);
        const llama_kv_cache * tgt_kv = mem_hyb->get_mem_attn();
        CHECK(tgt_kv->is_paged());
        CHECK(tgt_kv->get_n_stream() == (uint32_t) N);
        const uint32_t alloc_before = tgt_kv->get_kv_alloc_size();
        const uint64_t gen_before   = tgt_kv->get_storage_gen();
        CHECK(alloc_before == 256u);

        for (llama_seq_id sid = 0; sid < N; ++sid) {
            decode_seq_prompt(ctx_tgt.get(), sid, prompts[(size_t) sid]);
        }

        llama_context_params cd_p = llama_context_default_params();
        cd_p.n_ctx           = 512;
        cd_p.n_batch         = 16;
        cd_p.n_ubatch        = 16;
        cd_p.n_threads       = 4;
        cd_p.n_threads_batch = 4;
        cd_p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cd_p.ctx_other       = ctx_tgt.get();
        llama_context_ptr ctx_dft(llama_init_from_model(const_cast<llama_model *>(model_dft_base), cd_p));
        llama_context_ptr ctx_dft_ref(llama_init_from_model(const_cast<llama_model *>(model_dft_base), cd_p));
        CHECK(ctx_dft != nullptr && ctx_dft_ref != nullptr);
        const bool warmup_ok = llama_dspine_warmup(ctx_dft.get());
        if (!ctx_dft->dspine_step().env_cfg.core_cache_off) {
            CHECK(warmup_ok);
        } else {
            CHECK(ctx_dft->dspine_step().t_lm_core == nullptr && ctx_dft->dspine_step().t_emb_core_t == nullptr);
        }
        CHECK(llama_dspine_warmup(ctx_dft_ref.get()));

        auto make_inp = [&](int32_t b, int32_t pos_ovr) {
            llama_dspine_step_input inp = {};
            inp.anc_tok       = anc_toks[b];
            inp.anc_pos       = pos_ovr;
            inp.seq_id        = (llama_seq_id) b;
            inp.valid_prev    = valid_vp[b];
            inp.h_prev        = valid_vp[b] ? h_prev[b].data() : nullptr;
            inp.aux_prev      = valid_vp[b] ? aux_prev[b].data() : nullptr;
            inp.gdn_bnd_34    = bnd34[b].data();
            inp.gdn_bnd_38    = bnd38[b].data();
            for (int t = 0; t < 3; ++t) inp.gdn_bnd_valid[t] = bnd_v[b][t];
            inp.qsa_n_kv      = -1;
            inp.use_ext_clsm  = false;
            inp.no_selector   = true;
            inp.capture_debug = true;
            return inp;
        };

        // Keep ctx_dft strictly in batched mode across every N=4 -> N=2 -> N=4 transition and across
        // paged KV growth (256 -> 512), comparing against precomputed serial references on separate ctx_dft_ref.
        struct SerialRef {
            std::vector<std::vector<llama_token>> toks;
            std::vector<std::vector<float>>       h_raw;
        };
        auto compute_serial_ref = [&](const std::vector<int32_t> & pos_all) {
            SerialRef ref;
            ref.toks.assign(N, std::vector<llama_token>(B, -1));
            ref.h_raw.resize(N);
            ScopedEnv e_ser("LLAMA_DSPINE_BATCH_MULTI_SEQ", "0");
            for (int32_t b = 0; b < N; ++b) {
                const auto inp = make_inp(b, pos_all[(size_t) b]);
                CHECK(llama_dspine_draft_step(ctx_dft_ref.get(), &inp, ref.toks[(size_t) b].data(), B) == B);
                size_t nh = 0;
                const float * hr = llama_dspine_get_debug_h_raw(ctx_dft_ref.get(), &nh);
                CHECK(hr != nullptr && nh == (size_t) (B * H));
                ref.h_raw[(size_t) b].assign(hr, hr + nh);
            }
            return ref;
        };

        auto check_batched_subset = [&](const char * tag, const std::vector<int32_t> & slots,
                                        const std::vector<int32_t> & pos_all,
                                        const SerialRef & ref,
                                        uint32_t exp_alloc, uint64_t exp_gen) {
            const int32_t k = (int32_t) slots.size();
            std::vector<llama_dspine_step_input> sub_inps((size_t) k);
            for (int32_t i = 0; i < k; ++i) {
                const int32_t sid = slots[(size_t) i];
                sub_inps[(size_t) i] = make_inp(sid, pos_all[(size_t) sid]);
            }

            std::vector<std::vector<llama_token>> bat_toks((size_t) k, std::vector<llama_token>(B, -1));
            std::vector<llama_token *> tok_ptrs((size_t) k);
            std::vector<int32_t>       max_outs((size_t) k, B);
            std::vector<int32_t>       out_counts((size_t) k, 0);
            for (int32_t i = 0; i < k; ++i) tok_ptrs[(size_t) i] = bat_toks[(size_t) i].data();

            std::vector<float> bat_h_all;
            {
                ScopedEnv e_bat("LLAMA_DSPINE_BATCH_MULTI_SEQ", "1");
                CHECK(llama_dspine_draft_batch(
                        ctx_dft.get(), k, sub_inps.data(), tok_ptrs.data(),
                        max_outs.data(), out_counts.data(), nullptr) == k);
                CHECK(ctx_dft->dspine_step().tgt_kv_alloc == exp_alloc);
                CHECK(ctx_dft->dspine_step().tgt_kv_gen   == exp_gen);
                for (const auto & bseq : ctx_dft->dspine_step().batch_seqs) {
                    CHECK(bseq.h_prev == nullptr && bseq.aux_prev == nullptr &&
                          bseq.gdn_bnd_34 == nullptr && bseq.gdn_bnd_38 == nullptr);
                }
                size_t nh = 0;
                const float * hr_all = llama_dspine_get_debug_h_raw(ctx_dft.get(), &nh);
                CHECK(hr_all != nullptr && nh == (size_t) (k * B * H));
                bat_h_all.assign(hr_all, hr_all + nh);
            }

            for (int32_t i = 0; i < k; ++i) {
                const int32_t sid = slots[(size_t) i];
                CHECK(out_counts[(size_t) i] == B);
                CHECK(bat_toks[(size_t) i] == ref.toks[(size_t) sid]);
                std::vector<float> hb(bat_h_all.begin() + (size_t) i * B * H, bat_h_all.begin() + (size_t) (i + 1) * B * H);
                const double ch = cosine_sim(hb, ref.h_raw[(size_t) sid]);
                if (!(ch > 0.999999)) {
                    std::fprintf(stderr, "  MISMATCH %s i=%d slot=%d cos_h=%.8f\n", tag, i, sid, ch);
                }
                CHECK(ch > 0.999999);
            }
        };

        // Pre-growth dynamic batch transitions: N=4 -> N=2 -> N=4
        const std::vector<int32_t> pos_pre = { 4, 6, 12, 22 };
        const auto ref_pre = compute_serial_ref(pos_pre);
        check_batched_subset("C7 pre N=4",   { 0, 1, 2, 3 }, pos_pre, ref_pre, alloc_before, gen_before);
        check_batched_subset("C7 pre N=2",   { 1, 3 },       pos_pre, ref_pre, alloc_before, gen_before);
        check_batched_subset("C7 pre N=4#2", { 0, 1, 2, 3 }, pos_pre, ref_pre, alloc_before, gen_before);

        // Trigger paged KV growth (256 -> 512) on stream 2 mid-session!
        std::vector<llama_token> ext_s2;
        ext_s2.reserve(260);
        for (int i = 0; i < 260; ++i) {
            ext_s2.push_back((llama_token) (10 + (i * 7) % 110));
        }
        decode_seq_prompt(ctx_tgt.get(), 2, ext_s2, (llama_pos) prompts[2].size());

        const uint32_t alloc_after = tgt_kv->get_kv_alloc_size();
        const uint64_t gen_after   = tgt_kv->get_storage_gen();
        CHECK(alloc_after == 512u);
        CHECK(gen_after > gen_before);

        // Post-growth dynamic batch transitions: N=4 -> N=2 -> N=4
        const std::vector<int32_t> pos_post = { 4, 6, (int32_t) (prompts[2].size() + ext_s2.size()), 22 };
        const auto ref_post = compute_serial_ref(pos_post);
        check_batched_subset("C7 post N=4",   { 0, 1, 2, 3 }, pos_post, ref_post, alloc_after, gen_after);
        check_batched_subset("C7 post N=2",   { 0, 2 },       pos_post, ref_post, alloc_after, gen_after);
        check_batched_subset("C7 post N=4#2", { 0, 1, 2, 3 }, pos_post, ref_post, alloc_after, gen_after);

        std::printf("  C7  Dynamic N=4->N=2->N=4 + LLAMA_KV_PAGED=1 growth (256->512, gen %llu->%llu): PASS\n",
                (unsigned long long) gen_before, (unsigned long long) gen_after);
    }

    // C4: Real loopback HTTP llama-server --parallel 4 comparing LLAMA_DSPINE_BATCH_MULTI_SEQ=1 vs =0
    {
        ScopedEnv e_rs("LLAMA_QWEN4_RS", "6");
        ScopedEnv e_io("LLAMA_DSPINE_IO_ADAPTIVE", "0");
        ScopedEnv e_conf("LLAMA_DSPINE_CONF_MODE", "off");
        ScopedEnv e_fa("LLAMA_DSPINE_QSA_FA", "2");

        const std::vector<std::string> srv_prompts = {
            "alpha beta gamma delta server context memory query ",
            "hello world prefix cache token reply status health ",
            "spec smoke client turn paged alpha delta world ",
            "memory context server beta gamma hello query token ",
        };
        constexpr int kPredict = 10;

        auto run_srv_p4 = [&](const char * batch_env_val) {
            ScopedEnv e_b("LLAMA_DSPINE_BATCH_MULTI_SEQ", batch_env_val);
            EmbeddedHttpServer srv({
                "llama-server",
                "-m", tgt_path,
                "--spec-draft-model", dft_base_path,
                "--spec-type", "draft-dspine",
                "--spec-draft-n-max", "4",
                "--spec-draft-n-min", "1",
                "--spec-draft-p-min", "0.0",
                "-c", "1024",
                "--parallel", "4",
                "--no-kv-unified",
                "-b", "128",
                "-ub", "128",
                "-fa", "on",
                "--no-warmup",
                "-ngl", "0",
                "-t", "4",
            });

            std::mutex mtx;
            std::condition_variable cv;
            int ready = 0;
            std::vector<completion_res> results(4);
            std::vector<std::thread> threads;
            for (int s = 0; s < 4; ++s) {
                threads.emplace_back([&, s]() {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        ++ready;
                        if (ready == 4) cv.notify_all();
                        else cv.wait(lk, [&]() { return ready == 4; });
                    }
                    results[(size_t) s] = post_completion(srv, srv_prompts[(size_t) s], kPredict, s);
                });
            }
            for (auto & th : threads) th.join();
            return results;
        };

        const auto res_ser = run_srv_p4("0");
        const auto res_bat = run_srv_p4("1");
        for (int s = 0; s < 4; ++s) {
            CHECK(res_ser[s].status == 200 && res_bat[s].status == 200);
            CHECK(res_bat[s].tokens    == res_ser[s].tokens);
            CHECK(res_bat[s].draft_n   == res_ser[s].draft_n);
            CHECK(res_bat[s].draft_acc == res_ser[s].draft_acc);
            CHECK(res_bat[s].draft_n > 0);
        }
        std::printf("  C4  Server --parallel 4 BATCH=1 vs BATCH=0: PASS (4/4 slots exact tokens + exact draft_n/draft_acc)\n");
    }
}

} // namespace

int main() {
    common_log_set_verbosity_thold(1);
    llama_backend_init();

    const char * tmp_root = std::getenv("TMPDIR");
    if (!tmp_root || !*tmp_root) tmp_root = "/tmp";
    TempDirGuard tmp(std::string(tmp_root) + "/test_dspine_multiseq_" + std::to_string((long) getpid()));

    const std::string tgt_path = tmp.path + "/synth_qwen4.gguf";
    const std::string dft_path = tmp.path + "/synth_dspine.gguf";

    llama_model_ptr model_tgt = build_and_save_synth_qwen4(tgt_path, 1337);
    write_synth_dspine_gguf(dft_path, 4242);

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu_dev, nullptr };
    mp.devices = devs;
    llama_model_ptr model_dft(llama_model_load_from_file(dft_path.c_str(), mp));
    CHECK(model_dft != nullptr);
    CHECK(llama_model_is_dspine(model_dft.get()));

    test_part_a_multistream_kv(model_tgt.get(), model_dft.get());
    test_part_b1_speculative_deferred_rows(model_tgt.get(), model_dft.get());
    test_part_b1b_tree_verify_process_rows_logits(model_tgt.get(), model_dft.get());
    test_part_b2_server_multislot_e2e(tgt_path, dft_path);
    test_part_c_batched_multiseq_parity(model_tgt.get(), model_dft.get(), tgt_path, dft_path, tmp.path);

    llama_backend_free();
    std::printf("test-dspine-multiseq: ALL PASS\n");
    return 0;
}
