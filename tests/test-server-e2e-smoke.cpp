// Fast (< 15s) host CPU end-to-end smoke test suite for the HTTP server glue layer:
//   server_routes + server_context + update_slots() + real loopback HTTP (127.0.0.1:0).
//
// Zero external model files required: synthesizes tiny (< 2 MiB) Llama and Qwen4 GGUF
// fixtures into a per-PID temporary directory and tears down all threads, sockets, and
// temporary files cleanly via RAII.
//
// Coverage:
//   Case 1: Multi-turn chat + prefix cache hit (n_past > 0) + temp=0/seed=42 determinism
//           over real HTTP (/health, /v1/chat/completions, /completion, /slots/:id?action=erase).
//   Case 2: --kv-paged on-demand page growth + multi-turn consistency + idle/erase auto-trim
//           reclamation (Llama multi-slot + Qwen4 hybrid smoke + Case 2C IDLE_EVICT HTTP
//           multi-turn auto-restore and missing/corrupted backing-file graceful degradation).
//   Case 3: Speculative decoding end-to-end (target + draft synthetic GGUF pair), verifying
//           temp=0 token-for-token mathematical equivalence against pure target on both
//           cold prompts and prefix-cached follow-up turns (low-accept & high-accept drafts).
//   Case 4: Edge/error/boundary resilience (malformed JSON, empty prompt/messages, oversized
//           prompt exceeding n_ctx, invalid slot actions, /slots & /props & /metrics queries,
//           and concurrent mid-stream client disconnect cancellation without SIGABRT or deadlock).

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
#include "server-context-impl.h"
#include "server-http.h"
#include "speculative.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <dirent.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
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

#define CHECK(cond) check_cond((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_cond((cond), #cond, (msg), __LINE__)
#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        const bool _ok = (cond);                                                \
        check_cond(_ok, #cond, (msg), __LINE__);                                \
        if (!_ok) {                                                             \
            throw std::runtime_error(std::string("REQUIRE failed: ") + (msg));  \
        }                                                                       \
    } while (0)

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
            std::string child = dir + "/" + ent->d_name;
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

size_t get_file_size_bytes(const std::string & path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        return 0;
    }
    return static_cast<size_t>(st.st_size);
}

size_t get_process_rss_bytes() {
    std::ifstream f("/proc/self/statm");
    size_t vm_pages = 0;
    size_t rss_pages = 0;
    if (f >> vm_pages >> rss_pages) {
        const long page_sz = ::sysconf(_SC_PAGESIZE);
        if (page_sz > 0) {
            return rss_pages * static_cast<size_t>(page_sz);
        }
    }
    return 0;
}

size_t get_kv_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [buft, data] : llama_get_memory_breakdown(ctx)) {
        (void) buft;
        total += data.context;
    }
    return total;
}

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen(static_cast<uint32_t>(hasher(tensor->name) + *static_cast<const size_t *>(userdata)));
    // Use well-separated deterministic weights so greedy argmax logits have crisp margins
    // across batch sizes (essential for speculative verification equivalence on CPU).
    std::normal_distribution<float> dis(0.0f, 0.15f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

void populate_spm_vocab_and_chat_template(
        gguf_context * gguf,
        llama_model_saver & ms,
        const char * custom_chat_template = nullptr) {
    constexpr size_t kVocabSize = 128;

    ms.add_kv(LLM_KV_VOCAB_SIZE,        static_cast<uint32_t>(kVocabSize));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,   "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID,  static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID,  static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID,  static_cast<uint32_t>(0));
    ms.add_kv(LLM_KV_TOKENIZER_CHAT_TEMPLATE,
              custom_chat_template != nullptr
                  ? custom_chat_template
                  : "{% for message in messages %}"
                    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
                    "{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    std::vector<std::string> tok_strs(kVocabSize);
    std::vector<const char *> tok_ptrs(kVocabSize);
    std::vector<float> tok_scores(kVocabSize, 0.0f);
    std::vector<int32_t> tok_types(kVocabSize, 1); // LLAMA_TOKEN_TYPE_NORMAL

    tok_strs[0] = "<unk>"; tok_types[0] = 2; // UNKNOWN
    tok_strs[1] = "<s>";   tok_types[1] = 3; // CONTROL
    tok_strs[2] = "</s>";  tok_types[2] = 3; // CONTROL
    tok_strs[3] = "\xe2\x96\x81"; // SentencePiece whitespace (U+2581)

    // Printable ASCII '!' (33) .. '~' (126): 94 tokens -> indices 4..97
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
    tok_types[99]  = 3; // CONTROL: <|im_start|>
    tok_types[100] = 3; // CONTROL: <|im_end|>
    tok_types[125] = 3; // CONTROL: <think>
    tok_types[126] = 3; // CONTROL: </think>

    for (size_t i = 0; i < kVocabSize; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }

    gguf_set_arr_str(gguf,  "tokenizer.ggml.tokens",     tok_ptrs.data(),   tok_ptrs.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  tok_types.size());
}

llama_model_ptr init_cpu_synthetic_model(gguf_context * gguf, size_t seed) {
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

std::string write_synthetic_llama_gguf(
        const std::string & path,
        uint32_t n_layer,
        uint32_t n_ctx_train,
        size_t seed) {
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
    populate_spm_vocab_and_chat_template(gguf.get(), ms);

    llama_model_ptr model = init_cpu_synthetic_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic llama model init failed");
    llama_model_save_to_file(model.get(), path.c_str());

    const size_t sz = get_file_size_bytes(path);
    REQUIRE(sz > 0 && sz < 2u * 1024u * 1024u, "synthetic llama GGUF must be < 2 MiB");
    return path;
}

std::string write_synthetic_qwen4_gguf(
        const std::string & path,
        uint32_t n_layer,
        uint32_t n_ctx_train,
        size_t seed,
        const char * custom_chat_template = nullptr) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_QWEN4EXP, gguf.get());

    const uint32_t n_embd      = 64;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head; // 16
    const uint32_t n_ff        = 64;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_QWEN4EXP));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx_train);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,      static_cast<uint32_t>(4)); // 3 GDN : 1 Full-Attn
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head_kv);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       n_embd_head);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         n_embd_head);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,      std::vector<uint32_t>({4, 4, 4, 4}));
    populate_spm_vocab_and_chat_template(gguf.get(), ms, custom_chat_template);

    // Hyper-connections & QSA Lightning Indexer
    ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,       static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,    static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, static_cast<uint32_t>(16));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      static_cast<uint32_t>(8));
    std::vector<uint32_t> comp_ratios(n_layer, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) {
            comp_ratios[il] = 4;
        }
    }
    ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, comp_ratios);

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

    llama_model_ptr model = init_cpu_synthetic_model(gguf.get(), seed);
    REQUIRE(model != nullptr, "synthetic qwen4 model init failed");
    llama_model_save_to_file(model.get(), path.c_str());

    const size_t sz = get_file_size_bytes(path);
    REQUIRE(sz > 0 && sz < 2u * 1024u * 1024u, "synthetic qwen4 GGUF must be < 2 MiB");
    return path;
}

// Synthesize a tiny 1-layer DFlash2 selector draft GGUF compatible with write_synthetic_qwen4_gguf()
// (same vocab=128, n_embd=64, target_layers=[0, 2], selector_top_k=4, selector_rank=16, block_size=8).
std::string write_synthetic_dflash2_gguf(
        const std::string & path,
        uint32_t n_layer,
        uint32_t n_ctx_train,
        size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DFLASH, gguf.get());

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
    populate_spm_vocab_and_chat_template(gguf.get(), ms);
    ms.add_kv(LLM_KV_TOKENIZER_MASK_ID,           static_cast<uint32_t>(0));

    // Build all DFlash2 selector tensors directly in a host ggml_context and serialize to GGUF.
    const uint32_t n_embd_inp  = 2 * n_embd; // 2 extracted target layers [0, 2]
    const uint32_t n_embd_gqa  = n_embd_head * n_head_kv;
    const uint32_t conv_k      = 3;
    const uint32_t conv_g      = 4;
    const uint32_t conv_proj   = 2 * conv_k * (n_embd / conv_g);

    const size_t ctx_bytes = 8u * 1024u * 1024u;
    std::vector<uint8_t> mem_buf(ctx_bytes);
    ggml_init_params gip = { /*mem_size=*/ ctx_bytes, /*mem_buffer=*/ mem_buf.data(), /*no_alloc=*/ false };
    ggml_context * gctx = ggml_init(gip);
    REQUIRE(gctx != nullptr, "ggml_init for synthetic dflash2 tensors failed");

    auto add_tensor_1d = [&](const char * name, int64_t ne0, bool is_norm) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        if (is_norm) {
            std::fill(data, data + ne0, 1.0f);
        } else {
            std::hash<std::string> h;
            std::mt19937 gen(static_cast<uint32_t>(h(name) + seed));
            std::normal_distribution<float> dis(0.0f, 0.12f);
            for (int64_t i = 0; i < ne0; ++i) {
                data[i] = dis(gen);
            }
        }
        gguf_add_tensor(gguf.get(), t);
    };
    auto add_tensor_2d = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        std::hash<std::string> h;
        std::mt19937 gen(static_cast<uint32_t>(h(name) + seed));
        std::normal_distribution<float> dis(0.0f, 0.12f);
        for (int64_t i = 0; i < ne0 * ne1; ++i) {
            data[i] = dis(gen);
        }
        gguf_add_tensor(gguf.get(), t);
    };
    auto add_tensor_3d = [&](const char * name, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        std::hash<std::string> h;
        std::mt19937 gen(static_cast<uint32_t>(h(name) + seed));
        std::normal_distribution<float> dis(0.0f, 0.12f);
        for (int64_t i = 0; i < ne0 * ne1 * ne2; ++i) {
            data[i] = dis(gen);
        }
        gguf_add_tensor(gguf.get(), t);
    };

    add_tensor_2d("output.weight",               n_embd,     vocab_size);
    add_tensor_2d("selector_predecessor.weight", sel_rank,   vocab_size);
    add_tensor_2d("selector_successor.weight",   sel_rank,   vocab_size);
    add_tensor_2d("selector_hidden.weight",      n_embd,     sel_rank);
    add_tensor_2d("fc.weight",                   n_embd_inp, n_embd);
    add_tensor_1d("enc.output_norm.weight",      n_embd,     true);
    add_tensor_1d("output_norm.weight",          n_embd,     true);

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_tensor_1d((p + "attn_norm.weight").c_str(),      n_embd,      true);
        add_tensor_2d((p + "attn_q.weight").c_str(),         n_embd,      n_embd_head * n_head);
        add_tensor_2d((p + "attn_k.weight").c_str(),         n_embd,      n_embd_gqa);
        add_tensor_2d((p + "attn_v.weight").c_str(),         n_embd,      n_embd_gqa);
        add_tensor_2d((p + "attn_output.weight").c_str(),    n_embd_head * n_head, n_embd);
        add_tensor_1d((p + "attn_q_norm.weight").c_str(),    n_embd_head, true);
        add_tensor_1d((p + "attn_k_norm.weight").c_str(),    n_embd_head, true);
        add_tensor_1d((p + "ffn_norm.weight").c_str(),       n_embd,      true);
        add_tensor_2d((p + "ffn_gate.weight").c_str(),       n_embd,      n_ff);
        add_tensor_2d((p + "ffn_down.weight").c_str(),       n_ff,        n_embd);
        add_tensor_2d((p + "ffn_up.weight").c_str(),         n_embd,      n_ff);
        add_tensor_3d((p + "attn_conv_base").c_str(),        n_embd,      conv_k, 2);
        add_tensor_2d((p + "attn_conv_proj.weight").c_str(), n_embd,      conv_proj);
        add_tensor_3d((p + "ffn_conv_base").c_str(),         n_embd,      conv_k, 2);
        add_tensor_2d((p + "ffn_conv_proj.weight").c_str(),  n_embd,      conv_proj);
    }

    REQUIRE(gguf_write_to_file(gguf.get(), path.c_str(), false), "gguf_write_to_file failed for synthetic dflash2");
    ggml_free(gctx);

    const size_t sz = get_file_size_bytes(path);
    REQUIRE(sz > 0 && sz < 2u * 1024u * 1024u, "synthetic dflash2 GGUF must be < 2 MiB");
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

// ---------------------------------------------------------------------------
// Embedded real loopback HTTP server wiring httplib::Server -> server_routes
// -> server_context::start_loop(), matching tools/server/server-http.cpp.
// Binds to 127.0.0.1:0 (OS-assigned ephemeral port) with deterministic RAII cleanup.
// ---------------------------------------------------------------------------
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
        REQUIRE(common_params_parse(static_cast<int>(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SERVER),
                "common_params_parse failed");
        params.fit_params = false;

        REQUIRE(ctx_server.load_model(params), "server_context::load_model failed");

        routes = std::make_unique<server_routes>(params, ctx_server);
        routes->update_meta(ctx_server);

        http_srv = std::make_unique<httplib::Server>();
        http_srv->set_read_timeout(10, 0);
        http_srv->set_write_timeout(10, 0);
        http_srv->set_exception_handler([](const httplib::Request &, httplib::Response & res, const std::exception_ptr & ep) {
            std::string msg = "unknown exception";
            try {
                if (ep) {
                    std::rethrow_exception(ep);
                }
            } catch (const std::exception & e) {
                msg = e.what();
            } catch (...) {
            }
            res.status = 400;
            res.set_content(
                safe_json_to_str(json {
                    {"error", format_error_response(msg, ERROR_TYPE_INVALID_REQUEST)}
                }),
                "application/json; charset=utf-8");
        });

        register_get("/health",               routes->get_health);
        register_get("/v1/health",            routes->get_health);
        register_get("/props",                routes->get_props);
        register_get("/slots",                routes->get_slots);
        register_post("/slots/:id_slot",      routes->post_slots);
        register_get("/metrics",              routes->get_metrics);
        register_post("/completion",          routes->post_completions);
        register_post("/completions",         routes->post_completions);
        register_post("/v1/completions",      routes->post_completions_oai);
        register_post("/v1/chat/completions", routes->post_chat_completions);
        register_post("/tokenize",            routes->post_tokenize);

        port = http_srv->bind_to_any_port("127.0.0.1");
        REQUIRE(port > 0, "bind_to_any_port(127.0.0.1) failed");

        worker_thread = std::thread([this]() {
            ctx_server.start_loop();
        });

        http_thread = std::thread([this]() {
            http_srv->listen_after_bind();
        });
        http_srv->wait_until_ready();
    }

    ~EmbeddedHttpServer() {
        stop();
    }

    EmbeddedHttpServer(const EmbeddedHttpServer &) = delete;
    EmbeddedHttpServer & operator=(const EmbeddedHttpServer &) = delete;

    void stop() {
        if (http_srv) {
            http_srv->stop();
        }
        if (http_thread.joinable()) {
            http_thread.join();
        }
        ctx_server.terminate();
        if (worker_thread.joinable()) {
            worker_thread.join();
        }
    }

    httplib::Client make_client() const {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(15, 0);
        cli.set_write_timeout(10, 0);
        return cli;
    }

    void add_post_route(const std::string & path, const server_http_context::handler_t & handler) {
        register_post(path, handler);
    }

private:
    static std::map<std::string, std::string> collect_params(const httplib::Request & req) {
        std::map<std::string, std::string> out;
        for (const auto & [k, v] : req.params) {
            out[k] = v;
        }
        for (const auto & [k, v] : req.path_params) {
            out[k] = v;
        }
        return out;
    }

    static std::map<std::string, std::string> collect_headers(const httplib::Request & req) {
        std::map<std::string, std::string> out;
        for (const auto & [k, v] : req.headers) {
            out[k] = v;
        }
        return out;
    }

    static std::string build_query_string(const httplib::Request & req) {
        std::string qs;
        for (const auto & [k, v] : req.params) {
            if (!qs.empty()) {
                qs += '&';
            }
            qs += httplib::encode_query_component(k) + "=" + httplib::encode_query_component(v);
        }
        return qs;
    }

    static void dispatch_route(
            const server_http_context::handler_t & handler,
            const httplib::Request & req,
            httplib::Response & res) {
        auto request = std::make_unique<server_http_req>(server_http_req{
            collect_params(req),
            collect_headers(req),
            req.path,
            build_query_string(req),
            req.body,
            {},
            req.is_connection_closed
        });

        server_http_res_ptr response;
        try {
            response = handler(*request);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(
                safe_json_to_str(json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}
                }),
                "application/json; charset=utf-8");
            return;
        }

        if (!response) {
            res.status = 500;
            res.set_content(
                safe_json_to_str(json {
                    {"error", format_error_response("null route response", ERROR_TYPE_SERVER)}
                }),
                "application/json; charset=utf-8");
            return;
        }

        res.status = response->status;
        for (const auto & [k, v] : response->headers) {
            res.set_header(k, v);
        }

        if (response->is_stream()) {
            const std::string content_type = response->content_type;
            std::shared_ptr<server_http_req> q_ptr = std::move(request);
            std::shared_ptr<server_http_res> r_ptr = std::move(response);
            res.set_chunked_content_provider(
                content_type,
                [r_ptr](size_t, const httplib::DataSink & sink) -> bool {
                    std::string chunk;
                    const bool has_next = r_ptr->next(chunk);
                    if (!chunk.empty()) {
                        if (!sink.write(chunk.data(), chunk.size())) {
                            return false;
                        }
                    }
                    if (!has_next) {
                        sink.done();
                    }
                    return has_next;
                },
                [q_ptr, r_ptr](bool) mutable {
                    r_ptr.reset();
                    q_ptr.reset();
                });
        } else {
            res.set_content(response->data, response->content_type);
        }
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

json http_post_json(httplib::Client & cli, const std::string & path, const json & body, int * out_status = nullptr) {
    auto res = cli.Post(path, body.dump(), "application/json");
    REQUIRE(res != nullptr, "HTTP POST failed: " + path);
    if (out_status) {
        *out_status = res->status;
    }
    return json::parse(res->body);
}

json http_get_json(httplib::Client & cli, const std::string & path, int * out_status = nullptr) {
    auto res = cli.Get(path);
    REQUIRE(res != nullptr, "HTTP GET failed: " + path);
    if (out_status) {
        *out_status = res->status;
    }
    return json::parse(res->body);
}

std::vector<int32_t> extract_tokens(const json & resp) {
    REQUIRE(resp.contains("tokens") && resp.at("tokens").is_array(), "response missing tokens array");
    std::vector<int32_t> out;
    out.reserve(resp.at("tokens").size());
    for (const auto & v : resp.at("tokens")) {
        out.push_back(v.get<int32_t>());
    }
    return out;
}

void erase_slot_via_http(httplib::Client & cli, int id_slot) {
    int status = 0;
    auto res = cli.Post("/slots/" + std::to_string(id_slot) + "?action=erase", "{}", "application/json");
    REQUIRE(res != nullptr, "POST /slots/:id?action=erase failed");
    status = res->status;
    CHECK_MSG(status == 200, "slot erase status=" + std::to_string(status));
}

// Synchronize via GET /slots (issues high-priority METRICS task on worker loop so idle
// update_slots() and maybe_trim_kv_memory() have completed before inspecting context state).
json sync_and_get_slots(httplib::Client & cli) {
    int status = 0;
    json slots = http_get_json(cli, "/slots", &status);
    CHECK_MSG(status == 200, "GET /slots status=" + std::to_string(status));
    CHECK(slots.is_array());
    return slots;
}

bool wait_all_slots_idle(httplib::Client & cli, size_t expected_slots = 0) {
    for (int attempt = 0; attempt < 60; ++attempt) {
        int st = 0;
        json slots = http_get_json(cli, "/slots", &st);
        if (st == 200 && slots.is_array() && (expected_slots == 0 || slots.size() == expected_slots)) {
            bool busy = false;
            for (const auto & s : slots) {
                if (s.value("is_processing", false)) {
                    busy = true;
                    break;
                }
            }
            if (!busy) {
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

std::string find_idle_offload_file(const std::string & dir) {
    DIR * d = ::opendir(dir.c_str());
    if (!d) {
        return "";
    }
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

int count_idle_offload_files(const std::string & dir) {
    DIR * d = ::opendir(dir.c_str());
    if (!d) {
        return 0;
    }
    int count = 0;
    while (struct dirent * ent = ::readdir(d)) {
        if (std::strncmp(ent->d_name, "llama_kv_idle_", 14) == 0) {
            ++count;
        }
    }
    ::closedir(d);
    return count;
}

std::vector<int32_t> tokenize_via_http(httplib::Client & cli, const std::string & text, bool add_special) {
    int st = 0;
    json resp = http_post_json(cli, "/tokenize", {
        {"content", text},
        {"add_special", add_special},
    }, &st);
    CHECK_MSG(st == 200, "POST /tokenize status=" + std::to_string(st));
    return extract_tokens(resp);
}

// ---------------------------------------------------------------------------
// Case 1: Multi-turn continuation + Prefix Cache hit (n_past > 0) + determinism
// ---------------------------------------------------------------------------
void test_case1_multiturn_prefix_cache_and_determinism(
        const std::string & gguf_path,
        const std::string & slot_dir) {
    std::printf("\n[Case 1] Multi-turn chat + prefix cache hit (n_past > 0) + temp=0/seed=42 determinism...\n");

    EmbeddedHttpServer srv({
        "llama-server", "-m", gguf_path,
        "-c", "512", "--parallel", "2",
        "--slots", "--slot-save-path", slot_dir,
        "--no-warmup", "-ngl", "0", "-t", "2",
    });

    auto cli = srv.make_client();

    // Verify /health
    {
        int status = 0;
        json health = http_get_json(cli, "/health", &status);
        CHECK(status == 200);
        CHECK(health.value("status", "") == "ok");
    }

    // 1A. Multi-turn /v1/chat/completions with shared prefix hitting KV cache (n_past > 0)
    const std::string sys_msg  = "system check alpha beta gamma delta prefix cache test";
    const std::string user_t1  = "hello world turn one query context memory";
    const std::string user_t2  = "hello world turn two follow up reply check";

    int status = 0;
    json chat_t1 = http_post_json(cli, "/v1/chat/completions", {
        {"messages", {
            {{"role", "system"}, {"content", sys_msg}},
            {{"role", "user"},   {"content", user_t1}},
        }},
        {"max_tokens", 12},
        {"temperature", 0.0},
        {"seed", 42},
        {"cache_prompt", true},
        {"ignore_eos", true},
        {"id_slot", 0},
    }, &status);
    CHECK_MSG(status == 200, "chat turn 1 status=" + std::to_string(status));
    REQUIRE(chat_t1.contains("choices") && !chat_t1["choices"].empty(), "chat turn 1 choices");
    const std::string reply_t1 = chat_t1["choices"][0]["message"]["content"].get<std::string>();
    CHECK(!reply_t1.empty());
    REQUIRE(chat_t1.contains("timings"), "chat turn 1 timings");
    const int t1_prompt_n    = chat_t1["timings"].value("prompt_n", 0);
    const int t1_predicted_n = chat_t1["timings"].value("predicted_n", 0);
    CHECK(t1_prompt_n > 0);
    CHECK(t1_predicted_n == 12);

    json chat_t2 = http_post_json(cli, "/v1/chat/completions", {
        {"messages", {
            {{"role", "system"},    {"content", sys_msg}},
            {{"role", "user"},      {"content", user_t1}},
            {{"role", "assistant"}, {"content", reply_t1}},
            {{"role", "user"},      {"content", user_t2}},
        }},
        {"max_tokens", 12},
        {"temperature", 0.0},
        {"seed", 42},
        {"cache_prompt", true},
        {"ignore_eos", true},
        {"id_slot", 0},
    }, &status);
    CHECK_MSG(status == 200, "chat turn 2 status=" + std::to_string(status));
    REQUIRE(chat_t2.contains("choices") && !chat_t2["choices"].empty(), "chat turn 2 choices");
    const std::string reply_t2 = chat_t2["choices"][0]["message"]["content"].get<std::string>();
    CHECK(!reply_t2.empty());
    REQUIRE(chat_t2.contains("timings"), "chat turn 2 timings");
    const int t2_cache_n     = chat_t2["timings"].value("cache_n", 0);
    const int t2_prompt_n    = chat_t2["timings"].value("prompt_n", 0);
    const int t2_predicted_n = chat_t2["timings"].value("predicted_n", 0);
    CHECK_MSG(t2_cache_n > 0, "expected prefix cache hit (cache_n > 0), got " + std::to_string(t2_cache_n));
    CHECK(t2_prompt_n > 0);
    CHECK(t2_predicted_n == 12);

    std::printf("  /v1/chat/completions: T1(prompt=%d, pred=%d) -> T2(cache=%d, prompt=%d, pred=%d)\n",
                t1_prompt_n, t1_predicted_n, t2_cache_n, t2_prompt_n, t2_predicted_n);

    // 1B. /completion prefix-cache hit + deterministic reproducibility + cached == cold equivalence
    erase_slot_via_http(cli, 0);

    const std::string p1 = "alpha beta gamma delta hello world prefix cache smoke check ";
    const std::string p2 = p1 + "turn two server client status query";

    auto run_cmpl = [&](const std::string & prompt) -> json {
        int st = 0;
        json resp = http_post_json(cli, "/completion", {
            {"prompt", prompt},
            {"n_predict", 16},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK_MSG(st == 200, "/completion status=" + std::to_string(st));
        return resp;
    };

    json runA_t1 = run_cmpl(p1);
    json runA_t2 = run_cmpl(p2);
    const int cacheA_t2 = runA_t2["timings"].value("cache_n", 0);
    const int promptA_t1 = runA_t1["timings"].value("prompt_n", 0);
    CHECK_MSG(cacheA_t2 >= promptA_t1 && cacheA_t2 > 0,
              "expected runA_t2 cache_n >= runA_t1 prompt_n (" + std::to_string(cacheA_t2) + " vs " + std::to_string(promptA_t1) + ")");

    // Repeat identical sequence after erasing slot 0 -> must reproduce bit-for-bit
    erase_slot_via_http(cli, 0);
    json runB_t1 = run_cmpl(p1);
    json runB_t2 = run_cmpl(p2);
    CHECK(extract_tokens(runA_t1) == extract_tokens(runB_t1));
    CHECK(extract_tokens(runA_t2) == extract_tokens(runB_t2));
    CHECK(runA_t1.value("content", "") == runB_t1.value("content", ""));
    CHECK(runA_t2.value("content", "") == runB_t2.value("content", ""));

    // Run p2 completely cold (cache_n == 0) -> must match prefix-cached runA_t2 token-for-token
    erase_slot_via_http(cli, 0);
    json runCold_t2 = run_cmpl(p2);
    CHECK(runCold_t2["timings"].value("cache_n", -1) == 0);
    CHECK(extract_tokens(runCold_t2) == extract_tokens(runA_t2));
    CHECK(runCold_t2.value("content", "") == runA_t2.value("content", ""));

    std::printf("  /completion: T1->T2 cache_n=%d (reproducible & matches cold eval token-for-token)\n", cacheA_t2);
}

// ---------------------------------------------------------------------------
// Case 2: --kv-paged on-demand page growth + idle/erase auto-trim + hybrid smoke
// ---------------------------------------------------------------------------
void test_case2_kv_paged_growth_and_idle_trim(
        const std::string & llama_gguf,
        const std::string & qwen4_gguf,
        const std::string & slot_dir,
        const std::string & offload_dir) {
    std::printf("\n[Case 2] --kv-paged on-demand growth, multi-turn consistency, and idle/erase auto-trim...\n");

    // Measure baseline non-paged full KV bytes for 1024-token context
    size_t full_kv_bytes = 0;
    {
        common_params p_full;
        std::vector<std::string> argv = {
            "llama-server", "-m", llama_gguf,
            "-c", "1024", "--parallel", "2", "--kv-unified",
            "--no-warmup", "-ngl", "0", "-t", "2", "--no-kv-paged",
        };
        auto argv_ptrs = to_argv(argv);
        REQUIRE(common_params_parse(static_cast<int>(argv_ptrs.size()), argv_ptrs.data(), p_full, LLAMA_EXAMPLE_SERVER),
                "baseline non-paged params parse failed");
        p_full.fit_params = false;
        server_context s_full;
        REQUIRE(s_full.load_model(p_full), "baseline non-paged load_model failed");
        full_kv_bytes = get_kv_bytes(s_full.get_llama_context());
        REQUIRE(full_kv_bytes > 0, "baseline non-paged KV bytes > 0");
    }

    // 2A. Real HTTP server with --kv-paged (page_size=128, init_pages=1, n_ctx=1024, 2 unified slots)
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", llama_gguf,
            "-c", "1024", "--parallel", "2",
            "--kv-unified", "--no-cache-idle-slots",
            "--kv-paged", "--kv-page-size", "128", "--kv-paged-init-pages", "1",
            "--slots", "--slot-save-path", slot_dir,
            "--no-warmup", "-ngl", "0", "-t", "2",
        });

        llama_context * lctx = srv.ctx_server.get_llama_context();
        REQUIRE(lctx != nullptr, "paged server llama_context");
        const size_t kv_init  = get_kv_bytes(lctx);
        const size_t rss_init = get_process_rss_bytes();
        CHECK(kv_init > 0);
        CHECK_MSG(kv_init * 4 <= full_kv_bytes,
                  "expected paged init KV (" + std::to_string(kv_init) + ") <= 1/4 full KV (" + std::to_string(full_kv_bytes) + ")");

        auto cli = srv.make_client();

        // Build two distinct prompts ~320 tokens each so both cross multiple 128-token pages
        // while staying comfortably inside the 1024-token unified KV pool across 2 slots.
        std::string long_p0;
        std::string long_p1;
        for (int i = 0; i < 8; ++i) {
            long_p0 += "alpha beta gamma delta paged cache turn ";
            long_p1 += "hello world smoke server client memory ";
        }

        int st = 0;
        json r0_t1 = http_post_json(cli, "/completion", {
            {"prompt", long_p0},
            {"n_predict", 10},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK(st == 200);
        CHECK(r0_t1["timings"].value("prompt_n", 0) > 200);
        CHECK(r0_t1["timings"].value("predicted_n", 0) == 10);
        sync_and_get_slots(cli);
        const size_t kv_after_s0 = get_kv_bytes(lctx);
        CHECK_MSG(kv_after_s0 > kv_init, "expected paged KV growth after slot 0");

        // Follow-up turn on slot 0 -> prefix cache hit + consistency
        json r0_t2 = http_post_json(cli, "/completion", {
            {"prompt", long_p0 + "follow up check"},
            {"n_predict", 10},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK(st == 200);
        CHECK(r0_t2["timings"].value("cache_n", 0) > 200);

        // Slot 1 grows paged KV further
        json r1_t1 = http_post_json(cli, "/completion", {
            {"prompt", long_p1},
            {"n_predict", 10},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 1},
        }, &st);
        CHECK(st == 200);
        sync_and_get_slots(cli);
        const size_t kv_peak = get_kv_bytes(lctx);
        CHECK_MSG(kv_peak > kv_after_s0, "expected paged KV peak > kv_after_s0");

        // Erase slot 0 via HTTP -> interior pages reclaimed while slot 1 cache stays intact
        erase_slot_via_http(cli, 0);
        sync_and_get_slots(cli);
        const size_t kv_after_erase0 = get_kv_bytes(lctx);
        CHECK_MSG(kv_after_erase0 < kv_peak,
                  "expected auto-trim after slot 0 erase (" + std::to_string(kv_after_erase0) + " < " + std::to_string(kv_peak) + ")");

        // Confirm slot 1 cached prefix is still intact and usable
        json r1_t2 = http_post_json(cli, "/completion", {
            {"prompt", long_p1 + "status check"},
            {"n_predict", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"ignore_eos", true},
            {"id_slot", 1},
        }, &st);
        CHECK(st == 200);
        CHECK(r1_t2["timings"].value("cache_n", 0) > 200);

        // Erase slot 1 -> all slots empty -> auto-trim all the way back to init_pages (1 page)
        erase_slot_via_http(cli, 1);
        sync_and_get_slots(cli);
        const size_t kv_after_erase1 = get_kv_bytes(lctx);
        const size_t rss_after_trim  = get_process_rss_bytes();
        CHECK_MSG(kv_after_erase1 == kv_init,
                  "expected full trim back to kv_init (" + std::to_string(kv_after_erase1) + " vs " + std::to_string(kv_init) + ")");

        // Post-trim request works cleanly and matches determinism
        json r_post = http_post_json(cli, "/completion", {
            {"prompt", "alpha beta gamma delta"},
            {"n_predict", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK(st == 200);
        CHECK(r_post["timings"].value("predicted_n", 0) == 8);

        std::printf("  Llama paged KV: init=%zu B (full=%zu B), peak=%zu B, after_erase0=%zu B, after_erase1=%zu B (RSS delta=%.2f MiB)\n",
                    kv_init, full_kv_bytes, kv_peak, kv_after_erase0, kv_after_erase1,
                    static_cast<double>(static_cast<int64_t>(rss_after_trim) - static_cast<int64_t>(rss_init)) / (1024.0 * 1024.0));
    }

    // 2B. Tiny Qwen4 hybrid (3 GDN + 1 Full-Attn) --kv-paged multi-turn HTTP smoke.
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", qwen4_gguf,
            "-c", "512", "--parallel", "1",
            "--kv-paged", "--kv-page-size", "64", "--kv-paged-init-pages", "1",
            "-fa", "on",
            "--slots", "--slot-save-path", slot_dir,
            "--no-warmup", "-ngl", "0", "-t", "2",
        });

        auto cli = srv.make_client();
        int st = 0;

        const std::string q4_p1 = "alpha beta gamma delta paged context memory check ";
        json q4_t1 = http_post_json(cli, "/completion", {
            {"prompt", q4_p1},
            {"n_predict", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK(st == 200);
        CHECK(q4_t1["timings"].value("predicted_n", 0) == 8);

        json q4_t2 = http_post_json(cli, "/completion", {
            {"prompt", q4_p1 + "turn two query"},
            {"n_predict", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK(st == 200);
        CHECK(q4_t2["timings"].value("cache_n", 0) > 0);
        CHECK(q4_t2["timings"].value("predicted_n", 0) == 8);

        // Erase slot and verify clean recovery on Turn 3
        erase_slot_via_http(cli, 0);
        sync_and_get_slots(cli);

        json q4_t3 = http_post_json(cli, "/completion", {
            {"prompt", q4_p1},
            {"n_predict", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK(st == 200);
        CHECK(extract_tokens(q4_t3) == extract_tokens(q4_t1));

        std::printf("  Qwen4 hybrid paged HTTP smoke: T1->T2(cache=%d)->erase->T3(exact match) PASS\n",
                    q4_t2["timings"].value("cache_n", 0));
    }

    // 2C. Qwen4 hybrid (3 GDN + 1 Full-Attn) IDLE_EVICT HTTP multi-turn E2E regression:
    //     - 2C-1: Normal auto-restore after llama_context_kv_flash_offload(ctx, true)
    //             (verifies HTTP 200, 0 SIGABRT, cache_n > 0, token-exact match vs un-evicted ref).
    //     - 2C-2: Graceful degradation when IDLE_EVICT backing file is deleted or truncated
    //             (verifies HTTP 200, 0 SIGABRT, clean re-prefill cache_n == 0, token-exact match).
    {
        constexpr int kPredict = 10;
        const std::vector<std::string> q4_argv = {
            "llama-server", "-m", qwen4_gguf,
            "-c", "512", "--parallel", "1",
            "--kv-paged", "--kv-page-size", "64", "--kv-paged-init-pages", "1",
            "-fa", "on",
            "--slots", "--metrics", "--slot-save-path", slot_dir,
            "--no-warmup", "-ngl", "0", "-t", "1",
        };

        // Build ~70-token Turn 1 prompt so Qwen4 hybrid crosses a 64-token KV page boundary
        // even before Turn 1 finishes, exercising multi-page + recurrent GDN IDLE_EVICT.
        const std::string p1_str =
            "alpha beta gamma delta paged context memory check server client status "
            "hello world query reply token stream cache prefix alpha beta gamma delta "
            "paged context memory check server client status hello world ";
        const std::string s2_str = "turn two query reply check ";
        const std::string s3_str = "turn three follow up status check ";

        auto run_tok_cmpl = [&](httplib::Client & cli, const std::vector<int32_t> & prompt_toks, const char * label) -> json {
            int st = 0;
            json resp = http_post_json(cli, "/completion", {
                {"prompt", prompt_toks},
                {"n_predict", kPredict},
                {"temperature", 0.0},
                {"seed", 42},
                {"cache_prompt", true},
                {"return_tokens", true},
                {"ignore_eos", true},
                {"id_slot", 0},
            }, &st);
            CHECK_MSG(st == 200, std::string(label) + " status=" + std::to_string(st));
            REQUIRE(resp.contains("timings"), std::string(label) + " missing timings");
            CHECK_MSG(resp["timings"].value("predicted_n", 0) == kPredict,
                      std::string(label) + " predicted_n=" + std::to_string(resp["timings"].value("predicted_n", 0)));
            return resp;
        };

        // Reference un-evicted baseline across Turn 1 -> Turn 2 -> Turn 3
        std::vector<int32_t> toks_t1;
        std::vector<int32_t> toks_t2;
        std::vector<int32_t> toks_t3;
        std::vector<int32_t> ref_t1_toks;
        std::vector<int32_t> ref_t2_toks;
        std::vector<int32_t> ref_t3_toks;
        std::string ref_t1_content;
        std::string ref_t2_content;
        std::string ref_t3_content;
        int ref_t2_cache_n = 0;
        int ref_t3_cache_n = 0;
        {
            EmbeddedHttpServer srv_ref(q4_argv);
            auto cli_ref = srv_ref.make_client();

            toks_t1 = tokenize_via_http(cli_ref, p1_str, /*add_special=*/true);
            const auto toks_s2 = tokenize_via_http(cli_ref, s2_str, /*add_special=*/false);
            const auto toks_s3 = tokenize_via_http(cli_ref, s3_str, /*add_special=*/false);
            REQUIRE(toks_t1.size() > 64, "Case 2C Turn 1 prompt should span >1 KV page (64 tokens)");

            json ref_t1 = run_tok_cmpl(cli_ref, toks_t1, "Case 2C ref T1");
            ref_t1_toks    = extract_tokens(ref_t1);
            ref_t1_content = ref_t1.value("content", "");
            CHECK(static_cast<int>(ref_t1_toks.size()) == kPredict);

            toks_t2 = toks_t1;
            toks_t2.insert(toks_t2.end(), ref_t1_toks.begin(), ref_t1_toks.end());
            toks_t2.insert(toks_t2.end(), toks_s2.begin(), toks_s2.end());

            json ref_t2 = run_tok_cmpl(cli_ref, toks_t2, "Case 2C ref T2");
            ref_t2_toks    = extract_tokens(ref_t2);
            ref_t2_content = ref_t2.value("content", "");
            ref_t2_cache_n = ref_t2["timings"].value("cache_n", 0);
            CHECK_MSG(ref_t2_cache_n > 0, "Case 2C ref T2 expected cache_n > 0");

            toks_t3 = toks_t2;
            toks_t3.insert(toks_t3.end(), ref_t2_toks.begin(), ref_t2_toks.end());
            toks_t3.insert(toks_t3.end(), toks_s3.begin(), toks_s3.end());

            json ref_t3 = run_tok_cmpl(cli_ref, toks_t3, "Case 2C ref T3");
            ref_t3_toks    = extract_tokens(ref_t3);
            ref_t3_content = ref_t3.value("content", "");
            ref_t3_cache_n = ref_t3["timings"].value("cache_n", 0);
            CHECK_MSG(ref_t3_cache_n > 0, "Case 2C ref T3 expected cache_n > 0");
        }

        // Subject server: real HTTP multi-turn + IDLE_EVICT normal restore & missing/corrupt file recovery
        {
            EmbeddedHttpServer srv(q4_argv);
            llama_context * lctx = srv.ctx_server.get_llama_context();
            REQUIRE(lctx != nullptr, "Case 2C llama_context");
            llama_memory_t mem = llama_get_memory(lctx);
            REQUIRE(mem != nullptr, "Case 2C llama_memory");
            llama_context_set_kv_offload_dir(lctx, offload_dir.c_str());

            auto cli = srv.make_client();

            auto trigger_idle_evict = [&](const char * phase) {
                CHECK_MSG(wait_all_slots_idle(cli, 1), std::string(phase) + " wait_all_slots_idle");
                const size_t freed = srv.ctx_server.kv_flash_offload(/*idle_full_evict=*/true);
                CHECK_MSG(freed > 0, std::string(phase) + " expected kv_flash_offload freed > 0");
                CHECK_MSG(llama_memory_is_evicted(mem), std::string(phase) + " expected llama_memory_is_evicted == true");
                CHECK_MSG(llama_memory_seq_pos_min(mem, 0) == -1,
                          std::string(phase) + " expected llama_memory_seq_pos_min == -1 while evicted");
                CHECK_MSG(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT,
                          std::string(phase) + " expected kv_offload_mode == IDLE_EVICT");
            };

            // Turn 1: populate prefix cache over real HTTP
            json got_t1 = run_tok_cmpl(cli, toks_t1, "Case 2C T1");
            CHECK(extract_tokens(got_t1) == ref_t1_toks);
            CHECK(got_t1.value("content", "") == ref_t1_content);

            // 2C-1: Trigger IDLE_EVICT -> HTTP Turn 2 auto-restores with prefix cache hit (cache_n > 0)
            trigger_idle_evict("Case 2C-1");
            CHECK_MSG(count_idle_offload_files(offload_dir) == 1, "Case 2C-1 expected 1 idle backing file");

            json got_t2 = run_tok_cmpl(cli, toks_t2, "Case 2C-1 T2");
            const int t2_cache_n = got_t2["timings"].value("cache_n", 0);
            CHECK_MSG(t2_cache_n > 0, "Case 2C-1 expected prefix cache hit (cache_n > 0), got " + std::to_string(t2_cache_n));
            CHECK_MSG(t2_cache_n == ref_t2_cache_n,
                      "Case 2C-1 expected prefix cache parity with un-evicted reference (" +
                      std::to_string(t2_cache_n) + " vs " + std::to_string(ref_t2_cache_n) + ")");
            CHECK(extract_tokens(got_t2) == ref_t2_toks);
            CHECK(got_t2.value("content", "") == ref_t2_content);

            CHECK(wait_all_slots_idle(cli, 1));
            CHECK(!llama_memory_is_evicted(mem));
            CHECK(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);

            // 2C-2a: Trigger IDLE_EVICT -> delete backing file -> HTTP Turn 3 degrades gracefully (cache_n == 0)
            trigger_idle_evict("Case 2C-2a");
            const std::string idle_file_del = find_idle_offload_file(offload_dir);
            REQUIRE(!idle_file_del.empty(), "Case 2C-2a idle backing file not found");
            REQUIRE(std::remove(idle_file_del.c_str()) == 0, "Case 2C-2a failed to delete idle backing file");

            json got_t3_del = run_tok_cmpl(cli, toks_t3, "Case 2C-2a T3 (deleted file)");
            const int t3_del_cache_n = got_t3_del["timings"].value("cache_n", -1);
            CHECK_MSG(t3_del_cache_n == 0,
                      "Case 2C-2a expected graceful re-prefill (cache_n == 0), got " + std::to_string(t3_del_cache_n));
            CHECK(extract_tokens(got_t3_del) == ref_t3_toks);
            CHECK(got_t3_del.value("content", "") == ref_t3_content);

            CHECK(wait_all_slots_idle(cli, 1));
            CHECK(!llama_memory_is_evicted(mem));
            CHECK(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);

            // 2C-2b: Trigger IDLE_EVICT -> truncate backing file mid-body -> HTTP Turn 3 degrades gracefully (cache_n == 0)
            trigger_idle_evict("Case 2C-2b");
            const std::string idle_file_corrupt = find_idle_offload_file(offload_dir);
            REQUIRE(!idle_file_corrupt.empty(), "Case 2C-2b idle backing file not found");
            struct stat st_corrupt{};
            REQUIRE(::stat(idle_file_corrupt.c_str(), &st_corrupt) == 0 && st_corrupt.st_size > 256,
                    "Case 2C-2b expected idle backing file > 256 bytes");
            REQUIRE(::truncate(idle_file_corrupt.c_str(), st_corrupt.st_size / 2) == 0,
                    "Case 2C-2b failed to truncate idle backing file");

            json got_t3_corrupt = run_tok_cmpl(cli, toks_t3, "Case 2C-2b T3 (truncated file)");
            const int t3_corrupt_cache_n = got_t3_corrupt["timings"].value("cache_n", -1);
            CHECK_MSG(t3_corrupt_cache_n == 0,
                      "Case 2C-2b expected graceful re-prefill (cache_n == 0), got " + std::to_string(t3_corrupt_cache_n));
            CHECK(extract_tokens(got_t3_corrupt) == ref_t3_toks);
            CHECK(got_t3_corrupt.value("content", "") == ref_t3_content);

            CHECK(wait_all_slots_idle(cli, 1));
            CHECK(!llama_memory_is_evicted(mem));
            CHECK(llama_context_get_pressure_stats(lctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_NONE);

            // Confirm /metrics and /health remain clean after recovery
            auto metrics_res = cli.Get("/metrics");
            REQUIRE(metrics_res != nullptr, "Case 2C GET /metrics failed");
            CHECK(metrics_res->status == 200);
            int health_st = 0;
            json health = http_get_json(cli, "/health", &health_st);
            CHECK(health_st == 200 && health.value("status", "") == "ok");

            std::printf("  Qwen4 hybrid IDLE_EVICT HTTP E2E (Case 2C): T1->evict->T2(cache=%d, exact)->evict+del->T3(cache=%d, exact)->evict+trunc->T3(cache=%d, exact) PASS\n",
                        t2_cache_n, t3_del_cache_n, t3_corrupt_cache_n);
        }

        // Verify zero leaked backing files remain after server teardown
        CHECK_MSG(count_idle_offload_files(offload_dir) == 0,
                  "Case 2C leaked idle offload backing files in " + offload_dir);
    }
}

// ---------------------------------------------------------------------------
// Case 3: Speculative decoding end-to-end (Target + Draft synthetic GGUFs)
//         temp=0 mathematical equivalence with pure target across multi-turn
// ---------------------------------------------------------------------------
void test_case3_speculative_decoding_equivalence(
        const std::string & target_gguf,
        const std::string & draft_gguf) {
    std::printf("\n[Case 3] Speculative decoding end-to-end (target + draft) temp=0 exact equivalence...\n");

    const std::string prompt_t1 = "alpha beta gamma delta spec smoke server check ";
    const std::string prompt_t2 = prompt_t1 + "turn two prefix cache token reply";
    constexpr int kPredict = 20;

    auto run_two_turns = [&](EmbeddedHttpServer & srv) -> std::pair<json, json> {
        auto cli = srv.make_client();
        int st1 = 0;
        int st2 = 0;
        json r1 = http_post_json(cli, "/completion", {
            {"prompt", prompt_t1},
            {"n_predict", kPredict},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st1);
        CHECK_MSG(st1 == 200, "spec turn 1 status=" + std::to_string(st1));

        json r2 = http_post_json(cli, "/completion", {
            {"prompt", prompt_t2},
            {"n_predict", kPredict},
            {"temperature", 0.0},
            {"seed", 42},
            {"cache_prompt", true},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st2);
        CHECK_MSG(st2 == 200, "spec turn 2 status=" + std::to_string(st2));
        return {std::move(r1), std::move(r2)};
    };

    // Baseline pure target server (no draft)
    std::vector<int32_t> ref_toks_t1;
    std::vector<int32_t> ref_toks_t2;
    std::string ref_content_t1;
    std::string ref_content_t2;
    {
        EmbeddedHttpServer srv_ref({
            "llama-server", "-m", target_gguf,
            "-c", "512", "--parallel", "1",
            "--no-warmup", "-ngl", "0", "-t", "1",
        });
        auto [r1, r2] = run_two_turns(srv_ref);
        ref_toks_t1    = extract_tokens(r1);
        ref_toks_t2    = extract_tokens(r2);
        ref_content_t1 = r1.value("content", "");
        ref_content_t2 = r2.value("content", "");
        CHECK(static_cast<int>(ref_toks_t1.size()) == kPredict);
        CHECK(static_cast<int>(ref_toks_t2.size()) == kPredict);
        CHECK(r2["timings"].value("cache_n", 0) > 0);
    }

    // 3A. Independent 1-layer draft (exercises verification + rejection + KV rollback)
    {
        EmbeddedHttpServer srv_spec({
            "llama-server", "-m", target_gguf,
            "--spec-draft-model", draft_gguf,
            "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
            "-c", "512", "--parallel", "1",
            "--no-warmup", "-ngl", "0", "-t", "1",
        });
        auto [r1, r2] = run_two_turns(srv_spec);
        const int d1 = r1["timings"].value("draft_n", 0);
        const int a1 = r1["timings"].value("draft_n_accepted", 0);
        const int d2 = r2["timings"].value("draft_n", 0);
        const int a2 = r2["timings"].value("draft_n_accepted", 0);
        CHECK_MSG(d1 > 0, "expected specA turn 1 draft_n > 0");
        CHECK_MSG(d2 > 0, "expected specA turn 2 draft_n > 0");
        CHECK(r2["timings"].value("cache_n", 0) > 0);
        CHECK(extract_tokens(r1) == ref_toks_t1);
        CHECK(extract_tokens(r2) == ref_toks_t2);
        CHECK(r1.value("content", "") == ref_content_t1);
        CHECK(r2.value("content", "") == ref_content_t2);

        std::printf("  SpecA (1L independent draft): T1(draft=%d, acc=%d), T2(draft=%d, acc=%d, cache=%d) -> 100%% exact match\n",
                    d1, a1, d2, a2, r2["timings"].value("cache_n", 0));
    }

    // 3B. Self-draft (high-acceptance multi-token commit path)
    {
        EmbeddedHttpServer srv_spec_hi({
            "llama-server", "-m", target_gguf,
            "--spec-draft-model", target_gguf,
            "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
            "-c", "512", "--parallel", "1",
            "--no-warmup", "-ngl", "0", "-t", "1",
        });
        auto [r1, r2] = run_two_turns(srv_spec_hi);
        const int d1 = r1["timings"].value("draft_n", 0);
        const int a1 = r1["timings"].value("draft_n_accepted", 0);
        const int d2 = r2["timings"].value("draft_n", 0);
        const int a2 = r2["timings"].value("draft_n_accepted", 0);
        CHECK_MSG(d1 > 0 && a1 > 0, "expected specB turn 1 draft_n > 0 && draft_n_accepted > 0");
        CHECK_MSG(d2 > 0 && a2 > 0, "expected specB turn 2 draft_n > 0 && draft_n_accepted > 0");
        CHECK(r2["timings"].value("cache_n", 0) > 0);
        CHECK(extract_tokens(r1) == ref_toks_t1);
        CHECK(extract_tokens(r2) == ref_toks_t2);
        CHECK(r1.value("content", "") == ref_content_t1);
        CHECK(r2.value("content", "") == ref_content_t2);

        std::printf("  SpecB (self-draft high-accept): T1(draft=%d, acc=%d), T2(draft=%d, acc=%d, cache=%d) -> 100%% exact match\n",
                    d1, a1, d2, a2, r2["timings"].value("cache_n", 0));
    }
}

// Send an HTTP streaming POST /completion over a raw POSIX socket, read initial chunks,
// and abruptly close the TCP socket mid-stream to exercise server cancellation cleanup.
bool send_streaming_request_and_abort_early(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }

    struct timeval tv{};
    tv.tv_sec  = 5;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return false;
    }

    const std::string body = json({
        {"prompt", "alpha beta gamma delta stream cancel check"},
        {"n_predict", 128},
        {"stream", true},
        {"ignore_eos", true},
        {"temperature", 0.0},
        {"seed", 42},
    }).dump();

    std::ostringstream req;
    req << "POST /completion HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;

    const std::string raw = req.str();
    size_t sent = 0;
    while (sent < raw.size()) {
        ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, 0);
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        sent += static_cast<size_t>(n);
    }

    // Wait until we receive at least one SSE chunk ("data:") then abruptly close socket
    std::string received;
    char buf[512];
    for (int iter = 0; iter < 16; ++iter) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        received.append(buf, static_cast<size_t>(n));
        if (received.find("data:") != std::string::npos) {
            break;
        }
    }

    ::close(fd);
    return !received.empty();
}

// ---------------------------------------------------------------------------
// Case 4: Empty/malformed/oversized/boundary requests, /slots & /props, and
//         concurrent mid-stream client cancellation resilience
// ---------------------------------------------------------------------------
void test_case4_edge_cases_errors_and_cancellation(
        const std::string & gguf_path,
        const std::string & slot_dir) {
    std::printf("\n[Case 4] Edge/error/oversized requests, /slots & /props & /metrics, and concurrent cancellation...\n");

    EmbeddedHttpServer srv({
        "llama-server", "-m", gguf_path,
        "-c", "256", "--parallel", "2",
        "--slots", "--props", "--metrics",
        "--slot-save-path", slot_dir,
        "--no-warmup", "-ngl", "0", "-t", "2",
    });

    auto cli = srv.make_client();

    // 4A. Metadata endpoints: /health, /props, /slots, /metrics
    {
        int st = 0;
        json health = http_get_json(cli, "/health", &st);
        CHECK(st == 200);
        CHECK(health.value("status", "") == "ok");

        json props = http_get_json(cli, "/props", &st);
        CHECK(st == 200);
        CHECK(props.value("total_slots", 0) == 2);
        CHECK(props.contains("default_generation_settings"));
        CHECK(props["default_generation_settings"].value("n_ctx", 0) > 0);

        json slots = http_get_json(cli, "/slots", &st);
        CHECK(st == 200);
        CHECK(slots.is_array() && slots.size() == 2);

        auto metrics_res = cli.Get("/metrics");
        REQUIRE(metrics_res != nullptr, "GET /metrics failed");
        CHECK(metrics_res->status == 200);
        CHECK(metrics_res->body.find("llamacpp:prompt_tokens_total") != std::string::npos);
    }

    // 4B. Malformed JSON & empty body -> graceful 4xx error, server survives
    {
        auto r_bad = cli.Post("/completion", "{not valid json", "application/json");
        REQUIRE(r_bad != nullptr, "malformed JSON request returned null");
        CHECK_MSG(r_bad->status >= 400 && r_bad->status < 500,
                  "expected 4xx for malformed JSON, got " + std::to_string(r_bad->status));

        auto r_empty_body = cli.Post("/completion", "", "application/json");
        REQUIRE(r_empty_body != nullptr, "empty body request returned null");
        CHECK_MSG(r_empty_body->status >= 400 && r_empty_body->status < 500,
                  "expected 4xx for empty body, got " + std::to_string(r_empty_body->status));
    }

    // 4C. Empty prompt & empty chat messages -> handled cleanly without abort
    {
        auto r_empty_prompt = cli.Post("/completion",
                                       json({{"prompt", ""}, {"n_predict", 4}, {"temperature", 0.0}}).dump(),
                                       "application/json");
        REQUIRE(r_empty_prompt != nullptr, "empty prompt request returned null");
        CHECK_MSG(r_empty_prompt->status == 200 || (r_empty_prompt->status >= 400 && r_empty_prompt->status < 500),
                  "unexpected status for empty prompt: " + std::to_string(r_empty_prompt->status));

        auto r_empty_msgs = cli.Post("/v1/chat/completions",
                                     json({{"messages", json::array()}, {"max_tokens", 4}}).dump(),
                                     "application/json");
        REQUIRE(r_empty_msgs != nullptr, "empty messages request returned null");
        CHECK_MSG(r_empty_msgs->status == 200 || (r_empty_msgs->status >= 400 && r_empty_msgs->status < 500),
                  "unexpected status for empty messages: " + std::to_string(r_empty_msgs->status));
    }

    // 4D. Oversized prompt (> slot n_ctx = 128 and > total n_ctx = 256) -> rejected cleanly
    {
        std::string huge_prompt;
        for (int i = 0; i < 80; ++i) {
            huge_prompt += "alpha beta gamma delta hello world ";
        }
        auto r_huge = cli.Post("/completion",
                               json({{"prompt", huge_prompt}, {"n_predict", 8}, {"temperature", 0.0}}).dump(),
                               "application/json");
        REQUIRE(r_huge != nullptr, "oversized prompt request returned null");
        CHECK_MSG(r_huge->status == 400 || r_huge->status == 200,
                  "unexpected status for oversized prompt: " + std::to_string(r_huge->status));
        if (r_huge->status == 400) {
            json err = json::parse(r_huge->body);
            CHECK(err.contains("error"));
            std::printf("  oversized prompt cleanly rejected with HTTP 400 (%s)\n",
                        err["error"].value("type", "error").c_str());
        } else {
            std::printf("  oversized prompt safely truncated with HTTP 200\n");
        }
    }

    // 4E. Invalid slot action, non-numeric slot ID, and wrap-around slot ID -> no crash
    {
        auto r_bad_action = cli.Post("/slots/0?action=bogus", "{}", "application/json");
        REQUIRE(r_bad_action != nullptr, "bogus slot action returned null");
        CHECK(r_bad_action->status >= 400 && r_bad_action->status < 500);

        auto r_nan_id = cli.Post("/slots/notanumber?action=erase", "{}", "application/json");
        REQUIRE(r_nan_id != nullptr, "non-numeric slot erase returned null");
        CHECK(r_nan_id->status >= 400 && r_nan_id->status < 500);

        auto r_wrap_id = cli.Post("/slots/999?action=erase", "{}", "application/json");
        REQUIRE(r_wrap_id != nullptr, "wrap-around slot erase returned null");
        CHECK(r_wrap_id->status == 200 || (r_wrap_id->status >= 400 && r_wrap_id->status < 500));
    }

    // 4F. Concurrent mid-stream client cancellation + simultaneous healthy completion
    {
        std::atomic<bool> cancel_got_bytes{false};
        std::atomic<bool> concurrent_ok{false};

        std::thread t_cancel([&]() {
            try {
                cancel_got_bytes.store(send_streaming_request_and_abort_early(srv.port));
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Case 4F t_cancel exception: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "Case 4F t_cancel unknown exception\n");
            }
        });

        std::thread t_good([&]() {
            try {
                auto cli2 = srv.make_client();
                int st = 0;
                json resp = http_post_json(cli2, "/completion", {
                    {"prompt", "hello world server status check"},
                    {"n_predict", 12},
                    {"temperature", 0.0},
                    {"seed", 42},
                    {"ignore_eos", true},
                }, &st);
                if (st == 200 && resp.contains("timings") && resp["timings"].value("predicted_n", 0) == 12) {
                    concurrent_ok.store(true);
                }
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Case 4F t_good exception: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "Case 4F t_good unknown exception\n");
            }
        });

        t_cancel.join();
        t_good.join();

        CHECK(cancel_got_bytes.load());
        CHECK(concurrent_ok.load());
    }

    // 4G. Verify all slots return to idle and server stays completely healthy
    {
        bool all_idle = false;
        for (int attempt = 0; attempt < 60; ++attempt) {
            int st = 0;
            json slots = http_get_json(cli, "/slots", &st);
            if (st == 200 && slots.is_array() && slots.size() == 2) {
                bool busy = false;
                for (const auto & s : slots) {
                    if (s.value("is_processing", false)) {
                        busy = true;
                        break;
                    }
                }
                if (!busy) {
                    all_idle = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        CHECK_MSG(all_idle, "all slots should return to idle after cancelled stream");

        int st = 0;
        json health = http_get_json(cli, "/health", &st);
        CHECK(st == 200 && health.value("status", "") == "ok");

        json final_resp = http_post_json(cli, "/completion", {
            {"prompt", "alpha beta gamma"},
            {"n_predict", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"ignore_eos", true},
        }, &st);
        CHECK(st == 200);
        CHECK(final_resp["timings"].value("predicted_n", 0) == 8);
    }

    std::printf("  Edge/error/boundary + concurrent cancellation checks PASS (all slots idle, server healthy)\n");
}

// ============================================================================
// Case 5: Loopback-only server_http_context (App built-in Local API path):
//   - /health, /v1/models, /v1/chat/completions (non-stream + SSE stream)
//   - Host / Origin 403 loopback guard & Bearer API key enforcement
//   - Port bind conflict returns false cleanly (no crash / thread leak)
//   - Stop + join while an SSE stream is actively in flight (zero deadlock/UAF)
//   - Stop -> restart on the same server_context + IDLE_EVICT auto-restore
// ============================================================================
void test_case5_loopback_http_lifecycle_and_security(
        const std::string & target_gguf,
        const std::string & offload_dir) {
    std::printf("\n=== Case 5: Loopback-only server_http_context lifecycle, security & in-flight stop ===\n");

    std::vector<std::string> argv = {
        "llama-server", "-m", target_gguf,
        "-c", "512", "--parallel", "1",
        "--kv-paged", "--kv-page-size", "64", "--kv-paged-init-pages", "1",
        "-fa", "on",
        "--no-warmup", "-ngl", "0", "-t", "1",
    };

    common_params params;
    auto argv_ptrs = to_argv(argv);
    REQUIRE(common_params_parse(static_cast<int>(argv_ptrs.size()), argv_ptrs.data(), params, LLAMA_EXAMPLE_SERVER),
            "Case 5: common_params_parse failed");
    params.fit_params = false;
    server_context ctx_server;
    REQUIRE(ctx_server.load_model(params), "Case 5: load_model failed");
    llama_context_set_kv_offload_dir(ctx_server.get_llama_context(), offload_dir.c_str());

    std::thread worker([&ctx_server]() {
        ctx_server.start_loop();
    });

    auto stop_worker = [&]() {
        ctx_server.terminate();
        if (worker.joinable()) {
            worker.join();
        }
    };

    try {
        auto start_loopback_http = [&](int req_port, const std::string & api_key,
                                       std::unique_ptr<server_routes> & out_routes,
                                       std::unique_ptr<server_http_context> & out_http) -> bool {
            common_params http_params;
            http_params.port = req_port;
            http_params.ui = false;
            http_params.n_threads_http = 2;
            http_params.timeout_read = 5;
            http_params.timeout_write = 5;
            if (!api_key.empty()) {
                http_params.api_keys.push_back(api_key);
            }
            auto routes = std::make_unique<server_routes>(params, ctx_server);
            routes->update_meta(ctx_server);
            auto http = std::make_unique<server_http_context>();
            if (!http->init(http_params, /*loopback_only=*/true)) {
                return false;
            }
            http->get("/health", routes->get_health);
            http->get("/v1/models", routes->get_models);
            http->post("/v1/chat/completions", routes->post_chat_completions);
            http->is_ready.store(true);
            if (!http->start()) {
                return false;
            }
            out_routes = std::move(routes);
            out_http = std::move(http);
            return true;
        };

        std::unique_ptr<server_routes> routes;
        std::unique_ptr<server_http_context> http;
        const std::string secret = "local-api-secret-42";
        REQUIRE(start_loopback_http(0, secret, routes, http), "Case 5: loopback server_http_context start failed");
        const int bound_port = http->port;
        CHECK(bound_port > 0);
        CHECK(http->hostname == "127.0.0.1");

        // 5A. Security: Host/Origin 403 + API key enforcement
        {
            httplib::Client cli("127.0.0.1", bound_port);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(15, 0);

            auto r_health = cli.Get("/health");
            REQUIRE(r_health != nullptr, "/health request failed");
            CHECK(r_health->status == 200);

            auto r_models_unauth = cli.Get("/v1/models");
            REQUIRE(r_models_unauth != nullptr, "unauth /v1/models request failed");
            CHECK(r_models_unauth->status == 401);

            httplib::Headers auth_hdr = {{"Authorization", "Bearer " + secret}};
            auto r_models_auth = cli.Get("/v1/models", auth_hdr);
            REQUIRE(r_models_auth != nullptr, "auth /v1/models request failed");
            CHECK(r_models_auth->status == 200);
            json models_j = json::parse(r_models_auth->body);
            CHECK(models_j.contains("data") && models_j["data"].is_array() && !models_j["data"].empty());

            httplib::Headers bad_host = {{"Host", "evil.example:8080"}};
            auto r_bad_host = cli.Get("/health", bad_host);
            REQUIRE(r_bad_host != nullptr, "bad Host request failed");
            CHECK(r_bad_host->status == 403);

            httplib::Headers bad_origin = {{"Origin", "https://evil.example"}};
            auto r_bad_origin = cli.Get("/health", bad_origin);
            REQUIRE(r_bad_origin != nullptr, "bad Origin request failed");
            CHECK(r_bad_origin->status == 403);

            // Non-streaming chat completion
            const json chat_req = {
                {"model", "local"},
                {"messages", {{{"role", "user"}, {"content", "hello world"}}}},
                {"max_tokens", 6},
                {"temperature", 0.0},
                {"seed", 42},
                {"stream", false},
            };
            auto r_chat = cli.Post("/v1/chat/completions", auth_hdr, chat_req.dump(), "application/json");
            REQUIRE(r_chat != nullptr, "non-stream /v1/chat/completions failed");
            CHECK(r_chat->status == 200);
            json chat_j = json::parse(r_chat->body);
            CHECK(chat_j.contains("choices") && !chat_j["choices"].empty());

            // Streaming SSE chat completion
            const json sse_req = {
                {"model", "local"},
                {"messages", {{{"role", "user"}, {"content", "alpha beta"}}}},
                {"max_tokens", 6},
                {"temperature", 0.0},
                {"seed", 42},
                {"stream", true},
            };
            auto r_sse = cli.Post("/v1/chat/completions", auth_hdr, sse_req.dump(), "application/json");
            REQUIRE(r_sse != nullptr, "SSE /v1/chat/completions failed");
            CHECK(r_sse->status == 200);
            CHECK(r_sse->body.find("data: ") != std::string::npos);
            CHECK(r_sse->body.find("[DONE]") != std::string::npos);
        }

        // 5B. Port conflict: binding a second server_http_context to the occupied port returns false cleanly
        {
            std::unique_ptr<server_routes> conflict_routes;
            std::unique_ptr<server_http_context> conflict_http;
            const bool started_dup = start_loopback_http(bound_port, "", conflict_routes, conflict_http);
            CHECK_MSG(!started_dup, "binding to an occupied loopback port must fail cleanly");
        }

        // 5C. Stop + join HTTP server WHILE a streaming completion is actively in flight
        {
            std::atomic<bool> got_chunk{false};
            std::thread stream_client([bound_port, &secret, &got_chunk]() {
                httplib::Client cli("127.0.0.1", bound_port);
                cli.set_connection_timeout(5, 0);
                cli.set_read_timeout(15, 0);
                httplib::Headers auth_hdr = {{"Authorization", "Bearer " + secret}};
                const json req_body = {
                    {"model", "local"},
                    {"messages", {{{"role", "user"}, {"content", "hello alpha beta gamma"}}}},
                    {"max_tokens", 200},
                    {"temperature", 0.0},
                    {"ignore_eos", true},
                    {"stream", true},
                };
                cli.Post(
                    "/v1/chat/completions",
                    auth_hdr,
                    req_body.dump(),
                    "application/json",
                    [&got_chunk](const char *, size_t len) {
                        if (len > 0) {
                            got_chunk.store(true);
                        }
                        return true;
                    });
            });

            const auto wait_start = std::chrono::steady_clock::now();
            while (!got_chunk.load() &&
                   std::chrono::steady_clock::now() - wait_start < std::chrono::seconds(5)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK_MSG(got_chunk.load(), "streaming client should receive initial SSE chunk before stop");

            const auto stop_t0 = std::chrono::steady_clock::now();
            http->stop();
            if (http->thread.joinable()) {
                http->thread.join();
            }
            http.reset();
            routes.reset();
            const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - stop_t0).count();
            CHECK_MSG(stop_ms < 5000, "in-flight HTTP stop+join should finish promptly");

            if (stream_client.joinable()) {
                stream_client.join();
            }
        }

        // 5D. Restart loopback HTTP on the same server_context + IDLE_EVICT auto-restore
        {
            REQUIRE(start_loopback_http(0, "", routes, http), "Case 5D: restart loopback HTTP failed");
            const int port2 = http->port;
            CHECK(port2 > 0);

            // Trigger IDLE_EVICT via owner-thread serialized server_context::kv_flash_offload(),
            // which defers cleanly until the async cancel from Case 5C drains and all slots are idle.
            llama_context * ctx = ctx_server.get_llama_context();
            REQUIRE(ctx != nullptr, "Case 5D: get_llama_context returned null");
            const size_t freed = ctx_server.kv_flash_offload(/*idle_full_evict=*/true);
            CHECK_MSG(freed > 0, "Case 5D: expected kv_flash_offload freed > 0 after Case 5C cancel");
            CHECK_MSG(llama_context_get_pressure_stats(ctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT,
                      "Case 5D: expected kv_offload_mode == IDLE_EVICT");

            httplib::Client cli("127.0.0.1", port2);
            cli.set_connection_timeout(5, 0);
            cli.set_read_timeout(15, 0);
            const json chat_req = {
                {"model", "local"},
                {"messages", {{{"role", "user"}, {"content", "hello world"}}}},
                {"max_tokens", 6},
                {"temperature", 0.0},
                {"seed", 42},
                {"stream", false},
            };
            auto r_after = cli.Post("/v1/chat/completions", chat_req.dump(), "application/json");
            REQUIRE(r_after != nullptr, "Case 5D: /v1/chat/completions after IDLE_EVICT failed");
            CHECK(r_after->status == 200);
            json after_j = json::parse(r_after->body);
            CHECK(after_j.contains("choices") && !after_j["choices"].empty());

            http->stop();
            if (http->thread.joinable()) {
                http->thread.join();
            }
            http.reset();
            routes.reset();
        }

        // 5E. Deterministic concurrency regression: tight in-flight cancel vs kv_flash_offload(true)
        //     (both cancel-before-offload and offload-deferred-until-cancel) + pressure owner cb idle signal
        {
            static std::atomic<int> s_cb_busy_seen{0};
            static std::mutex idle_mutex;
            static std::condition_variable idle_cv;
            static bool idle_seen = false;
            s_cb_busy_seen.store(0, std::memory_order_relaxed);

            ctx_server.set_moe_pressure_owner_cb([](llama_context *, bool all_slots_idle) {
                if (all_slots_idle) {
                    std::lock_guard<std::mutex> lock(idle_mutex);
                    idle_seen = true;
                    idle_cv.notify_one();
                } else {
                    s_cb_busy_seen.fetch_add(1, std::memory_order_relaxed);
                }
            });

            llama_context * ctx = ctx_server.get_llama_context();
            REQUIRE(ctx != nullptr, "Case 5E: get_llama_context returned null");
            llama_memory_t mem = llama_get_memory(ctx);
            REQUIRE(mem != nullptr, "Case 5E: llama_get_memory returned null");
            const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
            REQUIRE(vocab != nullptr, "Case 5E: llama_model_get_vocab returned null");
            const llama_tokens stress_prompt = common_tokenize(vocab, "hello alpha beta gamma delta", true, false);
            REQUIRE(!stress_prompt.empty(), "Case 5E: tokenize failed");

            for (int iter = 0; iter < 12; ++iter) {
                auto rd = ctx_server.get_response_reader();
                server_task task(SERVER_TASK_TYPE_COMPLETION);
                task.id                   = rd.get_new_id();
                task.params.n_predict     = 400;
                task.params.cache_prompt  = true;
                task.params.stream        = true;
                task.params.sampling.temp = 0.0f;
                task.params.sampling.seed = 42;
                task.params.sampling.ignore_eos = true;
                task.tokens.insert(stress_prompt);
                rd.post_task(std::move(task));

                // Wait for the first partial token so slot 0 is actively inside update_slots() decoding.
                auto first_chunk = rd.next([]() { return false; });
                REQUIRE(first_chunk != nullptr && !first_chunk->is_error(),
                        "Case 5E: expected initial partial chunk on iter " + std::to_string(iter));

                size_t freed = 0;
                if ((iter % 2) == 0) {
                    // Race A: async CANCEL posted immediately before kv_flash_offload(true) without sleeping.
                    rd.stop();
                    freed = ctx_server.kv_flash_offload(/*idle_full_evict=*/true);
                } else {
                    // Race B: kv_flash_offload(true) queued while slot is still busy (forces defer path),
                    // then async CANCEL releases the slot and unblocks the deferred offload.
                    struct ThreadJoiner {
                        std::thread t;
                        ~ThreadJoiner() {
                            if (t.joinable()) {
                                t.join();
                            }
                        }
                    } cancel_joiner{std::thread([&rd]() {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        rd.stop();
                    })};
                    freed = ctx_server.kv_flash_offload(/*idle_full_evict=*/true);
                }

                CHECK_MSG(freed > 0, "Case 5E: expected kv_flash_offload freed > 0 on iter " + std::to_string(iter));
                CHECK_MSG(llama_memory_is_evicted(mem),
                          "Case 5E: expected memory evicted on iter " + std::to_string(iter));
                CHECK_MSG(llama_context_get_pressure_stats(ctx).kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT,
                          "Case 5E: expected IDLE_EVICT mode on iter " + std::to_string(iter));

                // Follow-up non-streaming completion must auto-restore KV cleanly and succeed.
                auto rd2 = ctx_server.get_response_reader();
                server_task t2(SERVER_TASK_TYPE_COMPLETION);
                t2.id                   = rd2.get_new_id();
                t2.params.n_predict     = 4;
                t2.params.cache_prompt  = true;
                t2.params.stream        = false;
                t2.params.sampling.temp = 0.0f;
                t2.params.sampling.seed = 42;
                t2.tokens.insert(stress_prompt);
                rd2.post_task(std::move(t2));
                auto r2 = rd2.next([]() { return false; });
                REQUIRE(r2 != nullptr && !r2->is_error(),
                        "Case 5E: follow-up completion after IDLE_EVICT failed on iter " + std::to_string(iter));
                CHECK_MSG(!llama_memory_is_evicted(mem),
                          "Case 5E: expected KV auto-restored on iter " + std::to_string(iter));
            }

            {
                std::lock_guard<std::mutex> lock(idle_mutex);
                idle_seen = false;
            }
            ctx_server.wakeup();
            // A metrics reply is posted while the queue drains, before update_slots().
            // Wait for the worker callback itself before unregistering it.
            {
                auto rd_m = ctx_server.get_response_reader();
                server_task tm(SERVER_TASK_TYPE_METRICS);
                tm.id = rd_m.get_new_id();
                rd_m.post_task(std::move(tm));
                auto rm = rd_m.next([]() { return false; });
                REQUIRE(rm != nullptr && !rm->is_error(), "Case 5E: metrics sync failed");
            }
            {
                std::unique_lock<std::mutex> lock(idle_mutex);
                CHECK_MSG(idle_cv.wait_for(lock, std::chrono::seconds(5), [] { return idle_seen; }),
                          "Case 5E: pressure owner callback should observe all_slots_idle == true when idle");
            }
            ctx_server.set_moe_pressure_owner_cb(nullptr);
            CHECK_MSG(s_cb_busy_seen.load(std::memory_order_relaxed) > 0,
                      "Case 5E: pressure owner callback should observe all_slots_idle == false while decoding");
        }
    } catch (...) {
        ctx_server.set_moe_pressure_owner_cb(nullptr);
        stop_worker();
        throw;
    }

    stop_worker();
    // Post-terminate kv_flash_offload must return 0 immediately without deadlocking.
    CHECK_MSG(ctx_server.kv_flash_offload(/*idle_full_evict=*/true) == 0,
              "Case 5E: kv_flash_offload after terminate() must return 0 cleanly");
    std::printf("  Loopback HTTP lifecycle, security, port-conflict, in-flight stop & IDLE_EVICT PASS\n");
}

// ============================================================================
// Case 6: Server-Context E2E Stage-3 DDTree + DFlash2 (Qwen4Exp Hybrid Target)
// ============================================================================
enum class injection_mode { immediate, deferred, two_slots, with_ngram };

static void test_dflash_injection_lifecycle(
        const std::string & qwen4_gguf, const std::string & dflash2_gguf, injection_mode mode) {
    const uint32_t n_seq = mode == injection_mode::two_slots ? 2 : 1;
    const bool fused = mode == injection_mode::deferred;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr tgt_model(llama_model_load_from_file(qwen4_gguf.c_str(), mp));
    llama_model_ptr dft_model(llama_model_load_from_file(dflash2_gguf.c_str(), mp));
    REQUIRE(tgt_model && dft_model, "load Qwen4 and DFlash-2 fixtures");

    auto cp = llama_context_default_params();
    cp.n_ctx = 512 * n_seq;
    cp.n_seq_max = n_seq;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 2;
    llama_context_ptr target(llama_init_from_model(tgt_model.get(), cp));
    cp.ctx_other = target.get();
    llama_context_ptr draft(llama_init_from_model(dft_model.get(), cp));
    REQUIRE(target && draft, "create DFlash-2 contexts");
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    if (mode == injection_mode::with_ngram) {
        params.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    }
    params.draft.ctx_tgt = target.get();
    params.draft.ctx_dft = draft.get();
    params.draft.mparams.path = dflash2_gguf;
    common_speculative_ptr spec(common_speculative_init(params, n_seq));
    REQUIRE(spec != nullptr, "initialize speculative decoding");

    server_slot slot{};
    slot.id = 0;
    slot.ctx_tgt = target.get();
    slot.ctx_dft = draft.get();
    slot.spec = spec.get();
    slot.callback_on_release = [](int) {};
    auto max_pos = [&](llama_context * ctx) {
        return llama_memory_seq_pos_max(llama_get_memory(ctx), slot.id);
    };
    auto append = [&](int count, int first_token) {
        const int pos = slot.prompt.tokens.pos_next();
        auto batch = llama_batch_init(count, 0, 1);
        for (int i = 0; i < count; ++i) {
            common_batch_add(batch, first_token + i, pos + i, {slot.id}, true);
            slot.prompt.tokens.push_back(first_token + i);
        }
        const bool ok = llama_decode(target.get(), batch) == 0 && common_speculative_process(spec.get(), batch);
        llama_batch_free(batch);
        REQUIRE(ok, "process real target embeddings");
    };
    auto start = [&](int first_token) {
        slot.prompt_clear(false);
        append(4, first_token);
        CHECK(max_pos(draft.get()) == 3); // short prefill must not wait for the next draft
        common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
        slot.prompt_cacheable = true;
    };
    auto release = [&]() {
        slot.task = std::make_unique<server_task>();
        slot.state = SLOT_STATE_GENERATING;
        slot.release();
    };
    auto restore = [&](server_prompt_cache & cache, const server_tokens & prompt, int last_pos) {
        REQUIRE(slot.prompt_load(cache, prompt) && slot.diag_loaded_from_ram_prompt_cache, "restore prompt cache");
        CHECK(max_pos(target.get()) == last_pos);
        CHECK(max_pos(draft.get()) == last_pos);
    };

    if (mode == injection_mode::with_ngram) {
        // When a second implementation requires immediate processing, the
        // verification batch may still contain rows that will be rejected.
        CHECK(!common_speculative_can_defer_process(spec.get()));
        start(5);
        append(4, 23);
        CHECK(max_pos(draft.get()) == 7);
        return;
    }

    if (n_seq == 2) {
        // With a second live slot the implementation must keep immediate
        // injection and a reset of sequence 0 must leave sequence 1 untouched.
        slot.id = 1;
        start(11);
        append(4, 23);
        CHECK(max_pos(draft.get()) == 7);
        slot.id = 0;
        start(5);
        append(1, 23);
        CHECK(max_pos(draft.get()) == 4);
        slot.prompt_clear(false);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(draft.get()), 1) == 7);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(target.get()), 1) == 7);
        return;
    }

    for (int n : {1, 4, 16, 17}) {
        start(5);
        append(n, 23);
        CHECK(max_pos(draft.get()) == (fused && n <= 16 ? 3 : 3 + n));
        slot.prompt_clear(false);
        CHECK(max_pos(draft.get()) == -1);
        CHECK(max_pos(target.get()) == -1);

        // A cache hit replaces the previous sequence.
        server_prompt_cache other(32, 512);
        start(11);
        const auto prefix = slot.prompt.tokens.clone();
        slot.prompt_save(other);
        start(5);
        append(n, 23);
        restore(other, prefix, 3);

        // A non-empty begin on the same sequence still needs the pending tail.
        start(5);
        append(n, 23);
        common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
        CHECK(max_pos(draft.get()) == 3 + n);

        // Normal release can save a reusable prefix before another begin().
        start(5);
        append(n, 23);
        const auto full = slot.prompt.tokens.clone();
        release();
        CHECK(max_pos(draft.get()) == 3 + n);
        server_prompt_cache saved(32, 512);
        slot.prompt_save(saved);
        // Reusing the slot directly also starts with an immediate prefill.
        append(1, 49);
        CHECK(max_pos(draft.get()) == 4 + n);
        slot.prompt_clear(false);
        restore(saved, full, 3 + n);
    }

    if (fused) {
        auto abort_draft = [&](auto operation) {
            bool aborted = false;
            llama_set_abort_callback(draft.get(), [](void * p) {
                *static_cast<bool *>(p) = true;
                return true;
            }, &aborted);
            operation();
            llama_set_abort_callback(draft.get(), nullptr, nullptr);
            CHECK(aborted);
            CHECK(max_pos(draft.get()) == -1);
        };
        slot.prompt_clear(false);
        abort_draft([&] { append(4, 5); });
        CHECK(max_pos(target.get()) == 3);
        slot.prompt_cacheable = true;
        release();
        CHECK(!slot.prompt_cacheable);

        start(5); // retry the same prefill
        append(4, 23);
        abort_draft([&] { common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens()); });
        CHECK(max_pos(target.get()) == 7);
        // The next target row cannot reconstruct the discarded prefix.
        append(1, 49);
        common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
        CHECK(max_pos(draft.get()) == -1);

        start(5);
        append(4, 23);
        abort_draft(release);
        server_prompt_cache invalid(32, 512);
        slot.prompt_save(invalid);
        CHECK(invalid.states.empty());

        start(11); // recovery after a failed flush
        append(4, 23);
        common_context_seq_rm(target.get(), slot.id, -1, -1);
        release();
        CHECK(!slot.prompt_cacheable);
        CHECK(max_pos(draft.get()) == -1);

        // Direct caller of common_speculative_finish() after a target rollback must
        // clear stale pending_inject rather than letting begin()/finish() flush it later.
        start(11);
        append(4, 23);
        CHECK(max_pos(draft.get()) == 3);
        common_context_seq_rm(target.get(), slot.id, -1, -1);
        CHECK(!common_speculative_finish(spec.get(), slot.id));
        common_speculative_begin(spec.get(), slot.id, {11, 12, 13, 14});
        CHECK(max_pos(draft.get()) == 3);
        CHECK(common_speculative_finish(spec.get(), slot.id));
        CHECK(max_pos(draft.get()) == 3);
    }
}

void test_case6_ddtree_dflash2_server_e2e(
        const std::string & qwen4_gguf,
        const std::string & dflash2_gguf) {
    std::printf("\n[Case 6] server_context E2E Stage-3 DDTree + DFlash2 (host-sel, lattice, chain-fastpath, coexistence)...\n");

    struct ScopedEnv {
        std::string name;
        bool        had_old = false;
        std::string old_val;
        ScopedEnv(const char * n, const char * v) : name(n) {
            if (const char * prev = std::getenv(n)) {
                had_old = true;
                old_val = prev;
            }
            if (v != nullptr) {
                ::setenv(n, v, 1);
            } else {
                ::unsetenv(n);
            }
        }
        ~ScopedEnv() {
            if (had_old) {
                ::setenv(name.c_str(), old_val.c_str(), 1);
            } else {
                ::unsetenv(name.c_str());
            }
        }
    };

    ScopedEnv inject("LLAMA_DFLASH_FUSED_INJECT", "1");
    ScopedEnv defer("LLAMA_DFLASH_DEFER_PROCESS", "1");
    ScopedEnv baseline("LLAMA_DFLASH_FUSED_INJECT_DENOISE", "0");
    test_dflash_injection_lifecycle(qwen4_gguf, dflash2_gguf, injection_mode::immediate);
    {
        ScopedEnv fused("LLAMA_DFLASH_FUSED_INJECT_DENOISE", "1");
        test_dflash_injection_lifecycle(qwen4_gguf, dflash2_gguf, injection_mode::deferred);
        test_dflash_injection_lifecycle(qwen4_gguf, dflash2_gguf, injection_mode::two_slots);
        test_dflash_injection_lifecycle(qwen4_gguf, dflash2_gguf, injection_mode::with_ngram);
        ScopedEnv immediate("LLAMA_DFLASH_DEFER_PROCESS", "0");
        test_dflash_injection_lifecycle(qwen4_gguf, dflash2_gguf, injection_mode::immediate);
    }

    const std::string prompt = "alpha beta gamma delta spec smoke server check ";
    constexpr int kPredict = 18;

    auto run_one_mode = [&](const char * label,
                            const char * ddtree_env,
                            const char * ddtree_temp,
                            const char * sel_cpu_env,
                            const char * adapt_len_env,
                            const char * ngram_env,
                            double temp,
                            int seed) -> std::vector<int32_t> {
        ScopedEnv e_rs("LLAMA_QWEN4_RS", "5");
        ScopedEnv e_dd("LLAMA_SPEC_DDTREE", ddtree_env);
        ScopedEnv e_rows("LLAMA_SPEC_DDTREE_ROWS", "6");
        ScopedEnv e_temp("LLAMA_SPEC_DDTREE_TEMP", ddtree_temp);
        ScopedEnv e_topk("LLAMA_SPEC_DDTREE_TOPK", "4");
        ScopedEnv e_sel("LLAMA_Q4_DFLASH_SEL_CPU", sel_cpu_env);
        ScopedEnv e_ad("LLAMA_SPEC_ADAPTIVE_LEN", adapt_len_env);
        ScopedEnv e_ng("LLAMA_SPEC_NGRAM_PREMATCH", ngram_env);

        EmbeddedHttpServer srv({
            "llama-server",
            "-m", qwen4_gguf,
            "--spec-draft-model", dflash2_gguf,
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "5",
            "--spec-draft-n-min", "1",
            "--spec-draft-p-min", "0.0",
            "-c", "256",
            "--parallel", "1",
            "-b", "64",
            "-ub", "64",
            "-fa", "on",
            "--no-warmup",
            "-ngl", "0",
            "-t", "1",
        });

        auto cli = srv.make_client();
        int st = 0;
        json resp = http_post_json(cli, "/completion", {
            {"prompt", prompt},
            {"n_predict", kPredict},
            {"temperature", temp},
            {"top_k", 40},
            {"top_p", 0.9},
            {"seed", seed},
            {"cache_prompt", false},
            {"return_tokens", true},
            {"ignore_eos", true},
            {"id_slot", 0},
        }, &st);
        CHECK_MSG(st == 200, std::string(label) + ": HTTP status=" + std::to_string(st));
        const int draft_n = resp["timings"].value("draft_n", 0);
        CHECK_MSG(draft_n > 0, std::string(label) + ": expected draft_n > 0");
        const auto toks = extract_tokens(resp);
        CHECK_MSG(static_cast<int>(toks.size()) == kPredict,
                  std::string(label) + ": expected " + std::to_string(kPredict) + " tokens, got " + std::to_string(toks.size()));
        return toks;
    };

    // 6A. Greedy (temp=0.0): baseline vs host-selector DDTree, device-lattice DDTree,
    //     sharp-temp pure-chain fast-path (T=0.05 -> n_leaves==1), and #1/#2 coexistence
    const auto g_base  = run_one_mode("greedy-base",         "0", "1.30", "1", "0", "0", 0.0, 42);
    const auto g_host  = run_one_mode("greedy-ddtree-host",  "1", "1.30", "1", "0", "0", 0.0, 42);
    const auto g_lat   = run_one_mode("greedy-ddtree-lat",   "1", "1.30", "0", "0", "0", 0.0, 42);
    const auto g_chain = run_one_mode("greedy-ddtree-chain", "1", "0.05", "1", "0", "0", 0.0, 42);
    const auto g_coex  = run_one_mode("greedy-ddtree-coex",  "1", "1.30", "1", "1", "1", 0.0, 42);

    {
        ScopedEnv fused("LLAMA_DFLASH_FUSED_INJECT_DENOISE", "1");
        const auto g_fused = run_one_mode("greedy-fused", "0", "1.30", "1", "0", "0", 0.0, 42);
        const auto g_fused_lattice = run_one_mode("greedy-fused-lattice", "1", "1.30", "0", "0", "0", 0.0, 42);
        CHECK_MSG(g_fused == g_base, "DFlash fused inject and denoise changed greedy tokens");
        CHECK_MSG(g_fused_lattice == g_base, "DFlash fused lattice changed greedy tokens");
    }
    CHECK_MSG(g_host  == g_base, "DDTree host-selector greedy tokens diverged from baseline");
    CHECK_MSG(g_lat   == g_base, "DDTree device-lattice greedy tokens diverged from baseline");
    CHECK_MSG(g_chain == g_base, "DDTree pure-chain fastpath greedy tokens diverged from baseline");
    CHECK_MSG(g_coex  == g_base, "DDTree + adaptive-len + ngram coexistence greedy tokens diverged");

    // 6B. Stochastic (temp=0.7, seed=42): exact seed-for-seed lossless trajectory
    const auto s_base = run_one_mode("stoch-base",        "0", "1.30", "1", "0", "0", 0.7, 42);
    const auto s_host = run_one_mode("stoch-ddtree-host", "1", "1.30", "1", "0", "0", 0.7, 42);
    const auto s_lat  = run_one_mode("stoch-ddtree-lat",  "1", "1.30", "0", "0", "0", 0.7, 42);

    CHECK_MSG(s_host == s_base, "DDTree host-selector stochastic tokens diverged from baseline");
    CHECK_MSG(s_lat  == s_base, "DDTree device-lattice stochastic tokens diverged from baseline");

    std::printf("  Case 6 PASS: server_context DDTree (host-sel + lattice + chain-fastpath + #1/#2 coex, greedy & stochastic) 100%% exact parity\n");
}

// ---------------------------------------------------------------------------
// Case 7: Streaming /v1/chat/completions via request-patching wrapper + tools +
//         thinking mode (regression for GitHub Issue #241 stack-UAF on &req)
// ---------------------------------------------------------------------------
__attribute__((noinline))
static server_http_res_ptr invoke_with_stack_patched_req(
        const server_http_context::handler_t & wrapped,
        const server_http_req & req) {
    auto body = json::parse(req.body);
    body["chat_template_kwargs"]["enable_thinking"] = true;
    server_http_req patched = req;
    patched.body = body.dump();
    return wrapped(patched);
}

__attribute__((noinline))
static void poison_stack_frame() {
    volatile unsigned char buf[4096];
    std::memset(const_cast<unsigned char *>(buf), 0xA5, sizeof(buf));
}

void test_case7_streaming_patched_request_and_thinking_tools(const std::string & gguf_path) {
    std::printf("\n[Case 7] Streaming /v1/chat/completions via request-patching wrapper (Issue #241 UAF regression)...\n");

    // Keep callback state alive until the server has shut down.
    std::atomic<int> active_streams{0};
    std::atomic<int> guard_releases{0};
    std::atomic<int> next_calls{0};
    std::atomic<bool> unguarded{false};
    EmbeddedHttpServer srv({
        "llama-server", "-m", gguf_path,
        "-c", "512", "--parallel", "1",
        "--jinja",
        "--reasoning", "off",
        "--no-warmup", "-ngl", "0", "-t", "2",
    });

    // 7A: Register a route that passes a stack-local patched server_http_req to
    //     routes->post_chat_completions, then immediately overwrites stack memory
    //     before httplib drives res->next(). Previously server-context.cpp captured
    //     &req by reference and crashed with UAF/SIGSEGV right after prefill.
    srv.add_post_route("/v1/chat/completions/patched-stack", [&srv](const server_http_req & req) -> server_http_res_ptr {
        auto res = invoke_with_stack_patched_req(srv.routes->post_chat_completions, req);
        poison_stack_frame();
        return res;
    });

    // 7B: Register a route using the MoeRuntime shared_ptr lifetime pattern so an
    //     active-stream guard remains held across all streamed chunks and releases
    //     only when the stream completes.
    srv.add_post_route("/v1/chat/completions/patched-shared", [&srv, &active_streams, &guard_releases, &next_calls, &unguarded](const server_http_req & req) -> server_http_res_ptr {
        active_streams.fetch_add(1, std::memory_order_acq_rel);
        struct StreamGuard {
            std::atomic<int> * active;
            std::atomic<int> * releases;
            StreamGuard(std::atomic<int> * a, std::atomic<int> * r) : active(a), releases(r) {}
            StreamGuard(const StreamGuard &) = delete;
            StreamGuard & operator=(const StreamGuard &) = delete;
            ~StreamGuard() {
                active->fetch_sub(1, std::memory_order_acq_rel);
                releases->fetch_add(1, std::memory_order_acq_rel);
            }
        };
        auto guard = std::make_shared<StreamGuard>(&active_streams, &guard_releases);
        auto patched = std::make_shared<server_http_req>(req);
        auto body = json::parse(req.body);
        body["chat_template_kwargs"]["enable_thinking"] = true;
        patched->body = body.dump();
        auto res = srv.routes->post_chat_completions(*patched);
        if (res && res->is_stream()) {
            auto inner_next = std::move(res->next);
            res->next = [inner_next = std::move(inner_next), patched, guard, &active_streams, &next_calls, &unguarded](std::string & output) mutable -> bool {
                // The client may consume buffered SSE data after the server has
                // released the guard. Observe its lifetime at the producer.
                const bool more = inner_next(output);
                if (active_streams.load() != 1) {
                    unguarded.store(true);
                }
                ++next_calls;
                return more;
            };
        }
        return res;
    });

    const json goose_like_body = {
        {"model", "tiny-test"},
        {"stream", true},
        {"max_tokens", 12},
        {"temperature", 0.0},
        {"seed", 42},
        {"ignore_eos", true},
        {"tools", json::array({
            {
                {"type", "function"},
                {"function", {
                    {"name", "developer__shell"},
                    {"description", "Execute a shell command"},
                    {"parameters", {
                        {"type", "object"},
                        {"properties", {
                            {"command", {{"type", "string"}}}
                        }},
                        {"required", json::array({"command"})}
                    }}
                }}
            }
        })},
        {"tool_choice", "auto"},
        {"messages", json::array({
            {{"role", "system"}, {"content", "You are a coding agent."}},
            {{"role", "user"},   {"content", "alpha beta gamma delta check"}}
        })}
    };

    auto cli = srv.make_client();

    for (const char * endpoint : {"/v1/chat/completions/patched-stack", "/v1/chat/completions/patched-shared"}) {
        std::string raw_sse;
        int chunk_events = 0;
        auto http_res = cli.Post(
            endpoint,
            httplib::Headers{},
            goose_like_body.dump(),
            "application/json",
            [&](const char * data, size_t len) -> bool {
                raw_sse.append(data, len);
                ++chunk_events;
                return true;
            });
        REQUIRE(http_res != nullptr, std::string("Streaming POST failed: ") + endpoint);
        CHECK_MSG(http_res->status == 200, std::string(endpoint) + " status=" + std::to_string(http_res->status));
        CHECK_MSG(chunk_events >= 2, std::string(endpoint) + " expected >=2 SSE chunks, got " + std::to_string(chunk_events));
        CHECK_MSG(raw_sse.find("data: [DONE]") != std::string::npos, std::string(endpoint) + " missing SSE [DONE]");
        CHECK_MSG(raw_sse.find("\"error\"") == std::string::npos, std::string(endpoint) + " unexpected SSE error: " + raw_sse);
    }

    // Give httplib on_complete a moment to release the shared_ptr guard.
    for (int i = 0; i < 40 && guard_releases.load(std::memory_order_acquire) == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK_MSG(next_calls.load() > 0, "expected shared stream producer to run");
    CHECK_MSG(!unguarded.load(), "expected StreamGuard active during every stream callback");
    CHECK_MSG(active_streams.load(std::memory_order_acquire) == 0, "StreamGuard leaked after stream completion");
    CHECK_MSG(guard_releases.load(std::memory_order_acquire) == 1, "expected exactly 1 StreamGuard release");

    std::printf("  Case 7 PASS: patched streaming /v1/chat/completions (stack + shared guard, thinking + tools) 0 crashes\n");
}

// ---------------------------------------------------------------------------
// Case 8: 3-turn Hybrid GDN+FA Coding-Agent Tool Loop over /v1/chat/completions
//         (tools + enable_thinking=true + <think>-strip + tool_choice object +
//          null optional fields + Qwen3.5 pre-<think> checkpoint reuse)
// ---------------------------------------------------------------------------
void test_case8_hybrid_coding_agent_tool_loop(const std::string & tmp_root) {
    std::printf("\n[Case 8] 3-turn Hybrid GDN+FA Coding-Agent Tool Loop (/v1/chat/completions)...\n");

    // 8A: Qwen4-style template (keeps <think></think> in historical assistant turns;
    //     supports <tool_call><function=...><parameter=...>, tool role, enable_thinking).
    static const char * kQwen4AgentTmpl =
        "{%- if tools -%}"
        "<|im_start|>system\n# Tools\n<tools>\n"
        "{%- for t in tools -%}{{ t | tojson }}\n{%- endfor -%}"
        "</tools>\n"
        "<tool_call>\n<function={name}>\n<parameter={k}>\n{v}\n</parameter>\n</function>\n</tool_call>"
        "<|im_end|>\n"
        "{%- endif -%}"
        "{%- for m in messages -%}"
        "{%- if m['role'] in ('system', 'user') -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- elif m['role'] == 'assistant' -%}"
        "{%- set r = m.get('reasoning_content') or '' -%}"
        "{%- set c = m.get('content') or '' -%}"
        "<|im_start|>assistant\n<think>{{ r }}</think>{{ c }}"
        "{%- if m.get('tool_calls') -%}"
        "{%- for tc in m['tool_calls'] -%}"
        "{%- set fn = tc['function'] if tc.get('function') is mapping else tc -%}"
        "<tool_call>\n<function={{ fn['name'] }}>\n"
        "{%- if fn.get('arguments') is mapping -%}"
        "{%- for ak, av in fn['arguments'] | items -%}"
        "<parameter={{ ak }}>\n{{ av }}\n</parameter>\n"
        "{%- endfor -%}"
        "{%- endif -%}"
        "</function>\n</tool_call>"
        "{%- endfor -%}"
        "{%- endif -%}"
        "<|im_end|>\n"
        "{%- elif m['role'] == 'tool' -%}"
        "<|im_start|>tool\n{{ m['content'] }}\n<|im_end|>\n"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "<|im_start|>assistant\n<think>"
        "{%- if enable_thinking is defined and enable_thinking is false -%}</think>{%- endif -%}"
        "{%- endif -%}";

    // 8B: Qwen3.5-style template (strips <think>\n from historical assistant turns before last user turn).
    static const char * kQwen35AgentTmpl =
        "{%- if tools -%}"
        "<|im_start|>system\n# Tools\n<tools>\n"
        "{%- for t in tools -%}{{ t | tojson }}\n{%- endfor -%}"
        "</tools><|im_end|>\n"
        "{%- endif -%}"
        "{%- set ns = namespace(last_user=-1) -%}"
        "{%- for m in messages -%}"
        "{%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}"
        "{%- endfor -%}"
        "{%- for m in messages -%}"
        "{%- if m['role'] in ('system', 'user') -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- elif m['role'] == 'assistant' -%}"
        "{%- set r = m.get('reasoning_content') or '' -%}"
        "{%- set c = m.get('content') or '' -%}"
        "{%- if loop.index0 > ns.last_user -%}"
        "<|im_start|>assistant\n<think>\n{{ r }}\n</think>\n{{ c }}<|im_end|>\n"
        "{%- else -%}"
        "<|im_start|>assistant\n{{ c }}<|im_end|>\n"
        "{%- endif -%}"
        "{%- elif m['role'] == 'tool' -%}"
        "<|im_start|>user\n<tool_response>\n{{ m['content'] }}\n</tool_response><|im_end|>\n"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "<|im_start|>assistant\n"
        "{%- if enable_thinking is defined and enable_thinking is false -%}"
        "<think>\n\n</think>\n"
        "{%- else -%}"
        "<think>\n"
        "{%- endif -%}"
        "{%- endif -%}";

    const std::string qwen4_agent_gguf = write_synthetic_qwen4_gguf(
        tmp_root + "/tiny-qwen4-agent.gguf", /*n_layer=*/4, /*n_ctx_train=*/2048, /*seed=*/2027, kQwen4AgentTmpl);
    const std::string qwen35_agent_gguf = write_synthetic_qwen4_gguf(
        tmp_root + "/tiny-qwen35-agent.gguf", /*n_layer=*/4, /*n_ctx_train=*/2048, /*seed=*/2028, kQwen35AgentTmpl);

    const json agent_tools = json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "read_file"},
                {"description", "Read a source file from workspace"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {{"path", {{"type", "string"}}}}},
                    {"required", json::array({"path"})}
                }}
            }}
        },
        {
            {"type", "function"},
            {"function", {
                {"name", "run_shell"},
                {"description", "Run a shell command in workspace"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {{"cmd", {{"type", "string"}}}}},
                    {"required", json::array({"cmd"})}
                }}
            }}
        }
    });

    // --- 8A: 3-turn Qwen4 coding-agent tool loop + tool_choice object + null fields ---
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", qwen4_agent_gguf,
            "-c", "1024", "--parallel", "1",
            "-b", "256", "-ub", "256", "-fa", "on",
            "--jinja", "--ctx-checkpoints", "1",
            "--no-warmup", "-ngl", "0", "-t", "2",
        });
        auto cli = srv.make_client();

        auto post_chat = [&](const json & body, int expected_status = 200) -> json {
            auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r != nullptr, "POST /v1/chat/completions failed");
            CHECK_MSG(r->status == expected_status,
                      "expected HTTP " + std::to_string(expected_status) + ", got " +
                      std::to_string(r->status) + " body=" + r->body);
            return json::parse(r->body);
        };

        // Turn 1: [system + tools + user] with enable_thinking=true
        const json turn1_msgs = json::array({
            {{"role", "system"}, {"content", "coding agent alpha beta"}},
            {{"role", "user"},   {"content", "inspect cache prefix"}}
        });
        const json turn1_body = {
            {"model", "tiny-qwen4-agent"},
            {"stream", false},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"ignore_eos", true},
            {"tools", agent_tools},
            {"tool_choice", "auto"},
            {"chat_template_kwargs", {{"enable_thinking", true}}},
            {"messages", turn1_msgs}
        };
        const json res1 = post_chat(turn1_body);
        const int t1_prompt = res1.at("usage").at("prompt_tokens").get<int>();
        const int t1_cached = res1.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>();
        CHECK_MSG(t1_prompt > 60, "Case 8A Turn 1 prompt too short: " + std::to_string(t1_prompt));
        CHECK_MSG(t1_cached == 0, "Case 8A Turn 1 cold cached_tokens expected 0, got " + std::to_string(t1_cached));

        // Turn 2: append assistant(tool_calls, reasoning_content: null, arguments: "") + tool(name: null)
        // Tests BOTH <think>-stripping 100% prompt-cache hit AND null optional field resilience!
        json turn2_msgs = turn1_msgs;
        turn2_msgs.push_back({
            {"role", "assistant"},
            {"content", nullptr},
            {"reasoning_content", nullptr},
            {"tool_calls", json::array({
                {
                    {"id", "call_1"},
                    {"type", "function"},
                    {"function", {{"name", "read_file"}, {"arguments", "{\"path\":\"a.cpp\"}"}}}
                }
            })}
        });
        turn2_msgs.push_back({
            {"role", "tool"},
            {"tool_call_id", "call_1"},
            {"name", nullptr},
            {"content", "int main() { return 0; }"}
        });
        json turn2_body = turn1_body;
        turn2_body["messages"] = turn2_msgs;
        const json res2 = post_chat(turn2_body);
        const int t2_prompt = res2.at("usage").at("prompt_tokens").get<int>();
        const int t2_cached = res2.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>();
        CHECK_MSG(t2_prompt > t1_prompt, "Case 8A Turn 2 prompt should grow");
        CHECK_MSG(t2_cached == t1_prompt,
                  "Case 8A Turn 2 expected 100% prefix cache hit (" + std::to_string(t1_prompt) +
                  "), got cached_tokens=" + std::to_string(t2_cached));

        // Turn 3: append second tool call (with omitted/empty arguments + streaming include_usage) + tool result
        json turn3_msgs = turn2_msgs;
        turn3_msgs.push_back({
            {"role", "assistant"},
            {"content", ""},
            {"tool_calls", json::array({
                {
                    {"id", nullptr},
                    {"type", "function"},
                    {"function", {{"name", "run_shell"}, {"arguments", ""}}}
                }
            })}
        });
        turn3_msgs.push_back({
            {"role", "tool"},
            {"tool_call_id", nullptr},
            {"content", "tests passed"}
        });

        // Stream Turn 3 with stream_options.include_usage=true AND OpenAI tool_choice object!
        json turn3_body = turn1_body;
        turn3_body["stream"] = true;
        turn3_body["stream_options"] = {{"include_usage", true}};
        turn3_body["tool_choice"] = {
            {"type", "function"},
            {"function", {{"name", "read_file"}}}
        };
        turn3_body["messages"] = turn3_msgs;

        std::string raw_sse;
        auto sse_res = cli.Post(
            "/v1/chat/completions",
            httplib::Headers{},
            turn3_body.dump(),
            "application/json",
            [&](const char * data, size_t len) -> bool {
                raw_sse.append(data, len);
                return true;
            });
        REQUIRE(sse_res != nullptr, "Case 8A Turn 3 streaming POST failed");
        CHECK_MSG(sse_res->status == 200, "Case 8A Turn 3 tool_choice object status=" + std::to_string(sse_res->status) + " body=" + raw_sse);
        CHECK_MSG(raw_sse.find("data: [DONE]") != std::string::npos, "Case 8A Turn 3 missing SSE [DONE]");

        int t3_cached = -1;
        std::istringstream iss(raw_sse);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.rfind("data: ", 0) == 0 && line.find("[DONE]") == std::string::npos) {
                auto j = json::parse(line.substr(6));
                if (j.contains("usage") && j.at("usage").contains("prompt_tokens_details")) {
                    t3_cached = j.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>();
                }
            }
        }
        CHECK_MSG(t3_cached == t2_prompt,
                  "Case 8A Turn 3 (tool_choice object + stream) expected 100% prefix cache hit (" +
                  std::to_string(t2_prompt) + "), got cached_tokens=" + std::to_string(t3_cached));

        // Verify unknown / malformed tool_choice objects fail cleanly with HTTP 400 (never silently ignored)
        json bad_tc1 = turn1_body;
        bad_tc1["tool_choice"] = {{"type", "function"}, {"function", {{"name", "does_not_exist"}}}};
        (void) post_chat(bad_tc1, 400);

        json bad_tc2 = turn1_body;
        bad_tc2["tool_choice"] = {{"type", "bogus"}};
        (void) post_chat(bad_tc2, 400);
    }

    // --- 8B: Qwen3.5-style template stripping <think>\n from history with --ctx-checkpoints 1 ---
    {
        // Select the test template explicitly so the synthetic GGUF's saved metadata is irrelevant.
        EmbeddedHttpServer srv({
            "llama-server", "-m", qwen35_agent_gguf,
            "-c", "1024", "--parallel", "1",
            "-b", "256", "-ub", "256", "-fa", "on",
            "--jinja", "--chat-template", kQwen35AgentTmpl, "--ctx-checkpoints", "1",
            "--no-warmup", "-ngl", "0", "-t", "2",
        });
        auto cli = srv.make_client();

        auto post_chat = [&](const json & body) -> json {
            auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r != nullptr, "Case 8B POST /v1/chat/completions failed");
            REQUIRE(r->status == 200, "Case 8B expected HTTP 200, got " + std::to_string(r->status) + " body=" + r->body);
            return json::parse(r->body);
        };

        const json t1_msgs = json::array({
            {{"role", "system"}, {"content", "coding agent alpha beta"}},
            {{"role", "user"},   {"content", "alpha beta gamma delta context memory server client"}}
        });
        const json t2_msgs = json::array({
            {{"role", "system"},    {"content", "coding agent alpha beta"}},
            {{"role", "user"},      {"content", "alpha beta gamma delta context memory server client"}},
            {{"role", "assistant"}, {"content", "reply status ok"}},
            {{"role", "user"},      {"content", "next query turn"}}
        });

        // Reference greedy Turn 2 with cache_prompt=false
        json ref_body = {
            {"model", "tiny-qwen35-agent"},
            {"stream", false},
            {"cache_prompt", false},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"seed", 42},
            {"ignore_eos", true},
            {"tools", agent_tools},
            {"tool_choice", "auto"},
            {"chat_template_kwargs", {{"enable_thinking", true}}},
            {"messages", t2_msgs}
        };
        const json ref2 = post_chat(ref_body);

        // Turn 1 -> Turn 2 with cache_prompt=true on --ctx-checkpoints 1
        json t1_body = ref_body;
        t1_body["cache_prompt"] = true;
        t1_body["messages"] = t1_msgs;
        const json r1 = post_chat(t1_body);
        const int t1_prompt = r1.at("usage").at("prompt_tokens").get<int>();

        json t2_body = t1_body;
        t2_body["messages"] = t2_msgs;
        const json r2 = post_chat(t2_body);
        const int t2_cached = r2.at("usage").at("prompt_tokens_details").at("cached_tokens").get<int>();

        // Turn 1 ended with `<think>\n` (2 tokens); Turn 2 strips `<think>\n` from Turn 1's assistant turn,
        // so LCP is `t1_prompt - 2`. Without n_before_gen_think, cached_tokens drops to 0!
        CHECK_MSG(t2_cached >= t1_prompt - 3 && t2_cached > 0,
                  "Case 8B Qwen3.5 <think>-stripped Turn 2 expected pre-<think> cache hit (~" +
                  std::to_string(t1_prompt - 2) + "), got cached_tokens=" + std::to_string(t2_cached));
        CHECK_MSG(r2.at("choices").at(0).at("message") == ref2.at("choices").at(0).at("message"),
                  "Case 8B Qwen3.5 cached Turn 2 diverged from uncached reference");
        // Exercise worker-side prompt tokenization as used by the native chat session.
        const auto meta = srv.ctx_server.get_meta();
        auto post_cli = [&](const json & messages, bool cache_prompt) {
            common_chat_templates_inputs inputs;
            inputs.messages = common_chat_msgs_parse_oaicompat(messages);
            inputs.tools = common_chat_tools_parse_oaicompat(agent_tools);
            inputs.use_jinja = meta.chat_params.use_jinja;
            inputs.enable_thinking = true;
            inputs.reasoning_format = meta.chat_params.reasoning_format;
            inputs.parallel_tool_calls = meta.chat_template_caps.at("supports_parallel_tool_calls");
            inputs.chat_template_kwargs = meta.chat_params.chat_template_kwargs;
            inputs.chat_template_kwargs["enable_thinking"] = "true";
            auto formatted = common_chat_templates_apply(meta.chat_params.tmpls.get(), inputs);

            auto rd = srv.ctx_server.get_response_reader();
            server_task task(SERVER_TASK_TYPE_COMPLETION);
            task.id = rd.get_new_id();
            task.id_slot = 0;
            task.cli = true;
            task.cli_thinking_gen_prefix_byte_pos = prompt_get_thinking_gen_prefix_byte_pos(formatted);
            if (messages == t1_msgs) {
                REQUIRE(task.cli_thinking_gen_prefix_byte_pos > 0,
                        "Case 8B CLI missing pre-thinking byte offset for Turn 1 (tag: " +
                        formatted.thinking_start_tag + ", generation suffix: " + formatted.generation_prompt + ")");
            }
            task.cli_prompt = std::move(formatted.prompt);
            task.params.n_predict = 8;
            task.params.cache_prompt = cache_prompt;
            task.params.stream = false;
            task.params.return_tokens = true;
            task.params.sampling.temp = 0.0f;
            task.params.sampling.seed = 42;
            rd.post_task(std::move(task));

            auto result = rd.next([] { return false; });
            REQUIRE(result != nullptr && !result->is_error(), "Case 8B CLI completion failed");
            auto * completion = dynamic_cast<server_task_result_cmpl_final *>(result.get());
            REQUIRE(completion != nullptr, "Case 8B CLI expected final completion");
            return std::make_pair(completion->n_prompt_tokens_cache, completion->tokens);
        };
        const auto cli_ref2 = post_cli(t2_msgs, false);
        post_cli(t1_msgs, true);
        const auto cli_r2 = post_cli(t2_msgs, true);
        CHECK_MSG(cli_r2.first == t2_cached, "Case 8B CLI and HTTP pre-thinking cache hits differ");
        CHECK_MSG(cli_r2.second == cli_ref2.second, "Case 8B cached CLI tokens diverged from uncached reference");
    }

    std::printf("  Case 8 PASS: 3-turn Hybrid GDN+FA coding-agent tool loop (100%% cache hit, tool_choice object, null fields, Qwen3.5 pre-<think>)\n");
}

void test_case9_context_overflow_recovery_and_paged_kv(const std::string & gguf_path) {
    std::printf("\n[Case 9] Context overflow recovery with paged KV, --no-context-shift, and mid-batch KV exhaustion...\n");

    // 9A. Single-slot paged KV with --no-context-shift (matches Android embedded MoE server config):
    //   1) Normal baseline turn populates paged KV.
    //   2) Oversized streaming turn (> n_ctx=256) must return HTTP 400 exceed_context_size_error
    //      with n_prompt_tokens & n_ctx, without corrupting the cached KV slot.
    //   3) Immediate follow-up turn ("continue") succeeds with HTTP 200.
    //   4) Near-full prompt hits context ceiling cleanly with finish_reason="length" (no HTTP 500).
    //   5) Subsequent short turn succeeds cleanly with HTTP 200.
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", gguf_path,
            "-c", "256", "--parallel", "1",
            "--kv-paged", "--kv-page-size", "128", "--kv-paged-init-pages", "1",
            "--no-context-shift",
            "--no-warmup", "-ngl", "0", "-t", "2",
        });

        auto cli = srv.make_client();

        // Turn 1: baseline turn
        {
            const json body = {
                {"model", "test"},
                {"messages", json::array({
                    {{"role", "user"}, {"content", "alpha beta gamma delta hello world"}}
                })},
                {"max_tokens", 8},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r1 = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r1 != nullptr && r1->status == 200, "Case 9A Turn 1 failed");
            const json j1 = json::parse(r1->body);
            CHECK(j1.contains("choices") && !j1["choices"].empty());
        }

        // Turn 2: oversized streaming request (> n_ctx = 256)
        {
            std::string huge;
            for (int i = 0; i < 120; ++i) {
                huge += "alpha beta gamma delta hello world ";
            }
            const json body = {
                {"model", "test"},
                {"messages", json::array({
                    {{"role", "user"}, {"content", huge}}
                })},
                {"max_tokens", 16},
                {"temperature", 0.0},
                {"stream", true},
                {"return_progress", true},
            };
            auto r2 = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r2 != nullptr, "Case 9A Turn 2 returned null");
            CHECK_MSG(r2->status == 400,
                      "Case 9A Turn 2 expected HTTP 400 exceed_context_size_error, got " + std::to_string(r2->status));
            const json err = json::parse(r2->body);
            CHECK(err.contains("error"));
            CHECK_MSG(err["error"].value("type", "") == "exceed_context_size_error",
                      "Case 9A Turn 2 unexpected error type: " + err.dump());
            CHECK_MSG(err["error"].value("n_ctx", 0) == 256,
                      "Case 9A Turn 2 expected n_ctx=256, got " + err.dump());
            CHECK_MSG(err["error"].value("n_prompt_tokens", 0) >= 256,
                      "Case 9A Turn 2 expected n_prompt_tokens>=256, got " + err.dump());
        }

        // Turn 3: follow-up turn right after overflow rejection must succeed cleanly
        {
            const json body = {
                {"model", "test"},
                {"messages", json::array({
                    {{"role", "user"}, {"content", "alpha beta gamma delta hello world"}},
                    {{"role", "assistant"}, {"content", "ok"}},
                    {{"role", "user"}, {"content", "continue"}}
                })},
                {"max_tokens", 8},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r3 = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r3 != nullptr && r3->status == 200, "Case 9A Turn 3 after overflow failed");
            const json j3 = json::parse(r3->body);
            CHECK(j3.contains("choices") && !j3["choices"].empty());
        }

        // Turn 4: near-full prompt hits context ceiling cleanly (finish_reason == "length", HTTP 200)
        {
            std::string near_full;
            for (int i = 0; i < 32; ++i) {
                near_full += "alpha beta gamma delta hello world ";
            }
            const json body = {
                {"model", "test"},
                {"messages", json::array({
                    {{"role", "user"}, {"content", near_full}}
                })},
                {"max_tokens", 256},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r4 = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r4 != nullptr, "Case 9A Turn 4 returned null");
            CHECK_MSG(r4->status == 200 || r4->status == 400,
                      "Case 9A Turn 4 expected HTTP 200 or 400 (never 500), got " + std::to_string(r4->status));
            if (r4->status == 200) {
                const json j4 = json::parse(r4->body);
                const std::string fr = j4["choices"][0].value("finish_reason", "");
                CHECK_MSG(fr == "length" || fr == "stop", "Case 9A Turn 4 unexpected finish_reason: " + fr);
            }
        }

        // Turn 5: fresh short turn after hitting context ceiling must still succeed
        {
            const json body = {
                {"model", "test"},
                {"messages", json::array({
                    {{"role", "user"}, {"content", "alpha beta"}}
                })},
                {"max_tokens", 8},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r5 = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r5 != nullptr && r5->status == 200, "Case 9A Turn 5 after ceiling failed");
        }
    }

    // 9B. Unified multi-slot mid-batch KV exhaustion (--parallel 2 --kv-unified -c 256 --no-context-shift):
    //   A single 2-prompt batch request posts two ~170-token tasks atomically into the 2 slots,
    //   so both pass per-slot n_ctx=256 pre-check individually and deterministically exceed the
    //   shared 256-cell unified KV pool mid-batch (llama_decode ret == 1).
    //   Verify: deterministic HTTP 400 with error.type == "exceed_context_size_error" (never 500),
    //   followed by a healthy fresh request (HTTP 200) proving clean KV rollback.
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", gguf_path,
            "-c", "256", "--parallel", "2", "--kv-unified",
            "-b", "256", "-ub", "64",
            "--no-context-shift",
            "--no-warmup", "-ngl", "0", "-t", "2",
        });

        std::string med_prompt;
        for (int i = 0; i < 28; ++i) {
            med_prompt += "alpha beta gamma delta hello world ";
        }

        auto cli = srv.make_client();
        const json batch_body = {
            {"prompt", json::array({ med_prompt + " reqA", med_prompt + " reqB" })},
            {"n_predict", 64},
            {"ignore_eos", true},
            {"temperature", 0.0},
            {"cache_prompt", false},
        };
        auto r_batch = cli.Post("/completion", batch_body.dump(), "application/json");
        REQUIRE(r_batch != nullptr, "Case 9B batch request returned null");
        CHECK_MSG(r_batch->status == 400,
                  "Case 9B expected deterministic HTTP 400 exceed_context_size_error, got " +
                  std::to_string(r_batch->status) + " body=" + r_batch->body);
        const json err = json::parse(r_batch->body);
        CHECK_MSG(err.contains("error") && err["error"].value("type", "") == "exceed_context_size_error",
                  "Case 9B 400 response must carry exceed_context_size_error: " + r_batch->body);

        // Follow-up request after unified KV exhaustion must succeed with clean KV state
        auto r_after = cli.Post("/completion",
                                json({{"prompt", "alpha beta"}, {"n_predict", 8}, {"temperature", 0.0}}).dump(),
                                "application/json");
        REQUIRE(r_after != nullptr && r_after->status == 200,
                "Case 9B follow-up after KV exhaustion failed");
    }

    std::printf("  Case 9 PASS: context overflow HTTP 400 + clean rollback + follow-up recovery\n");
}

// ---------------------------------------------------------------------------
// Case 10: P0-2 Speculative process() failure recovery (no SLOT_STATE_DONE_PROMPT hang,
//          multi-slot n=2 parent+child cleanup, and deferred verify SIGABRT prevention)
// ---------------------------------------------------------------------------
void test_case10_speculative_process_failure_no_hang(
        const std::string & target_gguf,
        const std::string & draft_gguf,
        const std::string & qwen4_gguf,
        const std::string & dflash2_gguf) {
    std::printf("\n[Case 10] Speculative process() failure recovery (P0-2 no-hang + deferred cleanup)...\n");

    struct SpecFailGuard {
        ~SpecFailGuard() { common_speculative_set_test_fail_process_count(0, 0); }
    } guard;

    auto assert_all_slots_idle = [](EmbeddedHttpServer & srv, const char * label) {
        auto cli = srv.make_client();
        int st = 0;
        json slots_json = http_get_json(cli, "/slots", &st);
        CHECK_MSG(st == 200 && slots_json.is_array() && !slots_json.empty(),
                  std::string(label) + ": /slots query status=" + std::to_string(st));
        for (const auto & s : slots_json) {
            CHECK_MSG(!s.value("is_processing", true),
                      std::string(label) + ": slot remained processing (stuck in DONE_PROMPT)");
        }
    };

    // 10A. Single-slot non-deferred SLOT_STATE_DONE_PROMPT failure -> must return HTTP 500
    // promptly (never hang at 100% CPU), release slot to IDLE, and recover on next request.
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", target_gguf,
            "--spec-draft-model", draft_gguf,
            "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
            "-c", "512", "--parallel", "1",
            "--no-warmup", "-ngl", "0", "-t", "1",
        });

        common_speculative_set_test_fail_process_count(/*count=*/1, /*skip=*/0);
        auto cli = srv.make_client();
        cli.set_read_timeout(5, 0);
        auto r_fail = cli.Post("/completion",
                               json({{"prompt", "alpha beta gamma delta"}, {"n_predict", 8}, {"temperature", 0.0}, {"id_slot", 0}}).dump(),
                               "application/json");
        REQUIRE(r_fail != nullptr, "Case 10A timed out (slot stuck in SLOT_STATE_DONE_PROMPT!)");
        CHECK_MSG(r_fail->status == 500, "Case 10A expected HTTP 500, got " + std::to_string(r_fail->status));
        CHECK_MSG(r_fail->body.find("failed to process speculative") != std::string::npos,
                  "Case 10A error body: " + r_fail->body);

        assert_all_slots_idle(srv, "Case 10A");

        auto r_ok = cli.Post("/completion",
                             json({{"prompt", "alpha beta gamma delta"}, {"n_predict", 8}, {"temperature", 0.0}, {"id_slot", 0}}).dump(),
                             "application/json");
        REQUIRE(r_ok != nullptr && r_ok->status == 200,
                "Case 10A follow-up request failed after speculative process() failure");
    }

    // 10B. Multi-slot (--parallel 2) with n=2 (parent SLOT_STATE_DONE_PROMPT + child SLOT_STATE_WAIT_OTHER):
    // both parent and child slots must cleanly abort to IDLE and allow subsequent requests.
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", target_gguf,
            "--spec-draft-model", draft_gguf,
            "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
            "-c", "512", "--parallel", "2",
            "--no-warmup", "-ngl", "0", "-t", "1",
        });

        common_speculative_set_test_fail_process_count(/*count=*/1, /*skip=*/0);
        auto cli = srv.make_client();
        cli.set_read_timeout(5, 0);
        auto r_fail = cli.Post("/v1/completions",
                               json({{"prompt", "alpha beta gamma"}, {"max_tokens", 8}, {"n", 2}, {"temperature", 0.0}}).dump(),
                               "application/json");
        REQUIRE(r_fail != nullptr, "Case 10B multi-slot n=2 timed out (parent/child slot stuck!)");
        CHECK_MSG(r_fail->status == 500, "Case 10B expected HTTP 500, got " + std::to_string(r_fail->status));

        assert_all_slots_idle(srv, "Case 10B");

        auto r_ok = cli.Post("/v1/completions",
                             json({{"prompt", "alpha beta gamma"}, {"max_tokens", 6}, {"n", 2}, {"temperature", 0.0}}).dump(),
                             "application/json");
        REQUIRE(r_ok != nullptr && r_ok->status == 200,
                "Case 10B follow-up n=2 request failed after multi-slot recovery");
    }

    // 10C. Deferred DFlash2 speculative verify failure (skip=1 lets prompt process succeed,
    // then fails deferred accepted-batch process()): verifies release() runs BEFORE
    // prompt_clear(false) (no GGML_ASSERT(!is_processing()) SIGABRT!) and recovers cleanly.
    {
        EmbeddedHttpServer srv({
            "llama-server", "-m", qwen4_gguf,
            "--spec-type", "draft-dflash",
            "--spec-draft-model", dflash2_gguf,
            "--spec-draft-n-max", "3", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.0",
            "-c", "256", "--parallel", "1",
            "--no-warmup", "-ngl", "0", "-t", "1",
        });

        common_speculative_set_test_fail_process_count(/*count=*/1, /*skip=*/1);
        auto cli = srv.make_client();
        cli.set_read_timeout(5, 0);
        auto r_fail = cli.Post("/completion",
                               json({{"prompt", "alpha beta gamma delta"}, {"n_predict", 10}, {"temperature", 0.0}, {"ignore_eos", true}, {"id_slot", 0}}).dump(),
                               "application/json");
        REQUIRE(r_fail != nullptr, "Case 10C deferred verify failure timed out");
        CHECK_MSG(r_fail->status == 500, "Case 10C expected HTTP 500, got " + std::to_string(r_fail->status));

        assert_all_slots_idle(srv, "Case 10C");

        auto r_ok = cli.Post("/completion",
                             json({{"prompt", "alpha beta gamma delta"}, {"n_predict", 8}, {"temperature", 0.0}, {"ignore_eos", true}, {"id_slot", 0}}).dump(),
                             "application/json");
        REQUIRE(r_ok != nullptr && r_ok->status == 200,
                "Case 10C follow-up request failed after deferred verify failure");

        // 10D. Exercise the actual DFlash2 layer getter, bypassing the dispatcher fault hook.
        // The fixture taps layers 0 and 2. Disable only the second tap to fail mid-gather,
        // then retry the same uncached prompt on the same slot and compare greedy tokens.
        const json req = {
            {"prompt", "alpha beta gamma delta"}, {"n_predict", 8}, {"temperature", 0.0},
            {"ignore_eos", true}, {"cache_prompt", false}, {"return_tokens", true}, {"id_slot", 0},
        };
        int status = 0;
        const auto baseline = http_post_json(cli, "/completion", req, &status);
        REQUIRE(status == 200 && baseline.at("timings").value("draft_n", 0) > 0,
                "Case 10D expected a working DFlash2 draft");
        const auto tokens = extract_tokens(baseline);
        REQUIRE(tokens.size() == 8, "Case 10D incomplete baseline");
        assert_all_slots_idle(srv, "Case 10D baseline");

        // Mutate the context only on the server owner thread, once before each prefill.
        static std::atomic<int> capture_layer_2{-1};
        srv.ctx_server.set_moe_pressure_owner_cb([](llama_context * ctx, bool idle) {
            if (!idle) {
                const int enable = capture_layer_2.exchange(-1);
                if (enable >= 0) {
                    llama_set_embeddings_layer_inp(ctx, 2, enable != 0);
                    llama_sched_reserve(ctx);
                }
            }
        });
        capture_layer_2.store(0);
        const auto missing = http_post_json(cli, "/completion", req, &status);
        REQUIRE(status == 500 && missing.dump().find("failed to process speculative draft batch") != std::string::npos,
                "Case 10D expected missing layer to fail the request: " + missing.dump());
        assert_all_slots_idle(srv, "Case 10D missing layer");

        capture_layer_2.store(1);
        const auto retry = http_post_json(cli, "/completion", req, &status);
        srv.ctx_server.set_moe_pressure_owner_cb(nullptr);
        REQUIRE(status == 200 && retry.at("timings").value("draft_n", 0) > 0,
                "Case 10D expected drafting to resume after re-enabling layer 2");
        CHECK_MSG(extract_tokens(retry) == tokens, "Case 10D recovered tokens diverged from baseline");
        assert_all_slots_idle(srv, "Case 10D retry");
    }

    std::printf("  Case 10 PASS: single-slot, multi-slot n=2, deferred verify, and missing draft input recovery\n");
}

} // namespace

// Case 11: a streamed response must carry the same text as the non-streamed one
// when generation ends on the token limit while the tail of the output is held
// back as a possible prefix of a stop string (e.g. a trailing "<" with stop "<|im_end|>").
static std::string sse_concat(const std::string & body, bool chat) {
    std::string out;
    size_t pos = 0;
    while ((pos = body.find("data: ", pos)) != std::string::npos) {
        pos += 6;
        const size_t end = body.find('\n', pos);
        const std::string line = body.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        pos = end == std::string::npos ? body.size() : end;
        if (line.rfind("[DONE]", 0) == 0) {
            continue;
        }
        const json j = json::parse(line, nullptr, false);
        if (j.is_discarded()) {
            continue;
        }
        if (!chat) {
            out += j.value("content", std::string());
        } else if (j.contains("choices")) {
            for (const auto & c : j["choices"]) {
                if (c.contains("delta") && c["delta"].contains("content") && c["delta"]["content"].is_string()) {
                    out += c["delta"]["content"].get<std::string>();
                }
            }
        }
    }
    return out;
}

// Responses API stream: concatenated output_text deltas, the output_text.done text, and
// whether output_text/content_part/output_item done events were preceded by an item and a
// content-part added event (one message item per response here; identities are not matched).
struct responses_stream_view {
    std::string deltas;
    std::string done_text;
    bool        lifecycle_ok = true;
};

static responses_stream_view responses_sse(const std::string & body) {
    responses_stream_view v;
    bool item_added = false, part_added = false;
    size_t pos = 0;
    while ((pos = body.find("data: ", pos)) != std::string::npos) {
        pos += 6;
        const size_t end = body.find('\n', pos);
        const json j = json::parse(body.substr(pos, end == std::string::npos ? std::string::npos : end - pos), nullptr, false);
        pos = end == std::string::npos ? body.size() : end;
        if (j.is_discarded() || !j.is_object()) {
            continue;
        }
        const std::string type = j.value("type", std::string());
        if (type == "response.output_item.added") {
            item_added = true;
        } else if (type == "response.content_part.added") {
            part_added = true;
        } else if (type == "response.output_text.delta") {
            v.deltas += j.value("delta", std::string());
        } else if (type == "response.output_text.done") {
            v.done_text = j.value("text", std::string());
            v.lifecycle_ok = v.lifecycle_ok && item_added && part_added;
        } else if (type == "response.content_part.done") {
            v.lifecycle_ok = v.lifecycle_ok && part_added;
        } else if (type == "response.output_item.done") {
            v.lifecycle_ok = v.lifecycle_ok && item_added;
        }
    }
    return v;
}

void test_case11_stream_keeps_text_held_for_partial_stop(const std::string & gguf_path) {
    std::printf("\n[Case 11] Streaming flushes text held back for a partial stop-string match...\n");
    EmbeddedHttpServer srv({
        "llama-server", "-m", gguf_path,
        "-c", "512", "--parallel", "1",
        "--jinja", "--reasoning", "off",
        "--no-warmup", "-ngl", "0", "-t", "2",
    });
    srv.add_post_route("/v1/responses", srv.routes->post_responses_oai);
    auto cli = srv.make_client();

    for (const bool chat : {false, true}) {
        const char * label = chat ? "11B /v1/chat/completions" : "11A /completion";
        const std::string path = chat ? "/v1/chat/completions" : "/completion";
        for (const int n_predict : {1, 6, 11, 17}) {
            json body = {
                {"n_predict", n_predict}, {"max_tokens", n_predict},
                {"temperature", 0.0}, {"seed", 42}, {"ignore_eos", true},
            };
            if (chat) {
                body["messages"] = json::array({{{"role", "user"}, {"content", "alpha beta gamma delta"}}});
            } else {
                body["prompt"] = "alpha beta gamma delta";
            }
            auto content_of = [&](const json & r) {
                return chat ? r["choices"][0]["message"].value("content", std::string()) : r.value("content", std::string());
            };

            int st = 0;
            const json plain = http_post_json(cli, path, body, &st);
            REQUIRE(st == 200, std::string(label) + " baseline status");
            const std::string text = content_of(plain);
            REQUIRE(!text.empty(), std::string(label) + " baseline produced no text");

            // The last character opens a stop string that never completes.
            const std::string stop = std::string(1, text.back()) + "\x01never";
            REQUIRE(text.find(stop) == std::string::npos, std::string(label) + " stop string unexpectedly present");
            body["stop"] = json::array({stop});

            const json with_stop = http_post_json(cli, path, body, &st);
            REQUIRE(st == 200, std::string(label) + " non-stream status");
            CHECK_MSG(content_of(with_stop) == text, std::string(label) + " non-stream content changed by stop");

            body["stream"] = true;
            auto r = cli.Post(path, body.dump(), "application/json");
            REQUIRE(r && r->status == 200, std::string(label) + " stream status");
            const std::string streamed = sse_concat(r->body, chat);
            CHECK_MSG(streamed == text, std::string(label) + " n_predict=" + std::to_string(n_predict) +
                      ": stream='" + streamed + "' non-stream='" + text + "'");
            if (chat) {
                // exactly one stream-start chunk (role: assistant)
                size_t n_role = 0;
                for (size_t q = 0; (q = r->body.find("\"role\":\"assistant\"", q)) != std::string::npos; ++q) {
                    ++n_role;
                }
                CHECK_MSG(n_role == 1, std::string(label) + " n_predict=" + std::to_string(n_predict) +
                          ": role chunks=" + std::to_string(n_role));
            }
        }
    }

    // 11C: /v1/responses stream must deliver the held text as output_text deltas (the done
    // event alone is not enough for delta consumers) with a well-formed event lifecycle.
    for (const int n_predict : {1, 6, 11, 17}) {
        json body = {
            {"input", "alpha beta gamma delta"}, {"max_output_tokens", n_predict},
            {"temperature", 0.0}, {"seed", 42}, {"ignore_eos", true}, {"stream", true},
        };
        auto r0 = cli.Post("/v1/responses", body.dump(), "application/json");
        REQUIRE(r0 && r0->status == 200, "11C baseline status");
        const auto base = responses_sse(r0->body);
        REQUIRE(!base.done_text.empty(), "11C baseline produced no text");
        CHECK_MSG(base.deltas == base.done_text, "11C baseline deltas differ from done text");

        body["stop"] = json::array({std::string(1, base.done_text.back()) + "\x01never"});
        auto r = cli.Post("/v1/responses", body.dump(), "application/json");
        REQUIRE(r && r->status == 200, "11C stream status");
        const auto v = responses_sse(r->body);
        CHECK_MSG(v.done_text == base.done_text, "11C done text changed by stop: '" + v.done_text + "'");
        CHECK_MSG(v.deltas == v.done_text, "11C n_predict=" + std::to_string(n_predict) +
                  ": deltas='" + v.deltas + "' done='" + v.done_text + "'");
        CHECK_MSG(v.lifecycle_ok, "11C done event without matching added event");
        size_t n_created = 0;
        for (size_t q = 0; (q = r->body.find("\"type\":\"response.created\"", q)) != std::string::npos; ++q) {
            ++n_created;
        }
        CHECK_MSG(n_created == 1, "11C n_predict=" + std::to_string(n_predict) + ": response.created events=" + std::to_string(n_created));
    }
}

int main() {
    ::signal(SIGPIPE, SIG_IGN);

    // Keep server/llama log output quiet so test output remains concise and fast.
    common_log_set_verbosity_thold(-1);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    const auto t_start = std::chrono::steady_clock::now();

    ggml_backend_load_all();
    llama_backend_init();

    const std::string tmp_root = "/tmp/test-server-e2e-smoke-" + std::to_string(static_cast<long long>(::getpid()));
    TempDirGuard tmp_guard(tmp_root);
    const std::string slot_dir = tmp_root + "/slots";
    ::mkdir(slot_dir.c_str(), 0755);
    const std::string offload_dir = tmp_root + "/kv-offload";
    ::mkdir(offload_dir.c_str(), 0700);

    try {
        const std::string target_gguf  = write_synthetic_llama_gguf(tmp_root + "/tiny-llama-target.gguf", /*n_layer=*/2, /*n_ctx_train=*/2048, /*seed=*/42);
        const std::string draft_gguf   = write_synthetic_llama_gguf(tmp_root + "/tiny-llama-draft.gguf",  /*n_layer=*/1, /*n_ctx_train=*/2048, /*seed=*/99);
        const std::string qwen4_gguf   = write_synthetic_qwen4_gguf(tmp_root + "/tiny-qwen4-hybrid.gguf", /*n_layer=*/4, /*n_ctx_train=*/512,  /*seed=*/2026);
        const std::string dflash2_gguf = write_synthetic_dflash2_gguf(tmp_root + "/tiny-dflash2-sel.gguf", /*n_layer=*/1, /*n_ctx_train=*/512, /*seed=*/777);

        std::printf("Synthesized tiny GGUF fixtures: target=%zu KiB, draft=%zu KiB, qwen4=%zu KiB, dflash2=%zu KiB\n",
                    get_file_size_bytes(target_gguf) / 1024,
                    get_file_size_bytes(draft_gguf) / 1024,
                    get_file_size_bytes(qwen4_gguf) / 1024,
                    get_file_size_bytes(dflash2_gguf) / 1024);

        test_case1_multiturn_prefix_cache_and_determinism(target_gguf, slot_dir);
        test_case2_kv_paged_growth_and_idle_trim(target_gguf, qwen4_gguf, slot_dir, offload_dir);
        test_case3_speculative_decoding_equivalence(target_gguf, draft_gguf);
        test_case4_edge_cases_errors_and_cancellation(target_gguf, slot_dir);
        test_case5_loopback_http_lifecycle_and_security(target_gguf, offload_dir);
        test_case6_ddtree_dflash2_server_e2e(qwen4_gguf, dflash2_gguf);
        test_case7_streaming_patched_request_and_thinking_tools(target_gguf);
        test_case8_hybrid_coding_agent_tool_loop(tmp_root);
        test_case9_context_overflow_recovery_and_paged_kv(target_gguf);
        test_case10_speculative_process_failure_no_hang(target_gguf, draft_gguf, qwen4_gguf, dflash2_gguf);
        test_case11_stream_keeps_text_held_for_partial_stop(target_gguf);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_start).count();

    std::printf("\ntest-server-e2e-smoke: %d passed, %d failed (wall=%.3fs)\n",
                g_pass, g_fail, static_cast<double>(elapsed_ms) / 1000.0);

    return g_fail == 0 ? 0 : 1;
}
