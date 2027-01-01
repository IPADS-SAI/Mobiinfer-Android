// Host test for dense chat turn boundaries on the hand-built vision ChatML path
// (ctx_vision_ set, no tool schemas).
//
// Vision cases: after a reply that ended with a generated <|im_end|>, the next
// turn starts with "\n"; a reply ended by the token limit or cancellation is
// closed with "<|im_end|>\n" before the next turn and recorded in the native
// history with the delivered text. The expected KV is the ChatML rendering of
// the history, with a prefilled image placed before its user turn as the live
// path places it.
//
// Unchanged cases (generic template, tight-VMEM reclaim, restore, tool schemas,
// thinking on the generic path, system prompt re-apply) compare against the KV
// that the session produced before this change, written out below.
//
// Oracle: the exact KV contents, tracked by position through decode, removal
// and shift calls, are compared as token ids and as their concatenated pieces.
// The synthetic vocabulary has no space prefix, so no whitespace is removed.
// An image is one entry covering its positions; mtmd wraps it in
// "<|vision_start|>" and "<|vision_end|>" text tokens, which are compared.
//
// Compiles the production DenseSession sources. Setup and inspection reach
// private members; every conversation step uses the public session API.

#include "android_openmp.h"
#include "chat.h"
#include "common.h"
#include "jni_dense_helpers.h"
#include "jni_device_probe.h"
#include "jni_moe_plan.h"
#include "jni_qwen_text.h"
#include "llama-moe-portable/provider.hpp"
#include "llama.h"
#include "moe_config.h"
#include "moe_runtime.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "sampling.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "src/llama-model-saver.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#define private public
#include "jni_dense_session.h"
#undef private

#define REQUIRE(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)

// DenseSession owns an optional portable MoE provider, never created here.
// Linked sections only need its destructor.
extern "C" [[noreturn]] void dense_turns_unused_provider_dtor() asm("_ZN12portable_moe8ProviderD1Ev");
extern "C" [[noreturn]] void dense_turns_unused_provider_dtor() { std::abort(); }

using namespace mobiinfer;

// KV contents of sequence 0 by position. An image is stored at its first
// position as kImage.
constexpr llama_token kImage = -1;
static std::map<llama_pos, llama_token> g_kv;
static int g_eval_fail = 0;  // image evaluations to fail

extern "C" int __real_llama_decode(llama_context * ctx, llama_batch batch);
extern "C" int __wrap_llama_decode(llama_context * ctx, llama_batch batch);
extern "C" int __wrap_llama_decode(llama_context * ctx, llama_batch batch) {
    const int rc = __real_llama_decode(ctx, batch);
    if (rc == 0 && batch.token) {
        REQUIRE(batch.pos, "session batch without positions");
        for (int i = 0; i < batch.n_tokens; ++i) g_kv[batch.pos[i]] = batch.token[i];
    }
    return rc;
}

extern "C" int32_t __real_mtmd_helper_eval_chunks(mtmd_context *, llama_context *, const mtmd_input_chunks *,
                                                  llama_pos, llama_seq_id, int32_t, bool, llama_pos *);
extern "C" int32_t __wrap_mtmd_helper_eval_chunks(mtmd_context *, llama_context *, const mtmd_input_chunks *,
                                                  llama_pos, llama_seq_id, int32_t, bool, llama_pos *);
extern "C" int32_t __wrap_mtmd_helper_eval_chunks(mtmd_context * mctx, llama_context * lctx,
                                                  const mtmd_input_chunks * chunks, llama_pos n_past,
                                                  llama_seq_id seq, int32_t n_batch, bool logits_last,
                                                  llama_pos * new_n_past) {
    bool has_image = false;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        has_image |= mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, i)) != MTMD_INPUT_CHUNK_TYPE_TEXT;
    }
    if (g_eval_fail > 0 && has_image) {  // injected image evaluation failure, nothing decoded
        --g_eval_fail;
        return 1;
    }
    const int32_t rc = __real_mtmd_helper_eval_chunks(mctx, lctx, chunks, n_past, seq, n_batch, logits_last, new_n_past);
    if (rc == 0) {
        llama_pos pos = n_past;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const auto * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n = 0;
                const auto * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
                for (size_t j = 0; j < n; ++j) g_kv[pos++] = tokens[j];
            } else {
                g_kv[pos] = kImage;
                pos += mtmd_input_chunk_get_n_pos(chunk);
            }
        }
        REQUIRE(pos == *new_n_past, "untracked mtmd positions");
    }
    return rc;
}

extern "C" bool __real_llama_memory_seq_rm(llama_memory_t, llama_seq_id, llama_pos, llama_pos);
extern "C" bool __wrap_llama_memory_seq_rm(llama_memory_t, llama_seq_id, llama_pos, llama_pos);
extern "C" bool __wrap_llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq, llama_pos p0, llama_pos p1) {
    const bool ok = __real_llama_memory_seq_rm(mem, seq, p0, p1);
    if (ok) {
        for (auto it = g_kv.begin(); it != g_kv.end();) {
            it = it->first >= std::max(p0, 0) && (p1 < 0 || it->first < p1) ? g_kv.erase(it) : std::next(it);
        }
    }
    return ok;
}

extern "C" void __real_llama_memory_seq_add(llama_memory_t, llama_seq_id, llama_pos, llama_pos, llama_pos);
extern "C" void __wrap_llama_memory_seq_add(llama_memory_t, llama_seq_id, llama_pos, llama_pos, llama_pos);
extern "C" void __wrap_llama_memory_seq_add(llama_memory_t mem, llama_seq_id seq, llama_pos p0, llama_pos p1,
                                            llama_pos delta) {
    __real_llama_memory_seq_add(mem, seq, p0, p1, delta);
    std::map<llama_pos, llama_token> moved;
    for (const auto & [pos, token] : g_kv) {
        moved[pos >= p0 && (p1 < 0 || pos < p1) ? pos + delta : pos] = token;
    }
    g_kv = std::move(moved);
}

extern "C" void __real_llama_memory_clear(llama_memory_t, bool);
extern "C" void __wrap_llama_memory_clear(llama_memory_t, bool);
extern "C" void __wrap_llama_memory_clear(llama_memory_t mem, bool data) {
    __real_llama_memory_clear(mem, data);
    g_kv.clear();
}

namespace {

constexpr const char * kChatml =
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

constexpr llama_token kNewline    = 98;
constexpr llama_token kImEnd      = 100;
constexpr llama_token kWorld      = 105;
constexpr llama_token kReply      = 118;
constexpr llama_token kThinkStart = 125;
constexpr llama_token kThinkEnd   = 126;

constexpr const char * kTools =
    R"([{"type":"function","function":{"name":"test","description":"test","parameters":{"type":"object","properties":{}}}}])";

void set_tensor_data(ggml_tensor * tensor, void * userdata) {
    std::mt19937 gen(static_cast<uint32_t>(std::hash<std::string>{}(tensor->name) + *static_cast<size_t *>(userdata)));
    std::normal_distribution<float> dis(0.0f, 0.15f);
    const int64_t n = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> data(n);
        for (auto & v : data) v = dis(gen);
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> data(n);
        for (auto & v : data) v = ggml_fp32_to_fp16(dis(gen));
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

// Tiny llama model with a ChatML-capable SPM vocab and no space prefix, so
// decoded pieces concatenate to exactly the tokenized text.
void write_model(const std::string & path) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              static_cast<uint32_t>(4096));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);

    constexpr size_t n_vocab = 128;
    ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(n_vocab));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));
    ms.add_kv(LLM_KV_TOKENIZER_ADD_PREFIX, false);
    ms.add_kv(LLM_KV_TOKENIZER_CHAT_TEMPLATE, kChatml);

    std::vector<std::string> text(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> types(n_vocab, 1);
    text[0] = "<unk>"; types[0] = 2;
    text[1] = "<s>";   types[1] = 3;
    text[2] = "</s>";  types[2] = 3;
    text[3] = "\xe2\x96\x81";
    for (int ch = 33; ch <= 126; ++ch) {
        text[4 + ch - 33] = std::string(1, static_cast<char>(ch));
    }
    text[kNewline] = "\n";
    const char * extra[] = {
        "<|im_start|>", "<|im_end|>", "user", "assistant", "system", "hello", "world", "alpha", "beta",
        "gamma", "delta", "turn", "cache", "prefix", "paged", "spec", "smoke", "token", "query", "reply",
        "context", "memory", "server", "client", "status", "health", "<think>", "</think>", "tool",
    };
    for (size_t i = 0; i < std::size(extra); ++i) {
        text[99 + i] = extra[i];
        scores[99 + i] = 1.0f;
    }
    types[99] = types[100] = types[125] = types[126] = 3;
    std::vector<const char *> ptrs;
    for (const auto & t : text) ptrs.push_back(t.c_str());
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());

    llama_model_params mparams = llama_model_default_params();
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(ggml_backend_dev_get(i));
            break;
        }
    }
    devs.push_back(nullptr);
    mparams.devices = devs.data();
    size_t seed = 17;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mparams));
    REQUIRE(model, "synthetic model init failed");
    llama_model_save_to_file(model.get(), path.c_str());
}

float mmproj_value(uint32_t seed, size_t idx, float scale) {
    uint32_t x = seed * 2654435761u ^ static_cast<uint32_t>(idx * 2246822519u + 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

// Tiny qwen3vl_merger projector (the portable default dense model is Qwen3-VL).
void write_mmproj(const std::string & path) {
    constexpr int n_embd = 32, n_ff = 64, proj_dim = 64, patch = 4, merge = 2, side = 4;
    gguf_context_ptr gctx(gguf_init_empty());
    gguf_set_val_str (gctx.get(), "general.architecture", "clip");
    gguf_set_val_bool(gctx.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str (gctx.get(), "clip.projector_type", "qwen3vl_merger");
    gguf_set_val_bool(gctx.get(), "clip.use_gelu", true);
    gguf_set_val_u32 (gctx.get(), "clip.vision.embedding_length", n_embd);
    gguf_set_val_u32 (gctx.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32 (gctx.get(), "clip.vision.feed_forward_length", n_ff);
    gguf_set_val_u32 (gctx.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32 (gctx.get(), "clip.vision.projection_dim", proj_dim);
    gguf_set_val_f32 (gctx.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (gctx.get(), "clip.vision.image_size", side * patch);
    gguf_set_val_u32 (gctx.get(), "clip.vision.patch_size", patch);
    gguf_set_val_u32 (gctx.get(), "clip.vision.spatial_merge_size", merge);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gctx.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gctx.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean, 3);

    ggml_init_params params = { 4u * 1024u * 1024u, nullptr, false };
    ggml_context_ptr ctx(ggml_init(params));
    uint32_t seed = 17;
    auto add_f32 = [&](const char * name, int64_t ne0, int64_t ne1 = 1, float scale = 0.08f, float bias = 0.0f) {
        ggml_tensor * t = ne1 == 1 ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0)
                                   : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        auto * data = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) data[i] = bias + mmproj_value(seed, i, scale);
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_conv = [&](const char * name) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, patch, patch, 3, n_embd);
        ggml_set_name(t, name);
        auto * data = static_cast<ggml_fp16_t *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) data[i] = ggml_fp32_to_fp16(mmproj_value(seed, i, 0.1f));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    add_conv("v.patch_embd.weight");
    add_conv("v.patch_embd.weight.1");
    add_f32("v.patch_embd.bias", n_embd);
    add_f32("v.position_embd.weight", n_embd, side * side, 0.15f);
    add_f32("v.blk.0.ln1.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln1.bias", n_embd);
    add_f32("v.blk.0.attn_qkv.weight", n_embd, 3 * n_embd);
    add_f32("v.blk.0.attn_qkv.bias", 3 * n_embd);
    add_f32("v.blk.0.attn_out.weight", n_embd, n_embd);
    add_f32("v.blk.0.attn_out.bias", n_embd);
    add_f32("v.blk.0.ln2.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln2.bias", n_embd);
    add_f32("v.blk.0.ffn_up.weight", n_embd, n_ff);
    add_f32("v.blk.0.ffn_up.bias", n_ff);
    add_f32("v.blk.0.ffn_down.weight", n_ff, n_embd);
    add_f32("v.blk.0.ffn_down.bias", n_embd);
    add_f32("v.post_ln.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.post_ln.bias", n_embd);
    add_f32("mm.0.weight", n_embd * merge * merge, n_embd * merge * merge);
    add_f32("mm.0.bias", n_embd * merge * merge);
    add_f32("mm.2.weight", n_embd * merge * merge, proj_dim);
    add_f32("mm.2.bias", proj_dim);
    REQUIRE(gguf_write_to_file(gctx.get(), path.c_str(), false), "cannot write mmproj");
}

std::vector<uint8_t> bmp16() {
    const int w = 16, h = 16, row = w * 3, size = 54 + row * h;
    std::vector<uint8_t> b(size, 0);
    auto put32 = [&](int off, uint32_t v) { for (int i = 0; i < 4; ++i) b[off + i] = (v >> (8 * i)) & 255; };
    b[0] = 'B'; b[1] = 'M'; put32(2, size); put32(10, 54); put32(14, 40); put32(18, w); put32(22, h);
    b[26] = 1; b[28] = 24; put32(34, row * h);
    for (int i = 54; i < size; ++i) b[i] = static_cast<uint8_t>(i * 37);
    return b;
}

struct Paths {
    std::string model;
    std::string mmproj;
};

enum class Path { generic, vision };
enum class End { eog, limit, cancel };

const char * name(Path p) { return p == Path::generic ? "generic" : "vision"; }
const char * name(End e) { return e == End::eog ? "eog" : e == End::limit ? "limit" : "cancel"; }

struct Options {
    bool tight_vmem = false;
    bool thinking = false;
    bool tools = false;
};

bool g_tight_vmem = false;
const llama_vocab * g_vocab = nullptr;

class Session {
public:
    Session(const Paths & paths, Path path, const Options & opt = {}) : s_(callbacks()) {
        g_tight_vmem = opt.tight_vmem;
        auto mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        s_.model_ = llama_model_load_from_file(paths.model.c_str(), mparams);
        REQUIRE(s_.model_, "model load failed");
        g_vocab = llama_model_get_vocab(s_.model_);
        auto cparams = llama_context_default_params();
        cparams.n_ctx = 512;
        cparams.n_batch = cparams.n_ubatch = 64;
        cparams.n_threads = cparams.n_threads_batch = 2;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        s_.context_ = llama_init_from_model(s_.model_, cparams);
        REQUIRE(s_.context_, "context init failed");
        s_.n_ctx_ = llama_n_ctx(s_.context_);
        s_.batch_size_ = 64;
        s_.batch_ = llama_batch_init(64, 0, 1);
        s_.chat_templates_ = common_chat_templates_init(s_.model_, kChatml);
        s_.sampler_ = s_.new_sampler(0.0f);
        s_.sampler_applied_temp_ = 0.0f;
        if (path == Path::vision) {
            auto vparams = mtmd_context_params_default();
            vparams.use_gpu = false;
            vparams.print_timings = false;
            vparams.n_threads = 2;
            s_.ctx_vision_ = mtmd_init_from_file(paths.mmproj.c_str(), s_.model_, vparams);
            REQUIRE(s_.ctx_vision_, "mmproj load failed");
        }
        if (opt.thinking) {
            // MiniCPM-V 4.7 prefix on the vision path; the generic path appends
            // the MiniCPM5 thinking suffix for any template.
            s_.set_minicpmv_version(47);
            s_.set_enable_thinking(true);
        }
        if (opt.tools) {
            s_.set_tool_schemas(kTools);
        }
        g_kv.clear();
    }

    ~Session() {
        mtmd_free(s_.ctx_vision_);
        s_.ctx_vision_ = nullptr;
        common_sampler_free(s_.sampler_);
        s_.sampler_ = nullptr;
        llama_batch_free(s_.batch_);
        s_.batch_ = {};
        llama_free(s_.context_);
        s_.context_ = nullptr;
        llama_model_free(s_.model_);
        s_.model_ = nullptr;
        g_tight_vmem = false;
    }

    void system(const std::string & text, bool keep_state = false) {
        REQUIRE(s_.apply_system_prompt(text, keep_state) == 0, "system prompt failed");
        check_position();
    }

    void image(int inject_failures = 0) {
        const auto bmp = bmp16();
        g_eval_fail = inject_failures;
        const int rc = s_.prefill_image_encoded(bmp.data(), bmp.size());
        g_eval_fail = 0;
        REQUIRE(rc == 0, "image prefill failed");
        check_position();
    }

    void failed_image() {
        const auto bmp = bmp16();
        g_eval_fail = 1;
        const int rc = s_.prefill_image_encoded(bmp.data(), bmp.size());
        g_eval_fail = 0;
        REQUIRE(rc != 0, "injected image failure was not reported");
        check_position();
    }

    void user(const std::string & text, int n_predict) {
        std::string err;
        REQUIRE(s_.process_user_prompt(text, n_predict, {}, err) == 0, "user prompt failed: " + err);
        check_position();
    }

    // Generates the forced tokens, then ends the reply the given way. For
    // End::limit, process_user_prompt must have been given n_predict equal to
    // the number of tokens. Returns the delivered text, as Kotlin accumulates it.
    std::string reply(const std::vector<llama_token> & tokens, End end) {
        std::string delivered;
        for (auto token : tokens) {
            const auto step = force(token);
            REQUIRE(!step.done, "generation stopped early");
            delivered += step.text;
        }
        if (end == End::eog) {
            REQUIRE(force(kImEnd).done, "EOG did not end the reply");
        } else if (end == End::limit) {
            REQUIRE(force(kReply).done, "token limit did not end the reply");
        } else {
            s_.cancel_generation();
        }
        return delivered;
    }

    void restore(const std::vector<RestoreTurn> & turns) {
        REQUIRE(s_.restore_history(turns) == 0, "restore failed");
        check_position();
    }

    std::string history() const {
        std::string out;
        for (const auto & m : s_.chat_msgs_) out += "[" + m.role + ":" + m.content + "]";
        return out;
    }

    std::vector<llama_token> kv_tokens() const {
        std::vector<llama_token> out;
        for (const auto & [pos, token] : g_kv) out.push_back(token);
        return out;
    }

    std::string kv_text() const {
        std::string out;
        for (const auto & [pos, token] : g_kv) {
            out += token == kImage ? std::string("<IMG>") : common_token_to_piece(s_.context_, token, true);
        }
        return out;
    }

    DenseSession s_;

private:
    static DenseSessionCallbacks callbacks() {
        DenseSessionCallbacks c;
        c.get_sampling_temperature = +[] { return 0.0f; };
        c.make_cpu_openmp_blocktime_guard = +[] { return ScopedOpenmpBlocktime(false, 0, 0, nullptr); };
        c.get_active_backend = +[] { return RuntimeBackend::CPU; };
        c.tight_htp_vmem = +[] { return g_tight_vmem; };
        return c;
    }

    DenseTokenStep force(llama_token token) {
        float * logits = llama_get_logits_ith(s_.context_, -1);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(s_.model_));
        std::fill(logits, logits + n_vocab, -1000.0f);
        logits[token] = 1000.0f;
        const auto step = s_.generate_next_token();
        check_position();
        return step;
    }

    void check_position() const {
        const llama_pos kv = llama_memory_seq_pos_max(llama_get_memory(s_.context_), 0) + 1;
        REQUIRE(s_.current_position_ == kv, "position counter out of sync with the KV cache");
        REQUIRE(g_kv.empty() || g_kv.rbegin()->first < kv, "tracked KV beyond the cache");
    }
};

std::string show(std::string s) {
    for (size_t i = 0; (i = s.find('\n', i)) != std::string::npos; i += 2) s.replace(i, 1, "\\n");
    return s;
}

// Expected KV contents: exact text and exact token ids.
struct Expect {
    std::string text;
    std::vector<llama_token> ids;
};

Expect operator+(Expect a, const Expect & b) {
    a.text += b.text;
    a.ids.insert(a.ids.end(), b.ids.begin(), b.ids.end());
    return a;
}

// Prompt text, tokenized as the session tokenizes prompts (special tokens parsed).
Expect T(const std::string & text) {
    return { text, common_tokenize(g_vocab, text, false, true) };
}

// Sampled tokens, kept as generated.
Expect G(const std::vector<llama_token> & tokens) {
    Expect e;
    for (auto t : tokens) e.text += common_token_to_piece(g_vocab, t, true);
    e.ids = tokens;
    return e;
}

// An image as mtmd wraps it for qwen3vl.
Expect I() {
    return T("<|vision_start|>") + Expect{ "<IMG>", { kImage } } + T("<|vision_end|>");
}

int g_failures = 0;

void check(const char * group, const std::string & label, Session & s,
           const Expect & want, const std::string * want_history = nullptr) {
    std::vector<std::string> errors;
    const std::string kv = s.kv_text();
    if (kv != want.text) {
        errors.push_back("KV text\n    got : " + show(kv) + "\n    want: " + show(want.text));
    } else if (s.kv_tokens() != want.ids) {
        errors.push_back("KV token ids differ for the same text: " + show(kv));
    }
    if (want_history && s.history() != *want_history) {
        errors.push_back("native history\n    got : " + show(s.history()) + "\n    want: " + show(*want_history));
    }
    if (errors.empty()) {
        std::cout << "ok   [" << group << "] " << label << "\n";
        return;
    }
    ++g_failures;
    for (const auto & e : errors) std::cerr << "FAIL [" << group << "] " << label << ": " << e << "\n";
}

template <typename Fn>
void run(const char * group, const std::string & label, Fn && fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        ++g_failures;
        std::cerr << "FAIL [" << group << "] " << label << ": " << e.what() << "\n";
    }
}

const std::vector<llama_token> kWorldWorld = { kWorld, kWorld };
const std::vector<llama_token> kThinking   = { kWorld, kThinkEnd, kNewline, kReply };
const char * kAssistant      = "<|im_start|>assistant\n";
const char * kAssistantThink = "<|im_start|>assistant\n<think>\n";
const char * kAssistantEmpty = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

Expect sys() {
    return T("<s><|im_start|>system\nsystem<|im_end|>\n");
}

Expect user(const std::string & text, const char * assistant = kAssistant) {
    return T("<|im_start|>user\n" + text + "<|im_end|>\n" + assistant);
}

// ---- Vision ChatML: the behaviour this change defines -------------------------

struct Turn {
    bool image;
    std::string user;
    std::vector<llama_token> reply;
    End end;
};

// A reply followed by the ChatML end of turn: the sampled <|im_end|> plus "\n",
// or "<|im_end|>\n" decoded when the token limit or cancellation cut it.
Expect closed_reply(const std::vector<llama_token> & reply, End end) {
    return G(reply) + (end == End::eog ? G({ kImEnd }) + T("\n") : T("<|im_end|>\n"));
}

void vision_case(const Paths & paths, const std::string & label, const std::vector<Turn> & turns) {
    run("vision", label, [&] {
        Session s(paths, Path::vision);
        s.system("system");
        Expect want = sys();
        std::string want_history = "[system:system]";
        for (const auto & t : turns) {
            if (t.image) s.image();
            s.user(t.user, t.end == End::limit ? static_cast<int>(t.reply.size()) : 64);
            const std::string delivered = s.reply(t.reply, t.end);
            REQUIRE(delivered == G(t.reply).text, "unexpected delivered text");
            // The live path prefills an image before its user turn.
            want = want + (t.image ? I() : Expect{}) + user(t.user) + closed_reply(t.reply, t.end);
            want_history += "[user:" + t.user + "][assistant:" + delivered + "]";
        }
        s.user("query", 4);
        want = want + user("query");
        want_history += "[user:query]";
        check("vision", label, s, want, &want_history);
    });
}

void vision_cases(const Paths & paths) {
    for (End end : { End::eog, End::limit, End::cancel }) {
        vision_case(paths, name(end), { { false, "hello", kWorldWorld, end } });
        vision_case(paths, std::string(name(end)) + " then image",
                    { { false, "hello", kWorldWorld, end }, { true, "alpha", kWorldWorld, End::eog } });
        vision_case(paths, std::string("image, ") + name(end), { { true, "hello", kWorldWorld, end } });
    }
    vision_case(paths, "mixed multi-turn", {
        { false, "hello", kWorldWorld, End::limit },
        { true, "alpha", { kReply }, End::cancel },
        { false, "beta", { kWorld }, End::eog },
        { true, "gamma", kWorldWorld, End::limit },
        { true, "delta", { kReply }, End::eog },
    });

    // The end of a cancelled reply is decoded before an image whose evaluation
    // then fails; the retried image and the next turn must not repeat it.
    run("vision", "cancel, failed image, image", [&] {
        Session s(paths, Path::vision);
        s.system("system");
        s.user("hello", 64);
        s.reply(kWorldWorld, End::cancel);
        s.failed_image();
        s.image();
        s.user("query", 4);
        const std::string want_history = "[system:system][user:hello][assistant:worldworld][user:query]";
        check("vision", "cancel, failed image, image", s,
              sys() + user("hello") + closed_reply(kWorldWorld, End::cancel) + I() + user("query"), &want_history);
    });

    // Tight VMEM reclaims only before an image; a text turn still ends the reply.
    run("vision", "tight VMEM, limit then text", [&] {
        Options opt;
        opt.tight_vmem = true;
        Session s(paths, Path::vision, opt);
        s.system("system");
        s.user("hello", 2);
        s.reply(kWorldWorld, End::limit);
        s.user("query", 4);
        check("vision", "tight VMEM, limit then text", s,
              sys() + user("hello") + closed_reply(kWorldWorld, End::limit) + user("query"));
    });

    // MiniCPM-V thinking prefix. The KV keeps the reasoning; the recorded
    // answer drops it, as EOG already did before this change.
    for (End end : { End::eog, End::cancel }) {
        const std::string label = std::string("thinking, ") + name(end);
        run("vision", label, [&] {
            Options opt;
            opt.thinking = true;
            Session s(paths, Path::vision, opt);
            s.system("system");
            s.user("hello", 64);
            const std::string delivered = s.reply(kThinking, end);
            REQUIRE(delivered == "<think>\nworld</think>\nreply", "unexpected delivered text: " + show(delivered));
            s.user("query", 4);
            const std::string want_history = "[system:system][user:hello][assistant:reply][user:query]";
            check("vision", label, s,
                  sys() + user("hello", kAssistantThink) + closed_reply(kThinking, end) + user("query", kAssistantThink),
                  &want_history);
        });
    }

    // Unclosed <think> on vision cancel/limit/EOG must be stripped by
    // strip_think_for_generic_history rather than leaking raw <think> into chat_msgs_.
    for (End end : { End::eog, End::limit, End::cancel }) {
        const std::string label = std::string("thinking unclosed, ") + name(end);
        run("vision", label, [&] {
            Options opt;
            opt.thinking = true;
            Session s(paths, Path::vision, opt);
            s.system("system");
            s.user("hello", end == End::limit ? 1 : 64);
            const std::string delivered = s.reply({ kWorld }, end);
            REQUIRE(delivered == "<think>\nworld", "unexpected delivered text: " + show(delivered));
            s.user("query", 4);
            const std::string want_history = "[system:system][user:hello][assistant:][user:query]";
            check("vision", label, s,
                  sys() + user("hello", kAssistantThink) + closed_reply({ kWorld }, end) + user("query", kAssistantThink),
                  &want_history);
        });
    }

    // Prose preceding an unclosed <think> must be preserved in native history.
    run("vision", "prose before unclosed think, cancel", [&] {
        Session s(paths, Path::vision);
        s.system("system");
        s.user("hello", 64);
        const std::vector<llama_token> partial = { kReply, kNewline, kThinkStart, kWorld };
        const std::string delivered = s.reply(partial, End::cancel);
        REQUIRE(delivered == "reply\n<think>world", "unexpected delivered text: " + show(delivered));
        s.user("query", 4);
        const std::string want_history = "[system:system][user:hello][assistant:reply][user:query]";
        check("vision", "prose before unclosed think, cancel", s,
              sys() + user("hello") + closed_reply(partial, End::cancel) + user("query"),
              &want_history);
    });
}

// ---- Other paths: the KV and history the session produced before this change ----

void unchanged_cases(const Paths & paths) {
    // Generic template path, including its existing extra newlines.
    for (End end : { End::eog, End::limit, End::cancel }) {
        const std::string label = std::string("generic ") + name(end);
        run("unchanged", label, [&] {
            Session s(paths, Path::generic);
            s.system("system");
            s.user("hello", end == End::limit ? 2 : 64);
            s.reply(kWorldWorld, end);
            s.user("query", 4);
            const std::string want_history = end == End::eog
                ? "[system:system][user:hello][assistant:worldworld][user:query]"
                : "[system:system][user:hello][user:query]";
            check("unchanged", label, s,
                  sys() + T("\n") + user("hello", kAssistantEmpty) + G(kWorldWorld) +
                  (end == End::eog ? G({ kImEnd }) : Expect{}) + T("\n") + user("query", kAssistantEmpty),
                  &want_history);
        });
    }
    run("unchanged", "generic thinking eog", [&] {
        Options opt;
        opt.thinking = true;
        Session s(paths, Path::generic, opt);
        s.system("system");
        s.user("hello", 64);
        s.reply(kThinking, End::eog);
        s.user("query", 4);
        const std::string want_history = "[system:system][user:hello][assistant:reply][user:query]";
        check("unchanged", "generic thinking eog", s,
              sys() + T("\n") + user("hello", kAssistantThink) + G(kThinking) + G({ kImEnd }) + T("\n") +
              user("query", kAssistantThink),
              &want_history);
    });

    // Tight VMEM: an image reclaims everything after the system prompt, the
    // previous reply included, so nothing ends that reply.
    for (End end : { End::eog, End::limit, End::cancel }) {
        for (bool first_image : { false, true }) {
            const std::string label = std::string("tight VMEM ") + (first_image ? "image, " : "") + name(end) + ", image";
            run("unchanged", label, [&] {
                Options opt;
                opt.tight_vmem = true;
                Session s(paths, Path::vision, opt);
                s.system("system");
                if (first_image) s.image();
                s.user("hello", end == End::limit ? 2 : 64);
                s.reply(kWorldWorld, end);
                s.image();
                s.user("query", 4);
                check("unchanged", label, s, sys() + I() + user("query"));
            });
        }
    }
    run("unchanged", "tight VMEM cancel, image retried after reclaim", [&] {
        Options opt;
        opt.tight_vmem = true;
        Session s(paths, Path::vision, opt);
        s.system("system");
        s.user("hello", 64);
        s.reply(kWorldWorld, End::cancel);
        s.image(/*inject_failures=*/1);
        s.user("query", 4);
        check("unchanged", "tight VMEM cancel, image retried after reclaim", s, sys() + I() + user("query"));
    });

    // restoreHistory: replayed turns are already closed; vision puts the image
    // inside its user turn.
    const std::vector<RestoreTurn> history = {
        { "system", "system", {} },
        { "user", "hello", {} },
        { "assistant", "worldworld", {} },
        { "user", "alpha", {} },
        { "assistant", "reply", {} },
    };
    const std::string restored_history =
        "[system:system][user:hello][assistant:worldworld][user:alpha][assistant:reply][user:query]";
    run("unchanged", "vision restore", [&] {
        auto turns = history;
        turns[1].images.push_back(bmp16());
        Session s(paths, Path::vision);
        s.restore(turns);
        s.user("query", 4);
        check("unchanged", "vision restore", s,
              sys() + T("<|im_start|>user\n") + I() + T("hello<|im_end|>\n<|im_start|>assistant\n") +
              T("worldworld<|im_end|>\n") + user("alpha") + T("reply<|im_end|>\n") + user("query"),
              &restored_history);
    });
    run("unchanged", "generic restore", [&] {
        Session s(paths, Path::generic);
        s.restore(history);
        s.user("query", 4);
        check("unchanged", "generic restore", s,
              sys() + T("\n") + user("hello", kAssistantEmpty) + T("<|im_start|>assistant\nworldworld<|im_end|>\n\n") +
              user("alpha", kAssistantEmpty) + T("<|im_start|>assistant\nreply<|im_end|>\n\n") +
              user("query", kAssistantEmpty),
              &restored_history);
    });

    // Tool schemas: every user turn renders the system block again through the
    // full-history template path.
    for (End end : { End::eog, End::cancel }) {
        for (Path path : { Path::generic, Path::vision }) {
            const std::string label = std::string(name(path)) + " tools " + name(end);
            run("unchanged", label, [&] {
                Options opt;
                opt.tools = true;
                Session s(paths, path, opt);
                s.system("system");
                if (path == Path::vision) s.image();
                s.user("hello", 64);
                s.reply(kWorldWorld, end);
                s.user("query", 4);
                const char * assistant = path == Path::generic ? kAssistantEmpty : kAssistant;
                const Expect system_again = T("<|im_start|>system\nsystem<|im_end|>\n");
                const std::string want_history = end == End::eog
                    ? "[system:system][user:hello][assistant:worldworld][user:query]"
                    : "[system:system][user:hello][user:query]";
                check("unchanged", label, s,
                      sys() + T(kAssistant) + (path == Path::vision ? I() : Expect{}) + system_again +
                      user("hello", assistant) + G(kWorldWorld) + (end == End::eog ? G({ kImEnd }) : Expect{}) +
                      system_again + user("query", assistant),
                      &want_history);
            });
        }
    }

    // Re-applying the system prompt appends it without ending the reply.
    for (End end : { End::eog, End::cancel }) {
        const std::string label = std::string("vision system re-apply after ") + name(end);
        run("unchanged", label, [&] {
            Session s(paths, Path::vision);
            s.system("system");
            s.user("hello", 64);
            s.reply(kWorldWorld, end);
            s.system("delta", /*keep_state=*/true);
            s.user("query", 4);
            const std::string want_history = "[system:delta][user:query]";
            check("unchanged", label, s,
                  sys() + user("hello") + G(kWorldWorld) + (end == End::eog ? G({ kImEnd }) : Expect{}) +
                  T("<|im_start|>system\ndelta<|im_end|>\n") + user("query"),
                  &want_history);
        });
    }
}

void quiet_log(ggml_log_level, const char *, void *) {}

} // namespace

int main() {
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    ggml_backend_load_all();

    const auto dir = std::filesystem::temp_directory_path() /
                     ("test-jni-dense-turns-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const Paths paths = { (dir / "model.gguf").string(), (dir / "mmproj.gguf").string() };

    try {
        write_model(paths.model);
        write_mmproj(paths.mmproj);
        vision_cases(paths);
        unchanged_cases(paths);
    } catch (const std::exception & e) {
        std::cerr << "FAIL " << e.what() << "\n";
        g_failures++;
    }
    std::filesystem::remove_all(dir);
    if (g_failures) {
        std::cerr << g_failures << " case(s) failed\n";
        return 1;
    }
    std::cout << "all dense turn-boundary cases passed\n";
    return 0;
}
