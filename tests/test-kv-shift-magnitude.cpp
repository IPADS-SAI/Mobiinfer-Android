// The K-shift must only rotate the cached keys: they already carry the RoPE magnitude factor of their
// first RoPE (YaRN mscale, rope.scaling.attn_factor). Public llama_memory_* API, synthetic LLAMA model, CPU.
//   1. a shift whose net delta is zero must leave the next-token logits unchanged;
//   2. with one layer, K/V depend only on (token, position), so shifting a prompt decoded at 0..7 by +3
//      must give the same next-token logits as decoding the prompt at 3..10 directly.
// Each runs without scaling, with YaRN (freq_scale 0.25) and with rope.scaling.attn_factor = 1.5.

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                    \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            ++g_fail;                                                                       \
            std::fprintf(stderr, "FAIL [line %d]: %s -- %s\n", __LINE__, #cond, (msg));     \
        }                                                                                   \
    } while (0)

constexpr int N_VOCAB = 32;

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    std::mt19937 gen(static_cast<uint32_t>(*static_cast<const size_t *>(userdata)));
    std::normal_distribution<float> dis(0.0f, 1.0f);
    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (auto & v : tmp) {
            v = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (auto & v : tmp) {
            v = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    }
}

llama_model_ptr make_model(uint32_t n_layer, float rope_attn_factor) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(32));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    if (rope_attn_factor != 1.0f) {
        ms.add_kv(LLM_KV_ROPE_SCALING_ATTN_FACTOR, rope_attn_factor);
    }
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);

    ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(N_VOCAB));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));

    std::vector<std::string>  tok_strs(N_VOCAB);
    std::vector<const char *> tok_ptrs(N_VOCAB);
    std::vector<float>        tok_scores(N_VOCAB, 0.0f);
    std::vector<int32_t>      tok_types(N_VOCAB, 1);
    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    for (int t = 3; t < N_VOCAB; ++t) {
        tok_strs[t] = " t" + std::to_string(t);
    }
    for (int t = 0; t < N_VOCAB; ++t) {
        tok_ptrs[t] = tok_strs[t].c_str();
    }
    gguf_set_arr_str(gguf.get(),  "tokenizer.ggml.tokens",     tok_ptrs.data(),   tok_ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  tok_types.size());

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

    size_t seed = 1234;
    return llama_model_ptr(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mparams));
}

llama_context_ptr make_ctx(llama_model * model, bool yarn, bool f32_kv = false) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 64;
    cparams.n_batch    = 16;
    cparams.n_ubatch   = 16;
    if (f32_kv) {
        cparams.type_k = GGML_TYPE_F32; // no F16 re-rounding of the shifted keys: isolates the RoPE math
        cparams.type_v = GGML_TYPE_F32;
    }
    if (yarn) {
        cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
        cparams.rope_freq_scale   = 0.25f; // YaRN factor 4 -> mscale = 1 + 0.1*ln(4)
        cparams.yarn_orig_ctx     = 16;
    }
    cparams.n_threads  = 2;
    cparams.n_threads_batch = 2;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

// decode tokens[i] at positions p0 + i in sequence seq; logits only for the last token
int decode_seq(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos p0, llama_seq_id seq) {
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = p0 + static_cast<llama_pos>(i);
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i]    = (i + 1 == tokens.size());
    }
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

std::vector<float> last_logits(llama_context * ctx) {
    const float * l = llama_get_logits_ith(ctx, -1);
    return l ? std::vector<float>(l, l + N_VOCAB) : std::vector<float>();
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return INFINITY;
    }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY; // non-finite logits must never compare equal
        }
        m = std::fmax(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

const std::vector<llama_token> k_prompt = { 1, 7, 11, 13, 17, 19, 23, 29 }; // positions 0..7

void run_zero_net(llama_model * model, bool yarn, const char * name) {
    llama_context_ptr ctx_ref   = make_ctx(model, yarn);
    llama_context_ptr ctx_shift = make_ctx(model, yarn);
    if (!ctx_ref || !ctx_shift) {
        CHECK(false, "context creation failed");
        return;
    }
    CHECK(decode_seq(ctx_ref.get(),   k_prompt, 0, 0) == 0, name);
    CHECK(decode_seq(ctx_shift.get(), k_prompt, 0, 0) == 0, name);

    llama_memory_t mem = llama_get_memory(ctx_shift.get());
    CHECK(llama_memory_can_shift(mem), name);

    // move every cell by +3 and back: the positions are unchanged, the pending shift of each cell is 0,
    // but a K-shift is still run over the whole cache on the next decode
    llama_memory_seq_add(mem, 0, 0, 8,  3);
    llama_memory_seq_add(mem, 0, 3, 11, -3);
    CHECK(llama_memory_seq_pos_min(mem, 0) == 0 && llama_memory_seq_pos_max(mem, 0) == 7, name);

    const std::vector<llama_token> q = { 5 };
    CHECK(decode_seq(ctx_ref.get(),   q, 8, 0) == 0, name);
    CHECK(decode_seq(ctx_shift.get(), q, 8, 0) == 0, name);

    const float d = max_abs_diff(last_logits(ctx_ref.get()), last_logits(ctx_shift.get()));
    std::printf("%s: zero net K-shift vs no shift: max |dlogit| = %.6g\n", name, d);
    CHECK(d <= 1e-4f, name);
}

// model must have a single layer
void run_nonzero(llama_model * model, bool yarn, const char * name) {
    llama_context_ptr ctx_ref   = make_ctx(model, yarn, true);
    llama_context_ptr ctx_shift = make_ctx(model, yarn, true);
    if (!ctx_ref || !ctx_shift) {
        CHECK(false, "context creation failed");
        return;
    }
    CHECK(decode_seq(ctx_ref.get(),   k_prompt, 3, 0) == 0, name); // keys computed at 3..10
    CHECK(decode_seq(ctx_shift.get(), k_prompt, 0, 0) == 0, name); // keys computed at 0..7 ...

    llama_memory_t mem = llama_get_memory(ctx_shift.get());
    llama_memory_seq_add(mem, 0, 0, 8, 3);                         // ... and rotated to 3..10
    CHECK(llama_memory_seq_pos_min(mem, 0) == 3 && llama_memory_seq_pos_max(mem, 0) == 10, name);

    const std::vector<llama_token> q = { 5 };
    CHECK(decode_seq(ctx_ref.get(),   q, 11, 0) == 0, name);
    CHECK(decode_seq(ctx_shift.get(), q, 11, 0) == 0, name);

    const float d = max_abs_diff(last_logits(ctx_ref.get()), last_logits(ctx_shift.get()));
    std::printf("%s: +3 K-shift vs keys computed at the new positions: max |dlogit| = %.6g\n", name, d);
    CHECK(d <= 5e-4f, name); // float RoPE composition error only
}

} // namespace

int main() {
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    llama_model_ptr model    = make_model(2, 1.0f);
    llama_model_ptr model_1l = make_model(1, 1.0f);
    llama_model_ptr model_af = make_model(1, 1.5f); // rope.scaling.attn_factor != 1, no YaRN
    if (!model || !model_1l || !model_af) {
        std::fprintf(stderr, "FAIL: synthetic model creation failed\n");
        return 1;
    }

    run_zero_net(model.get(),    false, "zero-net, no scaling");
    run_zero_net(model.get(),    true,  "zero-net, yarn");
    run_zero_net(model_af.get(), false, "zero-net, attn_factor 1.5");
    run_nonzero(model_1l.get(),  false, "nonzero, no scaling");
    run_nonzero(model_1l.get(),  true,  "nonzero, yarn");
    run_nonzero(model_af.get(),  false, "nonzero, attn_factor 1.5");

    model.reset();
    model_1l.reset();
    model_af.reset();
    llama_backend_free();

    if (g_fail != 0) {
        std::fprintf(stderr, "test-kv-shift-magnitude: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test-kv-shift-magnitude: OK\n");
    return 0;
}
