// K-shift on a quantized (Q8_0) K cache, as used by the Android dense path (Q8_0 KV at >= 8K ctx +
// DenseSession::shift_context): shifting keys by +3 must match keys computed at the new positions up to
// re-quantization noise. Covers Hadamard-rotated K (head_dim % 64 == 0) and unrotated K (head_dim % 64 != 0).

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
#include <cstdlib>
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

llama_model_ptr make_model(uint32_t n_layer, uint32_t n_embd, uint32_t n_head, uint32_t n_head_kv, uint32_t n_rot, llm_arch arch) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(arch, gguf.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(arch));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 n_layer);
    if (n_rot != 0) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, n_rot);
    }
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head_kv);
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

llama_context_ptr make_ctx(llama_model * model, ggml_type tk, ggml_type tv) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 64;
    cparams.n_batch    = 16;
    cparams.n_ubatch   = 16;
    cparams.type_k = tk;
    cparams.type_v = tv;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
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


// Shift prompt decoded at 0..7 by +3 vs. decoding it at 3..10; one layer -> K/V depend on (token, pos) only.
float shift_err(llama_model * model, ggml_type tk, ggml_type tv) {
    llama_context_ptr ctx_ref   = make_ctx(model, tk, tv);
    llama_context_ptr ctx_shift = make_ctx(model, tk, tv);
    if (!ctx_ref || !ctx_shift) {
        return INFINITY;
    }
    if (decode_seq(ctx_ref.get(), k_prompt, 3, 0) != 0 || decode_seq(ctx_shift.get(), k_prompt, 0, 0) != 0) {
        return INFINITY;
    }
    llama_memory_t mem = llama_get_memory(ctx_shift.get());
    if (!llama_memory_can_shift(mem)) {
        return INFINITY;
    }
    llama_memory_seq_add(mem, 0, 0, 8, 3);
    const std::vector<llama_token> q = { 5 };
    if (decode_seq(ctx_ref.get(), q, 11, 0) != 0 || decode_seq(ctx_shift.get(), q, 11, 0) != 0) {
        return INFINITY;
    }
    return max_abs_diff(last_logits(ctx_ref.get()), last_logits(ctx_shift.get()));
}

// quantization noise floor: same prompt at 3..10, F16 KV vs quantized KV, no shift
float quant_floor(llama_model * model, ggml_type tk, ggml_type tv) {
    llama_context_ptr a = make_ctx(model, GGML_TYPE_F16, GGML_TYPE_F16);
    llama_context_ptr b = make_ctx(model, tk, tv);
    if (!a || !b) return INFINITY;
    std::vector<llama_token> p = k_prompt; p.push_back(5);
    if (decode_seq(a.get(), p, 3, 0) != 0 || decode_seq(b.get(), p, 3, 0) != 0) return INFINITY;
    return max_abs_diff(last_logits(a.get()), last_logits(b.get()));
}

void run_case(const char * name, uint32_t n_embd, uint32_t n_head, uint32_t n_head_kv, uint32_t n_rot, llm_arch arch,
              ggml_type tk, ggml_type tv) {
    llama_model_ptr model = make_model(1, n_embd, n_head, n_head_kv, n_rot, arch);
    if (!model) {
        CHECK(false, name);
        return;
    }
    const float floor_q = quant_floor(model.get(), tk, tv);
    const float e_f16   = shift_err(model.get(), GGML_TYPE_F16, GGML_TYPE_F16);
    const float e_q     = shift_err(model.get(), tk, tv);
    std::printf("%-44s quant-vs-f16 floor=%.4g  f16 shift err=%.4g  %s/%s shift err=%.4g\n",
                name, floor_q, e_f16, ggml_type_name(tk), ggml_type_name(tv), e_q);
    // a quantized K-shift may only add re-quantization noise on the order of the quantization floor
    CHECK(std::isfinite(e_q) && e_q <= std::max(4.0f*floor_q, 4.0f*e_f16) + 1e-3f, name);
}

} // namespace

int main(int argc, char ** argv) {
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    const int only = argc > 1 ? std::atoi(argv[1]) : -1;
    int idx = 0;
    auto run = [&](auto && ... a) { if (only < 0 || only == idx) run_case(a...); ++idx; };

    run("llama hd128 full rope q8_0/q8_0 (rot on)",   256, 2, 1, 0,  LLM_ARCH_LLAMA, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    run("llama hd64 full rope q8_0/q8_0 (rot on)",    256, 4, 2, 0,  LLM_ARCH_LLAMA, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    // head_dim 96 (e.g. Phi-3-mini) -> attn_rot_k = 0 -> K-shift graph gets rot == nullptr
    run("llama hd96 full rope q8_0/q8_0 (rot off)",   192, 2, 1, 0,  LLM_ARCH_LLAMA, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    run("llama hd96 full rope q8_0/f16 (rot off)",    192, 2, 1, 0,  LLM_ARCH_LLAMA, GGML_TYPE_Q8_0, GGML_TYPE_F16);

    llama_backend_free();
    if (g_fail != 0) {
        std::fprintf(stderr, "test-kv-shift-quant: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test-kv-shift-quant: OK\n");
    return 0;
}
