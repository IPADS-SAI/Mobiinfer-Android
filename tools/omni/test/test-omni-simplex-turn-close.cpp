// A simplex reply that the model ends with <|im_end|> already has that token in KV.
// Closing the turn must then add only "\n<|im_start|>user\n", exactly as the chat
// template renders the history; other endings still need the explicit <|im_end|>.
// The fixture drives the real stream_decode with finite synthetic weights and compares
// its KV with a fresh context fed the template token sequence (position count and the
// next-token logits, which depend on every token through the varied weights).
#include "omni.h"
#include "token2wav/token2wav-impl.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "common.h"
#include "sampling.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

enum : llama_token { tok_eos = 2, tok_im_end = 4, tok_im_start = 5, tok_a = 6 };

static llama_model_ptr make_model() {
    gguf_context_ptr gguf(gguf_init_empty());
    std::vector<std::string> storage = {
        "<unk>", "<s>", "</s>", "b", "<|im_end|>", "<|im_start|>", "a", "user", "assistant",
        "<think>", "</think>", "<|endoftext|>",
    };
    const size_t first_byte = storage.size();
    for (int b = 0; b < 256; ++b) {
        char piece[8];
        std::snprintf(piece, sizeof(piece), "<0x%02X>", b);
        storage.push_back(piece);
    }
    const int vocab = static_cast<int>(storage.size());
    gguf_set_val_str(gguf.get(), "general.architecture", "llama");
    gguf_set_val_u32(gguf.get(), "llama.vocab_size", vocab);
    gguf_set_val_u32(gguf.get(), "llama.context_length", 512);
    gguf_set_val_u32(gguf.get(), "llama.embedding_length", 32);
    gguf_set_val_u32(gguf.get(), "llama.block_count", 1);
    gguf_set_val_u32(gguf.get(), "llama.feed_forward_length", 64);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count", 1);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count_kv", 1);
    gguf_set_val_f32(gguf.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_bool(gguf.get(), "tokenizer.ggml.add_space_prefix", false);
    std::vector<const char *> tokens;
    for (const auto & token : storage) tokens.push_back(token.c_str());
    const std::vector<float> scores(vocab, 0.0f);
    std::vector<int32_t> types(vocab, 1);
    types[0] = 2;
    types[1] = types[2] = types[4] = types[5] = types[9] = types[10] = types[11] = 3;
    for (size_t i = first_byte; i < storage.size(); ++i) types[i] = 6;
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", tok_eos);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);

    ggml_backend_dev_t devices[] = {nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(gguf.get(),
        [](ggml_tensor * tensor, void *) {
            // Varied finite weights make the logits depend on every token and position.
            std::vector<float> values(ggml_nelements(tensor));
            const bool norm = std::string(tensor->name).find("norm") != std::string::npos;
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = norm ? 1.0f : 0.2f * std::sin(0.7f * float(i) + float(values.size() % 13));
            }
            ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
        }, nullptr, params));
}

static llama_context_ptr make_context(llama_model * model) {
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = cparams.n_ubatch = 64;
    cparams.n_threads = cparams.n_threads_batch = 1;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

// Runs one simplex text turn whose first sampled token is `ending` and returns
// whether the KV cache equals the template rendering of that history. With
// ending < 0 the reply is "a" repeated until the n_predict cap stops it unclosed.
static bool run_case(llama_model * model, llama_token ending, const std::string & close) {
    const bool capped = ending < 0;
    const llama_tokens prefix{1, tok_im_start, 7, tok_a};  // <s><|im_start|>user a
    auto target = make_context(model);
    require(target != nullptr, "context");
    require(llama_decode(target.get(), llama_batch_get_one(const_cast<llama_token *>(prefix.data()),
                                                             prefix.size())) == 0, "prefix decode");

    common_params params;
    params.n_ctx = 4096;
    params.n_batch = 64;
    params.n_predict = capped ? 3 : 8;
    params.sampling.temp = 0;
    params.sampling.logit_bias = {{capped ? tok_a : ending, 100.0f}};
    common_sampler_ptr sampler(common_sampler_init(model, params.sampling));
    require(sampler != nullptr, "sampler");

    omni_context ctx;
    ctx.owns_model = false;
    ctx.model = model;
    ctx.ctx_llama = target.get();
    ctx.ctx_sampler = sampler.get();
    ctx.params = &params;
    ctx.duplex_mode = false;
    ctx.async = false;
    ctx.use_tts = false;
    ctx.special_token_eos = tok_eos;
    ctx.n_past = static_cast<int>(prefix.size());
    ctx.system_prompt_initialized = true;
    require(stream_decode(&ctx, "", 0, /*generate_audio=*/false), "stream_decode");
    const int actual_n_past = ctx.n_past;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * actual_logits = llama_get_logits_ith(target.get(), -1);
    require(actual_logits != nullptr, "actual logits");
    const std::vector<float> actual(actual_logits, actual_logits + n_vocab);
    // Keep the context alive until the sampler and context are released in order.
    ctx.ctx_llama = nullptr;
    ctx.ctx_sampler = nullptr;
    ctx.model = nullptr;
    ctx.params = nullptr;

    // Template history: <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{reply}{close}
    llama_tokens expected = prefix;
    const auto append = [&](const std::string & text) {
        const auto t = common_tokenize(target.get(), text, false, true);
        expected.insert(expected.end(), t.begin(), t.end());
    };
    append("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    int reply = 1;
    if (capped) {
        // The cap decides the reply length; the logits below still check every token.
        const int fixed = static_cast<int>(expected.size() + common_tokenize(target.get(), close, false, true).size());
        reply = actual_n_past - fixed;
        require(reply >= 1 && reply <= params.n_predict, "capped reply length");
    }
    expected.insert(expected.end(), reply, capped ? tok_a : ending);
    append(close);

    auto fresh = make_context(model);
    require(fresh != nullptr, "fresh context");
    require(llama_decode(fresh.get(), llama_batch_get_one(expected.data(), expected.size())) == 0, "fresh decode");
    const float * want = llama_get_logits_ith(fresh.get(), -1);
    float max_diff = 0.0f;
    for (int i = 0; i < n_vocab; ++i) max_diff = std::fmax(max_diff, std::fabs(actual[i] - want[i]));

    const bool ok = actual_n_past == static_cast<int>(expected.size()) && max_diff < 1e-5f;
    std::printf("%s ending=%d n_past=%d expected=%zu max_logit_diff=%g\n", ok ? "PASS" : "FAIL",
                ending, actual_n_past, expected.size(), max_diff);
    return ok;
}

int main() {
    llama_backend_init();
    int failed = 0;
    try {
        auto model = make_model();
        require(model != nullptr, "model");
        // A model-ended reply closes with its own <|im_end|>.
        failed += !run_case(model.get(), tok_im_end, "\n<|im_start|>user\n");
        // Other end tokens do not close the ChatML turn, so it is still closed explicitly.
        failed += !run_case(model.get(), tok_eos, "<|im_end|>\n<|im_start|>user\n");
        // A reply stopped by the length cap is still open.
        failed += !run_case(model.get(), -1, "<|im_end|>\n<|im_start|>user\n");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        failed++;
    }
    llama_backend_free();
    std::printf("RESULT %s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
