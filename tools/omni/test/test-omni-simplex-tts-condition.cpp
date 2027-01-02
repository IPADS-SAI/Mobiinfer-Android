// The simplex sampler must consume the caller's existing TTS KV. In particular,
// an early audio EOS does not mean that prior text conditioning can be discarded,
// and phase 2 must retain its freshly injected text EOS / audio BOS pair.
// This fixture drives the real worker with finite synthetic weights. It checks
// KV positions, actual audio codes handed to Token2Wav, and redundant evaluations;
// no downloaded model, audio device, server or test-only production hook is used.
#include "omni.h"
#include "omni_speech_pipeline.h"
#include "token2wav/token2wav-impl.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <vector>

// Exercise the production worker, including conditioning, sampling and T2W enqueue.
void tts_thread_func(omni_context *, common_params *);

static constexpr int width = 768;
static constexpr int vocab = 64;
static constexpr int audio_bos = 10;

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

static llama_model_ptr make_model(bool attend_to_eos = false) {
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", "llama");
    gguf_set_val_u32(gguf.get(), "llama.vocab_size", vocab);
    gguf_set_val_u32(gguf.get(), "llama.context_length", 2048);
    gguf_set_val_u32(gguf.get(), "llama.embedding_length", width);
    gguf_set_val_u32(gguf.get(), "llama.block_count", 1);
    gguf_set_val_u32(gguf.get(), "llama.feed_forward_length", 32);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count", 4);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count_kv", 4);
    gguf_set_val_f32(gguf.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    std::vector<std::string> storage = {"<unk>", "<s>", "</s>"};
    for (int i = 3; i < vocab; ++i) storage.push_back("token_" + std::to_string(i));
    std::vector<const char *> tokens;
    for (const auto & token : storage) tokens.push_back(token.c_str());
    std::vector<float> scores(vocab, 0.0f);
    std::vector<int32_t> types(vocab, 1);
    types[0] = 2;
    types[1] = types[2] = 3;
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);
    ggml_backend_dev_t devices[] = {nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 0;
    // Identity residual path, optionally with uniform attention to the text EOS.
    // Norms, RoPE factors and optional scales must remain finite and nonzero.
    return llama_model_ptr(llama_model_init_from_user(gguf.get(),
        [](ggml_tensor * tensor, void * opaque) {
            const float value = std::strstr(tensor->name, "norm") ||
                std::strstr(tensor->name, "scale") || std::strstr(tensor->name, "rope_freqs") ? 1.0f : 0.0f;
            std::vector<float> data(ggml_nelements(tensor), value);
            if (*static_cast<bool *>(opaque) &&
                (std::strcmp(tensor->name, "blk.0.attn_v.weight") == 0 ||
                 std::strcmp(tensor->name, "blk.0.attn_output.weight") == 0)) {
                // Zero Q/K gives uniform attention; retain only channel 1 of V.
                data[width + 1] = 1.0f;
            }
            ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
        }, &attend_to_eos, params));
}

static bool run_case(llama_model * model, const char * name, const std::vector<int> & chunks,
                     bool empty_final, bool early_eos, bool speaks_at_eos = false) {
    auto cp = omni_tts_context_params(llama_context_default_params());
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.no_perf = false;
    llama_context_ptr llm(llama_init_from_model(model, cp));
    require(bool(llm), "TTS context init");
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_context_ptr weights(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    require(bool(backend) && bool(weights), "projector init");

    common_params params;
    params.n_ctx = 2048;
    params.n_batch = 32;
    params.sampling.temp = 0.8f;
    params.sampling.seed = 123;
    TTSThreadInfo tts(8);
    T2WThreadInfo t2w(25);
    omni_context ctx;
    ctx.params = &params;
    ctx.model_tts = model;
    ctx.ctx_tts_llama = llm.get();
    ctx.tts_thread_info = &tts;
    ctx.t2w_thread_info = &t2w;
    ctx.async = true;
    ctx.use_tts = true;
    ctx.duplex_mode = false;
    ctx.tts_audio_bos_token_id = audio_bos;
    ctx.tts_text_eos_token_id = 2;
    ctx.base_output_dir = (std::filesystem::temp_directory_path() /
        (std::string("omni-simplex-condition-") + name + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    struct directory_cleanup {
        std::string path;
        ~directory_cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } cleanup{ctx.base_output_dir};

    auto & p = ctx.projector;
    p.backend = backend.get();
    p.ctx_w = weights.get();
    p.hparams.in_dim = 4;
    p.hparams.out_dim = width;
    p.layer.linear1_weight = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 4, width);
    p.layer.linear1_bias = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    p.layer.linear2_weight = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, width);
    p.layer.linear2_bias = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()));
    require(bool(buffer), "projector buffer");
    ggml_backend_buffer_clear(buffer.get(), 0);
    p.buf_w = buffer.get();
    p.initialized = true;

    std::vector<float> text(vocab * width, 0.1f);
    std::fill(text.begin() + audio_bos * width, text.begin() + (audio_bos + 1) * width,
              early_eos ? 0.1f : -0.1f);
    std::vector<float> code(2 * width, 0.1f);
    std::vector<float> head(2 * width, 1.0f);
    std::fill(head.begin(), head.begin() + width, -1.0f);
    if (speaks_at_eos) {
        std::fill(text.begin(), text.end(), 0.0f);
        for (int i = 0; i < vocab; ++i) text[i * width] = 0.1f;
        text[ctx.tts_text_eos_token_id * width] = 0.0f;
        text[ctx.tts_text_eos_token_id * width + 1] = 0.1f;
        std::fill(code.begin(), code.end(), 0.0f);
        code[1] = -0.1f; // cancel EOS conditioning after emitting one audio code
        code[width] = 0.1f;
        std::fill(head.begin(), head.end(), 0.0f);
        head[1] = 1.0f;
        head[width] = 1.0f;
    }
    ctx.emb_text_weight = text.data();
    ctx.emb_text_vocab_size = ctx.tts_emb_text_vocab_size = vocab;
    ctx.emb_text_hidden_size = width;
    ctx.emb_code_weight = code.data();
    ctx.emb_code_vocab_size = ctx.head_code_num_audio_tokens = 2;
    ctx.emb_code_hidden_size = ctx.head_code_hidden_size = width;
    ctx.head_code_weight = head.data();

    for (size_t i = 0; i < chunks.size(); ++i) {
        auto * out = new LLMOut;
        out->audio_generation = ctx.audio_generation.load();
        out->text = std::string(chunks[i], 'a');
        out->token_ids.assign(chunks[i], 3);
        out->hidden_states.assign(chunks[i] * 4, 0.1f);
        out->n_embd = 4;
        out->llm_finish = !empty_final && i + 1 == chunks.size();
        tts.queue.push(out);
    }
    if (empty_final) {
        auto * out = new LLMOut;
        out->audio_generation = ctx.audio_generation.load();
        out->llm_finish = true;
        tts.queue.push(out);
    }
    ctx.tts_thread_running = true;
    ctx.set_speech_done(false);
    std::thread worker([&] { tts_thread_func(&ctx, &params); });
    bool finished = false;
    std::vector<int32_t> audio;
    {
        std::unique_lock<std::mutex> lock(t2w.mtx);
        finished = t2w.cv.wait_for(lock, std::chrono::seconds(20), [&] {
            while (!t2w.queue.empty()) {
                std::unique_ptr<T2WOut> out(t2w.queue.front());
                t2w.queue.pop();
                audio.insert(audio.end(), out->audio_tokens.begin(), out->audio_tokens.end());
                if (out->is_final) return true;
            }
            return false;
        });
    }
    {
        std::lock_guard<std::mutex> lock(tts.mtx);
        ctx.tts_thread_running = false;
    }
    tts.cv.notify_all();
    worker.join();
    const int kv = llama_memory_seq_pos_max(llama_get_memory(llm.get()), 0) + 1;
    llama_synchronize(llm.get());
    const auto perf = llama_perf_context(llm.get());
    int conditioning = 0;
    for (int n : chunks) conditioning += n + 1; // each chunk has one audio BOS
    const int expected_audio = speaks_at_eos ? 1 : early_eos ? 0 : int(chunks.size()) + int(!empty_final);
    const int expected_kv = conditioning + (empty_final ? 0 : 3) + expected_audio;
    const float * hidden = llama_get_embeddings_ith(llm.get(), -1);
    bool finite = hidden != nullptr;
    for (int i = 0; hidden && i < width; ++i) finite &= std::isfinite(hidden[i]);
    // The two phase-2 inputs are queued together before sampling synchronizes.
    const int expected_prompt_evals = conditioning + (empty_final ? 0 : 2);
    const bool ok = finite && finished && kv == expected_kv && perf.n_p_eval == expected_prompt_evals &&
        audio == std::vector<int32_t>(expected_audio, 0);
    std::printf("RESULT %s finished=%d kv=%d expected_kv=%d prompt_evals=%d expected_prompt_evals=%d "
                "audio_tokens=%zu expected_audio_tokens=%d %s\n", name, finished, kv, expected_kv,
                perf.n_p_eval, expected_prompt_evals, audio.size(), expected_audio, ok ? "PASS" : "FAIL");
    tts_condition_graph_free(&ctx);
    return ok;
}

int main() {
    llama_backend_init();
    auto model = make_model();
    require(bool(model), "model init");
    bool ok = true;
    ok &= run_case(model.get(), "final-early-eos", {7}, false, true);
    ok &= run_case(model.get(), "two-chunks-early-eos", {10, 10}, true, true);
    ok &= run_case(model.get(), "nonempty-final-after-early-eos", {10, 7}, false, true);
    ok &= run_case(model.get(), "ordinary-audio", {10, 7}, false, false);
    auto tail_model = make_model(true);
    require(bool(tail_model), "tail model init");
    ok &= run_case(tail_model.get(), "phase2-tail-audio", {7}, false, true, true);
    return ok ? 0 : 1;
}
