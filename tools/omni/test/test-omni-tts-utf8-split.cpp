// Regression test: the TTS workers split text at an incomplete trailing UTF-8
// sequence. A chunk ending inside a 3- or 4-byte character (routine with
// byte-level BPE: CJK, emoji) used to make findIncompleteUtf8() report more
// bytes than the chunk held, so substr() threw std::out_of_range on the TTS
// worker thread (process abort), or moved complete characters into the carry.
// A chunk whose text is only an incomplete prefix must still condition TTS with
// its token ids / hidden states. Drives the real duplex and simplex TTS worker
// threads with a tiny synthetic TTS model; each case runs in a child process so
// an abort is reported as a failure instead of killing the test.
#include "omni.h"
#include "omni-impl.h"
#include "omni_speech_pipeline.h"
#include "token2wav/token2wav.h"
#include "common.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

static llama_model_ptr make_tiny_tts_model(int vocab_size = 64, int n_embd = 64) {
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", "llama");
    gguf_set_val_u32(gguf.get(), "llama.context_length", 256);
    gguf_set_val_u32(gguf.get(), "llama.embedding_length", n_embd);
    gguf_set_val_u32(gguf.get(), "llama.block_count", 1);
    gguf_set_val_u32(gguf.get(), "llama.feed_forward_length", n_embd * 2);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count", 4);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count_kv", 4);
    gguf_set_val_f32(gguf.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    std::vector<std::string> names = {"<unk>", "<s>", "</s>"};
    std::vector<const char *> ptrs;
    std::vector<int32_t> types = {2, 3, 3};
    for (int i = 3; i < vocab_size; ++i) {
        names.push_back("t" + std::to_string(i));
        types.push_back(1);
    }
    for (const auto & s : names) ptrs.push_back(s.c_str());
    std::vector<float> scores(vocab_size, 0.0f);
    gguf_set_val_u32(gguf.get(), "llama.vocab_size", vocab_size);
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);

    ggml_backend_dev_t devs[] = {nullptr};
    auto mparams = llama_model_default_params();
    mparams.devices = devs;
    mparams.n_gpu_layers = 0;
    uint32_t rng = 777;
    return llama_model_ptr(llama_model_init_from_user(gguf.get(),
        [](ggml_tensor * t, void * d) {
            auto & r = *static_cast<uint32_t *>(d);
            std::vector<float> w(ggml_nelements(t));
            // RoPE divides by these factors: keep them 1 so the fixture stays finite.
            const bool rope_freqs = std::strstr(ggml_get_name(t), "rope_freqs") != nullptr;
            for (float & v : w) {
                r = 1664525u * r + 1013904223u;
                v = rope_freqs ? 1.0f : (int(r >> 24) - 128) * 0.002f;
            }
            ggml_backend_tensor_set(t, w.data(), 0, ggml_nbytes(t));
        }, &rng, mparams));
}

struct TtsHarness {
    static constexpr int tts_width = 64;
    static constexpr int tts_vocab = 64;
    static constexpr int audio_vocab = 32;

    llama_model_ptr model;
    llama_context_ptr lctx;
    common_params params;
    TTSThreadInfo tts{8};
    T2WThreadInfo t2w{25};
    omni_context ctx;
    ggml_backend_ptr proj_backend;
    ggml_context_ptr proj_ctx;
    ggml_backend_buffer_ptr proj_buf;
    std::vector<float> emb_text, emb_code, head_code, proj_w1, proj_b1, proj_w2, proj_b2;
    std::string out_dir;

    bool init(bool duplex) {
        llama_backend_init();
        model = make_tiny_tts_model(tts_vocab, tts_width);
        if (!model) return false;
        auto cparams = llama_context_default_params();
        cparams.n_ctx = 256;
        cparams.n_batch = cparams.n_ubatch = 16;
        cparams.n_threads = cparams.n_threads_batch = 1;
        lctx.reset(llama_init_from_model(model.get(), omni_tts_context_params(cparams)));
        if (!lctx) return false;

        params.n_ctx = 256;
        params.n_batch = 16;
        params.sampling.temp = 0.0f;

        ctx.params = &params;
        ctx.model_tts = model.get();
        ctx.ctx_tts_llama = lctx.get();
        ctx.tts_thread_info = &tts;
        ctx.t2w_thread_info = &t2w;
        ctx.duplex_mode = duplex;
        ctx.async = true;
        ctx.use_tts = true;
        ctx.tts_audio_bos_token_id = 10;
        ctx.tts_text_eos_token_id = 2;
        out_dir = (std::filesystem::temp_directory_path() /
            ("test-omni-tts-utf8-" + std::to_string(getpid()) + "-" + std::to_string(duplex ? 1 : 0))).string();
        ctx.base_output_dir = out_dir;

        emb_text.assign(tts_vocab * tts_width, 0.05f);
        emb_code.assign(audio_vocab * tts_width, 0.05f);
        head_code.assign(tts_width * audio_vocab, 0.02f);
        // Make EOS token (audio_vocab - 1) have slightly higher weight so each chunk finishes rapidly
        for (int d = 0; d < tts_width; ++d) {
            head_code[(audio_vocab - 1) * tts_width + d] = 0.5f;
        }
        proj_w1.assign(tts_width * tts_width, 0.01f);
        proj_b1.assign(tts_width, 0.0f);
        proj_w2.assign(tts_width * tts_width, 0.01f);
        proj_b2.assign(tts_width, 0.0f);

        ctx.emb_text_weight = emb_text.data();
        ctx.emb_text_vocab_size = tts_vocab;
        ctx.tts_emb_text_vocab_size = tts_vocab;
        ctx.emb_text_hidden_size = tts_width;
        ctx.emb_code_weight = emb_code.data();
        ctx.emb_code_vocab_size = audio_vocab;
        ctx.emb_code_hidden_size = tts_width;
        ctx.head_code_weight = head_code.data();
        ctx.head_code_hidden_size = tts_width;
        ctx.head_code_num_audio_tokens = audio_vocab;
        ctx.projector_semantic_linear1_weight = proj_w1.data();
        ctx.projector_semantic_linear1_bias = proj_b1.data();
        ctx.projector_semantic_linear2_weight = proj_w2.data();
        ctx.projector_semantic_linear2_bias = proj_b2.data();
        ctx.projector_semantic_input_dim = tts_width;
        ctx.projector_semantic_output_dim = tts_width;

        // Also populate ggml projector_model so simplex tts_thread_func runs full
        // tts_condition_graph conditioning on chunk 0.
        proj_backend.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        proj_ctx.reset(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
        if (!proj_backend || !proj_ctx) return false;
        ctx.projector.hparams.in_dim = tts_width;
        ctx.projector.hparams.out_dim = tts_width;
        ctx.projector.ctx_w = proj_ctx.get();
        ctx.projector.backend = proj_backend.get();
        ctx.projector.layer.linear1_weight = ggml_new_tensor_2d(proj_ctx.get(), GGML_TYPE_F32, tts_width, tts_width);
        ctx.projector.layer.linear1_bias   = ggml_new_tensor_1d(proj_ctx.get(), GGML_TYPE_F32, tts_width);
        ctx.projector.layer.linear2_weight = ggml_new_tensor_2d(proj_ctx.get(), GGML_TYPE_F32, tts_width, tts_width);
        ctx.projector.layer.linear2_bias   = ggml_new_tensor_1d(proj_ctx.get(), GGML_TYPE_F32, tts_width);
        proj_buf.reset(ggml_backend_alloc_ctx_tensors(proj_ctx.get(), proj_backend.get()));
        if (!proj_buf) return false;
        ctx.projector.buf_w = proj_buf.get();
        ggml_backend_tensor_set(ctx.projector.layer.linear1_weight, proj_w1.data(), 0, ggml_nbytes(ctx.projector.layer.linear1_weight));
        ggml_backend_tensor_set(ctx.projector.layer.linear1_bias,   proj_b1.data(), 0, ggml_nbytes(ctx.projector.layer.linear1_bias));
        ggml_backend_tensor_set(ctx.projector.layer.linear2_weight, proj_w2.data(), 0, ggml_nbytes(ctx.projector.layer.linear2_weight));
        ggml_backend_tensor_set(ctx.projector.layer.linear2_bias,   proj_b2.data(), 0, ggml_nbytes(ctx.projector.layer.linear2_bias));
        ctx.projector.initialized = true;
        return true;
    }

    void push_chunk(const std::string & text, const std::vector<llama_token> & ids,
                    bool llm_finish, bool is_eot) {
        auto out = std::make_unique<LLMOut>();
        out->audio_generation = ctx.audio_generation.load();
        out->text = text;
        out->token_ids = ids;
        out->hidden_states.assign(ids.size() * tts_width, 0.1f);
        out->n_embd = tts_width;
        out->llm_finish = llm_finish;
        out->is_end_of_turn = is_eot;
        if (tts.stage) {
            tts.stage->push({out->audio_generation, is_eot, std::move(out)});
        } else {
            std::lock_guard<std::mutex> lk(tts.mtx);
            tts.queue.push(out.release());
            tts.cv.notify_one();
        }
    }

    // Bounded wait until the TTS worker has consumed every queued chunk and is
    // blocked waiting for more (no reads of worker-owned state from this thread).
    void wait_idle() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        int idle_polls = 0;
        while (std::chrono::steady_clock::now() < deadline && idle_polls < 5) {
            bool idle;
            if (tts.stage) {
                const auto t = tts.stage->telemetry();
                idle = t.depth == 0 && t.waiting_poppers > 0;
            } else {
                std::lock_guard<std::mutex> lk(tts.mtx);
                idle = tts.queue.empty();
            }
            idle_polls = idle ? idle_polls + 1 : 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    ~TtsHarness() {
        omni_prepare_for_reuse(&ctx);
        tts_condition_graph_free(&ctx);
        ctx.projector = {};
        ctx.emb_text_weight = nullptr;
        ctx.emb_code_weight = nullptr;
        ctx.head_code_weight = nullptr;
        ctx.projector_semantic_linear1_weight = nullptr;
        ctx.projector_semantic_linear1_bias = nullptr;
        ctx.projector_semantic_linear2_weight = nullptr;
        ctx.projector_semantic_linear2_bias = nullptr;
        ctx.ctx_tts_llama = nullptr;
        ctx.model_tts = nullptr;
        ctx.tts_thread_info = nullptr;
        ctx.t2w_thread_info = nullptr;
        std::error_code ec;
        std::filesystem::remove_all(out_dir, ec);
    }
};

static int run_in_child(const char * label, bool duplex, const std::string & chunk0_text,
                        const std::string & chunk1_text, bool expect_chunk0_conditioned) {
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) return 1;
    if (pid == 0) {
        // run in a lambda so ~TtsHarness() (temp-dir cleanup) runs before _exit()
        const int rc = [&]() -> int {
            if (!duplex) setenv("OMNI_DUPLEX_DEBUG_DUMPS", "1", 1); // simplex check inspects llm_debug/chunk_1/merged_embeddings.txt
            TtsHarness h;
            if (!h.init(duplex)) return 2;
            h.ctx.set_speech_done(false);
            omni_start_speech_workers(&h.ctx);

            // Push chunk 0 (partial UTF-8 sequence) with 2 real tokens (3, 4), NOT end-of-turn
            h.push_chunk(chunk0_text, {3, 4}, false, false);
            h.wait_idle();

            // Push chunk 1 (completing the UTF-8 char) with 1 real token (5), keeping
            // llm_finish=false so simplex mode does not reset tts_n_past_accumulated before join.
            h.push_chunk(chunk1_text, {5}, false, false);
            h.wait_idle();
            // Join TTS/T2W workers cleanly before inspecting state (race-free under TSan).
            omni_prepare_for_reuse(&h.ctx);
            const int final_tts_past = h.ctx.tts_n_past_accumulated;
            const bool simplex_chunk1_written = std::filesystem::exists(
                h.out_dir + "/round_000/llm_debug/chunk_1/merged_embeddings.txt");

            // Expected:
            // - Duplex: 1 audio_bos + 2 tokens (chunk 0) + 1 token (chunk 1) => tts_n_past_accumulated >= 4.
            //   (If chunk 0 was silently dropped, only chunk 1 is conditioned => 2.)
            // - Simplex: both chunk_0 and chunk_1 conditioned (tts_thread_func resets tts_n_past_accumulated on stop).
            const bool chunk0_conditioned = duplex ? (final_tts_past >= 4) : simplex_chunk1_written;
            if (expect_chunk0_conditioned && !chunk0_conditioned) {
                std::fprintf(stderr, "[FAIL] %s: chunk 0 token_ids/hidden_states were SILENTLY DROPPED (tts_n_past_accumulated=%d, simplex_chunk1=%d)\n",
                             label, final_tts_past, (int)simplex_chunk1_written);
                std::fflush(stderr);
                return 3;
            }
            std::printf("[PASS] %s: survived without abort, chunk0+chunk1 conditioned (tts_n_past=%d, simplex_chunk1=%d)\n",
                        label, final_tts_past, (int)simplex_chunk1_written);
            std::fflush(stdout);
            return 0;
        }();
        _exit(rc);
    }

    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        std::printf("[FAIL] %s: CRASHED with signal %d (SIGABRT=%d)\n", label, WTERMSIG(status), SIGABRT);
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::printf("[FAIL] %s: exited with code %d\n", label, WEXITSTATUS(status));
        return 1;
    }
    return 0;
}

int main() {
    int fails = 0;
    // 1. 1-byte prefix of 3-byte CJK '中' (\xE4\xB8\xAD): findIncompleteUtf8("\xE4") returns 3 > size(1) -> SIGABRT!
    fails += run_in_child("duplex_3byte_prefix_1B (\\xE4)", true, "\xE4", "\xB8\xAD", true);
    // 2. 2-byte prefix of 3-byte CJK '中': findIncompleteUtf8("\xE4\xB8") returns 3 > size(2) -> SIGABRT!
    fails += run_in_child("duplex_3byte_prefix_2B (\\xE4\\xB8)", true, "\xE4\xB8", "\xAD", true);
    // 3. 2-byte prefix of 4-byte emoji '😀' (\xF0\x9F\x98\x80): findIncompleteUtf8("\xF0\x9F") returns 4 > size(2) -> SIGABRT!
    fails += run_in_child("duplex_4byte_prefix_2B (\\xF0\\x9F)", true, "\xF0\x9F", "\x98\x80", true);
    // 4. "hi\xE4" (len=3): findIncompleteUtf8 returns 3 == len -> strips ALL text -> silently drops TTS tokens!
    fails += run_in_child("duplex_3byte_prefix_after_ascii (hi\\xE4)", true, "hi\xE4", "\xB8\xAD", true);
    // 5. Simplex mode (tts_thread_func) with "\xE4\xB8": also crashes with SIGABRT!
    fails += run_in_child("simplex_3byte_prefix_2B (\\xE4\\xB8)", false, "\xE4\xB8", "\xAD", true);

    std::printf("test-omni-tts-utf8-split summary: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
