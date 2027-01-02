// The simplex TTS worker (tts_thread_func) must not write per-chunk debug artifacts
// (LLM text/token ids, hidden states and merged embeddings as .bin and "%.6f" text,
// audio token files) unless OMNI_DUPLEX_DEBUG_DUMPS=1, as the duplex worker already
// does. On Android these land on flash under <work_dir>/output for every spoken reply.
//
// The fixture has no TTS conditioning weights, so the worker skips synthesis and only
// the LLM debug block (4 files per chunk) is exercised; that is the large part.
#include "duplex-model-fixture.h"
#include "omni.h"
#include "omni-impl.h"
#include "omni_speech_pipeline.h"
#include "common.h"
#include "token2wav/token2wav-impl.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

void tts_thread_func(struct omni_context * ctx_omni, common_params * params);

static void set_test_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct reply_result {
    bool     done  = false;
    uintmax_t files = 0;
    uintmax_t bytes = 0;
    double   ms    = 0;
};

// Runs the real simplex TTS worker for one spoken reply: 16 chunks of 10 tokens
// (160 = nativeDecodeUnit maxTokens) at MiniCPM-o's LLM width 4096.
static reply_result run_reply(llama_model * model, const char * tag) {
    namespace fs = std::filesystem;
    reply_result r;
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_threads = cparams.n_threads_batch = 1;
    llama_context_ptr tts_ctx(llama_init_from_model(model, cparams));
    if (!tts_ctx) {
        return r;
    }
    const fs::path out = fs::temp_directory_path() /
        (std::string("omni-simplex-dumps-") + tag + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(out);
    fs::create_directories(out);

    common_params params;
    params.n_batch = 32;
    TTSThreadInfo tts(8);
    omni_context ctx;
    ctx.model = model;
    ctx.ctx_tts_llama = tts_ctx.get();
    ctx.params = &params;
    ctx.duplex_mode = false;
    ctx.async = true;
    ctx.use_tts = true;
    ctx.base_output_dir = out.string();
    ctx.tts_thread_info = &tts;
    ctx.set_speech_done(false);

    constexpr int n_embd = 4096, chunks = 16, step = 10;
    ctx.tts_thread_running = true;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread worker(tts_thread_func, &ctx, &params);
    for (int c = 0; c < chunks; ++c) {
        auto * o = new LLMOut();
        o->text = std::string(step, 'a');
        o->token_ids.assign(step, 4);
        o->hidden_states.assign((size_t) step * n_embd, 0.123456f);
        o->n_embd = n_embd;
        o->llm_finish = c == chunks - 1;
        {
            std::lock_guard<std::mutex> lock(tts.mtx);
            tts.queue.push(o);
        }
        tts.cv.notify_all();
    }
    for (int i = 0; i < 20000 && !ctx.speek_done.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    r.done = ctx.speek_done.load();
    ctx.tts_thread_running = false;
    tts.cv.notify_all();
    worker.join();
    ctx.tts_thread_info = nullptr;
    ctx.ctx_tts_llama = nullptr;
    ctx.model = nullptr;

    for (auto & e : fs::recursive_directory_iterator(out)) {
        if (e.is_regular_file() && e.path().string().find("llm_debug") != std::string::npos) {
            r.bytes += e.file_size();
            ++r.files;
        }
    }
    fs::remove_all(out);
    std::printf("%s: reply processed=%d in %.1f ms; llm_debug files=%ju bytes=%ju\n",
                tag, r.done, r.ms, r.files, r.bytes);
    return r;
}

int main() {
    llama_backend_init();
    auto model = make_duplex_hybrid_model();
    CHECK(model);

    set_test_env("OMNI_DUPLEX_DEBUG_DUMPS", nullptr);
    const reply_result def = run_reply(model.get(), "default");
    CHECK(def.done);
    CHECK(def.files == 0);   // no debug dumps without an explicit opt-in

    set_test_env("OMNI_DUPLEX_DEBUG_DUMPS", "1");
    const reply_result opt = run_reply(model.get(), "opt-in");
    set_test_env("OMNI_DUPLEX_DEBUG_DUMPS", nullptr);
    CHECK(opt.done);
    CHECK(opt.files > 0 && opt.bytes > 0);   // the opt-in still produces them

    std::printf("PASS\n");
    return 0;
}
