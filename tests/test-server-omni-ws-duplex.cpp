// Drives the production llama-omni-server /backend handler (ws_handler.cpp) over a
// loopback WebSocket with a synthetic MiniCPM-o duplex model. Heavy encoders are
// replaced by the duplex encoder hook; the native TTS/Token2Wav stage queues are
// seeded directly so speech-cancellation is observable without TTS weights.
//
// Full duplex:
//   - an ordinary microphone tick keeps the speech generation and queued speech,
//     and delivers trailing PCM of the preceding speech;
//   - a listen step that only carries such trailing PCM ends with a listen delta,
//     not an extra response.done;
//   - force_listen and the first tick after it advance the generation and discard
//     queued speech; later ordinary ticks keep it again;
//   - a failed decode fences its generation and later ticks still decode.
// Turn based: every request advances the generation.

#include "httplib.h"
#include "ws_handler.h"
#include "session.h"
#include "omni.h"
#include "omni_speech_pipeline.h"
#include "token2wav/token2wav-impl.h"
#include "common.h"
#include "sampling.h"
#include "test/duplex-model-fixture.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

int g_failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, #cond); ++g_failures; } } while (0)

enum class HookAction { none, seed_speech, trailing_pcm, fail_prefill };

struct Backend {
    llama_model_ptr model;
    llama_context_ptr llm;
    common_params params;
    std::shared_ptr<omni_context> ctx;
    std::mutex ctx_mutex;
    SessionManager sessions;
    httplib::Server server;
    std::thread listener;
    int port = 0;

    std::atomic<HookAction> action{HookAction::none};
    std::atomic<uint64_t> seeded_generation{0};

    explicit Backend(bool duplex) {
        model = make_duplex_hybrid_model();
        if (!model) return;
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 1;
        llm.reset(llama_init_from_model(model.get(), cp));
        if (!llm) return;
        params.n_ctx = 4096;
        params.n_batch = 32;
        params.cpuparams.n_threads = 1;
        ctx.reset(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &params;
        ctx->model = model.get();
        ctx->ctx_llama = llm.get();
        ctx->duplex_mode = duplex;
        ctx->duplex_slot_protocol = ctx->async = true;
        ctx->media_type = 1;
        ctx->llm_n_embd = llama_model_n_embd(model.get());
        if (!duplex) ctx->llm_thread_info = new LLMThreadInfo(8);
        ctx->ctx_sampler = common_sampler_init(model.get(), params.sampling);
        // Matches session.init use_tts=false, so the handler reuses this context.
        ctx->use_tts = false;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc";
        ctx->audio_assistant_prompt = "<|im_end|>";
        omni_duplex_set_encoder_hooks(ctx.get(), nullptr,
            [this](const std::string &, int width, std::vector<float> & out) {
                return encode(width, out);
            });
        snapshot_omni_defaults(ctx.get());

        server.WebSocket("/backend", [this](const httplib::Request &, httplib::ws::WebSocket & ws) {
            handle_ws_backend(ws, sessions, params, model.get(), llm.get(), ctx, ctx_mutex);
        });
        port = server.bind_to_any_port("127.0.0.1");
        if (port > 0) {
            listener = std::thread([this] { server.listen_after_bind(); });
            server.wait_until_ready();
        }
    }

    ~Backend() {
        if (listener.joinable()) {
            server.stop();
            listener.join();
        }
        if (!ctx) return;
        forget_omni_defaults(ctx.get());
        // The seeded stage owners are test-owned; the context does not free them.
        delete ctx->tts_thread_info;
        delete ctx->t2w_thread_info;
        ctx->tts_thread_info = nullptr;
        ctx->t2w_thread_info = nullptr;
    }

    bool ready() const { return model && llm && ctx && port > 0; }

    // Runs on the duplex encoder thread after the handler started the tick.
    bool encode(int width, std::vector<float> & out) {
        out.assign(width, 0.125f);
        switch (action.exchange(HookAction::none)) {
            case HookAction::seed_speech: seed_speech(); break;
            case HookAction::trailing_pcm: {
                // PCM of the preceding speech, finishing while the next tick runs.
                const float pcm[4] = {0.25f, -0.25f, 0.125f, -0.125f};
                omni_invoke_audio_output_cb(ctx.get(), pcm, 4, 24000, false, seeded_generation.load());
                break;
            }
            case HookAction::fail_prefill:
                // Speech queued by this tick, then a unit larger than the KV
                // capacity, so the decode fails after the tick started.
                seed_speech();
                out.assign(static_cast<size_t>(width) * 5000, 0.125f);
                break;
            case HookAction::none: break;
        }
        return true;
    }

    // Models TTS/Token2Wav work still pending from the preceding speech tick.
    void seed_speech() {
        // omni_advance_audio_generation() bumps the stages under this lock.
        std::lock_guard<std::mutex> lock(ctx->speek_mtx);
        const uint64_t generation = ctx->audio_generation.load();
        if (!ctx->tts_thread_info) ctx->tts_thread_info = new TTSThreadInfo(8);
        if (!ctx->t2w_thread_info) ctx->t2w_thread_info = new T2WThreadInfo(2);
        auto & tts = ctx->tts_thread_info->stage;
        auto & t2w = ctx->t2w_thread_info->stage;
        tts = std::make_shared<OmniStageQueue<LLMOut>>(8, generation);
        t2w = std::make_unique<OmniStageQueue<T2WOut>>(2, generation);
        auto speech = std::make_unique<LLMOut>();
        speech->text = "pending speech";
        speech->audio_generation = generation;
        auto codes = std::make_unique<T2WOut>();
        codes->audio_tokens.assign(25, 17);
        codes->audio_generation = generation;
        tts->push({generation, false, std::move(speech)});
        t2w->push({generation, false, std::move(codes)});
        seeded_generation = generation;
    }

    size_t pending_speech() const {
        std::lock_guard<std::mutex> lock(ctx->speek_mtx);
        if (!ctx->tts_thread_info || !ctx->tts_thread_info->stage) return 0;
        return ctx->tts_thread_info->stage->telemetry().depth + ctx->t2w_thread_info->stage->telemetry().depth;
    }
};

struct Client {
    httplib::ws::WebSocketClient ws;
    std::string session_id;
    int seq = 0;
    std::vector<json> events;

    explicit Client(int port) : ws("ws://127.0.0.1:" + std::to_string(port) + "/backend") {
        ws.set_connection_timeout(5);
        ws.set_read_timeout(30);
    }

    bool read_event(json & ev) {
        std::string raw;
        if (ws.read(raw) != httplib::ws::ReadResult::Text) return false;
        ev = json::parse(raw, nullptr, false);
        events.push_back(ev);
        return !ev.is_discarded();
    }

    bool start(const std::string & init) {
        json ev;
        if (!ws.connect() || !ws.send(init) || !read_event(ev) || ev.value("type", "") != "session.created") {
            return false;
        }
        session_id = ev.value("session_id", "");
        return !session_id.empty();
    }

    // Sends one input.append; returns the final event of that response.
    json send(const std::string & input) {
        const std::string id = session_id + "_resp_" + std::to_string(++seq);
        if (!ws.send(R"({"type":"input.append","input":)" + input + "}")) return {};
        json ev;
        while (read_event(ev)) {
            if (ev.value("response_id", "") != id) continue;
            if (ev.value("type", "") == "response.done" ||
                (ev.value("type", "") == "response.output.delta" && ev.value("kind", "") == "listen")) {
                return ev;
            }
        }
        return {};
    }

    std::string id(int n) const { return session_id + "_resp_" + std::to_string(n); }

    int count(const std::string & type, const std::string & kind, const std::string & response_id) const {
        int n = 0;
        for (const auto & ev : events) {
            n += ev.value("type", "") == type && (kind.empty() || ev.value("kind", "") == kind) &&
                 ev.value("response_id", "") == response_id;
        }
        return n;
    }
};

bool is_listen(const json & ev) {
    return ev.value("type", "") == "response.output.delta" && ev.value("kind", "") == "listen";
}

const char * k_tick = R"({"audio":"AAAAAA=="})";
const char * k_forced_tick = R"({"audio":"AAAAAA==","force_listen":true})";

void test_full_duplex_ticks_keep_speech() {
    Backend backend(/*duplex=*/true);
    CHECK(backend.ready());
    if (!backend.ready()) return;
    auto & ctx = *backend.ctx;
    Client client(backend.port);
    // The synthetic model always chooses LISTEN; no explicit force_listen.
    const bool started = client.start(
        R"({"type":"session.init","payload":{"use_tts":false,"config":{"force_listen_count":1000}}})");
    CHECK(started);
    if (!started) return;

    // Tick 1 speaks (modelled by pending speech work left in the TTS stages).
    backend.action = HookAction::seed_speech;
    CHECK(is_listen(client.send(k_tick)));
    const uint64_t speech_generation = ctx.audio_generation.load();
    CHECK(backend.pending_speech() == 2);

    // Tick 2 is an ordinary microphone tick while that speech finishes.
    backend.action = HookAction::trailing_pcm;
    CHECK(is_listen(client.send(k_tick)));
    CHECK(ctx.audio_generation.load() == speech_generation);
    CHECK(backend.pending_speech() == 2);
    CHECK(client.count("response.output.delta", "audio", client.id(2)) == 1);

    // Tick 3: the previous listen step must not have produced a response.done.
    CHECK(is_listen(client.send(k_tick)));
    CHECK(client.count("response.done", "", client.id(2)) == 0);
    CHECK(ctx.audio_generation.load() == speech_generation);
    CHECK(backend.pending_speech() == 2);

    // Explicit force_listen (barge-in) cancels speech; its unconsumed prefill is
    // retired by the next tick, after which ordinary ticks keep speech again.
    CHECK(is_listen(client.send(k_forced_tick)));
    const uint64_t forced_generation = ctx.audio_generation.load();
    CHECK(forced_generation > speech_generation);
    CHECK(backend.pending_speech() == 0);
    CHECK(is_listen(client.send(k_tick)));
    const uint64_t resumed_generation = ctx.audio_generation.load();
    CHECK(resumed_generation > forced_generation);
    backend.action = HookAction::seed_speech;
    CHECK(is_listen(client.send(k_tick)));
    CHECK(ctx.audio_generation.load() == resumed_generation);
    CHECK(is_listen(client.send(k_tick)));
    CHECK(ctx.audio_generation.load() == resumed_generation);
    CHECK(backend.pending_speech() == 2);

    // A failed decode fences its generation and speech before reporting it.
    backend.action = HookAction::fail_prefill;
    const json failed = client.send(k_tick);
    CHECK(failed.value("type", "") == "response.done" && failed.value("reason", "") == "decode_failed");
    const uint64_t failed_generation = ctx.audio_generation.load();
    CHECK(backend.seeded_generation == resumed_generation);
    CHECK(failed_generation > backend.seeded_generation);
    CHECK(backend.pending_speech() == 0);
    CHECK(is_listen(client.send(k_tick)));
    CHECK(is_listen(client.send(k_tick)));
    CHECK(ctx.audio_generation.load() == failed_generation);

    int done = 0;
    for (const auto & ev : client.events) {
        done += ev.value("type", "") == "response.done";
    }
    CHECK(done == 1);
    client.ws.close();
}

void test_turn_based_requests_replace_speech() {
    Backend backend(/*duplex=*/false);
    CHECK(backend.ready());
    if (!backend.ready()) return;
    Client client(backend.port);
    const bool started = client.start(R"({"type":"session.init","payload":{"mode":"turn_based","use_tts":false}})");
    CHECK(started);
    if (!started) return;
    const char * turn = R"({"messages":[{"role":"user","content":"abc"}],"generation":{"max_new_tokens":1}})";
    CHECK(client.send(turn).value("type", "") == "response.done");
    const uint64_t first = backend.ctx->audio_generation.load();
    CHECK(client.send(turn).value("type", "") == "response.done");
    CHECK(backend.ctx->audio_generation.load() == first + 1);
    client.ws.close();
}

} // namespace

int main() {
    llama_backend_init();
    ggml_backend_load_all();
    test_full_duplex_ticks_keep_speech();
    test_turn_based_requests_replace_speech();
    llama_backend_free();
    if (g_failures != 0) {
        std::fprintf(stderr, "test-server-omni-ws-duplex: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-server-omni-ws-duplex: all passed\n");
    return 0;
}
