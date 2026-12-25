// Omni streaming HTTP server — standalone omni API endpoints
// Based on the old server.cpp omni handlers, adapted for the new llama.cpp APIs

#include "omni.h"
#include "llama.h"
#include "common.h"
#include "log.h"
#include "arg.h"
#include "server-listener.h"
#include "sampling.h"
#include "session.h"
#include "omni_ws_sync.h"
#include "ws_handler.h"

#include <memory>
#include <mutex>
#include <thread>
#include <queue>
#include <condition_variable>
#include <fstream>
#include <string>

#include "httplib.h"
#include <nlohmann/json.hpp>

using json = nlohmann::json;

static json format_error_response(const std::string & message, const std::string & type = "invalid_request_error") {
    return json{{"error", {{"message", message}, {"type", type}}}};
}

template<typename T>
static T json_value(const json & body, const std::string & key, const T & default_value) {
    if (body.contains(key)) {
        try {
            return body.at(key).get<T>();
        } catch (...) {
            return default_value;
        }
    }
    return default_value;
}

static void res_ok(httplib::Response & res, const json & data) {
    res.set_content(data.dump(), "application/json");
}

static void res_error(httplib::Response & res, const json & err) {
    res.status = json_value(err, "code", 500);
    res.set_content(err.dump(), "application/json");
}

static bool server_sent_event(httplib::DataSink & sink, const json & ev) {
    std::string str = "data: " + ev.dump() + "\n\n";
    return sink.write(str.data(), str.size());
}

static std::string parent_dir(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? "." : path.substr(0, pos);
}

static bool ensure_omni_model_paths_from_llm(common_params & params) {
    if (params.model.path.empty()) {
        return false;
    }
    const std::string root = parent_dir(params.model.path);
    if (root.empty()) {
        return false;
    }
    if (params.vpm_model.empty()) {
        params.vpm_model = root + "/vision/MiniCPM-o-4_5-vision-F16.gguf";
    }
    if (params.apm_model.empty()) {
        params.apm_model = root + "/audio/MiniCPM-o-4_5-audio-F16.gguf";
    }
    if (params.tts_model.empty()) {
        params.tts_model = root + "/tts/MiniCPM-o-4_5-tts-F16.gguf";
    }
    if (params.tts_bin_dir.empty()) {
        params.tts_bin_dir = root + "/tts";
    }
    return true;
}

struct omni_server_state {
    std::shared_ptr<omni_context> octx; // WS backend uses this as shared_octx
    std::mutex octx_mutex;              // protects omni_context lifecycle + prefill/decode/reuse
    SessionManager session_mgr;         // WS backend session management
};

int main(int argc, char ** argv) {
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    // omni HTTP server is single-session (1:1 duplex), so 1 sequence is enough.
    // common_params defaults n_parallel to -1 ("auto"); each example resolves it
    // itself (see tools/server/server.cpp). Without this, n_seq_max overflows
    // uint32 and trips LLAMA_MAX_SEQ(256) inside llama_context.
    if (params.n_parallel < 0) {
        params.n_parallel = 1;
    }

    auto svr_ptr = create_http_server(params);
    if (!svr_ptr) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("Omni HTTP server starting...\n");

    // auto-detect omni model paths
    if (!params.vpm_model.empty() || !params.apm_model.empty() || !params.tts_model.empty()) {
        LOG_INF("Using explicit omni model paths from args\n");
    }

    auto & svr = *svr_ptr;

    omni_server_state state;

    // GET /health
    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        json health = {{"status", "ok"}, {"engine", "comni"}};
        res.set_header("X-Engine", "comni");
        res_ok(res, health);
    });

    svr.Get("/v1/health", [&](const httplib::Request &, httplib::Response & res) {
        json health = {{"status", "ok"}, {"engine", "comni"}};
        res.set_header("X-Engine", "comni");
        res_ok(res, health);
    });

    // POST /v1/stream/omni_init
    svr.Post("/v1/stream/omni_init", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);

        if (!data.contains("msg_type") && !data.contains("media_type")) {
            res_error(res, format_error_response("\"msg_type\" or \"media_type\" must be provided"));
            return;
        }

        int media_type = data.value("msg_type", data.value("media_type", 2));
        bool use_tts   = data.value("use_tts", true);
        bool duplex_mode = data.value("duplex_mode", false);
        int tts_gpu_layers = data.value("tts_gpu_layers", 100);
        std::string token2wav_device = data.value("token2wav_device", "gpu:0");
        std::string output_dir = data.value("output_dir", "./tools/omni/output");
        std::string voice_audio = data.value("voice_audio", "");

        // validate key files
        auto check_file = [&](const std::string & role, const std::string & path) -> bool {
            if (path.empty()) return true;
            std::ifstream f(path);
            if (!f.good()) {
                res_error(res, format_error_response(
                    "omni_init missing required model file (" + role + "): " + path));
                return false;
            }
            return true;
        };

        // Keep legacy HTTP aligned with /backend: the LLM path (-m) anchors the
        // fixed MiniCPM-o sub-model layout; request model_dir is ignored.
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);

            if (state.session_mgr.has_live_session()) {
                json conflict = format_error_response(
                    "cannot reinitialize omni context while a WS session is active or initializing",
                    "conflict_error");
                conflict["code"] = 409;
                res_error(res, conflict);
                return;
            }

            if (!ensure_omni_model_paths_from_llm(params)) {
                res_error(res, format_error_response("LLM model path (-m) is required to derive omni model paths"));
                return;
            }

            if (!check_file("LLM",    params.model.path) ||
                !check_file("vision", params.vpm_model)  ||
                !check_file("audio",  params.apm_model)  ||
                (use_tts && !check_file("tts", params.tts_model))) {
                return;
            }

            if (state.octx) {
                omni_clear_audio_output_cb(state.octx.get());
                state.octx.reset();
            }

            omni_context * raw_octx = omni_init(&params, media_type, use_tts, params.tts_bin_dir, tts_gpu_layers,
                                                token2wav_device, duplex_mode,
                                                /*existing_model=*/nullptr, /*existing_ctx=*/nullptr, output_dir);
            if (!raw_octx) {
                res_error(res, format_error_response("omni_init failed"));
                return;
            }

            auto octx = wrap_omni_context(raw_octx);

            // voice clone / assistant prompt
            if (data.contains("voice_clone_prompt") && data["voice_clone_prompt"].is_string()) {
                octx->omni_voice_clone_prompt = data["voice_clone_prompt"].get<std::string>();
            }
            if (data.contains("assistant_prompt") && data["assistant_prompt"].is_string()) {
                octx->omni_assistant_prompt = data["assistant_prompt"].get<std::string>();
            }

            state.octx = std::move(octx);
        }

        res_ok(res, {{"success", true}});
    });

    // POST /v1/stream/prefill
    svr.Post("/v1/stream/prefill", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);

        if (!data.contains("audio_path_prefix") || !data.at("audio_path_prefix").is_string()) {
            res_error(res, format_error_response("\"audio_path_prefix\" must be provided as string"));
            return;
        }
        if (!data.contains("cnt") || !data.at("cnt").is_number_integer()) {
            res_error(res, format_error_response("\"cnt\" must be provided as integer"));
            return;
        }

        std::string audio_path = data.at("audio_path_prefix");
        std::string img_path   = data.value("img_path_prefix", "");
        std::string text       = data.value("text", "");
        int cnt                = data.at("cnt");
        int max_slice_nums     = data.value("max_slice_nums", -1);

        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (!state.octx) {
                res_error(res, format_error_response("omni context not initialized. call /v1/stream/omni_init first"));
                return;
            }
            ok = stream_prefill(state.octx.get(), audio_path, img_path, cnt, max_slice_nums, text);
        }

        if (!ok) {
            res_error(res, format_error_response("stream_prefill failed"));
            return;
        }

        res_ok(res, {{"success", true}, {"audio_path_prefix", audio_path}, {"cnt", cnt}});
    });

    // POST /v1/stream/decode (SSE)
    svr.Post("/v1/stream/decode", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);

        std::string debug_dir = data.value("debug_dir", "./");
        bool stream = data.value("stream", true);
        int round_idx = data.value("round_idx", -1);
        const bool has_length_penalty = data.contains("length_penalty") && data.at("length_penalty").is_number();
        const float lp = has_length_penalty ? data.at("length_penalty").get<float>() : 1.0f;

        if (!stream) {
            bool ok = false;
            {
                std::lock_guard<std::mutex> lock(state.octx_mutex);
                if (!state.octx) {
                    res_error(res, format_error_response("omni context not initialized. call /v1/stream/omni_init first"));
                    return;
                }
                if (has_length_penalty) {
                    state.octx->length_penalty = lp;
                }
                ok = stream_decode(state.octx.get(), debug_dir, round_idx);
            }
            if (!ok) {
                res_error(res, format_error_response("stream_decode failed"));
                return;
            }
            res_ok(res, {{"success", true}});
            return;
        }

        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (!state.octx) {
                res_error(res, format_error_response("omni context not initialized. call /v1/stream/omni_init first"));
                return;
            }
            if (has_length_penalty) {
                state.octx->length_penalty = lp;
            }
        }

        // SSE streaming: serialize the entire decode/read lifecycle under
        // octx_mutex and hold a shared_ptr snapshot so concurrent /omni_init
        // or WS sessions cannot free or mutate octx mid-stream.
        res.set_chunked_content_provider("text/event-stream",
            [&state, debug_dir, round_idx](size_t, httplib::DataSink & sink) -> bool {
                std::lock_guard<std::mutex> op_lock(state.octx_mutex);
                auto octx = state.octx;
                if (!octx) {
                    return false;
                }

                octx->break_event.store(false);
                {
                    std::lock_guard<std::mutex> lock(octx->text_mtx);
                    octx->text_queue.clear();
                    octx->text_done_flag = false;
                    octx->text_streaming = true;
                }

                std::thread worker([octx](std::string dd, int ri) {
                    OmniTextDoneGuard done_guard(octx->text_mtx, octx->text_cv, octx->text_done_flag);
                    try {
                        (void) stream_decode(octx.get(), dd, ri);
                    } catch (const std::exception & e) {
                        LOG_ERR("SSE stream_decode threw: %s\n", e.what());
                    } catch (...) {
                        LOG_ERR("SSE stream_decode threw unknown exception\n");
                    }
                }, debug_dir, round_idx);

                struct WorkerJoiner {
                    std::thread & t;
                    std::shared_ptr<omni_context> ctx_ref;
                    ~WorkerJoiner() {
                        if (t.joinable()) {
                            ctx_ref->break_event.store(true);
                            t.join();
                        }
                    }
                } joiner{worker, octx};

                // poll text queue (also checks sink.is_writable() on idle timeouts)
                const bool stream_ok = pump_omni_text_stream(
                    octx->text_mtx,
                    octx->text_cv,
                    octx->text_queue,
                    octx->text_done_flag,
                    octx->break_event,
                    [&](const std::string & frag) -> bool {
                        json ev;
                        if (frag == "__IS_LISTEN__") {
                            ev = {{"content", ""}, {"stop", false}, {"is_listen", true}, {"end_of_turn", true}};
                        } else if (frag == "__END_OF_TURN__") {
                            ev = {{"content", ""}, {"stop", true}, {"is_listen", false}, {"end_of_turn", true}};
                        } else {
                            ev = {{"content", frag}, {"stop", false}, {"is_listen", false}, {"end_of_turn", false}};
                        }
                        return server_sent_event(sink, ev);
                    },
                    [&]() -> bool { return sink.is_writable(); });

                if (!stream_ok) {
                    if (worker.joinable()) worker.join();
                    return false;
                }

                if (worker.joinable()) worker.join();

                // send done
                static const std::string ev_done = "data: [DONE]\n\n";
                if (!sink.write(ev_done.data(), ev_done.size())) {
                    return false;
                }
                // A chunked provider is called again until it finishes the response.
                sink.done();
                return true;
            });
    });

    // POST /v1/stream/update_session_config
    svr.Post("/v1/stream/update_session_config", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);
        int media_type = data.value("media_type", -1);

        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (!state.octx) {
                res_error(res, format_error_response("omni context not initialized"));
                return;
            }
            if (media_type > 0) {
                state.octx->media_type = media_type;
            }
        }

        res_ok(res, {{"success", true}});
    });

    //
    // Backend Protocol (WebSocket + HTTP unary)
    //
    svr.WebSocket("/backend", [&](const httplib::Request &, httplib::ws::WebSocket & ws) {
        handle_ws_backend(ws, state.session_mgr, params,
                          /*model*/nullptr, /*ctx*/nullptr,
                          state.octx, state.octx_mutex);
    });

    svr.Post("/sessions/:session_id/close", [&](const httplib::Request & req, httplib::Response & res) {
        std::string session_id = req.path_params.at("session_id");
        LOG_INF("Close session requested: %s\n", session_id.c_str());

        auto closing_octx = state.session_mgr.get_active_octx(session_id);
        if (!closing_octx) {
            res_error(res, format_error_response("session not found", "not_found"));
            res.status = 404;
            return;
        }

        // Signal cancellation BEFORE acquiring octx_mutex so an in-flight
        // decode_thread holding octx_mutex exits stream_decode promptly.
        closing_octx->break_event.store(true);
        {
            std::lock_guard<std::mutex> lk(closing_octx->text_mtx);
            closing_octx->text_queue.clear();
            closing_octx->text_done_flag = true;
        }
        closing_octx->text_cv.notify_all();

        state.session_mgr.request_transport_close(session_id);

        // close is a completion primitive: wait for any in-flight decode_thread
        // holding octx_mutex to finish, then stop inference threads and recycle
        // the shared omni_context before returning.
        {
            std::lock_guard<std::mutex> octx_lock(state.octx_mutex);
            if (state.session_mgr.has_session(session_id)) {
                omni_prepare_for_reuse(closing_octx.get());
                state.session_mgr.close(session_id);
            }
        }

        json resp;
        resp["ok"] = true;
        resp["session_id"] = session_id;
        resp["closed"] = true;
        res_ok(res, resp);
    });

    // start server
    const bool listen_ok = svr.listen(params.hostname, params.port);
    if (!listen_ok) {
        LOG_ERR("Failed to listen on %s:%d\n", params.hostname.c_str(), params.port);
    }

    // cleanup
    state.session_mgr.shutdown();
    {
        std::lock_guard<std::mutex> lock(state.octx_mutex);
        if (state.octx) {
            omni_clear_audio_output_cb(state.octx.get());
            state.octx.reset();
        }
    }
    llama_backend_free();

    return listen_ok ? 0 : 1;
}
