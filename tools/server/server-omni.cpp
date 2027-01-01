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

#include <cmath>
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

static bool parse_request_json_or_400(const httplib::Request & req, httplib::Response & res, json & out) {
    try {
        out = json::parse(req.body);
        if (!out.is_object()) {
            json err = format_error_response("JSON body must be an object", "invalid_request_error");
            err["code"] = 400;
            res_error(res, err);
            return false;
        }
        return true;
    } catch (const json::parse_error & e) {
        json err = format_error_response(std::string("Invalid JSON body: ") + e.what(), "invalid_request_error");
        err["code"] = 400;
        res_error(res, err);
        return false;
    }
}

static bool server_sent_event(httplib::DataSink & sink, const json & ev) {
    std::string str = "data: " + ev.dump() + "\n\n";
    return sink.write(str.data(), str.size());
}

struct HttpDuplexOptions {
    std::string ls_decision_mode = "auto";  // "auto" | "binary" | "logit_bias"
    float       ls_speak_threshold = 0.3f;
    int         duplex_slot_protocol = -1;  // -1: auto, 0: off, 1: on
    bool        has_ls_decision_mode = false;
    bool        has_ls_speak_threshold = false;
    bool        has_duplex_slot_protocol = false;
};

static bool parse_http_duplex_object(const json & obj, HttpDuplexOptions & out, std::string & error) {
    if (!obj.is_object()) {
        return true;
    }
    if (obj.contains("ls_decision_mode") && !obj.at("ls_decision_mode").is_null()) {
        if (!obj.at("ls_decision_mode").is_string()) {
            error = "invalid ls_decision_mode (expected string: auto, binary, or logit_bias)";
            return false;
        }
        const std::string mode = obj.at("ls_decision_mode").get<std::string>();
        if (mode != "auto" && mode != "binary" && mode != "logit_bias") {
            error = "invalid ls_decision_mode: " + mode + " (expected auto, binary, or logit_bias)";
            return false;
        }
        out.ls_decision_mode = mode;
        out.has_ls_decision_mode = true;
    }
    if (obj.contains("ls_speak_threshold") && !obj.at("ls_speak_threshold").is_null()) {
        if (!obj.at("ls_speak_threshold").is_number()) {
            error = "invalid ls_speak_threshold (expected number in [0.0, 1.0])";
            return false;
        }
        const float threshold = obj.at("ls_speak_threshold").get<float>();
        if (!std::isfinite(threshold) || threshold < 0.0f || threshold > 1.0f) {
            error = "invalid ls_speak_threshold (expected finite number in [0.0, 1.0])";
            return false;
        }
        out.ls_speak_threshold = threshold;
        out.has_ls_speak_threshold = true;
    }
    if (obj.contains("duplex_slot_protocol") && !obj.at("duplex_slot_protocol").is_null()) {
        if (!obj.at("duplex_slot_protocol").is_number_integer()) {
            error = "invalid duplex_slot_protocol (expected integer: -1, 0, or 1)";
            return false;
        }
        const auto & raw_proto = obj.at("duplex_slot_protocol");
        int proto = 0;
        if (raw_proto.is_number_unsigned()) {
            const auto proto_u = raw_proto.get<uint64_t>();
            if (proto_u > 1) {
                error = "invalid duplex_slot_protocol: " + std::to_string(proto_u) + " (expected -1, 0, or 1)";
                return false;
            }
            proto = static_cast<int>(proto_u);
        } else {
            const auto proto_s = raw_proto.get<int64_t>();
            if (proto_s < -1 || proto_s > 1) {
                error = "invalid duplex_slot_protocol: " + std::to_string(proto_s) + " (expected -1, 0, or 1)";
                return false;
            }
            proto = static_cast<int>(proto_s);
        }
        out.duplex_slot_protocol = proto;
        out.has_duplex_slot_protocol = true;
    }
    return true;
}

static bool parse_http_duplex_options(const json & data, HttpDuplexOptions & out, std::string & error) {
    if (!parse_http_duplex_object(data, out, error)) {
        return false;
    }
    if (data.contains("config") && data.at("config").is_object()) {
        if (!parse_http_duplex_object(data.at("config"), out, error)) {
            return false;
        }
    }
    return true;
}

struct omni_server_state {
    std::shared_ptr<omni_context> octx; // WS backend uses this as shared_octx
    std::mutex octx_mutex;              // protects omni_context lifecycle + prefill/decode/reuse
    SessionManager session_mgr;         // WS backend session management
};

// Call with octx_mutex held. The legacy HTTP routes share the same model
// and queues as /backend, including between consecutive WS decode calls.
static bool reject_legacy_request(const omni_server_state & state, httplib::Response & res) {
    if (!state.session_mgr.has_live_session()) {
        return false;
    }
    json conflict = format_error_response("a WebSocket session owns the omni context", "conflict_error");
    conflict["code"] = 409;
    res_error(res, conflict);
    return true;
}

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
        json data;
        if (!parse_request_json_or_400(req, res, data)) {
            return;
        }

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
        for (const char * field : {"ref_audio", "voice_audio"}) {
            const auto value = data.find(field);
            if (value != data.end() && !value->is_null() && *value != "") {
                json err = format_error_response(
                    "Voice reference audio must be uploaded through the /backend WebSocket");
                err["code"] = 400;
                res_error(res, err);
                return;
            }
        }
        std::string system_prompt = json_value<std::string>(data, "system_prompt", "");

        HttpDuplexOptions duplex_opts;
        std::string duplex_err;
        if (!parse_http_duplex_options(data, duplex_opts, duplex_err)) {
            json err = format_error_response(duplex_err);
            err["code"] = 400;
            res_error(res, err);
            return;
        }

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
        // MiniCPM-o (5.5 / 4.5) sub-model layout; request model_dir is ignored.
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (reject_legacy_request(state, res)) return;

            if (!ensure_omni_model_paths(params)) {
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
                forget_omni_defaults(state.octx.get());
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
            snapshot_omni_defaults(octx.get());

            apply_omni_duplex_config(octx.get(),
                                     duplex_opts.ls_decision_mode, duplex_opts.has_ls_decision_mode,
                                     duplex_opts.ls_speak_threshold, duplex_opts.has_ls_speak_threshold,
                                     duplex_opts.duplex_slot_protocol, duplex_opts.has_duplex_slot_protocol);

            // Keep the default reference slot aligned with the TTS prompt cache.
            if (!system_prompt.empty()) {
                apply_omni_system_prompt(octx.get(), system_prompt, duplex_mode,
                                         use_tts);
            }

            // Explicit low-level voice clone / assistant prompt overrides (backward compatible)
            if (data.contains("voice_clone_prompt") && data["voice_clone_prompt"].is_string()) {
                const std::string vcp = data["voice_clone_prompt"].get<std::string>();
                octx->omni_voice_clone_prompt = vcp;
                octx->audio_voice_clone_prompt = vcp;
            }
            if (data.contains("assistant_prompt") && data["assistant_prompt"].is_string()) {
                const std::string ap = data["assistant_prompt"].get<std::string>();
                octx->omni_assistant_prompt = ap;
                octx->audio_assistant_prompt = ap;
            }

            state.octx = std::move(octx);
        }

        res_ok(res, {{"success", true}});
    });

    // POST /v1/stream/prefill
    svr.Post("/v1/stream/prefill", [&](const httplib::Request & req, httplib::Response & res) {
        json data;
        if (!parse_request_json_or_400(req, res, data)) {
            return;
        }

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
            if (reject_legacy_request(state, res)) return;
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
        json data;
        if (!parse_request_json_or_400(req, res, data)) {
            return;
        }

        std::string debug_dir = data.value("debug_dir", "./");
        bool stream = data.value("stream", true);
        int round_idx = data.value("round_idx", -1);
        const bool has_length_penalty = data.contains("length_penalty") && data.at("length_penalty").is_number();
        const float lp = has_length_penalty ? data.at("length_penalty").get<float>() : 1.0f;

        if (!stream) {
            bool ok = false;
            {
                std::lock_guard<std::mutex> lock(state.octx_mutex);
                if (reject_legacy_request(state, res)) return;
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

        std::weak_ptr<omni_context> requested;
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (reject_legacy_request(state, res)) return;
            if (!state.octx) {
                res_error(res, format_error_response("omni context not initialized. call /v1/stream/omni_init first"));
                return;
            }
            requested = state.octx;
        }

        // A queued provider must never decode against a replacement model.
        res.set_chunked_content_provider("text/event-stream",
            [&state, requested, has_length_penalty, lp, debug_dir, round_idx](size_t, httplib::DataSink & sink) -> bool {
                std::lock_guard<std::mutex> op_lock(state.octx_mutex);
                auto octx = requested.lock();
                if (!octx || state.octx != octx || state.session_mgr.has_live_session()) {
                    return false;
                }
                if (has_length_penalty) {
                    octx->length_penalty = lp;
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
                            stop_speek(ctx_ref.get());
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
        json data;
        if (!parse_request_json_or_400(req, res, data)) {
            return;
        }
        int media_type = data.value("media_type", -1);

        HttpDuplexOptions duplex_opts;
        std::string duplex_err;
        if (!parse_http_duplex_options(data, duplex_opts, duplex_err)) {
            json err = format_error_response(duplex_err);
            err["code"] = 400;
            res_error(res, err);
            return;
        }

        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (reject_legacy_request(state, res)) return;
            if (!state.octx) {
                res_error(res, format_error_response("omni context not initialized"));
                return;
            }
            if (media_type > 0) {
                state.octx->media_type = media_type;
            }
            apply_omni_duplex_config(state.octx.get(),
                                     duplex_opts.ls_decision_mode, duplex_opts.has_ls_decision_mode,
                                     duplex_opts.ls_speak_threshold, duplex_opts.has_ls_speak_threshold,
                                     duplex_opts.duplex_slot_protocol, duplex_opts.has_duplex_slot_protocol);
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

        // Let the WS handler join its workers, detach audio and recycle the
        // shared context. A new session cannot start until that is complete.
        if (!state.session_mgr.request_stop(session_id)) {
            res_error(res, format_error_response("session not found", "not_found"));
            res.status = 404;
            return;
        }
        if (!state.session_mgr.wait_closed(session_id, std::chrono::seconds(30))) {
            json timeout = format_error_response("session is still closing", "unavailable_error");
            timeout["code"] = 503;
            res_error(res, timeout);
            return;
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
            forget_omni_defaults(state.octx.get());
            state.octx.reset();
        }
    }
    llama_backend_free();

    return listen_ok ? 0 : 1;
}
