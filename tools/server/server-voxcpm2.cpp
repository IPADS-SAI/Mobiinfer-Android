// VoxCPM2 TTS standalone HTTP server
// Adapted from server-omni.cpp pattern

#include "voxcpm2_runtime.h"
#include "voxcpm2_wav.h"
#include "llama.h"
#include "common.h"
#include "log.h"
#include "arg.h"
#include "server-listener.h"

#include <memory>
#include <mutex>
#include <thread>
#include <fstream>
#include <string>
#include <cstring>
#include <atomic>
#include <signal.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "httplib.h"
#include <nlohmann/json.hpp>

using json = nlohmann::json;

// ─── base64 decode helpers ────────────────────────────────────────────────

static const std::string base64_chars =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789+/";

static inline bool is_base64(uint8_t c) {
    return (isalnum(c) || (c == '+') || (c == '/'));
}

using raw_buffer = std::vector<uint8_t>;

static inline raw_buffer base64_decode(const std::string & encoded_string) {
    int i = 0;
    int in_ = 0;
    int in_len = encoded_string.size();
    uint8_t char_array_4[4];
    uint8_t char_array_3[3];
    raw_buffer ret;

    while (in_len-- && (encoded_string[in_] != '=') && is_base64(encoded_string[in_])) {
        char_array_4[i++] = encoded_string[in_]; in_++;
        if (i == 4) {
            for (i = 0; i < 4; i++) {
                char_array_4[i] = base64_chars.find(char_array_4[i]);
            }
            char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
            char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
            char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];
            for (i = 0; (i < 3); i++) {
                ret.push_back(char_array_3[i]);
            }
            i = 0;
        }
    }
    if (i) {
        for (int j = 0; j < i; j++) {
            char_array_4[j] = base64_chars.find(char_array_4[j]);
        }
        for (int j = i; j < 4; j++) {
            char_array_4[j] = 0;
        }
        char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
        char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
        char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];
        for (int j = 0; j < i - 1; j++) {
            ret.push_back(char_array_3[j]);
        }
    }
    return ret;
}

// ─── JSON helpers ─────────────────────────────────────────────────────────

static json format_error_response(const std::string & message,
                                  const std::string & type = "invalid_request_error",
                                  int                         code = 500) {
    json response = {{"error", {{"message", message}, {"type", type}}}};
    if (code != 500) {
        response["code"] = code;
    }
    return response;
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

// ─── WAV encode / decode ──────────────────────────────────────────────────

static std::string voxcpm2_encode_wav(const std::vector<float> & pcm, int sample_rate) {
    const int32_t n_samples = static_cast<int32_t>(pcm.size());
    const int32_t byte_rate = sample_rate * 2;
    const int32_t data_size = n_samples * 2;
    const int32_t chunk_size = 36 + data_size;

    std::string buf;
    buf.resize(44 + data_size);
    auto * p = buf.data();

    auto w32 = [&](int32_t v) { memcpy(p, &v, 4); p += 4; };
    auto w16 = [&](int16_t v) { memcpy(p, &v, 2); p += 2; };

    memcpy(p, "RIFF", 4); p += 4; w32(chunk_size); memcpy(p, "WAVE", 4); p += 4;
    memcpy(p, "fmt ", 4); p += 4; w32(16); w16(1); w16(1); w32(sample_rate); w32(byte_rate); w16(2); w16(16);
    memcpy(p, "data", 4); p += 4; w32(data_size);

    auto * dst = reinterpret_cast<int16_t *>(p);
    for (int32_t i = 0; i < n_samples; ++i) {
        float v = std::max(-1.0f, std::min(1.0f, pcm[i]));
        dst[i] = static_cast<int16_t>(v * 32767.0f);
    }
    return buf;
}

static std::vector<float> voxcpm2_load_wav_from_memory(const std::vector<uint8_t> & data,
                                                       int &                     out_sr,
                                                       bool *                    over_limit = nullptr) {
    if (over_limit) {
        *over_limit = false;
    }
    auto parsed = voxcpm2::parse_wav_pcm16_memory(data);
    if (!parsed.ok()) {
        LOG_WRN("voxcpm2_load_wav_from_memory: %s\n", parsed.error.c_str());
        out_sr = 0;
        return {};
    }
    if (!voxcpm2_reference_audio_duration_within_limit(parsed.pcm.size(), parsed.sample_rate)) {
        if (over_limit) {
            *over_limit = true;
        }
        out_sr = 0;
        return {};
    }
    out_sr = parsed.sample_rate;
    return std::move(parsed.pcm);
}

static bool voxcpm2_validate_reference_audio_size(const std::vector<float> & reference_audio,
                                                   int                         source_rate,
                                                   int                         target_rate,
                                                   httplib::Response &         res) {
    size_t output_samples = 0;
    if (voxcpm2_resampled_sample_count(reference_audio.size(), source_rate, target_rate, output_samples)) {
        return true;
    }
    res_error(res, format_error_response(
                         "reference_audio exceeds the maximum supported resampled size",
                         "invalid_request_error", 413));
    return false;
}

static bool voxcpm2_validate_generate_request(const VoxCPM2GenerateParams & params, httplib::Response & res) {
    std::string error;
    if (voxcpm2_validate_generate_params(params, &error)) {
        return true;
    }
    res_error(res, format_error_response(error, "invalid_request_error", 400));
    return false;
}

// ─── Server state ─────────────────────────────────────────────────────────

struct voxcpm2_server_state {
    // A deferred stream owns its runtime until the provider finishes.
    std::shared_ptr<VoxCPM2Runtime> runtime;
    std::mutex mutex;
};

// ─── Async-signal-safe shutdown flag ──────────────────────────────────────

static volatile sig_atomic_t g_shutdown_requested = 0;

static void signal_handler(int /*signal*/) {
    if (g_shutdown_requested != 0) {
#ifndef _WIN32
        static const char msg[] = "Received second interrupt, terminating immediately.\n";
        const ssize_t written = write(STDERR_FILENO, msg, sizeof(msg) - 1);
        (void) written;
#endif
        _exit(1);
    }
    g_shutdown_requested = 1;
}

// ─── main ─────────────────────────────────────────────────────────────────

int main(int argc, char ** argv) {
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    auto svr_ptr = create_http_server(params);
    if (!svr_ptr) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("VoxCPM2 TTS HTTP server starting...\n");

    auto & svr = *svr_ptr;
    voxcpm2_server_state state;

    // ── Health ────────────────────────────────────────────────────────────

    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        json health = {{"status", "ok"}, {"engine", "voxcpm2"}};
        res.set_header("X-Engine", "voxcpm2");
        res_ok(res, health);
    });

    svr.Get("/v1/health", [&](const httplib::Request &, httplib::Response & res) {
        json health = {{"status", "ok"}, {"engine", "voxcpm2"}};
        res.set_header("X-Engine", "voxcpm2");
        res_ok(res, health);
    });

    // ── POST /v1/voxcpm2/init ─────────────────────────────────────────────

    svr.Post("/v1/voxcpm2/init", [&](const httplib::Request & req, httplib::Response & res) {
        LOG_INF("handle_voxcpm2_init\n");
        json data = json::parse(req.body);

        std::string base_lm = json_value(data, "base_lm", std::string(""));
        std::string acoustic = json_value(data, "acoustic", std::string(""));
        int n_gpu_layers = json_value(data, "n_gpu_layers", -1);

        if (base_lm.empty() || acoustic.empty()) {
            res_error(res, format_error_response("\"base_lm\" and \"acoustic\" are required"));
            return;
        }

        std::lock_guard<std::mutex> lock(state.mutex);
        state.runtime.reset();
        auto rt = std::make_shared<VoxCPM2Runtime>();
        if (!rt->init(base_lm, acoustic, n_gpu_layers, /*use_gpu_backend=*/true)) {
            res_error(res, format_error_response("VoxCPM2 init failed: " + rt->last_error(), "server_error"));
            return;
        }
        rt->set_n_threads(params.cpuparams.n_threads);
        state.runtime = rt;

        json ack = {
            {"success", true},
            {"base_lm", base_lm},
            {"acoustic", acoustic},
            {"sample_rate", state.runtime->sample_rate()}
        };
        res_ok(res, ack);
    });

    // ── POST /v1/audio/speech (OpenAI-compatible) ─────────────────────────

    svr.Post("/v1/audio/speech", [&](const httplib::Request & req, httplib::Response & res) {
        LOG_INF("handle_audio_speech\n");
        json data = json::parse(req.body);

        std::string input = json_value(data, "input", std::string(""));
        if (input.empty()) {
            res_error(res, format_error_response("\"input\" is required"));
            return;
        }

        std::string model = json_value(data, "model", std::string(""));
        if (!model.empty() && model != "voxcpm" && model != "voxcpm2") {
            res_error(res, format_error_response("unknown model: \"" + model + "\", expected \"voxcpm\""));
            return;
        }

        std::string response_format = json_value(data, "response_format", std::string("wav"));
        if (response_format != "wav" && response_format != "pcm") {
            res_error(res, format_error_response("supported response_format: wav, pcm"));
            return;
        }

        VoxCPM2GenerateParams gen_params;
        gen_params.seed                = json_value(data, "seed", 42);
        gen_params.cfg_value           = json_value(data, "cfg_value", 2.0f);
        gen_params.inference_timesteps = json_value(data, "inference_timesteps", 10);
        gen_params.max_steps           = json_value(data, "max_steps", 200);
        gen_params.temperature         = json_value(data, "temperature", 1.0f);

        if (!voxcpm2_validate_generate_request(gen_params, res)) {
            return;
        }

        std::lock_guard<std::mutex> lock(state.mutex);
        const auto & rt = state.runtime;
        if (!rt || !rt->initialized()) {
            res_error(res, format_error_response("VoxCPM2 not initialized. Call /v1/voxcpm2/init first or provide --voxcpm2-base-lm at startup."));
            return;
        }

        // Ultimate clone (continuation): reference_audio + prompt_text/ref_text
        // Plain clone: reference_audio only
        std::string prompt_text = json_value(data, "prompt_text", std::string(""));
        if (prompt_text.empty()) prompt_text = json_value(data, "reference_text", std::string(""));
        if (prompt_text.empty()) prompt_text = json_value(data, "ref_text", std::string(""));

        std::vector<float> wav;
        if (data.contains("reference_audio") && data.at("reference_audio").is_string()) {
            std::string ref_b64 = data.at("reference_audio").get<std::string>();
            if (!ref_b64.empty()) {
                constexpr size_t kMaxRefB64Bytes = (voxcpm2::kMaxWavBytes / 3u) * 4u + 16u;
                if (ref_b64.size() > kMaxRefB64Bytes) {
                    res_error(res, format_error_response("Invalid reference_audio WAV data"));
                    return;
                }
                std::vector<uint8_t> ref_bytes = base64_decode(ref_b64);
                int ref_sr = 0;
                bool reference_audio_over_limit = false;
                std::vector<float> ref_pcm = voxcpm2_load_wav_from_memory(ref_bytes, ref_sr, &reference_audio_over_limit);
                if (ref_pcm.empty()) {
                    if (reference_audio_over_limit) {
                        res_error(res, format_error_response(
                                             "reference_audio exceeds the maximum supported duration",
                                             "invalid_request_error", 413));
                        return;
                    }
                    res_error(res, format_error_response("Invalid reference_audio WAV data"));
                    return;
                }
                if (!voxcpm2_validate_reference_audio_size(ref_pcm, ref_sr, rt->reference_sample_rate(), res)) {
                    return;
                }
                gen_params.reference_sample_rate = ref_sr;
                if (!prompt_text.empty()) {
                    LOG_INF("clone+continuation (prompt_text len=%zu)\n", prompt_text.size());
                    wav = rt->generate_with_continuation(input, prompt_text, ref_pcm, gen_params);
                } else {
                    LOG_INF("clone (reference_audio only, no prompt_text)\n");
                    wav = rt->generate_with_clone(input, ref_pcm, gen_params);
                }
            } else {
                wav = rt->generate(input, gen_params);
            }
        } else {
            wav = rt->generate(input, gen_params);
        }

        if (wav.empty()) {
            res_error(res, format_error_response("VoxCPM2 generation failed: " + rt->last_error(), "server_error"));
            return;
        }

        int sr = rt->sample_rate();
        if (response_format == "wav") {
            std::string wav_data = voxcpm2_encode_wav(wav, sr);
            res.set_content(wav_data, "audio/wav");
        } else {
            std::string pcm_data(wav.size() * sizeof(float), '\0');
            memcpy(pcm_data.data(), wav.data(), wav.size() * sizeof(float));
            res.set_content(pcm_data, "audio/pcm");
        }
    });

    // ── POST /v1/audio/speech/stream ──────────────────────────────────────

    svr.Post("/v1/audio/speech/stream", [&](const httplib::Request & req, httplib::Response & res) {
        LOG_INF("handle_audio_speech_stream\n");
        json data = json::parse(req.body);

        std::string input = json_value(data, "input", std::string(""));
        if (input.empty()) {
            res_error(res, format_error_response("\"input\" is required"));
            return;
        }

        std::string model = json_value(data, "model", std::string(""));
        if (!model.empty() && model != "voxcpm" && model != "voxcpm2") {
            res_error(res, format_error_response("unknown model: \"" + model + "\", expected \"voxcpm\""));
            return;
        }

        VoxCPM2GenerateParams gen_params;
        gen_params.seed                = json_value(data, "seed", 42);
        gen_params.cfg_value           = json_value(data, "cfg_value", 2.0f);
        gen_params.inference_timesteps = json_value(data, "inference_timesteps", 10);
        gen_params.max_steps           = json_value(data, "max_steps", 200);
        gen_params.temperature         = json_value(data, "temperature", 1.0f);

        if (!voxcpm2_validate_generate_request(gen_params, res)) {
            return;
        }

        bool has_clone = data.contains("reference_audio") && data.at("reference_audio").is_string()
                         && !data.at("reference_audio").get<std::string>().empty();
        std::string prompt_text = json_value(data, "prompt_text", std::string(""));
        if (prompt_text.empty()) prompt_text = json_value(data, "reference_text", std::string(""));
        if (prompt_text.empty()) prompt_text = json_value(data, "ref_text", std::string(""));

        std::vector<float> ref_pcm;
        if (has_clone) {
            std::string ref_b64 = data.at("reference_audio").get<std::string>();
            constexpr size_t kMaxRefB64Bytes = (voxcpm2::kMaxWavBytes / 3u) * 4u + 16u;
            if (ref_b64.size() > kMaxRefB64Bytes) {
                res_error(res, format_error_response("Invalid reference_audio WAV data"));
                return;
            }
            std::vector<uint8_t> ref_bytes = base64_decode(ref_b64);
            int ref_sr = 0;
            bool reference_audio_over_limit = false;
            ref_pcm = voxcpm2_load_wav_from_memory(ref_bytes, ref_sr, &reference_audio_over_limit);
            if (ref_pcm.empty()) {
                if (reference_audio_over_limit) {
                    res_error(res, format_error_response(
                                         "reference_audio exceeds the maximum supported duration",
                                         "invalid_request_error", 413));
                    return;
                }
                res_error(res, format_error_response("Invalid reference_audio WAV data"));
                return;
            }
            gen_params.reference_sample_rate = ref_sr;
        }

        std::lock_guard<std::mutex> lock(state.mutex);
        const auto rt = state.runtime;
        if (!rt || !rt->initialized()) {
            res_error(res, format_error_response("VoxCPM2 not initialized. Call /v1/voxcpm2/init first or provide --voxcpm2-base-lm at startup."));
            return;
        }

        int sr = rt->sample_rate();

        if (has_clone && !voxcpm2_validate_reference_audio_size(
                ref_pcm, gen_params.reference_sample_rate, rt->reference_sample_rate(), res)) {
            return;
        }

        res.set_chunked_content_provider(
            "audio/wav",
            [&state, rt, input, gen_params, sr, has_clone, prompt_text = std::move(prompt_text),
             ref_pcm = std::move(ref_pcm)](size_t /*offset*/, httplib::DataSink & sink) -> bool {
                // A client can issue its next request before a disconnected stream unwinds.
                std::lock_guard<std::mutex> generation_lock(state.mutex);
                // Write WAV header first (with unknown data size)
                {
                    std::string header;
                    header.resize(44);
                    auto * p = header.data();
                    auto w32 = [&](int32_t v) { memcpy(p, &v, 4); p += 4; };
                    auto w16 = [&](int16_t v) { memcpy(p, &v, 2); p += 2; };
                    memcpy(p, "RIFF", 4); p += 4; w32(0x7FFFFFFF); memcpy(p, "WAVE", 4); p += 4;
                    memcpy(p, "fmt ", 4); p += 4; w32(16); w16(1); w16(1); w32(sr); w32(sr * 2); w16(2); w16(16);
                    memcpy(p, "data", 4); p += 4; w32(0x7FFFFFFF);
                    if (!sink.write(header.data(), header.size())) {
                        return false;
                    }
                }

                // Return false to cancel decode when the HTTP client disconnects.
                auto chunk_callback = [&sink](const std::vector<float> & chunk, bool /*is_final*/) -> bool {
                    if (chunk.empty()) return sink.is_writable();
                    std::string buf(chunk.size() * 2, '\0');
                    auto * dst = reinterpret_cast<int16_t *>(buf.data());
                    for (size_t i = 0; i < chunk.size(); ++i) {
                        float v = std::max(-1.0f, std::min(1.0f, chunk[i]));
                        dst[i] = static_cast<int16_t>(v * 32767.0f);
                    }
                    return sink.write(buf.data(), buf.size());
                };

                // Full text in → true streaming audio out (incl. clone / continuation).
                // Clone uses the same prefill as generate_with_* then patch-wise
                // decode_streaming_from_ready_state for early TTFA (was: full decode + 100ms fake chunks).
                if (has_clone) {
                    const bool ok = prompt_text.empty()
                        ? rt->generate_with_clone_streaming(input, ref_pcm, chunk_callback, gen_params)
                        : rt->generate_with_continuation_streaming(
                              input, prompt_text, ref_pcm, chunk_callback, gen_params);
                    if (!ok) {
                        return false;
                    }
                } else {
                    if (!rt->generate_streaming(input, chunk_callback, gen_params)) {
                        return false;
                    }
                }

                sink.done();
                return true;
            }
        );
    });

    // ── GET /v1/audio/speech/models ───────────────────────────────────────

    svr.Get("/v1/audio/speech/models", [&](const httplib::Request &, httplib::Response & res) {
        json models = json::array();
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto & rt = state.runtime;
        if (rt && rt->initialized()) {
            models.push_back({
                {"id", "voxcpm"},
                {"object", "model"},
                {"sample_rate", rt->sample_rate()},
                {"feat_dim", rt->feat_dim()},
                {"patch_size", rt->patch_size()}
            });
        }
        json resp = {{"object", "list"}, {"data", models}};
        res_ok(res, resp);
    });

    // ── Startup: load VoxCPM2 models ──────────────────────────────────────

    bool has_voxcpm2 = !params.voxcpm2_base_lm.empty() && !params.voxcpm2_acoustic.empty();

    if (!has_voxcpm2) {
        LOG_ERR("No VoxCPM2 models specified. Provide --voxcpm2-base-lm and --voxcpm2-acoustic\n");
        llama_backend_free();
        return 1;
    }

    LOG_INF("Loading VoxCPM2 runtime...\n");
    LOG_INF("  BaseLM:   %s\n", params.voxcpm2_base_lm.c_str());
    LOG_INF("  Acoustic: %s\n", params.voxcpm2_acoustic.c_str());

    {
        auto rt = std::make_shared<VoxCPM2Runtime>();
        if (!rt->init(params.voxcpm2_base_lm, params.voxcpm2_acoustic, params.voxcpm2_n_gpu_layers, /*use_gpu_backend=*/true)) {
            LOG_ERR("VoxCPM2 init failed: %s\n", rt->last_error().c_str());
            rt.reset();
            llama_backend_free();
            return 1;
        }
        rt->set_n_threads(params.cpuparams.n_threads);
        state.runtime = rt;
        LOG_INF("VoxCPM2 loaded, sample_rate=%d\n", rt->sample_rate());
    }

    // ── Bind and listen ───────────────────────────────────────────────────

    if (params.n_threads_http < 1) {
        params.n_threads_http = std::max(2, (int) std::thread::hardware_concurrency() - 1);
    }
    svr.new_task_queue = [&params] { return new httplib::ThreadPool(params.n_threads_http); };

    bool was_bound = false;
    if (params.hostname.find(".sock") != std::string::npos) {
        svr.set_address_family(AF_UNIX);
        was_bound = svr.bind_to_port(params.hostname, 8080);
    } else {
        if (params.port == 0) {
            int bound_port = svr.bind_to_any_port(params.hostname);
            if ((was_bound = (bound_port >= 0))) {
                params.port = bound_port;
            }
        } else {
            was_bound = svr.bind_to_port(params.hostname, params.port);
        }
    }

    if (!was_bound) {
        LOG_ERR("Couldn't bind HTTP server socket, hostname: %s, port: %d\n", params.hostname.c_str(), params.port);
        state.runtime.reset();
        llama_backend_free();
        return 1;
    }

    std::thread http_thread([&]() { svr.listen_after_bind(); });
    svr.wait_until_ready();

    LOG_INF("VoxCPM2 TTS server is listening on %s://%s:%d\n",
            params.ssl_file_cert.empty() ? "http" : "https", params.hostname.c_str(), params.port);

    // ── Signal handling ───────────────────────────────────────────────────

    g_shutdown_requested = 0;

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    // Block until shutdown
    while (g_shutdown_requested == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    LOG_INF("Shutting down...\n");
    svr.stop();

    if (http_thread.joinable()) {
        http_thread.join();
    }

    state.runtime.reset();

    llama_backend_free();
    return 0;
}
