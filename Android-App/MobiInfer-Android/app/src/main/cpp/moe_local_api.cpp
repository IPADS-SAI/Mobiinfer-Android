// Embedded OpenAI-compatible Local API route registration, bearer auth,
// internal vision prewarm endpoint, and telemetry for MoeRuntime.

#include "cross_dso_json_error.h"
#include "moe_runtime_impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

void MoeRuntime::Impl::stop_api_http_locked(bool reset_routes) {
    if (api_http) {
        const int active_ext = api_active_external_requests.load(std::memory_order_acquire);
        const int active_app = api_active_app_requests.load(std::memory_order_acquire);
        if (active_ext > 0 || active_app > 0) {
            LOGi("MoE runtime: cancelling in-flight HTTP streams before %s (external=%d, app=%d)",
                 reset_routes ? "stop" : "rebind", active_ext, active_app);
        }
        // Mark is_stopping=true, close the listening socket, and shut down
        // active client sockets so blocked TCP reads/writes unblock immediately.
        api_http->stop();
        // Wake every server_response_reader::next() waiter immediately so
        // active /v1/chat/completions handlers observe should_stop()==true,
        // exit without waiting for HTTP_POLLING_SECONDS, and cancel their
        // in-flight server tasks via ~server_response_reader().
        if (server) {
            server->wakeup_responses();
            server->wakeup();
        }
        if (api_http->thread.joinable()) {
            api_http->thread.join();
        }
        api_http.reset();
    }
    api_port.store(0, std::memory_order_release);
    api_bind_host.clear();
    active_key_verifier = {};
    if (reset_routes) {
        api_routes.reset();
        api_routes_owner = nullptr;
        api_model_id.clear();
    }
}

int MoeRuntime::startLocalApi(int port, const mobiinfer::LocalApiKeyVerifier & key_verifier) {
    return rebindLocalApi(kLocalApiLoopbackHost, port, key_verifier);
}

int MoeRuntime::startLocalApi(int port, const mobiinfer::LocalApiKeyVerifier & key_verifier, const std::string & bind_host) {
    return rebindLocalApi(bind_host, port, key_verifier);
}

int MoeRuntime::rebindLocalApi(const std::string & bind_host, int port, const mobiinfer::LocalApiKeyVerifier & key_verifier) {
    std::lock_guard<std::mutex> lock(impl->api_mutex);
    impl->check_worker();
    if (!impl->server || !impl->worker.joinable()) return 0;
    if (!isValidLocalApiBindHost(bind_host)) {
        LOGw("MoE runtime: rejecting unsupported local API bind host '%s'", bind_host.c_str());
        return -3;
    }
    const bool ephemeral_loopback = (port == 0 && bind_host == kLocalApiLoopbackHost);
    if (!ephemeral_loopback && (port < kLocalApiMinPort || port > kLocalApiMaxPort)) {
        LOGw("MoE runtime: rejecting invalid local API port %d (allowed %d..%d)",
             port, kLocalApiMinPort, kLocalApiMaxPort);
        return -2;
    }
    if (impl->api_http) {
        if ((ephemeral_loopback || impl->api_http->port == port) &&
            impl->api_bind_host == bind_host &&
            impl->active_key_verifier == key_verifier) {
            return impl->api_http->port;
        }
        // Zero-reload listener swap: stop ONLY the HTTP server socket while
        // keeping impl->server, MoE weights, KV cache, and api_routes intact.
        // In-flight HTTP streams are cancelled and active sockets shut down
        // before joining so llamaDispatcher never stalls on long timeouts.
        impl->stop_api_http_locked(/*reset_routes=*/false);
    }

    const bool loopback_only = (bind_host == kLocalApiLoopbackHost);
    const std::string internal_token = impl->api_internal_token;
    common_params http_params;
    http_params.hostname = bind_host;
    http_params.port = port;
    http_params.ui = false;
    http_params.n_threads_http = loopback_only ? 2 : 4;
    if (impl->params.n_ctx > kUltraLongStreamingCtxThreshold) {
        // Long prompts up to 1M tokens (~4-6 MB JSON payload + multi-minute prefill)
        // need generous read/write timeouts on loopback HTTP.
        http_params.timeout_read = 120;
        http_params.timeout_write = 600;
    } else if (impl->params.n_ctx > kMaxHybridLongContextSize) {
        http_params.timeout_read = 60;
        http_params.timeout_write = 300;
    } else {
        // Interactive 4K-32K prompts (including PDF pastes and multi-MB base64
        // images) need headroom under Android GC/CPU load; keep_alive_max_count=1
        // keeps teardown immediate on stop/rebind.
        http_params.timeout_read = 30;
        http_params.timeout_write = 60;
    }
    // Do NOT populate http_params.api_keys here: server_http_context's
    // pre-route middleware rejects invalid keys with 401 before route handlers
    // execute, bypassing our constant-time, remote_addr-verified
    // classify_http_request_auth() checks and hiding external 401 failures from
    // api_telemetry. Every non-/health route registered below (/v1/models,
    // /v1/status, /v1/chat/completions) enforces auth via wrap_handler /
    // wrap_chat_handler and records external 401 rejections accurately.

    const auto meta = impl->server->get_meta();
    const bool template_supports_thinking =
        meta.chat_params.use_jinja &&
        meta.chat_params.tmpls &&
        common_chat_templates_support_enable_thinking(meta.chat_params.tmpls.get());
    const bool server_default_thinking = meta.chat_params.enable_thinking;
    std::string status_model_id = meta.model_name;
    if (status_model_id.empty()) {
        status_model_id = std::filesystem::path(impl->params.model.path).filename().string();
    }

    if (!impl->api_routes || impl->api_routes_owner != impl->server.get()) {
        impl->api_routes = std::make_unique<server_routes>(impl->params, *impl->server);
        impl->api_routes_owner = impl->server.get();
    }
    impl->api_routes->update_meta(*impl->server);
    auto * routes_ptr = impl->api_routes.get();
    auto http = std::make_unique<server_http_context>();
    if (!http->init(http_params, /*loopback_only=*/loopback_only, /*mobile_embedded=*/true)) {
        impl->api_routes.reset();
        impl->api_routes_owner = nullptr;
        return 0;
    }
    auto * http_raw = http.get();

    auto make_unauthorized_res = []() -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 401;
        res->data = safe_json_to_str(nlohmann::ordered_json {
            {"error", {
                {"message", "Invalid API Key"},
                {"type", "authentication_error"},
                {"code", 401}
            }}
        });
        return res;
    };

    auto wrap_handler = [this, key_verifier, internal_token, loopback_only, make_unauthorized_res](
                            const server_http_context::handler_t & handler,
                            const char * method,
                            const char * route_path,
                            bool require_auth = true,
                            bool track_telemetry = false) -> server_http_context::handler_t {
        const std::string method_str = method ? method : "GET";
        const std::string fallback_path = route_path ? route_path : "/";
        return [this, handler, method_str, fallback_path, require_auth, track_telemetry,
                key_verifier, internal_token, loopback_only,
                make_unauthorized_res](const server_http_req & req) -> server_http_res_ptr {
            const std::string req_path = req.path.empty() ? fallback_path : req.path;
            bool record_external = false;
            if (require_auth) {
                const auto verdict = mobiinfer::classify_http_request_auth(
                    req.headers, req.remote_addr, key_verifier, internal_token, loopback_only);
                if (!verdict.authorized) {
                    if (track_telemetry) {
                        mobiinfer::LocalApiRequestRecord rec;
                        rec.method = method_str;
                        rec.path = req_path;
                        rec.remote_addr = req.remote_addr;
                        rec.status_code = 401;
                        impl->api_telemetry.record_request(rec);
                    }
                    return make_unauthorized_res();
                }
                record_external = track_telemetry && !verdict.is_internal_app;
            }
            if (impl->failed()) {
                if (record_external) {
                    mobiinfer::LocalApiRequestRecord rec;
                    rec.method = method_str;
                    rec.path = req_path;
                    rec.remote_addr = req.remote_addr;
                    rec.status_code = 503;
                    impl->api_telemetry.record_request(rec);
                }
                auto res = std::make_unique<server_http_res>();
                res->status = 503;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response("Inference worker stopped; reload the model", ERROR_TYPE_UNAVAILABLE)}
                });
                return res;
            }
            const int64_t start_ms = record_external ? mobiinfer::LocalApiTelemetry::now_steady_ms() : 0;
            struct ExternalSimpleGuard {
                mobiinfer::LocalApiTelemetry * telemetry = nullptr;
                int64_t start_ms = 0;
                std::string method;
                std::string path;
                std::string remote_addr;
                int status_code = 500;
                ~ExternalSimpleGuard() {
                    if (!telemetry) return;
                    mobiinfer::LocalApiRequestRecord rec;
                    rec.method = std::move(method);
                    rec.path = std::move(path);
                    rec.remote_addr = std::move(remote_addr);
                    rec.status_code = status_code;
                    rec.duration_ms = std::max<int64_t>(0, mobiinfer::LocalApiTelemetry::now_steady_ms() - start_ms);
                    telemetry->record_request(rec);
                    telemetry->on_external_request_end();
                }
            };
            ExternalSimpleGuard ext_guard;
            if (record_external) {
                impl->api_telemetry.on_external_request_begin();
                ext_guard.telemetry = &impl->api_telemetry;
                ext_guard.start_ms = start_ms;
                ext_guard.method = method_str;
                ext_guard.path = req_path;
                ext_guard.remote_addr = req.remote_addr;
            }
            auto finish = [&](server_http_res_ptr res) -> server_http_res_ptr {
                if (record_external) {
                    ext_guard.status_code = res ? res->status : 500;
                }
                return res;
            };
            try {
                return finish(handler(req));
            } catch (const nlohmann::json::exception & e) {
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}
                });
                return finish(std::move(res));
            } catch (const std::invalid_argument & e) {
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}
                });
                return finish(std::move(res));
            } catch (const std::out_of_range & e) {
                auto res = std::make_unique<server_http_res>();
                res->status = 400;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST)}
                });
                return finish(std::move(res));
            } catch (const std::exception & e) {
                const bool is_json_err = mobiinfer::is_nlohmann_json_exception(e);
                auto res = std::make_unique<server_http_res>();
                res->status = is_json_err ? 400 : 500;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response(
                        e.what(),
                        is_json_err ? ERROR_TYPE_INVALID_REQUEST : ERROR_TYPE_SERVER)}
                });
                return finish(std::move(res));
            } catch (...) {
                auto res = std::make_unique<server_http_res>();
                res->status = 500;
                res->data = safe_json_to_str(nlohmann::ordered_json {
                    {"error", format_error_response("Internal server error", ERROR_TYPE_SERVER)}
                });
                return finish(std::move(res));
            }
        };
    };

    auto wrap_chat_handler = [this, wrap_handler, template_supports_thinking,
                              server_default_thinking, key_verifier, internal_token,
                              loopback_only, make_unauthorized_res](
                                 const server_http_context::handler_t & handler,
                                 const char * route_path) -> server_http_context::handler_t {
        const std::string fallback_path = route_path ? route_path : "/v1/chat/completions";
        auto wrapped = wrap_handler(handler, "POST", fallback_path.c_str(), /*require_auth=*/false, /*track_telemetry=*/false);
        return [this, wrapped, fallback_path, template_supports_thinking, server_default_thinking,
                key_verifier, internal_token, loopback_only, make_unauthorized_res](
                   const server_http_req & req) -> server_http_res_ptr {
            const std::string req_path = req.path.empty() ? fallback_path : req.path;
            const auto auth = mobiinfer::classify_http_request_auth(
                req.headers, req.remote_addr, key_verifier, internal_token, loopback_only);
            if (!auth.authorized) {
                mobiinfer::LocalApiRequestRecord rec;
                rec.method = "POST";
                rec.path = req_path;
                rec.remote_addr = req.remote_addr;
                rec.status_code = 401;
                impl->api_telemetry.record_request(rec);
                return make_unauthorized_res();
            }

            // Track active Local API requests (split by internal app vs external
            // client) so /v1/status reports accurate slot ownership and boot_pacer
            // stays quiet during inference, while bumping slot_external_seq so
            // any preloaded UI `.kvsnap` in slot 0 is never assumed still intact.
            std::atomic<int> * source_counter = auth.is_internal_app
                ? &impl->api_active_app_requests
                : &impl->api_active_external_requests;
            impl->api_active_requests.fetch_add(1, std::memory_order_acq_rel);
            source_counter->fetch_add(1, std::memory_order_acq_rel);
            impl->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lock(impl->last_diag_mtx);
                impl->last_submit_was_legacy_jni = false;
            }
            struct ApiSlotGuard {
                std::atomic<int> * active;
                std::atomic<int> * source;
                std::atomic<uint64_t> * seq;
                ApiSlotGuard(std::atomic<int> * a, std::atomic<int> * src, std::atomic<uint64_t> * s)
                    : active(a), source(src), seq(s) {}
                ApiSlotGuard(const ApiSlotGuard &) = delete;
                ApiSlotGuard & operator=(const ApiSlotGuard &) = delete;
                ~ApiSlotGuard() {
                    seq->fetch_add(1, std::memory_order_acq_rel);
                    source->fetch_sub(1, std::memory_order_acq_rel);
                    active->fetch_sub(1, std::memory_order_acq_rel);
                }
            };
            auto api_guard = std::make_shared<ApiSlotGuard>(
                &impl->api_active_requests, source_counter, &impl->slot_external_seq);

            struct ExternalChatTelemetryGuard {
                mobiinfer::LocalApiTelemetry * telemetry = nullptr;
                int64_t start_ms = 0;
                std::string path;
                std::string remote_addr;
                int status_code = 500;
                mobiinfer::LocalApiTimings timings{};
                ExternalChatTelemetryGuard(mobiinfer::LocalApiTelemetry * t, std::string p, std::string ip)
                    : telemetry(t),
                      start_ms(mobiinfer::LocalApiTelemetry::now_steady_ms()),
                      path(std::move(p)),
                      remote_addr(std::move(ip)) {
                    if (telemetry) {
                        telemetry->on_external_request_begin();
                    }
                }
                ~ExternalChatTelemetryGuard() {
                    if (!telemetry) return;
                    mobiinfer::LocalApiRequestRecord rec;
                    rec.method = "POST";
                    rec.path = std::move(path);
                    rec.remote_addr = std::move(remote_addr);
                    rec.status_code = status_code;
                    rec.duration_ms = std::max<int64_t>(0, mobiinfer::LocalApiTelemetry::now_steady_ms() - start_ms);
                    if (timings.present) {
                        rec.prompt_tokens = timings.prompt_tokens;
                        rec.cached_tokens = timings.cached_tokens;
                        rec.gen_tokens = timings.gen_tokens;
                        rec.prefill_tps = timings.prefill_tps;
                        rec.decode_tps = timings.decode_tps;
                    }
                    telemetry->record_request(rec);
                    telemetry->on_external_request_end();
                }
            };
            std::shared_ptr<ExternalChatTelemetryGuard> ext_telemetry;
            if (!auth.is_internal_app) {
                ext_telemetry = std::make_shared<ExternalChatTelemetryGuard>(
                    &impl->api_telemetry, req_path, req.remote_addr);
            }

            // Rewrite opt-in `"mobi_progress": true` -> `"return_progress": true`
            // and reflect live Deep Thinking UI toggles without mutating
            // server_context's shared chat_params concurrently. Standard OpenAI
            // requests without `"mobi_progress"` and matching default thinking
            // bypass JSON parsing completely.
            std::shared_ptr<server_http_req> patched;
            const bool want_thinking =
                template_supports_thinking && impl->thinking.load(std::memory_order_acquire);
            std::string patched_body;
            bool mobi_progress = false;
            if (mobiinfer::patch_chat_completions_body(
                    req.body,
                    want_thinking != server_default_thinking,
                    want_thinking,
                    patched_body,
                    mobi_progress)) {
                patched = std::make_shared<server_http_req>(req);
                patched->body = std::move(patched_body);
            }
            auto res = patched ? wrapped(*patched) : wrapped(req);
            if (ext_telemetry) {
                ext_telemetry->status_code = res ? res->status : 500;
                if (res && !res->is_stream()) {
                    mobiinfer::extract_timings_from_json_payload(res->data, ext_telemetry->timings);
                }
            }
            if (res && res->is_stream()) {
                auto inner_next = std::move(res->next);
                res->next = [inner_next = std::move(inner_next),
                             patched = std::move(patched),
                             api_guard = std::move(api_guard),
                             ext_telemetry = std::move(ext_telemetry)](std::string & output) mutable -> bool {
                    const bool has_more = inner_next(output);
                    if (ext_telemetry && !output.empty() &&
                        output.find("\"timings\"") != std::string::npos) {
                        mobiinfer::extract_timings_from_json_payload(output, ext_telemetry->timings);
                    }
                    return has_more;
                };
            }
            return res;
        };
    };

    auto status_handler = [this, bind_host, http_raw, loopback_only, status_model_id](
                              const server_http_req &) -> server_http_res_ptr {
        mobiinfer::LocalApiStatusSnapshot snap;
        snap.ready = !impl->failed() && impl->server != nullptr && impl->worker.joinable();
        snap.app_request_active = impl->request_active.load(std::memory_order_acquire);
        snap.http_app_active = impl->api_active_app_requests.load(std::memory_order_acquire);
        snap.http_external_active = impl->api_active_external_requests.load(std::memory_order_acquire);
        snap.bound_host = bind_host;
        const int active_port = impl->api_port.load(std::memory_order_acquire);
        snap.bound_port = active_port > 0 ? active_port : http_raw->port;
        snap.lan_enabled = !loopback_only;
        snap.thinking = impl->thinking.load(std::memory_order_acquire);
        snap.model_id = status_model_id;
        const MoeWindowStats ws = moeWindowStats();
        snap.moe_slots_cur = ws.moe_slots_cur;
        snap.moe_slots_max = ws.moe_slots_max;
        snap.moe_window_width = ws.width;
        snap.pressure_tier = ws.pressure_tier;
        const auto tel = impl->api_telemetry.read_summary_atomics();
        snap.total_external_requests = tel.total_requests;
        snap.total_external_errors = tel.total_errors;
        snap.last_status_code = tel.last_status_code;
        snap.last_decode_tps = tel.last_decode_tps;
        snap.uptime_sec = tel.uptime_sec;

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = mobiinfer::build_local_api_status_json(snap);
        return res;
    };

    auto prewarm_vision_handler = [this, internal_token, loopback_only,
                                   make_unauthorized_res](const server_http_req & req) -> server_http_res_ptr {
        // Strictly require direct constant-time internal_token + loopback peer/host
        // (never falls back to X-MobiInfer-Client header or empty user API key).
        if (!mobiinfer::is_authorized_internal_token_request(
                req.headers, req.remote_addr, internal_token, loopback_only)) {
            return make_unauthorized_res();
        }
        if (impl->failed() || !impl->server || !impl->worker.joinable()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 503;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "unavailable"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        if (impl->vision_loaded.load(std::memory_order_acquire) || impl->server->is_mmproj_loaded()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "already_loaded"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        if (!impl->server->has_deferred_mmproj()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "skipped"},
                {"reason", "no_deferred_mmproj"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        if (impl->request_active.load(std::memory_order_acquire) ||
            impl->api_active_app_requests.load(std::memory_order_acquire) > 0 ||
            impl->api_active_external_requests.load(std::memory_order_acquire) > 0) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "skipped"},
                {"reason", "busy"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        const int64_t avail_mb = mobiinfer::read_proc_mem_available_mb();
        if (avail_mb < kVisionPrewarmMinAvailMiB) {
            LOGi("MoE runtime: skipping async mmproj prewarm (MemAvailable=%lld MiB < %lld MiB)",
                 (long long) avail_mb, (long long) kVisionPrewarmMinAvailMiB);
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "skipped"},
                {"reason", avail_mb < 0 ? "unknown_ram" : "low_ram"},
                {"avail_mb", avail_mb},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        bool expected = false;
        if (!impl->mmproj_prewarm_in_flight.compare_exchange_strong(
                expected, true, std::memory_order_acq_rel)) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "in_flight"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }
        struct PrewarmFlightGuard {
            std::atomic<bool> * flag = nullptr;
            ~PrewarmFlightGuard() {
                if (flag) {
                    flag->store(false, std::memory_order_release);
                }
            }
        } flight_guard{&impl->mmproj_prewarm_in_flight};

        if (impl->vision_loaded.load(std::memory_order_acquire) || impl->server->is_mmproj_loaded()) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "already_loaded"},
                {"prewarmed", false},
                {"elapsed_ms", 0}
            });
            return res;
        }

        const int64_t t0_ms = mobiinfer::LocalApiTelemetry::now_steady_ms();
        std::string err_msg;
        bool ok = false;
        bool skipped = false;
        {
            auto rd = impl->server->get_response_reader();
            server_task task(SERVER_TASK_TYPE_ENSURE_MMPROJ);
            task.prewarm_mmproj = true;
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
            auto task_res = rd.next([this, &req]() {
                return impl->is_cancelled_or_failed() || (req.should_stop && req.should_stop());
            });
            if (!task_res) {
                err_msg = "cancelled";
            } else if (task_res->is_error()) {
                if (auto * err = dynamic_cast<server_task_result_error *>(task_res.get())) {
                    err_msg = err->err_msg;
                } else {
                    err_msg = "mmproj_load_error";
                }
            } else if (auto * mm_res = dynamic_cast<server_task_result_ensure_mmproj *>(task_res.get())) {
                ok = mm_res->ok;
                skipped = !mm_res->prewarm_skip_reason.empty();
                if (skipped) {
                    err_msg = mm_res->prewarm_skip_reason;
                } else if (!ok) {
                    err_msg = mm_res->error.empty() ? "mmproj_load_failed" : mm_res->error;
                }
            } else {
                err_msg = "unexpected_result";
            }
        }
        const int64_t elapsed_ms = std::max<int64_t>(0, mobiinfer::LocalApiTelemetry::now_steady_ms() - t0_ms);
        const bool vision_htp_now = impl->vision_htp.load(std::memory_order_acquire);
        LOGi("MoE runtime: async mmproj prewarm finished in %lld ms (ok=%d, vision=%s, err=%s)",
             (long long) elapsed_ms,
             ok ? 1 : 0,
             vision_htp_now ? "HTP" : "CPU",
             err_msg.empty() ? "none" : err_msg.c_str());

        auto res = std::make_unique<server_http_res>();
        if (ok) {
            res->status = 200;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", "loaded"},
                {"prewarmed", true},
                {"elapsed_ms", elapsed_ms},
                {"vision_htp", vision_htp_now}
            });
        } else {
            res->status = skipped ? 200 : 503;
            res->data = safe_json_to_str(nlohmann::ordered_json {
                {"status", skipped ? "skipped" : "failed"},
                {"reason", err_msg.empty() ? "mmproj_load_failed" : err_msg},
                {"prewarmed", false},
                {"elapsed_ms", elapsed_ms}
            });
        }
        return res;
    };

    http->get("/health", wrap_handler(routes_ptr->get_health, "GET", "/health", /*require_auth=*/false, /*track_telemetry=*/false));
    http->get("/v1/models", wrap_handler(routes_ptr->get_models, "GET", "/v1/models", /*require_auth=*/true, /*track_telemetry=*/true));
    http->get("/v1/status", wrap_handler(status_handler, "GET", "/v1/status", /*require_auth=*/true, /*track_telemetry=*/false));
    http->post("/v1/internal/vision/prewarm", prewarm_vision_handler);
    http->post("/v1/chat/completions", wrap_chat_handler(routes_ptr->post_chat_completions, "/v1/chat/completions"));
    http->is_ready.store(true);
    if (!http->start()) {
        impl->api_routes.reset();
        impl->api_routes_owner = nullptr;
        return 0;
    }

    const int bound_port = http->port;
    const bool is_silent_internal_loopback =
        loopback_only && !internal_token.empty() && key_verifier.matches(internal_token);
    if (is_silent_internal_loopback) {
        impl->api_telemetry.mark_stopped();
    } else {
        impl->api_telemetry.mark_started();
    }
    impl->api_http = std::move(http);
    impl->api_bind_host = bind_host;
    impl->active_key_verifier = key_verifier;
    impl->api_model_id = status_model_id;
    impl->api_port.store(bound_port, std::memory_order_release);
    LOGi("MoE runtime: local OpenAI API listening on http://%s:%d/v1 (lan=%d, auth=%d, thinking=%d)",
         bind_host.c_str(),
         bound_port,
         loopback_only ? 0 : 1,
         key_verifier.empty() ? 0 : 1,
         (template_supports_thinking && impl->thinking.load(std::memory_order_acquire)) ? 1 : 0);
    return bound_port;
}

int MoeRuntime::localApiPort() const {
    return impl->api_port.load(std::memory_order_acquire);
}

std::string MoeRuntime::localApiBindHost() const {
    std::lock_guard<std::mutex> lock(impl->api_mutex);
    return impl->api_http ? impl->api_bind_host : std::string();
}

std::string MoeRuntime::localApiInternalToken() const {
    return impl->api_internal_token;
}

std::string MoeRuntime::localApiTelemetryJson(int64_t mem_available_mb) const {
    mobiinfer::LocalApiTelemetryContext ctx;
    ctx.mem_available_mb = mem_available_mb;
    ctx.app_request_active = impl->request_active.load(std::memory_order_acquire);
    ctx.http_app_active = impl->api_active_app_requests.load(std::memory_order_acquire);
    ctx.http_external_active = impl->api_active_external_requests.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lock(impl->api_mutex);
        const bool listener_live = impl->api_http != nullptr;
        ctx.ready = listener_live && !impl->failed() && impl->server != nullptr && impl->worker.joinable();
        if (listener_live) {
            const int active_port = impl->api_port.load(std::memory_order_acquire);
            const std::string host = impl->api_bind_host.empty()
                ? std::string(kLocalApiLoopbackHost)
                : impl->api_bind_host;
            ctx.lan_enabled = (host == kLocalApiLanHost);
            if (active_port > 0) {
                ctx.endpoint = "http://" + host + ":" + std::to_string(active_port) + "/v1";
            }
            ctx.model_id = impl->api_model_id;
            const MoeWindowStats ws = moeWindowStats();
            ctx.moe_slots_cur = ws.moe_slots_cur;
            ctx.moe_slots_max = ws.moe_slots_max;
        }
    }
    return impl->api_telemetry.to_json(ctx);
}

void MoeRuntime::resetLocalApiTelemetry() {
    impl->api_telemetry.reset();
}

void MoeRuntime::stopLocalApi() {
    std::lock_guard<std::mutex> lock(impl->api_mutex);
    impl->api_telemetry.mark_stopped();
    if (!impl->api_http) {
        impl->stop_api_http_locked(/*reset_routes=*/true);
        return;
    }
    LOGi("MoE runtime: stopping local OpenAI API on %s:%d",
         impl->api_bind_host.c_str(), impl->api_http->port);
    impl->stop_api_http_locked(/*reset_routes=*/true);
}
