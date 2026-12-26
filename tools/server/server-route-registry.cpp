#include "server-route-registry.h"

#include "server-common.h"
#include "server-context.h"
#include "server-models.h"
#include "server-cors-proxy.h"
#include "server-tools.h"

#include "common.h"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

server_http_context::handler_t server_wrap_route_exceptions(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

void server_wire_router_proxies(
        server_routes & routes,
        server_models_routes & models_routes,
        server_http_context & ctx_http) {
    // Proxy handlers: routes.get_health stays local to the router process.
    routes.get_metrics                 = models_routes.proxy_get;
    routes.post_props                  = models_routes.proxy_post;
    routes.post_completions            = models_routes.proxy_post;
    routes.post_completions_oai        = models_routes.proxy_post;
    routes.post_chat_completions       = models_routes.proxy_post;
    routes.post_responses_oai          = models_routes.proxy_post;
    routes.post_transcriptions_oai     = models_routes.proxy_post;
    routes.post_anthropic_messages     = models_routes.proxy_post;
    routes.post_anthropic_count_tokens = models_routes.proxy_post;
    routes.post_infill                 = models_routes.proxy_post;
    routes.post_embeddings             = models_routes.proxy_post;
    routes.post_embeddings_oai         = models_routes.proxy_post;
    routes.post_rerank                 = models_routes.proxy_post;
    routes.post_tokenize               = models_routes.proxy_post;
    routes.post_detokenize             = models_routes.proxy_post;
    routes.post_apply_template         = models_routes.proxy_post;
    routes.get_lora_adapters           = models_routes.proxy_get;
    routes.post_lora_adapters          = models_routes.proxy_post;
    routes.get_slots                   = models_routes.proxy_get;
    routes.post_slots                  = models_routes.proxy_post;

    // Custom routes served directly by the router.
    routes.get_props  = models_routes.get_router_props;
    routes.get_models = models_routes.get_router_models;

    ctx_http.post("/models/load",   server_wrap_route_exceptions(models_routes.post_router_models_load));
    ctx_http.post("/models/unload", server_wrap_route_exceptions(models_routes.post_router_models_unload));
}

bool server_register_http_routes(
        const common_params & params,
        const server_routes & routes,
        server_tools & tools,
        server_http_context & ctx_http) {
    // Health, metrics, properties, and model metadata
    ctx_http.get ("/health",                   server_wrap_route_exceptions(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                server_wrap_route_exceptions(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  server_wrap_route_exceptions(routes.get_metrics));
    ctx_http.get ("/props",                    server_wrap_route_exceptions(routes.get_props));
    ctx_http.post("/props",                    server_wrap_route_exceptions(routes.post_props));
    ctx_http.get ("/models",                   server_wrap_route_exceptions(routes.get_models)); // public endpoint (no API key check)
    ctx_http.get ("/v1/models",                server_wrap_route_exceptions(routes.get_models)); // public endpoint (no API key check)

    // OpenAI & legacy completion, chat, responses, and audio transcription APIs
    ctx_http.post("/completion",               server_wrap_route_exceptions(routes.post_completions)); // legacy
    ctx_http.post("/completions",              server_wrap_route_exceptions(routes.post_completions));
    ctx_http.post("/v1/completions",           server_wrap_route_exceptions(routes.post_completions_oai));
    ctx_http.post("/chat/completions",         server_wrap_route_exceptions(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions",      server_wrap_route_exceptions(routes.post_chat_completions));
    ctx_http.post("/v1/responses",             server_wrap_route_exceptions(routes.post_responses_oai));
    ctx_http.post("/responses",                server_wrap_route_exceptions(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions",  server_wrap_route_exceptions(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions",     server_wrap_route_exceptions(routes.post_transcriptions_oai));

    // Anthropic Messages API
    ctx_http.post("/v1/messages",              server_wrap_route_exceptions(routes.post_anthropic_messages));
    ctx_http.post("/v1/messages/count_tokens", server_wrap_route_exceptions(routes.post_anthropic_count_tokens));

    // Infill, embeddings, rerank, tokenization, and template utilities
    ctx_http.post("/infill",                   server_wrap_route_exceptions(routes.post_infill));
    ctx_http.post("/embedding",                server_wrap_route_exceptions(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               server_wrap_route_exceptions(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            server_wrap_route_exceptions(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   server_wrap_route_exceptions(routes.post_rerank));
    ctx_http.post("/reranking",                server_wrap_route_exceptions(routes.post_rerank));
    ctx_http.post("/v1/rerank",                server_wrap_route_exceptions(routes.post_rerank));
    ctx_http.post("/v1/reranking",             server_wrap_route_exceptions(routes.post_rerank));
    ctx_http.post("/tokenize",                 server_wrap_route_exceptions(routes.post_tokenize));
    ctx_http.post("/detokenize",               server_wrap_route_exceptions(routes.post_detokenize));
    ctx_http.post("/apply-template",           server_wrap_route_exceptions(routes.post_apply_template));

    // LoRA adapter hotswap and slot persistence
    ctx_http.get ("/lora-adapters",            server_wrap_route_exceptions(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            server_wrap_route_exceptions(routes.post_lora_adapters));
    ctx_http.get ("/slots",                    server_wrap_route_exceptions(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           server_wrap_route_exceptions(routes.post_slots));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();

    // CORS proxy (EXPERIMENTAL, only used by the Web UI for MCP)
    // Supports both new ui_mcp_proxy and deprecated webui_mcp_proxy fields
    if (params.ui_mcp_proxy || params.webui_mcp_proxy) {
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "CORS proxy is enabled, do not expose server to untrusted environments\n");
        SRV_WRN("%s", "This feature is EXPERIMENTAL and may be removed or changed in future versions\n");
        SRV_WRN("%s", "-----------------\n");
        ctx_http.get ("/cors-proxy", server_wrap_route_exceptions(proxy_handler_get));
        ctx_http.post("/cors-proxy", server_wrap_route_exceptions(proxy_handler_post));
    }

    // EXPERIMENTAL built-in tools
    if (!params.server_tools.empty()) {
        try {
            tools.setup(params.server_tools);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "Built-in tools are enabled, do not expose server to untrusted environments\n");
        SRV_WRN("%s", "This feature is EXPERIMENTAL and may be removed or changed in future versions\n");
        SRV_WRN("%s", "-----------------\n");
        ctx_http.get ("/tools", server_wrap_route_exceptions(tools.handle_get));
        ctx_http.post("/tools", server_wrap_route_exceptions(tools.handle_post));
    }

    return true;
}
