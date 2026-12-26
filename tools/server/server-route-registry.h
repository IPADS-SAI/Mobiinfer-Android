#pragma once

#include "server-http.h"

struct common_params;
struct server_models_routes;
struct server_routes;
struct server_tools;

// Wrap a route handler so uncaught exceptions are translated into standard
// JSON error responses (400 for std::invalid_argument, 500 otherwise).
server_http_context::handler_t server_wrap_route_exceptions(server_http_context::handler_t func);

// Rewire single-model route handlers to proxy through router-mode model
// instances and register router-specific /models/load and /models/unload routes.
void server_wire_router_proxies(
        server_routes & routes,
        server_models_routes & models_routes,
        server_http_context & ctx_http);

// Register all HTTP API routes (OpenAI, Anthropic, embeddings/rerank/tokenize,
// slots, LoRA, GCP Vertex compat, optional CORS proxy, and optional tools).
// Returns false if optional built-in tool setup fails.
bool server_register_http_routes(
        const common_params & params,
        const server_routes & routes,
        server_tools & tools,
        server_http_context & ctx_http);
