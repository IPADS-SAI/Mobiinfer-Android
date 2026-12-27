#pragma once

#include "common.h"
#include "httplib.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <exception>
#include <memory>
#include <string>

inline void configure_http_server_safety(httplib::Server & svr, const common_params & params) {
    svr.set_exception_handler([](const httplib::Request &, httplib::Response & res, const std::exception_ptr & ep) {
        int status = 500;
        std::string type = "server_error";
        std::string message = "Unknown Exception";

        try {
            if (ep) {
                std::rethrow_exception(ep);
            }
        } catch (const nlohmann::json::exception & e) {
            status = 400;
            type = "invalid_request_error";
            message = e.what();
        } catch (const std::exception & e) {
            message = e.what();
        } catch (...) {
            message = "Unknown Exception";
        }

        try {
            nlohmann::json err = {{"error", {{"message", message}, {"type", type}}}};
            res.status = status;
            res.set_content(err.dump(), "application/json");
        } catch (...) {
            res.status = 500;
            res.set_content("{\"error\":{\"message\":\"Internal server error\",\"type\":\"server_error\"}}",
                            "application/json");
        }
        LOG_WRN("HTTP handler exception (%d %s): %s\n", status, type.c_str(), message.c_str());
    });

    svr.set_error_handler([](const httplib::Request &, httplib::Response & res) {
        if (res.status == 404 && res.body.empty()) {
            res.set_content("{\"error\":{\"message\":\"File Not Found\",\"type\":\"not_found_error\"}}",
                            "application/json");
        }
    });

    if (params.timeout_read > 0) {
        svr.set_read_timeout(params.timeout_read);
    }
    if (params.timeout_write > 0) {
        svr.set_write_timeout(params.timeout_write);
    }
}

inline std::unique_ptr<httplib::Server> create_http_server(const common_params & params) {
    const bool has_ssl_cert = !params.ssl_file_cert.empty();
    const bool has_ssl_key  = !params.ssl_file_key.empty();
    if (has_ssl_cert != has_ssl_key) {
        LOG_ERR("Both SSL cert and key files must be specified\n");
        return nullptr;
    }
    if (has_ssl_cert) {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        auto server = std::make_unique<httplib::SSLServer>(
            params.ssl_file_cert.c_str(), params.ssl_file_key.c_str());
        if (!server->is_valid()) {
            LOG_ERR("Failed to initialize SSL server with cert '%s' and key '%s'\n",
                    params.ssl_file_cert.c_str(), params.ssl_file_key.c_str());
            return nullptr;
        }
        configure_http_server_safety(*server, params);
        return server;
#else
        LOG_ERR("TLS/SSL was requested, but OpenSSL support is not enabled in this build\n");
        return nullptr;
#endif
    }
    auto server = std::make_unique<httplib::Server>();
    configure_http_server_safety(*server, params);
    return server;
}
