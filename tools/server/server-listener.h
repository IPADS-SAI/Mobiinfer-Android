#pragma once

#include "common.h"
#include "httplib.h"
#include "log.h"

#include <memory>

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
        return server;
#else
        LOG_ERR("TLS/SSL was requested, but OpenSSL support is not enabled in this build\n");
        return nullptr;
#endif
    }
    return std::make_unique<httplib::Server>();
}
