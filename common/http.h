#pragma once

#include <cpp-httplib/httplib.h>

struct common_http_url {
    std::string scheme;
    std::string user;
    std::string password;
    std::string host;
    int port;
    std::string path;
};

static common_http_url common_http_parse_url(const std::string & url) {
    common_http_url parts;
    auto scheme_end = url.find("://");

    if (scheme_end == std::string::npos) {
        throw std::runtime_error("invalid URL: no scheme");
    }
    parts.scheme = url.substr(0, scheme_end);

    if (parts.scheme != "http" && parts.scheme != "https") {
        throw std::runtime_error("unsupported URL scheme: " + parts.scheme);
    }

    auto rest = url.substr(scheme_end + 3);
    // Only the authority can contain userinfo. An '@' in an image path or
    // query must not change the destination host or become Basic auth.
    auto authority_end = rest.find_first_of("/?#");
    parts.path = authority_end == std::string::npos ? "/" : rest.substr(authority_end);
    if (parts.path.front() != '/') {
        parts.path.insert(0, "/");
    }
    parts.path = parts.path.substr(0, parts.path.find('#'));
    rest = rest.substr(0, authority_end);
    auto at_pos = rest.find('@');

    if (at_pos != std::string::npos) {
        auto auth = rest.substr(0, at_pos);
        auto colon_pos = auth.find(':');
        if (colon_pos != std::string::npos) {
            parts.user = auth.substr(0, colon_pos);
            parts.password = auth.substr(colon_pos + 1);
        } else {
            parts.user = auth;
        }
        rest = rest.substr(at_pos + 1);
    }

    parts.host = rest;
    auto colon_pos = parts.host.find(':');
    if (!parts.host.empty() && parts.host.front() == '[') {
        const auto close = parts.host.find(']');
        if (close == std::string::npos ||
                (close + 1 < parts.host.size() && parts.host[close + 1] != ':')) {
            throw std::runtime_error("invalid URL: malformed IPv6 authority");
        }
        // cpp-httplib only accepts hex digits and ':' inside brackets; anything else
        // (IPv4-mapped forms, zone ids) would silently yield a wrong host.
        if (close == 1 || parts.host.find_first_not_of("0123456789abcdefABCDEF:", 1) != close) {
            throw std::runtime_error("unsupported IPv6 URL authority: " + parts.host);
        }
        colon_pos = parts.host.find(':', close + 1);
    }

    if (colon_pos != std::string::npos) {
        const auto port_str = parts.host.substr(colon_pos + 1);
        const auto significant = port_str.find_first_not_of('0');
        if (port_str.empty() || port_str.find_first_not_of("0123456789") != std::string::npos ||
                (significant != std::string::npos && port_str.size() - significant > 5)) {
            throw std::runtime_error("invalid URL port: " + port_str);
        }
        parts.port = significant == std::string::npos ? 0 : std::stoi(port_str.substr(significant));
        if (parts.port < 1 || parts.port > 65535) {
            throw std::runtime_error("invalid URL port: " + port_str);
        }
        parts.host = parts.host.substr(0, colon_pos);
    } else if (parts.scheme == "http") {
        parts.port = 80;
    } else if (parts.scheme == "https") {
        parts.port = 443;
    } else {
        throw std::runtime_error("unsupported URL scheme: " + parts.scheme);
    }

    return parts;
}

static std::pair<httplib::Client, common_http_url> common_http_client(const std::string & url) {
    common_http_url parts = common_http_parse_url(url);

    if (parts.host.empty()) {
        throw std::runtime_error("error: invalid URL format");
    }

#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
    if (parts.scheme == "https") {
        throw std::runtime_error(
            "HTTPS is not supported. Please rebuild with one of:\n"
            "  -DLLAMA_BUILD_BORINGSSL=ON\n"
            "  -DLLAMA_BUILD_LIBRESSL=ON\n"
            "  -DLLAMA_OPENSSL=ON (default, requires OpenSSL dev files installed)"
        );
    }
#endif

    httplib::Client cli(parts.scheme + "://" + parts.host + ":" + std::to_string(parts.port));
    if (!cli.is_valid()) {
        // an invalid client has no implementation; configuring it would crash
        throw std::runtime_error("error: invalid URL: " + url);
    }

    if (!parts.user.empty()) {
        cli.set_basic_auth(parts.user, parts.password);
    }

    cli.set_follow_location(true);

    return { std::move(cli), std::move(parts) };
}

static std::string common_http_show_masked_url(const common_http_url & parts) {
    return parts.scheme + "://" + (parts.user.empty() ? "" : "****:****@") + parts.host + parts.path;
}
