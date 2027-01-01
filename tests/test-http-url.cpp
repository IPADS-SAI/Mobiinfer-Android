#include "http.h"

#include <iostream>
#include <vector>

// Parse and construct the actual HTTP client without opening a connection.
struct example {
    const char * url;
    const char * host;
    int          port;
    const char * path;
    const char * user;
    const char * password;
};

int main() {
    const std::vector<example> cases = {
        {"http://192.0.2.10:8080/images/icon@2x.png", "192.0.2.10", 8080, "/images/icon@2x.png", "", ""},
        {"http://192.0.2.10/image.png?owner=user@example.com", "192.0.2.10", 80, "/image.png?owner=user@example.com", "", ""},
        {"http://user:pass@192.0.2.10:8080/icon@2x.png", "192.0.2.10", 8080, "/icon@2x.png", "user", "pass"},
        {"http://192.0.2.10:8080/image.png", "192.0.2.10", 8080, "/image.png", "", ""},
        {"http://[::1]:8080/image.png", "[::1]", 8080, "/image.png", "", ""},
        {"http://[2001:db8::1]/image.png", "[2001:db8::1]", 80, "/image.png", "", ""},
        {"http://192.0.2.10?owner=user@example.com", "192.0.2.10", 80, "/?owner=user@example.com", "", ""},
        {"http://192.0.2.10/image.png#user@example.com", "192.0.2.10", 80, "/image.png", "", ""},
        {"http://user:pass@192.0.2.10", "192.0.2.10", 80, "/", "user", "pass"},
        {"http://user:pass@[::1]:8080/icon@2x.png", "[::1]", 8080, "/icon@2x.png", "user", "pass"},
    };
    int failures = 0;
    for (const auto & ex : cases) {
        try {
            auto client = common_http_client(ex.url);
            const auto & p = client.second;
            bool ok = p.host == ex.host && p.port == ex.port && p.path == ex.path &&
                      p.user == ex.user && p.password == ex.password;
            std::string client_host(ex.host);
            if (client_host.front() == '[') {
                client_host = client_host.substr(1, client_host.size() - 2);
            }
            ok = ok && client.first.host() == client_host && client.first.port() == ex.port;
            std::cout << (ok ? "PASS" : "FAIL") << " " << ex.url << " -> host=" << p.host << " port=" << p.port
                      << " path=" << p.path << "\n";
            failures += !ok;
        } catch (const std::exception & e) {
            ++failures;
            std::cout << "FAIL " << ex.url << " -> exception: " << e.what() << "\n";
        }
    }

    // Parser only (no client): compatibility with URLs that already worked.
    struct parsed { const char * url; const char * host; int port; const char * path; };
    const std::vector<parsed> parse_cases = {
        {"https://huggingface.co/org/repo/resolve/main/model.gguf?download=true", "huggingface.co", 443,
         "/org/repo/resolve/main/model.gguf?download=true"},
        {"https://example.com:8443/a%40b%2Fc%23d", "example.com", 8443, "/a%40b%2Fc%23d"},
        {"http://192.0.2.10/a?q=1#frag", "192.0.2.10", 80, "/a?q=1"},
        {"http://192.0.2.10#frag", "192.0.2.10", 80, "/"},
        {"https://[::1]/x", "[::1]", 443, "/x"},
        {"http://192.0.2.10:000080/a", "192.0.2.10", 80, "/a"},
        {"http://192.0.2.10:065535/a", "192.0.2.10", 65535, "/a"},
        {"https://example.com:000443/a", "example.com", 443, "/a"},
        {"http://[::1]:000080/a", "[::1]", 80, "/a"},
    };
    for (const auto & ex : parse_cases) {
        try {
            const auto p = common_http_parse_url(ex.url);
            const bool ok = p.host == ex.host && p.port == ex.port && p.path == ex.path;
            std::cout << (ok ? "PASS" : "FAIL") << " parse " << ex.url << " -> host=" << p.host << " port=" << p.port
                      << " path=" << p.path << "\n";
            failures += !ok;
        } catch (const std::exception & e) {
            ++failures;
            std::cout << "FAIL parse " << ex.url << " -> exception: " << e.what() << "\n";
        }
    }

    // Invalid authorities must be rejected with an exception, never reach an invalid
    // httplib client (which would be dereferenced) or silently pick another host.
    const std::vector<const char *> invalid = {
        "http://192.0.2.10:0/a", "http://192.0.2.10:65536/a", "http://192.0.2.10:-1/a",
        "http://192.0.2.10:80x/a", "http://192.0.2.10:/a", "http://192.0.2.10:0000/a", "http://192.0.2.10:0065536/a",
        "http://[::1]:0/a", "http://[::1]:65536/a", "http://[::1]:-1/a", "http://[::1]:/a", "http://[::1]:80x/a",
        "http://[::1/a", "http://[::1]x/a", "http://[]/a",
        "http://[::ffff:127.0.0.1]:8080/a", "http://[fe80::1%25lo]:8080/a",
    };
    for (const char * url : invalid) {
        bool threw = false;
        try {
            (void) common_http_client(url);
        } catch (const std::exception &) {
            threw = true;
        }
        std::cout << (threw ? "PASS" : "FAIL") << " reject " << url << "\n";
        failures += !threw;
    }
    return failures ? 1 : 0;
}
