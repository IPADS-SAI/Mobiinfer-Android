#include "../src/llama-qwen4-kv-streamer.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#    include <sys/resource.h>
#    include <signal.h>
#endif

namespace {

bool check(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
    }
    return condition;
}

} // namespace

int main() {
#if !defined(__linux__) && !defined(__ANDROID__)
    std::puts("SKIP: reset failure injection requires POSIX RLIMIT_FSIZE");
    return 0;
#else
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path backing = fs::temp_directory_path(ec) /
        ("llama_qwen4_kv_streamer_reset_" + std::to_string((long long) std::rand()) + ".bin");
    fs::remove(backing, ec);

    llama_qwen4_kv_streamer::config cfg;
    cfg.n_fa_layers        = 1;
    cfg.n_ctx_max          = 64;
    cfg.k_row_bytes        = 1;
    cfg.v_row_bytes        = 1;
    cfg.idx_row_bytes      = 0;
    cfg.n_slots            = 2;
    cfg.n_io_threads       = 1;
    cfg.o_direct           = 0;
    cfg.interleave_kv      = 1;
    cfg.block_tokens       = 64;
    cfg.backing_path       = backing.string();
    cfg.unlink_on_close    = true;

    llama_qwen4_kv_streamer streamer(cfg);
    const std::vector<uint8_t> k(1, 0x11);
    const std::vector<uint8_t> v(1, 0x22);
    streamer.write_tokens(0, 0, 1, k.data(), v.data());

    struct rlimit old_limit {};
    if (!check(::getrlimit(RLIMIT_FSIZE, &old_limit) == 0, "read RLIMIT_FSIZE")) {
        return 1;
    }
    struct rlimit fail_limit = old_limit;
    fail_limit.rlim_cur = 1;
    struct sigaction old_sigxfsz {};
    struct sigaction ignore_sigxfsz {};
    ignore_sigxfsz.sa_handler = SIG_IGN;
    sigemptyset(&ignore_sigxfsz.sa_mask);
    if (!check(::sigaction(SIGXFSZ, &ignore_sigxfsz, &old_sigxfsz) == 0,
               "ignore SIGXFSZ during failure injection")) {
        return 1;
    }
    if (!check(::setrlimit(RLIMIT_FSIZE, &fail_limit) == 0, "set RLIMIT_FSIZE failure injection")) {
        ::sigaction(SIGXFSZ, &old_sigxfsz, nullptr);
        return 1;
    }

    bool reset_failed = false;
    try {
        streamer.reset_backing_storage();
    } catch (const std::exception &) {
        reset_failed = true;
    }
    const bool restored_limit = ::setrlimit(RLIMIT_FSIZE, &old_limit) == 0;
    const bool restored_signal = ::sigaction(SIGXFSZ, &old_sigxfsz, nullptr) == 0;

    bool write_rejected = false;
    try {
        streamer.write_tokens(0, 1, 1, k.data(), v.data());
    } catch (const std::exception &) {
        write_rejected = true;
    }

    bool prefetch_rejected = false;
    try {
        streamer.prefetch_layer_async(0, 1);
    } catch (const std::exception &) {
        prefetch_rejected = true;
    }

    bool ok = true;
    ok &= check(reset_failed, "reset reports the injected second ftruncate failure");
    ok &= check(restored_limit, "restore RLIMIT_FSIZE");
    ok &= check(restored_signal, "restore SIGXFSZ handler");
    ok &= check(write_rejected, "write refuses a failed backing store");
    ok &= check(prefetch_rejected, "prefetch refuses a failed backing store");
    return ok ? 0 : 1;
#endif
}
