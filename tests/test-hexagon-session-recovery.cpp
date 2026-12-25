// Real-silicon Hexagon HTP in-process fault-injection & reload recovery test.
//
// Zero model files required: allocates tiny F32 tensors on HTP0 and runs tiny
// GGML_OP_ADD graphs directly on Snapdragon Hexagon HTP to verify:
//   Phase 1 (Baseline Healthy):
//     Init HTP0, allocate a persistent "model weight" buffer kept alive across
//     Phases 1-3, run ADD graph, verify GGML_STATUS_SUCCESS + exact (a + b).
//   Phase 2 (Fault Injection & PR #469 Stickiness):
//     Arm one-shot non-fatal DSP error (HTP_STATUS_VTCM_TOO_SMALL = 5), run
//     graph -> assert failure; verify post-report synchronize() does not abort;
//     run a SECOND graph on the SAME backend -> assert sticky GGML_STATUS_FAILED.
//   Phase 3 (In-Process Unload & Reload Recovery - PR #544):
//     Free poisoned backend while keeping the persistent weight buffer alive
//     (matching 8K/16K -> 4K context reload), re-init HTP0 in the SAME process,
//     run ADD graph against the persistent weight buffer -> assert
//     GGML_STATUS_SUCCESS + exact (a + b).
//   Phase 4 (GGML_HEXAGON_PROFILE=1 Zero-UAF Regression - PR #544 P0 #3):
//     Run in one process with GGML_HEXAGON_PROFILE=1, GGML_HEXAGON_OPBATCH=1,
//     and env-driven GGML_HEXAGON_TEST_INJECT_ERROR_ONCE=5; submit 3 pipelined
//     batches so batch #1 fails and leaves batches #2-#3 unread in dspqueue with
//     op_cache holding raw ggml_tensor* pointers; free the ggml_context BEFORE
//     ggml_backend_free() (exact ~llama_context() destruction order), churn heap
//     memory, then free backend, reload HTP0 in-process, and verify clean
//     recovery + exact (a + b).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;
#endif

namespace {

constexpr int64_t  kNumElems                = 64;
constexpr uint32_t kHtpStatusOk             = 1u;
constexpr uint32_t kHtpStatusVtcmTooSmall   = 5u;
constexpr uint32_t kHtpStatusMoeMiss        = 6u;

using test_inject_error_once_fn = bool (*)(uint32_t htp_status);

struct htp_handles {
    ggml_backend_dev_t                 dev          = nullptr;
    ggml_backend_reg_t                 reg          = nullptr;
    ggml_backend_synchronize_checked_t sync_checked = nullptr;
    test_inject_error_once_fn          inject_once  = nullptr;
};

bool init_htp_handles(htp_handles & out) {
    ggml_backend_load_all();
    out.dev = ggml_backend_dev_by_name("HTP0");
    if (!out.dev) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const char * name = d ? ggml_backend_dev_name(d) : nullptr;
            if (name && std::strstr(name, "HTP") != nullptr) {
                out.dev = d;
                break;
            }
        }
    }
    if (!out.dev) {
        std::fprintf(stderr, "FAIL: no HTP0 device found (loaded backends=%zu)\n", ggml_backend_reg_count());
        return false;
    }

    out.reg = ggml_backend_dev_backend_reg(out.dev);
    if (!out.reg) {
        std::fprintf(stderr, "FAIL: HTP0 has null backend registry\n");
        return false;
    }

    out.sync_checked = reinterpret_cast<ggml_backend_synchronize_checked_t>(
        ggml_backend_reg_get_proc_address(out.reg, "ggml_backend_synchronize_checked"));
    if (!out.sync_checked) {
        std::fprintf(stderr, "FAIL: ggml_backend_synchronize_checked proc unavailable on HTP0\n");
        return false;
    }

    out.inject_once = reinterpret_cast<test_inject_error_once_fn>(
        ggml_backend_reg_get_proc_address(out.reg, "ggml_backend_hexagon_test_inject_error_once"));
    if (!out.inject_once) {
        std::fprintf(stderr, "FAIL: ggml_backend_hexagon_test_inject_error_once proc unavailable "
                             "(build with LLAMA_BUILD_TESTS=ON or GGML_HEXAGON_ENABLE_TEST_PROCS=ON)\n");
        return false;
    }

    return true;
}

struct persistent_weight {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         t   = nullptr;
    std::vector<float>    values;

    bool init(ggml_backend_dev_t dev) {
        ggml_init_params params{};
        params.mem_size   = ggml_tensor_overhead() * 4 + 4096;
        params.mem_buffer = nullptr;
        params.no_alloc   = true;

        ctx = ggml_init(params);
        if (!ctx) {
            std::fprintf(stderr, "FAIL: ggml_init failed for persistent weight\n");
            return false;
        }
        t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kNumElems);
        ggml_set_name(t, "persistent_weight");

        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
        if (!buf) {
            std::fprintf(stderr, "FAIL: failed to allocate persistent weight buffer on HTP0\n");
            ggml_free(ctx);
            ctx = nullptr;
            t   = nullptr;
            return false;
        }

        values.resize(kNumElems);
        for (int64_t i = 0; i < kNumElems; ++i) {
            values[(size_t) i] = 1.5f + 0.25f * static_cast<float>(i);
        }
        ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(float));
        return true;
    }

    void destroy() {
        if (buf) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        t = nullptr;
    }
};

struct add_graph_bundle {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         in  = nullptr;
    ggml_tensor *         out = nullptr;
    ggml_cgraph *         gf  = nullptr;
    std::vector<float>    in_values;

    bool init(ggml_backend_t backend, ggml_tensor * weight, float base, float step) {
        ggml_init_params params{};
        params.mem_size   = ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 4096;
        params.mem_buffer = nullptr;
        params.no_alloc   = true;

        ctx = ggml_init(params);
        if (!ctx) {
            std::fprintf(stderr, "FAIL: ggml_init failed for add graph\n");
            return false;
        }

        in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kNumElems);
        ggml_set_name(in, "add_in");

        out = ggml_add(ctx, weight, in);
        ggml_set_name(out, "add_out");

        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            std::fprintf(stderr, "FAIL: ggml_backend_alloc_ctx_tensors failed\n");
            ggml_free(ctx);
            ctx = nullptr;
            in  = nullptr;
            out = nullptr;
            gf  = nullptr;
            return false;
        }

        in_values.resize(kNumElems);
        for (int64_t i = 0; i < kNumElems; ++i) {
            in_values[(size_t) i] = base + step * static_cast<float>(i);
        }
        ggml_backend_tensor_set(in, in_values.data(), 0, in_values.size() * sizeof(float));
        return true;
    }

    bool verify_output(const std::vector<float> & weight_vals, const char * tag) const {
        std::vector<float> got(kNumElems, 0.0f);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        for (int64_t i = 0; i < kNumElems; ++i) {
            const float expected = weight_vals[(size_t) i] + in_values[(size_t) i];
            const float diff     = std::fabs(got[(size_t) i] - expected);
            if (!std::isfinite(got[(size_t) i]) || diff > 1e-5f) {
                std::fprintf(stderr, "FAIL [%s]: mismatch at [%lld] got=%g expected=%g diff=%g\n",
                             tag, (long long) i, (double) got[(size_t) i], (double) expected, (double) diff);
                return false;
            }
        }
        return true;
    }

    void destroy_ctx_only() {
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
            in  = nullptr;
            out = nullptr;
            gf  = nullptr;
        }
    }

    void destroy_buf_only() {
        if (buf) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
    }

    void destroy() {
        destroy_buf_only();
        destroy_ctx_only();
    }
};

int run_phases_1_to_3() {
    htp_handles h{};
    if (!init_htp_handles(h)) {
        return 1;
    }

    std::printf("[info] device=%s (%s)\n",
                ggml_backend_dev_name(h.dev), ggml_backend_dev_description(h.dev));

    // Validate fault-injection hook rejects invalid status codes.
    if (h.inject_once(kHtpStatusOk) || h.inject_once(kHtpStatusMoeMiss) || h.inject_once(16u)) {
        std::fprintf(stderr, "FAIL: inject_once accepted invalid HTP status code\n");
        return 1;
    }

    // ---- Phase 1: Baseline Healthy (with persistent weight buffer) ----
    ggml_backend_t htp = ggml_backend_dev_init(h.dev, nullptr);
    if (!htp) {
        std::fprintf(stderr, "FAIL [Phase 1]: ggml_backend_dev_init(HTP0) failed\n");
        return 1;
    }

    persistent_weight weight{};
    if (!weight.init(h.dev)) {
        ggml_backend_free(htp);
        return 1;
    }

    {
        add_graph_bundle g1{};
        if (!g1.init(htp, weight.t, 10.0f, -0.5f)) {
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        const ggml_status st = ggml_backend_graph_compute(htp, g1.gf);
        const bool synced    = h.sync_checked(htp);
        if (st != GGML_STATUS_SUCCESS || !synced) {
            std::fprintf(stderr, "FAIL [Phase 1]: baseline ADD failed (status=%d synced=%d)\n",
                         (int) st, (int) synced);
            g1.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        if (!g1.verify_output(weight.values, "Phase 1")) {
            g1.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        g1.destroy();
    }
    std::printf("PASS [Phase 1]: baseline healthy ADD + persistent weight buffer verified\n");

    // ---- Phase 2: Fault Injection & PR #469 Stickiness ----
    if (!h.inject_once(kHtpStatusVtcmTooSmall)) {
        std::fprintf(stderr, "FAIL [Phase 2]: failed to arm HTP_STATUS_VTCM_TOO_SMALL\n");
        weight.destroy();
        ggml_backend_free(htp);
        return 1;
    }

    {
        add_graph_bundle g2a{};
        add_graph_bundle g2b{};
        if (!g2a.init(htp, weight.t, 2.0f, 0.125f) ||
            !g2b.init(htp, weight.t, -4.0f, 0.25f)) {
            g2a.destroy();
            g2b.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }

        const ggml_status st1 = ggml_backend_graph_compute(htp, g2a.gf);
        const bool synced1    = h.sync_checked(htp);
        if (st1 != GGML_STATUS_FAILED || synced1) {
            std::fprintf(stderr, "FAIL [Phase 2]: injected non-fatal error not surfaced as FAILED (st1=%d synced1=%d)\n",
                         (int) st1, (int) synced1);
            g2a.destroy();
            g2b.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }

        // Cleanup synchronize() after sync_error_reported must NOT GGML_ABORT (PR #544).
        ggml_backend_synchronize(htp);

        // Second graph on the SAME poisoned backend MUST stay sticky-failed (PR #469 invariant).
        const ggml_status st2 = ggml_backend_graph_compute(htp, g2b.gf);
        const bool synced2    = h.sync_checked(htp);
        if (st2 != GGML_STATUS_FAILED || synced2) {
            std::fprintf(stderr, "FAIL [Phase 2]: PR #469 stickiness violated (st2=%d synced2=%d)\n",
                         (int) st2, (int) synced2);
            g2a.destroy();
            g2b.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }

        g2a.destroy();
        g2b.destroy();
    }
    std::printf("PASS [Phase 2]: one-shot fault injection + PR #469 sticky rejection verified\n");

    // ---- Phase 3: In-Process Unload & Reload Recovery (PR #544) ----
    // Free poisoned backend while keeping persistent weight buffer alive!
    ggml_backend_free(htp);
    htp = nullptr;

    htp = ggml_backend_dev_init(h.dev, nullptr);
    if (!htp) {
        std::fprintf(stderr, "FAIL [Phase 3]: in-process reload ggml_backend_dev_init(HTP0) failed\n");
        weight.destroy();
        return 1;
    }

    {
        add_graph_bundle g3{};
        if (!g3.init(htp, weight.t, -3.25f, 0.125f)) {
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        const ggml_status st3 = ggml_backend_graph_compute(htp, g3.gf);
        const bool synced3    = h.sync_checked(htp);
        if (st3 != GGML_STATUS_SUCCESS || !synced3) {
            std::fprintf(stderr, "FAIL [Phase 3]: reloaded HTP0 compute failed (status=%d synced=%d)\n",
                         (int) st3, (int) synced3);
            g3.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        if (!g3.verify_output(weight.values, "Phase 3")) {
            g3.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        g3.destroy();
    }

    ggml_backend_free(htp);
    weight.destroy();
    std::printf("PASS [Phase 3]: in-process unload/reload recovery with live weight buffer verified\n");
    return 0;
}

int run_phase_4_profile() {
    // Runs in a single process with GGML_HEXAGON_PROFILE=1, GGML_HEXAGON_OPBATCH=1,
    // and GGML_HEXAGON_TEST_INJECT_ERROR_ONCE=5 active from ggml_hexagon_init().
    const char * prof_env = std::getenv("GGML_HEXAGON_PROFILE");
    if (!prof_env || std::strcmp(prof_env, "1") != 0) {
        std::fprintf(stderr, "FAIL [Phase 4]: expected GGML_HEXAGON_PROFILE=1 in environment\n");
        return 1;
    }

    htp_handles h{};
    if (!init_htp_handles(h)) {
        return 1;
    }

    ggml_backend_t htp = ggml_backend_dev_init(h.dev, nullptr);
    if (!htp) {
        std::fprintf(stderr, "FAIL [Phase 4]: ggml_backend_dev_init(HTP0) failed\n");
        return 1;
    }

    persistent_weight weight{};
    if (!weight.init(h.dev)) {
        ggml_backend_free(htp);
        return 1;
    }

    // Submit 3 pipelined 1-op ADD batches (GGML_HEXAGON_OPBATCH=1) inside a
    // single ggml_context so op_cache[0..2] hold raw ggml_tensor* pointers.
    // Batch #1 trips the env-armed GGML_HEXAGON_TEST_INJECT_ERROR_ONCE=5 error,
    // leaving batches #2 and #3 unread in dspqueue when synchronize_checked()
    // returns false.
    add_graph_bundle g4a{};
    add_graph_bundle g4b{};
    add_graph_bundle g4c{};
    add_graph_bundle g4_sticky{};
    if (!g4a.init(htp, weight.t, 1.0f, 0.5f) ||
        !g4b.init(htp, weight.t, 2.0f, 0.5f) ||
        !g4c.init(htp, weight.t, 3.0f, 0.5f) ||
        !g4_sticky.init(htp, weight.t, 4.0f, 0.5f)) {
        g4a.destroy();
        g4b.destroy();
        g4c.destroy();
        g4_sticky.destroy();
        weight.destroy();
        ggml_backend_free(htp);
        return 1;
    }

    // Submit 3 pipelined 1-op ADD batches asynchronously (GGML_HEXAGON_OPBATCH=1,
    // GGML_HEXAGON_OPQUEUE=8) so batches #1 and #2 enter dspqueue during async
    // submission and batch #3 is flushed at sync_checked(). Batch #1 trips the
    // env-armed GGML_HEXAGON_TEST_INJECT_ERROR_ONCE=5 error, causing flush_pending()
    // to break early and leave batches #2 and #3 unread in dspqueue with raw
    // ggml_tensor* pointers cached in op_cache[1..2].
    const ggml_status st_a = ggml_backend_graph_compute_async(htp, g4a.gf);
    const ggml_status st_b = ggml_backend_graph_compute_async(htp, g4b.gf);
    const ggml_status st_c = ggml_backend_graph_compute_async(htp, g4c.gf);
    if (st_a != GGML_STATUS_SUCCESS || st_b != GGML_STATUS_SUCCESS || st_c != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [Phase 4]: async 3-batch pipelining failed before sync (st=%d,%d,%d)\n",
                     (int) st_a, (int) st_b, (int) st_c);
        g4a.destroy();
        g4b.destroy();
        g4c.destroy();
        g4_sticky.destroy();
        weight.destroy();
        ggml_backend_free(htp);
        return 1;
    }
    const bool synced_fail = h.sync_checked(htp);
    if (synced_fail) {
        std::fprintf(stderr, "FAIL [Phase 4]: env-armed GGML_HEXAGON_TEST_INJECT_ERROR_ONCE did not fire on sync\n");
        g4a.destroy();
        g4b.destroy();
        g4c.destroy();
        g4_sticky.destroy();
        weight.destroy();
        ggml_backend_free(htp);
        return 1;
    }

    // Confirm stickiness while poisoned backend is still alive.
    const ggml_status st_sticky = ggml_backend_graph_compute(htp, g4_sticky.gf);
    if (st_sticky != GGML_STATUS_FAILED || h.sync_checked(htp)) {
        std::fprintf(stderr, "FAIL [Phase 4]: sticky failure violated under GGML_HEXAGON_PROFILE=1\n");
        g4a.destroy();
        g4b.destroy();
        g4c.destroy();
        g4_sticky.destroy();
        weight.destroy();
        ggml_backend_free(htp);
        return 1;
    }

    // Exact ~llama_context() destruction order (PR #544 P0 #3):
    // Free all ggml_context / ggml_tensor metadata BEFORE ggml_backend_free()
    // so op_cache[slot] pointers become dangling before drain_and_clear_nonfatal_error()
    // runs. Keep rpcmem buffers alive until after ggml_backend_free() drains DSP.
    g4a.destroy_ctx_only();
    g4b.destroy_ctx_only();
    g4c.destroy_ctx_only();
    g4_sticky.destroy_ctx_only();

    // Churn heap allocations to poison freed ggml_context memory aggressively.
    {
        std::vector<std::vector<uint8_t>> poison(64);
        for (auto & blk : poison) {
            blk.assign(8192, 0xDDu);
        }
        volatile uint8_t sink = poison[0][0];
        (void) sink;
    }

    // Teardown poisoned backend -> must clear op_cache without op_queue->pop()
    // (zero UAF) and drain unread batches #2 & #3 cleanly from dspqueue.
    ggml_backend_free(htp);
    htp = nullptr;

    // Now safe to free the failing turn's compute buffers (weight_buf stays alive!).
    g4a.destroy_buf_only();
    g4b.destroy_buf_only();
    g4c.destroy_buf_only();
    g4_sticky.destroy_buf_only();

    // Reload HTP0 in the SAME process and run a healthy ADD under GGML_HEXAGON_PROFILE=1.
    htp = ggml_backend_dev_init(h.dev, nullptr);
    if (!htp) {
        std::fprintf(stderr, "FAIL [Phase 4]: reloaded ggml_backend_dev_init(HTP0) failed\n");
        weight.destroy();
        return 1;
    }

    {
        add_graph_bundle g4_ok{};
        if (!g4_ok.init(htp, weight.t, 7.5f, 0.125f)) {
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        const ggml_status st_ok = ggml_backend_graph_compute(htp, g4_ok.gf);
        const bool synced_ok    = h.sync_checked(htp);
        if (st_ok != GGML_STATUS_SUCCESS || !synced_ok) {
            std::fprintf(stderr, "FAIL [Phase 4]: post-reload ADD under PROFILE=1 failed (st=%d synced=%d)\n",
                         (int) st_ok, (int) synced_ok);
            g4_ok.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        if (!g4_ok.verify_output(weight.values, "Phase 4")) {
            g4_ok.destroy();
            weight.destroy();
            ggml_backend_free(htp);
            return 1;
        }
        g4_ok.destroy();
    }

    ggml_backend_free(htp);
    weight.destroy();
    std::printf("PASS [Phase 4]: GGML_HEXAGON_PROFILE=1 unread-drain zero-UAF & reload recovery verified\n");
    return 0;
}

#if !defined(_WIN32)
std::string resolve_self_exe(const char * argv0) {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::string(buf);
    }
    return argv0 ? std::string(argv0) : std::string();
}

int spawn_self_phase(
        const std::string & self_exe,
        const char * flag,
        const std::vector<std::pair<std::string, std::string>> & env_overrides,
        const std::vector<std::string> & env_unset) {
    // Build child envp without mutating parent environment (no setenv/unsetenv).
    std::vector<std::string> env_storage;
    if (environ) {
        for (char ** p = environ; *p; ++p) {
            std::string entry(*p);
            const size_t eq = entry.find('=');
            const std::string key = (eq == std::string::npos) ? entry : entry.substr(0, eq);
            bool skip = false;
            for (const auto & u : env_unset) {
                if (key == u) {
                    skip = true;
                    break;
                }
            }
            if (!skip) {
                for (const auto & kv : env_overrides) {
                    if (key == kv.first) {
                        skip = true;
                        break;
                    }
                }
            }
            if (!skip) {
                env_storage.push_back(std::move(entry));
            }
        }
    }
    for (const auto & kv : env_overrides) {
        env_storage.push_back(kv.first + "=" + kv.second);
    }

    std::vector<char *> envp;
    envp.reserve(env_storage.size() + 1);
    for (auto & s : env_storage) {
        envp.push_back(const_cast<char *>(s.c_str()));
    }
    envp.push_back(nullptr);

    std::string arg0 = self_exe;
    std::string arg1 = flag;
    char * argv_child[] = {
        const_cast<char *>(arg0.c_str()),
        const_cast<char *>(arg1.c_str()),
        nullptr,
    };

    // Parent has NOT initialized ggml/FastRPC yet, so fork+execve is single-threaded and safe.
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid < 0) {
        std::perror("fork");
        return 1;
    }
    if (pid == 0) {
        execve(self_exe.c_str(), argv_child, envp.data());
        std::perror("execve");
        _exit(127);
    }

    int status = 0;
    pid_t w = -1;
    do {
        w = waitpid(pid, &status, 0);
    } while (w < 0 && errno == EINTR);
    if (w < 0) {
        std::perror("waitpid");
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr, "FAIL: child %s exited abnormally (status=0x%x)\n", flag, status);
        return 1;
    }
    return 0;
}
#endif

} // namespace

int main(int argc, char ** argv) {
    const auto t0 = std::chrono::steady_clock::now();

    if (argc == 2 && std::strcmp(argv[1], "--phases-1-3") == 0) {
        return run_phases_1_to_3();
    }
    if (argc == 2 && std::strcmp(argv[1], "--phase-4-profile") == 0) {
        return run_phase_4_profile();
    }

#if defined(_WIN32)
    return run_phases_1_to_3();
#else
    const std::string self_exe = resolve_self_exe(argc > 0 ? argv[0] : nullptr);
    if (self_exe.empty()) {
        std::fprintf(stderr, "FAIL: unable to resolve self executable path\n");
        return 1;
    }

    // Run Phases 1-3 inside ONE single process with default profiling off (compiled batch cache active).
    if (spawn_self_phase(
            self_exe,
            "--phases-1-3",
            /*env_overrides=*/{},
            /*env_unset=*/{
                "GGML_HEXAGON_PROFILE",
                "GGML_HEXAGON_OPBATCH",
                "GGML_HEXAGON_OPQUEUE",
                "GGML_HEXAGON_TEST_INJECT_ERROR_ONCE",
            }) != 0) {
        return 1;
    }

    // Run Phase 4 inside ONE single process with GGML_HEXAGON_PROFILE=1, GGML_HEXAGON_OPBATCH=1,
    // GGML_HEXAGON_OPQUEUE=8 (preventing inherited OPQUEUE=1 from draining synchronously), and
    // env-driven GGML_HEXAGON_TEST_INJECT_ERROR_ONCE=5.
    if (spawn_self_phase(
            self_exe,
            "--phase-4-profile",
            /*env_overrides=*/{
                { "GGML_HEXAGON_PROFILE", "1" },
                { "GGML_HEXAGON_OPBATCH", "1" },
                { "GGML_HEXAGON_OPQUEUE", "8" },
                { "GGML_HEXAGON_TEST_INJECT_ERROR_ONCE", "5" },
            },
            /*env_unset=*/{}) != 0) {
        return 1;
    }

    const double wall_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("ALL 4 PHASES PASSED (wall=%.2fs)\n", wall_s);
    return 0;
#endif
}
