// T0041 / B04+B11 / C01+C17: scheduler submission-failure recovery on the
// production MoE decode path.
//
// Standalone build/run from the repository root against a production libllama
// (no shared CMake/build-file edits):
//   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -rdynamic -Iinclude -Iggml/include tests/test-moe-graph-recovery-scheduler-failure.cpp -L"$LLAMA_LIB_DIR" -Wl,-rpath,"$LLAMA_LIB_DIR" -lllama -lggml -lggml-base -ldl -o "$OUT/test-moe-graph-recovery-scheduler-failure"
//   LD_LIBRARY_PATH="$LLAMA_LIB_DIR" "$OUT/test-moe-graph-recovery-scheduler-failure" <model.gguf> <experts_dir>
// The same executable also accepts MOE_PROD_DECODE_MODEL /
// MOE_PROD_DECODE_EXPERTS when no positional arguments are given. Missing
// fixture files are reported explicitly and skipped with exit code 77.
//
// The only interposed operation is the scheduler submission boundary. A real
// failure must reach the caller, preserve the committed prefix, and permit
// the same request to finish after the injection is disarmed.
// Link with -rdynamic and -ldl so the test can inject that boundary.
// Other cleanup is observed through public state and the successful retry.
//
// Parameters and fixture match T0006: qwen3moe 32-token fixture, prompt [1,2],
// four greedy steps, LLAMA_MOE_DECODE_WINDOW=0, LOOKAHEAD_PREFETCH=0,
// IO_THREADS=2, SHARED_DECODE=0, n_ctx=64, n_batch/n_ubatch=4, n_threads=2,
// n_gpu_layers=0, load_mode=NONE, use_mmap=false, moe_slot_bank=4.

#include "test-moe-recovery-common.h"
#include "llama.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
extern char ** environ;
#endif

namespace {

using namespace moe_test;

constexpr int kSkipReturnCode = 77;

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

std::atomic<bool> g_arm_sched_fail{false};
std::atomic<int> g_fail_calls{0};
std::atomic<int> g_real_sched_calls{0};
std::atomic<int> g_interpose_errors{0};
int g_fail_status = 0;

template <typename Fn>
Fn load_next_symbol(const char * name) {
    void * sym = dlsym(RTLD_NEXT, name);
    Fn fn = nullptr;
    static_assert(sizeof(fn) == sizeof(sym), "function and data pointers differ in size");
    std::memcpy(&fn, &sym, sizeof(fn));
    return fn;
}

struct AbortState {
    std::atomic<int> calls{0};
    std::atomic<bool> abort{false};
};

bool user_abort_callback(void * data) {
    auto * state = static_cast<AbortState *>(data);
    state->calls.fetch_add(1, std::memory_order_relaxed);
    return state->abort.load(std::memory_order_relaxed);
}

void clear_moe_env() {
#ifndef _WIN32
    std::vector<std::string> names;
    for (char ** e = environ; e && *e; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (!eq) {
            continue;
        }
        const size_t n = static_cast<size_t>(eq - *e);
        if (n >= 10 && std::strncmp(*e, "LLAMA_MOE_", 10) == 0) {
            names.emplace_back(*e, n);
        } else if (n >= 5 && std::strncmp(*e, "Q4_IO_", 6) == 0) {
            names.emplace_back(*e, n);
        }
    }
    for (const auto & name : names) {
        unsetenv(name.c_str());
    }
#endif
}

struct MoECounters {
    int64_t unique = 0;
    int64_t miss = 0;
};

struct Snapshot {
    int64_t unique = 0;
    int64_t miss = 0;
    size_t pool_bytes = 0;
    size_t window_bytes = 0;
    int32_t window_width = 0;
    uint64_t window_generation = 0;
    llama_pos pos_max = -1;
    int abort_calls = 0;
};

Snapshot take_snapshot(const llama_context * ctx, const AbortState & abort_state) {
    Snapshot s;
    s.unique = llama_moe_total_unique(ctx);
    s.miss = llama_moe_total_miss(ctx);
    s.pool_bytes = llama_moe_pool_bytes(ctx);
    s.window_bytes = llama_moe_window_bytes(ctx);
    s.window_width = llama_moe_window_width(ctx);
    s.window_generation = llama_moe_window_generation(ctx);
    s.pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    s.abort_calls = abort_state.calls.load(std::memory_order_relaxed);
    return s;
}

bool snapshots_equal(const Snapshot & a, const Snapshot & b) {
    // Counters and allocator caches may change on a rejected request.
    return a.pos_max == b.pos_max && a.window_width == b.window_width;
}

void print_snapshot(const char * phase, const Snapshot & s) {
    std::printf("snapshot phase=%s unique=%lld miss=%lld pool_bytes=%zu window_bytes=%zu "
                "window_width=%d window_generation=%llu pos_max=%d abort_callback_calls=%d\n",
                phase,
                static_cast<long long>(s.unique),
                static_cast<long long>(s.miss),
                s.pool_bytes,
                s.window_bytes,
                s.window_width,
                static_cast<unsigned long long>(s.window_generation),
                static_cast<int>(s.pos_max),
                s.abort_calls);
}

} // namespace

// Test-only injection points. These definitions live in the test executable
// and preempt the shared-library definitions through ELF symbol lookup.
extern "C" enum ggml_status ggml_backend_sched_graph_compute_async(
        ggml_backend_sched_t sched,
        struct ggml_cgraph * graph) {
    using fn_t = enum ggml_status (*)(ggml_backend_sched_t, struct ggml_cgraph *);
    static fn_t real_fn = nullptr;
    if (real_fn == nullptr) {
        real_fn = load_next_symbol<fn_t>("ggml_backend_sched_graph_compute_async");
    }

    if (g_arm_sched_fail.exchange(false, std::memory_order_acq_rel)) {
        g_fail_calls.fetch_add(1, std::memory_order_relaxed);
        g_fail_status = static_cast<int>(GGML_STATUS_FAILED);
        return GGML_STATUS_FAILED;
    }

    if (real_fn == nullptr) {
        g_interpose_errors.fetch_add(1, std::memory_order_relaxed);
        return GGML_STATUS_FAILED;
    }
    g_real_sched_calls.fetch_add(1, std::memory_order_relaxed);
    return real_fn(sched, graph);
}

int main(int argc, char ** argv) {
    if (argc != 1 && argc != 3) {
        std::fprintf(stderr,
            "usage: %s [<model.gguf> <experts_dir>]\n"
            "  or set MOE_PROD_DECODE_MODEL / MOE_PROD_DECODE_EXPERTS\n",
            argc > 0 ? argv[0] : "test-moe-graph-recovery-scheduler-failure");
        return 2;
    }

    std::string model_path;
    std::string experts_path;
    if (argc == 3) {
        model_path = argv[1];
        experts_path = argv[2];
    } else {
        model_path = env_path("MOE_PROD_DECODE_MODEL");
        experts_path = env_path("MOE_PROD_DECODE_EXPERTS");
    }

    const std::string manifest_path = join_path(experts_path, "manifest.json");
    if (!path_is_file(model_path) ||
        !path_is_dir(experts_path) ||
        !path_is_file(manifest_path)) {
        std::fprintf(stderr,
            "SKIP: production MoE recovery fixture not available "
            "(model='%s' file=%d, experts='%s' dir=%d, manifest=%d)\n",
            model_path.c_str(), path_is_file(model_path) ? 1 : 0,
            experts_path.c_str(), path_is_dir(experts_path) ? 1 : 0,
            path_is_file(manifest_path) ? 1 : 0);
        return kSkipReturnCode;
    }

    // Fixed T0006 parameters; clear any inherited experimental MoE env first.
    clear_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
    setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);
    setenv("LLAMA_MOE_SHARED_DECODE", "0", 1);

    std::printf("fixture_model=%s\n", model_path.c_str());
    std::printf("fixture_experts=%s\n", experts_path.c_str());
    std::printf("params=decode_window=0 lookahead_prefetch=0 io_threads=2 shared_decode=0 "
                "n_ctx=64 n_batch=4 n_ubatch=4 n_threads=2 n_gpu_layers=0 load_mode=none "
                "use_mmap=false moe_slot_bank=4\n");
    std::printf("injection=sched_submit_fail_once via_test_executable_interposition\n");

    BackendGuard backend;

    const auto mparams = moe_test::cpu_model_params(experts_path.c_str());

    llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mparams));
    if (model.get() == nullptr) {
        std::fprintf(stderr, "error: failed to load model from %s\n", model_path.c_str());
        return 1;
    }

    auto cparams = moe_test::cpu_context_params();

    AbortState abort_state;
    cparams.abort_callback = user_abort_callback;
    cparams.abort_callback_data = &abort_state;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    if (ctx.get() == nullptr) {
        std::fprintf(stderr, "error: failed to initialize llama context\n");
        return 1;
    }

    const int32_t vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    if (vocab_size != 32) {
        std::fprintf(stderr, "error: expected a 32-token fixture vocabulary, got %d\n", vocab_size);
        return 1;
    }

    // Negative case: an empty batch must be rejected before the scheduler path
    // and must preserve the committed prefix and configured window width.
    {
        const Snapshot before = take_snapshot(ctx.get(), abort_state);
        llama_token dummy = 0;
        const llama_batch empty_batch = llama_batch_get_one(&dummy, 0);
        const int rc = llama_decode(ctx.get(), empty_batch);
        const Snapshot after = take_snapshot(ctx.get(), abort_state);
        std::printf("negative phase=empty_batch rc=%d\n", rc);
        CHECK(rc == -1);
        CHECK(snapshots_equal(before, after));
        CHECK(g_fail_calls.load(std::memory_order_relaxed) == 0);
    }

    llama_token prompt_tokens[] = { 1, 2 };
    const llama_token kExpectedTokens[] = { 16, 31, 31, 31, 31 };
    constexpr int kDecodeSteps = 4;
    std::vector<llama_token> generated_ids;
    generated_ids.reserve(kDecodeSteps + 1);

    MoECounters prev;
    {
        prev.unique = llama_moe_total_unique(ctx.get());
        prev.miss = llama_moe_total_miss(ctx.get());
        std::printf("slot_counters initial unique=%lld miss=%lld\n",
                static_cast<long long>(prev.unique), static_cast<long long>(prev.miss));
    }

    int rc = llama_decode(ctx.get(), llama_batch_get_one(prompt_tokens, 2));
    if (rc != 0) {
        std::fprintf(stderr, "error: initial llama_decode failed with rc=%d\n", rc);
        return 1;
    }
    {
        const Snapshot prompt_snap = take_snapshot(ctx.get(), abort_state);
        const int64_t du = prompt_snap.unique - prev.unique;
        const int64_t dm = prompt_snap.miss - prev.miss;
        std::printf("slot_counters phase=prompt delta_unique=%lld delta_miss=%lld\n",
                static_cast<long long>(du), static_cast<long long>(dm));
        CHECK(du > 0 && dm >= 0);
        CHECK(prompt_snap.pos_max == 1);
        prev.unique = prompt_snap.unique;
        prev.miss = prompt_snap.miss;
    }
    CHECK(g_real_sched_calls.load(std::memory_order_relaxed) > 0);
    CHECK(abort_state.calls.load(std::memory_order_relaxed) > 0);

    llama_token next_token = 0;
    if (!select_greedy_token(ctx.get(), vocab_size, next_token)) {
        return 1;
    }
    generated_ids.push_back(next_token);
    CHECK(next_token == kExpectedTokens[0]);

    // Step 0 establishes a committed prefix before the injected failure.
    {
        llama_token cur = next_token;
        const Snapshot before = take_snapshot(ctx.get(), abort_state);
        rc = llama_decode(ctx.get(), llama_batch_get_one(&cur, 1));
        if (rc != 0) {
            std::fprintf(stderr, "error: llama_decode failed at step 0 with rc=%d\n", rc);
            return 1;
        }
        const Snapshot after = take_snapshot(ctx.get(), abort_state);
        const int64_t du = after.unique - before.unique;
        const int64_t dm = after.miss - before.miss;
        std::printf("slot_counters phase=decode step=0 delta_unique=%lld delta_miss=%lld pos_max=%d\n",
                static_cast<long long>(du), static_cast<long long>(dm),
                static_cast<int>(after.pos_max));
        CHECK(du > 0 && dm >= 0);
        CHECK(after.pos_max == 2);
        CHECK(after.abort_calls > before.abort_calls);
        prev.unique = after.unique;
        prev.miss = after.miss;

        if (!select_greedy_token(ctx.get(), vocab_size, next_token)) {
            return 1;
        }
        generated_ids.push_back(next_token);
        CHECK(next_token == kExpectedTokens[1]);
    }

    // Injected scheduler submission failure for the next single-token request.
    llama_token failed_request_token = next_token;
    const Snapshot before_fail = take_snapshot(ctx.get(), abort_state);
    print_snapshot("before_failure", before_fail);

    std::printf("injection request=decode token=%d armed=1\n", failed_request_token);
    g_arm_sched_fail.store(true, std::memory_order_release);
    rc = llama_decode(ctx.get(), llama_batch_get_one(&failed_request_token, 1));
    g_arm_sched_fail.store(false, std::memory_order_release);

    const Snapshot after_fail = take_snapshot(ctx.get(), abort_state);
    print_snapshot("after_failure", after_fail);

    std::printf("failure rc=%d injected_status=%d fail_calls=%d\n",
            rc, g_fail_status, g_fail_calls.load(std::memory_order_relaxed));
    CHECK(rc == -3);
    CHECK(g_fail_status == static_cast<int>(GGML_STATUS_FAILED));
    CHECK(g_fail_calls.load(std::memory_order_relaxed) == 1);
    CHECK(snapshots_equal(before_fail, after_fail));

    // Rollback already restored the sequence to the committed prefix (pos 2).
    CHECK(after_fail.pos_max == before_fail.pos_max);
    CHECK(after_fail.pos_max == 2);

    // Revoke injection and retry the exact same request in the same process.
    std::printf("recovery phase=retry_after_disarm token=%d armed=0\n", failed_request_token);
    for (int step = 1; step < kDecodeSteps; ++step) {
        llama_token cur = next_token;
        const Snapshot before = take_snapshot(ctx.get(), abort_state);
        rc = llama_decode(ctx.get(), llama_batch_get_one(&cur, 1));
        if (rc != 0) {
            std::fprintf(stderr, "error: recovery llama_decode failed at step %d with rc=%d\n", step, rc);
            return 1;
        }
        const Snapshot after = take_snapshot(ctx.get(), abort_state);
        const int64_t du = after.unique - before.unique;
        const int64_t dm = after.miss - before.miss;
        std::printf("slot_counters phase=decode step=%d delta_unique=%lld delta_miss=%lld pos_max=%d\n",
                step,
                static_cast<long long>(du),
                static_cast<long long>(dm),
                static_cast<int>(after.pos_max));
        CHECK(du > 0 && dm >= 0);
        CHECK(after.pos_max == before.pos_max + 1);
        CHECK(after.abort_calls > before.abort_calls);
        prev.unique = after.unique;
        prev.miss = after.miss;

        if (!select_greedy_token(ctx.get(), vocab_size, next_token)) {
            return 1;
        }
        generated_ids.push_back(next_token);
        CHECK(next_token == kExpectedTokens[static_cast<size_t>(step) + 1]);
    }

    const Snapshot final_snap = take_snapshot(ctx.get(), abort_state);
    print_snapshot("final", final_snap);

    std::printf("tokens:");
    for (llama_token id : generated_ids) {
        std::printf(" %d", id);
    }
    std::printf("\n");

    CHECK(generated_ids.size() == sizeof(kExpectedTokens) / sizeof(kExpectedTokens[0]));
    if (generated_ids.size() == sizeof(kExpectedTokens) / sizeof(kExpectedTokens[0])) {
        for (size_t i = 0; i < generated_ids.size(); ++i) {
            CHECK(generated_ids[i] == kExpectedTokens[i]);
        }
    }
    CHECK(final_snap.unique > 0);
    CHECK(final_snap.miss >= 0);
    CHECK(final_snap.pos_max == 5);
    CHECK(final_snap.window_width == 0);
    CHECK(final_snap.window_bytes == 0);
    CHECK(final_snap.pool_bytes == 0);
    CHECK(final_snap.abort_calls > before_fail.abort_calls);
    CHECK(g_fail_calls.load(std::memory_order_relaxed) == 1);
    CHECK(g_interpose_errors.load(std::memory_order_relaxed) == 0);

    if (g_failures != 0) {
        std::fprintf(stderr, "RESULT: FAIL checks=%d failures=%d\n", g_checks, g_failures);
        return 1;
    }

    std::printf("RESULT: PASS checks=%d failures=0 tokens=16,31,31,31,31 "
                "fail_rc=-3 fail_calls=1\n",
            g_checks);
    return 0;
}
