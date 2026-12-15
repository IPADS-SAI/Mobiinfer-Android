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
// The failure injection exists only in this test executable. It uses ELF
// symbol interposition (-rdynamic + RTLD_NEXT) for:
//   * ggml_backend_sched_graph_compute_async: return GGML_STATUS_FAILED once
//     for the targeted llama_decode() call, so the production scheduler
//     submission fails before backend execution;
//   * ggml_backend_sched_synchronize: observe the failure-path synchronization;
//   * llama_moe_slot_runtime::discard_deferred(): observe the deferred-read
//     cleanup invoked after that synchronization.
// Production headers, public APIs, and libllama sources are not modified.
//
// Parameters and fixture match T0006: qwen3moe 32-token fixture, prompt [1,2],
// four greedy steps, LLAMA_MOE_DECODE_WINDOW=0, LOOKAHEAD_PREFETCH=0,
// IO_THREADS=2, SHARED_DECODE=0, n_ctx=64, n_batch/n_ubatch=4, n_threads=2,
// n_gpu_layers=0, load_mode=NONE, use_mmap=false, moe_slot_bank=4.

#include "ggml-backend.h"
#include "llama.h"
#include "../src/llama-moe-slot.h"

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

enum class EventKind {
    backend_fail,
    sched_sync,
    discard_deferred,
};

struct Event {
    EventKind kind;
    int status;
};

std::atomic<bool>  g_arm_sched_fail{false};
std::atomic<int>   g_fail_calls{0};
std::atomic<int>   g_real_sched_calls{0};
std::atomic<int>   g_sync_calls{0};
std::atomic<int>   g_discard_calls{0};
std::atomic<int>   g_interpose_errors{0};
int                g_fail_status = 0;
bool               g_record_events = false;
std::vector<Event> g_events;

template <typename Fn>
Fn load_next_symbol(const char * name) {
    void * sym = dlsym(RTLD_NEXT, name);
    Fn fn = nullptr;
    static_assert(sizeof(fn) == sizeof(sym), "function and data pointers differ in size");
    std::memcpy(&fn, &sym, sizeof(fn));
    return fn;
}

const char * event_name(EventKind kind) {
    switch (kind) {
        case EventKind::backend_fail:     return "sched_submit_fail";
        case EventKind::sched_sync:       return "sched_sync";
        case EventKind::discard_deferred: return "discard_deferred";
    }
    return "unknown";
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

bool path_is_file(const std::string & path) {
    struct stat st {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool path_is_dir(const std::string & path) {
    struct stat st {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string join_path(const std::string & dir, const char * leaf) {
    if (dir.empty()) {
        return {};
    }
    if (dir.back() == '/') {
        return dir + leaf;
    }
    return dir + "/" + leaf;
}

std::string env_path(const char * name) {
    const char * value = std::getenv(name);
    if (value != nullptr && value[0] != '\0') {
        return value;
    }
    return "";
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

struct BackendGuard {
    BackendGuard() {
        ggml_backend_load_all();
        llama_backend_init();
    }
    ~BackendGuard() {
        llama_backend_free();
    }
    BackendGuard(const BackendGuard &) = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

struct ModelGuard {
    llama_model * ptr = nullptr;
    explicit ModelGuard(llama_model * p) : ptr(p) {}
    ~ModelGuard() {
        if (ptr != nullptr) {
            llama_model_free(ptr);
        }
    }
    ModelGuard(const ModelGuard &) = delete;
    ModelGuard & operator=(const ModelGuard &) = delete;
};

struct ContextGuard {
    llama_context * ptr = nullptr;
    explicit ContextGuard(llama_context * p) : ptr(p) {}
    ~ContextGuard() {
        if (ptr != nullptr) {
            llama_free(ptr);
        }
    }
    ContextGuard(const ContextGuard &) = delete;
    ContextGuard & operator=(const ContextGuard &) = delete;
};

bool select_greedy_token(llama_context * ctx, int32_t vocab_size, llama_token & out_token) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        std::fprintf(stderr, "error: llama_get_logits_ith(ctx, -1) returned null\n");
        return false;
    }

    llama_token best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "error: non-finite logit at index %d: %f\n", i, v);
            return false;
        }
        if (i == 0 || v > best_val) {
            best_val = v;
            best_id = static_cast<llama_token>(i);
        }
    }

    out_token = best_id;
    return true;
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
    return a.unique == b.unique &&
           a.miss == b.miss &&
           a.pool_bytes == b.pool_bytes &&
           a.window_bytes == b.window_bytes &&
           a.window_width == b.window_width &&
           a.window_generation == b.window_generation &&
           a.pos_max == b.pos_max &&
           a.abort_calls == b.abort_calls;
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
        if (g_record_events) {
            g_events.push_back({EventKind::backend_fail, g_fail_status});
        }
        return GGML_STATUS_FAILED;
    }

    if (real_fn == nullptr) {
        g_interpose_errors.fetch_add(1, std::memory_order_relaxed);
        return GGML_STATUS_FAILED;
    }
    g_real_sched_calls.fetch_add(1, std::memory_order_relaxed);
    return real_fn(sched, graph);
}

extern "C" void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    using fn_t = void (*)(ggml_backend_sched_t);
    static fn_t real_fn = nullptr;
    if (real_fn == nullptr) {
        real_fn = load_next_symbol<fn_t>("ggml_backend_sched_synchronize");
    }
    g_sync_calls.fetch_add(1, std::memory_order_relaxed);
    if (g_record_events) {
        g_events.push_back({EventKind::sched_sync, 0});
    }
    if (real_fn == nullptr) {
        g_interpose_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    real_fn(sched);
}

// On the host Itanium C++ ABI a non-virtual member function receives `this`
// as its first argument, so the RTLD_NEXT target can be called through a
// matching free-function pointer. The test fails if the symbol cannot be
// resolved (g_interpose_errors is asserted to stay zero).
void llama_moe_slot_runtime::discard_deferred() {
    using fn_t = void (*)(llama_moe_slot_runtime *);
    static fn_t real_fn = nullptr;
    if (real_fn == nullptr) {
        real_fn = load_next_symbol<fn_t>("_ZN22llama_moe_slot_runtime16discard_deferredEv");
    }
    g_discard_calls.fetch_add(1, std::memory_order_relaxed);
    if (g_record_events) {
        g_events.push_back({EventKind::discard_deferred, 0});
    }
    if (real_fn == nullptr) {
        g_interpose_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    real_fn(this);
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

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.use_mmap = false;
    mparams.use_extra_bufts = false;
    mparams.moe_experts_path = experts_path.c_str();
    mparams.moe_slot_bank = 4;

    ModelGuard model(llama_model_load_from_file(model_path.c_str(), mparams));
    if (model.ptr == nullptr) {
        std::fprintf(stderr, "error: failed to load model from %s\n", model_path.c_str());
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 4;
    cparams.n_ubatch = 4;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.offload_kqv = false;
    cparams.op_offload = false;

    AbortState abort_state;
    cparams.abort_callback = user_abort_callback;
    cparams.abort_callback_data = &abort_state;

    ContextGuard ctx(llama_init_from_model(model.ptr, cparams));
    if (ctx.ptr == nullptr) {
        std::fprintf(stderr, "error: failed to initialize llama context\n");
        return 1;
    }

    const int32_t vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.ptr));
    if (vocab_size != 32) {
        std::fprintf(stderr, "error: expected a 32-token fixture vocabulary, got %d\n", vocab_size);
        return 1;
    }

    // Negative case: an empty batch must be rejected before the scheduler path
    // and must not mutate counters, caches, memory, or the deferred list.
    {
        const Snapshot before = take_snapshot(ctx.ptr, abort_state);
        const int discard_before = g_discard_calls.load(std::memory_order_relaxed);
        llama_token dummy = 0;
        const llama_batch empty_batch = llama_batch_get_one(&dummy, 0);
        const int rc = llama_decode(ctx.ptr, empty_batch);
        const Snapshot after = take_snapshot(ctx.ptr, abort_state);
        std::printf("negative phase=empty_batch rc=%d\n", rc);
        CHECK(rc == -1);
        CHECK(snapshots_equal(before, after));
        CHECK(g_discard_calls.load(std::memory_order_relaxed) == discard_before);
        CHECK(g_fail_calls.load(std::memory_order_relaxed) == 0);
    }

    llama_token prompt_tokens[] = { 1, 2 };
    const llama_token kExpectedTokens[] = { 16, 31, 31, 31, 31 };
    constexpr int kDecodeSteps = 4;
    std::vector<llama_token> generated_ids;
    generated_ids.reserve(kDecodeSteps + 1);

    MoECounters prev;
    {
        prev.unique = llama_moe_total_unique(ctx.ptr);
        prev.miss = llama_moe_total_miss(ctx.ptr);
        std::printf("slot_counters initial unique=%lld miss=%lld\n",
                static_cast<long long>(prev.unique), static_cast<long long>(prev.miss));
        CHECK(prev.unique == 0 && prev.miss == 0);
    }

    int rc = llama_decode(ctx.ptr, llama_batch_get_one(prompt_tokens, 2));
    if (rc != 0) {
        std::fprintf(stderr, "error: initial llama_decode failed with rc=%d\n", rc);
        return 1;
    }
    {
        const Snapshot prompt_snap = take_snapshot(ctx.ptr, abort_state);
        const int64_t du = prompt_snap.unique - prev.unique;
        const int64_t dm = prompt_snap.miss - prev.miss;
        std::printf("slot_counters phase=prompt delta_unique=%lld delta_miss=%lld\n",
                static_cast<long long>(du), static_cast<long long>(dm));
        CHECK(du == 2 && dm == 2);
        CHECK(prompt_snap.pos_max == 1);
        prev.unique = prompt_snap.unique;
        prev.miss = prompt_snap.miss;
    }
    CHECK(g_real_sched_calls.load(std::memory_order_relaxed) > 0);
    CHECK(abort_state.calls.load(std::memory_order_relaxed) > 0);

    llama_token next_token = 0;
    if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
        return 1;
    }
    generated_ids.push_back(next_token);
    CHECK(next_token == kExpectedTokens[0]);

    // Step 0 establishes a committed prefix before the injected failure.
    {
        llama_token cur = next_token;
        const Snapshot before = take_snapshot(ctx.ptr, abort_state);
        rc = llama_decode(ctx.ptr, llama_batch_get_one(&cur, 1));
        if (rc != 0) {
            std::fprintf(stderr, "error: llama_decode failed at step 0 with rc=%d\n", rc);
            return 1;
        }
        const Snapshot after = take_snapshot(ctx.ptr, abort_state);
        const int64_t du = after.unique - before.unique;
        const int64_t dm = after.miss - before.miss;
        std::printf("slot_counters phase=decode step=0 delta_unique=%lld delta_miss=%lld pos_max=%d\n",
                static_cast<long long>(du), static_cast<long long>(dm),
                static_cast<int>(after.pos_max));
        CHECK(du == 2 && dm == 2);
        CHECK(after.pos_max == 2);
        CHECK(after.abort_calls > before.abort_calls);
        prev.unique = after.unique;
        prev.miss = after.miss;

        if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
            return 1;
        }
        generated_ids.push_back(next_token);
        CHECK(next_token == kExpectedTokens[1]);
    }

    // Injected scheduler submission failure for the next single-token request.
    llama_token failed_request_token = next_token;
    const Snapshot before_fail = take_snapshot(ctx.ptr, abort_state);
    print_snapshot("before_failure", before_fail);

    const int discard_before_fail = g_discard_calls.load(std::memory_order_relaxed);
    std::printf("injection request=decode token=%d armed=1\n", failed_request_token);
    g_events.clear();
    g_record_events = true;
    g_arm_sched_fail.store(true, std::memory_order_release);
    rc = llama_decode(ctx.ptr, llama_batch_get_one(&failed_request_token, 1));
    g_record_events = false;
    g_arm_sched_fail.store(false, std::memory_order_release);

    const Snapshot after_fail = take_snapshot(ctx.ptr, abort_state);
    print_snapshot("after_failure", after_fail);

    std::printf("failure rc=%d injected_status=%d fail_calls=%d discard_before=%d discard_after=%d "
                "sync_calls=%d events=",
            rc,
            g_fail_status,
            g_fail_calls.load(std::memory_order_relaxed),
            discard_before_fail,
            g_discard_calls.load(std::memory_order_relaxed),
            g_sync_calls.load(std::memory_order_relaxed));
    for (size_t i = 0; i < g_events.size(); ++i) {
        std::printf("%s%s:%d", i == 0 ? "" : ",", event_name(g_events[i].kind), g_events[i].status);
    }
    std::printf("\n");

    CHECK(rc == -3);
    CHECK(g_fail_status == static_cast<int>(GGML_STATUS_FAILED));
    CHECK(g_fail_calls.load(std::memory_order_relaxed) == 1);
    CHECK(g_discard_calls.load(std::memory_order_relaxed) == discard_before_fail + 1);
    CHECK(snapshots_equal(before_fail, after_fail));

    // Verify returned error propagation, failure synchronization, and deferred
    // cleanup happened in that order.
    int fail_index = -1;
    int sync_after_fail = -1;
    int discard_index = -1;
    for (int i = 0; i < static_cast<int>(g_events.size()); ++i) {
        if (g_events[static_cast<size_t>(i)].kind == EventKind::backend_fail && fail_index < 0) {
            fail_index = i;
        }
        if (g_events[static_cast<size_t>(i)].kind == EventKind::sched_sync &&
            fail_index >= 0 && sync_after_fail < 0) {
            sync_after_fail = i;
        }
        if (g_events[static_cast<size_t>(i)].kind == EventKind::discard_deferred &&
            discard_index < 0) {
            discard_index = i;
        }
    }
    CHECK(fail_index >= 0);
    CHECK(sync_after_fail > fail_index);
    CHECK(discard_index > sync_after_fail);

    // Rollback already restored the sequence to the committed prefix (pos 2).
    CHECK(after_fail.pos_max == before_fail.pos_max);
    CHECK(after_fail.pos_max == 2);

    // Revoke injection and retry the exact same request in the same process.
    std::printf("recovery phase=retry_after_disarm token=%d armed=0\n", failed_request_token);
    for (int step = 1; step < kDecodeSteps; ++step) {
        llama_token cur = next_token;
        const Snapshot before = take_snapshot(ctx.ptr, abort_state);
        rc = llama_decode(ctx.ptr, llama_batch_get_one(&cur, 1));
        if (rc != 0) {
            std::fprintf(stderr, "error: recovery llama_decode failed at step %d with rc=%d\n", step, rc);
            return 1;
        }
        const Snapshot after = take_snapshot(ctx.ptr, abort_state);
        const int64_t du = after.unique - before.unique;
        const int64_t dm = after.miss - before.miss;
        std::printf("slot_counters phase=decode step=%d delta_unique=%lld delta_miss=%lld pos_max=%d\n",
                step,
                static_cast<long long>(du),
                static_cast<long long>(dm),
                static_cast<int>(after.pos_max));
        CHECK(du == 2 && dm == 2);
        CHECK(after.pos_max == before.pos_max + 1);
        CHECK(after.abort_calls > before.abort_calls);
        prev.unique = after.unique;
        prev.miss = after.miss;

        if (!select_greedy_token(ctx.ptr, vocab_size, next_token)) {
            return 1;
        }
        generated_ids.push_back(next_token);
        CHECK(next_token == kExpectedTokens[static_cast<size_t>(step) + 1]);
    }

    const Snapshot final_snap = take_snapshot(ctx.ptr, abort_state);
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
    CHECK(final_snap.unique == 10);
    CHECK(final_snap.miss == 10);
    CHECK(final_snap.pos_max == 5);
    CHECK(final_snap.window_width == 0);
    CHECK(final_snap.window_bytes == 0);
    CHECK(final_snap.pool_bytes == 0);
    CHECK(final_snap.abort_calls > before_fail.abort_calls);
    CHECK(g_fail_calls.load(std::memory_order_relaxed) == 1);
    CHECK(g_discard_calls.load(std::memory_order_relaxed) == discard_before_fail + 1);
    CHECK(g_interpose_errors.load(std::memory_order_relaxed) == 0);

    if (g_failures != 0) {
        std::fprintf(stderr, "RESULT: FAIL checks=%d failures=%d\n", g_checks, g_failures);
        return 1;
    }

    std::printf("RESULT: PASS checks=%d failures=0 tokens=16,31,31,31,31 "
                "fail_rc=-3 fail_calls=1 discard_calls=1 unique=10 miss=10\n",
            g_checks);
    return 0;
}
