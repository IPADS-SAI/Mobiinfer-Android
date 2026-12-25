#pragma once

#include "test-moe-fixture.h"

#include <cerrno>
#include <cstring>
#include <sys/stat.h>

namespace pressure_test {

inline int g_checks = 0;
inline int g_fail = 0;

#define CHECK(cond, ...) do { \
    ++pressure_test::g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++pressure_test::g_fail; \
    } \
} while (0)

inline bool file_exists(const char * path) {
    struct stat st = {};
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

inline void set_env(const char * name, const char * value) {
    if (setenv(name, value, 1) != 0) {
        std::fprintf(stderr, "FAIL setenv(%s=%s): %s\n", name, value, std::strerror(errno));
        ++g_fail;
    }
}

inline void set_clock_ms(long long ms) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", ms);
    set_env("LLAMA_MOE_TEST_CLOCK_MS", buf);
    set_env("LLAMA_MOE_TEST_NOW_MS", buf);
}

inline void set_avail_kb(long kb) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%ld", kb);
    set_env("LLAMA_MOE_TEST_MEMAVAIL_KB", buf);
}

// Non-paging, three-layer Qwen3.5 fixture. Check observable effects of each
// step without assuming how the runtime groups layers or aligns its storage.
enum class Effect { hold, release, restore };

struct Slab {
    llama_context * ctx;
    size_t initial_bytes;

    void step(long long ms, long available_mb, Effect expected, int low = 1000, int high = 2000) const {
        set_clock_ms(ms);
        set_avail_kb(available_mb * 1024L);
        const int64_t before = llama_moe_window_bytes(ctx);
        const auto generation = llama_moe_window_generation(ctx);
        const int64_t rc = llama_moe_pressure_step(ctx, low, high, 200, 500);
        const int64_t after = llama_moe_window_bytes(ctx);
        const auto next = llama_moe_window_generation(ctx);

        CHECK(after > 0 && rc == before - after, "t=%lld bytes=%lld -> %lld rc=%lld",
              ms, (long long) before, (long long) after, (long long) rc);
        CHECK(llama_moe_pool_bytes(ctx) == 0 && llama_moe_chunk_mapped_bytes(ctx) == 0 &&
              llama_moe_chunk_resident_chunks(ctx) == -1, "t=%lld expected non-paging window", ms);
        if (expected == Effect::hold) {
            CHECK(rc == 0 && generation == next, "t=%lld expected unchanged window", ms);
        } else {
            CHECK(next > generation, "t=%lld expected a new window generation", ms);
            if (expected == Effect::release) {
                CHECK(rc > 0 && llama_moe_pressure_full_bytes(ctx) == initial_bytes,
                      "t=%lld expected a release preserving full capacity", ms);
            } else {
                CHECK(rc < 0 && after == (int64_t) initial_bytes,
                      "t=%lld expected full restoration", ms);
            }
        }
    }
};

inline int run_slab_test(int argc, char ** argv, int restore_delay_ms, void (*exercise)(const Slab &)) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <qwen35moe.gguf> <experts_dir>\n", argv[0]);
        return 2;
    }
    if (!file_exists(argv[1]) || !file_exists((std::string(argv[2]) + "/manifest.json").c_str())) {
        std::fprintf(stderr, "SKIP: missing pressure fixture %s %s\n", argv[1], argv[2]);
        return 77;
    }

    set_env("LLAMA_MOE_DYNAMIC_WINDOW", "1");
    // Force slot I/O even when this tiny model fits in the resident fast path.
    set_env("LLAMA_MOE_DSP_SLOT_FASTPATH", "0");
    set_env("LLAMA_MOE_DECODE_WINDOW", "16");
    set_env("LLAMA_MOE_OWNERSHIP_GROUP", "1");
    set_env("LLAMA_MOE_SLAB_EXPERIMENT", "1");
    set_env("LLAMA_MOE_SLAB_FALLBACK_W", "4");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_KV_FIRST_PRESSURE", "0");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    // Ensure unrelated paths do not take over the non-paging branch.
    unsetenv("LLAMA_MOE_CHUNK_PAGING");
    unsetenv("LLAMA_MOE_SLAB_POOL");
    unsetenv("LLAMA_MOE_SLAB_POOL_PREALLOC");
    unsetenv("LLAMA_MOE_SLAB_POOL_BUDGET_MB");
    unsetenv("LLAMA_MOE_GLOBAL_POOL");
    unsetenv("LLAMA_MOE_BASELESS_POOL");
    unsetenv("LLAMA_MOE_K8_RECLAIM");
    unsetenv("LLAMA_MOE_K8_VIEW");
    unsetenv("LLAMA_MOE_K8_SPLIT_LAYERS");
    unsetenv("LLAMA_MOE_K8_LAYER");
    unsetenv("LLAMA_MOE_TEST_CLOCK_MS");
    unsetenv("LLAMA_MOE_TEST_MEMAVAIL_KB");
    unsetenv("LLAMA_MOE_TEST_BUSY");

    unsetenv("LLAMA_MOE_TEST_NOW_MS");
    unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
    set_env("LLAMA_MOE_SLAB_RESTORE_DELAY_MS", std::to_string(restore_delay_ms).c_str());

    moe_test::BackendGuard backend;
    llama_model_ptr model(llama_model_load_from_file(argv[1], moe_test::cpu_model_params(argv[2])));
    if (!model) {
        std::fprintf(stderr, "Failed to load pressure fixture\n");
        return 1;
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(), moe_test::cpu_context_params()));
    if (!ctx || llama_moe_window_width(ctx.get()) != 16) {
        std::fprintf(stderr, "Failed to initialize a 16-slot dynamic window\n");
        return 1;
    }

    // Run the same prompt and two greedy steps before and after the pressure cycle.
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    auto decode = [&](llama_token (&tokens)[3]) {
        llama_token input[] = { 1, 2 };
        int count = 2;
        for (auto & token : tokens) {
            const auto before = llama_moe_total_unique(ctx.get());
            if (llama_decode(ctx.get(), llama_batch_get_one(input, count)) != 0 ||
                    llama_moe_total_unique(ctx.get()) <= before ||
                    !moe_test::select_greedy_token(ctx.get(), vocab, token)) {
                return false;
            }
            input[0] = token;
            count = 1;
        }
        return true;
    };
    llama_token baseline[3], recovered[3];
    if (!decode(baseline)) {
        std::fprintf(stderr, "Pressure fixture baseline decode failed\n");
        return 1;
    }

    const Slab slab{ctx.get(), llama_moe_window_bytes(ctx.get())};
    slab.step(900, 999, Effect::hold, 0, 2000);
    slab.step(900, 999, Effect::hold, 1000, 1000);
    slab.step(1000, 999, Effect::release);
    exercise(slab);

    llama_memory_clear(llama_get_memory(ctx.get()), true);
    CHECK(decode(recovered) && std::equal(baseline, baseline + 3, recovered),
          "Post-pressure decode did not reproduce the baseline");
    std::printf("Pressure checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

} // namespace pressure_test
