#pragma once

#include "test-moe-fixture.h"
#include "../src/llama-ext.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace resize_test {

using moe_test::BackendGuard;

inline void set_env(const char * name, const char * value) {
    if (setenv(name, value, 1) != 0) {
        std::fprintf(stderr, "FAIL setenv(%s=%s): %s\n", name, value, std::strerror(errno));
        std::exit(1);
    }
}

inline void clear_moe_env() {
#ifndef _WIN32
    std::vector<std::string> names;
    for (char ** e = environ; e && *e; ++e) {
        const char * eq = std::strchr(*e, '=');
        if (!eq) continue;
        const size_t n = (size_t) (eq - *e);
        if ((n >= 10 && std::strncmp(*e, "LLAMA_MOE_", 10) == 0) ||
            (n >= 6 && std::strncmp(*e, "Q4_IO_", 6) == 0)) {
            names.emplace_back(*e, n);
        }
    }
    for (const auto & name : names) unsetenv(name.c_str());
#endif
}

inline void setup_env(int width, int ownership_group) {
    clear_moe_env();
    set_env("LLAMA_MOE_DECODE_WINDOW", std::to_string(width).c_str());
    set_env("LLAMA_MOE_DYNAMIC_WINDOW", "1");
    // Force slot I/O even when this tiny model fits in the resident fast path.
    set_env("LLAMA_MOE_DSP_SLOT_FASTPATH", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    set_env("LLAMA_MOE_LOOKAHEAD_ADAPTIVE", "0");
    set_env("LLAMA_MOE_IO_THREADS", "2");
    set_env("LLAMA_MOE_WINDOW_MAX_ROWS", "1");
    set_env("LLAMA_MOE_LIVE_UNION", "0");
    set_env("LLAMA_MOE_SHARED_DECODE", "0");
    set_env("LLAMA_MOE_EXPERT_READY", "0");
    if (ownership_group > 0) {
        const std::string v = std::to_string(ownership_group);
        set_env("LLAMA_MOE_OWNERSHIP_GROUP", v.c_str());
    }
}

struct Fixture {
    llama_model_ptr model;
    llama_context_ptr ctx;
    std::string arch;
    int32_t layers = 0;
    int32_t n_expert = 0;
    int32_t n_used = 0;
    bool dynamic_arch = false;

    bool ok() const { return model != nullptr && ctx != nullptr; }
};

static Fixture load_fixture(const char * model_path, const char * experts_dir) {
    Fixture f;
    const auto mp = moe_test::cpu_model_params(experts_dir);

    f.model.reset(llama_model_load_from_file(model_path, mp));
    if (!f.model) {
        std::fprintf(stderr, "ERROR: failed to load model %s with experts %s\n",
                     model_path, experts_dir);
        return f;
    }
    f.arch = moe_test::model_arch(f.model.get());
    f.layers = llama_model_n_layer(f.model.get());
    f.n_expert = llama_model_n_expert(f.model.get());
    f.dynamic_arch = (f.arch == "qwen35moe" || f.arch == "qwen4exp");

    auto cp = moe_test::cpu_context_params();
    f.ctx.reset(llama_init_from_model(f.model.get(), cp));
    if (!f.ctx) {
        std::fprintf(stderr, "ERROR: failed to create context for %s\n", model_path);
        return f;
    }
    f.n_used = llama_n_expert_used(f.ctx.get());
    return f;
}

struct DecodeObs {
    int32_t rc = -1;
    llama_token token = -1;
    int64_t unique_before = 0;
    int64_t unique_after = 0;
    int64_t miss_before = 0;
    int64_t miss_after = 0;
};

static DecodeObs decode_tokens(llama_context * ctx, const llama_token * toks, int n_tokens) {
    DecodeObs o;
    o.unique_before = llama_moe_total_unique(ctx);
    o.miss_before = llama_moe_total_miss(ctx);
    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(toks), n_tokens);
    o.rc = llama_decode(ctx, batch);
    o.unique_after = llama_moe_total_unique(ctx);
    o.miss_after = llama_moe_total_miss(ctx);
    if (o.rc != 0) return o;

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    if (!moe_test::select_greedy_token(ctx, vocab, o.token)) {
        o.rc = -1;
    }
    return o;
}

inline void log_decode(const char * tag, const DecodeObs & o, const llama_context * ctx) {
    const int32_t layers = llama_model_n_layer(llama_get_model(ctx));
    std::printf("DECODE tag=%s rc=%d token=%d du=%lld dm=%lld "
                "width=%d gen=%llu bytes=%zu pool=%zu full=%zu mapped=%zu "
                "paging_mapped=%zu chunks=%d cached=",
                tag, (int) o.rc, (int) o.token,
                (long long) (o.unique_after - o.unique_before),
                (long long) (o.miss_after - o.miss_before),
                (int) llama_moe_window_width(ctx),
                (unsigned long long) llama_moe_window_generation(ctx),
                llama_moe_window_bytes(ctx), llama_moe_pool_bytes(ctx),
                llama_moe_pressure_full_bytes(ctx), llama_moe_chunk_mapped_bytes(ctx),
                llama_moe_chunk_paging_mapped_bytes(ctx),
                (int) llama_moe_chunk_resident_chunks(ctx));
    for (int32_t il = 0; il < layers; ++il) {
        std::printf("%s%d", il ? "," : "[", (int) llama_moe_layer_cached_experts(ctx, il));
    }
    std::printf("]\n");
    std::fflush(stdout);
}

struct ResizeObs {
    int32_t rc = -1;
    int32_t width_before = 0;
    int32_t width_after = 0;
    size_t bytes_before = 0;
    size_t bytes_after = 0;
    uint64_t gen_before = 0;
    uint64_t gen_after = 0;
    size_t pool_after = 0;
    size_t full_after = 0;
    size_t mapped_after = 0;
    size_t paging_mapped_after = 0;
    int32_t chunks_after = 0;
    std::vector<uint64_t> layer_gen_before;
    std::vector<uint64_t> layer_gen_after;
    std::vector<int32_t> cached_before;
    std::vector<int32_t> cached_after;
};

inline ResizeObs resize_layers(llama_context * ctx, int32_t layers, const std::vector<int32_t> & req) {
    ResizeObs o;
    o.width_before = llama_moe_window_width(ctx);
    o.bytes_before = llama_moe_window_bytes(ctx);
    o.gen_before = llama_moe_window_generation(ctx);
    for (int32_t il = 0; il < layers; ++il) {
        o.layer_gen_before.push_back(llama_moe_layer_generation(ctx, il));
        o.cached_before.push_back(llama_moe_layer_cached_experts(ctx, il));
    }
    o.rc = llama_moe_resize_window_layers(ctx, req.empty() ? nullptr : req.data(),
                                          (int32_t) req.size());
    o.width_after = llama_moe_window_width(ctx);
    o.bytes_after = llama_moe_window_bytes(ctx);
    o.gen_after = llama_moe_window_generation(ctx);
    o.pool_after = llama_moe_pool_bytes(ctx);
    o.full_after = llama_moe_pressure_full_bytes(ctx);
    o.mapped_after = llama_moe_chunk_mapped_bytes(ctx);
    o.paging_mapped_after = llama_moe_chunk_paging_mapped_bytes(ctx);
    o.chunks_after = llama_moe_chunk_resident_chunks(ctx);
    for (int32_t il = 0; il < layers; ++il) {
        o.layer_gen_after.push_back(llama_moe_layer_generation(ctx, il));
        o.cached_after.push_back(llama_moe_layer_cached_experts(ctx, il));
    }
    return o;
}

inline void log_resize(const char * tag, const std::vector<int32_t> & req, const ResizeObs & o) {
    std::printf("RESIZE tag=%s n=%zu req=", tag, req.size());
    for (size_t i = 0; i < req.size(); ++i) {
        std::printf("%s%d", i ? "," : "[", (int) req[(size_t) i]);
    }
    std::printf("%s rc=%d width=%d->%d bytes=%zu->%zu gen=%llu->%llu layer_gen=",
                req.empty() ? "[]" : "]", o.rc, (int) o.width_before, (int) o.width_after,
                o.bytes_before, o.bytes_after,
                (unsigned long long) o.gen_before, (unsigned long long) o.gen_after);
    for (size_t i = 0; i < o.layer_gen_before.size(); ++i) {
        std::printf("%s%llu->%llu", i ? "," : "[",
                    (unsigned long long) o.layer_gen_before[i],
                    (unsigned long long) o.layer_gen_after[i]);
    }
    std::printf("] cached=");
    for (size_t i = 0; i < o.cached_before.size(); ++i) {
        std::printf("%s%d->%d", i ? "," : "[",
                    (int) o.cached_before[i], (int) o.cached_after[i]);
    }
    std::printf("] pool=%zu full=%zu mapped=%zu paging_mapped=%zu chunks=%d\n",
                o.pool_after, o.full_after, o.mapped_after, o.paging_mapped_after,
                (int) o.chunks_after);
    std::fflush(stdout);
}

inline bool match_control(const std::vector<llama_token> & ctl, size_t idx, const DecodeObs & d) {
    if (idx >= ctl.size()) {
        std::fprintf(stderr, "ERROR: control index %zu out of range\n", idx);
        return false;
    }
    if (d.token != ctl[idx]) {
        std::fprintf(stderr, "FAIL: token mismatch at %zu: got %d want %d\n",
                     idx, (int) d.token, (int) ctl[idx]);
        return false;
    }
    return true;
}

} // namespace resize_test
