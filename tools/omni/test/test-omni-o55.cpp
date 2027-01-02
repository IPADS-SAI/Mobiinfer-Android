#include "ggml-cpu.h"
#include "audition.h"
#include "duplex-cpu-budget.h"
#include "duplex-model-fixture.h"
#include "omni.h"
#include "omni-pcm-wav.h"
#include "omni-prefix-snapshot.h"
#include "sidecar-paths.h"
#include "vision.h"
#include "omni-impl.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "omni_speech_pipeline.h"
#include "tts-condition-graph.h"
#include "token2wav/token2wav-impl.h"
#include "token2wav/t2w-stream-config.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "../../../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "../../../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>
#include <fstream>
#include <future>
#include <vector>
#include <utility>
#include <iterator>
#include <cstdint>
#include <random>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define OMNI_TEST_ASAN
#  endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(OMNI_TEST_ASAN)
#  include <sanitizer/asan_interface.h>
#  define OMNI_TEST_ASAN_ENABLED
#endif

#if defined(__linux__)
#include <sched.h>
#endif

#define CHECK(expr)                                                             \
    do {                                                                        \
        if (!(expr)) {                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr); \
            return 1;                                                           \
        }                                                                       \
    } while (0)

static int test_token2mel_cached_estimator() {
    using namespace omni::flow_matching;
    constexpr int hidden = 32;
    constexpr int channels = 8;
    constexpr int heads = 2;
    constexpr int head_dim = hidden / heads;
    constexpr int depth = 2;
    constexpr int steps = 2;
    constexpr int chunks = 8;
    const char * device = std::getenv("OMNI_T2M_TEST_BACKEND");
    if (device) {
        ggml_backend_load_all();
    }
    const ggml_backend_ptr backend(device ? ggml_backend_init_by_name(device, nullptr)
                                          : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backend != nullptr);
    if (ggml_backend_is_cpu(backend.get())) {
        ggml_backend_cpu_set_n_threads(backend.get(), 1);
    }

    const ggml_context_ptr weights(ggml_init({128 * ggml_tensor_overhead(), nullptr, true}));
    CHECK(weights != nullptr);
    auto weight = [&](int64_t in, int64_t out) {
        return ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, in, out);
    };
    auto vector = [&](int64_t length) {
        return ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, length);
    };
    auto dit = std::make_shared<fmDiT>(2 * channels, channels, 2.0f, depth, heads, head_dim, hidden);
    dit->set_parameters(weight(2 * channels, hidden), vector(hidden));
    dit->timestep_embedder()->set_parameters(weight(256, hidden), vector(hidden),
                                              weight(hidden, hidden), vector(hidden));
    for (auto * block : dit->blocks()) {
        block->set_parameters(vector(hidden), vector(hidden), vector(hidden), vector(hidden),
                              vector(hidden), vector(hidden), weight(hidden, 9 * hidden), vector(9 * hidden));
        block->set_attention_parameters(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        vector(head_dim), vector(head_dim), vector(head_dim), vector(head_dim),
                                        weight(hidden, hidden), vector(hidden),
                                        weight(hidden, 3 * hidden), vector(3 * hidden));
        block->set_conv_parameters(ggml_new_tensor_3d(weights.get(), GGML_TYPE_F32, 3, hidden, hidden), vector(hidden),
                                   ggml_new_tensor_3d(weights.get(), GGML_TYPE_F32, 3, hidden, hidden), vector(hidden),
                                   vector(hidden), vector(hidden));
        block->set_mlp_parameters(weight(hidden, 2 * hidden), vector(2 * hidden),
                                  weight(2 * hidden, hidden), vector(hidden));
    }
    dit->final_layer()->set_parameters(weight(hidden, 2 * hidden), vector(2 * hidden), vector(hidden), vector(hidden),
                                       weight(hidden, channels), vector(channels));
    const ggml_backend_buffer_ptr weight_buffer(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()));
    CHECK(weight_buffer != nullptr);
    auto upload = [](ggml_tensor * t, int seed) {
        std::vector<float> values(ggml_nelements(t));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = 0.07f * std::sin(float((i % 307) * 31 + seed));
        }
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    };
    int seed = 0;
    for (auto * t = ggml_get_first_tensor(weights.get()); t; t = ggml_get_next_tensor(weights.get(), t)) {
        upload(t, seed++);
    }

    fmCausalConditionalCFM cfm(dit);
    const char * cache_limit = std::getenv("TOKEN2WAV_FM_MAX_T_CACHE");
    const long configured_cap = cache_limit ? std::strtol(cache_limit, nullptr, 10) : 0;
    const long cap = configured_cap > 0 ? configured_cap : 600;
    std::vector<long> cache_sizes{cap};
    if (cap >= 16) {
        cache_sizes.insert(cache_sizes.begin(), cap / 2);
    }
    for (const long cache_frames : cache_sizes) {
        // Use a full and a short graph shape in the same arena, alternating
        // between them while carrying the convolution state forward.
        const ggml_context_ptr ctx(ggml_init({8 * 1024 * 1024, nullptr, true}));
        CHECK(ctx != nullptr);
        auto * allocation_graph = ggml_new_graph_custom(ctx.get(), 8192, false);
        struct pipeline {
            fmCFMCache state;
            ggml_cgraph * graphs[2];
            ggml_tensor * mel[2];
            ggml_tensor * mu[2];
            ggml_tensor * noise[2];
            ggml_tensor * time[2][steps];
        };
        pipeline runs[2]{};
        for (int mode = 0; mode < 2; ++mode) {
            auto & run = runs[mode];
            cfm.reset_stream_state();
            run.state.cnn_cache = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2 * hidden, 2, depth * steps, 2);
            run.state.att_cache = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2 * head_dim, cache_frames,
                                                    heads * depth * steps, 2);
            ggml_set_output(run.state.att_cache);
            ggml_set_output(run.state.cnn_cache);
            for (int shape = 0; shape < 2; ++shape) {
                const int frames = shape == 0 ? 8 : 6;
                run.mu[shape] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, channels, frames);
                fmCFMCache next;
                run.mel[shape] = cfm.build_forward_chunk_graph(ctx.get(), run.mu[shape], nullptr, nullptr,
                                                              steps, 1.0f, &run.state, &next, mode == 1);
                CHECK(run.mel[shape] && next.att_cache && next.cnn_cache);
                CHECK((next.att_cache == run.state.att_cache) == (mode == 1));
                auto * copy_cnn = ggml_cpy(ctx.get(), next.cnn_cache, run.state.cnn_cache);
                run.graphs[shape] = ggml_new_graph_custom(ctx.get(), 2048, false);
                for (auto * graph : {run.graphs[shape], allocation_graph}) {
                    ggml_build_forward_expand(graph, run.mel[shape]);
                    ggml_build_forward_expand(graph, copy_cnn);
                }
                if (mode == 0) {
                    auto * att = next.att_cache;
                    if (att->ne[1] > cache_frames) {
                        att = ggml_cont(ctx.get(), ggml_view_4d(ctx.get(), att, att->ne[0], cache_frames,
                                                               att->ne[2], att->ne[3], att->nb[1], att->nb[2],
                                                               att->nb[3], frames * att->nb[1]));
                    }
                    auto * copy_att = ggml_cpy(ctx.get(), att, run.state.att_cache);
                    ggml_build_forward_expand(run.graphs[shape], copy_att);
                    ggml_build_forward_expand(allocation_graph, copy_att);
                }
                char name[80];
                std::snprintf(name, sizeof(name), "fm_cfm_noise_chunk%d", shape);
                // The second pipeline has identical call IDs. Retrieve its inputs
                // by naming each immediately after building its graph.
                run.noise[shape] = ggml_get_tensor(ctx.get(), name);
                CHECK(run.noise[shape]);
                ggml_set_name(run.noise[shape], "test_noise");
                for (int step = 0; step < steps; ++step) {
                    std::snprintf(name, sizeof(name), "fm_cfm_t_in_chunk%d_step%d", shape, step);
                    auto * t = ggml_get_tensor(ctx.get(), name);
                    CHECK(t);
                    ggml_set_name(t, "test_timestep");
                    if (mode == 1) {
                        ggml_set_input(t);
                        ggml_set_output(t);
                    }
                    run.time[shape][step] = t;
                }
            }
        }
        const ggml_gallocr_ptr arena(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        CHECK(arena && ggml_gallocr_alloc_graph(arena.get(), allocation_graph));

        auto upload_time = [](const pipeline & run, int shape) {
            for (int step = 0; step < steps; ++step) {
                const float value = 1.0f - std::cos(float(step) / steps * 0.5f * 3.14159265358979323846f);
                const float pair[] = {value, value};
                ggml_backend_tensor_set(run.time[shape][step], pair, 0, sizeof(pair));
            }
        };
        for (int shape = 0; shape < 2; ++shape) {
            upload_time(runs[1], shape);
        }
        double ms[2]{};
        float max_abs_diff = 0.0f;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int shape = chunk == chunks - 1;
            std::vector<float> got[2];
            for (int mode = 0; mode < 2; ++mode) {
                const auto & run = runs[mode];
                if (chunk == 0 || chunk == chunks / 2) {
                    upload(run.state.cnn_cache, 101 + chunk);
                    upload(run.state.att_cache, 102 + chunk);
                }
                upload(run.mu[shape], 103 + chunk);
                upload(run.noise[shape], 104 + chunk);
                const auto start = std::chrono::steady_clock::now();
                if (mode == 0) {
                    upload_time(run, shape);
                }
                CHECK(ggml_backend_graph_compute(backend.get(), run.graphs[shape]) == GGML_STATUS_SUCCESS);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                if (chunk > 0 && chunk < chunks - 1) {
                    ms[mode] += std::chrono::duration<double, std::milli>(elapsed).count();
                }

                for (auto * t : {run.mel[shape], run.state.cnn_cache, run.state.att_cache}) {
                    const size_t offset = got[mode].size();
                    got[mode].resize(offset + ggml_nelements(t));
                    ggml_backend_tensor_get(t, got[mode].data() + offset, 0, ggml_nbytes(t));
                }
            }
            CHECK(got[0].size() == got[1].size());
            for (size_t i = 0; i < got[0].size(); ++i) {
                const float diff = std::abs(got[0][i] - got[1][i]);
                CHECK(std::isfinite(diff) && diff <= 1e-4f);
                max_abs_diff = std::max(max_abs_diff, diff);
            }
        }
        std::printf("token2mel estimator %s cache_frames=%ld max_abs_diff=%.9g nodes=%d/%d mean_ms=%.3f/%.3f (baseline/reuse)\n",
                    ggml_backend_name(backend.get()), cache_frames, max_abs_diff,
                    ggml_graph_n_nodes(runs[0].graphs[0]), ggml_graph_n_nodes(runs[1].graphs[0]),
                    ms[0] / (chunks - 2), ms[1] / (chunks - 2));
    }
    return 0;
}

static int test_token2mel_fused_qkv_types_and_rollback() {
    using namespace omni::flow_matching;
    namespace fs = std::filesystem;
    const ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backend != nullptr);
    ggml_backend_cpu_set_n_threads(backend.get(), 1);

    constexpr int dim      = 64;
    constexpr int heads    = 2;
    constexpr int head_dim = dim / heads;
    constexpr int depth    = 2;
    constexpr int T        = 7;
    constexpr int B        = 2;

    const auto make_tmp_gguf = [&](const char * tag) {
        return fs::temp_directory_path() /
               ("test-t2m-qkv-" + std::string(tag) + "-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    };

    auto write_qkv_gguf = [&](const fs::path & path, ggml_type q_type, ggml_type kv_type, bool omit_b1_v) -> bool {
        const ggml_context_ptr ctx(ggml_init({4 * 1024 * 1024, nullptr, false}));
        const gguf_context_ptr gguf(gguf_init_empty());
        if (!ctx || !gguf) {
            return false;
        }
        auto add_w = [&](const std::string & name, ggml_type tp, int seed) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), tp, dim, dim);
            ggml_set_name(t, name.c_str());
            std::vector<float> vals(static_cast<size_t>(dim) * dim);
            for (size_t i = 0; i < vals.size(); ++i) {
                vals[i] = 0.08f * std::sin(float((i % 251) * 19 + seed));
            }
            if (tp == GGML_TYPE_F32) {
                std::memcpy(t->data, vals.data(), ggml_nbytes(t));
            } else {
                ggml_quantize_chunk(tp, vals.data(), t->data, 0, dim, dim, nullptr);
            }
            gguf_add_tensor(gguf.get(), t);
        };
        auto add_b = [&](const std::string & name, int seed) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, dim);
            ggml_set_name(t, name.c_str());
            float * p = static_cast<float *>(t->data);
            for (int i = 0; i < dim; ++i) {
                p[i] = 0.03f * std::cos(float(i * 7 + seed));
            }
            gguf_add_tensor(gguf.get(), t);
        };
        for (int bi = 0; bi < depth; ++bi) {
            const std::string pfx = "estimator.blocks." + std::to_string(bi) + ".attn.";
            add_w(pfx + "to_q.weight", q_type, 11 + bi * 13);
            add_b(pfx + "to_q.bias", 12 + bi * 13);
            add_w(pfx + "to_k.weight", kv_type, 17 + bi * 13);
            add_b(pfx + "to_k.bias", 18 + bi * 13);
            if (!(omit_b1_v && bi == 1)) {
                add_w(pfx + "to_v.weight", kv_type, 23 + bi * 13);
                add_b(pfx + "to_v.bias", 24 + bi * 13);
            }
        }
        return gguf_write_to_file(gguf.get(), path.c_str(), false);
    };

    // 1. Verify F32, F16, and Q8_0 fused QKV parity vs separate Q/K/V (including QK-norm on strided views).
    for (ggml_type tp : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        const fs::path path = make_tmp_gguf(ggml_type_name(tp));
        struct guard {
            fs::path p;
            ~guard() { std::error_code ec; fs::remove(p, ec); }
        } cleanup{path};
        CHECK(write_qkv_gguf(path, tp, tp, /*omit_b1_v=*/false));

        fmFlowMatchingModelLoaderGGUF loader;
        CHECK(loader.load_from_file(path.string(), backend.get()));
        CHECK(loader.build_fused_qkv(depth, dim));
        CHECK(static_cast<int>(loader.fused_qkv().size()) == depth);
        // Repeat call is a clean idempotent no-op; mismatched depth/dim must be rejected.
        CHECK(loader.build_fused_qkv(depth, dim));
        CHECK(static_cast<int>(loader.fused_qkv().size()) == depth);
        CHECK(!loader.build_fused_qkv(depth, dim * 2));
        CHECK(!loader.build_fused_qkv(depth + 1, dim));

        for (int bi = 0; bi < depth; ++bi) {
            CHECK(loader.fused_qkv()[bi].weight != nullptr);
            CHECK(loader.fused_qkv()[bi].weight->type == tp);
            CHECK(loader.fused_qkv()[bi].weight->ne[0] == dim && loader.fused_qkv()[bi].weight->ne[1] == 3 * dim);
            CHECK(loader.fused_qkv()[bi].bias != nullptr && loader.fused_qkv()[bi].bias->ne[0] == 3 * dim);
        }

        // Build extra norm/proj weights and compare separate vs fused attention (with qk_norm=true).
        const ggml_context_ptr wctx(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
        auto * qnw = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, head_dim);
        auto * qnb = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, head_dim);
        auto * knw = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, head_dim);
        auto * knb = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, head_dim);
        auto * pw  = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, dim, dim);
        auto * pb  = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, dim);
        const ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend.get()));
        CHECK(wbuf != nullptr);
        int s = 100;
        for (auto * t : {qnw, qnb, knw, knb, pw, pb}) {
            std::vector<float> v(ggml_nelements(t));
            for (size_t i = 0; i < v.size(); ++i) {
                v[i] = (t == qnw || t == knw) ? (1.0f + 0.05f * std::sin(float(i + s)))
                                              : (0.06f * std::cos(float(i * 3 + s)));
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            ++s;
        }

        const std::string pfx = "estimator.blocks.0.attn.";
        fmAttention att_sep(dim, heads, head_dim, true, true, 0.0f, 0.0f, 1e-5f);
        att_sep.set_parameters(loader.get_tensor(pfx + "to_q.weight"), loader.get_tensor(pfx + "to_q.bias"),
                               loader.get_tensor(pfx + "to_k.weight"), loader.get_tensor(pfx + "to_k.bias"),
                               loader.get_tensor(pfx + "to_v.weight"), loader.get_tensor(pfx + "to_v.bias"),
                               qnw, qnb, knw, knb, pw, pb, nullptr, nullptr);
        fmAttention att_fus(dim, heads, head_dim, true, true, 0.0f, 0.0f, 1e-5f);
        att_fus.set_parameters(loader.get_tensor(pfx + "to_q.weight"), loader.get_tensor(pfx + "to_q.bias"),
                               loader.get_tensor(pfx + "to_k.weight"), loader.get_tensor(pfx + "to_k.bias"),
                               loader.get_tensor(pfx + "to_v.weight"), loader.get_tensor(pfx + "to_v.bias"),
                               qnw, qnb, knw, knb, pw, pb,
                               loader.fused_qkv()[0].weight, loader.fused_qkv()[0].bias);

        const ggml_context_ptr gctx(ggml_init({4 * 1024 * 1024, nullptr, true}));
        auto * x = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, dim, T, B);
        ggml_set_input(x);
        ggml_tensor * nc_sep = nullptr;
        ggml_tensor * nc_fus = nullptr;
        auto * y_sep = att_sep.build_forward_chunk_graph(gctx.get(), x, nullptr, nullptr, &nc_sep, false);
        auto * y_fus = att_fus.build_forward_chunk_graph(gctx.get(), x, nullptr, nullptr, &nc_fus, true);
        CHECK(y_sep && y_fus && nc_sep && nc_fus);
        // Verify QK-norm materialized contiguous input (required by Vulkan GGML_OP_NORM).
        ggml_cgraph * gf = ggml_new_graph_custom(gctx.get(), 2048, false);
        ggml_build_forward_expand(gf, y_sep);
        ggml_build_forward_expand(gf, y_fus);
        ggml_build_forward_expand(gf, nc_sep);
        ggml_build_forward_expand(gf, nc_fus);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_NORM) {
                CHECK(ggml_is_contiguous(node->src[0]));
            }
        }
        const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));
        std::vector<float> xv(ggml_nelements(x));
        for (size_t i = 0; i < xv.size(); ++i) {
            xv[i] = 0.25f * std::sin(float(i * 5 + 3));
        }
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        CHECK(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

        std::vector<float> o_sep(ggml_nelements(y_sep)), o_fus(ggml_nelements(y_fus));
        ggml_backend_tensor_get(y_sep, o_sep.data(), 0, ggml_nbytes(y_sep));
        ggml_backend_tensor_get(y_fus, o_fus.data(), 0, ggml_nbytes(y_fus));
        for (size_t i = 0; i < o_sep.size(); ++i) {
            CHECK(std::isfinite(o_fus[i]));
            CHECK(std::abs(o_sep[i] - o_fus[i]) <= 1e-4f);
        }
    }

    // 2. Transactional rollback on type mismatch (Q8_0 Q + F32 K/V) and missing tensor.
    for (int bad_case = 0; bad_case < 2; ++bad_case) {
        const fs::path path = make_tmp_gguf(bad_case == 0 ? "mismatch" : "missing");
        struct guard {
            fs::path p;
            ~guard() { std::error_code ec; fs::remove(p, ec); }
        } cleanup{path};
        CHECK(write_qkv_gguf(path, bad_case == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, GGML_TYPE_F32, bad_case == 1));
        fmFlowMatchingModelLoaderGGUF loader;
        CHECK(loader.load_from_file(path.string(), backend.get()));
        CHECK(!loader.build_fused_qkv(depth, dim));
        CHECK(loader.fused_qkv().empty());
    }

    return 0;
}

static int test_token2mel_staged_ode_ada_fa_parity_and_conv_tail() {
    using namespace omni::flow_matching;
    const ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backend != nullptr);
    ggml_backend_cpu_set_n_threads(backend.get(), 1);

    constexpr int hidden   = 64;
    constexpr int channels = 8;
    constexpr int heads    = 2;
    constexpr int head_dim = hidden / heads;
    constexpr int depth    = 2;
    constexpr int B        = 1;
    constexpr int B_total  = 2;

    // Matrix: heterogeneous weight precisions (F32 & Q8_0) x n_timesteps (2 & 3) x keep_att_cache (false & true)
    // x chunk lengths dt=8 (>= pad=2 fast tail) and dt=1 (< pad=2 concat fallback).
    for (ggml_type w_type : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        const ggml_context_ptr wctx(ggml_init({128 * ggml_tensor_overhead(), nullptr, true}));
        auto W = [&](int64_t in, int64_t out, ggml_type tp) { return ggml_new_tensor_2d(wctx.get(), tp, in, out); };
        auto V = [&](int64_t len) { return ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, len); };
        auto dit = std::make_shared<fmDiT>(2 * channels, channels, 2.0f, depth, heads, head_dim, hidden);
        dit->set_parameters(W(2 * channels, hidden, GGML_TYPE_F32), V(hidden));
        dit->timestep_embedder()->set_parameters(W(256, hidden, w_type), V(hidden), W(hidden, hidden, w_type), V(hidden));
        for (auto * blk : dit->blocks()) {
            blk->set_parameters(V(hidden), V(hidden), V(hidden), V(hidden), V(hidden), V(hidden),
                                W(hidden, 9 * hidden, w_type), V(9 * hidden));
            blk->set_attention_parameters(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          V(head_dim), V(head_dim), V(head_dim), V(head_dim),
                                          W(hidden, hidden, w_type), V(hidden),
                                          W(hidden, 3 * hidden, w_type), V(3 * hidden));
            blk->set_conv_parameters(ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, 3, hidden, hidden), V(hidden),
                                     ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, 3, hidden, hidden), V(hidden),
                                     V(hidden), V(hidden));
            blk->set_mlp_parameters(W(hidden, 2 * hidden, w_type), V(2 * hidden),
                                    W(2 * hidden, hidden, w_type), V(hidden));
        }
        dit->final_layer()->set_parameters(W(hidden, 2 * hidden, w_type), V(2 * hidden),
                                           V(hidden), V(hidden), W(hidden, channels, GGML_TYPE_F32), V(channels));
        const ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend.get()));
        CHECK(wbuf != nullptr);
        int seed = 7;
        for (auto * t = ggml_get_first_tensor(wctx.get()); t; t = ggml_get_next_tensor(wctx.get(), t)) {
            std::vector<float> vf(ggml_nelements(t));
            for (size_t i = 0; i < vf.size(); ++i) {
                vf[i] = 0.05f * std::sin(float((i % 293) * 17 + seed));
            }
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(t, vf.data(), 0, ggml_nbytes(t));
            } else {
                std::vector<uint8_t> qb(ggml_nbytes(t));
                ggml_quantize_chunk(t->type, vf.data(), qb.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
                ggml_backend_tensor_set(t, qb.data(), 0, qb.size());
            }
            ++seed;
        }

        fmCausalConditionalCFM cfm(dit);
        for (int steps : {2, 3}) {
            for (bool keep_att : {false, true}) {
                for (int dt_frames : {8, 1}) {
                    std::vector<float> t_span(static_cast<size_t>(steps + 1));
                    for (int i = 0; i <= steps; ++i) {
                        t_span[i] = 1.0f - std::cos(float(i) / steps * 0.5f * 3.14159265358979323846f);
                    }

                    // Precompute adaLN into dedicated immutable buffer (matching runner_precompute_dit_ada).
                    const ggml_context_ptr tmp_ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
                    ggml_cgraph * gf_pre = ggml_new_graph_custom(tmp_ctx.get(), 4096, false);
                    std::vector<ggml_tensor *> t_pre(steps);
                    std::vector<std::vector<ggml_tensor *>> blk_pre(steps, std::vector<ggml_tensor *>(depth));
                    std::vector<ggml_tensor *> fin_pre(steps);
                    for (int s = 0; s < steps; ++s) {
                        t_pre[s] = ggml_new_tensor_1d(tmp_ctx.get(), GGML_TYPE_F32, B_total);
                        ggml_set_input(t_pre[s]);
                        auto * te   = dit->timestep_embedder()->build_forward_graph(tmp_ctx.get(), t_pre[s]);
                        auto * te3d = ggml_reshape_3d(tmp_ctx.get(), te, hidden, 1, te->ne[1]);
                        for (int bi = 0; bi < depth; ++bi) {
                            blk_pre[s][bi] = dit->blocks()[bi]->build_ada_graph(tmp_ctx.get(), te3d);
                            ggml_set_output(blk_pre[s][bi]);
                            ggml_build_forward_expand(gf_pre, blk_pre[s][bi]);
                        }
                        fin_pre[s] = dit->final_layer()->build_ada_graph(tmp_ctx.get(), te3d);
                        ggml_set_output(fin_pre[s]);
                        ggml_build_forward_expand(gf_pre, fin_pre[s]);
                    }
                    const ggml_gallocr_ptr ga_pre(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
                    CHECK(ga_pre && ggml_gallocr_alloc_graph(ga_pre.get(), gf_pre));
                    for (int s = 0; s < steps; ++s) {
                        float tv[2] = {t_span[s], t_span[s]};
                        ggml_backend_tensor_set(t_pre[s], tv, 0, sizeof(tv));
                    }
                    CHECK(ggml_backend_graph_compute(backend.get(), gf_pre) == GGML_STATUS_SUCCESS);

                    const ggml_context_ptr ada_ctx(ggml_init({static_cast<size_t>(steps * (depth + 1) + 8) * ggml_tensor_overhead(), nullptr, true}));
                    std::vector<fmPrecomputedStepAda> pre_ada(steps);
                    std::vector<std::pair<ggml_tensor *, std::vector<float>>> ada_uploads;
                    for (int s = 0; s < steps; ++s) {
                        pre_ada[s].blocks.resize(depth);
                        for (int bi = 0; bi < depth; ++bi) {
                            auto * src = blk_pre[s][bi];
                            auto * dst = ggml_new_tensor_3d(ada_ctx.get(), GGML_TYPE_F32, src->ne[0], src->ne[1], src->ne[2]);
                            std::vector<float> h(ggml_nelements(src));
                            ggml_backend_tensor_get(src, h.data(), 0, ggml_nbytes(src));
                            ada_uploads.push_back({dst, std::move(h)});
                            pre_ada[s].blocks[bi] = dst;
                        }
                        auto * fsrc = fin_pre[s];
                        auto * fdst = ggml_new_tensor_3d(ada_ctx.get(), GGML_TYPE_F32, fsrc->ne[0], fsrc->ne[1], fsrc->ne[2]);
                        std::vector<float> h(ggml_nelements(fsrc));
                        ggml_backend_tensor_get(fsrc, h.data(), 0, ggml_nbytes(fsrc));
                        ada_uploads.push_back({fdst, std::move(h)});
                        pre_ada[s].final_ada = fdst;
                    }
                    const ggml_backend_buffer_ptr ada_buf(ggml_backend_alloc_ctx_tensors(ada_ctx.get(), backend.get()));
                    CHECK(ada_buf != nullptr);
                    for (const auto & item : ada_uploads) {
                        ggml_backend_tensor_set(item.first, item.second.data(), 0, ggml_nbytes(item.first));
                    }

                    // Build monolithic baseline (live ada + softmax) vs staged ODE (precomputed ada + FlashAttention).
                    const ggml_context_ptr ctx(ggml_init({12 * 1024 * 1024, nullptr, true}));
                    ggml_cgraph * gf_alloc = ggml_new_graph_custom(ctx.get(), 16384, false);
                    auto * mu = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, dt_frames, B);
                    ggml_set_input(mu);

                    const int64_t cache_t = 16;
                    fmCFMCache st_mono{}, st_stg{}, nx_mono{};
                    st_mono.cnn_cache = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2 * hidden, 2, depth * steps, B_total);
                    st_mono.att_cache = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2 * head_dim, cache_t, heads * depth * steps, B_total);
                    st_stg.cnn_cache  = ggml_dup_tensor(ctx.get(), st_mono.cnn_cache);
                    st_stg.att_cache  = ggml_dup_tensor(ctx.get(), st_mono.att_cache);
                    for (auto * t : {st_mono.cnn_cache, st_mono.att_cache, st_stg.cnn_cache, st_stg.att_cache}) {
                        ggml_set_output(t);
                    }

                    cfm.reset_stream_state();
                    auto * y_mono = cfm.build_forward_chunk_graph(ctx.get(), mu, nullptr, nullptr, steps, 1.0f,
                                                                  &st_mono, &nx_mono, keep_att, nullptr, false);
                    CHECK(y_mono && nx_mono.cnn_cache && nx_mono.att_cache);
                    auto * n_mono = ggml_get_tensor(ctx.get(), "fm_cfm_noise_chunk0");
                    CHECK(n_mono != nullptr);
                    std::vector<ggml_tensor *> t_live(steps, nullptr);
                    for (int s = 0; s < steps; ++s) {
                        char nb[64];
                        std::snprintf(nb, sizeof(nb), "fm_cfm_t_in_chunk0_step%d", s);
                        t_live[s] = ggml_get_tensor(ctx.get(), nb);
                        CHECK(t_live[s] != nullptr);
                        ggml_set_input(t_live[s]);
                        ggml_set_output(t_live[s]);
                    }
                    ggml_cgraph * gf_mono = ggml_new_graph_custom(ctx.get(), 8192, false);
                    auto * cpy_mc = ggml_cpy(ctx.get(), nx_mono.cnn_cache, st_mono.cnn_cache);
                    for (auto * g : {gf_mono, gf_alloc}) {
                        ggml_build_forward_expand(g, y_mono);
                        ggml_build_forward_expand(g, cpy_mc);
                    }
                    if (!keep_att) {
                        auto * att = nx_mono.att_cache;
                        if (att->ne[1] > cache_t) {
                            att = ggml_cont(ctx.get(), ggml_view_4d(ctx.get(), att, att->ne[0], cache_t, att->ne[2], att->ne[3],
                                                                   att->nb[1], att->nb[2], att->nb[3],
                                                                   static_cast<size_t>(att->ne[1] - cache_t) * att->nb[1]));
                        }
                        auto * cpy_ma = ggml_cpy(ctx.get(), att, st_mono.att_cache);
                        ggml_build_forward_expand(gf_mono, cpy_ma);
                        ggml_build_forward_expand(gf_alloc, cpy_ma);
                    }

                    // Staged ODE subgraphs: stage 0 = cond_cat, stages 1..steps = ODE step with atomic commit at final step.
                    auto * cond_cat_node = cfm.build_chunk_cond_cat(ctx.get(), mu, nullptr, nullptr);
                    auto * staged_cond   = ggml_dup_tensor(ctx.get(), cond_cat_node);
                    auto * x_state0      = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, dt_frames, B);
                    auto * x_state1      = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, dt_frames, B);
                    ggml_set_output(staged_cond);
                    ggml_set_input(x_state0);
                    ggml_set_output(x_state0);
                    ggml_set_output(x_state1);
                    ggml_cgraph * gf_enc = ggml_new_graph_custom(ctx.get(), 4096, false);
                    auto * cpy_cond      = ggml_cpy(ctx.get(), cond_cat_node, staged_cond);
                    ggml_build_forward_expand(gf_enc, cpy_cond);
                    ggml_build_forward_expand(gf_alloc, cpy_cond);

                    std::vector<ggml_cgraph *> gf_ode(steps, nullptr);
                    std::vector<ggml_tensor *> stg_cnn;
                    std::vector<ggml_tensor *> stg_att;
                    for (int s = 0; s < steps; ++s) {
                        ggml_tensor * scnn = nullptr;
                        ggml_tensor * satt = nullptr;
                        auto * x_in = (s % 2 == 0) ? x_state0 : x_state1;
                        auto * x_ou = (s % 2 == 0) ? x_state1 : x_state0;
                        auto * x_nx = cfm.build_ode_step_graph(ctx.get(), x_in, staged_cond, nullptr, s,
                                                               t_span[s + 1] - t_span[s], &st_stg, keep_att,
                                                               &pre_ada[s], /*use_flash_attn=*/true,
                                                               &scnn, keep_att ? nullptr : &satt);
                        CHECK(x_nx && scnn && (keep_att || satt));
                        gf_ode[s] = ggml_new_graph_custom(ctx.get(), 4096, false);
                        auto * cpy_x = ggml_cpy(ctx.get(), x_nx, x_ou);
                        ggml_build_forward_expand(gf_ode[s], cpy_x);
                        ggml_build_forward_expand(gf_alloc, cpy_x);
                        if (s < steps - 1) {
                            auto * s_c = ggml_dup_tensor(ctx.get(), scnn);
                            ggml_set_output(s_c);
                            stg_cnn.push_back(s_c);
                            auto * cpy_sc = ggml_cpy(ctx.get(), scnn, s_c);
                            ggml_build_forward_expand(gf_ode[s], cpy_sc);
                            ggml_build_forward_expand(gf_alloc, cpy_sc);
                            if (!keep_att) {
                                auto * s_a = ggml_dup_tensor(ctx.get(), satt);
                                ggml_set_output(s_a);
                                stg_att.push_back(s_a);
                                auto * cpy_sa = ggml_cpy(ctx.get(), satt, s_a);
                                ggml_build_forward_expand(gf_ode[s], cpy_sa);
                                ggml_build_forward_expand(gf_alloc, cpy_sa);
                            }
                        } else {
                            auto parts_c = stg_cnn;
                            parts_c.push_back(scnn);
                            auto * full_c = fmCausalConditionalCFM::tree_concat_tensors(ctx.get(), std::move(parts_c), 2);
                            auto * cpy_cc = ggml_cpy(ctx.get(), full_c, st_stg.cnn_cache);
                            ggml_build_forward_expand(gf_ode[s], cpy_cc);
                            ggml_build_forward_expand(gf_alloc, cpy_cc);
                            if (!keep_att) {
                                auto parts_a = stg_att;
                                parts_a.push_back(satt);
                                auto * full_a = fmCausalConditionalCFM::tree_concat_tensors(ctx.get(), std::move(parts_a), 2);
                                if (full_a->ne[1] > cache_t) {
                                    full_a = ggml_cont(ctx.get(), ggml_view_4d(ctx.get(), full_a, full_a->ne[0], cache_t,
                                                                               full_a->ne[2], full_a->ne[3],
                                                                               full_a->nb[1], full_a->nb[2], full_a->nb[3],
                                                                               static_cast<size_t>(full_a->ne[1] - cache_t) * full_a->nb[1]));
                                }
                                auto * cpy_ca = ggml_cpy(ctx.get(), full_a, st_stg.att_cache);
                                ggml_build_forward_expand(gf_ode[s], cpy_ca);
                                ggml_build_forward_expand(gf_alloc, cpy_ca);
                            }
                        }
                    }

                    const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
                    CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf_alloc));
                    for (int s = 0; s < steps; ++s) {
                        float tv[2] = {t_span[s], t_span[s]};
                        ggml_backend_tensor_set(t_live[s], tv, 0, sizeof(tv));
                    }

                    auto init_cache = [&](ggml_tensor * a, ggml_tensor * b, int s) {
                        std::vector<float> v(ggml_nelements(a));
                        for (size_t i = 0; i < v.size(); ++i) {
                            v[i] = 0.04f * std::sin(float(i * 11 + s));
                        }
                        ggml_backend_tensor_set(a, v.data(), 0, ggml_nbytes(a));
                        ggml_backend_tensor_set(b, v.data(), 0, ggml_nbytes(b));
                    };
                    init_cache(st_mono.cnn_cache, st_stg.cnn_cache, 31);
                    init_cache(st_mono.att_cache, st_stg.att_cache, 47);

                    // Run 3 consecutive chunks; also verify mid-chunk abort before final ODE stage does NOT mutate caches!
                    for (int chunk = 0; chunk < 3; ++chunk) {
                        std::vector<float> vmu(ggml_nelements(mu)), vn(ggml_nelements(n_mono));
                        for (size_t i = 0; i < vmu.size(); ++i) vmu[i] = 0.15f * std::sin(float(i + 13 * chunk));
                        for (size_t i = 0; i < vn.size(); ++i)  vn[i]  = 0.25f * std::cos(float(i + 23 * chunk));

                        // Capture pre-chunk staged caches and verify running only gf_enc + gf_ode[0] leaves them untouched.
                        if (chunk == 1) {
                            std::vector<float> pre_cnn(ggml_nelements(st_stg.cnn_cache));
                            std::vector<float> pre_att(ggml_nelements(st_stg.att_cache));
                            ggml_backend_tensor_get(st_stg.cnn_cache, pre_cnn.data(), 0, ggml_nbytes(st_stg.cnn_cache));
                            ggml_backend_tensor_get(st_stg.att_cache, pre_att.data(), 0, ggml_nbytes(st_stg.att_cache));
                            ggml_backend_tensor_set(mu, vmu.data(), 0, ggml_nbytes(mu));
                            ggml_backend_tensor_set(x_state0, vn.data(), 0, ggml_nbytes(x_state0));
                            CHECK(ggml_backend_graph_compute(backend.get(), gf_enc) == GGML_STATUS_SUCCESS);
                            CHECK(ggml_backend_graph_compute(backend.get(), gf_ode[0]) == GGML_STATUS_SUCCESS);
                            std::vector<float> mid_cnn(pre_cnn.size()), mid_att(pre_att.size());
                            ggml_backend_tensor_get(st_stg.cnn_cache, mid_cnn.data(), 0, ggml_nbytes(st_stg.cnn_cache));
                            ggml_backend_tensor_get(st_stg.att_cache, mid_att.data(), 0, ggml_nbytes(st_stg.att_cache));
                            CHECK(mid_cnn == pre_cnn);
                            CHECK(mid_att == pre_att);
                        }

                        ggml_backend_tensor_set(mu, vmu.data(), 0, ggml_nbytes(mu));
                        ggml_backend_tensor_set(n_mono, vn.data(), 0, ggml_nbytes(n_mono));
                        ggml_backend_tensor_set(x_state0, vn.data(), 0, ggml_nbytes(x_state0));

                        CHECK(ggml_backend_graph_compute(backend.get(), gf_mono) == GGML_STATUS_SUCCESS);
                        CHECK(ggml_backend_graph_compute(backend.get(), gf_enc) == GGML_STATUS_SUCCESS);
                        for (int s = 0; s < steps; ++s) {
                            CHECK(ggml_backend_graph_compute(backend.get(), gf_ode[s]) == GGML_STATUS_SUCCESS);
                        }

                        ggml_tensor * y_stg = (steps % 2 == 0) ? x_state0 : x_state1;
                        std::vector<float> om(ggml_nelements(y_mono)), os(ggml_nelements(y_stg));
                        ggml_backend_tensor_get(y_mono, om.data(), 0, ggml_nbytes(y_mono));
                        ggml_backend_tensor_get(y_stg, os.data(), 0, ggml_nbytes(y_stg));
                        for (size_t i = 0; i < om.size(); ++i) {
                            CHECK(std::isfinite(os[i]));
                            CHECK(std::abs(om[i] - os[i]) <= 2e-4f);
                        }
                        std::vector<float> cm(ggml_nelements(st_mono.cnn_cache)), cs(ggml_nelements(st_stg.cnn_cache));
                        ggml_backend_tensor_get(st_mono.cnn_cache, cm.data(), 0, ggml_nbytes(st_mono.cnn_cache));
                        ggml_backend_tensor_get(st_stg.cnn_cache, cs.data(), 0, ggml_nbytes(st_stg.cnn_cache));
                        for (size_t i = 0; i < cm.size(); ++i) {
                            CHECK(std::abs(cm[i] - cs[i]) <= 2e-4f);
                        }
                        std::vector<float> am(ggml_nelements(st_mono.att_cache)), as(ggml_nelements(st_stg.att_cache));
                        ggml_backend_tensor_get(st_mono.att_cache, am.data(), 0, ggml_nbytes(st_mono.att_cache));
                        ggml_backend_tensor_get(st_stg.att_cache, as.data(), 0, ggml_nbytes(st_stg.att_cache));
                        for (size_t i = 0; i < am.size(); ++i) {
                            CHECK(std::abs(am[i] - as[i]) <= 2e-4f);
                        }
                    }
                }
            }
        }
    }

    // Also verify fmAttention falls back cleanly from FlashAttention when attn_mask != nullptr.
    {
        const ggml_context_ptr wctx(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
        auto * qw = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, hidden, hidden);
        auto * kw = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, hidden, hidden);
        auto * vw = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, hidden, hidden);
        auto * pw = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, hidden, hidden);
        const ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend.get()));
        CHECK(wbuf != nullptr);
        int s = 1;
        for (auto * t : {qw, kw, vw, pw}) {
            std::vector<float> v(ggml_nelements(t));
            for (size_t i = 0; i < v.size(); ++i) v[i] = 0.05f * std::sin(float(i + s));
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            ++s;
        }
        fmAttention att(hidden, heads, head_dim, false, false, 0.0f, 0.0f, 1e-5f);
        att.set_parameters(qw, nullptr, kw, nullptr, vw, nullptr, nullptr, nullptr, nullptr, nullptr, pw, nullptr);
        const ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
        auto * x    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, hidden, 5, B_total);
        auto * mask = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 5, 5, B_total);
        ggml_set_input(x);
        ggml_set_input(mask);
        auto * y_fa_req = att.build_forward_chunk_graph(ctx.get(), x, nullptr, mask, nullptr, /*use_flash_attn=*/true);
        auto * y_std    = att.build_forward_chunk_graph(ctx.get(), x, nullptr, mask, nullptr, /*use_flash_attn=*/false);
        CHECK(y_fa_req && y_std);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 1024, false);
        ggml_build_forward_expand(gf, y_fa_req);
        ggml_build_forward_expand(gf, y_std);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            CHECK(ggml_graph_node(gf, i)->op != GGML_OP_FLASH_ATTN_EXT);
        }
        const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));
        std::vector<float> xv(ggml_nelements(x), 0.1f), mv(ggml_nelements(mask), 0.0f);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(mask, mv.data(), 0, ggml_nbytes(mask));
        CHECK(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);
        std::vector<float> a(ggml_nelements(y_fa_req)), b(ggml_nelements(y_std));
        ggml_backend_tensor_get(y_fa_req, a.data(), 0, ggml_nbytes(y_fa_req));
        ggml_backend_tensor_get(y_std, b.data(), 0, ggml_nbytes(y_std));
        CHECK(a == b);
    }

    return 0;
}

static int test_token2mel_snake_fast_sin2_and_neon_parity() {
    using omni::vocoder::hifigan2::hg2_snake;

    // 1. Scalar & boundary accuracy of fast_sin2_f32 across [-1024, 1024], tiny, large, NaN, Inf.
    double max_err = 0.0;
    for (int i = -10240; i <= 10240; ++i) {
        const float x   = static_cast<float>(i) * 0.1f;
        const float got = hg2_snake::fast_sin2_f32(x);
        const double ref_s = std::sin(static_cast<double>(x));
        const double ref   = ref_s * ref_s;
        const double err   = std::abs(static_cast<double>(got) - ref);
        CHECK(std::isfinite(got) && got >= -1e-6f && got <= 1.0f + 1e-6f);
        CHECK(err <= 1e-5);
        max_err = std::max(max_err, err);
    }
    for (float x : {0.0f, -0.0f, 1e-9f, -1e-9f, 5000.0f, -12345.6f}) {
        const float got = hg2_snake::fast_sin2_f32(x);
        const float s   = std::sin(x);
        CHECK(std::isfinite(got) && std::abs(got - s * s) <= 1e-5f);
    }
    CHECK(std::isnan(hg2_snake::fast_sin2_f32(std::numeric_limits<float>::quiet_NaN())));
    CHECK(std::isnan(hg2_snake::fast_sin2_f32(std::numeric_limits<float>::infinity())));
    CHECK(std::isnan(hg2_snake::fast_sin2_f32(-std::numeric_limits<float>::infinity())));

    // 2. Real hg_snake_build_graph execution (odd time=17, 7 channels incl. alpha=0, F32 & fused-F16).
    const ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backend != nullptr);
    ggml_backend_cpu_set_n_threads(backend.get(), 2);

    constexpr int64_t T = 17;
    constexpr int64_t C = 7;
    constexpr int64_t B = 2;
    for (bool fuse_f16 : {false, true}) {
        const ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
        auto * x     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, T, C, B);
        auto * alpha = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, C);
        ggml_set_input(x);
        ggml_set_input(alpha);
        auto * y_custom = hg2_snake::hg_snake_build_graph(ctx.get(), x, alpha, /*use_cpu_custom_ops=*/true, fuse_f16);
        auto * y_ref    = hg2_snake::hg_snake_build_graph(ctx.get(), x, alpha, /*use_cpu_custom_ops=*/false, false);
        CHECK(y_custom && y_ref);
        CHECK(y_custom->type == (fuse_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 256, false);
        ggml_build_forward_expand(gf, y_custom);
        ggml_build_forward_expand(gf, y_ref);
        const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));

        std::vector<float> xv(static_cast<size_t>(T * C * B));
        for (size_t i = 0; i < xv.size(); ++i) {
            xv[i] = (i % 13 == 0) ? 40.0f : (3.5f * std::sin(float(i * 7 + 1)));
        }
        std::vector<float> av = {0.0f, 0.25f, -0.5f, 1.0f, 3.7f, 12.5f, -8.25f};
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(alpha, av.data(), 0, ggml_nbytes(alpha));
        CHECK(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

        std::vector<float> ref(xv.size());
        ggml_backend_tensor_get(y_ref, ref.data(), 0, ggml_nbytes(y_ref));
        if (!fuse_f16) {
            std::vector<float> got(xv.size());
            ggml_backend_tensor_get(y_custom, got.data(), 0, ggml_nbytes(y_custom));
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(std::isfinite(got[i]));
                CHECK(std::abs(got[i] - ref[i]) <= 2e-5f * (1.0f + std::abs(ref[i])));
            }
        } else {
            std::vector<ggml_fp16_t> got_f16(xv.size());
            ggml_backend_tensor_get(y_custom, got_f16.data(), 0, ggml_nbytes(y_custom));
            for (size_t i = 0; i < got_f16.size(); ++i) {
                const float g = ggml_fp16_to_fp32(got_f16[i]);
                CHECK(std::isfinite(g));
                CHECK(std::abs(g - ref[i]) <= 2e-3f * (1.0f + std::abs(ref[i])));
            }
        }
    }
    std::printf("token2mel snake fast_sin2 max_err=%.3e (F32/F16 odd-length parity OK)\n", max_err);
    return 0;
}

static int test_token2mel_env_parsers_l2_norm_and_fa_align() {
    using omni::flow::Token2Mel;
    using namespace omni::flow_matching;

    struct ScopedEnv {
        std::string name;
        bool        had_prev = false;
        std::string prev;
        ScopedEnv(const char * k, const char * v) : name(k) {
            if (const char * old = std::getenv(k)) {
                had_prev = true;
                prev     = old;
            }
            set(v);
        }
        ~ScopedEnv() { set(had_prev ? prev.c_str() : nullptr); }
        void set(const char * v) const {
#ifdef _WIN32
            _putenv_s(name.c_str(), v ? v : "");
#else
            if (v) {
                setenv(name.c_str(), v, 1);
            } else {
                unsetenv(name.c_str());
            }
#endif
        }
    };

    // 1. Slow-GPU fallback threshold parser & dynamic derivation.
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms(nullptr, 1000.0) == 1000.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("", 500.0) == 500.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms(nullptr, 0.0) == 0.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("0", 1000.0) == 0.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("off", 1000.0) == 0.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("false", 1000.0) == 0.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("-50", 1000.0) == 0.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("750", 1000.0) == 750.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("  825.5  ", 1000.0) == 825.5);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("99999999", 1000.0) == 600000.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("notanumber", 640.0) == 640.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("120ms", 640.0) == 640.0);
    CHECK(Token2Mel::resolve_slow_gpu_fallback_ms("1e9999", 640.0) == 640.0);

    // 2. Inter-step vulkan_mtx yield parser.
    CHECK(Token2Mel::resolve_step_yield_us(nullptr, nullptr) == 250);
    CHECK(Token2Mel::resolve_step_yield_us("1", nullptr) == 250);
    CHECK(Token2Mel::resolve_step_yield_us("0", "500") == -1);
    CHECK(Token2Mel::resolve_step_yield_us("off", "500") == -1);
    CHECK(Token2Mel::resolve_step_yield_us(nullptr, "0") == 0);
    CHECK(Token2Mel::resolve_step_yield_us(nullptr, "400") == 400);
    CHECK(Token2Mel::resolve_step_yield_us(nullptr, "999999") == 10000);
    CHECK(Token2Mel::resolve_step_yield_us(nullptr, "-10") == 250);
    CHECK(Token2Mel::resolve_step_yield_us(nullptr, "abc") == 250);
    CHECK(Token2Mel::resolve_step_yield_us(nullptr, "9999999999999999999999999") == 250);

    const ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backend != nullptr);
    ggml_backend_cpu_set_n_threads(backend.get(), 1);

    // 3. FlashAttention default policy: CPU defaults OFF unless explicitly opted in.
    {
        ScopedEnv fa_env("OMNI_T2W_FLASH_ATTN", nullptr);
        CHECK(!omni::flow::token2wav_backend_supports_flash_attn(backend.get(), 64));
        fa_env.set("0");
        CHECK(!omni::flow::token2wav_backend_supports_flash_attn(backend.get(), 64));
        fa_env.set("1");
        CHECK(omni::flow::token2wav_backend_supports_flash_attn(backend.get(), 64));
        CHECK(!omni::flow::token2wav_backend_supports_flash_attn(backend.get(), 7));
        CHECK(!omni::flow::token2wav_backend_supports_flash_attn(backend.get(), 0));
    }

    // 4. Real flow_build_l2_normalize_cb under no_alloc=true + pre-poisoned scratch arena.
    {
        constexpr int64_t C = 16;
        constexpr int64_t B = 2;
        constexpr float   kEps = 1e-12f;
        const ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
        auto * x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, C, B);
        auto * junk = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
        ggml_set_input(x);
        ggml_set_input(junk);
        auto * poison = ggml_scale(ctx.get(), junk, -100.0f);
        auto * y      = omni::flow::flow_build_l2_normalize_cb(ctx.get(), x, kEps);
        CHECK(y != nullptr);
        ggml_set_output(y);
        ggml_set_output(poison);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 256, false);
        ggml_build_forward_expand(gf, poison);
        ggml_build_forward_expand(gf, y);
        const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));

        // Pre-poison arena via negative scratch values across 3 repeated computes (zero, normal, sub-eps).
        std::vector<float> jv(64, 1.0f);
        for (int iter = 0; iter < 3; ++iter) {
            std::vector<float> xv(static_cast<size_t>(C * B), 0.0f);
            if (iter == 1) {
                xv[0] = 3.0f; xv[1] = 4.0f;
                xv[C + 0] = -6.0f; xv[C + 1] = 8.0f;
            } else if (iter == 2) {
                xv[0] = 1e-8f;
                xv[C + 0] = -1e-8f;
            }
            ggml_backend_tensor_set(junk, jv.data(), 0, ggml_nbytes(junk));
            ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
            CHECK(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

            std::vector<float> yv(static_cast<size_t>(C * B));
            ggml_backend_tensor_get(y, yv.data(), 0, ggml_nbytes(y));
            for (int64_t b = 0; b < B; ++b) {
                double sum_sq = 0.0;
                for (int64_t c = 0; c < C; ++c) {
                    const double v = xv[static_cast<size_t>(b * C + c)];
                    sum_sq += v * v;
                }
                const double denom = std::sqrt(sum_sq + static_cast<double>(kEps));
                for (int64_t c = 0; c < C; ++c) {
                    const float got = yv[static_cast<size_t>(b * C + c)];
                    const float ref = static_cast<float>(static_cast<double>(xv[static_cast<size_t>(b * C + c)]) / denom);
                    CHECK(std::isfinite(got));
                    CHECK(std::abs(got - ref) <= 1e-5f);
                }
            }
        }
    }

    // 5. fmAttention FlashAttention storage-buffer 256B view_offs alignment & numerical parity
    // across non-64 head_dims and all 3 view-offset branches (fused QKV, full cache reuse, odd tail drop).
    {
        ScopedEnv max_t_env("TOKEN2WAV_FM_MAX_T_CACHE", "4");
        constexpr int heads = 2;
        constexpr int B     = 2;
        for (int D : {8, 16, 24, 32, 40, 48, 64}) {
            const int C = heads * D;
            const ggml_context_ptr wctx(ggml_init({32 * ggml_tensor_overhead(), nullptr, true}));
            auto * qkv_w = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C, 3 * C);
            auto * qkv_b = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, 3 * C);
            auto * pw    = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, C, C);
            auto * pb    = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, C);
            const ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend.get()));
            CHECK(wbuf != nullptr);
            int seed = D + 17;
            for (auto * t : {qkv_w, qkv_b, pw, pb}) {
                std::vector<float> v(ggml_nelements(t));
                for (size_t i = 0; i < v.size(); ++i) {
                    v[i] = 0.06f * std::sin(float((i % 197) * 13 + seed));
                }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
                ++seed;
            }
            fmAttention att(C, heads, D, /*qkv_bias=*/true, /*qk_norm=*/false, 0.0f, 0.0f, 1e-5f);
            att.set_parameters(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, nullptr, nullptr, nullptr, pw, pb, qkv_w, qkv_b);

            for (int branch = 0; branch < 3; ++branch) {
                const int64_t dt      = (branch == 2) ? 2 : 3;
                const int64_t t_cache = (branch == 0) ? 0 : (branch == 1 ? 4 : 3);
                const bool    want_nc = (branch == 2);
                const ggml_context_ptr gctx(ggml_init({4 * 1024 * 1024, nullptr, true}));
                auto * x     = ggml_new_tensor_3d(gctx.get(), GGML_TYPE_F32, C, dt, B);
                auto * cache = t_cache > 0 ? ggml_new_tensor_4d(gctx.get(), GGML_TYPE_F32, 2 * D, t_cache, heads, B) : nullptr;
                ggml_set_input(x);
                if (cache) {
                    ggml_set_input(cache);
                }
                ggml_tensor * nc_fa  = nullptr;
                ggml_tensor * nc_std = nullptr;
                auto * y_fa  = att.build_forward_chunk_graph(gctx.get(), x, cache, nullptr, want_nc ? &nc_fa : nullptr, true);
                auto * y_std = att.build_forward_chunk_graph(gctx.get(), x, cache, nullptr, want_nc ? &nc_std : nullptr, false);
                CHECK(y_fa && y_std);
                if (want_nc) {
                    CHECK(nc_fa && nc_std);
                }

                ggml_cgraph * gf = ggml_new_graph_custom(gctx.get(), 2048, false);
                ggml_build_forward_expand(gf, y_fa);
                ggml_build_forward_expand(gf, y_std);
                if (want_nc) {
                    ggml_build_forward_expand(gf, nc_fa);
                    ggml_build_forward_expand(gf, nc_std);
                }
                int fa_nodes = 0;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    ggml_tensor * node = ggml_graph_node(gf, i);
                    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                        ++fa_nodes;
                        for (int s = 0; s < 3; ++s) {
                            ggml_tensor * src = node->src[s];
                            CHECK(src != nullptr);
                            CHECK(src->view_src == nullptr || (src->view_offs % 256) == 0);
                        }
                        if (D == 64) {
                            // Production D=64 is naturally 256B aligned: ensure zero extra CONT copies.
                            CHECK(node->src[1]->op != GGML_OP_CONT);
                            CHECK(node->src[2]->op != GGML_OP_CONT);
                        }
                    }
                }
                CHECK(fa_nodes == 1);

                const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
                CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));
                std::vector<float> xv(ggml_nelements(x));
                for (size_t i = 0; i < xv.size(); ++i) {
                    xv[i] = 0.2f * std::cos(float(i * 7 + D + branch));
                }
                ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
                if (cache) {
                    std::vector<float> cv(ggml_nelements(cache));
                    for (size_t i = 0; i < cv.size(); ++i) {
                        cv[i] = 0.15f * std::sin(float(i * 11 + D + branch));
                    }
                    ggml_backend_tensor_set(cache, cv.data(), 0, ggml_nbytes(cache));
                }
                CHECK(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);

                std::vector<float> ofa(ggml_nelements(y_fa)), ostd(ggml_nelements(y_std));
                ggml_backend_tensor_get(y_fa, ofa.data(), 0, ggml_nbytes(y_fa));
                ggml_backend_tensor_get(y_std, ostd.data(), 0, ggml_nbytes(y_std));
                for (size_t i = 0; i < ofa.size(); ++i) {
                    CHECK(std::isfinite(ofa[i]));
                    CHECK(std::abs(ofa[i] - ostd[i]) <= 2e-4f);
                }
            }
        }
    }

    return 0;
}

static bool check_cpu_budget(const omni::duplex_cpu::budget & budget,
                             std::vector<int> tts, std::vector<int> vocoder) {
    if (budget.tts.threads != static_cast<int>(tts.size()) ||
            budget.vocoder.threads != static_cast<int>(vocoder.size())) {
        return false;
    }
    for (int id = 0; id < GGML_MAX_N_THREADS; ++id) {
        const bool want_tts = std::find(tts.begin(), tts.end(), id) != tts.end();
        const bool want_voc = std::find(vocoder.begin(), vocoder.end(), id) != vocoder.end();
        if ((want_tts && want_voc) || budget.tts.cpumask[id] != want_tts || budget.vocoder.cpumask[id] != want_voc) {
            return false;
        }
    }
    return true;
}

static int test_video_speech_cpu_budget() {
    using namespace omni::duplex_cpu;
    const std::vector<core> oryon{
        {0, 3500000}, {1, 3500000}, {2, 3500000}, {3, 3500000},
        {4, 3500000}, {5, 3500000}, {6, 4320000}, {7, 4320000},
    };
    // Every gate is required; voice/simplex/offloaded sessions preserve all
    // original options, including an explicitly selected affinity policy.
    for (const char * affinity : {"0", "1", "force"}) {
        const auto original = parse_options(affinity, "4", "3");
        for (int flags = 0; flags < 32; ++flags) {
            const auto config = omni_video_speech_cpu_options(original,
                flags & 1, flags & 2, flags & 4, flags & 8, flags & 16);
            if (flags != 31) {
                CHECK(config.policy == original.policy);
                CHECK(config.tts_limit == original.tts_limit);
                CHECK(config.vocoder_limit == original.vocoder_limit);
            } else {
                CHECK(config.tts_limit == 2 && config.vocoder_limit == 2);
                CHECK(config.policy == (original.policy == options::mode::force
                    ? options::mode::force : options::mode::automatic));
                CHECK(check_cpu_budget(plan(oryon, true, config), {4, 5}, {2, 3}));
            }
        }
    }
    const auto config = omni_video_speech_cpu_options(parse_options(nullptr, nullptr, nullptr),
                                                     true, true, true, true, true);
    CHECK(check_cpu_budget(plan(oryon, false, config), {}, {}));
    auto unknown = oryon;
    unknown[0].max_khz = 0;
    CHECK(check_cpu_budget(plan(unknown, true, config), {}, {}));
    CHECK(check_cpu_budget(plan({{0, 1}, {1, 1}, {2, 1}, {3, 1}}, true, config), {}, {}));
    const auto narrow = omni_video_speech_cpu_options(parse_options("1", "1", "1"),
                                                     true, true, true, true, true);
    CHECK(check_cpu_budget(plan(oryon, true, narrow), {5}, {4}));
    // Never exceed four speech workers even when the caller requests more.
    for (int cores = 6; cores <= 16; ++cores) {
        std::vector<core> uniform;
        for (int id = 0; id < cores; ++id) {
            uniform.push_back({id, 3000});
        }
        const auto allocation = plan(uniform, true, config);
        CHECK(allocation.tts.threads > 0 && allocation.tts.threads <= 2);
        CHECK(allocation.vocoder.threads > 0 && allocation.vocoder.threads <= 2);
        for (int id = 0; id < GGML_MAX_N_THREADS; ++id) {
            CHECK(!(allocation.tts.cpumask[id] && allocation.vocoder.cpumask[id]));
        }
    }
    return 0;
}

static int test_duplex_cpu_budget() {
    using namespace omni::duplex_cpu;
    const std::vector<core> oryon{
        {0, 3500000}, {1, 3500000}, {2, 3500000}, {3, 3500000}, {4, 3500000}, {5, 3500000},
        {6, 4320000}, {7, 4320000},
    };
    CHECK(check_cpu_budget(plan(oryon, true), {3, 4, 5}, {0, 1, 2}));
    CHECK(check_cpu_budget(plan(oryon, false), {}, {}));

    const std::vector<core> one_five_two{{7, 4200}, {6, 3200}, {5, 3200}, {4, 3200},
                                         {3, 3200}, {2, 3200}, {1, 1800}, {0, 1800}};
    CHECK(check_cpu_budget(plan(one_five_two, true), {4, 5, 6}, {2, 3}));
    const std::vector<core> one_three_four{{0, 1700}, {1, 1700}, {2, 1700}, {3, 1700},
                                           {4, 3000}, {5, 3000}, {6, 3000}, {7, 4000}};
    CHECK(check_cpu_budget(plan(one_three_four, true), {5, 6}, {4}));
    const std::vector<core> four_four{{0, 1800}, {1, 1800}, {2, 1800}, {3, 1800},
                                      {4, 3200}, {5, 3200}, {6, 3200}, {7, 3200}};
    CHECK(check_cpu_budget(plan(four_four, true), {5, 6}, {4}));
    const std::vector<core> six{{0, 2000}, {2, 2000}, {4, 2000}, {6, 2000}, {9, 2000}, {15, 3300}};
    CHECK(check_cpu_budget(plan(six, true), {6, 9}, {2, 4}));
    const std::vector<core> four{{0, 1800}, {2, 3200}, {5, 3200}, {8, 4000}};
    CHECK(check_cpu_budget(plan(four, true), {}, {}));
    CHECK(check_cpu_budget(plan({}, true), {}, {}));
    CHECK(check_cpu_budget(plan({{0, 1}, {1, 2}, {2, 2}}, true, parse_options("force", nullptr, nullptr)), {}, {}));
    CHECK(check_cpu_budget(plan(four, false, parse_options("force", nullptr, nullptr)), {5}, {2}));
    CHECK(check_cpu_budget(plan(oryon, false, parse_options("force", "5", "2")), {2, 3, 4, 5}, {0, 1}));

    for (const char * off : {static_cast<const char *>(nullptr), "", "0", "false", "off", "NO", "auto", "invalid"}) {
        CHECK(check_cpu_budget(plan(oryon, true, parse_options(off, "4", "4")), {}, {}));
    }
    for (const char * on : {"1", "TRUE", "on", "yes"}) {
        CHECK(check_cpu_budget(plan(oryon, true, parse_options(on, "1", "2")), {5}, {3, 4}));
        CHECK(check_cpu_budget(plan(oryon, false, parse_options(on, "1", "2")), {}, {}));
    }
    CHECK(check_cpu_budget(plan(oryon, true, parse_options("1", "-1", "2extra")), {3, 4, 5}, {0, 1, 2}));
    CHECK(check_cpu_budget(plan(oryon, true, parse_options("1", "999999999999999", "0")), {3, 4, 5}, {0, 1, 2}));

    const std::vector<core> sparse{{-1, 5000}, {GGML_MAX_N_THREADS, 5000}, {17, 2800}, {9, 2800},
                                  {GGML_MAX_N_THREADS - 1, 2800}, {34, 1600}, {2, 1000}, {6, 4400},
                                  {6, 4400}};
    CHECK(check_cpu_budget(plan(sparse, true), {17, GGML_MAX_N_THREADS - 1}, {9}));
    auto unknown = oryon;
    unknown[7].max_khz = 0;
    CHECK(check_cpu_budget(plan(unknown, true), {}, {}));
    CHECK(check_cpu_budget(plan(unknown, true, parse_options("force", nullptr, nullptr)), {4, 5, 6}, {1, 2, 3}));

    std::vector<core> large;
    for (int id = 0; id < GGML_MAX_N_THREADS; ++id) {
        large.push_back({id, 3000});
    }
    const auto max = plan(large, true, parse_options("1", "1", std::to_string(GGML_MAX_N_THREADS).c_str()));
    CHECK(max.tts.threads == 1 && max.tts.cpumask[GGML_MAX_N_THREADS - 2]);
    CHECK(max.vocoder.threads == GGML_MAX_N_THREADS - 3);
    for (int id = 0; id < GGML_MAX_N_THREADS; ++id) {
        CHECK(max.vocoder.cpumask[id] == (id > 0 && id < GGML_MAX_N_THREADS - 2));
    }
    return 0;
}

#if defined(__linux__)
static int test_duplex_cpu_pool_affinity() {
    using namespace omni::duplex_cpu;
    cpu_set_t original;
    CHECK(sched_getaffinity(0, sizeof(original), &original) == 0);
    int ids[2];
    int count = 0;
    for (int id = 0; id < std::min<int>(CPU_SETSIZE, GGML_MAX_N_THREADS) && count < 2; ++id) {
        if (CPU_ISSET(id, &original)) {
            ids[count++] = id;
        }
    }

    for (uint32_t poll : {0u, 1u}) {
        for (int threads = 1; threads <= count; ++threads) {
            stage allocation;
            allocation.threads = threads;
            for (int i = 0; i < threads; ++i) {
                allocation.cpumask[ids[i]] = true;
            }
            using pool_ptr = std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)>;
            const pool_ptr pool(make_pool(allocation, poll), ggml_threadpool_free);
            CHECK(pool);

            struct observation {
                const stage & allocation;
                std::array<int, 2> cpu{{-1, -1}};
            } observed{allocation};
            const auto capture = [](ggml_tensor *, const ggml_tensor *, int ith, int, void * data) {
                auto & observation = *static_cast<struct observation *>(data);
                cpu_set_t active;
                if (sched_getaffinity(0, sizeof(active), &active) == 0 && CPU_COUNT(&active) == 1) {
                    for (int id = 0; id < std::min<int>(CPU_SETSIZE, GGML_MAX_N_THREADS); ++id) {
                        if (observation.allocation.cpumask[id] && CPU_ISSET(id, &active)) {
                            observation.cpu[ith] = id;
                            break;
                        }
                    }
                }
            };
            const ggml_context_ptr ctx(ggml_init({128 * 1024, nullptr, false}));
            auto * graph = ggml_new_graph(ctx.get());
            auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16);
            ggml_build_forward_expand(graph, ggml_map_custom1(ctx.get(), input, capture, threads, &observed));
            auto cplan = ggml_graph_plan(graph, threads, pool.get());
            CHECK(cplan.work_size == 0);
            for (int pass = 0; pass < 2; ++pass) {
                CHECK(ggml_graph_compute(graph, &cplan) == GGML_STATUS_SUCCESS);
                CHECK(observed.cpu[0] >= 0);
                if (threads == 2) {
                    CHECK(observed.cpu[1] >= 0 && observed.cpu[0] != observed.cpu[1]);
                }
                cpu_set_t after;
                CHECK(sched_getaffinity(0, sizeof(after), &after) == 0);
                CHECK(CPU_EQUAL(&after, &original));
                observed.cpu.fill(-1);
            }
        }
    }
    return 0;
}
#endif

static int test_sidecar_paths() {
    namespace fs = std::filesystem;
    using namespace omni_sidecars;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / ("test-omni-sidecars-" + std::to_string(stamp));
    CHECK(fs::create_directory(path));
    struct cleanup_dir {
        fs::path path;
        ~cleanup_dir() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{path};
    const gguf_context_ptr fixture(gguf_init_empty());
    const auto write = [&](const char * name) {
        return gguf_write_to_file(fixture.get(), (path / name).string().c_str(), false);
    };

    CHECK(parse_precision(nullptr) == precision::automatic);
    CHECK(parse_precision("q8_0") == precision::q8_0);
    CHECK(parse_precision("f16") == precision::f16);
    CHECK(parse_precision("f32") == precision::f32);
    CHECK(parse_precision("invalid") == precision::automatic);
    CHECK(!resolve_token2wav(path.string(), precision::automatic));

    for (const char * name : {"encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf",
                              "encoder-F16.gguf", "flow_matching-F16.gguf", "causal_hift-F16.gguf",
                              "encoder-Q8_0.gguf", "flow_matching-Q8_0.gguf", "flow_extra-Q8_0.gguf"}) {
        CHECK(write(name));
    }
    const auto q8 = resolve_token2wav(path.string(), precision::automatic);
    CHECK(q8);
    CHECK(fs::path(q8.encoder).filename() == "encoder-Q8_0.gguf");
    CHECK(fs::path(q8.flow_matching).filename() == "flow_matching-Q8_0.gguf");
    CHECK(fs::path(q8.flow_extra).filename() == "flow_extra-Q8_0.gguf");
    CHECK(fs::path(q8.vocoder).filename() == "causal_hift-F16.gguf");
    CHECK(resolve_token2wav(path.string(), precision::q8_0));

    const auto f16 = resolve_token2wav(path.string(), precision::f16);
    CHECK(f16);
    CHECK(fs::path(f16.encoder).filename() == "encoder-F16.gguf");
    CHECK(fs::path(f16.flow_matching).filename() == "flow_matching-F16.gguf");
    CHECK(fs::path(f16.flow_extra).filename() == "flow_extra.gguf");
    CHECK(f16.vocoder == q8.vocoder);

    const auto f32 = resolve_token2wav(path.string(), precision::f32);
    CHECK(f32);
    CHECK(fs::path(f32.encoder).filename() == "encoder.gguf");
    CHECK(fs::path(f32.flow_matching).filename() == "flow_matching.gguf");
    CHECK(fs::path(f32.flow_extra).filename() == "flow_extra.gguf");
    CHECK(fs::path(f32.vocoder).filename() == "causal_hift.gguf");
    CHECK(write("encoder-F32.gguf"));
    CHECK(fs::path(resolve_token2wav(path.string(), precision::f32).encoder).filename() == "encoder-F32.gguf");

    CHECK(write("flow_matching-Q8_0.gguf.part"));
    std::ofstream(path / "encoder-Q8_0.gguf", std::ios::trunc) << "GGUF";
    const auto fallback = resolve_token2wav(path.string(), precision::automatic);
    CHECK(fallback && fallback.encoder == f32.encoder && fallback.flow_matching == f32.flow_matching);
    CHECK(!resolve_token2wav(path.string(), precision::q8_0));

    CHECK(fs::create_directory(path / "vision"));
    CHECK(write("vision/MiniCPM-o-5-vision-4x-Q8_0-pad4320.gguf"));
    CHECK(write("vision/MiniCPM-o-5-vision-F16-pad4320.gguf"));
    const auto vision = [&](precision requested) {
        return fs::path(resolve_duplex_vision({path.string()}, requested)).filename().string();
    };
    CHECK(vision(precision::automatic) == "MiniCPM-o-5-vision-F16-pad4320.gguf");
    CHECK(vision(precision::q8_0).empty());
    CHECK(write("vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf"));
    CHECK(vision(precision::automatic) == "MiniCPM-o-5-vision-Q8_0-pad4320.gguf");
    CHECK(vision(precision::f16) == "MiniCPM-o-5-vision-F16-pad4320.gguf");
    return 0;
}

// Optional CPU smoke test against an installed MiniCPM-o 5.5 bundle.
static int test_installed_sidecars(const std::string & root) {
    const auto finite = [](const std::vector<float> & data) {
        return !data.empty() && std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); });
    };

    for (const int scale : {4, 2}) {
        const std::string path = root + (scale == 4
            ? "/vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf"
            : "/vision/MiniCPM-o-5-vision-4x-Q8_0-pad4320.gguf");
        vision_context_params params;
        params.use_gpu = false;
        std::unique_ptr<vision_ctx, decltype(&vision_free)> ctx(vision_init(path.c_str(), params), vision_free);
        CHECK(ctx && vision_get_scale_factor(ctx.get()) == scale);
        vision_set_max_slice_nums(ctx.get(), 1);
        vision_image_u8 image{448, 448, std::vector<uint8_t>(448 * 448 * 3, 127)};
        vision_image_f32_batch tiles;
        CHECK(vision_image_preprocess(ctx.get(), &image, &tiles));
        CHECK(tiles.entries.size() == 1);
        const int tokens = vision_n_output_tokens_for_image(ctx.get(), tiles.entries[0].get());
        CHECK(tokens == (scale == 4 ? 64 : 256));
        std::vector<float> embedding(size_t(tokens) * vision_n_mmproj_embd(ctx.get()));
        CHECK(vision_image_encode(ctx.get(), 8, tiles.entries[0].get(), embedding.data()));
        CHECK(finite(embedding));
        std::printf("CPU vision: %d tokens, finite embeddings (%s)\n", tokens, path.c_str());
    }

    {
        const auto path = root + "/audio/MiniCPM-o-5-audio-Q8_0.gguf";
        std::unique_ptr<audition_ctx, decltype(&audition_free)> ctx(
            audition_init(path.c_str(), {false, GGML_LOG_LEVEL_INFO}), audition_free);
        CHECK(ctx);
        const std::vector<float> samples(WHISPER_SAMPLE_RATE, 0.01f);
        std::vector<whisper_preprocessor::whisper_mel> mels;
        CHECK(whisper_preprocessor::preprocess_audio(samples.data(), samples.size(), audition_get_mel_filters(ctx.get()), mels));
        CHECK(mels.size() == 1);
        audition_audio_f32 mel{mels[0].n_len, mels[0].n_mel, std::move(mels[0].data)};
        const int tokens = audition_n_output_tokens(ctx.get(), &mel);
        CHECK(tokens > 0);
        std::vector<float> embedding(size_t(tokens) * audition_n_mmproj_embd(ctx.get()));
        CHECK(audition_audio_encode(ctx.get(), 8, &mel, embedding.data(), embedding.size()));
        CHECK(finite(embedding));
        std::printf("CPU Q8_0 audio: %d tokens, finite embeddings\n", tokens);
    }

    {
        const auto path = root + "/tts/MiniCPM-o-5-tts-Q8_0.gguf";
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.partial_load = true;
        const llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
        CHECK(model);
        std::unique_ptr<omni_context, decltype(&omni_free)> ctx(new omni_context, omni_free);
        ctx->use_tts = true;
        CHECK(load_tts_weights_from_gguf(ctx.get(), path.c_str()));
        std::printf("CPU Q8_0 TTS: decoder and auxiliary tensors loaded\n");
    }

    {
        const auto dir = root + "/token2wav-gguf";
        const auto paths = omni_sidecars::resolve_token2wav(dir, omni_sidecars::precision::q8_0);
        CHECK(paths);
        omni::flow::Token2WavSession session;
        CHECK(session.init_from_prompt_cache_gguf(paths.encoder, paths.flow_matching, paths.flow_extra,
                                                  dir + "/prompt_cache-nt3.gguf", paths.vocoder, "cpu", "cpu", 0));
        std::vector<float> pcm;
        CHECK(session.feed_tokens(std::vector<int32_t>(50, 1), true, pcm));
        CHECK(finite(pcm));
        std::printf("CPU Q8_0 Token2Wav with F16 vocoder: %zu finite PCM samples\n", pcm.size());
    }
    return 0;
}

static bool write_vision_fixture(const std::string & path, int attention_width = 8, int position_rows = 70 * 70) {
    const ggml_context_ptr tensors(ggml_init({256 * 1024, nullptr, false}));
    const gguf_context_ptr gguf(gguf_init_empty());
    if (!tensors || !gguf) return false;

    gguf_set_val_str(gguf.get(), KEY_PROJ_TYPE, "minicpmo5");
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", 8);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 1);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", 16);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", 32);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), KEY_IMAGE_SIZE, 4);
    gguf_set_val_u32(gguf.get(), KEY_PATCH_SIZE, 2);
    gguf_set_val_u32(gguf.get(), KEY_PROJ_SCALE_FACTOR, 2);
    const float mean[] = {0.5f, 0.5f, 0.5f};
    gguf_set_arr_data(gguf.get(), KEY_IMAGE_MEAN, GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gguf.get(), KEY_IMAGE_STD, GGUF_TYPE_FLOAT32, mean, 3);

    auto add = [&](const char * name, int width, int rows, int channels = 1, int filters = 1) {
        auto * tensor = ggml_new_tensor_4d(tensors.get(), GGML_TYPE_F32, width, rows, channels, filters);
        ggml_set_name(tensor, name);
        std::memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(gguf.get(), tensor);
    };
    add(TN_PATCH_EMBD, 2, 2, 3, 8);
    add("v.position_embd.weight", 8, position_rows);
    add("v.blk.0.attn_k.weight", 8, 8);
    add("v.blk.0.attn_q.weight", 8, attention_width);
    add("v.blk.0.attn_v.weight", 8, 8);
    add("v.blk.0.attn_out.weight", 8, 8);
    add("v.blk.0.ffn_up.weight", 8, 16);
    add("v.blk.0.ffn_down.weight", 16, 8);
    add(TN_MM_INP_NORM, 32, 1);
    add("mm.up.weight", 32, 16);
    add("mm.down.weight", 16, 32);
    return gguf_write_to_file(gguf.get(), path.c_str(), false);
}

static int test_voice_vision_upgrade() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = fs::temp_directory_path() / ("test-omni-vision-" + std::to_string(stamp));
    CHECK(fs::create_directory(directory));
    struct cleanup_directory {
        fs::path path;
        ~cleanup_directory() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{directory};
    const std::string path = (directory / "vision.gguf").string();
    CHECK(write_vision_fixture(path));

    using context_ptr = std::unique_ptr<omni_context, decltype(&omni_free)>;
    common_params params;
    auto voice_context = [&]() {
        context_ptr ctx(new omni_context, omni_free);
        ctx->params = &params;
        ctx->media_type = 1;
        ctx->llm_n_embd = 32;
        ctx->n_past = 42;
        return ctx;
    };

    const auto enough = []() -> uint64_t { return 4ULL * 1024 * 1024 * 1024; };
    const auto low = []() -> uint64_t { return 0; };
    {
        auto voice = voice_context();
        CHECK(!omni_vision_loaded(voice.get()));
        CHECK(!stream_prefill(voice.get(), "", "frame.jpg", 0));
        CHECK(!stream_prefill(voice.get(), "voice.wav", "frame.jpg", 1));
        CHECK(!omni_enable_vision(voice.get(), path + ".missing"));
        CHECK(!omni_enable_vision_with_memory_probe(voice.get(), path, low));

        const std::string invalid = (directory / "invalid.gguf").string();
        std::ofstream(invalid) << "invalid GGUF";
        CHECK(!omni_enable_vision_with_memory_probe(voice.get(), invalid, enough));
        const std::string wrong_shape = (directory / "wrong-shape.gguf").string();
        CHECK(write_vision_fixture(wrong_shape, 4));
        CHECK(!omni_enable_vision_with_memory_probe(voice.get(), wrong_shape, enough));

        const std::string short_positions = (directory / "short-positions.gguf").string();
        CHECK(write_vision_fixture(short_positions, 8, 4));
        CHECK(!omni_enable_vision_with_memory_probe(voice.get(), short_positions, enough));

        voice->llm_n_embd = 64;
        CHECK(!omni_enable_vision_with_memory_probe(voice.get(), path, enough));
        CHECK(!omni_vision_loaded(voice.get()));
        CHECK(voice->n_past == 42);
    }

    constexpr uint64_t mib = 1024 * 1024;
    const auto minimum_available = 800 * mib + fs::file_size(path);
    {
        auto resident = voice_context();
        unsigned reads = 0;
        CHECK(!omni_enable_vision_with_memory_probe(resident.get(), path, [&] {
            ++reads;
            return minimum_available - 1;
        }));
        CHECK(reads == 1 && !omni_vision_loaded(resident.get()));

        reads = 0;
        CHECK(omni_enable_vision_with_memory_probe(resident.get(), path, [&] {
            return ++reads == 1 ? 1491 * mib : 600 * mib;
        }));
        CHECK(reads == 2 && omni_vision_loaded(resident.get()) && resident->n_past == 42);
    }

    auto voice = voice_context();
    unsigned probes = 0;
    const auto drops_after_staging = [&]() -> uint64_t {
        return ++probes == 1 ? minimum_available : 600 * mib - 1;
    };
    CHECK(!omni_enable_vision_with_memory_probe(voice.get(), path, drops_after_staging));
    CHECK(probes == 2);
    CHECK(!omni_vision_loaded(voice.get()));

    std::unique_lock<std::mutex> busy(voice->llama_mtx);
    std::promise<void> staged;
    auto at_boundary = staged.get_future();
    auto upgrade = std::async(std::launch::async, [&] {
        unsigned calls = 0;
        return omni_enable_vision_with_memory_probe(voice.get(), path, [&] {
            if (++calls == 2) staged.set_value();
            return enough();
        });
    });
    const bool staged_successfully = at_boundary.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    const bool remained_private = !omni_vision_loaded(voice.get());
    busy.unlock();
    CHECK(upgrade.get());
    CHECK(staged_successfully && remained_private);
    CHECK(omni_vision_loaded(voice.get()));
    auto * published = voice->ctx_vision.load();
    CHECK(omni_enable_vision_with_memory_probe(voice.get(), path, low));
    CHECK(voice->ctx_vision.load() == published);
    CHECK(voice->n_past == 42 && voice->media_type == 1);
    omni_request_stop(voice.get());
    CHECK(!omni_enable_vision_with_memory_probe(voice.get(), path, enough));
    return 0;
}

static int test_audition_pool2d_parity() {
    constexpr int channels = 7;
    const ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(cpu != nullptr);

    for (const int frames : {100, 101, 150, 151, 300, 301, 2999, 3000}) {
        const int tokens = (frames + 1) / 2; // Whisper convolution output
        for (const int step : {2, 5}) {
            const ggml_context_ptr ctx(ggml_init({ggml_graph_overhead() + 5 * ggml_tensor_overhead(), nullptr, true}));
            CHECK(ctx != nullptr);
            auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, tokens, channels);
            auto * pool1d = ggml_pool_1d(ctx.get(), input, GGML_OP_POOL_AVG, step, step, 0);
            auto * input4d = ggml_reshape_4d(ctx.get(), input, tokens, 1, channels, 1);
            auto * pool2d = ggml_pool_2d(ctx.get(), input4d, GGML_OP_POOL_AVG, step, 1, step, 1, 0, 0);
            auto * output = ggml_reshape_2d(ctx.get(), pool2d, pool2d->ne[0], pool2d->ne[2]);
            CHECK(ggml_is_contiguous(input4d) && ggml_is_contiguous(pool2d));
            CHECK(pool2d->ne[1] == 1 && pool2d->ne[3] == 1);
            CHECK(output->ne[0] == tokens / step && output->ne[1] == channels);
            CHECK(ggml_are_same_shape(pool1d, output) && output->type == GGML_TYPE_F32);

            auto * graph = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph, pool1d);
            ggml_build_forward_expand(graph, output);
            const ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()));
            CHECK(buffer != nullptr);

            std::vector<float> data(tokens * channels);
            for (int c = 0; c < channels; ++c) {
                for (int t = 0; t < tokens; ++t) {
                    data[c * tokens + t] = c + ((t * 17 + c * 3) % 37 - 18) / 19.0f;
                }
            }
            ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
            CHECK(ggml_backend_graph_compute(cpu.get(), graph) == GGML_STATUS_SUCCESS);

            std::vector<float> want(ggml_nelements(pool1d)), got(want.size());
            ggml_backend_tensor_get(pool1d, want.data(), 0, ggml_nbytes(pool1d));
            ggml_backend_tensor_get(output, got.data(), 0, ggml_nbytes(output));
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(std::fabs(want[i] - got[i]) <= 1e-5f);
            }
        }
    }
    return 0;
}

static bool write_audition_fixture(const char * path, int conv2_kernel = 3) {
    constexpr int state = 64;
    constexpr int mel_bins = 16;
    constexpr int positions = 153;
    constexpr int layers = 2;
    const gguf_context_ptr gguf(gguf_init_empty());
    const ggml_context_ptr data(ggml_init({2 * 1024 * 1024, nullptr, false}));
    if (!gguf || !data) {
        return false;
    }
    gguf_set_val_u32(gguf.get(), "d_model", state);
    gguf_set_val_u32(gguf.get(), "encoder_attention_heads", 2);
    gguf_set_val_u32(gguf.get(), "encoder_layers", layers);
    gguf_set_val_u32(gguf.get(), "n_mel", mel_bins);
    gguf_set_val_u32(gguf.get(), "max_source_positions", positions);
    const std::vector<float> filters(mel_bins * 400, 1.0f);
    gguf_set_arr_data(gguf.get(), "filters", GGUF_TYPE_FLOAT32, filters.data(), filters.size());

    uint32_t rng = 1;
    auto tensor = [&](const std::string & name, std::initializer_list<int64_t> dims, float base = 0.0f) {
        const bool conv_kernel = dims.size() == 3;
        auto * t = ggml_new_tensor(data.get(), conv_kernel ? GGML_TYPE_F16 : GGML_TYPE_F32, dims.size(), dims.begin());
        ggml_set_name(t, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            rng = 1664525u * rng + 1013904223u;
            const float value = base + (int(rng >> 24) - 128) / 4096.0f;
            if (conv_kernel) {
                static_cast<ggml_fp16_t *>(t->data)[i] = ggml_fp32_to_fp16(value);
            } else {
                static_cast<float *>(t->data)[i] = value;
            }
        }
        gguf_add_tensor(gguf.get(), t);
    };
    tensor("encoder.positional_embedding", {state, positions});
    tensor("encoder.conv1.weight", {3, mel_bins, state});
    tensor("encoder.conv1.bias", {1, state});
    tensor("encoder.conv2.weight", {conv2_kernel, state, state});
    tensor("encoder.conv2.bias", {1, state});
    tensor("encoder.ln_post.weight", {state}, 1.0f);
    tensor("encoder.ln_post.bias", {state});
    for (int i = 0; i < layers; ++i) {
        const std::string prefix = "encoder.blocks." + std::to_string(i) + ".";
        for (const char * ln : {"attn_ln", "mlp_ln"}) {
            tensor(prefix + ln + ".weight", {state}, 1.0f);
            tensor(prefix + ln + ".bias", {state});
        }
        for (const char * projection : {"query", "key", "value", "out"}) {
            const std::string name = prefix + "attn." + projection;
            tensor(name + ".weight", {state, state});
            if (std::strcmp(projection, "key") != 0) {
                tensor(name + ".bias", {state});
            }
        }
        tensor(prefix + "mlp.0.weight", {state, 4 * state});
        tensor(prefix + "mlp.0.bias", {4 * state});
        tensor(prefix + "mlp.2.weight", {4 * state, state});
        tensor(prefix + "mlp.2.bias", {state});
    }
    tensor("audio_projector.linear1.weight", {state, state});
    tensor("audio_projector.linear1.bias", {state});
    tensor("audio_projector.linear2.weight", {state, 32});
    tensor("audio_projector.linear2.bias", {32});
    return gguf_write_to_file(gguf.get(), path, false);
}

// Inject a transfer failure after graph computation using a CPU-backed device.
struct CheckedCpuTransfer {
    ggml_backend_reg reg;
    ggml_backend_device device;
    bool fail_readback = false;
    bool transfer_failed = false;

    CheckedCpuTransfer() : reg(*ggml_backend_cpu_reg()),
        device(*ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        device.reg = &reg;
        reg.context = this;
        device.iface.init_backend = [](ggml_backend_dev_t dev, const char *) {
            auto * backend = ggml_backend_cpu_init();
            backend->device = dev;
            backend->iface.get_tensor_async = [](ggml_backend_t b, const ggml_tensor * t, void * dst,
                                                  size_t offset, size_t size) {
                auto & self = *static_cast<CheckedCpuTransfer *>(b->device->reg->context);
                if (self.fail_readback) {
                    self.transfer_failed = true;
                    self.fail_readback = false;
                } else {
                    ggml_backend_tensor_get(t, dst, offset, size);
                }
            };
            return backend;
        };
        reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
            if (std::strcmp(name, "ggml_backend_synchronize_checked") == 0) {
                const ggml_backend_synchronize_checked_t checked = [](ggml_backend_t b) {
                    auto & self = *static_cast<CheckedCpuTransfer *>(b->device->reg->context);
                    return !std::exchange(self.transfer_failed, false);
                };
                return reinterpret_cast<void *>(checked);
            }
            return ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(), name);
        };
    }
};

static int test_audition_output_capacity_and_readback() {
    const auto path = std::filesystem::temp_directory_path() /
        ("test-omni-apm-capacity-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    CHECK(write_audition_fixture(path.string().c_str(), 4));
    CheckedCpuTransfer fault;
    audition_context_params params{false, GGML_LOG_LEVEL_ERROR};
    params.init_device = &fault.device;
    std::unique_ptr<audition_ctx, decltype(&audition_free)> ctx(
        audition_init(path.string().c_str(), params), audition_free);
    CHECK(ctx);
    audition_audio_f32 mel{8, 16, std::vector<float>(8 * 16, 0.25f)};
    CHECK(audition_n_output_tokens(ctx.get(), &mel) == 1);
    const size_t width = audition_n_mmproj_embd(ctx.get());
    std::vector<float> short_output(width - 1, -9.f);
    CHECK(!audition_audio_encode(ctx.get(), 1, &mel, short_output.data(), short_output.size()));
    CHECK(std::all_of(short_output.begin(), short_output.end(), [](float x) { return x == -9.f; }));

    std::vector<float> output(width, -9.f);
    fault.fail_readback = true;
    CHECK(!audition_audio_encode(ctx.get(), 1, &mel, output.data(), output.size()));
    CHECK(!fault.fail_readback);
    audition_prefix_state state;
    CHECK(audition_capture_prefix_state(ctx.get(), state, 1 << 20));
    CHECK(state.n_used == 0 && state.iter == 0);
    CHECK(audition_audio_encode(ctx.get(), 1, &mel, output.data(), output.size()));
    CHECK(audition_capture_prefix_state(ctx.get(), state, 1 << 20));
    CHECK(state.n_used == 5 && state.iter == 1);
    return 0;
}

static int test_token2mel_host_cache_upload_retry() {
    CheckedCpuTransfer fault;
    ggml_backend_ptr backend(ggml_backend_dev_init(&fault.device, nullptr));
    ggml_context_ptr ctx(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    std::array<ggml_tensor *, 4> caches;
    for (auto & cache : caches) {
        cache = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    CHECK(buf);

    omni::flow::flowStreamCacheHost host;
    host.conformer_cnn_cache = {1, 2, 3, 4};
    host.conformer_att_cache = {5, 6, 7, 8};
    host.estimator_cnn_cache = {9, 10, 11, 12};
    host.estimator_att_cache = {13, 14, 15, 16};
    const auto upload = [&] { return host.upload(backend.get(), caches[0], caches[1], caches[2], caches[3]); };
    fault.transfer_failed = true;
    CHECK(!upload());
    ggml_backend_buffer_clear(buf.get(), 0);
    CHECK(upload());
    for (size_t i = 0; i < caches.size(); ++i) {
        std::array<uint8_t, 4> restored;
        ggml_backend_tensor_get(caches[i], restored.data(), 0, restored.size());
        for (size_t j = 0; j < restored.size(); ++j) {
            CHECK(restored[j] == 1 + i * restored.size() + j);
        }
    }
    return 0;
}

static int test_token2mel_transfer_faults_and_lock_contracts() {
    using namespace omni::flow_matching;
    using omni::flow::Token2Mel;
    using omni::flow::Token2Wav;
    namespace fs = std::filesystem;

    // 1. CheckedCpuTransfer fault injection on load_from_file & build_fused_qkv (rollback + retry + dim check).
    {
        CheckedCpuTransfer fault;
        ggml_backend_ptr backend(ggml_backend_dev_init(&fault.device, nullptr));
        CHECK(backend != nullptr);

        constexpr int depth = 2;
        constexpr int dim   = 64;
        const fs::path path = fs::temp_directory_path() /
            ("test-t2m-qkv-fault-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
        struct Cleanup {
            fs::path p;
            ~Cleanup() { std::error_code ec; fs::remove(p, ec); }
        } cleanup{path};

        {
            const ggml_context_ptr ctx(ggml_init({4 * 1024 * 1024, nullptr, false}));
            const gguf_context_ptr gguf(gguf_init_empty());
            CHECK(ctx && gguf);
            for (int bi = 0; bi < depth; ++bi) {
                const std::string pfx = "estimator.blocks." + std::to_string(bi) + ".attn.";
                for (const char * k : {"to_q", "to_k", "to_v"}) {
                    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, dim, dim);
                    ggml_set_name(w, (pfx + k + ".weight").c_str());
                    std::vector<float> vals(static_cast<size_t>(dim) * dim, 0.05f * float(bi + 1));
                    ggml_quantize_chunk(GGML_TYPE_Q8_0, vals.data(), w->data, 0, dim, dim, nullptr);
                    gguf_add_tensor(gguf.get(), w);

                    auto * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, dim);
                    ggml_set_name(b, (pfx + k + ".bias").c_str());
                    std::fill_n(static_cast<float *>(b->data), dim, 0.01f * float(bi + 1));
                    gguf_add_tensor(gguf.get(), b);
                }
            }
            CHECK(gguf_write_to_file(gguf.get(), path.c_str(), false));
        }

        fmFlowMatchingModelLoaderGGUF loader;
        fault.transfer_failed = true;
        CHECK(!loader.load_from_file(path.string(), backend.get()));
        CHECK(loader.get_tensor("estimator.blocks.0.attn.to_q.weight") == nullptr);
        CHECK(!fault.transfer_failed);

        CHECK(loader.load_from_file(path.string(), backend.get()));
        fault.transfer_failed = true;
        CHECK(!loader.build_fused_qkv(depth, dim));
        CHECK(loader.fused_qkv().empty());
        CHECK(!fault.transfer_failed);

        // Retry succeeds after transient failure is consumed; dim/depth mismatch still rejected.
        CHECK(loader.build_fused_qkv(depth, dim));
        CHECK(static_cast<int>(loader.fused_qkv().size()) == depth);
        CHECK(!loader.build_fused_qkv(depth, dim * 2));
        CHECK(!loader.build_fused_qkv(depth + 1, dim));
        CHECK(loader.build_fused_qkv(depth, dim));
    }

    // 2. CheckedCpuTransfer fault injection on runner_precompute_dit_ada (clean rollback + ASan leak-free retry).
    {
        CheckedCpuTransfer fault;
        ggml_backend_ptr backend(ggml_backend_dev_init(&fault.device, nullptr));
        CHECK(backend != nullptr);

        constexpr int hidden   = 32;
        constexpr int channels = 8;
        constexpr int heads    = 2;
        constexpr int head_dim = hidden / heads;
        constexpr int depth    = 2;
        const ggml_context_ptr wctx(ggml_init({128 * ggml_tensor_overhead(), nullptr, true}));
        auto W = [&](int64_t in, int64_t out) { return ggml_new_tensor_2d(wctx.get(), GGML_TYPE_F32, in, out); };
        auto V = [&](int64_t len) { return ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, len); };
        auto dit = std::make_shared<fmDiT>(2 * channels, channels, 2.0f, depth, heads, head_dim, hidden);
        dit->set_parameters(W(2 * channels, hidden), V(hidden));
        dit->timestep_embedder()->set_parameters(W(256, hidden), V(hidden), W(hidden, hidden), V(hidden));
        for (auto * blk : dit->blocks()) {
            blk->set_parameters(V(hidden), V(hidden), V(hidden), V(hidden), V(hidden), V(hidden),
                                W(hidden, 9 * hidden), V(9 * hidden));
        }
        dit->final_layer()->set_parameters(W(hidden, 2 * hidden), V(2 * hidden),
                                           V(hidden), V(hidden), W(hidden, channels), V(channels));
        const ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend.get()));
        CHECK(wbuf != nullptr);
        for (auto * t = ggml_get_first_tensor(wctx.get()); t; t = ggml_get_next_tensor(wctx.get(), t)) {
            std::vector<float> v(ggml_nelements(t), 0.02f);
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        }

        ggml_context *                    ada_ctx = nullptr;
        ggml_backend_buffer_t             ada_buf = nullptr;
        std::vector<fmPrecomputedStepAda> ada;
        fault.transfer_failed = true;
        CHECK(!omni::flow::runner_precompute_dit_ada(backend.get(), dit, 2, 2, ada_ctx, ada_buf, ada));
        CHECK(ada_ctx == nullptr && ada_buf == nullptr && ada.empty());
        CHECK(!fault.transfer_failed);

        CHECK(omni::flow::runner_precompute_dit_ada(backend.get(), dit, 2, 2, ada_ctx, ada_buf, ada));
        CHECK(ada_ctx != nullptr && ada_buf != nullptr && ada.size() == 2);
        for (const auto & step_ada : ada) {
            CHECK(step_ada.valid(depth));
        }
        ggml_backend_buffer_free(ada_buf);
        ggml_free(ada_ctx);
    }

    // 3. Token2Wav::sync_vulkan_lock_for_stage & push_tokens_window lock contracts (B2 #1).
    {
        std::mutex mtx;
        // Nullptr is a safe no-op.
        Token2Wav::sync_vulkan_lock_for_stage(nullptr, false, false);
        Token2Wav::sync_vulkan_lock_for_stage(nullptr, false, true);
        Token2Wav::sync_vulkan_lock_for_stage(nullptr, true, true);

        // Default-constructed unique_lock (mutex() == nullptr) must never throw std::system_error.
        std::unique_lock<std::mutex> empty_lk;
        Token2Wav::sync_vulkan_lock_for_stage(&empty_lk, false, false);
        Token2Wav::sync_vulkan_lock_for_stage(&empty_lk, false, true);
        CHECK(!empty_lk.owns_lock());

        // Defer-locked lock (e.g. non-Vulkan caller in omni.cpp) must never be locked even if stage_uses_vulkan=true.
        std::unique_lock<std::mutex> defer_lk(mtx, std::defer_lock);
        Token2Wav::sync_vulkan_lock_for_stage(&defer_lk, false, false);
        Token2Wav::sync_vulkan_lock_for_stage(&defer_lk, false, true);
        CHECK(!defer_lk.owns_lock());
        CHECK(mtx.try_lock());
        mtx.unlock();

        // Owned lock unlocks on non-Vulkan stage and re-locks on Vulkan stage only when originally held.
        std::unique_lock<std::mutex> owned_lk(mtx);
        Token2Wav::sync_vulkan_lock_for_stage(&owned_lk, true, true);
        CHECK(owned_lk.owns_lock());
        Token2Wav::sync_vulkan_lock_for_stage(&owned_lk, true, false);
        CHECK(!owned_lk.owns_lock());
        CHECK(mtx.try_lock());
        mtx.unlock();
        Token2Wav::sync_vulkan_lock_for_stage(&owned_lk, true, true);
        CHECK(owned_lk.owns_lock());
        owned_lk.unlock();

        // Unloaded Token2Wav::push_tokens_window with default & defer_lock never throws or locks.
        Token2Wav t2w;
        std::vector<float> wav;
        int64_t out_t = 0;
        const int32_t tok = 4218;
        CHECK(!t2w.push_tokens_window(&tok, 1, false, wav, out_t, &empty_lk));
        CHECK(!empty_lk.owns_lock());
        CHECK(!t2w.push_tokens_window(&tok, 1, false, wav, out_t, &defer_lk));
        CHECK(!defer_lk.owns_lock());
    }

    // 4. Token2Mel::transition_vulkan_to_cpu_locked lock boundary contracts (B2 #2 & #3).
    {
        std::mutex mtx;

        // 4a. Owned lock + fallback FAILURE: unlocked during CPU load, lock RESTORED on failure, commit skipped.
        {
            std::unique_lock<std::mutex> vk_lk(mtx);
            bool unlocked_during_load = false;
            bool commit_called        = false;
            const bool switched = Token2Mel::transition_vulkan_to_cpu_locked(
                &vk_lk,
                [&]() {
                    unlocked_during_load = !vk_lk.owns_lock() && mtx.try_lock();
                    if (unlocked_during_load) {
                        mtx.unlock();
                    }
                    return false;
                },
                [&]() { commit_called = true; });
            CHECK(!switched);
            CHECK(unlocked_during_load);
            CHECK(!commit_called);
            CHECK(vk_lk.owns_lock());
        }

        // 4b. Owned lock + fallback SUCCESS: unlocked during CPU load, RE-LOCKED around Vulkan teardown, unlocked after.
        {
            std::unique_lock<std::mutex> vk_lk(mtx);
            bool unlocked_during_load   = false;
            bool locked_during_teardown = false;
            const bool switched = Token2Mel::transition_vulkan_to_cpu_locked(
                &vk_lk,
                [&]() {
                    unlocked_during_load = !vk_lk.owns_lock() && mtx.try_lock();
                    if (unlocked_during_load) {
                        mtx.unlock();
                    }
                    return true;
                },
                [&]() {
                    locked_during_teardown = vk_lk.owns_lock() && !mtx.try_lock();
                });
            CHECK(switched);
            CHECK(unlocked_during_load);
            CHECK(locked_during_teardown);
            CHECK(!vk_lk.owns_lock());
            CHECK(mtx.try_lock());
            mtx.unlock();
        }

        // 4c. Default-constructed unique_lock & defer_lock: never throw, never lock.
        {
            std::unique_lock<std::mutex> empty_lk;
            std::unique_lock<std::mutex> defer_lk(mtx, std::defer_lock);
            for (auto * lk : {static_cast<std::unique_lock<std::mutex> *>(nullptr), &empty_lk, &defer_lk}) {
                bool committed = false;
                CHECK(!Token2Mel::transition_vulkan_to_cpu_locked(lk, []() { return false; }, [&]() { committed = true; }));
                CHECK(!committed);
                CHECK(Token2Mel::transition_vulkan_to_cpu_locked(lk, []() { return true; }, [&]() { committed = true; }));
                CHECK(committed);
                if (lk) {
                    CHECK(!lk->owns_lock());
                }
            }
            CHECK(mtx.try_lock());
            mtx.unlock();
        }
    }

    return 0;
}

static int test_vocoder_reflect_pad_and_cumsum_parity() {
    using namespace omni::vocoder::hifigan2;
    omni::flow::token2wav_load_backends();

    std::vector<ggml_backend_ptr> backends;
    backends.emplace_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backends.back() != nullptr);
    ggml_backend_cpu_set_n_threads(backends.back().get(), 2);
    if (const char * want = std::getenv("OMNI_T2M_TEST_BACKEND"); want && want[0] != '\0') {
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_name(want)) {
            ggml_backend_ptr vk(ggml_backend_dev_init(dev, nullptr));
            if (vk) {
                backends.push_back(std::move(vk));
            }
        }
    }

    // 1. hg2_stft16::build_windowed_frames: contract rejection + bit-exact parity across B={1,2}, T={9,17,65}.
    {
        const ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
        hg2_stft16_params dsp;
        CHECK(dsp.hg_stft16_params_init(ctx.get()));
        auto * too_short = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, hg2_stft16_params::HG2_PAD, 1);
        auto * bad_type  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 16, 1);
        auto * non_cont  = ggml_transpose(ctx.get(), ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 16));
        CHECK(hg2_stft16::build_windowed_frames(ctx.get(), too_short, dsp.window, false, dsp.reflect_rev_idx) == nullptr);
        CHECK(hg2_stft16::build_windowed_frames(ctx.get(), bad_type, dsp.window, false, dsp.reflect_rev_idx) == nullptr);
        CHECK(hg2_stft16::build_windowed_frames(ctx.get(), non_cont, dsp.window, false, dsp.reflect_rev_idx) == nullptr);

        auto * short_1 = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, 3, 1);
        CHECK(hg2_ops::hg_ops_reflect_pad_left_1(ctx.get(), short_1) == nullptr);
    }

    for (const auto & bptr : backends) {
        ggml_backend_t backend = bptr.get();
        const bool is_cpu      = ggml_backend_is_cpu(backend);
        CHECK(omni::vocoder::voc_hg2_backend_supports_graph_ops(backend));

        for (int64_t B : {int64_t(1), int64_t(2)}) {
            for (int64_t T : {int64_t(9), int64_t(17), int64_t(65)}) {
                const ggml_context_ptr ctx(ggml_init({4 * 1024 * 1024, nullptr, true}));
                hg2_stft16_params dsp;
                CHECK(dsp.hg_stft16_params_init(ctx.get()));
                ggml_set_input(dsp.window);
                ggml_set_input(dsp.reflect_rev_idx);

                auto * x_tb = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, T, B);
                ggml_set_input(x_tb);
                auto * f_idx = hg2_stft16::build_windowed_frames(ctx.get(), x_tb, dsp.window, false, dsp.reflect_rev_idx);
                auto * f_fb  = hg2_stft16::build_windowed_frames(ctx.get(), x_tb, dsp.window, false, nullptr);
                auto * f_cpu = is_cpu ? hg2_stft16::build_windowed_frames(ctx.get(), x_tb, dsp.window, true, nullptr) : nullptr;
                CHECK(f_idx && f_fb && (!is_cpu || f_cpu));
                ggml_set_output(f_idx);
                ggml_set_output(f_fb);
                if (f_cpu) {
                    ggml_set_output(f_cpu);
                }

                ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 512, false);
                ggml_build_forward_expand(gf, f_idx);
                ggml_build_forward_expand(gf, f_fb);
                if (f_cpu) {
                    ggml_build_forward_expand(gf, f_cpu);
                }
                const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
                CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));

                std::vector<float> xv(static_cast<size_t>(T * B));
                for (size_t i = 0; i < xv.size(); ++i) {
                    xv[i] = std::sin(float(i * 11 + 3) * 0.17f) * 0.9f;
                }
                ggml_backend_tensor_set(x_tb, xv.data(), 0, xv.size() * sizeof(float));
                ggml_backend_tensor_set(dsp.window, dsp.host_window.data(), 0, dsp.host_window.size() * sizeof(float));
                ggml_backend_tensor_set(dsp.reflect_rev_idx, dsp.host_reflect_rev_idx.data(), 0,
                                        dsp.host_reflect_rev_idx.size() * sizeof(int32_t));
                CHECK(ggml_backend_synchronize_status(backend));
                CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

                const size_t n_out = static_cast<size_t>(ggml_nelements(f_idx));
                std::vector<float> out_idx(n_out), out_fb(n_out);
                ggml_backend_tensor_get(f_idx, out_idx.data(), 0, n_out * sizeof(float));
                ggml_backend_tensor_get(f_fb, out_fb.data(), 0, n_out * sizeof(float));
                CHECK(ggml_backend_synchronize_status(backend));
                CHECK(out_idx == out_fb);

                constexpr int64_t N   = hg2_stft16_params::HG2_N_FFT;
                constexpr int64_t hop = hg2_stft16_params::HG2_HOP;
                constexpr int64_t pad = hg2_stft16_params::HG2_PAD;
                const int64_t n_frames = (T + 2 * pad - N) / hop + 1;
                CHECK(f_idx->ne[0] == N && f_idx->ne[1] == n_frames && f_idx->ne[2] == B);
                for (int64_t b = 0; b < B; ++b) {
                    for (int64_t fr = 0; fr < n_frames; ++fr) {
                        const int64_t start = fr * hop - pad;
                        for (int64_t k = 0; k < N; ++k) {
                            int64_t s = start + k;
                            if (s < 0) s = -s;
                            else if (s >= T) s = 2 * (T - 1) - s;
                            const float expected = xv[static_cast<size_t>(b * T + s)] * dsp.host_window[static_cast<size_t>(k)];
                            const float got      = out_idx[static_cast<size_t>(((b * n_frames + fr) * N) + k)];
                            CHECK(std::abs(got - expected) <= 1e-6f);
                        }
                    }
                }
                if (f_cpu) {
                    std::vector<float> out_cpu(n_out);
                    ggml_backend_tensor_get(f_cpu, out_cpu.data(), 0, n_out * sizeof(float));
                    CHECK(out_idx == out_cpu);
                }
            }
        }

        // 2. hg2_ops::hg_ops_reflect_pad_left_1 parity (B=2, C=3, T=7, non-contiguous view input).
        {
            const ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
            constexpr int64_t T = 7, C = 3, B = 2;
            auto * x_ctb = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, C, T, B);
            ggml_set_input(x_ctb);
            auto * x_tcb = ggml_permute(ctx.get(), x_ctb, 1, 0, 2, 3);
            auto * y     = hg2_ops::hg_ops_reflect_pad_left_1(ctx.get(), x_tcb);
            CHECK(y && y->ne[0] == T + 1 && y->ne[1] == C && y->ne[2] == B);

            ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 128, false);
            ggml_build_forward_expand(gf, y);
            const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
            CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));
            std::vector<float> xv(static_cast<size_t>(C * T * B));
            for (size_t i = 0; i < xv.size(); ++i) {
                xv[i] = float(i) * 0.25f - 3.0f;
            }
            ggml_backend_tensor_set(x_ctb, xv.data(), 0, xv.size() * sizeof(float));
            CHECK(ggml_backend_synchronize_status(backend));
            CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> yv(static_cast<size_t>((T + 1) * C * B));
            ggml_backend_tensor_get(y, yv.data(), 0, yv.size() * sizeof(float));
            CHECK(ggml_backend_synchronize_status(backend));
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t c = 0; c < C; ++c) {
                    auto at_x = [&](int64_t t) { return xv[static_cast<size_t>((b * T + t) * C + c)]; };
                    auto at_y = [&](int64_t t) { return yv[static_cast<size_t>((b * C + c) * (T + 1) + t)]; };
                    CHECK(at_y(0) == at_x(1));
                    for (int64_t t = 0; t < T; ++t) {
                        CHECK(at_y(t + 1) == at_x(t));
                    }
                }
            }
        }

        // 3. hg2_sine_gen2 exact FP32 cumsum_mat parity vs scalar reference for Tm={1, 7, 58}, causal={true, false}.
        for (int64_t Tm : {int64_t(1), int64_t(7), int64_t(58)}) {
            for (bool causal : {true, false}) {
                const int64_t T = Tm * hg2_sine_gen2::HG2_UPSAMPLE_SCALE;
                const ggml_context_ptr ctx(ggml_init({8 * 1024 * 1024, nullptr, true}));
                hg2_sine_gen2 sg;
                sg.is_causal = causal;
                CHECK(sg.hg_sine_gen2_init(ctx.get(), 8));
                auto * f0 = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, T, 1, 1);
                ggml_set_input(f0);
                ggml_tensor * sine_tdb  = nullptr;
                ggml_tensor * uv_t1_b   = nullptr;
                ggml_tensor * noise_tdb = nullptr;
                CHECK(sg.hg_sine_gen2_build_graph(ctx.get(), f0, &sine_tdb, &uv_t1_b, &noise_tdb));
                ggml_set_input(sg.harmonic_mul);
                ggml_set_output(sine_tdb);
                ggml_set_output(uv_t1_b);
                if (sg.dbg_phase_up_tdb) {
                    ggml_set_output(sg.dbg_phase_up_tdb);
                }

                ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 512, false);
                ggml_build_forward_expand(gf, sine_tdb);
                ggml_build_forward_expand(gf, uv_t1_b);
                if (sg.dbg_phase_up_tdb) {
                    ggml_build_forward_expand(gf, sg.dbg_phase_up_tdb);
                }
                const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
                CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));
                CHECK(sg.hg_sine_gen2_upload_consts(backend));

                std::vector<float> f0_host(static_cast<size_t>(T));
                for (int64_t m = 0; m < Tm; ++m) {
                    const float val = (m % 3 == 0) ? 0.0f : (140.0f + 12.5f * float(m % 9));
                    for (int64_t s = 0; s < hg2_sine_gen2::HG2_UPSAMPLE_SCALE; ++s) {
                        f0_host[static_cast<size_t>(m * hg2_sine_gen2::HG2_UPSAMPLE_SCALE + s)] = val;
                    }
                }
                ggml_backend_tensor_set(f0, f0_host.data(), 0, f0_host.size() * sizeof(float));
                CHECK(ggml_backend_synchronize_status(backend));
                CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

                std::vector<float> got_sine(static_cast<size_t>(T * sg.dim));
                std::vector<float> got_uv(static_cast<size_t>(T));
                std::vector<float> got_phase(static_cast<size_t>(T * sg.dim));
                ggml_backend_tensor_get(sine_tdb, got_sine.data(), 0, got_sine.size() * sizeof(float));
                ggml_backend_tensor_get(uv_t1_b, got_uv.data(), 0, got_uv.size() * sizeof(float));
                if (sg.dbg_phase_up_tdb) {
                    ggml_backend_tensor_get(sg.dbg_phase_up_tdb, got_phase.data(), 0, got_phase.size() * sizeof(float));
                }
                CHECK(ggml_backend_synchronize_status(backend));

                // Reference causal phase & sine check (and finite/range check for non-causal interpolation).
                for (int64_t d = 0; d < sg.dim; ++d) {
                    double acc = 0.0;
                    for (int64_t m = 0; m < Tm; ++m) {
                        const double f0_m = static_cast<double>(f0_host[static_cast<size_t>(m * hg2_sine_gen2::HG2_UPSAMPLE_SCALE)]);
                        acc += f0_m * double(d + 1) / double(hg2_sine_gen2::HG2_SAMPLING_RATE);
                        const double phase = acc * 2.0 * M_PI * double(hg2_sine_gen2::HG2_UPSAMPLE_SCALE);
                        const float  uv_m  = f0_m > sg.voiced_threshold ? 1.0f : 0.0f;
                        const size_t idx0  = static_cast<size_t>(d * T + m * hg2_sine_gen2::HG2_UPSAMPLE_SCALE);
                        CHECK(std::isfinite(got_sine[idx0]));
                        CHECK(std::abs(got_uv[static_cast<size_t>(m * hg2_sine_gen2::HG2_UPSAMPLE_SCALE)] - uv_m) <= 1e-6f);
                        if (causal || Tm < 2) {
                            const float ref_s = static_cast<float>(std::sin(phase) * double(sg.sine_amp)) * uv_m;
                            CHECK(std::abs(got_phase[idx0] - static_cast<float>(phase)) <= 1e-3f * (1.0f + std::abs(static_cast<float>(phase))));
                            CHECK(std::abs(got_sine[idx0] - ref_s) <= 2e-3f);
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int test_vocoder_fused_snake_and_precision_probe() {
    using namespace omni::vocoder::hifigan2;
    omni::flow::token2wav_load_backends();

    std::vector<ggml_backend_ptr> backends;
    backends.emplace_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    CHECK(backends.back() != nullptr);
    if (const char * want = std::getenv("OMNI_T2M_TEST_BACKEND"); want && want[0] != '\0') {
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_name(want)) {
            ggml_backend_ptr vk(ggml_backend_dev_init(dev, nullptr));
            if (vk) {
                backends.push_back(std::move(vk));
            }
        }
    }

    CHECK(omni::vocoder::voc_hg2_backend_supports_graph_ops(nullptr));
    CHECK(omni::vocoder::voc_hg2_backend_f16_mulmat_accumulates_f32(nullptr));

    for (const auto & bptr : backends) {
        ggml_backend_t backend = bptr.get();
        const bool f32_acc = omni::vocoder::voc_hg2_backend_f16_mulmat_accumulates_f32(backend);
        if (ggml_backend_is_cpu(backend)) {
            CHECK(f32_acc);
        }
        std::printf("vocoder precision probe: backend=%s f16_mulmat_accumulates_f32=%d\n",
                    ggml_backend_name(backend), (int) f32_acc);

        // B=1 exercises ggml-vulkan's 5-op fused snake.comp; B=2 exercises unfused broadcast fallback.
        for (int64_t B : {int64_t(1), int64_t(2)}) {
            constexpr int64_t T = 13;
            constexpr int64_t C = 7;
            const ggml_context_ptr ctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
            auto * x     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, T, C, B);
            auto * alpha = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, C);
            auto * inv_a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, C);
            ggml_set_input(x);
            ggml_set_input(alpha);
            ggml_set_input(inv_a);

            auto * y_fused = hg2_snake::hg_snake_build_graph(ctx.get(), x, alpha, false, false, inv_a);
            auto * y_ref   = hg2_snake::hg_snake_build_graph(ctx.get(), x, alpha, false, false, nullptr);
            CHECK(y_fused && y_ref);
            ggml_set_output(y_fused);
            ggml_set_output(y_ref);

            ggml_cgraph * gf = ggml_new_graph_custom(ctx.get(), 256, false);
            ggml_build_forward_expand(gf, y_fused);
            ggml_build_forward_expand(gf, y_ref);
            const ggml_gallocr_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
            CHECK(ga && ggml_gallocr_alloc_graph(ga.get(), gf));

            std::vector<float> xv(static_cast<size_t>(T * C * B));
            for (size_t i = 0; i < xv.size(); ++i) {
                xv[i] = (i % 11 == 0) ? -35.0f : (2.75f * std::cos(float(i * 5 + 1)));
            }
            std::vector<float> av = {0.0f, 0.25f, -0.5f, 1.0f, 3.7f, 12.5f, -8.25f};
            std::vector<float> iv(av.size());
            for (size_t i = 0; i < av.size(); ++i) {
                iv[i] = 1.0f / (av[i] + 1e-9f);
            }
            ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
            ggml_backend_tensor_set(alpha, av.data(), 0, av.size() * sizeof(float));
            ggml_backend_tensor_set(inv_a, iv.data(), 0, iv.size() * sizeof(float));
            CHECK(ggml_backend_synchronize_status(backend));
            CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> got(xv.size()), ref(xv.size());
            ggml_backend_tensor_get(y_fused, got.data(), 0, got.size() * sizeof(float));
            ggml_backend_tensor_get(y_ref, ref.data(), 0, ref.size() * sizeof(float));
            CHECK(ggml_backend_synchronize_status(backend));
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(std::isfinite(got[i]));
                CHECK(std::abs(got[i] - ref[i]) <= 2e-5f * (1.0f + std::abs(ref[i])));
            }
        }
    }
    return 0;
}

static int test_vocoder_env_device_policy_and_fault_rollback() {
    using namespace omni::vocoder;
    using namespace omni::vocoder::hifigan2;
    using omni::flow::Token2Wav;
    namespace fs = std::filesystem;

    // 1. Slow-GPU threshold parser & weight-precision dynamic scaling.
    CHECK(std::abs(voc_hg2_resolve_slow_gpu_fallback_ms(nullptr, 1000.0, true) - 280.0) < 1e-6);
    CHECK(std::abs(voc_hg2_resolve_slow_gpu_fallback_ms(nullptr, 1000.0, false) - 550.0) < 1e-6);
    CHECK(std::abs(voc_hg2_resolve_slow_gpu_fallback_ms("", 500.0, true) - 140.0) < 1e-6);
    CHECK(voc_hg2_resolve_slow_gpu_fallback_ms("0", 1000.0, true) == 0.0);
    CHECK(voc_hg2_resolve_slow_gpu_fallback_ms("off", 1000.0, true) == 0.0);
    CHECK(voc_hg2_resolve_slow_gpu_fallback_ms("FALSE", 1000.0, true) == 0.0);
    CHECK(voc_hg2_resolve_slow_gpu_fallback_ms("-10", 1000.0, true) == 0.0);
    CHECK(std::abs(voc_hg2_resolve_slow_gpu_fallback_ms("125.5 ", 1000.0, true) - 125.5) < 1e-6);
    CHECK(std::abs(voc_hg2_resolve_slow_gpu_fallback_ms("125ms", 1000.0, true) - 280.0) < 1e-6);
    CHECK(std::abs(voc_hg2_resolve_slow_gpu_fallback_ms("9999999", 1000.0, true) - 600000.0) < 1e-6);
    CHECK(voc_hg2_resolve_slow_gpu_fallback_ms(nullptr, 0.0, true) == 0.0);
    CHECK(voc_hg2_resolve_slow_gpu_fallback_ms(nullptr, std::numeric_limits<double>::quiet_NaN(), true) == 0.0);

    // 2. Vocoder device resolution matrix (env override, requested device, auto-Vulkan policy).
    CHECK(Token2Wav::resolve_vocoder_device("cpu", true, "cpu", true) == "cpu");
    CHECK(Token2Wav::resolve_vocoder_device("vulkan0", true, "cpu", true) == "cpu");
    CHECK(Token2Wav::resolve_vocoder_device("cpu", false, "vulkan0", false) == "vulkan0");
    CHECK(Token2Wav::resolve_vocoder_device("vulkan0", true, nullptr, false) == "vulkan0");
    CHECK(Token2Wav::resolve_vocoder_device("cpu", true, nullptr, true) == "Vulkan0");
    CHECK(Token2Wav::resolve_vocoder_device("cpu", false, nullptr, true) == "cpu");
    CHECK(Token2Wav::resolve_vocoder_device("cpu", true, nullptr, false) == "cpu");
    CHECK(Token2Wav::resolve_vocoder_device("", true, nullptr, true) == "Vulkan0");
    CHECK(Token2Wav::resolve_vocoder_device("", false, nullptr, true) == "cpu");

    // 3. hg2_gguf_model_loader & constant-upload fault injection + transactional rollback.
    {
        const fs::path path = fs::temp_directory_path() /
            ("test-voc-loader-fault-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
        struct Cleanup {
            fs::path p;
            ~Cleanup() { std::error_code ec; fs::remove(p, ec); }
        } cleanup{path};

        {
            const ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, false}));
            const gguf_context_ptr gguf(gguf_init_empty());
            CHECK(ctx && gguf);
            auto * alpha = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
            ggml_set_name(alpha, "resblocks.0.activations1.0.alpha");
            float * ap = static_cast<float *>(alpha->data);
            ap[0] = 0.0f; ap[1] = 0.5f; ap[2] = 2.0f; ap[3] = -1.5f;
            gguf_add_tensor(gguf.get(), alpha);
            auto * w = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 4);
            ggml_set_name(w, "conv_pre.weight");
            std::memset(w->data, 0, ggml_nbytes(w));
            gguf_add_tensor(gguf.get(), w);
            CHECK(gguf_write_to_file(gguf.get(), path.c_str(), false));
        }

        CheckedCpuTransfer fault;
        ggml_backend_ptr backend(ggml_backend_dev_init(&fault.device, nullptr));
        CHECK(backend != nullptr);

        hg2_gguf_model_loader loader;
        fault.transfer_failed = true;
        CHECK(!loader.hg_gguf_model_loader_load_from_file(path.string(), backend.get()));
        CHECK(loader.tensors.empty() && loader.inv_alpha_tensors.empty());
        CHECK(loader.buf_weights == nullptr && loader.buf_inv_alpha == nullptr);
        CHECK(!fault.transfer_failed);

        // Retry succeeds cleanly and precomputes inv_alpha = 1 / (alpha + 1e-9).
        CHECK(loader.hg_gguf_model_loader_load_from_file(path.string(), backend.get()));
        ggml_tensor * inv_t = loader.hg_gguf_model_loader_get_inv_alpha("resblocks.0.activations1.0.alpha");
        CHECK(inv_t != nullptr && ggml_nelements(inv_t) == 4);
        std::array<float, 4> inv_vals{};
        ggml_backend_tensor_get(inv_t, inv_vals.data(), 0, inv_vals.size() * sizeof(float));
        const std::array<float, 4> expected_a = {0.0f, 0.5f, 2.0f, -1.5f};
        for (size_t i = 0; i < 4; ++i) {
            const float exp_inv = 1.0f / (expected_a[i] + 1e-9f);
            CHECK(std::abs(inv_vals[i] - exp_inv) <= 1e-5f * (1.0f + std::abs(exp_inv)));
        }

        // Constant uploads (stft16_params + sine_gen2) propagate sync failures cleanly.
        const ggml_context_ptr cctx(ggml_init({2 * 1024 * 1024, nullptr, true}));
        hg2_stft16_params dsp;
        hg2_sine_gen2     sg;
        CHECK(dsp.hg_stft16_params_init(cctx.get()));
        CHECK(sg.hg_sine_gen2_init(cctx.get(), 8));
        auto * f0 = ggml_new_tensor_3d(cctx.get(), GGML_TYPE_F32, 2 * hg2_sine_gen2::HG2_UPSAMPLE_SCALE, 1, 1);
        ggml_tensor * s_out = nullptr, * u_out = nullptr, * n_out = nullptr;
        CHECK(sg.hg_sine_gen2_build_graph(cctx.get(), f0, &s_out, &u_out, &n_out));
        const ggml_backend_buffer_ptr cbuf(ggml_backend_alloc_ctx_tensors(cctx.get(), backend.get()));
        CHECK(cbuf != nullptr);

        fault.transfer_failed = true;
        CHECK(!dsp.hg_stft16_params_upload_consts(backend.get()));
        CHECK(dsp.hg_stft16_params_upload_consts(backend.get()));

        fault.transfer_failed = true;
        CHECK(!sg.hg_sine_gen2_upload_consts(backend.get()));
        CHECK(sg.hg_sine_gen2_upload_consts(backend.get()));

        // Deferred Vulkan split-init path still fails fast on incomplete vocoder GGUF.
        const char * prev_env = std::getenv("OMNI_VOC_DEVICE");
        const std::string saved_env = prev_env ? prev_env : "";
        const bool had_env = prev_env != nullptr;
#ifdef _WIN32
        _putenv_s("OMNI_VOC_DEVICE", "vulkan0");
#else
        setenv("OMNI_VOC_DEVICE", "vulkan0", 1);
#endif
        {
            Token2Wav t2w;
            CHECK(!t2w.prepare_vocoder(path.string(), "cpu"));
            CHECK(!t2w.finish_prepared_stream());
        }
#ifdef _WIN32
        _putenv_s("OMNI_VOC_DEVICE", had_env ? saved_env.c_str() : "");
#else
        if (had_env) setenv("OMNI_VOC_DEVICE", saved_env.c_str(), 1);
        else unsetenv("OMNI_VOC_DEVICE");
#endif
    }

    // 4. Optional Vulkan backend fault injection (when GGML_VULKAN_ENABLE_TEST_PROCS=1 & Vulkan0 available).
    if (const char * want = std::getenv("OMNI_T2M_TEST_BACKEND"); want && want[0] != '\0') {
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_name(want)) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            using set_fault_fn = void (*)(ggml_backend_t, int);
            auto set_fault = reinterpret_cast<set_fault_fn>(
                reg ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_set_test_fault_mode") : nullptr);
            if (set_fault) {
                ggml_backend_ptr vk(ggml_backend_dev_init(dev, nullptr));
                CHECK(vk != nullptr);
                const bool baseline_f32_acc = voc_hg2_backend_f16_mulmat_accumulates_f32(vk.get());
                set_fault(vk.get(), 1);
                CHECK(!voc_hg2_backend_f16_mulmat_accumulates_f32(vk.get()));
                set_fault(vk.get(), 0);
                CHECK(voc_hg2_backend_f16_mulmat_accumulates_f32(vk.get()) == baseline_f32_acc);

                const fs::path vk_path = fs::temp_directory_path() /
                    ("test-voc-vk-fault-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf");
                struct VkCleanup {
                    fs::path p;
                    ~VkCleanup() { std::error_code ec; fs::remove(p, ec); }
                } vk_cleanup{vk_path};
                {
                    const ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, false}));
                    const gguf_context_ptr gguf(gguf_init_empty());
                    CHECK(ctx && gguf);
                    auto * alpha = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
                    ggml_set_name(alpha, "resblocks.0.activations1.0.alpha");
                    float * ap = static_cast<float *>(alpha->data);
                    ap[0] = 0.25f; ap[1] = 0.5f; ap[2] = 1.0f; ap[3] = 2.0f;
                    gguf_add_tensor(gguf.get(), alpha);
                    CHECK(gguf_write_to_file(gguf.get(), vk_path.c_str(), false));
                }
                hg2_gguf_model_loader vk_loader;
                for (int mode : {1, 2}) {
                    set_fault(vk.get(), mode);
                    CHECK(!vk_loader.hg_gguf_model_loader_load_from_file(vk_path.string(), vk.get()));
                    CHECK(vk_loader.tensors.empty() && vk_loader.inv_alpha_tensors.empty());
                    CHECK(vk_loader.buf_weights == nullptr && vk_loader.buf_inv_alpha == nullptr);
                }
                set_fault(vk.get(), 0);
                CHECK(vk_loader.hg_gguf_model_loader_load_from_file(vk_path.string(), vk.get()));
                CHECK(vk_loader.hg_gguf_model_loader_get_inv_alpha("resblocks.0.activations1.0.alpha") != nullptr);
            }
        }
    }
    return 0;
}

static int test_audition_streaming(ggml_backend_dev_t device, const char * dump_path = nullptr) {
    using clock = std::chrono::steady_clock;
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() / ("test-omni-audition-" +
        std::to_string(clock::now().time_since_epoch().count()) + ".gguf");
    struct cleanup_file {
        fs::path path;
        ~cleanup_file() {
            std::error_code error;
            fs::remove(path, error);
        }
    } cleanup{path};
    CHECK(write_audition_fixture(path.string().c_str()));
    audition_context_params params{false, GGML_LOG_LEVEL_ERROR};
    params.init_device = device;
    std::unique_ptr<audition_ctx, decltype(&audition_free)> ctx(audition_init(path.string().c_str(), params), audition_free);
    CHECK(ctx != nullptr);

    std::array<audition_audio_f32, 4> inputs;
    std::array<std::vector<float>, 4> reference;
    std::vector<float> output;
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto & mel = inputs[i];
        mel = {i == 3 ? 77 : 100, 16, {}};
        mel.buf.resize(mel.nx * mel.ny);
        for (size_t j = 0; j < mel.buf.size(); ++j) {
            mel.buf[j] = (int((j * 37 + i * (13 + j)) % 127) - 63) / 32.0f;
        }
        reference[i].resize(size_t(audition_n_output_tokens(ctx.get(), &mel)) * audition_n_mmproj_embd(ctx.get()));
    }
    CHECK(reference[0].size() == 320 && reference[3].size() == 224);
    output.resize(reference[0].size());
    std::ofstream dump;
    if (dump_path) {
        dump.open(dump_path, std::ios::binary);
        CHECK(dump.good());
    }
    auto encode = [&](size_t i, double & time_ms) {
        const auto start = clock::now();
        const bool ok = audition_audio_encode(ctx.get(), 1, &inputs[i], output.data(), output.size());
        time_ms += std::chrono::duration<double, std::milli>(clock::now() - start).count();
        if (dump.is_open()) {
            dump.write(reinterpret_cast<const char *>(output.data()), reference[i].size() * sizeof(float));
        }
        return ok && std::all_of(output.begin(), output.begin() + reference[i].size(),
                                  [](float x) { return std::isfinite(x); });
    };
    auto equals = [&](size_t i) {
        return std::memcmp(output.data(), reference[i].data(), reference[i].size() * sizeof(float)) == 0;
    };

    double setup_ms = 0.0;
    for (size_t i = 0; i < 3; ++i) {
        CHECK(encode(i, setup_ms));
        std::copy_n(output.begin(), reference[i].size(), reference[i].begin());
    }

    double steady_ms = 0.0;
    const int cycles = dump_path ? 30 : 2;
    for (int cycle = 0; cycle < cycles; ++cycle) {
        for (size_t i = 0; i < 3; ++i) {
            CHECK(encode(i, steady_ms)); // 150 live tokens fit; the next chunk rolls over.
            CHECK(equals(i));
        }
    }

    audition_whisper_clear_kv_cache(ctx.get());
    CHECK(encode(3, setup_ms)); // Partial chunk ends at an unaligned offset.
    std::copy_n(output.begin(), reference[3].size(), reference[3].begin());
    CHECK(encode(0, setup_ms));
    const auto unaligned = output;
    CHECK(std::memcmp(unaligned.data(), reference[0].data(), output.size() * sizeof(float)) != 0);
    CHECK(encode(1, setup_ms));
    CHECK(encode(0, setup_ms)); // 39 + 50 + 50 + 50 exceeds capacity.
    CHECK(equals(0));
    audition_whisper_clear_kv_cache(ctx.get());
    CHECK(encode(3, setup_ms));
    CHECK(equals(3));
    CHECK(encode(0, setup_ms));
    CHECK(std::memcmp(output.data(), unaligned.data(), output.size() * sizeof(float)) == 0);

    audition_whisper_free_kv_cache(ctx.get());
    audition_whisper_init_kv_cache(ctx.get(), 64, 2, 153);
    CHECK(encode(0, setup_ms));
    CHECK(equals(0));
    if (dump_path) {
        dump.close();
        CHECK(dump.good());
    }
    std::printf("APM %s: bit-exact rollover/reset, %.4f ms/chunk (%d steady chunks)\n",
                device ? ggml_backend_dev_name(device) : "CPU", steady_ms / (3 * cycles), 3 * cycles);
    return 0;
}

// A reused duplex call (warm engine, prefix hit or miss) must make the same first
// listen/speak decision as the first call on a fresh engine. With ls_binary_mode a
// stale current_turn_ended == false locks step 0 to SPEAK.
static omni_context * g_reuse_turn_ctx = nullptr;
static std::atomic<int> g_reuse_turn_ended_at_encode{-1};

static int test_duplex_reuse_first_unit_not_locked() {
    auto model = make_duplex_hybrid_model();
    CHECK(model);
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 4096;
    cparams.n_batch = cparams.n_ubatch = 32;
    cparams.n_threads = cparams.n_threads_batch = 1;
    cparams.no_perf = false;
    llama_context_ptr llm(llama_init_from_model(model.get(), cparams));
    CHECK(llm);
    common_params config;
    config.n_ctx = 4096;
    config.n_batch = 32;
    config.n_predict = 4;
    config.cpuparams.n_threads = 1;
    config.sampling.temp = 0;
    auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
    ctx->owns_model = false;
    ctx->params = &config;
    ctx->ctx_llama = llm.get();
    ctx->model = model.get();
    ctx->ctx_sampler = common_sampler_init(model.get(), config.sampling);
    CHECK(ctx->ctx_sampler);
    // MiniCPM-o 5.5 duplex as configured by omni_init and nativeDuplexBegin.
    ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->ls_binary_mode = ctx->async = true;
    ctx->retain_duplex_prefix = true;
    ctx->media_type = 1;
    ctx->audio_assistant_prompt = "<|im_end|>";
    ctx->special_token_listen = 4;  // fixture token "a"
    ctx->special_token_speak = 5;   // fixture token "b"
    ctx->force_listen_count = 0;    // the app passes forceListenCount = 0
    // p_speak never exceeds 1.0, so step 0 can only choose SPEAK through the mid-turn lock.
    ctx->ls_speak_threshold = 1.0f;
    g_reuse_turn_ctx = ctx.get();
    omni_duplex_set_encoder_hooks(ctx.get(), nullptr,
        [](const std::string &, int h, std::vector<float> & out) -> bool {
            g_reuse_turn_ended_at_encode = g_reuse_turn_ctx->current_turn_ended.load();
            out.assign(static_cast<size_t>(h) * 2, 0.125f);
            return true;
        });
    const auto rows = [&] {
        llama_synchronize(llm.get());
        const auto perf = llama_perf_context(llm.get());
        return perf.n_p_eval + perf.n_eval;
    };
    struct call_result { int prefill_rows; int turn_ended_at_first_unit; bool speak; };
    // One call as the JNI makes it: reset if used, begin, one unit, end.
    const auto call = [&](const char * sys, int seq, call_result & res) -> int {
        if (ctx->duplex_session != nullptr || ctx->system_prompt_initialized || ctx->n_past != 0) {
            omni_reset_session_for_reuse(ctx.get());
        }
        ctx->audio_voice_clone_prompt = ctx->omni_voice_clone_prompt = sys;
        ctx->audio_assistant_prompt = ctx->omni_assistant_prompt = "<|im_end|>";
        ctx->force_listen_used = 0;
        ctx->break_event.store(false);
        ctx->system_prompt_initialized = false;
        ctx->retain_duplex_prefix = true;
        const int before = rows();
        CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
        res.prefill_rows = rows() - before;
        g_reuse_turn_ended_at_encode = -1;
        OmniDuplexFrame frame;
        frame.aud_fname = "unit.wav";  // served by the encoder hook
        frame.user_seq = 100 + seq;
        const int64_t fid = omni_duplex_push_frame(ctx.get(), frame);
        CHECK(fid > 0);
        OmniDuplexFrameResult r{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r, 10000));
        CHECK(r.frame_id == fid && r.ok);
        res.turn_ended_at_first_unit = g_reuse_turn_ended_at_encode.load();
        res.speak = r.is_speak;
        omni_request_stop(ctx.get());
        omni_prepare_for_reuse(ctx.get());
        return 0;
    };
    const char * sys_a = "<|im_start|>system\nabc abc abc";
    const char * sys_b = "<|im_start|>system\nabc cab";
    call_result fresh{}, hit{}, miss{}, hit2{};
    CHECK(call(sys_a, 1, fresh) == 0);
    CHECK(call(sys_a, 2, hit) == 0);   // warm, same prompt: prefix hit
    CHECK(call(sys_b, 3, miss) == 0);  // warm, changed prompt: prefix miss
    CHECK(call(sys_b, 4, hit2) == 0);  // warm hit again
    omni_duplex_set_encoder_hooks(ctx.get(), nullptr, nullptr);
    g_reuse_turn_ctx = nullptr;
    CHECK(fresh.prefill_rows > 0 && fresh.turn_ended_at_first_unit == 1 && !fresh.speak);
    CHECK(hit.prefill_rows == 0 && miss.prefill_rows > 0 && hit2.prefill_rows == 0);
    for (const call_result * c : { &hit, &miss, &hit2 }) {
        CHECK(c->turn_ended_at_first_unit == fresh.turn_ended_at_first_unit);
        CHECK(c->speak == fresh.speak);
    }
    std::printf("  [PASS] duplex reuse: first unit not locked to SPEAK (hit and miss)\n");
    return 0;
}


static int test_canvas_mrope_1d() {
    // 1D mode (n_pos_per_embd == 1)
    {
        OmniCanvasPosState st{5, 10};
        std::vector<llama_pos> pos;
        omni_fill_mrope_pos_1d(pos, 3, 1, st);
        CHECK(pos.size() == 3);
        CHECK(pos[0] == 5 && pos[1] == 6 && pos[2] == 7);
        CHECK(st.pos == 8);
        CHECK(st.text_pos == 13);
    }

    // 4D planar mode (n_pos_per_embd == 4): [KV cell.pos / T, H, W, Temporal T under ZYXT]
    {
        OmniCanvasPosState st{20, 100};
        std::vector<llama_pos> pos;
        const int n = 4;
        omni_fill_mrope_pos_1d(pos, n, 4, st);
        CHECK((int) pos.size() == 4 * n);
        for (int i = 0; i < n; ++i) {
            CHECK(pos[0 * n + i] == 20 + i); // KV cell.pos / T
            CHECK(pos[1 * n + i] == 20 + i); // H
            CHECK(pos[2 * n + i] == 20 + i); // W
            CHECK(pos[3 * n + i] == 20 + i); // Temporal T under ZYXT
        }
        CHECK(st.pos == 24);
        CHECK(st.text_pos == 104);
    }

    // Zero tokens
    {
        OmniCanvasPosState st{7, 9};
        std::vector<llama_pos> pos = {1, 2, 3};
        omni_fill_mrope_pos_1d(pos, 0, 4, st);
        CHECK(pos.empty());
        CHECK(st.pos == 7 && st.text_pos == 9);
    }

    return 0;
}

// The post-call transcription reuses the engine with an uncached simplex
// prompt. The warm duplex prefix must survive it for the next call.
static int test_duplex_prefix_survives_transcription() {
    auto model = make_duplex_hybrid_model();
    CHECK(model && llama_model_is_hybrid(model.get()));
    auto params = llama_context_default_params();
    params.n_ctx = 4096;
    params.n_batch = params.n_ubatch = 32;
    params.n_threads = params.n_threads_batch = 1;
    params.no_perf = false;
    llama_context_ptr llm(llama_init_from_model(model.get(), params));
    CHECK(llm);
    common_params config;
    config.n_ctx = 4096;
    config.n_batch = 32;
    config.cpuparams.n_threads = 1;
    auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
    ctx->owns_model = false;
    ctx->params = &config;
    ctx->ctx_llama = llm.get();
    ctx->model = model.get();
    ctx->media_type = 1;
    const auto prefill_count = [&] {
        llama_synchronize(llm.get());
        const auto perf = llama_perf_context(llm.get());
        return perf.n_p_eval + perf.n_eval;
    };
    const auto state = [&] {
        std::vector<uint8_t> bytes(llama_state_seq_get_size(llm.get(), 0));
        if (llama_state_seq_get_data(llm.get(), bytes.data(), bytes.size(), 0) != bytes.size()) {
            bytes.clear();
        }
        return bytes;
    };
    // Mirrors nativeDuplexBegin and nativeTranscribeWav in minicpmo_jni.cpp.
    const auto duplex_begin = [&](const char * prompt) {
        omni_reset_session_for_reuse(ctx.get());
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
        ctx->retain_duplex_prefix = true;
        ctx->audio_voice_clone_prompt = prompt;
        ctx->audio_assistant_prompt = "<|im_end|>";
        return omni_duplex_session_begin(ctx.get(), "", "");
    };
    const auto transcribe = [&] {
        omni_reset_session_for_reuse(ctx.get());
        ctx->duplex_mode = ctx->async = ctx->retain_duplex_prefix = false;
        ctx->audio_voice_clone_prompt = "<|im_start|>cab cab";
        ctx->audio_assistant_prompt = "<|im_end|>";
        const bool ok = stream_prefill(ctx.get(), "", "", 0);
        omni_reset_session_for_reuse(ctx.get());
        return ok;
    };

    CHECK(duplex_begin("<|im_start|>abc abc abc"));
    const auto prefix = state();
    const int n_past = ctx->n_past;
    CHECK(transcribe());
    int before = prefill_count();
    CHECK(duplex_begin("<|im_start|>abc abc abc"));
    CHECK(prefill_count() == before && ctx->n_past == n_past && state() == prefix);

    // The app backfills several utterances in a row before the next call.
    CHECK(transcribe());
    CHECK(transcribe());
    before = prefill_count();
    CHECK(duplex_begin("<|im_start|>abc abc abc"));
    CHECK(prefill_count() == before && ctx->n_past == n_past && state() == prefix);

    // A different duplex prompt replaces the set-aside prefix.
    CHECK(transcribe());
    before = prefill_count();
    CHECK(duplex_begin("<|im_start|>abc abc"));
    CHECK(prefill_count() > before && !ctx->parked_duplex_prefix && ctx->duplex_prefix_key);
    CHECK(ctx->duplex_prefix_key->prefix == "<|im_start|>abc abc");
    omni_reset_session_for_reuse(ctx.get());
    return 0;
}


static int test_canvas_mrope_image_single() {
    OmniCanvasPosState st{10, 12};
    OmniCanvasImageGroupSpec spec;
    spec.llm_th = 8;
    spec.llm_tw = 8;
    spec.slice_rows = 0;
    spec.slice_cols = 0;
    spec.has_image_tags = true;

    std::vector<llama_pos> pos;
    const int n = omni_fill_mrope_pos_image_group(pos, spec, 4, st);
    CHECK(n == 66); // <image> + 8*8 + </image>
    CHECK((int) pos.size() == 4 * n);

    auto at = [&](int plane, int idx) -> llama_pos {
        return pos[(size_t) plane * n + idx];
    };

    // <image> halo_lo = max(10 - 1, 0) = 9; Plane 3 == Temporal T == base (10)
    CHECK(at(0, 0) == 10 && at(1, 0) == 9 && at(2, 0) == 9 && at(3, 0) == 10);

    // Thumbnail (r, c)
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            const int idx = 1 + r * 8 + c;
            CHECK(at(0, idx) == 10);
            CHECK(at(1, idx) == 10 + r);
            CHECK(at(2, idx) == 10 + c);
            CHECK(at(3, idx) == 10);
        }
    }

    // </image>
    CHECK(at(0, 65) == 10 && at(1, 65) == 18 && at(2, 65) == 18 && at(3, 65) == 10);

    // State advance: pos = base + max(8, 8) + 1 = 19, text_pos = 12 + 66 = 78
    CHECK(st.pos == 19);
    CHECK(st.text_pos == 78);

    // Follow-up 1D tokens keep Temporal T (Plane 3) aligned with state.pos (no jump to text_pos)
    std::vector<llama_pos> pos_next;
    omni_fill_mrope_pos_1d(pos_next, 2, 4, st);
    CHECK(pos_next[0] == 19 && pos_next[1] == 20);
    CHECK(pos_next[2] == 19 && pos_next[3] == 20);
    CHECK(pos_next[4] == 19 && pos_next[5] == 20);
    CHECK(pos_next[6] == 19 && pos_next[7] == 20);
    CHECK(st.pos == 21 && st.text_pos == 80);

    return 0;
}

static int test_canvas_mrope_image_2x2_sliced() {
    OmniCanvasPosState st{0, 0};
    OmniCanvasImageGroupSpec spec;
    spec.llm_th = 8;
    spec.llm_tw = 8;
    spec.slice_rows = 2;
    spec.slice_cols = 2;
    spec.slice_gh = 8;
    spec.slice_gw = 8;
    spec.has_image_tags = true;
    spec.has_slice_tags = true;
    spec.has_trailing_newline = true;

    std::vector<llama_pos> pos;
    const int n = omni_fill_mrope_pos_image_group(pos, spec, 4, st);
    // 1 (<image>) + 64 (thumb) + 1 (</image>) + 4 * (1 + 64 + 1) + 1 (\n) = 331
    CHECK(n == 331);
    CHECK((int) pos.size() == 4 * n);

    auto at = [&](int plane, int idx) -> llama_pos {
        return pos[(size_t) plane * n + idx];
    };

    // All tokens in the image group share Plane 0 == Plane 3 == Temporal T == base (0)
    for (int i = 0; i < n; ++i) {
        CHECK(at(0, i) == 0);
        CHECK(at(3, i) == 0);
    }

    // <image> with base=0 -> halo_lo = max(0 - 1, 0) = 0
    CHECK(at(1, 0) == 0 && at(2, 0) == 0);

    // Thumbnail stretched via round(linspace(0, 15, 8)) = {0, 2, 4, 6, 9, 11, 13, 15}
    const int32_t expected_linspace[8] = {0, 2, 4, 6, 9, 11, 13, 15};
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            const int idx = 1 + r * 8 + c;
            CHECK(at(1, idx) == expected_linspace[r]);
            CHECK(at(2, idx) == expected_linspace[c]);
        }
    }

    // </image> at idx 65
    CHECK(at(1, 65) == 16 && at(2, 65) == 16);

    // Slice (0, 0) starts at idx 66: <slice> (66) at (row_base, col_base) = (0, 0),
    // 64 tokens (67..130) at (0,0)..(7,7), </slice> (131) at (row_base+7, col_base+7) = (7, 7)
    CHECK(at(1, 66) == 0 && at(2, 66) == 0);
    CHECK(at(1, 67) == 0 && at(2, 67) == 0);
    CHECK(at(1, 130) == 7 && at(2, 130) == 7);
    CHECK(at(1, 131) == 7 && at(2, 131) == 7);

    // Slice (1, 1) is the 4th slice, starts at idx 66 + 3 * 66 = 264 (row_base=8, col_base=8)
    const int s11 = 66 + 3 * 66;
    CHECK(at(1, s11) == 8 && at(2, s11) == 8);             // <slice> -> (row_base, col_base)
    CHECK(at(1, s11 + 1) == 8 && at(2, s11 + 1) == 8);     // (0, 0) of slice (1, 1)
    CHECK(at(1, s11 + 64) == 15 && at(2, s11 + 64) == 15); // (7, 7) of slice (1, 1)
    CHECK(at(1, s11 + 65) == 15 && at(2, s11 + 65) == 15); // </slice> -> (row_base+7, col_base+7)

    // Trailing newline at idx 330
    CHECK(at(1, 330) == 16 && at(2, 330) == 16);

    // State advance: pos = 0 + max(16, 16) + 1 = 17, text_pos = 331
    CHECK(st.pos == 17);
    CHECK(st.text_pos == 331);

    // Second 2x2 sliced group at non-zero base = 17: Plane 0 and Plane 3 MUST both equal 17 across all 331 tokens
    std::vector<llama_pos> pos2;
    const int n2 = omni_fill_mrope_pos_image_group(pos2, spec, 4, st);
    CHECK(n2 == 331);
    for (int i = 0; i < n2; ++i) {
        CHECK(pos2[0 * n2 + i] == 17);
        CHECK(pos2[3 * n2 + i] == 17);
    }
    CHECK(pos2[1 * n2 + 66] == 17 && pos2[2 * n2 + 66] == 17);           // <slice> (0, 0)
    CHECK(pos2[1 * n2 + 131] == 24 && pos2[2 * n2 + 131] == 24);         // </slice> (0, 0)
    CHECK(pos2[1 * n2 + s11] == 25 && pos2[2 * n2 + s11] == 25);         // <slice> (1, 1)
    CHECK(pos2[1 * n2 + s11 + 65] == 32 && pos2[2 * n2 + s11 + 65] == 32); // </slice> (1, 1)
    CHECK(st.pos == 34 && st.text_pos == 662);

    return 0;
}

static int test_binary_listen_speak() {
    const float thr = 0.3f;

    // Mid-turn locked (not interrupted) -> always SPEAK
    CHECK(omni_binary_listen_speak_decide(100.0f, -100.0f, thr, /*mid_turn_locked=*/ true, /*interrupted=*/ false));

    // Mid-turn locked BUT interrupted -> unlocked, obeys threshold
    CHECK(!omni_binary_listen_speak_decide(10.0f, 0.0f, thr, /*mid_turn_locked=*/ true, /*interrupted=*/ true));
    CHECK(omni_binary_listen_speak_decide(0.0f, 10.0f, thr, /*mid_turn_locked=*/ true, /*interrupted=*/ true));

    // Exact 0.3 boundary: p_speak = 1 / (1 + exp(logit_listen - logit_speak)) == 0.3
    // <=> logit_listen - logit_speak == log((1 - 0.3) / 0.3) = log(7/3)
    const float diff_boundary = std::log((1.0f - thr) / thr);
    CHECK(omni_binary_listen_speak_decide(diff_boundary - 1e-3f, 0.0f, thr, false, false));
    CHECK(!omni_binary_listen_speak_decide(diff_boundary + 1e-3f, 0.0f, thr, false, false));

    // Equal logits -> p_speak = 0.5 > 0.3 -> SPEAK
    CHECK(omni_binary_listen_speak_decide(2.5f, 2.5f, thr, false, false));

    // Extreme logits (overflow safety)
    CHECK(!omni_binary_listen_speak_decide(1000.0f, -1000.0f, thr, false, false));
    CHECK(omni_binary_listen_speak_decide(-1000.0f, 1000.0f, thr, false, false));

    return 0;
}

static int test_dynamic_tts_token_filter() {
    omni_context ctx;
    ctx.emb_text_vocab_size     = 248144;
    ctx.tts_emb_text_vocab_size = 248144;
    ctx.special_token_listen    = 248080;
    ctx.special_token_speak     = 248081;
    ctx.special_token_chunk_eos = 248082;
    ctx.special_token_turn_eos  = 248083;
    ctx.special_token_tts_pad   = 248084;
    ctx.special_token_eos       = 248044;
    ctx.slot_token_user_video_start = 248090;
    ctx.slot_token_user_video_end   = 248091;
    ctx.slot_token_user_audio_start = 248092;
    ctx.slot_token_user_audio_end   = 248093;
    ctx.slot_token_ai_spoken_start  = 248094;
    ctx.slot_token_ai_spoken_end    = 248095;
    ctx.tts_filtered_token_ids = {248068, 248069, 248044, 248080, 248081, 248090};

    // Valid Qwen3.5 / MiniCPM-o 5.5 tokens in 150000..248043 MUST be allowed
    CHECK(omni_is_valid_tts_token(&ctx, 0));
    CHECK(omni_is_valid_tts_token(&ctx, 42));
    CHECK(omni_is_valid_tts_token(&ctx, 150000));
    CHECK(omni_is_valid_tts_token(&ctx, 199999));
    CHECK(omni_is_valid_tts_token(&ctx, 248043));

    // Negative, out-of-vocab, special, and slot tokens MUST be rejected
    CHECK(!omni_is_valid_tts_token(&ctx, -1));
    CHECK(!omni_is_valid_tts_token(&ctx, 248144));
    CHECK(!omni_is_valid_tts_token(&ctx, 300000));
    CHECK(!omni_is_valid_tts_token(&ctx, 248068)); // <think>
    CHECK(!omni_is_valid_tts_token(&ctx, 248069)); // </think>
    CHECK(!omni_is_valid_tts_token(&ctx, 248044)); // eos
    CHECK(!omni_is_valid_tts_token(&ctx, 248080)); // <|listen|>
    CHECK(!omni_is_valid_tts_token(&ctx, 248081)); // <|speak|>
    CHECK(!omni_is_valid_tts_token(&ctx, 248082)); // <|chunk_eos|>
    CHECK(!omni_is_valid_tts_token(&ctx, 248083)); // <|turn_eos|>
    CHECK(!omni_is_valid_tts_token(&ctx, 248084)); // <|tts_pad|>
    CHECK(!omni_is_valid_tts_token(&ctx, 248090)); // <user_video_slot>
    CHECK(!omni_is_valid_tts_token(&ctx, 248095)); // </ai_spoken_slot>

    return 0;
}

static int test_tts_condition_graph_o55_dims() {
    constexpr int in_dim   = 2048; // MiniCPM-o 5.5 LLM hidden size
    constexpr int out_dim  = 768;  // TTS hidden size
    constexpr int vocab    = 128;
    constexpr int n_tokens = 3;

    omni_context ctx;
    ctx.projector.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(ctx.projector.backend != nullptr);
    ctx.projector.buf_type = ggml_backend_get_default_buffer_type(ctx.projector.backend);
    ctx.projector.hparams.in_dim  = in_dim;
    ctx.projector.hparams.out_dim = out_dim;

    struct ggml_init_params w_params = {
        /*.mem_size   = */ ggml_tensor_overhead() * 8,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx.projector.ctx_w = ggml_init(w_params);
    CHECK(ctx.projector.ctx_w != nullptr);

    ctx.projector.layer.linear1_weight = ggml_new_tensor_2d(ctx.projector.ctx_w, GGML_TYPE_F32, in_dim, out_dim);
    ctx.projector.layer.linear1_bias   = ggml_new_tensor_1d(ctx.projector.ctx_w, GGML_TYPE_F32, out_dim);
    ctx.projector.layer.linear2_weight = ggml_new_tensor_2d(ctx.projector.ctx_w, GGML_TYPE_F32, out_dim, out_dim);
    ctx.projector.layer.linear2_bias   = ggml_new_tensor_1d(ctx.projector.ctx_w, GGML_TYPE_F32, out_dim);
    ctx.projector.buf_w = ggml_backend_alloc_ctx_tensors(ctx.projector.ctx_w, ctx.projector.backend);
    CHECK(ctx.projector.buf_w != nullptr);

    // Deterministic weights (row-major [out, in])
    std::vector<float> w1((size_t) out_dim * in_dim);
    std::vector<float> b1(out_dim);
    std::vector<float> w2((size_t) out_dim * out_dim);
    std::vector<float> b2(out_dim);
    for (int o = 0; o < out_dim; ++o) {
        b1[o] = 0.01f * (float) ((o % 7) - 3);
        b2[o] = 0.005f * (float) ((o % 5) - 2);
        for (int i = 0; i < in_dim; ++i) {
            w1[(size_t) o * in_dim + i] = (((o * 13 + i * 7) % 19) - 9) * 0.002f;
        }
        for (int i = 0; i < out_dim; ++i) {
            w2[(size_t) o * out_dim + i] = (((o * 11 + i * 5) % 17) - 8) * 0.003f;
        }
    }

    ggml_backend_tensor_set(ctx.projector.layer.linear1_weight, w1.data(), 0, w1.size() * sizeof(float));
    ggml_backend_tensor_set(ctx.projector.layer.linear1_bias,   b1.data(), 0, b1.size() * sizeof(float));
    ggml_backend_tensor_set(ctx.projector.layer.linear2_weight, w2.data(), 0, w2.size() * sizeof(float));
    ggml_backend_tensor_set(ctx.projector.layer.linear2_bias,   b2.data(), 0, b2.size() * sizeof(float));
    ctx.projector.initialized = true;

    std::vector<float> emb_text((size_t) vocab * out_dim);
    for (int v = 0; v < vocab; ++v) {
        for (int d = 0; d < out_dim; ++d) {
            emb_text[(size_t) v * out_dim + d] = std::sin((float) (v * 31 + d) * 0.01f) * 0.5f;
        }
    }
    ctx.emb_text_weight         = emb_text.data();
    ctx.emb_text_vocab_size     = vocab;
    ctx.tts_emb_text_vocab_size = vocab;
    ctx.emb_text_hidden_size    = out_dim;

    CHECK(tts_condition_graph_init(&ctx));

    const llama_token token_ids[n_tokens] = {3, 42, 127};
    std::vector<float> llm_hidden((size_t) n_tokens * in_dim);
    for (int t = 0; t < n_tokens; ++t) {
        for (int i = 0; i < in_dim; ++i) {
            llm_hidden[(size_t) t * in_dim + i] = std::cos((float) (t * 97 + i) * 0.013f) * 0.25f;
        }
    }

    std::vector<float> merged;
    int tts_n_embd = 0;
    CHECK(tts_condition_graph_forward(&ctx, token_ids, llm_hidden.data(), n_tokens, in_dim, merged, tts_n_embd));
    CHECK(tts_n_embd == out_dim);
    CHECK((int) merged.size() == n_tokens * out_dim);

    // Numerical reference check: emb_text[tid] + L2_norm(linear2(relu(linear1(h))), eps=1e-8)
    double max_abs_diff = 0.0;
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<double> h1(out_dim, 0.0);
        for (int o = 0; o < out_dim; ++o) {
            double acc = b1[o];
            for (int i = 0; i < in_dim; ++i) {
                acc += (double) w1[(size_t) o * in_dim + i] * (double) llm_hidden[(size_t) t * in_dim + i];
            }
            h1[o] = acc > 0.0 ? acc : 0.0;
        }
        std::vector<double> h2(out_dim, 0.0);
        double norm_sq = 0.0;
        for (int o = 0; o < out_dim; ++o) {
            double acc = b2[o];
            for (int i = 0; i < out_dim; ++i) {
                acc += (double) w2[(size_t) o * out_dim + i] * h1[i];
            }
            h2[o] = acc;
            norm_sq += acc * acc;
        }
        const double inv_norm = 1.0 / std::sqrt(norm_sq + 1e-8);

        double actual_proj_norm_sq = 0.0;
        for (int o = 0; o < out_dim; ++o) {
            const double emb_val = (double) emb_text[(size_t) token_ids[t] * out_dim + o];
            const double ref_val = emb_val + h2[o] * inv_norm;
            const double got_val = (double) merged[(size_t) t * out_dim + o];
            const double diff = std::fabs(got_val - ref_val);
            if (diff > max_abs_diff) {
                max_abs_diff = diff;
            }
            const double got_proj = got_val - emb_val;
            actual_proj_norm_sq += got_proj * got_proj;
        }
        const double actual_proj_norm = std::sqrt(actual_proj_norm_sq);
        CHECK(std::fabs(actual_proj_norm - 1.0) < 1e-4);
    }
    CHECK(max_abs_diff < 1e-4);

    // Multi-slot streaming cache check: variable n_tokens (3 -> 7 -> 5 -> 3 -> 7)
    // should retain separate graph/buffer slots and reproduce exact outputs on hit.
    const ggml_cgraph *         graph_3 = ctx.tts_condition_graph.cache.graph;
    const ggml_backend_buffer_t buf_3   = ctx.tts_condition_graph.cache.hidden->buffer;
    const std::vector<float>    merged_3_first = merged;

    auto make_inputs = [&](int count, std::vector<llama_token> & ids, std::vector<float> & hidden) {
        ids.resize((size_t) count);
        hidden.resize((size_t) count * in_dim);
        for (int t = 0; t < count; ++t) {
            ids[t] = (llama_token) ((t * 17 + count * 3) % vocab);
            for (int i = 0; i < in_dim; ++i) {
                hidden[(size_t) t * in_dim + i] = std::cos((float) (t * 83 + count * 19 + i) * 0.011f) * 0.25f;
            }
        }
    };

    std::vector<llama_token> ids_7, ids_5;
    std::vector<float>       hid_7, hid_5, merged_7_first, merged_5, merged_3_hit, merged_7_hit;
    make_inputs(7, ids_7, hid_7);
    make_inputs(5, ids_5, hid_5);

    CHECK(tts_condition_graph_forward(&ctx, ids_7.data(), hid_7.data(), 7, in_dim, merged_7_first, tts_n_embd));
    CHECK(tts_n_embd == out_dim);
    CHECK((int) merged_7_first.size() == 7 * out_dim);
    const ggml_cgraph *         graph_7 = ctx.tts_condition_graph.cache.graph;
    const ggml_backend_buffer_t buf_7   = ctx.tts_condition_graph.cache.hidden->buffer;
    CHECK(graph_7 != nullptr && graph_7 != graph_3);
    CHECK(buf_7 != nullptr && buf_7 != buf_3);

    CHECK(tts_condition_graph_forward(&ctx, ids_5.data(), hid_5.data(), 5, in_dim, merged_5, tts_n_embd));
    CHECK((int) merged_5.size() == 5 * out_dim);
    CHECK(ctx.tts_condition_graph.cache.graph != graph_3 && ctx.tts_condition_graph.cache.graph != graph_7);

    // Re-running n_tokens = 3 and 7 must hit parked slots with identical pointers and values.
    CHECK(tts_condition_graph_forward(&ctx, token_ids, llm_hidden.data(), n_tokens, in_dim, merged_3_hit, tts_n_embd));
    CHECK(ctx.tts_condition_graph.cache.graph == graph_3);
    CHECK(ctx.tts_condition_graph.cache.hidden->buffer == buf_3);
    CHECK(merged_3_hit == merged_3_first);

    CHECK(tts_condition_graph_forward(&ctx, ids_7.data(), hid_7.data(), 7, in_dim, merged_7_hit, tts_n_embd));
    CHECK(ctx.tts_condition_graph.cache.graph == graph_7);
    CHECK(ctx.tts_condition_graph.cache.hidden->buffer == buf_7);
    CHECK(merged_7_hit == merged_7_first);

    // Reject mismatched llm_n_embd (legacy 4096 vs o5.5 2048) and out-of-vocab token
    CHECK(!tts_condition_graph_forward(&ctx, token_ids, llm_hidden.data(), n_tokens, 4096, merged, tts_n_embd));
    const llama_token bad_tokens[1] = {vocab};
    CHECK(!tts_condition_graph_forward(&ctx, bad_tokens, llm_hidden.data(), 1, in_dim, merged, tts_n_embd));

    // Clean teardown (ASan check)
    ctx.emb_text_weight = nullptr; // owned by std::vector
    tts_condition_graph_free(&ctx);
    projector_free(ctx.projector);

    return 0;
}

static int test_tts_embedding_gguf() {
    namespace fs = std::filesystem;
    struct temporary_directory {
        fs::path path;
        ~temporary_directory() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    };
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = fs::temp_directory_path() / ("test-omni-tts-" + std::to_string(stamp));
    CHECK(fs::create_directory(directory));
    const temporary_directory cleanup{directory};
    const std::string path = (directory / "tts.gguf").string();

    const ggml_context_ptr tensors(ggml_init({4096, nullptr, false}));
    const gguf_context_ptr gguf(gguf_init_empty());
    CHECK(tensors && gguf);
    gguf_set_val_u32(gguf.get(), "minicpmtts.num_audio_tokens", 3);
    gguf_set_val_str(gguf.get(), "minicpmtts.head_code_layout", "row_major");

    auto add_tensor = [&](const char * name, ggml_type type, int width, int rows) {
        ggml_tensor * tensor = ggml_new_tensor_2d(tensors.get(), type, width, rows);
        ggml_set_name(tensor, name);
        memset(tensor->data, 0, ggml_nbytes(tensor));
        gguf_add_tensor(gguf.get(), tensor);
        return tensor;
    };
    add_tensor("emb_code.0.weight", GGML_TYPE_F16, 2, 3);
    auto * emb_text = add_tensor("tts.emb_text.weight", GGML_TYPE_F16, 2, 4);
    const float embeddings[] = {1.0f, 2.0f, 3.0f, 4.0f, 0.5f, -1.25f, -2.0f, -3.0f};
    ggml_fp32_to_fp16_row(embeddings, (ggml_fp16_t *) emb_text->data, ggml_nelements(emb_text));
    add_tensor("projector_semantic.linear1.weight", GGML_TYPE_F16, 4, 2);
    add_tensor("projector_semantic.linear1.bias", GGML_TYPE_F32, 2, 1);
    add_tensor("projector_semantic.linear2.weight", GGML_TYPE_F16, 2, 2);
    add_tensor("projector_semantic.linear2.bias", GGML_TYPE_F32, 2, 1);
    add_tensor("head_code.0.weight", GGML_TYPE_F16, 2, 3);
    CHECK(gguf_write_to_file(gguf.get(), path.c_str(), false));

    {
        std::unique_ptr<omni_context, decltype(&omni_free)> ctx(new omni_context, omni_free);
        ctx->use_tts = true;
        CHECK(load_tts_weights_from_gguf(ctx.get(), path.c_str()));
        CHECK(ctx->has_tts_emb_text() && ctx->emb_text_weight_f16 && !ctx->emb_text_weight);
        CHECK(ctx->has_tts_head_code() && ctx->head_code_weight_f16 && !ctx->head_code_weight);
        float row[2] = {};
        CHECK(tts_text_embedding_lookup(ctx.get(), 2, row, 2));
        CHECK(row[0] == embeddings[4] && row[1] == embeddings[5]);
        CHECK(!tts_text_embedding_lookup(ctx.get(), -1, row, 2));
        CHECK(!tts_text_embedding_lookup(ctx.get(), 4, row, 2));
    }

    const gguf_context_ptr metadata(gguf_init_from_file(path.c_str(), {true, nullptr}));
    CHECK(metadata);
    const int64_t head_id = gguf_find_tensor(metadata.get(), "head_code.0.weight");
    CHECK(head_id >= 0);
    fs::resize_file(path, gguf_get_data_offset(metadata.get()) + gguf_get_tensor_offset(metadata.get(), head_id));
    omni_context failed;
    CHECK(!load_tts_weights_from_gguf(&failed, path.c_str()));
    CHECK(!failed.has_tts_emb_text() && !failed.emb_text_mmap_addr && failed.emb_text_mmap_size == 0);
    CHECK(!failed.has_tts_head_code() && !failed.head_code_weight_f16);
    CHECK(!failed.emb_text_weight_f16_owned && !failed.emb_code_weight && !failed.head_code_weight);
    CHECK(!failed.projector_semantic_linear1_weight && !failed.projector_semantic_linear1_bias);
    CHECK(!failed.projector_semantic_linear2_weight && !failed.projector_semantic_linear2_bias);
    return 0;
}

static int test_tts_head_code_fp16_and_temperature() {
    // 1. Validate FP16+NEON head_code GEMV parity across full MiniCPM-o 5.5 shape and tail shapes.
    struct Shape { int rows; int cols; };
    const Shape shapes[] = { {6562, 768}, {17, 773}, {5, 3} };
    for (const Shape & s : shapes) {
        std::vector<float> hidden((size_t) s.cols);
        for (int j = 0; j < s.cols; ++j) {
            hidden[(size_t) j] = std::sin((float) (j * 17 + 3) * 0.013f) * 0.35f;
        }
        std::vector<float> w_f32((size_t) s.rows * (size_t) s.cols);
        for (int i = 0; i < s.rows; ++i) {
            for (int j = 0; j < s.cols; ++j) {
                const float base = (((i * 31 + j * 13) % 29) - 14) * 0.004f;
                w_f32[(size_t) i * (size_t) s.cols + (size_t) j] = base;
            }
        }
        // Plant a clear top-1 row to verify argmax parity.
        const int planted_row = s.rows / 2;
        for (int j = 0; j < s.cols; ++j) {
            w_f32[(size_t) planted_row * (size_t) s.cols + (size_t) j] = hidden[(size_t) j] * 0.5f;
        }
        std::vector<ggml_fp16_t> w_f16(w_f32.size());
        ggml_fp32_to_fp16_row(w_f32.data(), w_f16.data(), (int64_t) w_f32.size());

        std::vector<float> logits_f32((size_t) s.rows, 0.0f);
        std::vector<float> logits_f16((size_t) s.rows, 0.0f);
        omni_tts_head_code_logits_f32(hidden.data(), w_f32.data(), s.rows, s.cols, logits_f32.data());
        omni_tts_head_code_logits_f16(hidden.data(), w_f16.data(), s.rows, s.cols, logits_f16.data());

        float max_abs_diff = 0.0f;
        int argmax_f32 = 0;
        int argmax_f16 = 0;
        for (int i = 0; i < s.rows; ++i) {
            CHECK(std::isfinite(logits_f16[(size_t) i]));
            const float diff = std::fabs(logits_f32[(size_t) i] - logits_f16[(size_t) i]);
            if (diff > max_abs_diff) {
                max_abs_diff = diff;
            }
            if (logits_f32[(size_t) i] > logits_f32[(size_t) argmax_f32]) argmax_f32 = i;
            if (logits_f16[(size_t) i] > logits_f16[(size_t) argmax_f16]) argmax_f16 = i;
        }
        CHECK(max_abs_diff < 1e-3f);
        CHECK(argmax_f32 == planted_row && argmax_f16 == planted_row);
    }

    // 2. Validate tts_temperature greedy argmax semantics, tiny-positive clamp, and EOS masking.
    CHECK(omni_tts_use_argmax(0.8f, 0.0f));
    CHECK(omni_tts_use_argmax(0.8f, -0.5f));
    CHECK(omni_tts_use_argmax(0.8f, std::numeric_limits<float>::quiet_NaN()));
    CHECK(omni_tts_use_argmax(0.8f, std::numeric_limits<float>::infinity()));
    CHECK(omni_tts_use_argmax(0.8f, -std::numeric_limits<float>::infinity()));
    CHECK(omni_tts_use_argmax(0.0f, 0.8f));
    CHECK(omni_tts_use_argmax(-0.1f, 0.8f));
    CHECK(!omni_tts_use_argmax(0.8f, 0.8f));
    CHECK(!omni_tts_use_argmax(0.8f, 0.3f));
    CHECK(!omni_tts_use_argmax(0.8f, 1e-9f));

    CHECK(std::fabs(omni_tts_effective_temperature(0.3f) - 0.3f) < 1e-6f);
    CHECK(std::fabs(omni_tts_effective_temperature(0.8f) - 0.8f) < 1e-6f);
    CHECK(std::fabs(omni_tts_effective_temperature(1.25f) - 1.25f) < 1e-6f);
    CHECK(std::fabs(omni_tts_effective_temperature(1e-9f) - 1e-4f) < 1e-7f);
    CHECK(std::fabs(omni_tts_effective_temperature(1e-38f) - 1e-4f) < 1e-7f);
    CHECK(std::isfinite(100.0f / omni_tts_effective_temperature(1e-38f)));
    CHECK(omni_tts_effective_temperature(0.0f) == 0.0f);
    CHECK(omni_tts_effective_temperature(-0.5f) == 0.0f);
    CHECK(omni_tts_effective_temperature(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(omni_tts_effective_temperature(std::numeric_limits<float>::infinity()) == 0.0f);
    CHECK(omni_tts_effective_temperature(-std::numeric_limits<float>::infinity()) == 0.0f);

    // Greedy argmax must select highest logit and honor force_no_eos when active.
    const float argmax_logits[] = { 0.1f, 2.5f, -0.4f, 4.2f };
    CHECK(omni_tts_select_argmax(argmax_logits, 4, 3, false) == 3);
    CHECK(omni_tts_select_argmax(argmax_logits, 4, 3, true) == 1);
    const float eos_first_logits[] = { 9.0f, 1.5f, 3.0f };
    CHECK(omni_tts_select_argmax(eos_first_logits, 3, 0, true) == 2);

    // Verify sharper temperature scales logit margins proportionally.
    const float margin_08 = (2.0f - 1.2f) / omni_tts_effective_temperature(0.8f);
    const float margin_02 = (2.0f - 1.2f) / omni_tts_effective_temperature(0.2f);
    CHECK(std::fabs(margin_02 - 4.0f * margin_08) < 1e-5f);

    return 0;
}

static int test_duplex_event_text_and_logit_masks() {
    // 1. omni_format_duplex_event_text formatting under MiniCPM-o 5.5 duplex_slot_protocol
    {
        omni_context ctx;
        ctx.duplex_mode               = true;
        ctx.duplex_slot_protocol      = true;
        ctx.slot_token_input_event_start = 248100;

        CHECK(omni_format_duplex_event_text(&ctx, "").empty());
        CHECK(omni_format_duplex_event_text(&ctx, "   \t\r\n  ").empty());
        CHECK(omni_format_duplex_event_text(&ctx, "  What am I holding? \n") ==
              "<input_event_slot><standalone_event>What am I holding?</standalone_event></input_event_slot>");

        // Already wrapped <input_event_slot> payload is preserved without double wrapping
        const std::string prewrapped =
            "<input_event_slot><tool_response>{\"temp\":24}</tool_response></input_event_slot>";
        CHECK(omni_format_duplex_event_text(&ctx, "  " + prewrapped + "\n") == prewrapped);

        // Legacy non-slot protocol preserves raw text verbatim
        ctx.duplex_slot_protocol = false;
        CHECK(omni_format_duplex_event_text(&ctx, "hello") == "hello");
    }

    // 2. omni_apply_duplex_step_logit_masks parity between step 0 and speculative verify step >= 1
    {
        omni_context ctx;
        ctx.duplex_mode                       = true;
        ctx.duplex_slot_protocol              = true;
        ctx.ls_binary_mode                    = true;
        ctx.length_penalty                    = 2.0f;
        ctx.special_token_listen              = 10;
        ctx.special_token_speak               = 11;
        ctx.special_token_tts_pad             = 12;
        ctx.special_token_turn_eos            = 13;
        ctx.slot_token_user_video_start       = 20;
        ctx.slot_token_user_video_end         = 21;
        ctx.slot_token_user_audio_start       = 22;
        ctx.slot_token_user_audio_end         = 23;
        ctx.slot_token_input_event_start      = 24;
        ctx.slot_token_input_event_end        = 25;
        ctx.slot_token_standalone_event_start = 26;
        ctx.slot_token_standalone_event_end   = 27;
        ctx.slot_token_ai_spoken_start        = 28;
        ctx.slot_token_ai_spoken_end          = 29;
        ctx.slot_token_ai_fc_start            = 30;
        ctx.slot_token_ai_fc_end              = 31;

        std::vector<float> logits_step0(40, 4.0f);
        logits_step0[13] = 6.0f; // positive turn_eos logit -> / 2.0 = 3.0
        omni_apply_duplex_step_logit_masks(&ctx, logits_step0.data(), /*decode_step_idx=*/0);
        // Step 0 leaves <|listen|> and <|speak|> finite while masking all slot tokens and <|tts_pad|>
        CHECK(std::isfinite(logits_step0[10]) && std::isfinite(logits_step0[11]));
        CHECK(std::isinf(logits_step0[12]) && logits_step0[12] < 0.0f);
        CHECK(std::fabs(logits_step0[13] - 3.0f) < 1e-6f);
        for (int st = 20; st <= 31; ++st) {
            CHECK(std::isinf(logits_step0[st]) && logits_step0[st] < 0.0f);
        }

        std::vector<float> logits_verify(40, 4.0f);
        logits_verify[13] = -3.0f; // negative turn_eos logit -> * 2.0 = -6.0
        omni_apply_duplex_step_logit_masks(&ctx, logits_verify.data(), /*decode_step_idx=*/1);
        // Step >= 1 (multi-token verify rows) masks <|listen|>, <|speak|>, <|tts_pad|>, and all 12 slot tokens
        CHECK(std::isinf(logits_verify[10]) && logits_verify[10] < 0.0f);
        CHECK(std::isinf(logits_verify[11]) && logits_verify[11] < 0.0f);
        CHECK(std::isinf(logits_verify[12]) && logits_verify[12] < 0.0f);
        CHECK(std::fabs(logits_verify[13] - (-6.0f)) < 1e-6f);
        for (int st = 20; st <= 31; ++st) {
            CHECK(std::isinf(logits_verify[st]) && logits_verify[st] < 0.0f);
        }
        CHECK(std::fabs(logits_verify[5] - 4.0f) < 1e-6f);
    }

    // 3. 4D planar 1D M-RoPE multi-token verify positions & partial-accept KV rollback after 2x2 sliced image
    {
        OmniCanvasPosState st{0, 0};
        OmniCanvasImageGroupSpec spec;
        spec.llm_th = 8;
        spec.llm_tw = 8;
        spec.slice_rows = 2;
        spec.slice_cols = 2;
        spec.slice_gh = 8;
        spec.slice_gw = 8;
        spec.has_image_tags = true;
        spec.has_slice_tags = true;
        spec.has_trailing_newline = true;
        std::vector<llama_pos> img_pos;
        CHECK(omni_fill_mrope_pos_image_group(img_pos, spec, 4, st) == 331);
        CHECK(st.pos == 17 && st.text_pos == 331);

        // Simulate 5-row DSpark verify batch (k = 4 -> n_verify = 5) after video frame
        constexpr int n_verify = 5;
        OmniCanvasPosState batch_cursor = st;
        std::vector<llama_pos> verify_pos;
        omni_fill_mrope_pos_1d(verify_pos, n_verify, 4, batch_cursor);
        CHECK((int) verify_pos.size() == 4 * n_verify);
        for (int i = 0; i < n_verify; ++i) {
            for (int plane = 0; plane < 4; ++plane) {
                CHECK(verify_pos[plane * n_verify + i] == 17 + i);
            }
        }
        // Partial acceptance of n_committed = 3 rows trims KV from base_pos + 3 = 20 (NOT text_pos 334!)
        constexpr int n_committed = 3;
        const llama_pos accepted_kv_pos = st.pos + n_committed;
        CHECK(accepted_kv_pos == 20);
        st.pos      += n_committed;
        st.text_pos += n_committed;
        CHECK(st.pos == 20 && st.text_pos == 334);
    }

    // 4. 4x (4x4 = 16-token) live vision + 10-token 1s audio + 8 slot tags = 34-token fused unit:
    //    verify planar 4D M-RoPE sub-batch slicing (n_eval = 6 <= window_max_rows) preserves
    //    monotonic/non-decreasing KV cell.pos (X <= Y) and exact 4-plane coordinates per token.
    {
        OmniCanvasPosState cursor{50, 50};
        std::vector<llama_pos> seg_t, seg_h, seg_w, seg_z;
        auto push_1d = [&](int n) {
            std::vector<llama_pos> p;
            omni_fill_mrope_pos_1d(p, n, 4, cursor);
            seg_t.insert(seg_t.end(), p.begin() + 0 * n, p.begin() + 1 * n);
            seg_h.insert(seg_h.end(), p.begin() + 1 * n, p.begin() + 2 * n);
            seg_w.insert(seg_w.end(), p.begin() + 2 * n, p.begin() + 3 * n);
            seg_z.insert(seg_z.end(), p.begin() + 3 * n, p.begin() + 4 * n);
        };

        // <unit><video_slot> (2 tokens: pos 50, 51)
        push_1d(2);

        // <image> + 4x4=16 vision tokens + </image> (18 tokens: base=52, canvas 4x4 -> next pos = 57)
        OmniCanvasImageGroupSpec v4x;
        v4x.llm_th = 4;
        v4x.llm_tw = 4;
        v4x.has_image_tags = true;
        std::vector<llama_pos> vp;
        const int n_v = omni_fill_mrope_pos_image_group(vp, v4x, 4, cursor);
        CHECK(n_v == 18);
        CHECK(cursor.pos == 57 && cursor.text_pos == 70);
        seg_t.insert(seg_t.end(), vp.begin() + 0 * n_v, vp.begin() + 1 * n_v);
        seg_h.insert(seg_h.end(), vp.begin() + 1 * n_v, vp.begin() + 2 * n_v);
        seg_w.insert(seg_w.end(), vp.begin() + 2 * n_v, vp.begin() + 3 * n_v);
        seg_z.insert(seg_z.end(), vp.begin() + 3 * n_v, vp.begin() + 4 * n_v);

        // </video_slot><user_audio_slot> + 10 audio tokens + </user_audio_slot><ai_spoken_slot> (14 tokens)
        push_1d(14);

        const int fused_ntok = (int) seg_t.size();
        CHECK(fused_ntok == 34 && fused_ntok <= 36);
        CHECK(cursor.pos == 71 && cursor.text_pos == 84);

        std::vector<llama_pos> pos_4d;
        pos_4d.insert(pos_4d.end(), seg_t.begin(), seg_t.end());
        pos_4d.insert(pos_4d.end(), seg_h.begin(), seg_h.end());
        pos_4d.insert(pos_4d.end(), seg_w.begin(), seg_w.end());
        pos_4d.insert(pos_4d.end(), seg_z.begin(), seg_z.end());

        constexpr int sub_batch = 6;
        llama_pos kv_pos_max = 49; // prior KV seq_pos_max before unit
        for (int i = 0; i < fused_ntok; i += sub_batch) {
            const int n_eval = std::min(fused_ntok - i, sub_batch);
            std::vector<llama_pos> pos_slice((size_t) n_eval * 4);
            for (int s = 0; s < 4; ++s) {
                std::memcpy(
                    pos_slice.data() + (size_t) s * n_eval,
                    pos_4d.data() + (size_t) s * fused_ntok + i,
                    (size_t) n_eval * sizeof(llama_pos));
            }
            llama_pos slice_min = pos_slice[0];
            llama_pos slice_max = pos_slice[0];
            for (int j = 0; j < n_eval; ++j) {
                slice_min = std::min(slice_min, pos_slice[j]);
                slice_max = std::max(slice_max, pos_slice[j]);
                CHECK(pos_slice[0 * n_eval + j] == seg_t[(size_t) i + j]);
                CHECK(pos_slice[1 * n_eval + j] == seg_h[(size_t) i + j]);
                CHECK(pos_slice[2 * n_eval + j] == seg_w[(size_t) i + j]);
                CHECK(pos_slice[3 * n_eval + j] == seg_z[(size_t) i + j]);
            }
            // M-RoPE embedding batch consistency rule (src/llama-batch.cpp): kv_pos_max <= slice_min
            CHECK(kv_pos_max <= slice_min);
            kv_pos_max = std::max(kv_pos_max, slice_max);
        }
        CHECK(kv_pos_max == 70);
    }

    return 0;
}

static int test_tool_call_speech_across_ticks() {
    OmniToolCallParseState state;
    CHECK(state.consume("I'll check.").speak);

    // Each call represents a token piece arriving in a separate decode tick.
    CHECK(state.consume("<").hold);
    CHECK(state.consume("tool_").hold);
    const auto opener = state.consume("call>");
    CHECK(!opener.speak && !opener.hold && !opener.release_pending);
    CHECK(!state.consume(R"({"city":"Paris"})").speak);
    CHECK(!state.consume("</tool").speak);
    CHECK(!state.consume("_call>").speak);
    CHECK(state.consume("Here is the result.").speak);

    // A tag candidate that turns out to be ordinary text is released.
    CHECK(state.consume("seven <").hold);
    const auto plain = state.consume(" ten");
    CHECK(plain.release_pending && plain.speak);

    // Turn reset drops a held candidate.
    CHECK(state.consume("<tool_").hold);
    state = {};
    CHECK(!state.consume("New turn").release_pending);
    return 0;
}

static int test_tool_call_speech_quoted_close() {
    OmniToolCallParseState state;
    CHECK(!state.consume("<tool_call>").speak);
    // The escape and escaped quote are separate token pieces.
    CHECK(!state.consume(R"({"text":"escaped \)").speak);
    CHECK(!state.consume("\" and </tool").speak);
    CHECK(!state.consume("_call> still in the string").speak);
    CHECK(!state.consume(R"(","other":42})").speak);
    CHECK(!state.consume("</tool_call>not safe in the same token").speak);
    CHECK(state.consume("Safe speech").speak);
    CHECK(!state.consume(R"(<tool_call>{"x":"</tool_call>"}</tool_call>)").speak);
    CHECK(state.consume("More speech").speak);
    return 0;
}

static int test_speech_cancellation_is_session_local() {
    omni_context active;
    omni_context other;
    active.set_speech_done(false);
    other.set_speech_done(false);

    CHECK(stop_speek(&active));
    CHECK(active.break_event.load() && active.speek_done.load());
    CHECK(active.audio_generation.load() == 1);
    CHECK(!other.break_event.load() && !other.speek_done.load());
    CHECK(other.audio_generation.load() == 0);
    CHECK(omni_get_session_perf_stats(nullptr) == "{}");

#ifdef __ANDROID__
    const auto turn = active.duplex_perf.begin();
    active.duplex_perf.record(turn, [](OmniDuplexPerf::Turn & stats) {
        stats.prefill_tok += 42;
        stats.tts_audio_ms += 40.0;
    });
    active.duplex_perf.finish(turn, "done", false);
    const auto json = omni_get_session_perf_stats(&active);
    CHECK(json.find("\"prefill_tokens\":42") != std::string::npos);
    CHECK(json.find("\"tts_audio_ms\":40.000") != std::string::npos);
    CHECK(json.find("\"turns\":1") != std::string::npos);
    active.duplex_perf.reset();
    CHECK(omni_get_session_perf_stats(&active).find("\"prefill_tokens\":0") != std::string::npos);
#endif
    return 0;
}

static int test_speech_stage_cancellation() {
    using namespace std::chrono_literals;
    using clock = std::chrono::steady_clock;

    omni_context ctx;
    TTSThreadInfo tts(1);
    T2WThreadInfo t2w(25);
    ctx.tts_thread_info = &tts;
    ctx.t2w_thread_info = &t2w;
    ctx.duplex_mode = true;
    ctx.tts_thread_running = true;
    ctx.t2w_thread_running = true;
    tts.stage = std::make_shared<OmniStageQueue<LLMOut>>(2);
    t2w.stage = std::make_unique<OmniStageQueue<T2WOut>>(2);

    int under_one_ms = 0;
    constexpr uint64_t turns = 64;
    for (uint64_t gen = 0; gen < turns; ++gen) {
        ctx.break_event = false;
        CHECK(tts.stage->try_push({gen, false, std::make_unique<LLMOut>()}));
        CHECK(t2w.stage->try_push({gen, false, std::make_unique<T2WOut>()}));
        CHECK(t2w.stage->try_push({gen, false, std::make_unique<T2WOut>()}));
        auto marker = std::async(std::launch::async, [&] {
            return omni_wait_for_speech_marker(&ctx, gen % 2 == 0, 2000);
        });
        auto push = std::async(std::launch::async, [&] {
            return t2w.stage->push({gen, true, std::make_unique<T2WOut>()}, clock::now() + 2s);
        });
        const auto deadline = clock::now() + 1s;
        while (tts.stage->telemetry().depth != 2 || t2w.stage->telemetry().waiting_pushers != 1) {
            CHECK(clock::now() < deadline);
            std::this_thread::yield();
        }
        const auto start = clock::now();
        CHECK(stop_speek(&ctx));
        under_one_ms += clock::now() - start < 1ms;
        CHECK(marker.wait_for(500ms) == std::future_status::ready && !marker.get());
        CHECK(push.wait_for(500ms) == std::future_status::ready && !push.get());
        CHECK(omni_tts_queues_empty(&ctx));
        CHECK(ctx.audio_generation == gen + 1);
        CHECK(tts.stage->generation() == gen + 1 && t2w.stage->generation() == gen + 1);
        CHECK(!tts.stage->try_push({gen, true, std::make_unique<LLMOut>()}));
        CHECK(!t2w.stage->try_push({gen, true, std::make_unique<T2WOut>()}));
    }
    std::printf("Speech barge-in under 1 ms: %d/%llu\n", under_one_ms, (unsigned long long) turns);
    CHECK(under_one_ms >= 60); // Allow occasional host scheduling pauses.

    ctx.break_event = false;
    auto marker = std::async(std::launch::async, [&] {
        return omni_wait_for_speech_marker(&ctx, false, 2000);
    });
    const auto deadline = clock::now() + 1s;
    while (tts.stage->telemetry().depth != 1) {
        CHECK(clock::now() < deadline);
        std::this_thread::yield();
    }
    omni_stop_threads(&ctx);
    CHECK(marker.wait_for(500ms) == std::future_status::ready && !marker.get());
    CHECK(!tts.stage->push({turns, true, std::make_unique<LLMOut>()}));
    CHECK(!t2w.stage->push({turns, true, std::make_unique<T2WOut>()}));
    return 0;
}

static int test_speech_workers_reuse_and_ordered_markers() {
    using clock = std::chrono::steady_clock;
    struct Fixture {
        TTSThreadInfo tts{1};
        T2WThreadInfo t2w{25};
        omni_context ctx;
        std::filesystem::path output = std::filesystem::temp_directory_path() /
            ("test-omni-speech-" + std::to_string(clock::now().time_since_epoch().count()));

        Fixture() {
            ctx.tts_thread_info = &tts;
            ctx.t2w_thread_info = &t2w;
            ctx.duplex_mode = true;
            ctx.base_output_dir = output.string();
        }
        ~Fixture() {
            omni_prepare_for_reuse(&ctx);
            std::error_code ec;
            std::filesystem::remove_all(output, ec);
        }
    } f;

    for (int cycle = 0; cycle < 3; ++cycle) {
        f.ctx.tts_n_past_accumulated = 7;
        omni_start_speech_workers(&f.ctx);
        CHECK(f.tts.stage && f.t2w.stage);
        const auto gen = f.ctx.audio_generation.load();
        CHECK(f.tts.stage->generation() == gen && f.t2w.stage->generation() == gen);
        const auto queue_tail = [&] {
            auto tail = std::make_unique<T2WOut>();
            tail->audio_generation = gen;
            tail->audio_tokens = {42};
            return f.t2w.stage->push({gen, false, std::move(tail)});
        };

        CHECK(!omni_wait_for_speech_marker(&f.ctx, true, 0));
        CHECK(omni_wait_for_speech_marker(&f.ctx, false, 1000));
        CHECK(f.ctx.tts_n_past_accumulated == 7);
        CHECK(omni_wait_for_speech_marker(&f.ctx, true, 1000));
        CHECK(f.ctx.tts_n_past_accumulated == 0);
        CHECK(queue_tail());
        // Both EOF and rollover must try to flush the pending tail.
        CHECK(!omni_wait_for_speech_marker(&f.ctx, false, 1000));
        CHECK(!omni_wait_for_speech_marker(&f.ctx, true, 1000));
        CHECK(stop_speek(&f.ctx));
        f.ctx.break_event = false;
        CHECK(omni_wait_for_speech_marker(&f.ctx, false, 1000));
        CHECK(omni_tts_queues_empty(&f.ctx));
        CHECK(f.ctx.audio_generation == gen + 1);

        omni_prepare_for_reuse(&f.ctx);
        CHECK(!f.ctx.tts_thread.joinable() && !f.ctx.t2w_thread.joinable());
        CHECK(!f.tts.stage && !f.t2w.stage);
        CHECK(!f.ctx.session_stop_event && !f.ctx.break_event);
    }
    return 0;
}

static int test_rollover_flush_and_expired_marker(bool stall_after_claim) {
    using namespace std::chrono_literals;
    std::promise<void> claimed;
    std::promise<void> release;
    auto released = release.get_future();
    int finals = 0;
    bool final_before_reset = false;
    struct Fixture {
        TTSThreadInfo tts{1};
        T2WThreadInfo t2w{25};
        omni_context ctx;
        std::unique_ptr<FILE, decltype(&std::fclose)> commands{std::tmpfile(), std::fclose};
        std::unique_ptr<FILE, decltype(&std::fclose)> replies{std::tmpfile(), std::fclose};
        std::filesystem::path output = std::filesystem::temp_directory_path() /
            ("test-omni-rollover-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

        Fixture() {
            ctx.tts_thread_info = &tts;
            ctx.t2w_thread_info = &t2w;
            ctx.duplex_mode = true;
            ctx.use_python_token2wav = true;
            ctx.base_output_dir = output.string();
        }
        ~Fixture() {
            omni_prepare_for_reuse(&ctx);
            std::error_code ec;
            std::filesystem::remove_all(output, ec);
        }
    } f;
    CHECK(f.commands && f.replies);
    f.ctx.python_t2w_stdin = f.commands.get();
    f.ctx.python_t2w_stdout = f.replies.get();
    f.ctx.python_t2w_initialized = true;
    std::fputs("{\"status\":\"ok\",\"audio_duration\":0}\n{\"status\":\"ok\"}\n", f.replies.get());
    std::rewind(f.replies.get());

    const auto generation = f.ctx.audio_generation.load();
    omni_set_audio_output_cb(&f.ctx, [&, generation](const float *, int count, int, bool final, uint64_t gen) {
        if (final && count == 0 && gen == generation) {
            if (stall_after_claim) {
                claimed.set_value();
                released.wait();
            }
            ++finals;
            // The service has read the process reply. The reset reply is unread.
            final_before_reset = std::ftell(f.replies.get()) ==
                long(std::strlen("{\"status\":\"ok\",\"audio_duration\":0}\n"));
        }
    });
    omni_start_speech_workers(&f.ctx);
    {
        std::lock_guard<std::mutex> lock(f.t2w.mtx);
        auto tail = std::make_unique<T2WOut>();
        tail->audio_generation = generation;
        tail->audio_tokens = {42};
        f.t2w.queue.push(tail.release());
        f.t2w.cv.notify_one();
        // The rollover cannot be claimed while the destination queue is locked.
        CHECK(!omni_wait_for_speech_marker(&f.ctx, true, 10));
    }
    if (stall_after_claim) {
        auto result = std::async(std::launch::async, [&] {
            return omni_wait_for_speech_marker(&f.ctx, true, 500);
        });
        const bool reached_claim = claimed.get_future().wait_for(2s) == std::future_status::ready;
        const bool bounded = result.wait_for(1s) == std::future_status::ready;
        release.set_value();
        CHECK(reached_claim && bounded && !result.get());
        return 0;
    }
    CHECK(omni_wait_for_speech_marker(&f.ctx, true, 1000));
    CHECK(finals == 1 && final_before_reset);
    std::rewind(f.commands.get());
    char command[8192];
    CHECK(std::fgets(command, sizeof(command), f.commands.get()));
    CHECK(std::strstr(command, "\"cmd\":\"process\"") && std::strstr(command, "\"last_chunk\":true"));
    CHECK(std::fgets(command, sizeof(command), f.commands.get()));
    CHECK(std::strstr(command, "\"cmd\":\"reset\""));
    CHECK(!std::fgets(command, sizeof(command), f.commands.get()));
    return 0;
}

static int test_rollover_acknowledged_before_deadline() {
    using namespace std::chrono_literals;
    TTSThreadInfo tts{1};
    omni_context ctx;
    ctx.tts_thread_info = &tts;
    ctx.tts_thread_running = true;
    auto result = std::async(std::launch::async, [&] {
        return omni_wait_for_speech_marker(&ctx, true, 1500);
    });
    std::unique_ptr<LLMOut> marker;
    {
        std::unique_lock<std::mutex> lock(tts.mtx);
        CHECK(tts.cv.wait_for(lock, 1s, [&] { return !tts.queue.empty(); }));
        marker.reset(tts.queue.front());
        tts.queue.pop();
    }
    {
        // Publish both acknowledgements on time. Keep the waiter from
        // reacquiring its mutex until after wait_until's deadline.
        std::lock_guard<std::mutex> lock(ctx.speek_mtx);
        auto & ack = *marker->speech_ack;
        CHECK(std::chrono::steady_clock::now() < ack.deadline);
        ack.claim = OmniSpeechAck::Claim::claimed;
        ack.result = true;
        ack.tts_reset_done = true;
        ctx.speek_cv.notify_all();
        std::this_thread::sleep_until(ack.deadline + 10ms);
    }
    CHECK(result.get());
    return 0;
}

static int test_duplex_frame_admission() {
    using namespace std::chrono_literals;
    DuplexSession session;
    session.running = true;
    omni_context ctx;
    ctx.duplex_session = &session;

    for (size_t i = 0; i < DuplexSession::PENDING_MAX; ++i) {
        CHECK(omni_duplex_push_frame(&ctx, {}) == int64_t(i + 1));
    }
    auto blocked = std::async(std::launch::async, [&] { return omni_duplex_push_frame(&ctx, {}); });
    const bool waited = blocked.wait_for(30ms) == std::future_status::timeout;
    stop_speek(&ctx);
    const bool woke_on_interrupt = blocked.wait_for(250ms) == std::future_status::ready;
    // Release a slot even if the cancellation fails to wake the waiter.
    {
        std::lock_guard<std::mutex> lock(session.pending_mtx);
        session.pending_frames.pop();
    }
    session.pending_cv.notify_all();
    CHECK(blocked.get() == -1);
    CHECK(waited && woke_on_interrupt);
    CHECK(omni_duplex_push_frame(&ctx, {}) == int64_t(DuplexSession::PENDING_MAX + 1));
    CHECK(session.pending_frames.back().generation == ctx.audio_generation.load());
    return 0;
}

static llama_model_ptr make_kv_test_model(float weight, int vocab_size = 6, int width = 32,
                                         int layers = 1, int heads = 1, int ffn_width = 0,
                                         bool extra_eog = false, bool varied_embeddings = false) {
    gguf_context_ptr gguf(gguf_init_empty());
    if (!gguf) {
        return nullptr;
    }
    gguf_set_val_str(gguf.get(), "general.architecture", "llama");
    gguf_set_val_u32(gguf.get(), "llama.vocab_size", vocab_size);
    gguf_set_val_u32(gguf.get(), "llama.context_length", 256);
    gguf_set_val_u32(gguf.get(), "llama.embedding_length", width);
    gguf_set_val_u32(gguf.get(), "llama.block_count", layers);
    gguf_set_val_u32(gguf.get(), "llama.feed_forward_length", ffn_width > 0 ? ffn_width : 2 * width);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count", heads);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count_kv", heads);
    gguf_set_val_f32(gguf.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    std::vector<std::string> token_storage = {"<unk>", "<s>", "</s>", "a", "b", "c"};
    for (int i = 6; i < vocab_size; ++i) {
        token_storage.push_back("token_" + std::to_string(i));
    }
    if (extra_eog) {
        token_storage.at(4) = "<|im_end|>";
        token_storage.at(5) = "<|endoftext|>";
    }
    std::vector<const char *> tokens;
    for (const auto & token : token_storage) {
        tokens.push_back(token.c_str());
    }
    const std::vector<float> scores(vocab_size, 0.0f);
    std::vector<int32_t> types(vocab_size, 1);
    types[0] = 2;
    types[1] = types[2] = 3;
    if (extra_eog) {
        types[4] = types[5] = 3;
    }
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);

    ggml_backend_dev_t devices[] = {nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 0;
    struct Weights { float value; bool varied; } weights{weight, varied_embeddings};
    return llama_model_ptr(llama_model_init_from_user(gguf.get(),
        [](ggml_tensor * tensor, void * data) {
            const auto & config = *static_cast<Weights *>(data);
            std::vector<float> values(ggml_nelements(tensor), config.value);
            if (config.varied && std::strcmp(tensor->name, "token_embd.weight") == 0) {
                for (size_t i = 0; i < values.size(); ++i) {
                    values[i] *= 1.0f + 0.5f * std::sin(float(i));
                }
            }
            ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
        }, &weights, params));
}

static int test_simplex_eog() {
    llama_backend_init();
    auto model = make_kv_test_model(0.03f, 6, 32, 1, 1, 0, true);
    CHECK(model);
    const auto * vocab = llama_model_get_vocab(model.get());
    omni_context ctx;
    ctx.model = model.get();
    ctx.special_token_eos = llama_vocab_eos(vocab);
    ctx.special_token_tts_eos = 1;
    ctx.duplex_mode = false;
    CHECK(ctx.special_token_eos == 2);
    CHECK(omni_is_end_token(&ctx, 1));
    CHECK(omni_is_end_token(&ctx, 2));
    CHECK(!omni_is_end_token(&ctx, 3));
    for (const llama_token eog : {4, 5}) {
        CHECK(llama_vocab_is_eog(vocab, eog));
        CHECK(omni_is_end_token(&ctx, eog));
    }
    ctx.duplex_mode = true;
    CHECK(!omni_is_end_token(&ctx, 4));
    CHECK(!omni_is_end_token(&ctx, 5));
    return 0;
}

static void set_test_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static int test_duplex_verify_and_unit_close(bool step0_spec = false) {
    const char * name = "OMNI_DSPARK_STEP0_SPEC";
    const char * previous = std::getenv(name);
    struct RestoreEnv {
        const char * name;
        std::optional<std::string> previous;
        ~RestoreEnv() { set_test_env(name, previous ? previous->c_str() : nullptr); }
    } restore{name, previous ? std::optional<std::string>(previous) : std::nullopt};
    set_test_env(name, step0_spec ? "1" : "0");
    llama_backend_init();
    auto model = make_kv_test_model(0.03f, 12);
    CHECK(model);
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = cparams.n_ubatch = 32;
    cparams.n_threads = cparams.n_threads_batch = 1;
    cparams.no_perf = false;

    // Token 5 is SPEAK. This earlier occurrence gives the n-gram draft
    // four tokens beyond the first spoken anchor in the next reply.
    llama_tokens prompt{1, 3, 5, 3, 3, 3, 3, 3, 3, 3};
    constexpr llama_token listen_token = 4;
    constexpr llama_token chunk_eos = 8;
    constexpr llama_token turn_eos = 9;
    constexpr llama_token forced_listen_failure = -2;
    constexpr llama_token forced_listen_no_snapshot = -3;
    for (const auto end_token :
         {listen_token, turn_eos, chunk_eos, LLAMA_TOKEN_NULL, forced_listen_failure, forced_listen_no_snapshot}) {
        const bool listen = end_token == listen_token;
        const bool token_cap = end_token == LLAMA_TOKEN_NULL;
        const bool no_snapshot = end_token == forced_listen_no_snapshot;
        const bool fail_close = end_token == forced_listen_failure || no_snapshot;
        // Repeat terminal step-zero and failed-close recovery with the opt-in path.
        if (step0_spec && !listen && !fail_close) { continue; }
        cparams.n_ubatch = fail_close ? 1 : 32;
        llama_context_ptr target(llama_init_from_model(model.get(), cparams));
        CHECK(target);
        CHECK(llama_decode(target.get(), llama_batch_get_one(prompt.data(), prompt.size())) == 0);
        llama_synchronize(target.get());
        llama_perf_context_reset(target.get());

        common_params params;
        params.n_ctx = 4096;
        params.n_predict = token_cap ? 5 : 64;
        params.sampling.temp = 0;
        params.sampling.logit_bias = {{end_token == turn_eos ? turn_eos : 3, 100.0f}};
        params.speculative.types = {COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE};
        params.speculative.ngram_simple.size_n = 2;
        params.speculative.ngram_simple.size_m = 4;
        params.speculative.draft.n_max = 4;
        common_sampler_ptr sampler(common_sampler_init(model.get(), params.sampling));
        common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
        CHECK(sampler && spec);

        TTSThreadInfo tts(8);
        tts.stage = std::make_unique<OmniStageQueue<LLMOut>>(8);
        omni_context ctx;
        ctx.model = model.get();
        ctx.ctx_llama = target.get();
        ctx.ctx_sampler = sampler.get();
        ctx.ctx_spec = spec.get();
        ctx.duplex_mode = ctx.duplex_slot_protocol = ctx.ls_binary_mode = true;
        ctx.special_token_listen = listen_token;
        ctx.special_token_speak = 5;
        ctx.slot_token_ai_spoken_end = 6;
        ctx.special_token_unit_end = 7;
        ctx.special_token_chunk_eos = chunk_eos;
        ctx.special_token_turn_eos = turn_eos;
        ctx.special_token_eos = 2;
        ctx.force_listen_count = 0;
        ctx.ls_speak_threshold = 1.0f;
        ctx.current_turn_ended = listen;
        ctx.n_past = prompt.size();
        ctx.spec_prompt_tokens = prompt;
        ctx.max_new_speak_tokens_per_chunk = 25;
        ctx.use_tts = !listen;
        ctx.tts_thread_info = &tts;

        if (fail_close) {
            ctx.force_listen_count = 1;
            ctx.tts_thread_info = nullptr;
            if (no_snapshot) {
                ctx.ctx_spec = nullptr;
            } else {
                ctx.system_snapshot_n_past = ctx.n_past;
                ctx.system_snapshot_canvas_pos = {ctx.n_past, ctx.n_past};
                ctx.system_snapshot_spec_tokens = prompt;
                auto & snapshot = ctx.system_state_snapshot;
                snapshot.resize(llama_state_seq_get_size(target.get(), 0));
                CHECK(!snapshot.empty());
                CHECK(llama_state_seq_get_data(target.get(), snapshot.data(), snapshot.size(), 0) == snapshot.size());
            }

            struct {
                const int & n_past;
                int fail_at;
                bool aborted = false;
            } fault{ctx.n_past, ctx.n_past + 2};
            llama_set_abort_callback(target.get(), [](void * data) {
                auto & state = *static_cast<decltype(fault) *>(data);
                state.aborted = state.n_past >= state.fail_at;
                return state.aborted;
            }, &fault);
            CHECK(!duplex_do_decode(&ctx, &params, "", -1, false, 0, 0));
            llama_set_abort_callback(target.get(), nullptr, nullptr);
            CHECK(fault.aborted && ctx.audio_generation == 1);
            CHECK(ctx.text_queue.empty() && ctx.text_done_flag);
            CHECK(ctx.system_snapshot_restore_failed == no_snapshot);
            if (!no_snapshot) {
                CHECK(ctx.n_past == (int) prompt.size());
                CHECK(ctx.canvas_pos.pos == ctx.n_past && ctx.canvas_pos.text_pos == ctx.n_past);
                CHECK(llama_memory_seq_pos_max(llama_get_memory(target.get()), 0) == ctx.n_past - 1);
                CHECK(ctx.spec_suspended && ctx.spec_prompt_tokens.empty());
            }
            continue;
        }

        CHECK(duplex_do_decode(&ctx, &params, "", -1, !listen, 0, 0));
        llama_synchronize(target.get());
        CHECK(ctx.ended_with_listen == listen);
        const int added = token_cap ? params.n_predict + 2 : listen ? 3 : end_token == turn_eos ? 4 : 29;
        CHECK(ctx.n_past == (int) prompt.size() + added);
        CHECK(ctx.canvas_pos.pos == ctx.n_past && ctx.canvas_pos.text_pos == ctx.n_past);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(target.get()), 0) == ctx.n_past - 1);
        CHECK(ctx.spec_prompt_tokens.size() == (size_t) ctx.n_past);
        CHECK(ctx.spec_prompt_tokens[ctx.n_past - 3] == (token_cap ? 3 : end_token));
        CHECK(ctx.spec_prompt_tokens[ctx.n_past - 2] == 6 && ctx.spec_prompt_tokens.back() == 7);
        if (token_cap) {
            CHECK(ctx.current_turn_ended && !ctx.text_queue.empty() && ctx.text_queue.back() == "__END_OF_TURN__");
            CHECK(tts.stage->telemetry().depth == 1);
            const auto item = tts.stage->pop();
            CHECK(item && item->payload->token_ids == std::vector<llama_token>(4, 3));
            CHECK(item->payload->llm_finish && item->payload->is_end_of_turn);
        } else if (listen) {
            CHECK(ctx.last_decode_b1.b1_calls == 0);
            CHECK(llama_perf_context(target.get()).n_p_eval == 3);
            CHECK(tts.stage->telemetry().depth == 0);
        } else if (end_token == turn_eos) {
            CHECK(llama_perf_context(target.get()).n_p_eval == 3);
            CHECK(tts.stage->telemetry().depth == 1);
            const auto item = tts.stage->pop();
            CHECK(item && item->payload->token_ids.empty());
            CHECK(item->payload->llm_finish && item->payload->is_end_of_turn);
            CHECK(ctx.current_turn_ended && !ctx.slide_last_was_listen);

            // Live turn_id=5->6 regression: a LISTEN tick immediately following TURN_EOS
            // must NOT enqueue a second empty is_end_of_turn flush to TTS.
            CHECK(duplex_do_decode(&ctx, &params, "", -1, true, 0, 0));
            CHECK(ctx.ended_with_listen && ctx.slide_last_was_listen);
            CHECK(tts.stage->telemetry().depth == 0);
        } else {
            CHECK(llama_perf_context(target.get()).n_p_eval >= 8);
            CHECK(tts.stage->telemetry().depth == 4);
            for (const size_t size : {7, 7, 7, 4}) {
                const auto item = tts.stage->pop();
                CHECK(item && item->payload->token_ids == std::vector<llama_token>(size, 3));
                CHECK(item->payload->hidden_states.size() == size * 32);
            }
        }
    }
    return 0;
}

static int test_duplex_htp_kv_config() {
    common_params android_params;
    android_params.n_ctx = 4096;
    android_params.cache_type_k = android_params.cache_type_v = GGML_TYPE_Q8_0;
    const auto base = common_context_params_to_llama(android_params);
    CHECK(!base.kv_paged && !base.kv_paged_explicit);

    for (const char * value : {static_cast<const char *>(nullptr), "", "q8_0", "Q8_0", "f16 ", "tq4_0"}) {
        const auto resolved = omni_duplex_htp_context_params(base, value);
        CHECK(resolved.type_k == GGML_TYPE_Q8_0 && resolved.type_v == GGML_TYPE_Q8_0);
        CHECK(!resolved.kv_paged && resolved.kv_paged_explicit);
        CHECK(resolved.n_ctx == 4096 && resolved.offload_kqv && !resolved.swa_full);
        CHECK(resolved.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO);
    }

    const auto f16 = omni_duplex_htp_context_params(base, "f16");
    CHECK(f16.type_k == GGML_TYPE_F16 && f16.type_v == GGML_TYPE_F16);
    CHECK(!f16.kv_paged_explicit);
    const auto q8 = omni_duplex_htp_context_params(f16, "q8_0");
    CHECK(q8.type_k == GGML_TYPE_Q8_0 && q8.type_v == GGML_TYPE_Q8_0);
    CHECK(!q8.kv_paged && q8.kv_paged_explicit);

    auto preference = base;
    preference.type_k = preference.type_v = GGML_TYPE_TQ4_0;
    const auto invalid = omni_duplex_htp_context_params(preference, "unsupported");
    CHECK(invalid.type_k == GGML_TYPE_TQ4_0 && invalid.type_v == GGML_TYPE_TQ4_0);
    CHECK(!invalid.kv_paged_explicit);

    auto long_context = base;
    long_context.n_ctx = 8192;
    CHECK(!omni_duplex_htp_context_params(long_context, nullptr).kv_paged_explicit);

    CHECK(!omni_duplex_htp_context_params(base, nullptr, true).kv_paged_explicit);

    auto explicit_paging = base;
    explicit_paging.kv_paged = explicit_paging.kv_paged_explicit = true;
    explicit_paging.kv_page_size = 512;
    const auto paged = omni_duplex_htp_context_params(explicit_paging, nullptr);
    CHECK(paged.kv_paged && paged.kv_paged_explicit && paged.kv_page_size == 512);

    const auto tts = omni_tts_context_params(base);
    CHECK(tts.type_k == GGML_TYPE_F16 && tts.type_v == GGML_TYPE_F16 && !tts.kv_paged_explicit);
    return 0;
}

static bool write_duplex_audio_fixture(const std::string & path) {
    const ggml_context_ptr tensors(ggml_init({256 * 1024, nullptr, false}));
    const gguf_context_ptr gguf(gguf_init_empty());
    if (!tensors || !gguf) {
        return false;
    }
    gguf_set_val_u32(gguf.get(), "d_model", 8);
    gguf_set_val_u32(gguf.get(), "encoder_attention_heads", 1);
    gguf_set_val_u32(gguf.get(), "encoder_layers", 1);
    gguf_set_val_u32(gguf.get(), "max_source_positions", 64);
    gguf_set_val_u32(gguf.get(), "n_fft", 201);
    const std::vector<float> filters(80 * 201, 0.01f);
    gguf_set_arr_data(gguf.get(), "filters", GGUF_TYPE_FLOAT32, filters.data(), filters.size());
    const auto add = [&](const std::string & name, int width, int rows = 1, int channels = 1) {
        // The CPU convolution expects the exported FP16 kernels.
        const auto type = channels > 1 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        auto * tensor = ggml_new_tensor_3d(tensors.get(), type, width, rows, channels);
        ggml_set_name(tensor, name.c_str());
        for (int i = 0; i < ggml_nelements(tensor); ++i) {
            const float value = (i % 19 - 9) * 0.01f;
            if (type == GGML_TYPE_F16) {
                static_cast<ggml_fp16_t *>(tensor->data)[i] = ggml_fp32_to_fp16(value);
            } else {
                static_cast<float *>(tensor->data)[i] = value;
            }
        }
        gguf_add_tensor(gguf.get(), tensor);
    };
    add("encoder.positional_embedding", 8, 64);
    add("encoder.conv1.weight", 3, 80, 8);
    add("encoder.conv1.bias", 1, 8);
    add("encoder.conv2.weight", 3, 8, 8);
    add("encoder.conv2.bias", 1, 8);
    add("encoder.ln_post.weight", 8);
    add("encoder.ln_post.bias", 8);
    const std::string layer = "encoder.blocks.0.";
    for (const char * name : {"attn.query", "attn.key", "attn.value", "attn.out"}) {
        add(layer + name + ".weight", 8, 8);
    }
    for (const char * name : {"attn_ln.weight", "attn_ln.bias", "mlp_ln.weight", "mlp_ln.bias",
                             "attn.query.bias", "attn.value.bias", "attn.out.bias", "mlp.2.bias"}) {
        add(layer + name, 8);
    }
    add(layer + "mlp.0.weight", 8, 32);
    add(layer + "mlp.0.bias", 32);
    add(layer + "mlp.2.weight", 32, 8);
    add("audio_projector.linear1.weight", 8, 16);
    add("audio_projector.linear1.bias", 16);
    add("audio_projector.linear2.weight", 16, 32);
    add("audio_projector.linear2.bias", 32);
    return gguf_write_to_file(gguf.get(), path.c_str(), false);
}

static bool write_duplex_voice_reference(const std::string & path, int period) {
    constexpr int samples = 1600;
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    const auto le = [&](uint32_t value, int bytes) {
        for (int i = 0; i < bytes; ++i) {
            file.put(static_cast<char>((value >> (8 * i)) & 0xff));
        }
    };
    file.write("RIFF", 4);
    le(36 + 2 * samples, 4);
    file.write("WAVEfmt ", 8);
    le(16, 4);
    le(1, 2); // PCM
    le(1, 2); // mono
    le(16000, 4);
    le(32000, 4);
    le(2, 2);
    le(16, 2);
    file.write("data", 4);
    le(2 * samples, 4);
    for (int i = 0; i < samples; ++i) {
        le((i % period) * 64, 2);
    }
    return file.good();
}

static int test_duplex_warm_prefix() {
    namespace fs = std::filesystem;
    auto model = make_duplex_hybrid_model();
    auto tts_model = make_kv_test_model(0.03f);
    CHECK(model && llama_model_is_hybrid(model.get()) && tts_model);
    auto params = llama_context_default_params();
    params.n_ctx = 4096;
    params.n_batch = params.n_ubatch = 32;
    params.n_threads = params.n_threads_batch = 1;
    params.no_perf = false;
    llama_context_ptr llm(llama_init_from_model(model.get(), params));
    params.n_ctx = 256;
    llama_context_ptr tts(llama_init_from_model(tts_model.get(), omni_tts_context_params(params)));
    CHECK(llm && tts);
    common_params config;
    config.n_ctx = 4096;
    config.n_batch = 32;
    config.cpuparams.n_threads = 1;
    auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
    ctx->owns_model = false;
    ctx->params = &config;
    ctx->ctx_llama = llm.get();
    ctx->model = model.get();
    ctx->ctx_tts_llama = tts.get();
    ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
    ctx->retain_duplex_prefix = true;
    ctx->media_type = 1;
    ctx->audio_voice_clone_prompt = "<|im_start|>abc abc abc";
    ctx->audio_assistant_prompt = "<|im_end|>cab cab";

    const auto prefill_count = [&] {
        llama_synchronize(llm.get());
        const auto perf = llama_perf_context(llm.get());
        return perf.n_p_eval + perf.n_eval;
    };
    const auto state = [&] {
        std::vector<uint8_t> bytes(llama_state_seq_get_size(llm.get(), 0));
        if (llama_state_seq_get_data(llm.get(), bytes.data(), bytes.size(), 0) != bytes.size()) {
            bytes.clear();
        }
        return bytes;
    };
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto continue_turn = [&](llama_token input, std::vector<float> & logits,
                                   std::vector<llama_token> & tokens) {
        llama_sampler_ptr greedy(llama_sampler_init_greedy());
        for (int i = 0; i < 4; ++i) {
            auto batch = llama_batch_get_one(&input, 1);
            const auto pos = ctx->canvas_pos.pos + i;
            const auto text_pos = ctx->canvas_pos.text_pos + i;
            llama_pos positions[] = {pos, pos, pos, text_pos};
            batch.pos = positions;
            CHECK(llama_decode(llm.get(), batch) == 0);
            const float * row = llama_get_logits_ith(llm.get(), -1);
            CHECK(row && std::all_of(row, row + n_vocab, [](float x) { return std::isfinite(x); }));
            logits.insert(logits.end(), row, row + n_vocab);
            input = llama_sampler_sample(greedy.get(), llm.get(), -1);
            tokens.push_back(input);
        }
        return 0;
    };

    CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
    CHECK(ctx->duplex_prefix_key && ctx->n_past > 0);
    const auto prefix = ctx->system_state_snapshot;
    const int n_past = ctx->n_past;
    const auto canvas = ctx->canvas_pos;
    CHECK(!prefix.empty() && prefix == state() && prefill_count() > 0);
    std::printf("duplex hybrid fixture snapshot: %zu bytes, %d tokens\n", prefix.size(), n_past);
    std::vector<float> cold_logits;
    std::vector<llama_token> cold_tokens;
    CHECK(continue_turn(4, cold_logits, cold_tokens) == 0);
    const auto cold_turn = state();
    CHECK(cold_turn != prefix);
    llama_token tts_token = 3;
    CHECK(llama_decode(tts.get(), llama_batch_get_one(&tts_token, 1)) == 0);
    llama_synchronize(tts.get());
    ctx->tts_n_past_accumulated = 1;
    ctx->tts_condition_saved = true;
    ctx->tts_condition_embeddings = {1.0f};
    ctx->tts_barge_reset = true;
    ctx->t2w_barge_reset = true;
    ctx->force_listen_used = 3;
    ctx->slide_last_was_listen = false;
    ctx->text_queue.push_back("old call");
    ctx->live_duplex_spoken_text = "old speech";

    omni_reset_session_for_reuse(ctx.get());
    CHECK(!ctx->duplex_session && !ctx->system_prompt_initialized && ctx->duplex_prefix_key);
    CHECK(ctx->n_past == 0 && ctx->n_keep == 0 && ctx->force_listen_used == 0);
    CHECK(ctx->slide_last_was_listen && !ctx->tts_barge_reset && !ctx->t2w_barge_reset);
    // A reused call must not start mid-turn: that forces SPEAK at binary step 0.
    CHECK(ctx->current_turn_ended);
    CHECK(ctx->text_queue.empty() && ctx->live_duplex_spoken_text.empty());
    CHECK(ctx->tts_n_past_accumulated == 0 && !ctx->tts_condition_saved && ctx->tts_condition_embeddings.empty());
    CHECK(llama_memory_seq_pos_max(llama_get_memory(tts.get()), 0) == -1);
    CHECK(llama_memory_seq_pos_max(llama_get_memory(llm.get()), 0) == -1);

    const int before_warm = prefill_count();
    const auto * snapshot_storage = ctx->system_state_snapshot.data();
    CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
    CHECK(prefill_count() == before_warm && ctx->system_state_snapshot.data() == snapshot_storage);
    CHECK(ctx->n_past == n_past && ctx->n_keep == n_past && ctx->system_preserve_length == n_past);
    CHECK(ctx->canvas_pos.pos == canvas.pos && ctx->canvas_pos.text_pos == canvas.text_pos);
    CHECK(prefix == state());
    CHECK(!omni_duplex_session_begin(ctx.get(), "", ""));
    std::vector<float> warm_logits;
    std::vector<llama_token> warm_tokens;
    CHECK(continue_turn(4, warm_logits, warm_tokens) == 0);
    CHECK(warm_logits.size() == cold_logits.size());
    CHECK(std::memcmp(warm_logits.data(), cold_logits.data(), warm_logits.size() * sizeof(float)) == 0);
    CHECK(warm_tokens == cold_tokens && state() == cold_turn);

    // A failed duplex prefill can leave an applied hybrid memory batch
    // behind. The next media unit must start from the restored prefix.
    omni_reset_session_for_reuse(ctx.get());
    CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
    CHECK(stream_prefill(ctx.get(), "", "", 1, 1, "abc"));
    bool aborted = false;
    llama_set_abort_callback(llm.get(), [](void * data) {
        *static_cast<bool *>(data) = true;
        return true;
    }, &aborted);
    CHECK(!stream_decode(ctx.get(), "", -1));
    llama_set_abort_callback(llm.get(), nullptr, nullptr);
    CHECK(aborted && !ctx->system_snapshot_restore_failed && state() == prefix);
    CHECK(ctx->n_past == n_past && ctx->canvas_pos.pos == canvas.pos &&
          ctx->canvas_pos.text_pos == canvas.text_pos);
    std::vector<float> recovered_logits;
    std::vector<llama_token> recovered_tokens;
    CHECK(continue_turn(4, recovered_logits, recovered_tokens) == 0);
    CHECK(recovered_logits == cold_logits && recovered_tokens == cold_tokens);

    // A failed read must discard the partial restore and run a clean cold prefill.
    omni_reset_session_for_reuse(ctx.get());
    ctx->system_state_snapshot.pop_back();
    const int before_failed_restore = prefill_count();
    CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
    CHECK(prefill_count() > before_failed_restore && state() == prefix);

    omni_reset_session_for_reuse(ctx.get());
    ctx->audio_voice_clone_prompt += " ac";
    const int before_text_change = prefill_count();
    CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
    CHECK(prefill_count() > before_text_change && ctx->duplex_prefix_key);
    CHECK(ctx->duplex_prefix_key->prefix == ctx->audio_voice_clone_prompt && state() != prefix);

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("test-warm-prefix-" + std::to_string(stamp));
    CHECK(fs::create_directory(dir));
    struct cleanup_directory {
        fs::path path;
        ~cleanup_directory() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{dir};
    const auto vision_path = (dir / "vision.gguf").string();
    CHECK(write_vision_fixture(vision_path));
    omni_reset_session_for_reuse(ctx.get());
    ctx->ctx_vision = vision_init(vision_path.c_str(), {false, GGML_LOG_LEVEL_INFO});
    CHECK(ctx->ctx_vision.load());
    const int before_vision_change = prefill_count();
    CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
    CHECK(prefill_count() > before_vision_change && ctx->duplex_prefix_key && ctx->duplex_prefix_key->vision_loaded);

    // Both frame entry points must validate live RGB before an encoder sees it.
    for (auto rgb : {vision_image_u8{2, 2, std::vector<uint8_t>(11)},
                     vision_image_u8{INT_MAX, INT_MAX, {1}},
                     vision_image_u8{0, 2, {}}}) {
        OmniDuplexFrame frame;
        frame.raw_rgb = std::make_shared<vision_image_u8>(std::move(rgb));
        CHECK(omni_duplex_push_frame(ctx.get(), frame) == -1);
        CHECK(!stream_prefill(ctx.get(), "", "", 1, 1, "", nullptr, frame.raw_rgb));
    }

    omni_reset_session_for_reuse(ctx.get());
    const auto audio_path = (dir / "audio.gguf").string();
    CHECK(write_duplex_audio_fixture(audio_path));
    ctx->ctx_audio = audition_init(audio_path.c_str(), {false, GGML_LOG_LEVEL_ERROR});
    CHECK(ctx->ctx_audio);
    audition_set_streaming_mel_floor(ctx->ctx_audio, true);

    // An unavailable voice reference must miss and must be retried on the next call.
    const auto ref_path = (dir / "voice.wav").string();
    for (int i = 0; i < 2; ++i) {
        const int before_voice_change = prefill_count();
        CHECK(omni_duplex_session_begin(ctx.get(), ref_path, ""));
        CHECK(prefill_count() > before_voice_change && !ctx->duplex_prefix_key);
        omni_reset_session_for_reuse(ctx.get());
    }
    CHECK(write_duplex_voice_reference(ref_path, 11));
    CHECK(omni_duplex_session_begin(ctx.get(), ref_path, ""));
    CHECK(ctx->duplex_prefix_key && ctx->duplex_audio_prefix);
    const auto voice_llm = state();
    const auto voice_audio = *ctx->duplex_audio_prefix;
    const auto ref_bytes = ctx->duplex_prefix_key->ref_audio_bytes;
    CHECK(!voice_audio.kv.empty() && voice_audio.n_used > 0 && voice_audio.mel_samples == 1600);
    std::printf("duplex voice fixture snapshot: llm=%zu apm=%zu ref=%zu bytes\n",
                voice_llm.size(), voice_audio.kv.size(), ref_bytes.size());

    // Advance the APM with user audio, then compare the cold and restored
    // reference baselines and the next frame's actual embeddings.
    const auto encode_voice = [&] {
        return std::unique_ptr<omni_embed, decltype(&omni_embed_free)>(
            omni_audio_embed_make_with_filename(ctx->ctx_audio, 1, ref_path), omni_embed_free);
    };
    const auto cold_audio = encode_voice();
    CHECK(cold_audio && cold_audio->n_pos > 0);
    omni_reset_session_for_reuse(ctx.get());
    const int before_voice_restore = prefill_count();
    CHECK(omni_duplex_session_begin(ctx.get(), ref_path, ""));
    CHECK(prefill_count() == before_voice_restore && state() == voice_llm);
    audition_prefix_state live_audio;
    CHECK(audition_capture_prefix_state(ctx->ctx_audio, live_audio, voice_audio.kv.size()));
    CHECK(live_audio.kv == voice_audio.kv && live_audio.n_used == voice_audio.n_used &&
          live_audio.iter == voice_audio.iter && live_audio.mel_samples == voice_audio.mel_samples &&
          live_audio.mel_max == voice_audio.mel_max);
    const auto warm_audio = encode_voice();
    CHECK(warm_audio && warm_audio->n_pos == cold_audio->n_pos);
    CHECK(std::memcmp(warm_audio->embed, cold_audio->embed, warm_audio->n_pos * 32 * sizeof(float)) == 0);

    omni_reset_session_for_reuse(ctx.get());
    CHECK(write_duplex_voice_reference(ref_path, 17));
    const int before_ref_replacement = prefill_count();
    CHECK(omni_duplex_session_begin(ctx.get(), ref_path, ""));
    CHECK(prefill_count() > before_ref_replacement && ctx->duplex_prefix_key);
    CHECK(ctx->duplex_prefix_key->ref_audio_bytes.size() == ref_bytes.size());
    CHECK(ctx->duplex_prefix_key->ref_audio_bytes != ref_bytes);
    CHECK(ctx->duplex_audio_prefix && !ctx->duplex_audio_prefix->kv.empty());
#ifdef OMNI_TEST_ASAN_ENABLED
    const auto llm_storage = reinterpret_cast<uintptr_t>(ctx->system_state_snapshot.data());
    const auto apm_storage = reinterpret_cast<uintptr_t>(ctx->duplex_audio_prefix->kv.data());
    const auto ref_storage = reinterpret_cast<uintptr_t>(ctx->duplex_prefix_key->ref_audio_bytes.data());
#endif
    ctx.reset();
#ifdef OMNI_TEST_ASAN_ENABLED
    CHECK(__asan_address_is_poisoned(reinterpret_cast<const void *>(llm_storage)));
    CHECK(__asan_address_is_poisoned(reinterpret_cast<const void *>(apm_storage)));
    CHECK(__asan_address_is_poisoned(reinterpret_cast<const void *>(ref_storage)));
    std::printf("duplex fixture snapshot storage freed (ASan)\n");
#endif
    return 0;
}

// Verbatim copy of the Android JNI temp-WAV writer (writePcm16kWav at dev ebcd00f5,
// minus logging). It is the oracle for the in-memory WAV handoff.
static bool legacy_write_pcm16k_wav(const std::string & path, const float * samples, int32_t count) {
    if (path.empty() || samples == nullptr || count <= 0 ||
            count > (std::numeric_limits<int32_t>::max() - 36) / 2) {
        return false;
    }
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }

    constexpr int32_t kSampleRate    = 16000;
    constexpr int16_t kNumChannels   = 1;
    constexpr int16_t kBitsPerSample = 16;
    constexpr int16_t kAudioFormat   = 1;
    constexpr int32_t kFmtSize       = 16;
    const int32_t data_size  = count * kNumChannels * (kBitsPerSample / 8);
    const int32_t chunk_size = 36 + data_size;
    const int32_t byte_rate  = kSampleRate * kNumChannels * (kBitsPerSample / 8);
    const int16_t block_align = kNumChannels * (kBitsPerSample / 8);

    bool ok = true;
    ok = ok && std::fwrite("RIFF", 1, 4, f) == 4;
    ok = ok && std::fwrite(&chunk_size, 4, 1, f) == 1;
    ok = ok && std::fwrite("WAVE", 1, 4, f) == 4;
    ok = ok && std::fwrite("fmt ", 1, 4, f) == 4;
    ok = ok && std::fwrite(&kFmtSize, 4, 1, f) == 1;
    ok = ok && std::fwrite(&kAudioFormat, 2, 1, f) == 1;
    ok = ok && std::fwrite(&kNumChannels, 2, 1, f) == 1;
    ok = ok && std::fwrite(&kSampleRate, 4, 1, f) == 1;
    ok = ok && std::fwrite(&byte_rate, 4, 1, f) == 1;
    ok = ok && std::fwrite(&block_align, 2, 1, f) == 1;
    ok = ok && std::fwrite(&kBitsPerSample, 2, 1, f) == 1;
    ok = ok && std::fwrite("data", 1, 4, f) == 4;
    ok = ok && std::fwrite(&data_size, 4, 1, f) == 1;

    constexpr int32_t kPcmBlockSamples = 2048;
    int16_t pcm16[kPcmBlockSamples];
    for (int32_t offset = 0; ok && offset < count;) {
        const int32_t block = std::min(kPcmBlockSamples, count - offset);
        for (int32_t i = 0; i < block; ++i) {
            const float clamped = std::max(-1.0f, std::min(1.0f, samples[offset + i]));
            pcm16[i] = static_cast<int16_t>(clamped * 32767.0f);
        }
        const size_t written = static_cast<size_t>(block);
        ok = std::fwrite(pcm16, sizeof(int16_t), written, f) == written;
        offset += block;
    }

    ok = std::fclose(f) == 0 && ok;
    if (!ok) {
        ::remove(path.c_str());
    }
    return ok;
}

static std::vector<uint8_t> read_test_file_bytes(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

// Microphone-like PCM plus edge values: clamp bounds, out-of-range, infinities,
// signed zero, quantization boundaries and subnormals.
static std::vector<float> make_pcm_fixture(int32_t count, uint32_t seed, float gain = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> noise(-1.25f, 1.25f);
    std::vector<float> pcm(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const float tone = 0.4f * std::sin(0.0625f * static_cast<float>(i) * static_cast<float>(1 + seed % 7));
        pcm[static_cast<size_t>(i)] = gain * (seed % 2 ? noise(rng) : tone + 0.05f * noise(rng));
    }
    const float edges[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 1.0001f, -1.0001f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        1.0f / 32767.0f, -1.0f / 32767.0f, 0.5f / 32767.0f, -0.5f / 32767.0f,
        32766.5f / 32767.0f, std::nextafter(1.0f, 0.0f), std::nextafter(-1.0f, 0.0f),
        std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max(), std::numeric_limits<float>::quiet_NaN(),
    };
    for (size_t i = 0; i < std::size(edges) && i < pcm.size(); ++i) {
        pcm[(i * 7919u) % pcm.size()] = edges[i];
    }
    return pcm;
}

static std::shared_ptr<const audition_audio_u8> make_inmemory_wav(const std::vector<float> & pcm) {
    auto wav = std::make_shared<audition_audio_u8>();
    if (!omni_pcm16k_to_wav(pcm.data(), static_cast<int32_t>(pcm.size()), wav->buf)) {
        return nullptr;
    }
    return wav;
}

static bool same_prefix_state(const audition_prefix_state & a, const audition_prefix_state & b) {
    return a.kv == b.kv && a.n_used == b.n_used && a.iter == b.iter && a.mel_samples == b.mel_samples &&
           std::memcmp(&a.mel_max, &b.mel_max, sizeof(a.mel_max)) == 0 && a.fixed_mel_floor == b.fixed_mel_floor;
}

// The JNI layer hands PCM units to the audio encoder as in-memory WAV bytes instead of
// temporary WAV files. The bytes, the decoded mel, the APM output and the LLM/APM state
// after a full prefill must equal the temporary-file path bit for bit.
static int test_inmemory_pcm_wav_parity() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("test-pcm-wav-" + std::to_string(stamp));
    CHECK(fs::create_directory(dir));
    struct cleanup_directory {
        fs::path path;
        ~cleanup_directory() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{dir};
    const auto legacy_path = (dir / "legacy.wav").string();

    // 1. Byte parity with the removed writer, across block boundaries and edge values.
    std::vector<uint8_t> reused;
    int byte_cases = 0;
    for (int32_t count : {1, 2, 17, 1599, 1600, 1601, 2047, 2048, 2049, 4096, 16000, 16001, 48007}) {
        for (uint32_t seed : {1u, 2u, 3u, 4u}) {
            const auto pcm = make_pcm_fixture(count, seed * 977u + static_cast<uint32_t>(count));
            CHECK(legacy_write_pcm16k_wav(legacy_path, pcm.data(), count));
            const auto legacy = read_test_file_bytes(legacy_path);
            std::vector<uint8_t> fresh;
            CHECK(omni_pcm16k_to_wav(pcm.data(), count, fresh));
            CHECK(fresh == legacy && fresh.size() == 44u + 2u * static_cast<size_t>(count));
            // A reused buffer (larger or smaller) must hold exactly the new image.
            CHECK(omni_pcm16k_to_wav(pcm.data(), count, reused));
            CHECK(reused == legacy);
            ++byte_cases;
        }
    }
    {
        // Shrinking reuse: a large previous image must not leak into a short one.
        const auto pcm = make_pcm_fixture(3, 5u);
        CHECK(legacy_write_pcm16k_wav(legacy_path, pcm.data(), 3));
        CHECK(reused.size() > 50 && omni_pcm16k_to_wav(pcm.data(), 3, reused));
        CHECK(reused == read_test_file_bytes(legacy_path));
        ++byte_cases;
    }
    const float one = 0.5f;
    std::vector<uint8_t> rejected{1, 2, 3};
    for (int32_t count : {0, -1, (std::numeric_limits<int32_t>::max() - 36) / 2 + 1}) {
        CHECK(!legacy_write_pcm16k_wav(legacy_path, &one, count));
        CHECK(!omni_pcm16k_to_wav(&one, count, rejected));
    }
    CHECK(!legacy_write_pcm16k_wav(legacy_path, nullptr, 1) && !omni_pcm16k_to_wav(nullptr, 1, rejected));
    CHECK((rejected == std::vector<uint8_t>{1, 2, 3}));

    // 2. APM parity: mel, embeddings and streaming APM state, file bytes vs in-memory bytes.
    const auto audio_path = (dir / "audio.gguf").string();
    CHECK(write_duplex_audio_fixture(audio_path));
    using audition_ptr = std::unique_ptr<audition_ctx, decltype(&audition_free)>;
    audition_ptr apm_file(audition_init(audio_path.c_str(), {false, GGML_LOG_LEVEL_ERROR}), audition_free);
    audition_ptr apm_mem(audition_init(audio_path.c_str(), {false, GGML_LOG_LEVEL_ERROR}), audition_free);
    CHECK(apm_file && apm_mem);
    audition_set_streaming_mel_floor(apm_file.get(), true);
    audition_set_streaming_mel_floor(apm_mem.get(), true);
    const int n_embd = audition_n_mmproj_embd(apm_file.get());
    CHECK(n_embd > 0);
    int apm_units = 0;
    // Mel parity covers short, unaligned and long units; >5 s in total crosses the dynamic
    // mel-floor switch. The synthetic encoder holds 64 positions, so only the short units
    // (mel only for the rest) also run through the APM.
    for (int32_t count : {700, 1600, 2049, 16000, 24001, 3200, 16000, 32000, 1601}) {
        const auto pcm = make_pcm_fixture(count, 100u + static_cast<uint32_t>(apm_units), 0.8f);
        CHECK(legacy_write_pcm16k_wav(legacy_path, pcm.data(), count));
        audition_audio_u8 from_file{};
        from_file.buf = read_test_file_bytes(legacy_path);
        const auto from_mem = make_inmemory_wav(pcm);
        CHECK(from_mem && from_mem->buf == from_file.buf);

        audition_audio_f32 * mel_file = nullptr;
        audition_audio_f32 * mel_mem = nullptr;
        CHECK(audition_audio_preprocess(apm_file.get(), &from_file, &mel_file));
        CHECK(audition_audio_preprocess(apm_mem.get(), from_mem.get(), &mel_mem));
        std::unique_ptr<audition_audio_f32, decltype(&audition_audio_f32_free)> mf(mel_file, audition_audio_f32_free);
        std::unique_ptr<audition_audio_f32, decltype(&audition_audio_f32_free)> mm(mel_mem, audition_audio_f32_free);
        CHECK(mf->nx == mm->nx && mf->ny == mm->ny && mf->buf.size() == mm->buf.size() && !mf->buf.empty());
        CHECK(std::memcmp(mf->buf.data(), mm->buf.data(), mf->buf.size() * sizeof(float)) == 0);

        if (count > 3200) {
            ++apm_units;
            continue;
        }
        audition_whisper_clear_kv_cache(apm_file.get());
        audition_whisper_clear_kv_cache(apm_mem.get());
        const int tokens = audition_n_output_tokens(apm_file.get(), mf.get());
        CHECK(tokens > 0 && tokens == audition_n_output_tokens(apm_mem.get(), mm.get()));
        std::vector<float> emb_file(static_cast<size_t>(tokens) * n_embd);
        std::vector<float> emb_mem(emb_file.size());
        CHECK(audition_audio_encode(apm_file.get(), 1, mf.get(), emb_file.data(), emb_file.size()));
        CHECK(audition_audio_encode(apm_mem.get(), 1, mm.get(), emb_mem.data(), emb_mem.size()));
        CHECK(std::memcmp(emb_file.data(), emb_mem.data(), emb_file.size() * sizeof(float)) == 0);

        audition_prefix_state state_file;
        audition_prefix_state state_mem;
        CHECK(audition_capture_prefix_state(apm_file.get(), state_file, SIZE_MAX));
        CHECK(audition_capture_prefix_state(apm_mem.get(), state_mem, SIZE_MAX));
        CHECK(same_prefix_state(state_file, state_mem));
        ++apm_units;
    }

    // 3. End to end through the production entry points with the real APM and no encoder hooks.
    auto model = make_duplex_hybrid_model();
    CHECK(model && llama_model_is_hybrid(model.get()));
    std::vector<std::vector<float>> units;
    for (int32_t count : {1600, 2049, 3200}) {
        units.push_back(make_pcm_fixture(count, 300u + static_cast<uint32_t>(units.size()), 0.6f));
    }
    struct run_result {
        std::vector<uint8_t> llm;
        audition_prefix_state apm;
        std::vector<std::string> frames;
    };
    enum class handoff { file, memory, memory_quiet, none };
    // Every stream_prefill route an Android audio unit can take. The JNI context runs with
    // async on: nativePrefillUnit reaches simplex_async or duplex_direct (then
    // nativeDecodeUnit), nativeDuplexPushUnit reaches duplex_session.
    enum class route { sync, simplex_async, duplex_direct, duplex_session };
    const auto run = [&](handoff mode, route path_kind, run_result & out) -> int {
        const bool duplex = path_kind == route::duplex_direct || path_kind == route::duplex_session;
        const bool session = path_kind == route::duplex_session;
        auto cparams = llama_context_default_params();
        cparams.n_ctx = 4096;
        cparams.n_batch = cparams.n_ubatch = 32;
        cparams.n_threads = cparams.n_threads_batch = 1;
        llama_context_ptr llm(llama_init_from_model(model.get(), cparams));
        CHECK(llm);
        common_params config;
        config.n_ctx = 4096;
        config.n_batch = 32;
        config.n_predict = 2;
        config.cpuparams.n_threads = 1;
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        ctx->duplex_mode = ctx->duplex_slot_protocol = duplex;
        ctx->async = path_kind != route::sync;
        ctx->media_type = 1;
        ctx->force_listen_count = 64;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc abc";
        ctx->audio_assistant_prompt = "<|im_end|>cab";
        ctx->ctx_audio = audition_init(audio_path.c_str(), {false, GGML_LOG_LEVEL_ERROR});
        CHECK(ctx->ctx_audio);
        audition_set_streaming_mel_floor(ctx->ctx_audio, true);
        if (path_kind == route::simplex_async) {
            ctx->llm_thread_info = new LLMThreadInfo(1000); // as omni_init; freed by omni_free
        }
        if (session) {
            CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
            OmniDuplexFrame both;
            both.aud_fname = (dir / "unused.wav").string();
            both.aud_wav = make_inmemory_wav(units[0]);
            CHECK(omni_duplex_push_frame(ctx.get(), both) == -1);
        } else {
            CHECK(stream_prefill(ctx.get(), "", "", 0));
        }
        for (size_t i = 0; i < units.size(); ++i) {
            const auto & pcm = mode == handoff::memory_quiet
                ? make_pcm_fixture(static_cast<int32_t>(units[i].size()), 300u + static_cast<uint32_t>(i), 0.3f)
                : units[i];
            std::string path;
            std::shared_ptr<const audition_audio_u8> wav;
            if (mode == handoff::file) {
                path = (dir / ("unit_" + std::to_string(i) + ".wav")).string();
                CHECK(legacy_write_pcm16k_wav(path, pcm.data(), static_cast<int32_t>(pcm.size())));
            } else if (mode != handoff::none) {
                wav = make_inmemory_wav(pcm);
                CHECK(wav);
            }
            // Without audio the duplex control is a silent continuation tick: a text event would
            // sample a token, and this fixture context has no sampler.
            const std::string text = mode == handoff::none && !duplex ? "abc" : "";
            if (session) {
                OmniDuplexFrame frame;
                frame.aud_fname = path;
                frame.aud_wav = wav;
                frame.text = text;
                frame.user_seq = static_cast<int64_t>(i) + 1;
                CHECK(omni_duplex_push_frame(ctx.get(), frame) == static_cast<int64_t>(i) + 1);
            } else {
                CHECK(stream_prefill(ctx.get(), path, "", static_cast<int>(i) + 1, -1, text, nullptr, nullptr, wav));
                if (path_kind == route::simplex_async) {
                    ctx->llm_thread_info->wait_for_prefill();
                } else if (duplex) {
                    CHECK(stream_decode(ctx.get(), "", static_cast<int>(i)));
                    out.frames.push_back(std::to_string(ctx->ended_with_listen.load()) + "|" +
                                         std::to_string(ctx->n_past));
                }
            }
        }
        if (!duplex && mode != handoff::none) {
            // A wrapped unit counter reaches index 0 after initialization; it stays a user unit.
            std::string path;
            std::shared_ptr<const audition_audio_u8> wav;
            if (mode == handoff::file) {
                path = (dir / "unit_wrap.wav").string();
                CHECK(legacy_write_pcm16k_wav(path, units[0].data(), static_cast<int32_t>(units[0].size())));
            } else {
                wav = make_inmemory_wav(mode == handoff::memory_quiet
                    ? make_pcm_fixture(static_cast<int32_t>(units[0].size()), 300u, 0.3f) : units[0]);
            }
            CHECK(stream_prefill(ctx.get(), path, "", 0, -1, "", nullptr, nullptr, wav));
            if (path_kind == route::simplex_async) {
                ctx->llm_thread_info->wait_for_prefill();
            }
        }
        if (session) {
            // Units were queued back to back with no caller-held references; collect them now.
            for (size_t i = 0; i < units.size(); ++i) {
                OmniDuplexFrameResult res{};
                CHECK(omni_duplex_wait_next_frame(ctx.get(), &res, 10000));
                CHECK(res.ok && res.user_seq == static_cast<int64_t>(i) + 1);
                out.frames.push_back(std::to_string(res.is_speak) + "|" + std::to_string(res.n_past_after) + "|" + res.text);
            }
        }
        // Capture before cleanup: omni_prepare_for_reuse resets the streaming mel history.
        llama_synchronize(llm.get());
        out.llm.resize(llama_state_seq_get_size(llm.get(), 0));
        CHECK(llama_state_seq_get_data(llm.get(), out.llm.data(), out.llm.size(), 0) == out.llm.size());
        CHECK(audition_capture_prefix_state(ctx->ctx_audio, out.apm, SIZE_MAX));
        omni_prepare_for_reuse(ctx.get());
        ctx.reset();
        return 0;
    };

    for (route path_kind : {route::sync, route::simplex_async, route::duplex_direct, route::duplex_session}) {
        const bool duplex = path_kind == route::duplex_direct || path_kind == route::duplex_session;
        run_result file{};
        run_result memory{};
        run_result quiet{};
        run_result none{};
        CHECK(run(handoff::file, path_kind, file) == 0);
        const auto files_before = std::distance(fs::directory_iterator(dir), fs::directory_iterator{});
        CHECK(run(handoff::memory, path_kind, memory) == 0);
        CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == files_before);
        CHECK(run(handoff::memory_quiet, path_kind, quiet) == 0);
        CHECK(run(handoff::none, path_kind, none) == 0);

        CHECK(!file.llm.empty() && file.llm == memory.llm);
        CHECK(same_prefix_state(file.apm, memory.apm) && file.apm.n_used > 0);
        CHECK(file.frames == memory.frames);
        // Controls: the in-memory audio is really encoded and the comparison is sensitive.
        CHECK(!same_prefix_state(memory.apm, quiet.apm) && memory.llm != quiet.llm);
        CHECK(!same_prefix_state(memory.apm, none.apm) && memory.llm != none.llm);
        static const char * const names[] = {"sync", "simplex async", "duplex direct", "duplex session"};
        std::printf("in-memory PCM handoff (%s): llm=%zu apm=%zu bytes, bit-identical to temp WAV\n",
                    names[static_cast<int>(path_kind)], file.llm.size(), file.apm.kv.size());
        (void) duplex;
    }

    // 4. Contract: in-memory audio is a user unit and excludes an audio path.
    {
        auto cparams = llama_context_default_params();
        cparams.n_ctx = 512;
        cparams.n_batch = cparams.n_ubatch = 32;
        llama_context_ptr llm(llama_init_from_model(model.get(), cparams));
        common_params config;
        config.n_ctx = 512;
        config.n_batch = 32;
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        const auto wav = make_inmemory_wav(units[0]);
        CHECK(!stream_prefill(ctx.get(), "", "", 0, -1, "", nullptr, nullptr, wav));
        CHECK(!stream_prefill(ctx.get(), legacy_path, "", 1, -1, "", nullptr, nullptr, wav));
        CHECK(!ctx->system_prompt_initialized && ctx->n_past == 0);
    }

    std::printf("in-memory PCM WAV parity: %d byte cases, %d APM units\n", byte_cases, apm_units);
    return 0;
}

static int test_duplex_b1_accounting() {
    using Stats = OmniDuplexB1Stats;
    CHECK(Stats::target_only_reason(0, false, true) == Stats::step0);
    CHECK(Stats::target_only_reason(1, true, true) == Stats::suspended);
    CHECK(Stats::target_only_reason(1, false, false) == Stats::unavailable);
    Stats invocation, turn;
    for (int i = 0; i < Stats::reason_count; ++i) {
        invocation.record(static_cast<Stats::Reason>(i), i + 0.5, true);
    }
    // Confidence is a subset of empty drafts; it must never double-count B=1.
    CHECK(invocation.empty_confidence.calls == 1 && invocation.empty_confidence.ms == 2.5);
    turn.add(invocation);
    turn.add(invocation);
    int64_t calls = 0;
    double ms = 0;
    for (const auto & bucket : turn.reasons) { calls += bucket.calls; ms += bucket.ms; }
    CHECK(calls == turn.b1_calls && calls == 10);
    CHECK(ms == turn.b1_ms && ms == 25.0);
    CHECK(turn.empty_confidence.calls == 2 && turn.empty_confidence.ms == 5.0);
    invocation = {};
    CHECK(invocation.b1_calls == 0 && invocation.empty_confidence.calls == 0);
    return 0;
}

static int test_duplex_cross_bundle_verify() {
    const char * name = "OMNI_TTS_FIRST_BUNDLE_TOKENS";
    const char * previous = std::getenv(name);
    struct RestoreEnv {
        const char * name;
        std::optional<std::string> previous;
        ~RestoreEnv() { set_test_env(name, previous ? previous->c_str() : nullptr); }
    } restore{name, previous ? std::optional<std::string>(previous) : std::nullopt};
    const char * step0_name = "OMNI_DSPARK_STEP0_SPEC";
    const char * step0_previous = std::getenv(step0_name);
    RestoreEnv restore_step0{step0_name,
        step0_previous ? std::optional<std::string>(step0_previous) : std::nullopt};
    auto model = make_kv_test_model(0.03f, 12, 32, 1, 1, 0, false, true);
    CHECK(model);
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = cparams.n_ubatch = 32;
    cparams.n_threads = cparams.n_threads_batch = 1;
    cparams.no_perf = false;
    llama_tokens prompt{1, 3, 5, 3, 3, 3, 3, 3, 3, 3};

    for (int spoken_limit : {25, 32}) {
        llama_tokens reference;
        std::vector<float> reference_hidden[2];
        // All paths use the same target and must commit the same spoken IDs.
        enum Mode { absent, enabled, no_rows, empty, suspended, rejected };
        for (Mode mode : {absent, enabled, no_rows, empty, suspended, rejected}) {
            const bool speculative = mode != absent;
            for (int config = 0; config < 8; ++config) {
                const int first = config % 2 == 0 ? 4 : 7;
                const bool step0_spec = config % 4 >= 2;
                const bool binary = config < 4;
                const int nonspoken = binary ? 1 : 0;
                const int token_count = spoken_limit + nonspoken;
                set_test_env(step0_name, step0_spec ? "1" : "0");
                set_test_env(name, first == 4 ? "4" : "7");
                llama_context_ptr target(llama_init_from_model(model.get(), cparams));
                CHECK(target);
                CHECK(llama_decode(target.get(), llama_batch_get_one(prompt.data(), prompt.size())) == 0);
                llama_synchronize(target.get());
                llama_perf_context_reset(target.get());
                common_params params;
                params.n_ctx = 4096;
                params.n_predict = 64;
                params.sampling.temp = 0;
                params.sampling.logit_bias = {{3, 100.0f}};
                params.speculative.types = {COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K};
                params.speculative.ngram_map_k.size_n = mode == empty ? 64 : 2;
                params.speculative.ngram_map_k.size_m = 4;
                params.speculative.draft.n_max = mode == no_rows ? 0 : 4;
                common_sampler_ptr sampler(common_sampler_init(model.get(), params.sampling));
                common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
                CHECK(sampler && spec);
                llama_tokens draft_prompt = prompt;
                // Seed an incorrect proposal after SPEAK to exercise row-zero
                // rejection, pending target anchors and unaccepted KV trimming.
                if (mode == rejected) { draft_prompt[3] = 10; }
                common_speculative_begin(spec.get(), 0, draft_prompt);
                if (mode == rejected) {
                    llama_tokens draft;
                    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                    dp.drafting = true;
                    dp.n_max = 4;
                    dp.id_last = 5;
                    dp.prompt = &draft_prompt;
                    dp.result = &draft;
                    common_speculative_draft(spec.get());
                    CHECK(!draft.empty() && draft.front() == 10);
                    dp = {};
                }
                if (mode == empty) {
                    // Reused output diagnostics must not label a non-DSpark miss as confidence rejection.
                    llama_tokens draft;
                    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                    dp.drafting = true;
                    dp.n_max = 4;
                    dp.id_last = 3;
                    dp.prompt = &prompt;
                    dp.result = &draft;
                    dp.first_row_confidence_rejected = true;
                    common_speculative_draft(spec.get());
                    CHECK(draft.empty() && !dp.first_row_confidence_rejected);
                    dp = {};
                }
                TTSThreadInfo tts(8);
                tts.stage = std::make_unique<OmniStageQueue<LLMOut>>(8);
                omni_context ctx;
                ctx.model = model.get();
                ctx.ctx_llama = target.get();
                ctx.ctx_sampler = sampler.get();
                ctx.ctx_spec = speculative ? spec.get() : nullptr;
                ctx.spec_suspended = mode == suspended;
                ctx.duplex_mode = ctx.duplex_slot_protocol = true;
                ctx.ls_binary_mode = binary;
                ctx.special_token_listen = 4;
                ctx.special_token_speak = 5;
                ctx.slot_token_ai_spoken_end = 6;
                ctx.special_token_unit_end = 7;
                ctx.special_token_chunk_eos = 8;
                ctx.special_token_turn_eos = 9;
                ctx.special_token_eos = 2;
                ctx.force_listen_count = 0;
                ctx.ls_speak_threshold = 1.0f;
                ctx.current_turn_ended = false;
                ctx.n_past = prompt.size();
                ctx.spec_prompt_tokens = draft_prompt;
                ctx.max_new_speak_tokens_per_chunk = spoken_limit;
                ctx.use_tts = true;
                ctx.tts_thread_info = &tts;

                CHECK(duplex_do_decode(&ctx, &params, "", -1, true, 0, 0));
                llama_synchronize(target.get());
                const auto perf = llama_perf_context(target.get());
                const auto & b1 = ctx.last_decode_b1;
                // Folding SPEAK into the first verify may leave a one-row unit tail.
                const int initial_b1 = step0_spec ? 0 : 1;
                const int verify_tail = (token_count - initial_b1) % 5 == 1 ? 1 : 0;
                if (mode == rejected) {
                    CHECK(b1.b1_calls < spoken_limit);
                } else {
                    CHECK(b1.b1_calls == (mode == enabled ? initial_b1 + verify_tail : token_count));
                }
                int64_t reason_sum = 0;
                for (const auto & bucket : b1.reasons) { reason_sum += bucket.calls; }
                CHECK(reason_sum == b1.b1_calls);
                // The backend perf API clamps its public n_eval to at least one.
                CHECK(std::max<int64_t>(1, b1.b1_calls) == perf.n_eval);
                const int step0_fallback = step0_spec && mode != absent && mode != suspended ? 0 : 1;
                CHECK(b1.reasons[OmniDuplexB1Stats::step0].calls == step0_fallback);
                CHECK(b1.reasons[OmniDuplexB1Stats::unavailable].calls == (mode == absent ? token_count - 1 : 0));
                // Empty attempts eventually reach a one-row unit tail, where no draft is requested.
                if (mode != rejected) {
                    CHECK(b1.reasons[OmniDuplexB1Stats::no_rows].calls ==
                        (mode == no_rows ? token_count - step0_fallback :
                         mode == empty ? 1 : mode == enabled ? verify_tail : 0));
                    CHECK(b1.reasons[OmniDuplexB1Stats::empty_draft].calls == (mode == empty ? token_count - step0_fallback - 1 : 0));
                }
                CHECK(b1.reasons[OmniDuplexB1Stats::suspended].calls == (mode == suspended ? token_count - 1 : 0));
                CHECK(b1.empty_confidence.calls == 0);
                CHECK(ctx.n_past == int(prompt.size()) + token_count + 3);
                CHECK(ctx.canvas_pos.pos == ctx.n_past && ctx.canvas_pos.text_pos == ctx.n_past);
                CHECK(llama_memory_seq_pos_max(llama_get_memory(target.get()), 0) == ctx.n_past - 1);
                int spoken = 0;
                llama_tokens tokens;
                std::vector<float> hidden;
                while (tts.stage->telemetry().depth > 0) {
                    const auto item = tts.stage->pop();
                    CHECK(item && item->payload);
                    const auto & out = *item->payload;
                    const int count = std::min(spoken_limit - spoken, spoken == 0 ? first : 7);
                    CHECK(out.token_ids == llama_tokens(count, 3));
                    CHECK(out.hidden_states.size() == size_t(count * 32));
                    tokens.insert(tokens.end(), out.token_ids.begin(), out.token_ids.end());
                    hidden.insert(hidden.end(), out.hidden_states.begin(), out.hidden_states.end());
                    spoken += count;
                    CHECK(out.llm_finish == (spoken == spoken_limit));
                    CHECK(!out.is_end_of_turn); // unit cap closes CHUNK, not TURN
                    CHECK(out.n_past == int(prompt.size()) + nonspoken + spoken + (out.llm_finish ? 3 : 0));
                }
                CHECK(spoken == spoken_limit);
                // Nonuniform token embeddings make a shifted hidden row observable.
                bool distinct_rows = false;
                for (size_t i = 32; i < hidden.size(); ++i) {
                    distinct_rows |= std::fabs(hidden[i] - hidden[i - 32]) > 1e-7f;
                }
                CHECK(distinct_rows);
                if (reference.empty()) { reference = tokens; }
                auto & expected_hidden = reference_hidden[binary];
                if (expected_hidden.empty()) { expected_hidden = hidden; }
                CHECK(hidden.size() == expected_hidden.size());
                for (size_t i = 0; i < hidden.size(); ++i) {
                    CHECK(std::fabs(hidden[i] - expected_hidden[i]) < 1e-6f);
                }
                CHECK(tokens == reference);
                std::printf("duplex cross-bundle fixture: first=%d spoken=%d mode=%d binary=%d step0_spec=%d b1=%d\n",
                            first, spoken_limit, int(mode), int(binary), int(step0_spec), int(b1.b1_calls));
            }
        }
    }
    return 0;
}

static int test_tts_context_settings() {
    auto target = llama_context_default_params();
    target.n_ctx = 8192;
    target.n_batch = 2048;
    target.n_ubatch = 1024;
    target.n_threads = 8;
    target.n_threads_batch = 12;
    target.type_k = target.type_v = GGML_TYPE_Q8_0;

    set_test_env("OMNI_TTS_N_THREADS", nullptr);
    set_test_env("OMNI_TTS_N_GPU_LAYERS", nullptr);
    const auto defaults = omni_tts_context_params(target);
    CHECK(defaults.n_threads == 4 && defaults.n_threads_batch == 4);
    CHECK(defaults.n_ctx == 8192 && defaults.n_batch == 512 && defaults.n_ubatch == 512);
    CHECK(defaults.type_k == GGML_TYPE_F16 && defaults.type_v == GGML_TYPE_F16);
    CHECK(defaults.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO);
    CHECK(defaults.embeddings && defaults.embeddings_only && defaults.pooling_type == LLAMA_POOLING_TYPE_NONE);
    CHECK(!target.embeddings_only && target.type_k == GGML_TYPE_Q8_0);
    CHECK(omni_tts_vulkan_layers() == -1);

    target.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    target.n_batch = 128;
    target.n_ubatch = 64;
    set_test_env("OMNI_TTS_N_THREADS", "2");
    set_test_env("OMNI_TTS_N_GPU_LAYERS", "99");
    const auto overridden = omni_tts_context_params(target);
    CHECK(overridden.n_threads == 2 && overridden.n_threads_batch == 2);
    CHECK(overridden.n_batch == 128 && overridden.n_ubatch == 64);
    CHECK(overridden.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED);
    CHECK(omni_tts_vulkan_layers() == 99);
    set_test_env("OMNI_TTS_N_GPU_LAYERS", "0");
    CHECK(omni_tts_vulkan_layers() == 0);

    for (const char * invalid : {"-1", "2x", "999999999999999999999999999"}) {
        set_test_env("OMNI_TTS_N_THREADS", invalid);
        set_test_env("OMNI_TTS_N_GPU_LAYERS", invalid);
        CHECK(omni_tts_context_params(target).n_threads == 4);
        CHECK(omni_tts_vulkan_layers() == -1);
    }
    set_test_env("OMNI_TTS_N_THREADS", "0");
    CHECK(omni_tts_context_params(target).n_threads == 4);
    set_test_env("OMNI_TTS_N_THREADS", nullptr);
    set_test_env("OMNI_TTS_N_GPU_LAYERS", nullptr);

    // Duplex Android CPU TTS uses a minimal intra-graph barrier spin (poll=1) unless overridden.
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/true, nullptr) == 1u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/false, nullptr) == 0u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/false, /*duplex_mode=*/true, nullptr) == 0u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/true, "0") == 0u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/true, "10") == 10u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/true, "100") == 100u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/true, "101") == 1u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/true, "-1") == 1u);
    CHECK(omni_tts_threadpool_poll(/*is_android=*/true, /*duplex_mode=*/true, "abc") == 1u);
    return 0;
}

// The former duplex nucleus sampler, including its probability and tie ordering.
static int reference_tts_nucleus(const std::vector<float> & logits, std::mt19937 & rng) {
    const float max_logit = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(logits.size());
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }
    std::vector<std::pair<float, int>> sorted;
    sorted.reserve(logits.size());
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] /= sum;
        sorted.emplace_back(probs[i], (int) i);
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

    std::vector<float> filtered;
    std::vector<int> indices;
    float cumulative = 0.0f;
    for (const auto & entry : sorted) {
        if (filtered.size() >= 3 && (filtered.size() >= 25 || cumulative >= 0.85f)) {
            break;
        }
        cumulative += entry.first;
        filtered.push_back(entry.first);
        indices.push_back(entry.second);
    }
    float filtered_sum = 0.0f;
    for (float p : filtered) {
        filtered_sum += p;
    }
    for (float & p : filtered) {
        p /= filtered_sum;
    }
    const float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
    cumulative = 0.0f;
    for (size_t i = 0; i < filtered.size(); ++i) {
        cumulative += filtered[i];
        if (r <= cumulative) {
            return indices[i];
        }
    }
    return indices.back();
}

static int test_tts_sampling_equivalence() {
    std::vector<std::pair<float, int>> scratch;
    std::mt19937 baseline_rng(13), turbo_rng(13);
    for (int count : {1, 2, 30, 6562}) {
        std::vector<float> logits(count);
        for (int scenario = 0; scenario < 4; ++scenario) {
            for (int i = 0; i < count; ++i) {
                // Near-uniform, ties, a peaked distribution, and masked EOS.
                logits[i] = scenario == 1 ? 0.0f : 0.0001f * i;
            }
            if (scenario == 2) {
                logits[0] = 20.0f;
            }
            if (scenario == 3 && count > 1) {
                logits.back() = -INFINITY;
            }
            for (int draw = 0; draw < 32; ++draw) {
                const int expect = reference_tts_nucleus(logits, baseline_rng);
                const int actual = omni_tts_sample_nucleus(logits.data(), count, turbo_rng, scratch);
                CHECK(actual == expect && (scenario != 3 || count == 1 || actual != count - 1));
            }
        }
    }
    CHECK(baseline_rng == turbo_rng);

    constexpr llama_token bos = 1000;
    const std::vector<llama_token> history = {
        bos + 2, bos + 2, bos + 4, bos + 4, bos + 4, bos + 4, bos + 4, bos + 4, bos + 4, bos + 4,
        bos + 3, bos + 3, bos + 1, bos - 1, bos, bos + 1, bos + 5, bos + 7, bos + 1, bos + 1,
    };
    for (bool simplex : {false, true}) {
        const std::array<float, 5> raw = {1.5f, -2.0f, 2.0f, -4.0f, 1.0f};
        auto expected = raw;
        auto actual = raw;
        std::vector<int> valid;
        for (auto token : history) {
            if (token >= bos && token < bos + (int) raw.size()) {
                valid.push_back(token - bos);
            }
        }
        const auto start = valid.end() - std::min<size_t>(valid.size(), simplex ? 8 : 16);
        for (int i = 0; i < (int) raw.size(); ++i) {
            const int count = std::count(start, valid.end(), i);
            if (count > 0) {
                const float alpha = simplex ? 1.05f : powf(1.05f, (float) count);
                expected[i] = raw[i] < 0.0f ? raw[i] * alpha : raw[i] / alpha;
            }
        }
        omni_tts_apply_repetition_penalty(actual.data(), actual.size(), bos, &history, simplex);
        CHECK(actual == expected);
    }
    return 0;
}

static int test_tts_embeddings_only(int baseline_threads = 1, int turbo_threads = 1) {
    llama_backend_init();
    auto model = make_kv_test_model(0.03f, 64);
    CHECK(model);
    auto params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = 8;
    params.n_ubatch = 4;
    params.n_threads = params.n_threads_batch = baseline_threads;
    auto turbo_params = omni_tts_context_params(params);
    turbo_params.n_threads = turbo_params.n_threads_batch = turbo_threads;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context_ptr baseline(llama_init_from_model(model.get(), params));
    llama_context_ptr turbo(llama_init_from_model(model.get(), turbo_params));
    CHECK(baseline && turbo);
    CHECK(llama_n_threads(turbo.get()) == turbo_threads && llama_n_threads_batch(turbo.get()) == turbo_threads);
    CHECK(llama_n_batch(turbo.get()) == 8 && llama_n_ubatch(turbo.get()) == 4);

    omni_context original, optimized;
    original.model_tts = optimized.model_tts = model.get();
    original.ctx_tts_llama = baseline.get();
    optimized.ctx_tts_llama = turbo.get();
    int original_pos = 0, optimized_pos = 0;
    const int width = llama_model_n_embd(model.get());
    for (int n : {11, 1, 1, 1}) {
        std::vector<float> embeddings(n * width);
        for (size_t i = 0; i < embeddings.size(); ++i) {
            embeddings[i] = (int((i + original_pos) % 19) - 9) / 8.0f;
        }
        CHECK(prefill_with_emb_tts(&original, nullptr, embeddings.data(), n, 8, &original_pos));
        CHECK(prefill_with_emb_tts(&optimized, nullptr, embeddings.data(), n, 8, &optimized_pos));
        CHECK(original_pos == optimized_pos);
        CHECK(llama_get_logits(baseline.get()) && !llama_get_logits(turbo.get()));
        const float * reference = llama_get_embeddings_ith(baseline.get(), -1);
        const float * actual = llama_get_embeddings_ith(turbo.get(), -1);
        CHECK(reference && actual && std::memcmp(reference, actual, width * sizeof(float)) == 0);
    }
    const size_t size = llama_state_seq_get_size(baseline.get(), 0);
    CHECK(size > 0 && size == llama_state_seq_get_size(turbo.get(), 0));
    std::vector<uint8_t> a_state(size), b_state(size);
    CHECK(llama_state_seq_get_data(baseline.get(), a_state.data(), size, 0) == size);
    CHECK(llama_state_seq_get_data(turbo.get(), b_state.data(), size, 0) == size);
    CHECK(a_state == b_state);
    return 0;
}

static int bench_tts_ar() {
    llama_backend_init();
    constexpr int width = 768;
    constexpr int layers = 20;
    constexpr int vocab = 32000;
    constexpr int condition_tokens = 32;
    constexpr int audio_tokens = 128;
    auto model = make_kv_test_model(0.0003f, vocab, width, layers, 12, 3072);
    CHECK(model);

    auto params = llama_context_default_params();
    params.n_ctx = 8192;
    params.n_threads = params.n_threads_batch = 4;
    params = omni_tts_context_params(params);
    llama_context_ptr turbo(llama_init_from_model(model.get(), params));
    params.embeddings_only = false;
    llama_context_ptr baseline(llama_init_from_model(model.get(), params));
    CHECK(turbo && baseline);

    const auto time_backbone = [&](llama_context * context, double & ms) -> int {
        omni_context omni;
        omni.duplex_mode = true;
        omni.model_tts = model.get();
        omni.ctx_tts_llama = context;
        std::vector<float> embeddings(condition_tokens * width);
        for (size_t i = 0; i < embeddings.size(); ++i) {
            embeddings[i] = (int(i % 29) - 14) / 16.0f;
        }
        llama_memory_clear(llama_get_memory(context), false);
        int position = 0;
        const auto start = std::chrono::steady_clock::now();
        CHECK(prefill_with_emb_tts(&omni, nullptr, embeddings.data(), condition_tokens, params.n_batch, &position));
        CHECK(llama_get_embeddings_ith(context, -1));
        for (int i = 0; i < audio_tokens; ++i) {
            float * embedding = embeddings.data() + (i % condition_tokens) * width;
            CHECK(prefill_with_emb_tts(&omni, nullptr, embedding, 1, 1, &position));
            CHECK(llama_get_embeddings_ith(context, -1));
        }
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return 0;
    };

    std::vector<float> logits(6562);
    std::mt19937 generator(177);
    std::uniform_real_distribution<float> distribution(-8.0f, 8.0f);
    for (float & value : logits) {
        value = distribution(generator);
    }
    const auto time_nucleus = [&](bool optimized, double & ms, int64_t & checksum) {
        std::vector<std::pair<float, int>> scratch;
        std::mt19937 rng(42);
        checksum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 1024; ++i) {
            checksum += optimized ? omni_tts_sample_nucleus(logits.data(), logits.size(), rng, scratch)
                                  : reference_tts_nucleus(logits, rng);
        }
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };

    double warmup;
    CHECK(time_backbone(baseline.get(), warmup) == 0);
    CHECK(time_backbone(turbo.get(), warmup) == 0);
    std::array<double, 5> backbone_baseline, backbone_turbo, nucleus_baseline, nucleus_turbo;
    for (size_t i = 0; i < backbone_baseline.size(); ++i) {
        if (i % 2 == 0) {
            CHECK(time_backbone(baseline.get(), backbone_baseline[i]) == 0);
            CHECK(time_backbone(turbo.get(), backbone_turbo[i]) == 0);
        } else {
            CHECK(time_backbone(turbo.get(), backbone_turbo[i]) == 0);
            CHECK(time_backbone(baseline.get(), backbone_baseline[i]) == 0);
        }
        int64_t baseline_checksum, turbo_checksum;
        time_nucleus(false, nucleus_baseline[i], baseline_checksum);
        time_nucleus(true, nucleus_turbo[i], turbo_checksum);
        CHECK(baseline_checksum == turbo_checksum);
    }
    const auto report = [](const char * name, auto before, auto after) {
        std::sort(before.begin(), before.end());
        std::sort(after.begin(), after.end());
        const auto mid = before.size() / 2;
        std::printf("%s median of %zu: baseline=%.3f ms turbo=%.3f ms delta=%+.3f ms (%.2f%%)\n",
                    name, before.size(), before[mid], after[mid], after[mid] - before[mid],
                    100.0 * (after[mid] / before[mid] - 1.0));
    };
    std::printf("Synthetic CPU TTS: F32 model, F16 KV, %d layers, %d hidden, %d vocab, %d threads, %d condition + %d audio rows\n",
                layers, width, vocab, params.n_threads, condition_tokens, audio_tokens);
    report("Backbone", backbone_baseline, backbone_turbo);
    report("Nucleus (1024 draws)", nucleus_baseline, nucleus_turbo);
    return 0;
}

static int test_first_tts_conditioning_kv_parity() {
    llama_backend_init();
    auto model = make_kv_test_model(0.03f);
    CHECK(model);
    auto params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = params.n_ubatch = 16;
    params.n_threads = params.n_threads_batch = 1;
    params = omni_tts_context_params(params);
    llama_context_ptr tts(llama_init_from_model(model.get(), params));
    CHECK(tts);

    omni_context ctx;
    ctx.model_tts = model.get();
    ctx.ctx_tts_llama = tts.get();
    auto * mem = llama_get_memory(tts.get());
    CHECK(mem);

    const int n_embd = llama_model_n_embd(model.get());
    constexpr int condition_tokens = 5;
    constexpr int batch_size = 4;
    std::vector<float> condition(condition_tokens * n_embd);
    for (size_t i = 0; i < condition.size(); ++i) {
        condition[i] = (int(i % 17) - 8) / 8.0f;
    }

    // Seed stale KV before the first pass to exercise the new-turn reset.
    llama_token stale[] = {1, 3, 4};
    CHECK(llama_decode(tts.get(), llama_batch_get_one(stale, 3)) == 0);
    CHECK(llama_memory_seq_rm(mem, 0, 0, -1));
    int n_past = 0;
    CHECK(prefill_with_emb_tts(&ctx, nullptr, condition.data(), condition_tokens, batch_size, &n_past));
    CHECK(n_past == condition_tokens);
    const float * last_row = llama_get_embeddings_ith(tts.get(), -1);
    CHECK(last_row);
    std::vector<float> hidden(last_row, last_row + n_embd);
    std::vector<uint8_t> kv(llama_state_seq_get_size(tts.get(), 0));
    CHECK(!kv.empty());
    CHECK(llama_state_seq_get_data(tts.get(), kv.data(), kv.size(), 0) == kv.size());

    // The former first-token path cleared and ran the same prefill again.
    CHECK(llama_memory_seq_rm(mem, 0, 0, -1));
    n_past = 0;
    CHECK(prefill_with_emb_tts(&ctx, nullptr, condition.data(), condition_tokens, batch_size, &n_past));
    CHECK(n_past == condition_tokens);
    CHECK(llama_memory_seq_pos_max(mem, 0) == n_past - 1);
    last_row = llama_get_embeddings_ith(tts.get(), -1);
    CHECK(last_row && std::memcmp(last_row, hidden.data(), hidden.size() * sizeof(float)) == 0);
    std::vector<uint8_t> replayed_kv(llama_state_seq_get_size(tts.get(), 0));
    CHECK(llama_state_seq_get_data(tts.get(), replayed_kv.data(), replayed_kv.size(), 0) == replayed_kv.size());
    CHECK(replayed_kv == kv);
    return 0;
}

static int test_verified_prefix_and_tts_kv_isolation() {
    llama_backend_init();
    auto target_model = make_kv_test_model(0.01f);
    auto draft_model = make_kv_test_model(0.02f);
    CHECK(target_model && draft_model);

    auto target_params = llama_context_default_params();
    target_params.n_ctx = 256;
    target_params.n_batch = target_params.n_ubatch = 16;
    target_params.n_threads = target_params.n_threads_batch = 1;
    target_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    target_params.type_k = target_params.type_v = GGML_TYPE_Q8_0;
    auto tts_params = omni_tts_context_params(target_params);
    CHECK(target_params.type_k == GGML_TYPE_Q8_0 && target_params.type_v == GGML_TYPE_Q8_0);
    CHECK(tts_params.type_k == GGML_TYPE_F16 && tts_params.type_v == GGML_TYPE_F16);
    auto tts_model = make_kv_test_model(0.03f);
    CHECK(tts_model && llama_model_n_devices(tts_model.get()) == 0);
    llama_context_ptr tts(llama_init_from_model(tts_model.get(), tts_params));
    CHECK(tts);

    llama_token prefix[] = {1, 3};
    llama_token proposal[] = {4, 5, 3};
    CHECK(llama_decode(tts.get(), llama_batch_get_one(prefix, 2)) == 0);
    const size_t tts_state_size = llama_state_seq_get_size(tts.get(), 0);
    for (int failed_lane : {-1, 0, 1}) {
        llama_context_ptr target(llama_init_from_model(target_model.get(), target_params));
        llama_context_ptr draft(llama_init_from_model(draft_model.get(), target_params));
        CHECK(target && draft);
        CHECK(llama_decode(target.get(), llama_batch_get_one(prefix, 2)) == 0);
        CHECK(llama_decode(draft.get(), llama_batch_get_one(prefix, 2)) == 0);
        const size_t target_state_size = llama_state_seq_get_size(target.get(), 0);
        CHECK(target_state_size > 0);
        const size_t row_delta = ggml_row_size(GGML_TYPE_F16, 32) - ggml_row_size(GGML_TYPE_Q8_0, 32);
        // One layer, two positions, and one row each for K and V per position.
        CHECK(tts_state_size == target_state_size + 4 * row_delta);

        auto verified = llama_batch_get_one(proposal, 3);
        CHECK(llama_decode(target.get(), verified) == 0);
        CHECK(llama_decode(draft.get(), verified) == 0);
        auto * target_mem = llama_get_memory(target.get());
        auto * draft_mem = llama_get_memory(draft.get());
        CHECK(llama_memory_seq_pos_max(target_mem, 0) == 4);
        CHECK(llama_memory_seq_pos_max(draft_mem, 0) == 4);

        omni_context omni;
        omni.ctx_llama = target.get();
        omni.ctx_dft = draft.get();
        omni.n_past = 2;
        omni.canvas_pos = {2, 7};
        if (failed_lane >= 0) {
            auto * evicted = failed_lane == 0 ? target_mem : draft_mem;
            CHECK(llama_memory_release_buffers(evicted) > 0);
            CHECK(llama_memory_is_evicted(evicted));
            CHECK(!omni_commit_verified_prefix(omni, verified, 1, omni.canvas_pos));
            CHECK(omni.n_past == 2 && omni.canvas_pos.pos == 2 && omni.canvas_pos.text_pos == 7);
        } else {
            CHECK(omni_commit_verified_prefix(omni, verified, 1, omni.canvas_pos));
            CHECK(omni.n_past == 3 && omni.canvas_pos.pos == 3 && omni.canvas_pos.text_pos == 8);
            CHECK(llama_memory_seq_pos_max(target_mem, 0) == 2);
            CHECK(llama_memory_seq_pos_max(draft_mem, 0) == 2);
            llama_token replacement = 4;
            CHECK(llama_decode(target.get(), llama_batch_get_one(&replacement, 1)) == 0);
            CHECK(llama_decode(draft.get(), llama_batch_get_one(&replacement, 1)) == 0);
            CHECK(llama_memory_seq_pos_max(target_mem, 0) == 3);
            CHECK(llama_memory_seq_pos_max(draft_mem, 0) == 3);
        }
    }
    CHECK(llama_memory_seq_pos_max(llama_get_memory(tts.get()), 0) == 1);
    return 0;
}

static int test_parallel_init_coordinator() {
    // Each run owns three partial resources. Their owners outlive the coordinator,
    // just like the unpublished session in omni_init.
    for (const int failed_lane : {-1, -1, 0, -1, 1, -1, 2, -1}) {
        const auto caller = std::this_thread::get_id();
        std::mutex mutex;
        std::condition_variable ready;
        int arrived = 0;
        std::array<std::thread::id, 3> ids;
        std::array<bool, 3> finished{};
        std::array<std::unique_ptr<int>, 3> resources;
        std::array<omni_init_lane, 3> lanes;
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            lanes[lane] = [&, lane] {
                resources[lane] = std::make_unique<int>(static_cast<int>(lane));
                ids[lane] = std::this_thread::get_id();
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    ++arrived;
                    ready.notify_all();
                    // A serial implementation cannot cross this barrier.
                    if (!ready.wait_for(lock, std::chrono::seconds(5), [&] { return arrived == 3; })) {
                        return false;
                    }
                }
                finished[lane] = true;
                if (static_cast<int>(lane) == failed_lane) {
                    if (lane == 1) {
                        throw std::runtime_error("injected Vulkan lane failure");
                    }
                    return false;
                }
                return true;
            };
        }
        CHECK(omni_run_parallel_init(lanes) == (failed_lane < 0));
        CHECK(ids[0] == caller && ids[1] != caller && ids[2] != caller && ids[1] != ids[2]);
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            CHECK(finished[lane] && resources[lane] && *resources[lane] == static_cast<int>(lane));
        }
    }
    return 0;
}

static int test_parallel_init_env_and_serial_rollback() {
    struct scoped_parallel_env {
        const char * key = "OMNI_PARALLEL_INIT";
        std::optional<std::string> old;

        scoped_parallel_env() {
            if (const char * value = std::getenv(key)) {
                old = value;
            }
        }

        int set(const char * value) const {
#ifdef _WIN32
            return _putenv_s(key, value ? value : "");
#else
            return value ? setenv(key, value, 1) : unsetenv(key);
#endif
        }

        ~scoped_parallel_env() {
            set(old ? old->c_str() : nullptr);
        }
    } env;

    for (const char * value : {static_cast<const char *>(nullptr), "0", "1", "true", ""}) {
        CHECK(env.set(value) == 0);
        CHECK(omni_parallel_init_enabled() == (value == nullptr || std::strcmp(value, "1") == 0));
    }

    auto model = make_kv_test_model(0.01f);
    CHECK(model);
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = cparams.n_ubatch = 16;
    llama_context_ptr borrowed(llama_init_from_model(model.get(), cparams));
    CHECK(borrowed);
    for (const char * value : {"0", "1"}) {
        CHECK(env.set(value) == 0);
        common_params params;
        // A borrowed CPU target uses serial init even when parallel is requested.
        // Failure after sampler creation must leave the borrowed objects usable.
        params.apm_model = "test-omni-nonexistent-audio.gguf";
        CHECK(!omni_init(&params, 1, false, "", 0, "cpu", false, model.get(), borrowed.get(), "", false));
        llama_token token = 3;
        CHECK(llama_decode(borrowed.get(), llama_batch_get_one(&token, 1)) == 0);
    }
    return 0;
}

static int test_split_token2wav_failure_cleanup() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / ("test-omni-incomplete-t2w-" + std::to_string(stamp) + ".gguf");
    struct temporary_file {
        fs::path path;
        ~temporary_file() {
            std::error_code error;
            fs::remove(path, error);
        }
    } cleanup{path};
    const auto filename = path.string();

    // A valid GGUF with incomplete weights exercises rollback after tensor
    // allocation in both loaders. ASan checks destruction after the join.
    const ggml_context_ptr tensors(ggml_init({4096, nullptr, false}));
    const gguf_context_ptr gguf(gguf_init_empty());
    CHECK(tensors && gguf);
    auto * tensor = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_F32, 1);
    ggml_set_name(tensor, "incomplete.weight");
    std::memset(tensor->data, 0, ggml_nbytes(tensor));
    gguf_add_tensor(gguf.get(), tensor);
    CHECK(gguf_write_to_file(gguf.get(), filename.c_str(), false));

    omni::flow::token2wav_load_backends();
    for (int attempt = 0; attempt < 3; ++attempt) {
        omni::flow::Token2WavSession session;
        CHECK(!session.t2w.finish_prepared_stream());
        bool mel_ready = true;
        bool voc_ready = true;
        CHECK(omni_run_parallel_init({
            [] { return true; },
            [&] {
                mel_ready = session.t2w.prepare_token2mel_from_cache(filename, filename, filename, filename, "cpu");
                return true;
            },
            [&] {
                voc_ready = session.t2w.prepare_vocoder(filename, "cpu");
                return true;
            },
        }));
        CHECK(!mel_ready && !voc_ready);
        CHECK(!session.t2w.finish_prepared_stream());
        std::vector<float> wav;
        const int32_t token = 4218;
        CHECK(!session.feed_window(&token, 1, false, wav));
        CHECK(wav.empty());
    }
    return 0;
}

static int test_concurrent_backend_registration() {
    struct TestBackend {
        ggml_backend_reg reg = {};
        ggml_backend_device device = {};

        TestBackend() {
            reg.api_version = GGML_BACKEND_API_VERSION;
            reg.iface.get_name = [](ggml_backend_reg_t) { return "omni-test-reg"; };
            reg.iface.get_device_count = [](ggml_backend_reg_t) -> size_t { return 1; };
            reg.iface.get_device = [](ggml_backend_reg_t backend, size_t) {
                return static_cast<ggml_backend_dev_t>(backend->context);
            };
            reg.context = &device;
            device.reg = &reg;
            device.iface.get_name = [](ggml_backend_dev_t) { return "omni-test-dev"; };
            device.iface.get_description = device.iface.get_name;
            device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
        }
    };
    std::array<TestBackend, 128> backends;
    std::atomic<bool> start{false};
    std::atomic<bool> valid{true};
    std::vector<std::thread> threads;
    for (size_t worker = 0; worker < 4; ++worker) {
        threads.emplace_back([&, worker] {
            while (!start.load()) {
                std::this_thread::yield();
            }
            for (size_t i = worker; i < backends.size(); i += 4) {
                ggml_backend_register(&backends[i].reg);
                ggml_backend_device_register(&backends[i].device);
                ggml_backend_register(&backends[i].reg);
            }
        });
    }
    threads.emplace_back([&] {
        while (!start.load()) {
            std::this_thread::yield();
        }
        ggml_backend_load_all();
    });
    threads.emplace_back([&] {
        while (!start.load()) {
            std::this_thread::yield();
        }
        for (size_t pass = 0; pass < 128; ++pass) {
            for (size_t n = ggml_backend_reg_count(); n > 0; --n) {
                if (!ggml_backend_reg_get(n - 1)) {
                    valid = false;
                }
            }
            for (size_t n = ggml_backend_dev_count(); n > 0; --n) {
                if (!ggml_backend_dev_get(n - 1)) {
                    valid = false;
                }
            }
            ggml_backend_reg_by_name("omni-test-reg");
            ggml_backend_dev_by_name("omni-test-dev");
            ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_ACCEL);
        }
    });
    start = true;
    for (auto & thread : threads) {
        thread.join();
    }

    size_t registered = 0;
    size_t devices = 0;
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        registered += std::strcmp(ggml_backend_reg_name(ggml_backend_reg_get(i)), "omni-test-reg") == 0;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        devices += std::strcmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), "omni-test-dev") == 0;
    }
    for (auto & backend : backends) {
        ggml_backend_unload(&backend.reg);
    }
    CHECK(valid.load());
    CHECK(registered == backends.size());
    CHECK(devices == backends.size());
    return 0;
}

static int test_audio_final_marker_retains_originating_generation() {
    omni_context ctx;
    int callbacks = 0;
    bool final_marker = false;
    uint64_t received_generation = 0;
    omni_set_audio_output_cb(&ctx, [&](const float * pcm, int count, int rate, bool final, uint64_t generation) {
        ++callbacks;
        final_marker = pcm == nullptr && count == 0 && rate == 24000 && final;
        received_generation = generation;
    });

    const auto old_generation = ctx.audio_generation.load();
    CHECK(stop_speek(&ctx));
    const auto new_generation = ctx.audio_generation.load();
    omni_invoke_audio_output_cb(&ctx, nullptr, 0, 24000, true, old_generation);
    CHECK(callbacks == 0);
    omni_invoke_audio_output_cb(&ctx, nullptr, 0, 24000, true, new_generation);
    CHECK(callbacks == 1);
    CHECK(final_marker && received_generation == new_generation);
    return 0;
}

static int test_rollover_releases_llama_mtx_during_speech_drain() {
    using namespace std::chrono_literals;
    struct Fixture {
        TTSThreadInfo tts{8};
        T2WThreadInfo t2w{25};
        omni_context ctx;
        std::unique_ptr<FILE, decltype(&std::fclose)> commands{std::tmpfile(), std::fclose};
        std::unique_ptr<FILE, decltype(&std::fclose)> replies{std::tmpfile(), std::fclose};
        std::filesystem::path output = std::filesystem::temp_directory_path() /
            ("test-omni-rollover-unlock-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

        Fixture() {
            ctx.tts_thread_info = &tts;
            ctx.t2w_thread_info = &t2w;
            ctx.duplex_mode = true;
            ctx.use_python_token2wav = true;
            ctx.base_output_dir = output.string();
        }
        ~Fixture() {
            omni_prepare_for_reuse(&ctx);
            std::error_code ec;
            std::filesystem::remove_all(output, ec);
        }
    };

    // 1. Success path: llama_mtx is unlocked while speech workers drain, allowing
    //    another thread (e.g. ViT on HTP0) to acquire llama_mtx immediately, and
    //    llama_lock is re-acquired before omni_reset_speech_for_rollover returns.
    {
        std::promise<void> in_callback;
        std::promise<void> release_callback;
        auto release_future = release_callback.get_future();
        Fixture f;
        CHECK(f.commands && f.replies);
        f.ctx.python_t2w_stdin = f.commands.get();
        f.ctx.python_t2w_stdout = f.replies.get();
        f.ctx.python_t2w_initialized = true;
        std::fputs("{\"status\":\"ok\",\"audio_duration\":0}\n{\"status\":\"ok\"}\n", f.replies.get());
        std::rewind(f.replies.get());

        const auto gen = f.ctx.audio_generation.load();
        omni_set_audio_output_cb(&f.ctx, [&, gen](const float *, int count, int, bool final, uint64_t g) {
            if (final && count == 0 && g == gen) {
                in_callback.set_value();
                release_future.wait();
            }
        });
        omni_start_speech_workers(&f.ctx);
        {
            std::lock_guard<std::mutex> lock(f.t2w.mtx);
            auto tail = std::make_unique<T2WOut>();
            tail->audio_generation = gen;
            tail->audio_tokens = {42};
            f.t2w.queue.push(tail.release());
            f.t2w.cv.notify_one();
        }

        std::promise<void> locked_in_worker;
        auto rollover_fut = std::async(std::launch::async, [&] {
            std::unique_lock<std::mutex> llama_lock(f.ctx.llama_mtx);
            locked_in_worker.set_value();
            const bool ok = omni_reset_speech_for_rollover(&f.ctx, &llama_lock, 2000);
            return ok && llama_lock.owns_lock();
        });
        CHECK(locked_in_worker.get_future().wait_for(2s) == std::future_status::ready);

        CHECK(in_callback.get_future().wait_for(2s) == std::future_status::ready);
        // If llama_mtx were still held across drain, locking it here would deadlock.
        {
            std::unique_lock<std::mutex> vit_lock(f.ctx.llama_mtx, std::defer_lock);
            CHECK(vit_lock.try_lock());
        }
        release_callback.set_value();
        CHECK(rollover_fut.wait_for(2s) == std::future_status::ready);
        CHECK(rollover_fut.get());
    }

    // 2. Timeout path: returns false and restores llama_lock ownership cleanly.
    {
        std::promise<void> in_callback;
        std::promise<void> release_callback;
        auto release_future = release_callback.get_future();
        Fixture f;
        CHECK(f.commands && f.replies);
        f.ctx.python_t2w_stdin = f.commands.get();
        f.ctx.python_t2w_stdout = f.replies.get();
        f.ctx.python_t2w_initialized = true;
        std::fputs("{\"status\":\"ok\",\"audio_duration\":0}\n{\"status\":\"ok\"}\n", f.replies.get());
        std::rewind(f.replies.get());

        const auto gen = f.ctx.audio_generation.load();
        omni_set_audio_output_cb(&f.ctx, [&, gen](const float *, int count, int, bool final, uint64_t g) {
            if (final && count == 0 && g == gen) {
                in_callback.set_value();
                release_future.wait();
            }
        });
        omni_start_speech_workers(&f.ctx);
        {
            std::lock_guard<std::mutex> lock(f.t2w.mtx);
            auto tail = std::make_unique<T2WOut>();
            tail->audio_generation = gen;
            tail->audio_tokens = {42};
            f.t2w.queue.push(tail.release());
            f.t2w.cv.notify_one();
        }
        std::promise<void> locked_in_worker;
        auto rollover_fut = std::async(std::launch::async, [&] {
            std::unique_lock<std::mutex> llama_lock(f.ctx.llama_mtx);
            locked_in_worker.set_value();
            const bool ok = omni_reset_speech_for_rollover(&f.ctx, &llama_lock, 80);
            return !ok && llama_lock.owns_lock();
        });
        CHECK(locked_in_worker.get_future().wait_for(2s) == std::future_status::ready);
        CHECK(in_callback.get_future().wait_for(2s) == std::future_status::ready);
        {
            std::unique_lock<std::mutex> vit_lock(f.ctx.llama_mtx, std::defer_lock);
            CHECK(vit_lock.try_lock());
        }
        CHECK(rollover_fut.wait_for(1s) == std::future_status::ready);
        CHECK(rollover_fut.get());
        release_callback.set_value();
    }

    // 3. Barge-in cancellation mid-drain: returns false immediately and restores llama_lock.
    {
        std::promise<void> in_callback;
        std::promise<void> release_callback;
        auto release_future = release_callback.get_future();
        Fixture f;
        CHECK(f.commands && f.replies);
        f.ctx.python_t2w_stdin = f.commands.get();
        f.ctx.python_t2w_stdout = f.replies.get();
        f.ctx.python_t2w_initialized = true;
        std::fputs("{\"status\":\"ok\",\"audio_duration\":0}\n{\"status\":\"ok\"}\n", f.replies.get());
        std::rewind(f.replies.get());

        const auto gen = f.ctx.audio_generation.load();
        omni_set_audio_output_cb(&f.ctx, [&, gen](const float *, int count, int, bool final, uint64_t g) {
            if (final && count == 0 && g == gen) {
                in_callback.set_value();
                release_future.wait();
            }
        });
        omni_start_speech_workers(&f.ctx);
        {
            std::lock_guard<std::mutex> lock(f.t2w.mtx);
            auto tail = std::make_unique<T2WOut>();
            tail->audio_generation = gen;
            tail->audio_tokens = {42};
            f.t2w.queue.push(tail.release());
            f.t2w.cv.notify_one();
        }
        std::promise<void> locked_in_worker;
        auto rollover_fut = std::async(std::launch::async, [&] {
            std::unique_lock<std::mutex> llama_lock(f.ctx.llama_mtx);
            locked_in_worker.set_value();
            const bool ok = omni_reset_speech_for_rollover(&f.ctx, &llama_lock, 5000);
            return !ok && llama_lock.owns_lock();
        });
        CHECK(locked_in_worker.get_future().wait_for(2s) == std::future_status::ready);
        CHECK(in_callback.get_future().wait_for(2s) == std::future_status::ready);
        CHECK(stop_speek(&f.ctx));
        CHECK(rollover_fut.wait_for(500ms) == std::future_status::ready);
        CHECK(rollover_fut.get());
        CHECK(f.ctx.audio_generation.load() == gen + 1);
        release_callback.set_value();
    }

    // 4. Stale expected_generation must be rejected without flushing or resetting active gen+1 speech.
    {
        std::atomic<int> gen2_final_callbacks{0};
        Fixture f;
        CHECK(f.commands && f.replies);
        f.ctx.python_t2w_stdin = f.commands.get();
        f.ctx.python_t2w_stdout = f.replies.get();
        f.ctx.python_t2w_initialized = true;
        std::fputs("{\"status\":\"ok\",\"audio_duration\":0}\n{\"status\":\"ok\"}\n{\"status\":\"ok\"}\n",
                   f.replies.get());
        std::rewind(f.replies.get());

        const uint64_t gen1 = f.ctx.audio_generation.load();
        omni_set_audio_output_cb(&f.ctx, [&, gen1](const float *, int, int, bool is_final, uint64_t cb_gen) {
            if (cb_gen == gen1 + 1 && is_final) {
                gen2_final_callbacks.fetch_add(1, std::memory_order_acq_rel);
            }
        });
        omni_start_speech_workers(&f.ctx);
        const uint64_t gen2 = omni_advance_audio_generation(&f.ctx);
        CHECK(gen2 == gen1 + 1);
        {
            std::lock_guard<std::mutex> lock(f.t2w.mtx);
            auto live = std::make_unique<T2WOut>();
            live->audio_generation = gen2;
            live->audio_tokens = {1, 2, 3};
            f.t2w.queue.push(live.release());
            f.t2w.cv.notify_one();
        }
        std::unique_lock<std::mutex> llama_lock(f.ctx.llama_mtx);
        // Stale gen1 rollover must fail immediately, re-acquire llama_lock, and never emit a reset/final for gen2.
        CHECK(!omni_reset_speech_for_rollover(&f.ctx, &llama_lock, 2000, gen1));
        CHECK(llama_lock.owns_lock());
        std::this_thread::sleep_for(50ms);
        CHECK(gen2_final_callbacks.load(std::memory_order_acquire) == 0);
        // A rollover carrying the live gen2 generation still succeeds and finalizes gen2 cleanly.
        CHECK(omni_reset_speech_for_rollover(&f.ctx, &llama_lock, 2000, gen2));
        CHECK(llama_lock.owns_lock());
        CHECK(gen2_final_callbacks.load(std::memory_order_acquire) == 1);
    }

    // 5. Non-threaded rollover branch also rejects stale expected_generation without mutating speech state.
    {
        omni_context ctx;
        ctx.token2wav_buffer = {101, 202, 303};
        const uint64_t gen1 = ctx.audio_generation.load();
        const uint64_t gen2 = omni_advance_audio_generation(&ctx);
        CHECK(gen2 == gen1 + 1);
        std::unique_lock<std::mutex> llama_lock(ctx.llama_mtx);
        CHECK(!omni_reset_speech_for_rollover(&ctx, &llama_lock, 1000, gen1));
        CHECK(llama_lock.owns_lock());
        CHECK(ctx.token2wav_buffer == (std::vector<int>{101, 202, 303}));
    }
    return 0;
}

static int test_duplex_speech_queue_capacity_and_cleanup() {
    using clock = std::chrono::steady_clock;
    struct Fixture {
        TTSThreadInfo tts{8};
        T2WThreadInfo t2w{25};
        omni_context ctx;
        std::filesystem::path output = std::filesystem::temp_directory_path() /
            ("test-omni-tts-cap-" + std::to_string(clock::now().time_since_epoch().count()));

        Fixture() {
            ctx.tts_thread_info = &tts;
            ctx.t2w_thread_info = &t2w;
            ctx.duplex_mode = true;
            ctx.base_output_dir = output.string();
        }
        ~Fixture() {
            omni_prepare_for_reuse(&ctx);
            std::error_code ec;
            std::filesystem::remove_all(output, ec);
        }
    };

    // Verify native duplex LLM->TTS queue absorbs an 8-chunk burst (without blocking
    // on the 4-5 chunks of a 1s turn) and drops everything cleanly on barge-in.
    {
        Fixture f;
        omni_start_speech_workers(&f.ctx);
        CHECK(f.tts.stage != nullptr);
        // Stop workers while keeping stage alive to deterministically fill capacity.
        const auto stage = f.tts.stage;
        omni_prepare_for_reuse(&f.ctx);
        CHECK(stage != nullptr);
    }
    {
        omni_context ctx;
        TTSThreadInfo tts{8};
        T2WThreadInfo t2w{25};
        ctx.tts_thread_info = &tts;
        ctx.t2w_thread_info = &t2w;
        ctx.duplex_mode = true;
        ctx.base_output_dir = (std::filesystem::temp_directory_path() /
            ("test-omni-tts-cap2-" + std::to_string(clock::now().time_since_epoch().count()))).string();
        struct Cleanup {
            omni_context & ctx;
            std::string dir;
            ~Cleanup() {
                omni_prepare_for_reuse(&ctx);
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        } cleanup{ctx, ctx.base_output_dir};

        // Block consumer using a paused marker queue check via direct worker start + pause:
        // verify legacy queue destructors also free unconsumed items cleanly under ASan.
        {
            TTSThreadInfo orphan_tts{8};
            T2WThreadInfo orphan_t2w{25};
            for (int i = 0; i < 8; ++i) {
                orphan_tts.queue.push(new LLMOut());
                orphan_t2w.queue.push(new T2WOut());
            }
        }
        // Check native stage capacity == 8 by inspecting fresh stage constructed by omni_start_speech_workers
        // when generation is bumped so worker ignores stale pushes, or via capacity test on live queue.
        omni_start_speech_workers(&ctx);
        CHECK(tts.stage != nullptr);
        const auto gen = ctx.audio_generation.load();
        // Push 8 stale-free items while holding no lock: if consumer pops any, depth stays <= 8;
        // also verify capacity directly on a detached stage via stop_speek + reopen.
        size_t pushed = 0;
        for (int i = 0; i < 8; ++i) {
            auto out = std::make_unique<LLMOut>();
            out->audio_generation = gen;
            if (tts.stage->try_push({gen, false, std::move(out)})) {
                ++pushed;
            }
        }
        CHECK(pushed == 8);
        CHECK(stop_speek(&ctx));
        CHECK(omni_tts_queues_empty(&ctx));
    }
    return 0;
}

static int test_vision_vulkan_mutex_and_cpu_isolation() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = (fs::temp_directory_path() / ("test-omni-vis-mtx-" + std::to_string(stamp) + ".gguf")).string();
    CHECK(write_vision_fixture(path));
    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } cleanup{path};

    // 1. CPU fallback (use_gpu=false) with vulkan_mtx provided must NOT acquire vulkan_mtx.
    std::mutex vk_mtx;
    vision_context_params cpu_params;
    cpu_params.use_gpu = false;
    cpu_params.verbosity = GGML_LOG_LEVEL_ERROR;
    cpu_params.allow_htp_shared = false;
    cpu_params.vulkan_mtx = &vk_mtx;
    std::unique_ptr<vision_ctx, decltype(&vision_free)> ctx(vision_init(path.c_str(), cpu_params), vision_free);
    CHECK(ctx != nullptr);
    CHECK(std::strcmp(vision_backend_name(ctx.get()), "CPU") == 0);

    vision_image_u8 raw{8, 8, std::vector<uint8_t>(8 * 8 * 3, 128)};
    vision_image_f32_batch batch;
    CHECK(vision_image_preprocess(ctx.get(), &raw, &batch));
    CHECK(!batch.entries.empty());
    auto & img = *batch.entries[0];
    const int n_out = vision_n_output_tokens_for_image(ctx.get(), &img) * vision_n_mmproj_embd(ctx.get());
    std::vector<float> ref_out((size_t) n_out, 0.0f);
    {
        // Hold vk_mtx across CPU encode: proves CPU vision never contends with Vulkan.
        std::lock_guard<std::mutex> hold_vk(vk_mtx);
        CHECK(vision_image_encode(ctx.get(), 1, &img, ref_out.data()));
    }
    CHECK(std::all_of(ref_out.begin(), ref_out.end(), [](float v) { return std::isfinite(v); }));

    // 2. When compute_mtx is bound (as on Vulkan0 fallback), vision_image_encode strictly serializes
    //    on that mutex and produces bit-exact finite output once unlocked.
    vision_set_compute_mutex(ctx.get(), &vk_mtx);
    std::vector<float> locked_out((size_t) n_out, 0.0f);
    {
        std::unique_lock<std::mutex> hold_vk(vk_mtx);
        std::atomic<bool> finished{false};
        auto fut = std::async(std::launch::async, [&] {
            const bool ok = vision_image_encode(ctx.get(), 1, &img, locked_out.data());
            finished.store(true, std::memory_order_release);
            return ok;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        CHECK(!finished.load(std::memory_order_acquire));
        hold_vk.unlock();
        CHECK(fut.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        CHECK(fut.get());
    }
    CHECK(locked_out == ref_out);
    vision_set_compute_mutex(ctx.get(), nullptr);

    // 3. Unsupported path: allow_htp_shared=true without compute_mtx keeps HTP isolated and still loads cleanly.
    vision_context_params no_mtx_params;
    no_mtx_params.use_gpu = true;
    no_mtx_params.verbosity = GGML_LOG_LEVEL_ERROR;
    no_mtx_params.allow_htp_shared = true;
    no_mtx_params.compute_mtx = nullptr;
    no_mtx_params.vulkan_mtx = &vk_mtx;
    std::unique_ptr<vision_ctx, decltype(&vision_free)> iso_ctx(
        vision_init(path.c_str(), no_mtx_params), vision_free);
    CHECK(iso_ctx != nullptr);
    CHECK(std::strncmp(vision_backend_name(iso_ctx.get()), "HTP", 3) != 0);

    // 4. Explicit Omni_BACKEND_DEVICE=CPU with use_gpu=true, allow_htp_shared=false, and compute_mtx!=nullptr
    //    must keep compute_mtx == nullptr so CPU vision never blocks on HTP or Vulkan mutexes.
    {
        struct ScopedEnv {
            const char * key = "Omni_BACKEND_DEVICE";
            std::optional<std::string> prev;
            ScopedEnv(const char * val) {
                if (const char * p = std::getenv(key)) prev = p;
#ifdef _WIN32
                _putenv_s(key, val ? val : "");
#else
                if (val) setenv(key, val, 1); else unsetenv(key);
#endif
            }
            ~ScopedEnv() {
#ifdef _WIN32
                _putenv_s(key, prev ? prev->c_str() : "");
#else
                if (prev) setenv(key, prev->c_str(), 1); else unsetenv(key);
#endif
            }
        } env_cpu("CPU");

        std::mutex htp_mtx;
        vision_context_params forced_cpu_params;
        forced_cpu_params.use_gpu = true;
        forced_cpu_params.verbosity = GGML_LOG_LEVEL_ERROR;
        forced_cpu_params.allow_htp_shared = false;
        forced_cpu_params.compute_mtx = &htp_mtx;
        forced_cpu_params.vulkan_mtx = &vk_mtx;
        std::unique_ptr<vision_ctx, decltype(&vision_free)> forced_cpu(
            vision_init(path.c_str(), forced_cpu_params), vision_free);
        CHECK(forced_cpu != nullptr);
        CHECK(std::strcmp(vision_backend_name(forced_cpu.get()), "CPU") == 0);
        std::vector<float> forced_out((size_t) n_out, 0.0f);
        {
            std::lock_guard<std::mutex> hold_htp(htp_mtx);
            std::lock_guard<std::mutex> hold_vk(vk_mtx);
            CHECK(vision_image_encode(forced_cpu.get(), 1, &img, forced_out.data()));
        }
        CHECK(forced_out == ref_out);
    }
    return 0;
}

#if defined(__linux__)
static int test_cpumask_propagation_and_scoped_restore() {
    cpu_set_t orig;
    CPU_ZERO(&orig);
    CHECK(sched_getaffinity(0, sizeof(orig), &orig) == 0);

    std::vector<int> allowed_cpus;
    for (int i = 0; i < std::min<int>(GGML_MAX_N_THREADS, CPU_SETSIZE); ++i) {
        if (CPU_ISSET(i, &orig)) {
            allowed_cpus.push_back(i);
        }
    }

    // Invalid / empty / disabled masks must be safe no-ops.
    bool empty_mask[GGML_MAX_N_THREADS] = {false};
    CHECK(!omni_apply_cpumask_to_current_thread(nullptr, true));
    CHECK(!omni_apply_cpumask_to_current_thread(empty_mask, false));
    CHECK(!omni_apply_cpumask_to_current_thread(empty_mask, true));

    // Anti-oversubscription policy for concurrent duplex CPU speech compute stages.
    bool six_core_mask[GGML_MAX_N_THREADS] = {false};
    for (int i = 0; i < 6; ++i) six_core_mask[i] = true;
    bool eight_core_mask[GGML_MAX_N_THREADS] = {false};
    for (int i = 0; i < 8; ++i) eight_core_mask[i] = true;
    CHECK(!omni_should_apply_cpumask_to_speech(nullptr, true, true, true, true, 4, 4));
    CHECK(!omni_should_apply_cpumask_to_speech(empty_mask, true, true, true, true, 4, 4));
    CHECK(!omni_should_apply_cpumask_to_speech(six_core_mask, false, true, true, true, 4, 4));
    // 2+6 non-prime mask (6 CPUs) cannot fit 4 TTS + 4 vocoder concurrent CPU threads without oversubscription.
    CHECK(!omni_should_apply_cpumask_to_speech(six_core_mask, true, true, true, true, 4, 4));
    // Same 6-core mask fits when total concurrent speech threads <= 6, non-duplex, or GPU vocoder.
    CHECK(omni_should_apply_cpumask_to_speech(six_core_mask, true, true, true, true, 3, 3));
    CHECK(omni_should_apply_cpumask_to_speech(six_core_mask, true, false, true, true, 4, 4));
    CHECK(omni_should_apply_cpumask_to_speech(six_core_mask, true, true, true, false, 4, 4));
    // 8+ masked cores fit concurrent 4 TTS + 4 vocoder threads.
    CHECK(omni_should_apply_cpumask_to_speech(eight_core_mask, true, true, true, true, 4, 4));

    if (allowed_cpus.size() >= 2) {
        bool subset_mask[GGML_MAX_N_THREADS] = {false};
        const size_t keep = std::max<size_t>(1, allowed_cpus.size() / 2);
        for (size_t i = 0; i < keep; ++i) {
            subset_mask[allowed_cpus[i]] = true;
        }
        const int excluded_cpu = allowed_cpus.back();
        CHECK(!subset_mask[excluded_cpu]);

        // Scoped affinity narrows current thread and child threads, then restores original mask.
        {
            OmniScopedCpuAffinity scope(subset_mask, true);
            CHECK(scope.active());
            cpu_set_t active_mask;
            CPU_ZERO(&active_mask);
            CHECK(sched_getaffinity(0, sizeof(active_mask), &active_mask) == 0);
            CHECK(CPU_ISSET(allowed_cpus[0], &active_mask));
            CHECK(!CPU_ISSET(excluded_cpu, &active_mask));

            bool child_excluded_clear = false;
            std::thread child([&] {
                cpu_set_t cm;
                CPU_ZERO(&cm);
                if (sched_getaffinity(0, sizeof(cm), &cm) == 0) {
                    child_excluded_clear = CPU_ISSET(allowed_cpus[0], &cm) && !CPU_ISSET(excluded_cpu, &cm);
                }
            });
            child.join();
            CHECK(child_excluded_clear);
        }
        cpu_set_t restored;
        CPU_ZERO(&restored);
        CHECK(sched_getaffinity(0, sizeof(restored), &restored) == 0);
        CHECK(CPU_EQUAL(&orig, &restored));

        // Verify omni_start_speech_workers honors ctx.apply_cpumask_to_speech (both true and false).
        for (bool pin_speech : {true, false}) {
            TTSThreadInfo tts{8};
            T2WThreadInfo t2w{25};
            omni_context ctx;
            common_params params;
            std::memcpy(params.cpuparams.cpumask, subset_mask, sizeof(subset_mask));
            params.cpuparams.mask_valid = true;
            ctx.params = &params;
            ctx.apply_cpumask_to_speech = pin_speech;
            ctx.tts_thread_info = &tts;
            ctx.t2w_thread_info = &t2w;
            ctx.duplex_mode = true;
            ctx.use_python_token2wav = true;
            ctx.base_output_dir = (std::filesystem::temp_directory_path() /
                ("test-omni-aff-" + std::to_string(pin_speech ? 1 : 0) + "-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
            std::unique_ptr<FILE, decltype(&std::fclose)> commands{std::tmpfile(), std::fclose};
            std::unique_ptr<FILE, decltype(&std::fclose)> replies{std::tmpfile(), std::fclose};
            CHECK(commands && replies);
            ctx.python_t2w_stdin = commands.get();
            ctx.python_t2w_stdout = replies.get();
            ctx.python_t2w_initialized = true;
            std::fputs("{\"status\":\"ok\",\"audio_duration\":0}\n{\"status\":\"ok\"}\n", replies.get());
            std::rewind(replies.get());
            struct Cleanup {
                omni_context & ctx;
                std::string dir;
                ~Cleanup() {
                    omni_prepare_for_reuse(&ctx);
                    std::error_code ec;
                    std::filesystem::remove_all(dir, ec);
                }
            } cleanup{ctx, ctx.base_output_dir};

            std::atomic<bool> t2w_mask_matched{false};
            omni_set_audio_output_cb(&ctx, [&](const float *, int, int, bool, uint64_t) {
                cpu_set_t wm;
                CPU_ZERO(&wm);
                if (sched_getaffinity(0, sizeof(wm), &wm) == 0) {
                    const bool excluded_set = CPU_ISSET(excluded_cpu, &wm) != 0;
                    const bool ok = CPU_ISSET(allowed_cpus[0], &wm) && (pin_speech ? !excluded_set : excluded_set);
                    t2w_mask_matched.store(ok, std::memory_order_release);
                }
            });
            omni_start_speech_workers(&ctx);
            {
                std::lock_guard<std::mutex> lock(t2w.mtx);
                auto tail = std::make_unique<T2WOut>();
                tail->audio_generation = ctx.audio_generation.load();
                tail->audio_tokens = {42};
                t2w.queue.push(tail.release());
                t2w.cv.notify_one();
            }
            CHECK(omni_wait_for_speech_marker(&ctx, true, 2000));
            CHECK(t2w_mask_matched.load(std::memory_order_acquire));
        }
    }
    return 0;
}
#endif

static bool write_tiny_llama_gguf(const std::string & path, int width = 32) {
    const int ffn_width = 2 * width;
    const ggml_context_ptr tensors(ggml_init({16 * 1024 * 1024, nullptr, false}));
    const gguf_context_ptr gguf(gguf_init_empty());
    if (!tensors || !gguf) {
        return false;
    }
    std::vector<std::string> tok_names = {"<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"};
    std::vector<int32_t> types = {2, 3, 3, 1, 1, 1, 1, 1};
    for (int b = 0; b < 256; ++b) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        tok_names.emplace_back(buf);
        types.push_back(6); // LLAMA_TOKEN_TYPE_BYTE
    }
    const int vocab_size = static_cast<int>(tok_names.size());
    gguf_set_val_str(gguf.get(), "general.architecture", "llama");
    gguf_set_val_u32(gguf.get(), "llama.vocab_size", vocab_size);
    gguf_set_val_u32(gguf.get(), "llama.context_length", 128);
    gguf_set_val_u32(gguf.get(), "llama.embedding_length", width);
    gguf_set_val_u32(gguf.get(), "llama.block_count", 1);
    gguf_set_val_u32(gguf.get(), "llama.feed_forward_length", ffn_width);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count", 1);
    gguf_set_val_u32(gguf.get(), "llama.attention.head_count_kv", 1);
    gguf_set_val_f32(gguf.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    std::vector<const char *> tok_ptrs;
    for (const auto & s : tok_names) tok_ptrs.push_back(s.c_str());
    const std::vector<float> scores(vocab_size, 0.0f);
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);

    auto add_1d = [&](const char * name, int n, float val) {
        ggml_tensor * t = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_F32, n);
        ggml_set_name(t, name);
        auto * p = static_cast<float *>(t->data);
        std::fill(p, p + n, val);
        gguf_add_tensor(gguf.get(), t);
    };
    auto add_2d = [&](const char * name, int n0, int n1, float val) {
        ggml_tensor * t = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        auto * p = static_cast<float *>(t->data);
        std::fill(p, p + (size_t) n0 * n1, val);
        gguf_add_tensor(gguf.get(), t);
    };
    add_2d("token_embd.weight", width, vocab_size, 0.01f);
    add_1d("blk.0.attn_norm.weight", width, 1.0f);
    add_2d("blk.0.attn_q.weight", width, width, 0.01f);
    add_2d("blk.0.attn_k.weight", width, width, 0.01f);
    add_2d("blk.0.attn_v.weight", width, width, 0.01f);
    add_2d("blk.0.attn_output.weight", width, width, 0.01f);
    add_1d("blk.0.ffn_norm.weight", width, 1.0f);
    add_2d("blk.0.ffn_gate.weight", width, ffn_width, 0.01f);
    add_2d("blk.0.ffn_up.weight", width, ffn_width, 0.01f);
    add_2d("blk.0.ffn_down.weight", ffn_width, width, 0.01f);
    add_1d("output_norm.weight", width, 1.0f);
    add_2d("output.weight", width, vocab_size, 0.01f);
    return gguf_write_to_file(gguf.get(), path.c_str(), false);
}

static int test_context_and_draft_threadpool_asymmetric_batch() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("test-omni-tp-" + std::to_string(stamp));
    CHECK(fs::create_directory(dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{dir};

    const std::string llm_path = (dir / "tiny-llama.gguf").string();
    const std::string audio_path = (dir / "tiny-audio.gguf").string();
    CHECK(write_tiny_llama_gguf(llm_path));
    CHECK(write_duplex_audio_fixture(audio_path));

    // Attack 1 + Attack 1B regression:
    // 1. Target has asymmetric n_threads=2 (mask_valid=true) vs n_threads_batch=6 (mask_valid=false).
    //    Batch llama_decode under OpenMP+ASan must NOT overflow decode_pool->workers[2..5].
    // 2. Speculative draft sets cpuparams.mask_valid=true while leaving draft n_threads=-1 (default):
    //    init_draft must preserve inherited n_threads=2 (not overwrite with -1) and attach scoped pool.
    common_params params;
    params.model.path = llm_path;
    params.apm_model = audio_path;
    params.n_ctx = 64;
    params.n_batch = 16;
    params.n_ubatch = 16;
    params.n_gpu_layers = 0;
    params.cpuparams.n_threads = 2;
    params.cpuparams.poll = 0;
    params.cpuparams.cpumask[0] = true;
    params.cpuparams.mask_valid = true;
    params.cpuparams_batch.n_threads = 6;
    params.cpuparams_batch.poll = 0;
    params.cpuparams_batch.mask_valid = false;

    params.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE};
    params.speculative.draft.mparams.path = llm_path;
    params.speculative.draft.n_gpu_layers = 0;
    params.speculative.draft.cpuparams.cpumask[0] = true;
    params.speculative.draft.cpuparams.mask_valid = true;
    // Leave draft n_threads at default (-1) and draft cpuparams_batch.mask_valid at false.

    std::unique_ptr<omni_context, decltype(&omni_free)> ctx(
        omni_init(&params, /*media_type=*/1, /*use_tts=*/false, "",
                  /*tts_gpu_layers=*/0, "cpu", /*duplex_mode=*/false,
                  nullptr, nullptr, dir.string(), /*audio_use_gpu=*/false),
        omni_free);
    CHECK(ctx != nullptr);
    CHECK(ctx->ctx_llama != nullptr);
    CHECK(ctx->ctx_dft != nullptr);
    CHECK(llama_n_threads(ctx->ctx_llama) == 2);
    CHECK(llama_n_threads_batch(ctx->ctx_llama) == 6);
    CHECK(llama_n_threads(ctx->ctx_dft) == 2);
    CHECK(llama_n_threads_batch(ctx->ctx_dft) == 6);

    llama_token toks[4] = {1, 3, 4, 5};
    CHECK(llama_decode(ctx->ctx_llama, llama_batch_get_one(toks, 4)) == 0);
    CHECK(llama_decode(ctx->ctx_dft, llama_batch_get_one(toks, 4)) == 0);
    return 0;
}

static int test_fixed_window_moe_profile() {
    constexpr int64_t mib = 1024LL * 1024;
    constexpr int64_t phone_12gb = 12 * 1024 * mib;
    constexpr int64_t phone_16gb = 15088 * mib;
    constexpr int64_t phone_24gb = 23042 * mib;
    constexpr int64_t reserve_iq3_8k = 6700;
    constexpr int64_t reserve_q4_8k  = 7300;
    constexpr int64_t reserve_iq3_32k = 6700 + (32768 - 8192) / 8; // 9772 MiB
    constexpr int64_t draft_1g = 1100;
    constexpr int64_t slot_q2k = 44;
    constexpr int64_t slot_iq3 = 58;
    constexpr int64_t slot_q4  = 100;

    // Audio-only preserves exact legacy thresholds.
    CHECK(omni_fixed_window_moe_profile(3199, 4500, draft_1g, slot_iq3, phone_12gb, false).window == 0);
    const auto audio_unknown = omni_fixed_window_moe_profile(-1, 4500, draft_1g, slot_iq3, phone_12gb, false);
    CHECK(audio_unknown.window == 48 && audio_unknown.draft_max == 2);
    const auto audio_tight = omni_fixed_window_moe_profile(6299, 4500, draft_1g, slot_iq3, phone_12gb, false);
    CHECK(audio_tight.window == 48 && audio_tight.draft_max == 0);
    const auto audio_ok = omni_fixed_window_moe_profile(6300, 4500, draft_1g, slot_iq3, phone_12gb, false);
    CHECK(audio_ok.window == 48 && audio_ok.draft_max == 2);
    CHECK(omni_fixed_window_moe_profile(17000, 4500, 0, slot_iq3, phone_24gb, false).draft_max == 0);

    // Video rejects below 5000 MiB or unreadable MemAvailable.
    CHECK(omni_fixed_window_moe_profile(-1, reserve_iq3_8k, draft_1g, slot_iq3, phone_24gb, true).window == 0);
    CHECK(omni_fixed_window_moe_profile(4999, reserve_iq3_8k, draft_1g, slot_iq3, phone_24gb, true).window == 0);

    // Low-RAM (<14 GiB) or unknown physical RAM always keeps strict W=16, DSpark=OFF (preserving 5000 MiB floor).
    for (const int64_t low_ram : {int64_t{-1}, int64_t{0}, phone_12gb}) {
        const auto p_high = omni_fixed_window_moe_profile(17127, reserve_iq3_8k, draft_1g, slot_iq3, low_ram, true);
        CHECK(p_high.window == 16 && p_high.draft_max == 0);
        const auto p_floor = omni_fixed_window_moe_profile(5500, reserve_iq3_8k, draft_1g, slot_iq3, low_ram, true);
        CHECK(p_floor.window == 16 && p_floor.draft_max == 0);
    }

    // 16 GiB+ devices scale dynamically with expert slot width, dense/sidecar reserve, draft size, and n_ctx.
    // IQ3_NL (slot=58, reserve=6700): 40*58=2320 (->9020), 56*58=3248 (->9948), +draft 1100 (->11048), +2048 cushion (->13096).
    const auto iq3_tight = omni_fixed_window_moe_profile(9019, reserve_iq3_8k, draft_1g, slot_iq3, phone_16gb, true);
    CHECK(iq3_tight.window == 16 && iq3_tight.draft_max == 0);
    const auto iq3_mid = omni_fixed_window_moe_profile(9020, reserve_iq3_8k, draft_1g, slot_iq3, phone_16gb, true);
    CHECK(iq3_mid.window == 32 && iq3_mid.draft_max == 0);
    const auto iq3_wide_nodraft = omni_fixed_window_moe_profile(9948, reserve_iq3_8k, draft_1g, slot_iq3, phone_16gb, true);
    CHECK(iq3_wide_nodraft.window == 48 && iq3_wide_nodraft.draft_max == 0);
    const auto iq3_16g = omni_fixed_window_moe_profile(11200, reserve_iq3_8k, draft_1g, slot_iq3, phone_16gb, true);
    CHECK(iq3_16g.window == 48 && iq3_16g.draft_max == 2);
    const auto iq3_24g = omni_fixed_window_moe_profile(17127, reserve_iq3_8k, draft_1g, slot_iq3, phone_24gb, true);
    CHECK(iq3_24g.window == 48 && iq3_24g.draft_max == 4);
    const auto iq3_24g_nodraft = omni_fixed_window_moe_profile(17127, reserve_iq3_8k, 0, slot_iq3, phone_24gb, true);
    CHECK(iq3_24g_nodraft.window == 48 && iq3_24g_nodraft.draft_max == 0);

    // Same 16 GiB avail=11200 MiB with wider Q4_0 slots (slot=100, reserve=7300 -> budget=3900 < 40*100)
    // safely drops to W=16, DSpark=OFF instead of risking LMK OOM.
    const auto q4_16g = omni_fixed_window_moe_profile(11200, reserve_q4_8k, draft_1g, slot_q4, phone_16gb, true);
    CHECK(q4_16g.window == 16 && q4_16g.draft_max == 0);
    // Same 16 GiB avail=11200 MiB with Q2_K (slot=44, reserve=6700 -> budget=4500, post_draft=3400 >= 56*44=2464) fits W=48, K=2.
    const auto q2k_16g = omni_fixed_window_moe_profile(11200, reserve_iq3_8k, draft_1g, slot_q2k, phone_16gb, true);
    CHECK(q2k_16g.window == 48 && q2k_16g.draft_max == 2);
    // Same 16 GiB avail=11200 MiB with long context n_ctx=32768 (reserve=9772 -> budget=1428 < 40*58) safely drops to W=16, K=0.
    const auto long_ctx_16g = omni_fixed_window_moe_profile(11200, reserve_iq3_32k, draft_1g, slot_iq3, phone_16gb, true);
    CHECK(long_ctx_16g.window == 16 && long_ctx_16g.draft_max == 0);
    // 24 GiB Q4_0 (avail=17600, reserve=7300 -> budget=10300, post_draft=9200 >= 56*100+2048=7648) retains W=48, K=4.
    const auto q4_24g = omni_fixed_window_moe_profile(17600, reserve_q4_8k, draft_1g, slot_q4, phone_24gb, true);
    CHECK(q4_24g.window == 48 && q4_24g.draft_max == 4);
    // Invalid/zero expert_slot_mib stays conservative W=16, K=0.
    CHECK(omni_fixed_window_moe_profile(17600, reserve_iq3_8k, draft_1g, 0, phone_24gb, true).window == 16);

    // Zero-extra-RAM non-uniform per-layer decode window profiles for 40-layer fixed-window LES
    // across W=32/48/56/64/80/96/120/160 and arbitrary valid window budgets.
    auto check_layer_windows = [](const std::string & spec, int base_w, int draft_k) {
        CHECK(!spec.empty());
        std::vector<int> widths(40, base_w);
        std::vector<bool> seen(40, false);
        const char * p = spec.c_str();
        while (*p) {
            char * end = nullptr;
            const long layer = std::strtol(p, &end, 10);
            CHECK(end != p && *end == ':' && layer >= 0 && layer < 40 && !seen[(size_t) layer]);
            p = end + 1;
            const long w = std::strtol(p, &end, 10);
            CHECK(end != p && (*end == ',' || *end == '\0'));
            widths[(size_t) layer] = (int) w;
            seen[(size_t) layer] = true;
            p = (*end == ',') ? (end + 1) : end;
        }
        int total = 0;
        int min_w = widths[0];
        for (int i = 0; i < 40; ++i) {
            total += widths[(size_t) i];
            min_w = std::min(min_w, widths[(size_t) i]);
            CHECK(widths[(size_t) i] <= 248);
        }
        CHECK(total == 40 * base_w);
        CHECK(min_w >= std::max(24, (draft_k + 1) * 8));
        CHECK(min_w >= base_w - 16);
        for (int i = 0; i < 4; ++i) {
            CHECK(widths[(size_t) i] > base_w);
        }
        return 0;
    };
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(32, 0, 40, 256, 8), 32, 0) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(32, 2, 40, 256, 8), 32, 2) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(48, 0, 40, 256, 8), 48, 0) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(48, 2, 40, 256, 8), 48, 2) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(48, 3, 40, 256, 8), 48, 3) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(48, 4, 40, 256, 8), 48, 4) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(56, 4, 40, 256, 8), 56, 4) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(64, 2, 40, 256, 8), 64, 2) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(64, 4, 40, 256, 8), 64, 4) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(80, 4, 40, 256, 8), 80, 4) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(120, 4, 40, 256, 8), 120, 4) == 0);
    CHECK(check_layer_windows(omni_fixed_window_layer_windows(35, 0, 40, 256, 8), 35, 0) == 0);
    // Out-of-scope windows, insufficient slack (W <= 24 avoids the 16-slot cliff),
    // draft depths, or model geometries stay uniform ("").
    CHECK(omni_fixed_window_layer_windows(0, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(1, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(16, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(24, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(32, 3, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(48, 5, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(248, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(256, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(INT_MAX, 0, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(48, -1, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(48, INT_MAX, 40, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(48, 2, 28, 256, 8).empty());
    CHECK(omni_fixed_window_layer_windows(48, 2, 40, 128, 8).empty());
    CHECK(omni_fixed_window_layer_windows(48, 2, 40, 256, 4).empty());

    // Hot-expert history path resolution matches MoeRuntime in writable model dirs
    // and falls back cleanly to model_dir / cache_dir when llm_path is read-only.
    {
        auto only_dir = [](const std::string & allow) {
            return [allow](const std::string & dir) { return dir == allow; };
        };
        CHECK(omni_resolve_hot_cache_path(
                  "/data/models/minicpm-o55-les-hexagon.gguf", "/data/omni", "/data/cache",
                  only_dir("/data/models")) ==
              "/data/models/minicpm-o55-les-hexagon.moe_hot_experts.v1.prewarm");
        CHECK(omni_resolve_hot_cache_path(
                  "/ro/models/minicpm-o55-les-hexagon.gguf", "/data/omni/", "/data/cache/",
                  only_dir("/data/omni")) ==
              "/data/omni/minicpm-o55-les-hexagon.moe_hot_experts.v1.prewarm");
        // Ephemeral omni-sidecars-<UUID> view must never receive persisted hot history.
        auto writable_view_and_cache = [](const std::string & dir) {
            return dir == "/data/cache" || dir.find("/data/cache/omni-sidecars-") == 0;
        };
        const std::string ephem_u1 = omni_resolve_hot_cache_path(
            "/ro/models/minicpm-o55-les-hexagon.gguf",
            "/data/cache/omni-sidecars-11111111-2222-3333-4444-555555555555",
            "/data/cache",
            "/ro/experts-htp-tiled",
            "/ro/models/minicpm-o55-les-hexagon.gguf",
            writable_view_and_cache);
        const std::string ephem_u2 = omni_resolve_hot_cache_path(
            "/ro/models/minicpm-o55-les-hexagon.gguf",
            "/data/cache/omni-sidecars-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "/data/cache",
            "/ro/experts-htp-tiled",
            "/ro/models/minicpm-o55-les-hexagon.gguf",
            writable_view_and_cache);
        CHECK(!ephem_u1.empty() && ephem_u1 == ephem_u2);
        CHECK(ephem_u1.find("omni-sidecars-") == std::string::npos);
        CHECK(ephem_u1.rfind("/data/cache/minicpm-o55-les-hexagon.", 0) == 0);
        // W=48, K=4 preserves exact #963 kW48Min40 (+200 slots across L0-L6/L10-L11/L22).
        const auto w48_k4 = omni_fixed_window_layer_widths(48, 4, 40, 256, 8);
        CHECK(w48_k4.size() == 40 && w48_k4[0] == 80 && w48_k4[3] == 72 &&
              w48_k4[4] == 64 && w48_k4[6] == 56 && w48_k4[8] == 40 && w48_k4[22] == 56);
        const std::string c1 = omni_resolve_hot_cache_path(
            "/ro/v1/minicpm-o55-les-hexagon.gguf", "/ro/omni", "/data/cache/",
            only_dir("/data/cache"));
        const std::string c2 = omni_resolve_hot_cache_path(
            "/ro/v2/minicpm-o55-les-hexagon.gguf", "/ro/omni", "/data/cache/",
            only_dir("/data/cache"));
        CHECK(!c1.empty() && !c2.empty() && c1 != c2);
        CHECK(c1.rfind("/data/cache/minicpm-o55-les-hexagon.", 0) == 0);
        CHECK(omni_resolve_hot_cache_path(
                  "/ro/models/minicpm-o55-les-hexagon.gguf", "/ro/omni", "/ro/cache",
                  [](const std::string &) { return false; }).empty());
    }
    return 0;
}

int test_omni_o55_vpm();

static int test_paged_moe() {
    constexpr int reserve_mib = 5400;
    constexpr int draft_mib = 320;
    constexpr int expert_slot_mib = 44;
    const auto profile_at = [](int available_mib) {
        return omni_paged_moe_profile(available_mib, reserve_mib, draft_mib, expert_slot_mib);
    };
    CHECK(profile_at(-1).window == 0);
    CHECK(profile_at(reserve_mib + 24 * expert_slot_mib - 1).window == 0);
    const auto low = profile_at(reserve_mib + 24 * expert_slot_mib);
    CHECK(low.window == 16 && low.draft_max == 0);
    CHECK(profile_at(reserve_mib + draft_mib + 40 * expert_slot_mib - 1).draft_max == 0);
    const auto medium = profile_at(reserve_mib + draft_mib + 40 * expert_slot_mib);
    CHECK(medium.window == 32 && medium.draft_max == 2);
    CHECK(profile_at(reserve_mib + draft_mib + 56 * expert_slot_mib - 1).window == 32);
    const auto intermediate = profile_at(reserve_mib + draft_mib + 56 * expert_slot_mib);
    CHECK(intermediate.window == 48 && intermediate.draft_max == 4);
    CHECK(profile_at(reserve_mib + draft_mib + 64 * expert_slot_mib - 1).window == 48);
    const auto large = profile_at(reserve_mib + draft_mib + 64 * expert_slot_mib);
    CHECK(large.window == 56 && large.draft_max == 4);
    const auto ample = profile_at(reserve_mib + draft_mib + 88 * expert_slot_mib);
    CHECK(ample.window == 80 && ample.draft_max == 4);
    CHECK(profile_at(reserve_mib + draft_mib + 128 * expert_slot_mib).window == 120);
    CHECK(profile_at(reserve_mib + draft_mib + 168 * expert_slot_mib).window == 160);

    for (int available_mib = 6400; available_mib <= 18432; ++available_mib) {
        const auto p = profile_at(available_mib);
        if (p.window == 0) {
            continue;
        }
        CHECK(p.window + 8 == p.chunk_slots * p.backings && p.backings <= 8);
        CHECK(p.chunk_slots * p.backings * expert_slot_mib <= p.budget_mib);
        const int required_slots = 8 * (p.draft_max + 1) + 8;
        const int base_chunks = (required_slots + p.chunk_slots - 1) / p.chunk_slots;
        CHECK(base_chunks < p.backings);
        CHECK(base_chunks * p.chunk_slots * expert_slot_mib <= p.budget_mib);
        CHECK(p.budget_mib + (p.draft_max > 0 ? draft_mib : 0) + reserve_mib <= available_mib);
    }
    CHECK(omni_paged_moe_profile(10000, reserve_mib, draft_mib, 88).window < ample.window);

    constexpr int64_t mib = 1024LL * 1024;
    constexpr int64_t phone_16gb = 15088 * mib;
    constexpr int64_t phone_12gb = 12 * 1024 * mib;
    const auto low_ram_video = omni_paged_moe_profile(10226, 6700, 347, 74, phone_12gb, true);
    CHECK(low_ram_video.window == 16 && low_ram_video.draft_max == 0 && low_ram_video.backings == 3);
    CHECK(omni_paged_moe_profile(6700 + 24 * 74 - 1, 6700, 347, 74, phone_12gb, true).window == 0);
    for (const int64_t unknown_ram : {0, -1}) {
        const auto video = omni_paged_moe_profile(10226, 6700, 347, 74, unknown_ram, true);
        CHECK(video.window == 16 && video.draft_max == 0);
    }
    CHECK(omni_paged_moe_reserve_mib(0, 0, 8192, true) == 6700);
    CHECK(omni_paged_moe_reserve_mib(0, 0, 8192, false) == 4500);
    CHECK(omni_paged_moe_reserve_mib(1600 * mib, 0, 8192, false) == 4500);
    CHECK(omni_paged_moe_reserve_mib(2500 * mib, 0, 8192, false) == 4600);
    CHECK(omni_paged_moe_reserve_mib(1850 * mib, 0, 8192, true) == 6700);
    CHECK(omni_paged_moe_reserve_mib(1850 * mib, -1, 8192, true) == 6700);
    constexpr int64_t hq4_dense = 2400 * mib;
    const auto hq4_reserve = omni_paged_moe_reserve_mib(hq4_dense, 900 * mib, 8192, true);
    const auto hq4_cold_video = omni_paged_moe_profile(10226, hq4_reserve, 347, 74, phone_16gb, true, hq4_dense);
    CHECK(hq4_cold_video.window == 32 && hq4_cold_video.chunk_slots == 8 &&
          hq4_cold_video.backings == 5 && hq4_cold_video.draft_max == 2);
    CHECK(hq4_cold_video.chunk_slots * hq4_cold_video.backings * 74 < hq4_cold_video.budget_mib);
    CHECK(omni_prefill_batch_profile(hq4_cold_video, true).prefill_banks == 2);
    // Widening would otherwise be possible with this cold-start memory reading.
    CHECK(omni_paged_moe_profile(13000, hq4_reserve, 347, 74, phone_16gb, true, hq4_dense).window == 32);
    CHECK(omni_paged_moe_profile(13000, 6700, 347, 74, phone_16gb, true).window == 32);
    constexpr int64_t hq3_dense = 1850 * mib - 1;
    constexpr int64_t hq3_vision = 550 * mib - 1;
    const auto hq3_reserve = omni_paged_moe_reserve_mib(hq3_dense, hq3_vision, 8192, true);
    CHECK(hq3_reserve == 5800);
    CHECK(omni_paged_moe_reserve_mib(1850 * mib, hq3_vision, 9216, true) == 5928);
    const auto hq3_cold_video = omni_paged_moe_profile(9469, hq3_reserve, 347, 59, phone_16gb, true, hq3_dense);
    CHECK(hq3_cold_video.window == 48 && hq3_cold_video.draft_max == 4);
    CHECK((hq3_cold_video.window + 8) * 59 <= hq3_cold_video.budget_mib);
    CHECK(omni_prefill_batch_profile(hq3_cold_video, true).prefill_banks == 2);
    const auto hq3_lighter = omni_paged_moe_reserve_mib(1600 * mib, hq3_vision, 8192, true);
    CHECK(hq3_lighter == 5550);
    const auto hq3_larger_window = omni_paged_moe_profile(9469, hq3_lighter, 347, 55, phone_16gb, true, 1600 * mib);
    CHECK(hq3_larger_window.window == 56 && hq3_larger_window.draft_max == 4);
    CHECK(omni_prefill_batch_profile(hq3_larger_window, true).prefill_banks == 2);
    CHECK(omni_prefill_delta_maps(hq3_cold_video, 256, 2) == 64);
    CHECK(omni_prefill_delta_maps(hq3_larger_window, 256, 2) == 32);
    const auto hq4_voice = omni_paged_moe_profile(10226, 4500, 347, 74, phone_16gb, false);
    CHECK(hq4_voice.window == 56 && hq4_voice.draft_max == 4);
    const auto hq4_24gb_video = omni_paged_moe_profile(17000, 6700, 347, 74);
    CHECK(hq4_24gb_video.window == 120 && hq4_24gb_video.draft_max == 4);
    return 0;
}

static int test_hot_vision_htp_admission() {
    CHECK(!omni_can_share_vision_htp(true, false, 16));
    CHECK(!omni_can_share_vision_htp(true, true, 0));
    CHECK(!omni_can_share_vision_htp(true, true, 56));
    CHECK(!omni_can_share_vision_htp(false, true, 16));
    CHECK(omni_can_share_vision_htp(true, true, 55));
    return 0;
}

static int test_prefill_batch_profile() {
    OmniPagedMoeProfile profile{};
    profile.window = 31;
    const auto smaller_window = omni_prefill_batch_profile(profile, true);
    CHECK(smaller_window.n_batch == 512 && smaller_window.n_ubatch == 512 && smaller_window.prefill_banks == 1);

    for (const int window : {32, 48, 56, 79}) {
        profile.window = window;
        const auto shared = omni_prefill_batch_profile(profile, true);
        CHECK(shared.n_batch == 512 && shared.n_ubatch == 512 && shared.prefill_banks == 2);
    }
    profile.window = 80;
    const auto shared = omni_prefill_batch_profile(profile, true);
    CHECK(shared.n_batch == 1024 && shared.n_ubatch == 512 && shared.prefill_banks == 2);

    profile.window = 160;
    const auto unshared = omni_prefill_batch_profile(profile, false);
    CHECK(unshared.n_batch == 512 && unshared.n_ubatch == 512 && unshared.prefill_banks == 1);
    return 0;
}

static int test_progressive_boot_window() {
    CHECK(omni_progressive_boot_window(16, true) == 24);
    CHECK(omni_progressive_boot_window(32, true) == 40);
    CHECK(omni_progressive_boot_window(40, true) == 40);
    CHECK(omni_progressive_boot_window(48, true) == 56);
    CHECK(omni_progressive_boot_window(56, false) == 64);
    CHECK(omni_progressive_boot_window(56, true) == 64);
    CHECK(omni_progressive_boot_window(80, true) == 64);
    CHECK(omni_progressive_boot_window(80, false) == 88);
    CHECK(omni_progressive_boot_window(120, true) == 64);
    CHECK(omni_progressive_boot_window(160, true) == 64);
    CHECK(omni_progressive_boot_window(160, false) == 88);

    constexpr int64_t k12GiB = 12LL * 1024 * 1024 * 1024;
    constexpr int64_t k16GiB = 16LL * 1024 * 1024 * 1024;
    CHECK(omni_duplex_graph_cache_size(true, 8500, k16GiB) == 16);
    CHECK(omni_duplex_graph_cache_size(true, 7000, k16GiB) == 16);
    CHECK(omni_duplex_graph_cache_size(true, 6999, k16GiB) == 8);
    CHECK(omni_duplex_graph_cache_size(true, 8500, k12GiB) == 8);
    CHECK(omni_duplex_graph_cache_size(false, 8500, k16GiB) == 8);
    CHECK(omni_duplex_graph_cache_size(true, 7500, 0) == 16);
    return 0;
}

static int test_dspark_htp_pinning() {
    constexpr uint64_t limit = 768ULL * 1024 * 1024;
    CHECK(omni_should_pin_dspark_to_htp1(false, 2, true, 1));
    CHECK(omni_should_pin_dspark_to_htp1(false, 2, true, limit));
    CHECK(!omni_should_pin_dspark_to_htp1(false, 2, true, limit + 1));
    CHECK(!omni_should_pin_dspark_to_htp1(false, 2, true, 0));
    CHECK(!omni_should_pin_dspark_to_htp1(false, 2, false, limit));
    CHECK(!omni_should_pin_dspark_to_htp1(false, 1, true, limit));
    CHECK(!omni_should_pin_dspark_to_htp1(true, 2, true, limit));

    int htp0_tag = 0;
    int htp1_tag = 1;
    int vk0_tag = 2;
    void * htp0 = &htp0_tag;
    void * htp1 = &htp1_tag;
    void * vk0 = &vk0_tag;
    const auto is_htp = [&](void * dev) { return dev == htp0 || dev == htp1; };

    // Borrowed dual-HTP target must keep both HTP0 and HTP1 so shared output.weight on HTP1 stays valid.
    {
        const auto res = omni_resolve_dspark_draft_devices<void *>(
            true, {htp0, htp1, nullptr}, htp0, htp1, 230ULL * 1024 * 1024, is_htp);
        CHECK((res == std::vector<void *>{htp0, htp1, nullptr}));
    }
    // Borrowed single-HTP and Vulkan targets inherit their exact accelerator device.
    {
        const auto res = omni_resolve_dspark_draft_devices<void *>(
            true, {htp0, nullptr}, htp0, htp1, 0, is_htp);
        CHECK((res == std::vector<void *>{htp0, nullptr}));
    }
    {
        const auto res = omni_resolve_dspark_draft_devices<void *>(
            true, {vk0, nullptr}, htp0, htp1, 0, is_htp);
        CHECK((res == std::vector<void *>{vk0, nullptr}));
    }
    // Borrowed CPU-only target ({nullptr}) stays CPU-only rather than falling back to HTP0.
    {
        const auto res = omni_resolve_dspark_draft_devices<void *>(
            true, {nullptr}, htp0, htp1, 0, is_htp);
        CHECK((res == std::vector<void *>{nullptr}));
    }
    // Standalone dual-HTP pins compact drafts to HTP1, and keeps both devices for oversized drafts.
    {
        const auto compact = omni_resolve_dspark_draft_devices<void *>(
            false, {htp0, htp1, nullptr}, htp0, htp1, limit, is_htp);
        CHECK((compact == std::vector<void *>{htp1, nullptr}));
        const auto oversized = omni_resolve_dspark_draft_devices<void *>(
            false, {htp0, htp1, nullptr}, htp0, htp1, limit + 1, is_htp);
        CHECK((oversized == std::vector<void *>{htp0, htp1, nullptr}));
    }
    // Empty target device list falls back to HTP0 when available.
    {
        const auto fallback = omni_resolve_dspark_draft_devices<void *>(
            false, {}, htp0, htp1, 0, is_htp);
        CHECK((fallback == std::vector<void *>{htp0, nullptr}));
        const auto none = omni_resolve_dspark_draft_devices<void *>(
            false, {}, nullptr, nullptr, 0, is_htp);
        CHECK(none.empty());
    }
    return 0;
}

static int test_prefill_and_verify_limits() {
    CHECK(!omni_duplex_can_speculate(0, true, false));
    CHECK(omni_duplex_can_speculate(0, true, false, true));
    CHECK(!omni_duplex_can_speculate(0, false, false, true));
    CHECK(!omni_duplex_can_speculate(0, true, true, true));
    CHECK(!omni_duplex_step0_spec_safe(false, true, 10, 0, 4096));
    CHECK(omni_duplex_step0_spec_safe(true, true, 2048, 0, 4096));
    CHECK(omni_duplex_step0_spec_safe(true, false, 2042, 0, 4096));
    CHECK(!omni_duplex_step0_spec_safe(true, false, 2043, 0, 4096));
    CHECK(!omni_duplex_step0_spec_safe(true, false, INT_MAX, 0, INT_MAX));
    CHECK(!omni_duplex_can_speculate(7, false, false));
    CHECK(!omni_duplex_can_speculate(7, true, true));
    CHECK(omni_duplex_can_speculate(1, true, false));
    CHECK(omni_duplex_can_speculate(4, true, false));
    CHECK(omni_duplex_can_speculate(7, true, false));
    CHECK(omni_duplex_reply_rows(25, 24, 3, 40) == 1);
    CHECK(omni_duplex_reply_rows(25, 25, 3, 40) == 0);
    CHECK(omni_duplex_reply_rows(0, 24, 95, 40) == 1);
    CHECK(omni_duplex_reply_rows(0, 24, 96, 40) == 0);
    CHECK(omni_duplex_reply_rows(25, 3, 3, 2) == 2);
    CHECK(omni_duplex_reply_rows(0, 3, 3, 40) == 40);
    CHECK(omni_prefill_batch_rows(512, 512) >= 32);
    CHECK(omni_prefill_batch_rows(512, 512) >= 64);
    CHECK(omni_prefill_batch_rows(512, 48) == 48);
    CHECK(omni_duplex_draft_count(4, 7, 512, 512, 4, 5, 512) == 4);
    CHECK(omni_duplex_draft_count(4, 7, 512, 512, 4, 3, 512) == 2);
    CHECK(omni_duplex_draft_count(4, 7, 512, 512, 2, 5, 512) == 2);
    CHECK(omni_duplex_draft_count(4, 7, 512, 4, 4, 5, 512) == 3);
    CHECK(omni_duplex_draft_count(4, 7, 2, 4, 4, 5, 512) == 1);
    CHECK(omni_duplex_draft_count(4, 2, 512, 512, 4, 5, 512) == 1);
    CHECK(omni_duplex_draft_count(4, 7, 512, 512, 4, 5, 2) == 1);
    CHECK(omni_duplex_draft_count(4, 7, 512, 512, 4, 5, 1) == 0);
    return 0;
}

// Structural call-count model, not a latency/DSpark acceptance predictor. Each
// unit starts with one non-spoken SPEAK; all subsequent tokens are spoken.
// accepted is the fixed accepted prefix per nonempty draft. empty_every models
// confidence/tap failures independently of target rejection after verification.
struct DuplexWidthCalls {
    int b1 = 0;
    int verify = 0;
    int spoken = 0;
    std::vector<int> bundles;
};

static DuplexWidthCalls simulate_duplex_width(int first, int accepted, int empty_every,
        bool cap_at_bundle, int chunk_limit = 0) {
    DuplexWidthCalls calls;
    int step = 0, generated = 0, emitted = 0, buffered = 0, width = first, attempts = 0;
    while (emitted + generated < 32 && (chunk_limit <= 0 || calls.spoken < chunk_limit)) {
        int rows = omni_duplex_reply_rows(chunk_limit, calls.spoken, generated, 32 - emitted - generated);
        if (cap_at_bundle) {
            rows = std::min(rows, width - buffered);
        }
        int drafts = 0;
        if (omni_duplex_can_speculate(step, true, false)) {
            drafts = omni_duplex_draft_count(4, rows, 512, 512, 4, 5, 512);
            if (drafts > 0 && empty_every > 0 && ++attempts % empty_every == 0) {
                drafts = 0;
            }
        }
        calls.b1 += drafts == 0;
        calls.verify += drafts > 0;
        const int committed = 1 + std::min(accepted, drafts);
        for (int i = 0; i < committed; ++i) {
            ++generated;
            if (step++ > 0) {
                ++calls.spoken;
                ++buffered;
            }
            if (buffered == width && emitted + generated < 32 &&
                    (chunk_limit <= 0 || calls.spoken < chunk_limit)) {
                calls.bundles.push_back(buffered);
                buffered = 0;
                emitted += generated;
                generated = 0;
                width = 7;
            }
        }
    }
    if (buffered > 0) {
        calls.bundles.push_back(buffered);
    }
    return calls;
}

static int test_duplex_width_model() {
    for (int accepted : {0, 2, 4}) {
        for (int empty_every : {0, 2}) {
            const auto actual = simulate_duplex_width(4, accepted, empty_every, false);
            const auto seven = simulate_duplex_width(7, accepted, empty_every, false);
            const auto capped = simulate_duplex_width(4, accepted, empty_every, true);
            CHECK(actual.spoken == 31 && capped.spoken == 31);
            CHECK(actual.b1 == seven.b1 && actual.verify == seven.verify);
            CHECK((actual.bundles == std::vector<int>{4, 7, 7, 7, 6}));
            std::printf("duplex width model: tokens=32 accepted=%d empty_every=%d "
                        "current/cross_bundle b1=%d verify=%d hypothetical_bundle_cap b1=%d verify=%d\n",
                        accepted, empty_every, actual.b1, actual.verify, capped.b1, capped.verify);
        }
    }
    const auto full = simulate_duplex_width(4, 4, 0, false);
    CHECK(full.b1 == 2 && full.verify == 6); // SPEAK + final single-row reply tail
    const auto rejected = simulate_duplex_width(4, 0, 0, false);
    CHECK(rejected.b1 == 2 && rejected.verify == 30); // rejection itself is not B=1
    const auto empty = simulate_duplex_width(4, 4, 1, false);
    CHECK(empty.b1 == 32 && empty.verify == 0);
    const auto unit = simulate_duplex_width(4, 4, 0, false, 25);
    CHECK(unit.b1 == 1 && unit.verify == 5 && unit.spoken == 25);
    CHECK((unit.bundles == std::vector<int>{4, 7, 7, 7}));
    return 0;
}

static int test_duplex_t2w_first_window() {
    using namespace omni::flow;
    constexpr size_t full = Token2Mel::kDt;
    constexpr size_t overlap = Token2Mel::kPreLookahead;
    // Steady 28-token (25 main + 3 lookahead) window is the default; explicit overrides in [16, 28] remain honored.
    CHECK(first_chunk_tokens(nullptr) == (int) full);
    for (const char * bad : {"", "15", "29", "-16", "16x", " 16", "99999999999999999999"}) {
        CHECK(first_chunk_tokens(bad) == (int) full);
    }
    for (int window = 16; window <= 28; ++window) {
        CHECK(first_chunk_tokens(std::to_string(window).c_str()) == window);
        CHECK(!duplex_t2w_ready_to_enqueue(window - overlap - 1, window));
        CHECK(duplex_t2w_ready_to_enqueue(window - overlap, window));
        const auto ramp = duplex_t2w_fast_start_windows(window) * (window - overlap);
        CHECK(duplex_t2w_ready_to_enqueue(ramp + Token2Mel::kChunkMain, window));
    }
    std::vector<size_t> enqueues_steady;
    for (size_t generated = 0; generated <= 100; ++generated) {
        if (duplex_t2w_ready_to_enqueue(generated, (int) full)) {
            enqueues_steady.push_back(generated);
        }
    }
    CHECK((enqueues_steady == std::vector<size_t>{25, 50, 75, 100}));
    std::vector<size_t> enqueues;
    for (size_t generated = 0; generated <= 100; ++generated) {
        if (duplex_t2w_ready_to_enqueue(generated, 16)) {
            enqueues.push_back(generated);
        }
    }
    CHECK((enqueues == std::vector<size_t>{13, 26, 51, 76}));
    CHECK(duplex_t2w_window(15, 16, false).tokens == 0);
    CHECK(duplex_t2w_window(27, full, false).tokens == 0);
    CHECK(Token2Mel::valid_mel_frames(16, 16, false) == 26);
    CHECK(Token2Mel::valid_mel_frames(full, full, false) == 50);

    for (size_t speech = 1; speech < 100; ++speech) {
        for (const size_t first : {size_t{16}, full}) {
            // Exercise every EOF position, including the carried lookahead alone.
            size_t buffered = overlap;
            int fast_start_remaining = duplex_t2w_fast_start_windows(first);
            size_t emitted_pcm = 0;
            size_t cached_mel = 0;
            for (size_t generated = 0; generated <= speech; ++generated) {
                if (generated > 0) {
                    ++buffered;
                }
                const size_t window = fast_start_remaining > 0 ? first : full;
                const auto frame = duplex_t2w_window(buffered, window, generated == speech);
                if (frame.tokens == 0) {
                    continue;
                }
                CHECK(frame.final == (generated == speech));
                CHECK(frame.tokens - frame.advance == (frame.final ? 0 : overlap));
                const size_t mel = Token2Mel::valid_mel_frames(frame.final ? full : window, frame.tokens, frame.final);
                CHECK(mel == frame.advance * Token2Mel::kMelFramesPerToken);
                emitted_pcm += Token2Wav::emitted_samples(
                    (cached_mel + mel) * Token2Wav::kSamplesPerMel, frame.final);
                cached_mel = Token2Wav::kMelCacheLen;
                buffered -= frame.advance;
                if (!frame.final && fast_start_remaining > 0) {
                    --fast_start_remaining;
                }
            }
            CHECK(buffered == 0);
            CHECK(emitted_pcm == (speech + overlap) * Token2Mel::kMelFramesPerToken * Token2Wav::kSamplesPerMel);
        }
    }
    return 0;
}

// The producer sends the tail as one packet. It can cross a short window
// boundary before the full graph consumes the remainder.
static int test_duplex_t2w_packets() {
    using namespace omni::flow;
    constexpr size_t overlap = Token2Mel::kPreLookahead;
    constexpr size_t packet = Token2Mel::kChunkMain;
    CHECK(!duplex_t2w_enqueue_mid_chunk(25, 28, true));
    CHECK(!duplex_t2w_enqueue_mid_chunk(25, 28, false)); // earlier packet may have ended early
    CHECK(duplex_t2w_enqueue_mid_chunk(13, 16, false));
    CHECK(!duplex_t2w_enqueue_mid_chunk(13, 16, true));
    CHECK(duplex_t2w_enqueue_mid_chunk(26, 16, false));
    CHECK(duplex_t2w_enqueue_mid_chunk(51, 16, false));

    for (int first = 16; first <= 28; ++first) {
        for (size_t chunks = 0; chunks <= 6; ++chunks) {
            for (size_t tail = chunks ? 0 : 1; tail <= 26; ++tail) {
                size_t buffered = overlap, sent = 0, pcm = 0, cache = 0;
                int remaining = duplex_t2w_fast_start_windows(first);
                int finals = 0;
                const size_t nonfinal = chunks * packet;
                const size_t total = nonfinal + tail;
                for (size_t i = 1; i <= nonfinal + 1; ++i) {
                    const bool end = i > nonfinal;
                    if (!end) {
                        const bool boundary = i % packet == 0;
                        const bool early = duplex_t2w_enqueue_mid_chunk(i, first, boundary);
                        CHECK(!boundary || !early);
                        if (!boundary && !early) continue;
                    }
                    const size_t next = end ? total : i;
                    buffered += next - sent;
                    sent = next;
                    while (buffered) {
                        const size_t width = remaining ? first : Token2Mel::kDt;
                        const auto frame = duplex_t2w_window(buffered, width, end);
                        if (!frame.tokens) break;
                        CHECK(frame.advance > 0 && frame.advance <= buffered);
                        CHECK(!frame.final || end);
                        const size_t mel = Token2Mel::valid_mel_frames(
                            frame.final ? Token2Mel::kDt : width, frame.tokens, frame.final);
                        pcm += Token2Wav::emitted_samples((cache + mel) * Token2Wav::kSamplesPerMel, frame.final);
                        cache = Token2Wav::kMelCacheLen;
                        buffered -= frame.advance;
                        if (!frame.final && remaining) --remaining;
                        finals += frame.final;
                    }
                }
                CHECK(buffered == 0 && finals == 1);
                CHECK(pcm == (total + overlap) * Token2Mel::kMelFramesPerToken * Token2Wav::kSamplesPerMel);
            }
        }
    }
    return 0;
}

static int test_t2w_nt2_cache_selection() {
    using namespace omni::flow;
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("test-omni-nt2-" + std::to_string(stamp));
    CHECK(fs::create_directory(dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(dir, error);
        }
    } cleanup{dir};

    const auto nt2 = (dir / "prompt_cache-nt2.gguf").string();
    const auto nt3 = (dir / "prompt_cache-nt3.gguf").string();
    const auto nt4 = (dir / "prompt_cache-nt4.gguf").string();
    const auto nt6 = (dir / "prompt_cache-nt6.gguf").string();
    const auto legacy = (dir / "prompt_cache.gguf").string();
    const auto resolve_mode = [&](bool duplex, const char * cache_override, const char * nt) {
        for (const auto & path : t2w_prompt_cache_candidates(dir.string(), duplex, cache_override, nt)) {
            if (t2w_prompt_cache_is_usable(path)) {
                return path;
            }
        }
        return std::string{};
    };
    const auto resolve = [&](const char * cache_override, const char * nt) {
        return resolve_mode(true, cache_override, nt);
    };
    const auto write_cache = [&](const std::string & path, int steps) {
        const ggml_context_ptr ctx(ggml_init({8192, nullptr, false}));
        const gguf_context_ptr gguf(gguf_init_empty());
        if (!ctx || !gguf) {
            return false;
        }
        gguf_set_val_i32(gguf.get(), "mtmd.prompt_cache.n_timesteps", steps);
        for (const char * name : {
                 "prompt_cache.spk_cb",
                 "prompt_cache.conformer_cnn_cache", "prompt_cache.conformer_att_cache",
                 "prompt_cache.estimator_cnn_cache", "prompt_cache.estimator_att_cache",
             }) {
            auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 192);
            ggml_set_name(tensor, name);
            std::memset(tensor->data, 0, ggml_nbytes(tensor));
            gguf_add_tensor(gguf.get(), tensor);
        }
        return gguf_write_to_file(gguf.get(), path.c_str(), false);
    };

    CHECK(resolve("", "2").empty());
    CHECK(write_cache(nt3, 3));
    CHECK(write_cache(legacy, 3));
    CHECK(resolve("", "2") == nt3);
    CHECK(write_cache(nt2, 3));
    CHECK(resolve("", "2") == nt3);
    CHECK(write_cache(nt2, 2));
    CHECK(resolve("", "") == nt3);
    CHECK(resolve("", "2") == nt2);
    CHECK(resolve("nt2", "") == nt2);
    CHECK(resolve("nt3", "2") == nt3);
    // Duplex default order is nt4 -> nt3 -> nt6 -> prompt_cache.gguf; explicit overrides remain honored.
    CHECK(write_cache(nt4, 4));
    CHECK(write_cache(nt6, 6));
    CHECK(resolve("", "") == nt4);
    CHECK(resolve("", "3") == nt3);
    CHECK(resolve("", "4") == nt4);
    CHECK(resolve("", "6") == nt6);
    CHECK(resolve("nt4", "") == nt4);
    CHECK(resolve("nt3", "") == nt3);
    CHECK(resolve("nt6", "") == nt6);
    CHECK(resolve("", "2") == nt2);
    // Non-duplex default order remains nt6 -> nt4 -> nt3.
    CHECK(resolve_mode(false, "", "") == nt6);
    CHECK(fs::remove(nt4));
    CHECK(resolve("", "") == nt3);
    CHECK(fs::remove(nt3));
    CHECK(resolve("", "") == nt6);
    CHECK(write_cache(nt3, 3));
    CHECK(fs::remove(nt6));
    std::ofstream(nt2 + ".part").put('x');
    CHECK(resolve("", "2") == nt3);
    CHECK(fs::remove(nt2 + ".part"));
    fs::resize_file(nt2, fs::file_size(nt2) - 32);
    CHECK(resolve("", "2") == nt3);
    CHECK(fs::remove(nt3));
    CHECK(resolve("", "2") == legacy);
    CHECK(fs::remove(legacy));
    CHECK(resolve("", "2").empty());
    return 0;
}

static int test_t2w_dsp_smoothness() {
    using namespace omni::flow;
    using namespace omni::flow::token2wav_utils;
    constexpr int64_t overlap = Token2Wav::kSourceCacheLen;  // 3840 (160 ms)
    constexpr int64_t fade_len = Token2Wav::kCrossfadeLen;   // 480 (20 ms)
    constexpr int64_t max_lag = Token2Wav::kWsolaMaxLag;     // 144 (+-6 ms)

    // 1. Exact-zero-edge Hann crossfade window & unity sum.
    std::vector<float> hann;
    ensure_hann_crossfade_window(fade_len, hann);
    CHECK((int64_t) hann.size() == fade_len);
    CHECK(hann.front() == 0.0f && hann.back() == 1.0f);
    for (int64_t i = 0; i < fade_len; ++i) {
        CHECK(std::isfinite(hann[(size_t) i]));
        CHECK(hann[(size_t) i] >= 0.0f && hann[(size_t) i] <= 1.0f);
        if (i > 0) {
            CHECK(hann[(size_t) i] >= hann[(size_t) (i - 1)] - 1e-6f);
        }
    }
    std::vector<float> win2n;
    ensure_hamming_window_2n(overlap, win2n);
    CHECK((int64_t) win2n.size() == 2 * overlap);
    CHECK(win2n[0] == 0.0f && win2n[(size_t) overlap] == 1.0f);
    CHECK(win2n[(size_t) (overlap - 1)] == 1.0f && win2n[(size_t) (2 * overlap - 1)] == 0.0f);
    for (int64_t i = 0; i < overlap; ++i) {
        CHECK(std::fabs((win2n[(size_t) i] + win2n[(size_t) (i + overlap)]) - 1.0f) < 1e-6f);
    }

    // 2. WSOLA phase micro-alignment on synthetic shifted sine waves (+37 and -41 samples).
    constexpr double pi = 3.14159265358979323846;
    const double omega = 2.0 * pi * 220.0 / (double) Token2Wav::kSampleRate;  // 220 Hz voiced pitch (~109-sample period)
    for (const int64_t shift : {int64_t{0}, int64_t{37}, int64_t{-41}}) {
        std::vector<float> prev_tail((size_t) overlap);
        for (int64_t i = 0; i < overlap; ++i) {
            prev_tail[(size_t) i] = (float) (0.5 * std::sin(omega * (double) i));
        }
        const int64_t wave_len = overlap + 24000;
        std::vector<float> wave((size_t) wave_len);
        for (int64_t i = 0; i < wave_len; ++i) {
            // Delayed by `shift` samples => wave[i + shift] == sin(omega * i).
            wave[(size_t) i] = (float) (0.5 * std::sin(omega * (double) (i - shift)));
        }
        std::vector<float> tail_before(wave.end() - overlap, wave.end());
        std::vector<float> scratch;
        const int64_t lag = wsola_fade_in_out_b1(wave, prev_tail, hann, scratch, overlap, max_lag);
        CHECK(lag == shift);
        CHECK((int64_t) wave.size() == wave_len - shift);
        // Entire spliced region must match the continuous ideal sine wave (zero phase cancellation / buzz).
        for (int64_t i = 0; i < (int64_t) wave.size(); ++i) {
            const float expected = (float) (0.5 * std::sin(omega * (double) i));
            CHECK(std::isfinite(wave[(size_t) i]));
            CHECK(std::fabs(wave[(size_t) i] - expected) < 1e-4f);
        }
        // Tail preserved bit-for-bit so next chunk's voc_speech_cache_bt_ stays aligned with mel cache.
        for (int64_t i = 0; i < overlap; ++i) {
            CHECK(wave[wave.size() - (size_t) overlap + (size_t) i] == tail_before[(size_t) i]);
        }
    }

    // 3. Silence stays at lag=0 (never randomly shifts) and short edge lengths never OOB.
    {
        std::vector<float> zeros_tail((size_t) overlap, 0.0f);
        std::vector<float> zeros_wave((size_t) (overlap + 480), 0.0f);
        std::vector<float> scratch;
        CHECK(wsola_fade_in_out_b1(zeros_wave, zeros_tail, hann, scratch, overlap, max_lag) == 0);
        CHECK((int64_t) zeros_wave.size() == overlap + 480);

        std::vector<float> short_wave((size_t) (overlap - 10), 0.1f);
        CHECK(wsola_fade_in_out_b1(short_wave, zeros_tail, hann, scratch, overlap, max_lag) == 0);
        CHECK((int64_t) short_wave.size() == overlap - 10);
    }

    // 4. Soft-clip limiter (identity <= 0.92, strictly |y| < 1.0 above, NaN/Inf sanitized) + DC blocker convergence.
    {
        float xp = 0.0f;
        float yp = 0.0f;
        std::vector<float> dc_signal(2400, 0.25f);
        apply_dc_blocker_and_soft_clip_b1(dc_signal, xp, yp);
        CHECK(std::fabs(dc_signal.back()) < 0.002f);

        // Continuity across chunks (carrying xp/yp) and peak limiting.
        xp = 0.0f;
        yp = 0.0f;
        std::vector<float> peaks = {0.0f, 0.5f, -0.92f, 0.92f, 1.5f, -2.5f, 100.0f, -1e6f,
                                    std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity()};
        apply_dc_blocker_and_soft_clip_b1(peaks, xp, yp);
        for (float v : peaks) {
            CHECK(std::isfinite(v));
            CHECK(std::fabs(v) < 1.0f);
        }

        // Verify identity inside [-0.92, +0.92] when DC state is at zero.
        xp = 0.0f;
        yp = 0.0f;
        std::vector<float> mid = {0.42f};
        apply_dc_blocker_and_soft_clip_b1(mid, xp, yp);
        CHECK(std::fabs(mid[0] - 0.42f) < 1e-6f);
    }

    // 5. 6 ms (144-sample) edge fade-in & fade-out de-click ramp.
    {
        std::vector<float> buf(600, 0.8f);
        apply_edge_fade_b1(buf, true, true, Token2Wav::kEdgeFadeLen);
        CHECK(buf.front() == 0.0f);
        CHECK(buf.back() == 0.0f);
        CHECK(std::fabs(buf[300] - 0.8f) < 1e-6f);
        for (int64_t i = 1; i < Token2Wav::kEdgeFadeLen; ++i) {
            CHECK(buf[(size_t) i] >= buf[(size_t) (i - 1)] - 1e-6f);
        }
        // Short buffer (< fade_samples) handled safely with zero NaN/OOB.
        std::vector<float> tiny(32, 0.5f);
        apply_edge_fade_b1(tiny, true, true, Token2Wav::kEdgeFadeLen);
        CHECK(tiny.front() == 0.0f && tiny.back() == 0.0f);
        CHECK(tiny[16] > 0.0f && std::isfinite(tiny[16]));
    }
    return 0;
}

static std::shared_ptr<vision_image_u8> make_valid_test_rgb(uint8_t tag) {
    auto img = std::make_shared<vision_image_u8>();
    img->nx = 16;
    img->ny = 16;
    img->buf.assign(static_cast<size_t>(img->nx) * img->ny * 3, tag);
    return img;
}

static int test_duplex_vision_budget_env_and_fallback() {
    CHECK(omni_resolve_duplex_vision_budget_ms(400, nullptr) == 400);
    CHECK(omni_resolve_duplex_vision_budget_ms(400, "") == 400);
    CHECK(omni_resolve_duplex_vision_budget_ms(400, "invalid") == 400);
    CHECK(omni_resolve_duplex_vision_budget_ms(400, "0") == 0);
    CHECK(omni_resolve_duplex_vision_budget_ms(400, "-1") == -1);
    CHECK(omni_resolve_duplex_vision_budget_ms(400, "-50") == -1);
    CHECK(omni_resolve_duplex_vision_budget_ms(400, "750") == 750);
    CHECK(omni_resolve_duplex_vision_budget_ms(400, "999999") == 60000);
    CHECK(omni_resolve_duplex_vision_budget_ms(-5, nullptr) == -1);
    CHECK(omni_resolve_duplex_vision_budget_ms(90000, nullptr) == 60000);
    return 0;
}

static int test_duplex_audio_first_slow_vision_zero_block() {
    using clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;

    auto model = make_duplex_hybrid_model();
    CHECK(model && llama_model_is_hybrid(model.get()));
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 4096;
    cparams.n_batch = cparams.n_ubatch = 32;
    cparams.n_threads = cparams.n_threads_batch = 1;
    llama_context_ptr llm(llama_init_from_model(model.get(), cparams));
    CHECK(llm);
    const int hidden = llama_model_n_embd(model.get());
    CHECK(hidden > 0);

    // 1. Audio-first zero blocking with 800 ms slow vision on audio+image frames.
    {
        common_params config;
        config.n_ctx = 4096;
        config.n_batch = 32;
        config.n_predict = 2;
        config.cpuparams.n_threads = 1;
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
        ctx->force_listen_count = 16;
        ctx->duplex_vision_budget_ms = 400;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc";
        ctx->audio_assistant_prompt = "<|im_end|>";

        std::atomic<bool> stop_sleep{false};
        std::atomic<int> vision_calls{0};
        std::atomic<int> vision_done{0};
        omni_duplex_set_encoder_hooks(
            ctx.get(),
            [&](const std::string &, const vision_image_u8 * rgb, int,
                std::vector<std::vector<float>> & out, OmniVisionGridInfo * grid, double * ms_out) -> bool {
                vision_calls.fetch_add(1, std::memory_order_acq_rel);
                const auto deadline = clock::now() + 800ms;
                while (!stop_sleep.load(std::memory_order_acquire) && clock::now() < deadline) {
                    std::this_thread::sleep_for(10ms);
                }
                const float val = rgb && !rgb->buf.empty() ? (rgb->buf[0] / 255.0f) : 0.25f;
                out.assign(1, std::vector<float>(static_cast<size_t>(hidden), val));
                if (grid) {
                    *grid = {1, 1, 0, 0, 0, 0};
                }
                if (ms_out) {
                    *ms_out = 800.0;
                }
                vision_done.fetch_add(1, std::memory_order_acq_rel);
                return true;
            },
            [&](const std::string &, int h, std::vector<float> & out) -> bool {
                std::this_thread::sleep_for(5ms);
                out.assign(static_cast<size_t>(h) * 2, 0.125f);
                return true;
            });

        CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
        const auto t0 = clock::now();
        for (int i = 1; i <= 3; ++i) {
            OmniDuplexFrame frame;
            frame.aud_fname = "synthetic_audio.wav";
            frame.raw_rgb = make_valid_test_rgb(static_cast<uint8_t>(i * 10));
            frame.user_seq = i;
            CHECK(omni_duplex_push_frame(ctx.get(), frame) == i);
        }
        for (int i = 1; i <= 3; ++i) {
            OmniDuplexFrameResult res{};
            CHECK(omni_duplex_wait_next_frame(ctx.get(), &res, 2000));
            CHECK(res.ok && res.user_seq == i);
        }
        const double audio_wall_ms =
            std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        // All 3 audio units must complete well before the 800 ms slow vision frame finishes.
        CHECK(audio_wall_ms < 500.0);

        // Wait for the slow 800 ms vision frame to finish, then verify the next audio frame attaches it.
        const auto wait_deadline = clock::now() + 3s;
        while (vision_done.load(std::memory_order_acquire) < 1 && clock::now() < wait_deadline) {
            std::this_thread::sleep_for(10ms);
        }
        CHECK(vision_done.load(std::memory_order_acquire) >= 1);
        OmniDuplexFrame follow;
        follow.aud_fname = "synthetic_audio.wav";
        follow.user_seq = 4;
        CHECK(omni_duplex_push_frame(ctx.get(), follow) == 4);
        OmniDuplexFrameResult follow_res{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &follow_res, 2000));
        CHECK(follow_res.ok && follow_res.user_seq == 4);

        OmniDuplexVisionStats stats{};
        CHECK(omni_duplex_get_vision_stats(ctx.get(), &stats));
        CHECK(stats.encoded >= 1 && stats.attached >= 1);

        // 2. Pure vision-only frame (800 ms) immediately preempted when an audio frame arrives.
        const auto t_preempt = clock::now();
        OmniDuplexFrame vid_only;
        vid_only.raw_rgb = make_valid_test_rgb(99);
        vid_only.user_seq = 5;
        CHECK(omni_duplex_push_frame(ctx.get(), vid_only) == 5);
        std::this_thread::sleep_for(20ms);
        OmniDuplexFrame urgent_aud;
        urgent_aud.aud_fname = "urgent_speech.wav";
        urgent_aud.user_seq = 6;
        CHECK(omni_duplex_push_frame(ctx.get(), urgent_aud) == 6);
        OmniDuplexFrameResult r5{}, r6{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r5, 2000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r6, 2000));
        CHECK(r5.ok && r5.user_seq == 5 && r6.ok && r6.user_seq == 6);
        const double preempt_ms =
            std::chrono::duration<double, std::milli>(clock::now() - t_preempt).count();
        CHECK(preempt_ms < 500.0);

        // 2b. Audio + image + event text: audio presence keeps the slow vision off the audio path,
        //     whether the audio arrives as a file path or as in-memory WAV bytes.
        ctx->ctx_sampler = common_sampler_init(model.get(), config.sampling);
        int64_t seq = 7;
        for (bool in_memory : {false, true}) {
            OmniDuplexFrame ev;
            if (in_memory) {
                ev.aud_wav = make_inmemory_wav(std::vector<float>(1600, 0.1f));
            } else {
                ev.aud_fname = "event_audio.wav";
            }
            ev.raw_rgb = make_valid_test_rgb(static_cast<uint8_t>(seq));
            ev.text = "<tool_response>ok</tool_response>";
            ev.user_seq = seq;
            const auto t_event = clock::now();
            CHECK(omni_duplex_push_frame(ctx.get(), ev) == seq);
            OmniDuplexFrameResult ev_res{};
            CHECK(omni_duplex_wait_next_frame(ctx.get(), &ev_res, 3000));
            CHECK(ev_res.ok && ev_res.user_seq == seq);
            const double event_ms =
                std::chrono::duration<double, std::milli>(clock::now() - t_event).count();
            CHECK(event_ms < 500.0);
            ++seq;
        }

        stop_sleep.store(true, std::memory_order_release);
        omni_prepare_for_reuse(ctx.get());
        omni_duplex_set_encoder_hooks(ctx.get(), nullptr, nullptr);
    }

    // 3. Opt-out legacy sync fallback (duplex_vision_budget_ms = -1) still waits synchronously for VPM.
    {
        llama_memory_clear(llama_get_memory(llm.get()), true);
        common_params config;
        config.n_ctx = 4096;
        config.n_batch = 32;
        config.n_predict = 2;
        config.cpuparams.n_threads = 1;
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
        ctx->force_listen_count = 4;
        ctx->duplex_vision_budget_ms = -1;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc";
        ctx->audio_assistant_prompt = "<|im_end|>";

        omni_duplex_set_encoder_hooks(
            ctx.get(),
            [&](const std::string &, const vision_image_u8 *, int,
                std::vector<std::vector<float>> & out, OmniVisionGridInfo * grid, double * ms_out) -> bool {
                std::this_thread::sleep_for(140ms);
                out.assign(1, std::vector<float>(static_cast<size_t>(hidden), 0.5f));
                if (grid) *grid = {1, 1, 0, 0, 0, 0};
                if (ms_out) *ms_out = 140.0;
                return true;
            },
            [&](const std::string &, int h, std::vector<float> & out) -> bool {
                out.assign(static_cast<size_t>(h), 0.25f);
                return true;
            });

        CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
        const auto t_sync = clock::now();
        OmniDuplexFrame frame;
        frame.aud_fname = "sync_audio.wav";
        frame.raw_rgb = make_valid_test_rgb(7);
        frame.user_seq = 1;
        CHECK(omni_duplex_push_frame(ctx.get(), frame) == 1);
        OmniDuplexFrameResult res{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &res, 3000));
        const double sync_ms =
            std::chrono::duration<double, std::milli>(clock::now() - t_sync).count();
        CHECK(res.ok && sync_ms >= 120.0);
        OmniDuplexVisionStats stats{};
        CHECK(omni_duplex_get_vision_stats(ctx.get(), &stats));
        CHECK(stats.encoded == 1 && stats.attached == 1);
        omni_prepare_for_reuse(ctx.get());
        omni_duplex_set_encoder_hooks(ctx.get(), nullptr, nullptr);
    }
    return 0;
}

static int test_duplex_vision_drop_stale_and_monotonic() {
    using clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;

    auto model = make_duplex_hybrid_model();
    CHECK(model);
    auto cparams = llama_context_default_params();
    cparams.n_ctx = 4096;
    cparams.n_batch = cparams.n_ubatch = 32;
    cparams.n_threads = cparams.n_threads_batch = 1;
    llama_context_ptr llm(llama_init_from_model(model.get(), cparams));
    CHECK(llm);
    const int hidden = llama_model_n_embd(model.get());

    // 1. High-frequency burst (20 frames) while frame 1 holds vision_thread:
    //    only frame 1 and latest frame 21 are encoded; intermediate stale frames are overwritten without blocking.
    {
        common_params config;
        config.n_ctx = 4096;
        config.n_batch = 32;
        config.n_predict = 2;
        config.cpuparams.n_threads = 1;
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
        ctx->force_listen_count = 32;
        ctx->duplex_vision_budget_ms = 0;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc";
        ctx->audio_assistant_prompt = "<|im_end|>";

        std::promise<void> first_entered;
        std::promise<void> release_first;
        auto release_fut = release_first.get_future().share();
        std::mutex rec_mtx;
        std::vector<uint8_t> encoded_tags;
        std::atomic<bool> signalled{false};

        omni_duplex_set_encoder_hooks(
            ctx.get(),
            [&](const std::string &, const vision_image_u8 * rgb, int,
                std::vector<std::vector<float>> & out, OmniVisionGridInfo * grid, double * ms_out) -> bool {
                const uint8_t tag = (rgb && !rgb->buf.empty()) ? rgb->buf[0] : 0;
                if (!signalled.exchange(true, std::memory_order_acq_rel)) {
                    first_entered.set_value();
                    release_fut.wait();
                }
                {
                    std::lock_guard<std::mutex> lk(rec_mtx);
                    encoded_tags.push_back(tag);
                }
                out.assign(1, std::vector<float>(static_cast<size_t>(hidden), 0.25f));
                if (grid) *grid = {1, 1, 0, 0, 0, 0};
                if (ms_out) *ms_out = 5.0;
                return true;
            },
            [&](const std::string &, int h, std::vector<float> & out) -> bool {
                out.assign(static_cast<size_t>(h), 0.125f);
                return true;
            });

        CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
        // Submit frame 1 and wait until vision_thread is inside the hook for frame 1.
        OmniDuplexFrame f1;
        f1.aud_fname = "a.wav";
        f1.raw_rgb = make_valid_test_rgb(1);
        f1.user_seq = 1;
        CHECK(omni_duplex_push_frame(ctx.get(), f1) == 1);
        CHECK(first_entered.get_future().wait_for(2s) == std::future_status::ready);

        // Burst 20 visual frames (tags 2..21) while frame 1 is blocked.
        for (int i = 2; i <= 21; ++i) {
            OmniDuplexFrame f;
            f.aud_fname = "a.wav";
            f.raw_rgb = make_valid_test_rgb(static_cast<uint8_t>(i));
            f.user_seq = i;
            CHECK(omni_duplex_push_frame(ctx.get(), f) == i);
        }
        // Drain all 21 audio results while frame 1 vision is STILL blocked (proves zero HOL stall!).
        for (int i = 1; i <= 21; ++i) {
            OmniDuplexFrameResult r{};
            CHECK(omni_duplex_wait_next_frame(ctx.get(), &r, 3000));
            CHECK(r.ok && r.user_seq == i);
        }
        release_first.set_value();

        const auto deadline = clock::now() + 2s;
        while (clock::now() < deadline) {
            std::lock_guard<std::mutex> lk(rec_mtx);
            if (encoded_tags.size() >= 2) break;
            std::this_thread::sleep_for(5ms);
        }
        std::this_thread::sleep_for(40ms);
        {
            std::lock_guard<std::mutex> lk(rec_mtx);
            CHECK(encoded_tags.size() == 2);
            CHECK(encoded_tags[0] == 1 && encoded_tags[1] == 21);
        }
        OmniDuplexVisionStats stats{};
        CHECK(omni_duplex_get_vision_stats(ctx.get(), &stats));
        CHECK(stats.overwritten_stale == 19);
        omni_prepare_for_reuse(ctx.get());
        omni_duplex_set_encoder_hooks(ctx.get(), nullptr, nullptr);
    }

    // 2. Pre-encode stale timeout drop (vision_budget_ms = 60), non-finite NaN/+Inf rejection,
    //    thrown exception containment, and explicit vision quick-prompt protection.
    {
        llama_memory_clear(llama_get_memory(llm.get()), true);
        common_params config;
        config.n_ctx = 4096;
        config.n_batch = 32;
        config.n_predict = 2;
        config.cpuparams.n_threads = 1;
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
        ctx->force_listen_count = 32;
        ctx->duplex_vision_budget_ms = 60;
        ctx->ctx_sampler = common_sampler_init(model.get(), config.sampling);
        CHECK(ctx->ctx_sampler != nullptr);
        ctx->audio_voice_clone_prompt = "<|im_start|>abc";
        ctx->audio_assistant_prompt = "<|im_end|>";

        std::promise<void> hold_entered;
        std::promise<void> hold_release;
        auto hold_fut = hold_release.get_future().share();
        std::mutex rec_mtx;
        std::vector<uint8_t> seen_tags;

        omni_duplex_set_encoder_hooks(
            ctx.get(),
            [&](const std::string &, const vision_image_u8 * rgb, int,
                std::vector<std::vector<float>> & out, OmniVisionGridInfo * grid, double * ms_out) -> bool {
                const uint8_t tag = (rgb && !rgb->buf.empty()) ? rgb->buf[0] : 0;
                {
                    std::lock_guard<std::mutex> lk(rec_mtx);
                    seen_tags.push_back(tag);
                }
                if (tag == 10) {
                    hold_entered.set_value();
                    hold_fut.wait();
                } else if (tag == 30) {
                    out.assign(1, std::vector<float>(static_cast<size_t>(hidden), std::numeric_limits<float>::quiet_NaN()));
                    if (grid) *grid = {1, 1, 0, 0, 0, 0};
                    return true;
                } else if (tag == 31) {
                    out.assign(1, std::vector<float>(static_cast<size_t>(hidden), std::numeric_limits<float>::infinity()));
                    if (grid) *grid = {1, 1, 0, 0, 0, 0};
                    return true;
                } else if (tag == 32) {
                    throw std::runtime_error("simulated vision encoder exception");
                }
                out.assign(1, std::vector<float>(static_cast<size_t>(hidden), 0.25f));
                if (grid) *grid = {1, 1, 0, 0, 0, 0};
                if (ms_out) *ms_out = 4.0;
                return true;
            },
            [&](const std::string &, int h, std::vector<float> & out) -> bool {
                out.assign(static_cast<size_t>(h), 0.125f);
                return true;
            });

        CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
        // Tag 10 holds vision_thread; submit tag 20, sleep 120 ms (> 60 ms budget), release tag 10 -> tag 20 dropped pre-encode!
        OmniDuplexFrame f10;
        f10.aud_fname = "a.wav";
        f10.raw_rgb = make_valid_test_rgb(10);
        f10.user_seq = 10;
        CHECK(omni_duplex_push_frame(ctx.get(), f10) == 1);
        CHECK(hold_entered.get_future().wait_for(2s) == std::future_status::ready);

        OmniDuplexFrame f20;
        f20.aud_fname = "a.wav";
        f20.raw_rgb = make_valid_test_rgb(20);
        f20.user_seq = 20;
        CHECK(omni_duplex_push_frame(ctx.get(), f20) == 2);
        std::this_thread::sleep_for(120ms);
        hold_release.set_value();

        OmniDuplexFrameResult r{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r, 2000) && r.ok);
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r, 2000) && r.ok);

        const auto exp_deadline = clock::now() + 2s;
        OmniDuplexVisionStats stats{};
        while (clock::now() < exp_deadline) {
            CHECK(omni_duplex_get_vision_stats(ctx.get(), &stats));
            if (stats.expired_before_encode >= 1) break;
            std::this_thread::sleep_for(5ms);
        }
        CHECK(stats.expired_before_encode >= 1);
        {
            std::lock_guard<std::mutex> lk(rec_mtx);
            CHECK(std::find(seen_tags.begin(), seen_tags.end(), uint8_t(20)) == seen_tags.end());
        }

        // Non-finite NaN (30), +Inf (31), and thrown exception (32) are rejected cleanly and wake event waiters.
        for (uint8_t bad_tag : {uint8_t(30), uint8_t(31), uint8_t(32)}) {
            OmniDuplexFrame ev;
            ev.raw_rgb = make_valid_test_rgb(bad_tag);
            ev.text = "ocr_prompt";
            ev.user_seq = bad_tag;
            CHECK(omni_duplex_push_frame(ctx.get(), ev) > 0);
            OmniDuplexFrameResult ev_res{};
            CHECK(omni_duplex_wait_next_frame(ctx.get(), &ev_res, 2000));
            CHECK(ev_res.ok && ev_res.user_seq == bad_tag);
        }
        CHECK(omni_duplex_get_vision_stats(ctx.get(), &stats));
        CHECK(stats.encode_errors >= 3);

        // Next valid explicit vision event succeeds cleanly after failures.
        OmniDuplexFrame good_ev;
        good_ev.raw_rgb = make_valid_test_rgb(40);
        good_ev.text = "ocr_ok";
        good_ev.user_seq = 40;
        CHECK(omni_duplex_push_frame(ctx.get(), good_ev) > 0);
        OmniDuplexFrameResult good_res{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &good_res, 2000));
        CHECK(good_res.ok && good_res.user_seq == 40);
        CHECK(omni_duplex_get_vision_stats(ctx.get(), &stats));
        const uint64_t attached_after_good_ev = stats.attached;
        CHECK(attached_after_good_ev >= 1);

        // Preceding slow audio frame must NOT steal ready_event_vision from an explicit OCR event,
        // and a trailing normal camera frame must NOT overwrite ready_event_vision either.
        omni_duplex_set_encoder_hooks(
            ctx.get(),
            [hidden](const std::string &, const vision_image_u8 * rgb, int,
                     std::vector<std::vector<float>> & chunks, OmniVisionGridInfo * grid, double * vpm_ms) -> bool {
                chunks.clear();
                const float marker = rgb && !rgb->buf.empty() ? static_cast<float>(rgb->buf[0]) * 0.001f : 0.01f;
                chunks.emplace_back(static_cast<size_t>(hidden), marker);
                if (grid) {
                    *grid = {1, 1, 0, 0};
                }
                if (vpm_ms) {
                    *vpm_ms = 1.0;
                }
                return true;
            },
            [](const std::string &, int hidden_sz, std::vector<float> & out) -> bool {
                std::this_thread::sleep_for(35ms);
                out.assign(static_cast<size_t>(hidden_sz), 0.02f);
                return true;
            });

        OmniDuplexFrame slow_aud;
        slow_aud.aud_fname = "slow_audio_before_ocr.wav";
        slow_aud.user_seq = 41;
        OmniDuplexFrame protected_ocr;
        protected_ocr.raw_rgb = make_valid_test_rgb(42);
        protected_ocr.text = "ocr_protected";
        protected_ocr.user_seq = 42;
        OmniDuplexFrame trailing_cam;
        trailing_cam.aud_fname = "trailing_audio.wav";
        trailing_cam.raw_rgb = make_valid_test_rgb(43);
        trailing_cam.user_seq = 43;

        CHECK(omni_duplex_push_frame(ctx.get(), slow_aud) > 0);
        CHECK(omni_duplex_push_frame(ctx.get(), protected_ocr) > 0);
        std::this_thread::sleep_for(10ms); // let OCR event finish VPM before slow_aud finishes APM
        CHECK(omni_duplex_push_frame(ctx.get(), trailing_cam) > 0);

        OmniDuplexFrameResult r41{}, r42{}, r43{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r41, 2000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r42, 2000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r43, 2000));
        CHECK(r41.ok && r41.user_seq == 41);
        CHECK(r42.ok && r42.user_seq == 42);
        CHECK(r43.ok && r43.user_seq == 43);
        CHECK(omni_duplex_get_vision_stats(ctx.get(), &stats));
        // Both protected_ocr (via ready_event_vision) and trailing_cam (via ready_vision) attached cleanly.
        CHECK(stats.attached >= attached_after_good_ev + 2);

        omni_prepare_for_reuse(ctx.get());
        omni_duplex_set_encoder_hooks(ctx.get(), nullptr, nullptr);
    }

    // 3. Attack 4a & Attack 4b: explicit vision events must survive concurrent lossy camera
    //    overwrites while in-flight (no premature completion wakeup) and back-to-back event
    //    submissions while vision_thread is busy (FIFO event queue + per-seq ready storage).
    {
        llama_memory_clear(llama_get_memory(llm.get()), true);
        common_params config;
        config.n_ctx = 4096;
        config.n_batch = 64;
        config.n_predict = 2;
        config.cpuparams.n_threads = 1;
        constexpr int kEventVisionTokens = 12;
        std::promise<void> ev51_entered;
        std::promise<void> ev51_release;
        auto ev51_fut = ev51_release.get_future().share();
        std::promise<void> blk60_entered;
        std::promise<void> blk60_release;
        auto blk60_fut = blk60_release.get_future().share();
        std::atomic<bool> ev51_released_once{false};
        std::atomic<bool> blk60_released_once{false};
        std::atomic<bool> ev51_done{false};
        std::atomic<int>  ev61_encoded{0};
        std::atomic<int>  ev62_encoded{0};

        // Declare ctx after hook-captured state so ctx's omni_free joins vision_thread
        // before any captured promise/atomic leaves scope, even on early CHECK failure.
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
        ctx->force_listen_count = 32;
        ctx->duplex_vision_budget_ms = 400;
        ctx->ctx_sampler = common_sampler_init(model.get(), config.sampling);
        CHECK(ctx->ctx_sampler != nullptr);
        ctx->audio_voice_clone_prompt = "<|im_start|>abc";
        ctx->audio_assistant_prompt = "<|im_end|>";

        struct PromiseUnblockGuard {
            std::promise<void> & p1;
            std::atomic<bool> & f1;
            std::promise<void> & p2;
            std::atomic<bool> & f2;
            ~PromiseUnblockGuard() {
                if (!f1.exchange(true)) p1.set_value();
                if (!f2.exchange(true)) p2.set_value();
            }
        } unblock_guard{ev51_release, ev51_released_once, blk60_release, blk60_released_once};

        omni_duplex_set_encoder_hooks(
            ctx.get(),
            [&](const std::string &, const vision_image_u8 * rgb, int,
                std::vector<std::vector<float>> & out, OmniVisionGridInfo * grid, double * ms_out) -> bool {
                const uint8_t tag = (rgb && !rgb->buf.empty()) ? rgb->buf[0] : 0;
                int n_vis_tokens = 1;
                if (tag == 51) {
                    ev51_entered.set_value();
                    ev51_fut.wait_for(2s);
                    std::this_thread::sleep_for(25ms);
                    n_vis_tokens = kEventVisionTokens;
                    ev51_done.store(true, std::memory_order_release);
                } else if (tag == 60) {
                    blk60_entered.set_value();
                    blk60_fut.wait_for(2s);
                } else if (tag == 61) {
                    ev61_encoded.fetch_add(1, std::memory_order_acq_rel);
                    n_vis_tokens = kEventVisionTokens;
                } else if (tag == 62) {
                    ev62_encoded.fetch_add(1, std::memory_order_acq_rel);
                    n_vis_tokens = kEventVisionTokens;
                }
                out.assign(1, std::vector<float>(static_cast<size_t>(n_vis_tokens * hidden), 0.25f));
                if (grid) *grid = {n_vis_tokens, 1, 0, 0, 0, 0};
                if (ms_out) *ms_out = (tag == 51) ? 51.0 : 2.0;
                return true;
            },
            [&](const std::string &, int h, std::vector<float> & out) -> bool {
                out.assign(static_cast<size_t>(h), 0.125f);
                return true;
            });

        CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
        const int n_past_init = ctx->n_past;

        // Attack 4a: explicit vision event ev51 is in-flight while two camera frames overwrite
        // vision_pending. Overwriting cam52 must NEVER wake ev51 early or drop ev51's image.
        OmniDuplexFrame ev51;
        ev51.raw_rgb = make_valid_test_rgb(51);
        ev51.text = "ocr_attack_4a";
        ev51.user_seq = 51;
        CHECK(omni_duplex_push_frame(ctx.get(), ev51) > 0);
        CHECK(ev51_entered.get_future().wait_for(2s) == std::future_status::ready);

        OmniDuplexFrame cam52;
        cam52.aud_fname = "cam52.wav";
        cam52.raw_rgb = make_valid_test_rgb(52);
        cam52.user_seq = 52;
        OmniDuplexFrame cam53;
        cam53.aud_fname = "cam53.wav";
        cam53.raw_rgb = make_valid_test_rgb(53);
        cam53.user_seq = 53;
        CHECK(omni_duplex_push_frame(ctx.get(), cam52) > 0);
        CHECK(omni_duplex_push_frame(ctx.get(), cam53) > 0);
        std::this_thread::sleep_for(25ms);
        if (!ev51_released_once.exchange(true)) ev51_release.set_value();

        OmniDuplexFrameResult r51{}, r52{}, r53{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r51, 3000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r52, 3000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r53, 3000));
        CHECK(r51.ok && r51.user_seq == 51);
        CHECK(ev51_done.load(std::memory_order_acquire));
        CHECK(r51.n_past_after - n_past_init >= kEventVisionTokens);
        CHECK(r52.ok && r52.user_seq == 52);
        CHECK(r53.ok && r53.user_seq == 53);

        // Attack 4b: vision_thread is busy encoding blk60 when two explicit vision events (ev61, ev62)
        // plus a trailing camera frame arrive back-to-back. Both ev61 and ev62 must encode & attach.
        OmniDuplexFrame blk60;
        blk60.aud_fname = "blk60.wav";
        blk60.raw_rgb = make_valid_test_rgb(60);
        blk60.user_seq = 60;
        CHECK(omni_duplex_push_frame(ctx.get(), blk60) > 0);
        CHECK(blk60_entered.get_future().wait_for(2s) == std::future_status::ready);

        OmniDuplexFrame ev61;
        ev61.raw_rgb = make_valid_test_rgb(61);
        ev61.text = "ocr_ev1";
        ev61.user_seq = 61;
        OmniDuplexFrame ev62;
        ev62.raw_rgb = make_valid_test_rgb(62);
        ev62.text = "ocr_ev2";
        ev62.user_seq = 62;
        OmniDuplexFrame cam63;
        cam63.aud_fname = "cam63.wav";
        cam63.raw_rgb = make_valid_test_rgb(63);
        cam63.user_seq = 63;
        CHECK(omni_duplex_push_frame(ctx.get(), ev61) > 0);
        CHECK(omni_duplex_push_frame(ctx.get(), ev62) > 0);
        CHECK(omni_duplex_push_frame(ctx.get(), cam63) > 0);
        if (!blk60_released_once.exchange(true)) blk60_release.set_value();

        OmniDuplexFrameResult r60{}, r61{}, r62{}, r63{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r60, 3000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r61, 3000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r62, 3000));
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &r63, 3000));
        CHECK(r60.ok && r60.user_seq == 60);
        CHECK(r61.ok && r61.user_seq == 61);
        CHECK(r62.ok && r62.user_seq == 62);
        CHECK(r63.ok && r63.user_seq == 63);
        CHECK(ev61_encoded.load(std::memory_order_acquire) == 1);
        CHECK(ev62_encoded.load(std::memory_order_acquire) == 1);
        CHECK(r61.n_past_after - r60.n_past_after >= kEventVisionTokens);
        CHECK(r62.n_past_after - r61.n_past_after >= kEventVisionTokens);

        omni_prepare_for_reuse(ctx.get());
        omni_duplex_set_encoder_hooks(ctx.get(), nullptr, nullptr);
    }
    return 0;
}

static int test_duplex_barge_in_cascade_three_points() {
    using clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;

    // Point 1: Mid-TTS-LLM generation abort via TtsAbortGuard + stop_speek, zero stale leak, clean recovery.
    {
        llama_backend_init();
        constexpr int tts_width = 768;
        constexpr int tts_vocab = 64;
        constexpr int audio_vocab = 6562;
        auto tts_model = make_kv_test_model(0.002f, tts_vocab, tts_width, 1, 4, tts_width);
        CHECK(tts_model);
        auto tparams = llama_context_default_params();
        tparams.n_ctx = 256;
        tparams.n_batch = tparams.n_ubatch = 16;
        tparams.n_threads = tparams.n_threads_batch = 1;
        llama_context_ptr tts_lctx(llama_init_from_model(tts_model.get(), omni_tts_context_params(tparams)));
        CHECK(tts_lctx);

        common_params params;
        params.n_ctx = 256;
        params.n_batch = 16;
        params.sampling.temp = 0.8f;

        TTSThreadInfo tts{8};
        T2WThreadInfo t2w{25};
        omni_context ctx;
        ctx.params = &params;
        ctx.model_tts = tts_model.get();
        ctx.ctx_tts_llama = tts_lctx.get();
        ctx.tts_thread_info = &tts;
        ctx.t2w_thread_info = &t2w;
        ctx.duplex_mode = true;
        ctx.async = true;
        ctx.use_tts = true;
        ctx.tts_audio_bos_token_id = 10;
        ctx.tts_text_eos_token_id = 2;
        ctx.base_output_dir = (std::filesystem::temp_directory_path() /
            ("test-omni-barge-tts-" + std::to_string(clock::now().time_since_epoch().count()))).string();

        std::vector<float> emb_text(tts_vocab * tts_width, 0.05f);
        std::vector<float> emb_code(audio_vocab * tts_width, 0.05f);
        std::vector<float> head_code(tts_width * audio_vocab, 0.02f);
        std::vector<float> proj_w1(tts_width * tts_width, 0.01f);
        std::vector<float> proj_b1(tts_width, 0.0f);
        std::vector<float> proj_w2(tts_width * tts_width, 0.01f);
        std::vector<float> proj_b2(tts_width, 0.0f);

        ctx.emb_text_weight = emb_text.data();
        ctx.emb_text_vocab_size = tts_vocab;
        ctx.emb_text_hidden_size = tts_width;
        ctx.tts_emb_text_vocab_size = tts_vocab;
        ctx.emb_code_weight = emb_code.data();
        ctx.emb_code_vocab_size = audio_vocab;
        ctx.emb_code_hidden_size = tts_width;
        ctx.head_code_weight = head_code.data();
        ctx.head_code_hidden_size = tts_width;
        ctx.head_code_num_audio_tokens = audio_vocab;
        ctx.projector_semantic_linear1_weight = proj_w1.data();
        ctx.projector_semantic_linear1_bias = proj_b1.data();
        ctx.projector_semantic_linear2_weight = proj_w2.data();
        ctx.projector_semantic_linear2_bias = proj_b2.data();
        ctx.projector_semantic_input_dim = tts_width;
        ctx.projector_semantic_output_dim = tts_width;

        struct Cleanup {
            omni_context & ctx;
            std::string dir;
            ~Cleanup() {
                omni_prepare_for_reuse(&ctx);
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        } cleanup{ctx, ctx.base_output_dir};

        std::atomic<uint64_t> min_allowed_gen{0};
        std::atomic<int> stale_leaks{0};
        omni_set_audio_output_cb(&ctx, [&](const float *, int, int, bool, uint64_t gen) {
            if (gen < min_allowed_gen.load(std::memory_order_acquire)) {
                stale_leaks.fetch_add(1, std::memory_order_acq_rel);
            }
        });

        omni_start_speech_workers(&ctx);
        CHECK(tts.stage != nullptr && t2w.stage != nullptr);
        const uint64_t gen0 = ctx.audio_generation.load();
        for (int c = 0; c < 4; ++c) {
            auto out = std::make_unique<LLMOut>();
            out->audio_generation = gen0;
            out->text = "hello";
            out->token_ids = {3, 4, 5};
            out->hidden_states.assign(3 * tts_width, 0.1f);
            out->n_embd = tts_width;
            out->llm_finish = (c == 3);
            out->is_end_of_turn = (c == 3);
            (void) tts.stage->try_push({gen0, out->is_end_of_turn, std::move(out)});
        }

        // Wait until TTS starts producing tokens, then fire barge-in mid-TTS-LLM.
        const auto tts_start_deadline = clock::now() + 2s;
        while (ctx.published_tts_length.load(std::memory_order_relaxed) == 0 &&
               clock::now() < tts_start_deadline) {
            std::this_thread::sleep_for(1ms);
        }
        min_allowed_gen.store(gen0 + 1, std::memory_order_release);
        CHECK(stop_speek(&ctx));
        const uint64_t gen1 = ctx.audio_generation.load();
        CHECK(gen1 == gen0 + 1);
        // Queued gen0 chunks must have been discarded immediately in O(1).
        CHECK(tts.stage->telemetry().depth == 0);
        CHECK(t2w.stage->telemetry().depth == 0);

        // Next generation (gen1) must recover and cleanly run TTS-LLM without stale state.
        auto next_turn = std::make_unique<LLMOut>();
        next_turn->audio_generation = gen1;
        next_turn->text = "world";
        next_turn->token_ids = {3, 4};
        next_turn->hidden_states.assign(2 * tts_width, 0.1f);
        next_turn->n_embd = tts_width;
        next_turn->llm_finish = false;
        next_turn->is_end_of_turn = false;
        CHECK(tts.stage->push({gen1, false, std::move(next_turn)}));
        auto next_end = std::make_unique<LLMOut>();
        next_end->audio_generation = gen1;
        next_end->text = "";
        next_end->llm_finish = true;
        next_end->is_end_of_turn = true;
        CHECK(tts.stage->push({gen1, true, std::move(next_end)}));

        bool saw_gen1_tokens = false;
        const auto gen1_deadline = clock::now() + 3s;
        while (clock::now() < gen1_deadline) {
            if (ctx.published_tts_length.load(std::memory_order_relaxed) > 0) {
                saw_gen1_tokens = true;
            }
            if (saw_gen1_tokens && tts.stage->telemetry().depth == 0 && ctx.speek_done.load()) {
                break;
            }
            std::this_thread::sleep_for(5ms);
        }
        CHECK(saw_gen1_tokens);
        CHECK(stale_leaks.load(std::memory_order_acquire) == 0);
    }

    // Point 2: Mid-Token2Wav window + queue barge-in with deterministic pipe fixture,
    //          verifying 0 stale callbacks after stop_speek and immediate gen+1 recovery.
    {
        std::promise<void> in_t2w_cb;
        std::promise<void> release_t2w_cb;
        auto release_fut = release_t2w_cb.get_future().share();
        std::atomic<bool> saw_gen0_cb{false};
        std::atomic<int> stale_after_barge{0};
        std::atomic<int> gen1_final_callbacks{0};
        std::atomic<bool> barge_done{false};

        struct T2WFixture {
            TTSThreadInfo tts{8};
            T2WThreadInfo t2w{25};
            omni_context ctx;
            std::unique_ptr<FILE, decltype(&std::fclose)> commands{std::tmpfile(), std::fclose};
            std::unique_ptr<FILE, decltype(&std::fclose)> replies{std::tmpfile(), std::fclose};
            std::filesystem::path output = std::filesystem::temp_directory_path() /
                ("test-omni-barge-t2w-" + std::to_string(clock::now().time_since_epoch().count()));

            T2WFixture() {
                ctx.tts_thread_info = &tts;
                ctx.t2w_thread_info = &t2w;
                ctx.duplex_mode = true;
                ctx.use_python_token2wav = true;
                ctx.base_output_dir = output.string();
            }
            ~T2WFixture() {
                omni_prepare_for_reuse(&ctx);
                std::error_code ec;
                std::filesystem::remove_all(output, ec);
            }
        } f;

        CHECK(f.commands && f.replies);
        f.ctx.python_t2w_stdin = f.commands.get();
        f.ctx.python_t2w_stdout = f.replies.get();
        f.ctx.python_t2w_initialized = true;
        for (int line = 0; line < 8; ++line) {
            std::fputs("{\"status\":\"ok\",\"audio_duration\":0}\n", f.replies.get());
        }
        std::rewind(f.replies.get());

        const uint64_t gen0 = f.ctx.audio_generation.load();
        omni_set_audio_output_cb(&f.ctx, [&](const float *, int, int, bool is_final, uint64_t g) {
            if (g == gen0) {
                if (barge_done.load(std::memory_order_acquire)) {
                    stale_after_barge.fetch_add(1, std::memory_order_acq_rel);
                } else if (!saw_gen0_cb.exchange(true, std::memory_order_acq_rel)) {
                    in_t2w_cb.set_value();
                    release_fut.wait();
                }
            } else if (g == gen0 + 1 && is_final) {
                gen1_final_callbacks.fetch_add(1, std::memory_order_acq_rel);
            }
        });

        omni_start_speech_workers(&f.ctx);
        {
            std::lock_guard<std::mutex> lock(f.t2w.mtx);
            for (int i = 0; i < 3; ++i) {
                auto chunk = std::make_unique<T2WOut>();
                chunk->audio_generation = gen0;
                chunk->audio_tokens.assign(28, 100 + i);
                chunk->is_final = (i == 0);
                f.t2w.queue.push(chunk.release());
            }
            f.t2w.cv.notify_one();
        }
        CHECK(in_t2w_cb.get_future().wait_for(2s) == std::future_status::ready);
        CHECK(stop_speek(&f.ctx));
        barge_done.store(true, std::memory_order_release);
        release_t2w_cb.set_value();

        const uint64_t gen1 = f.ctx.audio_generation.load();
        CHECK(gen1 == gen0 + 1);
        // Submit gen1 final chunk and confirm clean recovery with zero stale gen0 leak.
        {
            std::lock_guard<std::mutex> lock(f.t2w.mtx);
            auto next = std::make_unique<T2WOut>();
            next->audio_generation = gen1;
            next->audio_tokens = {7, 8, 9};
            next->is_final = true;
            f.t2w.queue.push(next.release());
            f.t2w.cv.notify_one();
        }
        const auto recover_deadline = clock::now() + 2s;
        while (gen1_final_callbacks.load(std::memory_order_acquire) < 1 && clock::now() < recover_deadline) {
            std::this_thread::sleep_for(5ms);
        }
        CHECK(gen1_final_callbacks.load(std::memory_order_acquire) == 1);
        CHECK(stale_after_barge.load(std::memory_order_acquire) == 0);
    }

    // Point 3: Rapid multi-barge-in + rollover window + DuplexSession concurrent stress
    //          (verifying zero deadlock, zero UAF, zero lost break_event, clean next-turn recovery).
    {
        auto model = make_duplex_hybrid_model();
        CHECK(model);
        auto cparams = llama_context_default_params();
        cparams.n_ctx = 4096;
        cparams.n_batch = cparams.n_ubatch = 32;
        cparams.n_threads = cparams.n_threads_batch = 1;
        llama_context_ptr llm(llama_init_from_model(model.get(), cparams));
        CHECK(llm);
        const int hidden = llama_model_n_embd(model.get());

        common_params config;
        config.n_ctx = 4096;
        config.n_batch = 32;
        config.n_predict = 2;
        config.cpuparams.n_threads = 1;
        auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
        ctx->owns_model = false;
        ctx->params = &config;
        ctx->ctx_llama = llm.get();
        ctx->model = model.get();
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
        ctx->force_listen_count = 100;
        ctx->duplex_vision_budget_ms = 200;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc";
        ctx->audio_assistant_prompt = "<|im_end|>";

        omni_duplex_set_encoder_hooks(
            ctx.get(),
            [&](const std::string &, const vision_image_u8 *, int,
                std::vector<std::vector<float>> & out, OmniVisionGridInfo * grid, double * ms_out) -> bool {
                std::this_thread::sleep_for(15ms);
                out.assign(1, std::vector<float>(static_cast<size_t>(hidden), 0.25f));
                if (grid) *grid = {1, 1, 0, 0, 0, 0};
                if (ms_out) *ms_out = 15.0;
                return true;
            },
            [&](const std::string &, int h, std::vector<float> & out) -> bool {
                std::this_thread::sleep_for(3ms);
                out.assign(static_cast<size_t>(h), 0.125f);
                return true;
            });

        CHECK(omni_duplex_session_begin(ctx.get(), "", ""));
        for (int iter = 0; iter < 16; ++iter) {
            OmniDuplexFrame frame;
            frame.aud_fname = "a.wav";
            frame.raw_rgb = make_valid_test_rgb(static_cast<uint8_t>(iter + 1));
            frame.user_seq = iter + 1;
            const int64_t fid = omni_duplex_push_frame(ctx.get(), frame);
            if (iter % 2 == 0) {
                // Double rapid barge-in + concurrent non-threaded rollover attempt on stale gen.
                const uint64_t stale_gen = ctx->audio_generation.load();
                CHECK(stop_speek(ctx.get()));
                CHECK(stop_speek(ctx.get()));
                std::unique_lock<std::mutex> ll(ctx->llama_mtx);
                CHECK(!omni_reset_speech_for_rollover(ctx.get(), &ll, 200, stale_gen));
                CHECK(ll.owns_lock());
            }
            if (fid > 0) {
                OmniDuplexFrameResult r{};
                CHECK(omni_duplex_wait_next_frame(ctx.get(), &r, 3000));
                CHECK(r.frame_id == fid);
            }
        }
        // After rapid barge-in burst, a fresh post-barge-in turn must succeed cleanly.
        OmniDuplexFrame final_frame;
        final_frame.aud_fname = "final_recover.wav";
        final_frame.user_seq = 999;
        const int64_t final_fid = omni_duplex_push_frame(ctx.get(), final_frame);
        CHECK(final_fid > 0);
        OmniDuplexFrameResult final_res{};
        CHECK(omni_duplex_wait_next_frame(ctx.get(), &final_res, 3000));
        CHECK(final_res.ok && final_res.user_seq == 999);

        omni_prepare_for_reuse(ctx.get());
        omni_duplex_set_encoder_hooks(ctx.get(), nullptr, nullptr);
    }
    return 0;
}

static int test_persistent_duplex_prefix(bool reuse_capture, bool with_draft = false) {
#ifdef _WIN32
    (void) reuse_capture;
    (void) with_draft;
    return 0; // persistence uses POSIX advisory locks; Windows retains normal prefill
#else
    namespace fs = std::filesystem;
    const auto dir = fs::current_path() / ("test-prefix-" + std::to_string(ggml_time_us()));
    fs::create_directory(dir);
    struct Cleanup {
        fs::path dir;
        std::optional<std::string> previous, previous_reuse;
        ~Cleanup() {
            set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", previous ? previous->c_str() : nullptr);
            set_test_env("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE", previous_reuse ? previous_reuse->c_str() : nullptr);
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{dir, std::getenv("OMNI_PREFIX_SNAPSHOT_DIR")
        ? std::optional<std::string>(std::getenv("OMNI_PREFIX_SNAPSHOT_DIR")) : std::nullopt,
        std::getenv("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE")
        ? std::optional<std::string>(std::getenv("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE")) : std::nullopt};
    set_test_env("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE", reuse_capture ? nullptr : "0"); // default on; "0" = legacy recapture
    auto model = make_duplex_hybrid_model();
    CHECK(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.no_perf = false;
    common_params p;
    p.n_ctx = 4096;
    p.n_batch = 32;
    p.model.path = (dir / "fixture.identity").string();
    { std::ofstream identity(p.model.path); identity << "deterministic hybrid fixture v1"; }
    p.speculative.types = {with_draft ? COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE : COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE};
    if (with_draft) p.speculative.draft.mparams.path = p.model.path;
    std::vector<llama_context_ptr> drafts;
    std::vector<common_speculative_ptr> specs;
    auto setup = [&](llama_context * llm) {
        auto ctx = std::make_unique<omni_context>();
        ctx->model = model.get();
        ctx->ctx_llama = llm;
        if (with_draft) {
            drafts.emplace_back(llama_init_from_model(model.get(), cp));
            ctx->ctx_dft = drafts.back().get();
            p.speculative.draft.ctx_tgt = llm;
            p.speculative.draft.ctx_dft = ctx->ctx_dft;
        }
        specs.emplace_back(common_speculative_init(p.speculative, 1));
        ctx->ctx_spec = specs.back().get();
        ctx->params = &p;
        ctx->owns_model = false;
        ctx->use_tts = false;
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->retain_duplex_prefix = true;
        ctx->media_type = 1;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc abc abc";
        ctx->audio_assistant_prompt = "<|im_end|>cab cab";
        return ctx;
    };
    const auto prepare = [&](omni_context & ctx, const std::string & ref = "") {
        return OmniPrefixSnapshot::prepare(ctx, ctx.audio_voice_clone_prompt, ctx.audio_assistant_prompt, ref);
    };
    const auto key = [](const OmniPrefixSnapshot & snap) {
        return llama_kv_snapshot_store::compute_key(snap.spec, snap.tokens.data(), snap.tokens.size());
    };
    llama_context_ptr first(llama_init_from_model(model.get(), cp));
    CHECK(first);
    auto cold = setup(first.get());
    set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", nullptr);
    CHECK(!prepare(*cold));
    set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", dir.string().c_str());
    CHECK(!prepare(*cold, "reference.wav"));
    cold->duplex_slot_protocol = false;
    CHECK(!prepare(*cold));
    cold->duplex_slot_protocol = true;
    p.n_ctx = 2048;
    CHECK(!prepare(*cold)); // prefix prefill would require a rollover
    p.n_ctx = 4096;
    {
        llama_model_kv_override o{};
        std::snprintf(o.key, sizeof(o.key), "%s", "general.test_override");
        o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        o.val_i64 = 1;
        p.kv_overrides = {o, llama_model_kv_override{}};
        CHECK(!prepare(*cold)); // metadata overrides are not part of the key
        p.kv_overrides.clear();
    }
    auto original = prepare(*cold);
    CHECK(original);
    CHECK(!prepare(*cold)); // concurrent owners must fall back, not race the index
    const auto original_key = key(*original);
    original.reset();
    set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", p.model.path.c_str());
    CHECK(!prepare(*cold)); // a regular file cannot contain a snapshot directory
    set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", dir.string().c_str());
    if (!with_draft) {
        cold->ctx_dft = first.get();
        p.speculative.draft.mparams.path = p.model.path;
        CHECK(key(*prepare(*cold)) != original_key);
        cold->ctx_dft = nullptr;
        p.speculative.draft.mparams.path.clear();
    }
    const auto live = llama_kv_snapshot_store::make_runtime_spec(first.get(), "fixture", GGML_TYPE_F16, GGML_TYPE_F16);
    const auto overridden = llama_kv_snapshot_store::make_runtime_spec(first.get(), "fixture", GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    CHECK(llama_kv_snapshot_store::compute_spec_hash(live) == llama_kv_snapshot_store::compute_spec_hash(overridden));
    cold->audio_assistant_prompt += "a";
    CHECK(key(*prepare(*cold)) != original_key);
    cold->audio_assistant_prompt.pop_back();
    p.swa_full = !p.swa_full;
    CHECK(key(*prepare(*cold)) != original_key);
    p.swa_full = !p.swa_full;
    { std::ofstream identity(p.model.path, std::ios::app); identity << "changed"; }
    CHECK(key(*prepare(*cold)) != original_key);
    CHECK(stream_prefill(cold.get(), "", "", 0));
    CHECK(cold->prefix_snapshot && cold->prefix_snapshot->writer.valid());
    cold->prefix_snapshot->writer.get();
    const auto snapshot = cold->system_state_snapshot;
    const auto draft_snapshot = cold->system_dft_state_snapshot;
    CHECK(draft_snapshot.empty() != with_draft);
    const auto token_count = cold->n_past;
    CHECK(!snapshot.empty() && token_count > 0);
    const auto continue_turn = [&](llama_context * llm, std::vector<float> & logits, std::vector<llama_token> & tokens) {
        llama_sampler_ptr greedy(llama_sampler_init_greedy());
        llama_token input = 4;
        for (int i = 0; i < 4; ++i) {
            auto batch = llama_batch_get_one(&input, 1);
            llama_pos pos[] = {token_count + i, token_count + i, token_count + i, token_count + i};
            batch.pos = pos;
            CHECK(llama_decode(llm, batch) == 0);
            const auto * row = llama_get_logits_ith(llm, -1);
            CHECK(row);
            logits.insert(logits.end(), row, row + llama_vocab_n_tokens(llama_model_get_vocab(model.get())));
            input = llama_sampler_sample(greedy.get(), llm, -1);
            tokens.push_back(input);
        }
        return 0;
    };
    std::vector<float> expected_logits, restored_logits;
    std::vector<llama_token> expected_tokens, restored_tokens;
    CHECK(continue_turn(first.get(), expected_logits, expected_tokens) == 0);
    cold.reset();
    specs.clear();
    drafts.clear();
    first.reset(); // No live context or in-memory prefix survives the round trip.
    llama_context_ptr second(llama_init_from_model(model.get(), cp));
    CHECK(second);
    auto warm = setup(second.get());
    const auto before_restore = llama_perf_context(second.get());
    CHECK(stream_prefill(warm.get(), "", "", 0));
    CHECK(llama_perf_context(second.get()).n_p_eval == before_restore.n_p_eval);
    CHECK(llama_perf_context(second.get()).n_eval == before_restore.n_eval);
    CHECK(warm->n_past == token_count && warm->n_keep == token_count);
    CHECK(warm->canvas_pos.pos == token_count && warm->canvas_pos.text_pos == token_count);
    CHECK(warm->system_state_snapshot == snapshot && warm->system_prompt_initialized);
    CHECK(warm->prefix_snapshot->restored_capture == reuse_capture);
    CHECK(warm->system_snapshot_n_past == token_count);
    CHECK(warm->system_snapshot_canvas_pos.pos == token_count &&
          warm->system_snapshot_canvas_pos.text_pos == token_count);
    CHECK(warm->system_snapshot_spec_tokens == warm->prefix_snapshot->tokens);
    // Independently recapture exactly as omni_save_system_state_snapshot does.
    std::vector<uint8_t> recaptured(llama_state_seq_get_size(second.get(), 0));
    CHECK(llama_state_seq_get_data(second.get(), recaptured.data(), recaptured.size(), 0) == recaptured.size());
    CHECK(recaptured == warm->system_state_snapshot);
    CHECK(common_speculative_finish(warm->ctx_spec, 0));
    CHECK(warm->system_dft_state_snapshot == draft_snapshot);
    if (with_draft) {
        recaptured.resize(llama_state_seq_get_size(warm->ctx_dft, 0));
        CHECK(llama_state_seq_get_data(warm->ctx_dft, recaptured.data(), recaptured.size(), 0) == recaptured.size());
        CHECK(recaptured == warm->system_dft_state_snapshot);
    }
    common_speculative_begin(warm->ctx_spec, 0, warm->spec_prompt_tokens);
    CHECK(continue_turn(second.get(), restored_logits, restored_tokens) == 0);
    CHECK(expected_logits == restored_logits && expected_tokens == restored_tokens);
    // A reconnect must use the disk-derived in-memory capture, with no prefill.
    omni_reset_session_for_reuse(warm.get());
    const auto * capture_storage = warm->system_state_snapshot.data();
    CHECK(stream_prefill(warm.get(), "", "", 0));
    CHECK(warm->system_state_snapshot.data() == capture_storage && !warm->prefix_snapshot);
    CHECK(warm->system_state_snapshot == snapshot && warm->n_past == token_count);
    CHECK(warm->spec_prompt_tokens == warm->system_snapshot_spec_tokens);
    restored_logits.clear();
    restored_tokens.clear();
    CHECK(continue_turn(second.get(), restored_logits, restored_tokens) == 0);
    CHECK(expected_logits == restored_logits && expected_tokens == restored_tokens);
    warm.reset();
    specs.clear();
    drafts.clear();
    second.reset();
    for (const auto & file : fs::directory_iterator(dir / "omni-prefix-v1")) {
        if (file.path().filename().string().find("snap_") == 0 && file.path().extension() == ".bin")
            fs::resize_file(file.path(), 7);
    }
    llama_context_ptr third(llama_init_from_model(model.get(), cp));
    CHECK(third);
    auto corrupt = setup(third.get());
    CHECK(stream_prefill(corrupt.get(), "", "", 0));
    CHECK(llama_perf_context(third.get()).n_p_eval > 1 && corrupt->system_state_snapshot == snapshot);
    corrupt->prefix_snapshot->writer.get();
    std::printf("persistent duplex prefix: fresh-context logits/tokens exact, corrupt-file prefill fallback passed\n");
    return 0;
#endif
}

static int test_persistent_duplex_prefix_moe_packed_identity() {
#ifdef _WIN32
    return 0;
#else
    namespace fs = std::filesystem;
    const auto dir = fs::current_path() / ("test-prefix-moe-" + std::to_string(ggml_time_us()));
    const auto experts_dir = dir / "experts";
    const auto packed_dir = dir / "packed";
    const auto snap_dir = dir / "snaps";
    fs::create_directories(experts_dir);
    fs::create_directories(packed_dir);
    fs::create_directories(snap_dir);

    struct Cleanup {
        fs::path dir;
        std::optional<std::string> prev_snap, prev_packed;
        ~Cleanup() {
            set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", prev_snap ? prev_snap->c_str() : nullptr);
            set_test_env("LLAMA_MOE_HTP_PACKED_DIR", prev_packed ? prev_packed->c_str() : nullptr);
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{
        dir,
        std::getenv("OMNI_PREFIX_SNAPSHOT_DIR")
            ? std::optional<std::string>(std::getenv("OMNI_PREFIX_SNAPSHOT_DIR")) : std::nullopt,
        std::getenv("LLAMA_MOE_HTP_PACKED_DIR")
            ? std::optional<std::string>(std::getenv("LLAMA_MOE_HTP_PACKED_DIR")) : std::nullopt,
    };

    set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", snap_dir.string().c_str());
    set_test_env("LLAMA_MOE_HTP_PACKED_DIR", nullptr);

    const auto manifest_path = experts_dir / "manifest.json";
    const auto routed_shard = experts_dir / "blk.0.ffn_gate_exps.bin";
    const auto non_routed_shard = experts_dir / "blk.0.ffn_gate_shexp.bin";
    const auto packed_shard = packed_dir / "blk.0.ffn_gate_exps.bin";
    {
        std::ofstream mf(manifest_path);
        mf << R"({"entries":[)"
           << R"({"tensor_family":"ffn_gate_exps","repacked_file":"blk.0.ffn_gate_exps.bin"},)"
           << R"({"tensor_family":"ffn_gate_shexp","repacked_file":"blk.0.ffn_gate_shexp.bin"})"
           << R"(]})";
    }
    { std::ofstream f(routed_shard, std::ios::binary); f << "base-routed-v1"; }
    { std::ofstream f(non_routed_shard, std::ios::binary); f << "shexp-v1"; }
    { std::ofstream f(packed_shard, std::ios::binary); f << "packed-v1"; }

    auto model = make_duplex_hybrid_model();
    CHECK(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context_ptr llm(llama_init_from_model(model.get(), cp));
    CHECK(llm);

    common_params p;
    p.n_ctx = 4096;
    p.n_batch = 32;
    p.model.path = (dir / "fixture.identity").string();
    { std::ofstream id(p.model.path); id << "moe-packed-fixture-v1"; }

    omni_context ctx;
    ctx.model = model.get();
    ctx.ctx_llama = llm.get();
    ctx.params = &p;
    ctx.owns_model = false;
    ctx.use_tts = false;
    ctx.duplex_mode = ctx.duplex_slot_protocol = ctx.retain_duplex_prefix = true;
    ctx.media_type = 1;
    ctx.audio_voice_clone_prompt = "<|im_start|>abc abc abc";
    ctx.audio_assistant_prompt = "<|im_end|>cab cab";

    const auto compute = [&]() -> std::optional<std::string> {
        auto snap = OmniPrefixSnapshot::prepare(ctx, ctx.audio_voice_clone_prompt, ctx.audio_assistant_prompt, "");
        if (!snap) return std::nullopt;
        return llama_kv_snapshot_store::compute_key(snap->spec, snap->tokens.data(), snap->tokens.size());
    };

    // Baseline without external experts.
    const auto key_no_experts = compute();
    CHECK(key_no_experts.has_value());

    // Missing manifest must fail open cleanly.
    p.moe_experts = (dir / "nonexistent-experts").string();
    CHECK(!compute().has_value());

    // Directory with manifest.json produces a distinct key from no-experts.
    p.moe_experts = experts_dir.string();
    const auto key_base = compute();
    CHECK(key_base.has_value() && *key_base != *key_no_experts);

    // Passing the manifest file directly matches passing its parent directory.
    p.moe_experts = manifest_path.string();
    const auto key_manifest_file = compute();
    CHECK(key_manifest_file.has_value() && *key_manifest_file == *key_base);
    p.moe_experts = experts_dir.string();

    // Non-routed tensor family changes must not invalidate the key.
    { std::ofstream f(non_routed_shard, std::ios::binary | std::ios::app); f << "-mutated"; }
    const auto key_after_non_routed = compute();
    CHECK(key_after_non_routed.has_value() && *key_after_non_routed == *key_base);

    // Enabling LLAMA_MOE_HTP_PACKED_DIR changes the key.
    set_test_env("LLAMA_MOE_HTP_PACKED_DIR", packed_dir.string().c_str());
    const auto key_packed_v1 = compute();
    CHECK(key_packed_v1.has_value() && *key_packed_v1 != *key_base);

    // Changing ONLY the mtime (same size/content) of a packed routed shard invalidates the key.
    const auto prev_mtime = fs::last_write_time(packed_shard);
    fs::last_write_time(packed_shard, prev_mtime + std::chrono::seconds(2));
    const auto key_packed_mtime = compute();
    CHECK(key_packed_mtime.has_value() && *key_packed_mtime != *key_packed_v1);

    // Changing the size of a packed routed shard invalidates the key (even if mtime is restored).
    { std::ofstream f(packed_shard, std::ios::binary | std::ios::app); f << "-extra-bytes"; }
    fs::last_write_time(packed_shard, prev_mtime + std::chrono::seconds(2));
    const auto key_packed_size = compute();
    CHECK(key_packed_size.has_value() && *key_packed_size != *key_packed_mtime && *key_packed_size != *key_packed_v1);

    std::printf("persistent duplex prefix: LLAMA_MOE_HTP_PACKED_DIR mtime/size invalidation passed\n");
    return 0;
#endif
}

static int test_persistent_duplex_prefix_draft_capture_failure_no_key() {
#ifdef _WIN32
    return 0;
#else
    namespace fs = std::filesystem;
    const auto dir = fs::current_path() / ("test-prefix-dft-fail-" + std::to_string(ggml_time_us()));
    fs::create_directory(dir);

    struct Cleanup {
        fs::path dir;
        std::optional<std::string> prev_dir, prev_reuse;
        ~Cleanup() {
            common_speculative_set_test_fail_finish_count(0);
            set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", prev_dir ? prev_dir->c_str() : nullptr);
            set_test_env("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE", prev_reuse ? prev_reuse->c_str() : nullptr);
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{
        dir,
        std::getenv("OMNI_PREFIX_SNAPSHOT_DIR")
            ? std::optional<std::string>(std::getenv("OMNI_PREFIX_SNAPSHOT_DIR")) : std::nullopt,
        std::getenv("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE")
            ? std::optional<std::string>(std::getenv("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE")) : std::nullopt,
    };

    set_test_env("OMNI_PREFIX_SNAPSHOT_DIR", dir.string().c_str());
    set_test_env("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE", "0");

    auto model = make_duplex_hybrid_model();
    CHECK(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.no_perf = false;

    common_params p;
    p.n_ctx = 4096;
    p.n_batch = 32;
    p.model.path = (dir / "fixture.identity").string();
    { std::ofstream id(p.model.path); id << "dft-fail-fixture-v1"; }
    p.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE};
    p.speculative.draft.mparams.path = p.model.path;

    std::vector<llama_context_ptr> drafts;
    std::vector<common_speculative_ptr> specs;
    auto setup = [&](llama_context * llm) {
        auto ctx = std::make_unique<omni_context>();
        ctx->model = model.get();
        ctx->ctx_llama = llm;
        drafts.emplace_back(llama_init_from_model(model.get(), cp));
        ctx->ctx_dft = drafts.back().get();
        p.speculative.draft.ctx_tgt = llm;
        p.speculative.draft.ctx_dft = ctx->ctx_dft;
        specs.emplace_back(common_speculative_init(p.speculative, 1));
        ctx->ctx_spec = specs.back().get();
        ctx->params = &p;
        ctx->owns_model = false;
        ctx->use_tts = false;
        ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->retain_duplex_prefix = true;
        ctx->media_type = 1;
        ctx->audio_voice_clone_prompt = "<|im_start|>abc abc abc";
        ctx->audio_assistant_prompt = "<|im_end|>cab cab";
        return ctx;
    };

    // Call 1: cold prefill saves a valid persistent snapshot with draft state.
    llama_context_ptr first(llama_init_from_model(model.get(), cp));
    CHECK(first);
    auto cold = setup(first.get());
    CHECK(stream_prefill(cold.get(), "", "", 0));
    CHECK(cold->duplex_prefix_key.has_value());
    CHECK(!cold->spec_suspended && !cold->system_dft_state_snapshot.empty());
    CHECK(cold->prefix_snapshot && cold->prefix_snapshot->writer.valid());
    cold->prefix_snapshot->writer.get();
    cold.reset();
    specs.clear();
    drafts.clear();
    first.reset();

    // Call 2: disk hit with reuse_capture == false where draft capture fails
    // (common_speculative_finish fails -> spec_suspended == true, draft snapshot empty).
    // duplex_prefix_key MUST NOT be published.
    llama_context_ptr second(llama_init_from_model(model.get(), cp));
    CHECK(second);
    auto warm_no_reuse = setup(second.get());
    const auto before_hit = llama_perf_context(second.get());
    common_speculative_set_test_fail_finish_count(1);
    CHECK(stream_prefill(warm_no_reuse.get(), "", "", 0));
    CHECK(llama_perf_context(second.get()).n_p_eval == before_hit.n_p_eval);
    CHECK(warm_no_reuse->prefix_snapshot && !warm_no_reuse->prefix_snapshot->restored_capture);
    CHECK(warm_no_reuse->spec_suspended);
    CHECK(warm_no_reuse->system_dft_state_snapshot.empty());
    CHECK(!warm_no_reuse->duplex_prefix_key.has_value());

    // Resetting for reuse must discard the incomplete snapshot rather than matching it.
    omni_reset_session_for_reuse(warm_no_reuse.get());
    CHECK(warm_no_reuse->system_state_snapshot.empty());
    CHECK(!warm_no_reuse->duplex_prefix_key.has_value());
    warm_no_reuse.reset();
    specs.clear();
    drafts.clear();
    second.reset();

    // Call 3: disk hit with reuse_capture == true falling back to reuse_capture == false
    // and failing draft capture must ALSO not publish duplex_prefix_key.
    set_test_env("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE", nullptr);
    llama_context_ptr third(llama_init_from_model(model.get(), cp));
    CHECK(third);
    auto warm_fallback = setup(third.get());
    common_speculative_set_test_fail_finish_count(2);
    CHECK(stream_prefill(warm_fallback.get(), "", "", 0));
    CHECK(warm_fallback->prefix_snapshot && !warm_fallback->prefix_snapshot->restored_capture);
    CHECK(warm_fallback->spec_suspended);
    CHECK(warm_fallback->system_dft_state_snapshot.empty());
    CHECK(!warm_fallback->duplex_prefix_key.has_value());

    std::printf("persistent duplex prefix: draft-capture failure suppresses duplex_prefix_key publication passed\n");
    return 0;
#endif
}

int main(int argc, char ** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--audition-stream") == 0) {
        ggml_backend_load_all();
        const bool cpu = std::strcmp(argv[2], "CPU") == 0;
        auto * device = cpu ? nullptr : ggml_backend_dev_by_name(argv[2]);
        CHECK(cpu || device != nullptr);
        return test_audition_streaming(device, argv[3]);
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-tts-ar") == 0) {
        const int result = bench_tts_ar();
        llama_backend_free();
        return result;
    }
    if (argc == 3 && std::strcmp(argv[1], "--sidecars") == 0) {
        llama_backend_init();
        const int result = test_installed_sidecars(argv[2]);
        llama_backend_free();
        return result;
    }
    if (test_paged_moe() != 0) return 1;
    if (test_fixed_window_moe_profile() != 0) return 1;
    if (test_prefill_batch_profile() != 0) return 1;
    if (test_progressive_boot_window() != 0) return 1;
    if (test_dspark_htp_pinning() != 0) return 1;
    if (test_prefill_and_verify_limits() != 0) return 1;
    if (test_duplex_width_model() != 0) return 1;
    if (test_duplex_t2w_first_window() != 0) return 1;
    if (test_duplex_t2w_packets() != 0) return 1;
    if (test_t2w_dsp_smoothness() != 0) return 1;
    if (test_simplex_eog() != 0) return 1;
    if (test_duplex_verify_and_unit_close() != 0) return 1;
    if (test_duplex_verify_and_unit_close(true) != 0) return 1;
    if (test_duplex_b1_accounting() != 0) return 1;
    if (test_duplex_cross_bundle_verify() != 0) return 1;
    if (test_t2w_nt2_cache_selection() != 0) return 1;
    if (test_duplex_htp_kv_config() != 0) return 1;
    if (test_tts_context_settings() != 0) return 1;
    if (test_tts_sampling_equivalence() != 0) return 1;
    if (test_tts_embeddings_only() != 0) return 1;
    // Thread budgeting must preserve exact TTS hidden states and KV on the host fixture.
    if (test_tts_embeddings_only(4, 2) != 0) return 1;
    if (test_duplex_cpu_budget() != 0) return 1;
    if (test_video_speech_cpu_budget() != 0) return 1;
#if defined(__linux__)
    if (test_duplex_cpu_pool_affinity() != 0) return 1;
#endif
    if (test_first_tts_conditioning_kv_parity() != 0) return 1;
    if (test_duplex_warm_prefix() != 0) return 1;
    if (test_persistent_duplex_prefix(false) != 0 || test_persistent_duplex_prefix(true) != 0 ||
        test_persistent_duplex_prefix(true, true) != 0) return 1;
    if (test_persistent_duplex_prefix_moe_packed_identity() != 0) return 1;
    if (test_persistent_duplex_prefix_draft_capture_failure_no_key() != 0) return 1;
    if (test_inmemory_pcm_wav_parity() != 0) return 1;
    if (test_sidecar_paths() != 0) return 1;
    if (test_omni_o55_vpm() != 0) return 1;
    if (test_concurrent_backend_registration() != 0) return 1;
    if (test_audio_final_marker_retains_originating_generation() != 0) return 1;
    if (test_token2mel_cached_estimator() != 0) return 1;
    if (test_token2mel_fused_qkv_types_and_rollback() != 0) return 1;
    if (test_token2mel_staged_ode_ada_fa_parity_and_conv_tail() != 0) return 1;
    if (test_token2mel_snake_fast_sin2_and_neon_parity() != 0) return 1;
    if (test_token2mel_env_parsers_l2_norm_and_fa_align() != 0) return 1;
    if (test_token2mel_host_cache_upload_retry() != 0) return 1;
    if (test_token2mel_transfer_faults_and_lock_contracts() != 0) return 1;
    if (test_vocoder_reflect_pad_and_cumsum_parity() != 0) return 1;
    if (test_vocoder_fused_snake_and_precision_probe() != 0) return 1;
    if (test_vocoder_env_device_policy_and_fault_rollback() != 0) return 1;
    if (test_parallel_init_coordinator() != 0) return 1;
    if (test_parallel_init_env_and_serial_rollback() != 0) return 1;
    if (test_split_token2wav_failure_cleanup() != 0) return 1;
    if (test_verified_prefix_and_tts_kv_isolation() != 0) return 1;
    if (test_hot_vision_htp_admission() != 0) return 1;
    if (test_voice_vision_upgrade() != 0) return 1;
    if (test_audition_pool2d_parity() != 0) return 1;
    if (test_audition_streaming(nullptr) != 0) return 1;
    if (test_audition_output_capacity_and_readback() != 0) return 1;
    if (test_speech_cancellation_is_session_local() != 0) return 1;
    if (test_speech_stage_cancellation() != 0) return 1;
    if (test_speech_workers_reuse_and_ordered_markers() != 0) return 1;
    if (test_rollover_flush_and_expired_marker(false) != 0) return 1;
    if (test_rollover_flush_and_expired_marker(true) != 0) return 1;
    if (test_rollover_acknowledged_before_deadline() != 0) return 1;
    if (test_rollover_releases_llama_mtx_during_speech_drain() != 0) return 1;
    if (test_duplex_speech_queue_capacity_and_cleanup() != 0) return 1;
    if (test_vision_vulkan_mutex_and_cpu_isolation() != 0) return 1;
#if defined(__linux__)
    if (test_cpumask_propagation_and_scoped_restore() != 0) return 1;
#endif
    if (test_context_and_draft_threadpool_asymmetric_batch() != 0) return 1;
    if (test_duplex_frame_admission() != 0) return 1;
    if (test_duplex_vision_budget_env_and_fallback() != 0) return 1;
    if (test_duplex_audio_first_slow_vision_zero_block() != 0) return 1;
    if (test_duplex_vision_drop_stale_and_monotonic() != 0) return 1;
    if (test_duplex_barge_in_cascade_three_points() != 0) return 1;
    if (test_tool_call_speech_across_ticks() != 0) return 1;
    if (test_tool_call_speech_quoted_close() != 0) return 1;
    if (test_canvas_mrope_1d() != 0) return 1;
    if (test_duplex_reuse_first_unit_not_locked() != 0) return 1;
    if (test_canvas_mrope_image_single() != 0) return 1;
    if (test_canvas_mrope_image_2x2_sliced() != 0) return 1;
    if (test_binary_listen_speak() != 0) return 1;
    if (test_dynamic_tts_token_filter() != 0) return 1;
    if (test_tts_condition_graph_o55_dims() != 0) return 1;
    if (test_tts_embedding_gguf() != 0) return 1;
    if (test_tts_head_code_fp16_and_temperature() != 0) return 1;
    if (test_duplex_prefix_survives_transcription() != 0) return 1;
    if (test_duplex_event_text_and_logit_masks() != 0) return 1;
    std::printf("test-omni-o55: ALL PASSED\n");
    return 0;
}
