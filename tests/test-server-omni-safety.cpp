// Deterministic unit + ASan/UBSan concurrency regression tests for ARCH-06:
//   1. WsTransportLease + WsAudioCallbackState + omni_set/clear/invoke_audio_output_cb
//      + omni_prepare_for_reuse: zero dangling WS pointer UAF across rapid disconnect,
//      fail_fast, reuse, and concurrent T2W emission + HTTP /close transport close.
//   2. decode_thread (octx_mutex) vs /sessions/:id/close (break_event + octx_mutex
//      + omni_prepare_for_reuse): strict mutual exclusion, prompt cancellation, zero race.
//   3. SessionManager concurrent multi-instance UUID generation & lifecycle safety.
//   4. voxcpm2::parse_wav_pcm16_memory / parse_wav_pcm16_file: valid mono/stereo/JUNK
//      WAVs plus exhaustive malformed inputs (negative chunk size, huge OOB data_size,
//      bits_per_sample=0/4/8/24/32, channels=0/65535, short fmt, bad format/SR/align).
//   5. create_http_server() top-level exception & 404 safety over real loopback HTTP.

#include "omni.h"
#include "ggml-cpu.h"
#include "token2wav/token2wav-impl.h"
#include "voxcpm2/voxcpm2_wav.h"
#include "omni_ws_sync.h"
#include "protocol.h"
#include "server-listener.h"
#include "session.h"
#include "common.h"
#include "test/duplex-model-fixture.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_failures{0};
std::mutex g_log_mtx;

void check_impl(bool cond, const char * expr, const std::string & msg, int line) {
    if (!cond) {
        std::lock_guard<std::mutex> lk(g_log_mtx);
        std::cerr << "[FAIL] line " << line << ": " << expr;
        if (!msg.empty()) {
            std::cerr << " (" << msg << ")";
        }
        std::cerr << "\n";
        g_failures.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(cond)            check_impl((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg)   check_impl((cond), #cond, (msg), __LINE__)

void test_vocoder_windowed_frames() {
    using omni::vocoder::hifigan2::hg2_stft16;
    using omni::vocoder::hifigan2::hg2_stft16_params;
    constexpr int64_t N = hg2_stft16_params::HG2_N_FFT;
    constexpr int64_t hop = hg2_stft16_params::HG2_HOP;
    constexpr int64_t pad = hg2_stft16_params::HG2_PAD;

    omni::vocoder::voc_hg2_model model;
    model.backend = ggml_backend_cpu_init();
    CHECK(model.backend);
    if (!model.backend) {
        return;
    }
    model.voc_hg2_model_set_num_threads(4);
    auto * pool = model.cpu_threadpool();
    CHECK(pool);
    model.voc_hg2_model_set_num_threads(4);
    CHECK(model.cpu_threadpool() == pool);

    for (const int64_t length : { 1, 8, 9, 10, 15, 16, 17, 20, 21, 24000, 27840, 27841 }) {
        const int64_t batches = length < 100 ? 2 : 1;
        // The reference graph and its results fit alongside the fused graph.
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ 16 * 1024 * 1024, nullptr, false }), ggml_free);
        CHECK(ctx != nullptr);
        if (!ctx) {
            return;
        }
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, length, batches);
        hg2_stft16_params params;
        CHECK(params.hg_stft16_params_init(ctx.get()));
        auto * fused = hg2_stft16::build_windowed_frames(ctx.get(), input, params.window, true);
        if (length <= pad) {
            CHECK(fused == nullptr);
            continue;
        }
        auto * reference = hg2_stft16::build_windowed_frames(ctx.get(), input, params.window, false);
        CHECK(fused && reference);
        if (!fused || !reference) {
            return;
        }
        const int64_t frame_count = length / hop + 1;
        CHECK(fused->ne[0] == N && fused->ne[1] == frame_count && fused->ne[2] == batches);
        CHECK(ggml_are_same_shape(fused, reference));
        const auto output_bytes = ggml_nbytes(fused);
        CHECK(output_bytes == ggml_nbytes(reference));
        if (output_bytes != ggml_nbytes(reference)) {
            return;
        }

        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, reference);
        ggml_build_forward_expand(graph, fused);
        // Recompute with changed inputs on the same pool, including values that produce signed zero.
        auto * samples = static_cast<float *>(input->data);
        for (int run = 0; run < 2; ++run) {
            for (int64_t i = 0; i < length * batches; ++i) {
                samples[i] = static_cast<float>((i * 37 + run * 55) % 251 - 125) / 125.0f;
            }
            CHECK(ggml_backend_graph_compute(model.backend, graph) == GGML_STATUS_SUCCESS);
            CHECK_MSG(std::memcmp(reference->data, fused->data, output_bytes) == 0, std::to_string(length));
            CHECK(model.cpu_threadpool() == pool);
        }

        if (length == 21) {
            model.voc_hg2_model_set_num_threads(2);
            CHECK(model.cpu_threadpool() && model.cpu_threadpool() != pool);
            CHECK(model.num_threads == 2);
            CHECK(ggml_backend_graph_compute(model.backend, graph) == GGML_STATUS_SUCCESS);
            CHECK(std::memcmp(reference->data, fused->data, output_bytes) == 0);

            model.voc_hg2_model_set_num_threads(1);
            CHECK(!model.cpu_threadpool());
            CHECK(ggml_backend_graph_compute(model.backend, graph) == GGML_STATUS_SUCCESS);
            CHECK(std::memcmp(reference->data, fused->data, output_bytes) == 0);

            model.voc_hg2_model_set_num_threads(4);
            pool = model.cpu_threadpool();
            CHECK(pool);
        }
    }
    model.voc_hg2_model_free();
    CHECK(!model.backend && !model.cpu_threadpool());
}

void test_vocoder_stft_roundtrip() {
    using namespace omni::vocoder::hifigan2;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ 4 * 1024 * 1024, nullptr, false }), ggml_free);
    CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }

    constexpr int64_t length = 480;
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, length);
    auto * samples = static_cast<float *>(input->data);
    for (int64_t i = 0; i < length; ++i) {
        samples[i] = std::sin(static_cast<float>(i) * 0.071f);
    }
    hg2_stft16_params params;
    CHECK(params.hg_stft16_params_init(ctx.get()));

    auto * graph = ggml_new_graph(ctx.get());
    auto roundtrip = [&](bool fused) -> ggml_tensor * {
        ggml_tensor * real = nullptr;
        ggml_tensor * imag = nullptr;
        ggml_tensor * wave = nullptr;
        if (!hg2_stft16::hg_stft16_build_graph(ctx.get(), params, input, &real, &imag, fused) ||
            !hg2_istft16::hg_istft16_build_graph(ctx.get(), params, real, imag, &wave, fused)) {
            return nullptr;
        }
        wave = ggml_cont(ctx.get(), wave);
        ggml_build_forward_expand(graph, wave);
        return wave;
    };

    auto * reference = roundtrip(false);
    auto * fused = roundtrip(true);
    CHECK(reference && fused);
    if (!reference || !fused) {
        return;
    }
    CHECK(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS);
    CHECK(reference->ne[0] == length && ggml_are_same_shape(reference, fused));
    CHECK(ggml_nbytes(reference) == ggml_nbytes(fused));
    const auto * ref_p = static_cast<const float *>(reference->data);
    const auto * fus_p = static_cast<const float *>(fused->data);
    float max_diff = 0.0f;
    for (int64_t i = 0; i < length; ++i) {
        max_diff = std::max(max_diff, std::fabs(ref_p[i] - fus_p[i]));
    }
    CHECK_MSG(max_diff < 1e-5f, std::to_string(max_diff));
}

void test_vocoder_istft16_fused() {
    using namespace omni::vocoder::hifigan2;
    constexpr int64_t F   = hg2_stft16_params::HG2_F;
    constexpr int64_t HOP = hg2_stft16_params::HG2_HOP;

    for (const int64_t TT : { int64_t(1), int64_t(2), int64_t(3), int64_t(10), int64_t(50), int64_t(1000), int64_t(6000) }) {
        const size_t ctx_bytes = (TT >= 1000) ? (32ull * 1024ull * 1024ull) : (4ull * 1024ull * 1024ull);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ ctx_bytes, nullptr, false }), ggml_free);
        CHECK(ctx != nullptr);
        if (!ctx) {
            return;
        }
        hg2_stft16_params params;
        CHECK(params.hg_stft16_params_init(ctx.get()));

        auto * real_ftb = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, F, TT, 1);
        auto * imag_ftb = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, F, TT, 1);
        auto * real_p   = static_cast<float *>(real_ftb->data);
        auto * imag_p   = static_cast<float *>(imag_ftb->data);
        for (int64_t t = 0; t < TT; ++t) {
            for (int64_t f = 0; f < F; ++f) {
                const int64_t idx = t * F + f;
                real_p[idx] = std::sin(static_cast<float>(idx) * 0.137f + 0.3f) * (1.0f + 0.25f * static_cast<float>(f));
                imag_p[idx] = std::cos(static_cast<float>(idx) * 0.089f - 0.5f) * (1.0f + 0.15f * static_cast<float>(f));
            }
        }

        ggml_tensor * wave_ref   = nullptr;
        ggml_tensor * wave_fused = nullptr;
        const bool ok_ref   = hg2_istft16::hg_istft16_build_graph(ctx.get(), params, real_ftb, imag_ftb, &wave_ref, false);
        const bool ok_fused = hg2_istft16::hg_istft16_build_graph(ctx.get(), params, real_ftb, imag_ftb, &wave_fused, true);
        if (TT <= 1) {
            CHECK(!ok_ref && !ok_fused);
            continue;
        }
        CHECK(ok_ref && ok_fused && wave_ref && wave_fused);
        if (!ok_ref || !ok_fused || !wave_ref || !wave_fused) {
            return;
        }
        CHECK(ggml_are_same_shape(wave_ref, wave_fused));
        CHECK(wave_fused->ne[0] == (TT - 1) * HOP);

        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, wave_ref);
        ggml_build_forward_expand(graph, wave_fused);

        std::vector<float> fused_t1;
        for (const int n_threads : { 1, 4 }) {
            CHECK(ggml_graph_compute_with_ctx(ctx.get(), graph, n_threads) == GGML_STATUS_SUCCESS);
            const auto * ref_out = static_cast<const float *>(wave_ref->data);
            const auto * fus_out = static_cast<const float *>(wave_fused->data);
            float max_diff = 0.0f;
            for (int64_t i = 0; i < wave_fused->ne[0]; ++i) {
                CHECK(std::isfinite(fus_out[i]));
                max_diff = std::max(max_diff, std::fabs(ref_out[i] - fus_out[i]));
            }
            CHECK_MSG(max_diff < 1e-5f, "TT=" + std::to_string(TT) + " max_diff=" + std::to_string(max_diff));
            if (n_threads == 1) {
                fused_t1.assign(fus_out, fus_out + wave_fused->ne[0]);
            } else {
                CHECK_MSG(std::memcmp(fused_t1.data(), fus_out, ggml_nbytes(wave_fused)) == 0,
                          "TT=" + std::to_string(TT) + " non-deterministic across threads");
            }
        }
    }

    // Regression: when ggml_gallocr allocates a fused-only CPU iSTFT16 graph,
    // params.istft_ola_kernel is unreferenced and has buffer == nullptr;
    // hg_stft16_params_upload_consts() must still succeed and produce finite output.
    {
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_cpu_init(), ggml_backend_free);
        CHECK(backend != nullptr);
        if (!backend) {
            return;
        }
        ggml_backend_cpu_set_n_threads(backend.get(), 2);
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> arena(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), ggml_gallocr_free);
        CHECK(arena != nullptr);
        if (!arena) {
            return;
        }
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ 1024ull * 1024ull, nullptr, true }), ggml_free);
        CHECK(ctx != nullptr);
        if (!ctx) {
            return;
        }
        hg2_stft16_params params;
        CHECK(params.hg_stft16_params_init(ctx.get()));
        constexpr int64_t TT = 16;
        auto * real_ftb = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, F, TT, 1);
        auto * imag_ftb = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, F, TT, 1);
        ggml_set_input(real_ftb);
        ggml_set_input(imag_ftb);
        ggml_tensor * wave_fused = nullptr;
        CHECK(hg2_istft16::hg_istft16_build_graph(ctx.get(), params, real_ftb, imag_ftb, &wave_fused, true));
        CHECK(wave_fused != nullptr);
        if (!wave_fused) {
            return;
        }
        ggml_set_output(wave_fused);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, wave_fused);
        CHECK(ggml_gallocr_alloc_graph(arena.get(), graph));
        CHECK(params.istft_ola_kernel != nullptr && params.istft_ola_kernel->buffer == nullptr);
        CHECK(params.hg_stft16_params_upload_consts(backend.get()));

        std::vector<float> real_in(static_cast<size_t>(F * TT), 0.1f);
        std::vector<float> imag_in(static_cast<size_t>(F * TT), -0.05f);
        ggml_backend_tensor_set(real_ftb, real_in.data(), 0, real_in.size() * sizeof(float));
        ggml_backend_tensor_set(imag_ftb, imag_in.data(), 0, imag_in.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);

        std::vector<float> out(static_cast<size_t>(wave_fused->ne[0]), 0.0f);
        ggml_backend_tensor_get(wave_fused, out.data(), 0, out.size() * sizeof(float));
        for (float v : out) {
            CHECK(std::isfinite(v));
        }
    }
}

void test_vocoder_graph_cache_keys() {
    using keys = omni::vocoder::voc_hg2_cache_keys;
    keys cache;
    CHECK(cache.find(50, 0) == -1);
    CHECK(cache.replacement(50, 0) == keys::kFirstChunkSlot);
    cache.set(keys::kFirstChunkSlot, 50, 0);
    CHECK(cache.replacement(58, 3840) == keys::kSteadySlot);
    cache.set(keys::kSteadySlot, 58, 3840);

    // Same mel length, different source cache lengths must remain distinct.
    CHECK(cache.find(58, 0) == -1);
    const int offline = cache.replacement(58, 0);
    cache.set(offline, 58, 0);
    CHECK(cache.find(58, 1920) == -1);
    const int tail = cache.replacement(58, 1920);
    CHECK(tail != offline);
    cache.set(tail, 58, 1920);
    for (int i = 0; i < 3; ++i) {
        CHECK(cache.find(58, 1920) == tail);
        CHECK(cache.find(58, 0) == offline);
        CHECK(cache.find(50, 0) == keys::kFirstChunkSlot);
        CHECK(cache.find(58, 3840) == keys::kSteadySlot);
    }
    CHECK(cache.find(57, 3840) == -1);
    CHECK(cache.replacement(57, 3840) == tail);
    cache.clear(tail); // Simulate a graph build failing after eviction.
    CHECK(cache.find(58, 1920) == -1);
    CHECK(cache.find(57, 3840) == -1);
    cache.set(tail, 57, 3840);
    CHECK(cache.find(57, 3840) == tail);
    CHECK(cache.find(58, 0) == offline);
}

void test_vocoder_graph_arena_growth() {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_cpu_init(), ggml_backend_free);
    CHECK(backend != nullptr);
    if (!backend) {
        return;
    }
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> arena(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), ggml_gallocr_free);
    CHECK(arena != nullptr);
    if (!arena) {
        return;
    }

    ggml_backend_cpu_set_n_threads(backend.get(), 1);
    struct slot {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{ ggml_init({ 32768, nullptr, true }), ggml_free };
        ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 16, false);
        ggml_tensor * input;
        ggml_tensor * output;
        omni::vocoder::voc_hg2_graph_binding binding;

        explicit slot(int64_t length) {
            input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, length);
            ggml_set_input(input);
            output = ggml_scale(ctx.get(), input, 2.0f);
            ggml_set_output(output);
            ggml_build_forward_expand(graph, output);
        }
    };

    slot small(128);
    slot large(16384);
    auto run = [&](slot & s, float value) {
        const bool bound = s.binding.bind(arena.get(), s.ctx.get(), s.graph);
        CHECK(bound);
        if (!bound) {
            return;
        }
        const std::vector<float> input(ggml_nelements(s.input), value);
        std::vector<float> output(input.size());
        ggml_backend_tensor_set(s.input, input.data(), 0, ggml_nbytes(s.input));
        CHECK(ggml_backend_graph_compute(backend.get(), s.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(s.output, output.data(), 0, ggml_nbytes(s.output));
        CHECK(std::all_of(output.begin(), output.end(), [&](float sample) { return sample == value * 2.0f; }));
    };

    run(small, 1.0f);
    const auto small_gen = ggml_gallocr_get_alloc_gen(arena.get());
    run(large, 2.0f);
    const auto large_gen = ggml_gallocr_get_alloc_gen(arena.get());
    CHECK(large_gen != small_gen);
    run(small, 3.0f);
    run(large, 4.0f);
    CHECK(ggml_gallocr_get_alloc_gen(arena.get()) == large_gen);
}

// Heap-allocated fake WebSocket transport. Destroyed immediately after session
// teardown so ASan immediately flags any dangling use-after-free.
struct FakeWebSocket {
    std::atomic<bool> open{true};
    std::mutex send_mtx;
    std::vector<std::string> sent;
    std::vector<uint8_t> guard_canary;

    FakeWebSocket() : guard_canary(256, 0xA5) {}

    ~FakeWebSocket() {
        open.store(false);
        std::fill(guard_canary.begin(), guard_canary.end(), 0xFE);
    }

    bool is_open() const {
        return open.load(std::memory_order_acquire);
    }

    bool send(const std::string & data) {
        if (!is_open()) {
            return false;
        }
        std::lock_guard<std::mutex> lk(send_mtx);
        if (!is_open()) {
            return false;
        }
        // Touch heap-owned canary so ASan catches any use after destruction.
        if (guard_canary.empty() || guard_canary[0] != 0xA5) {
            return false;
        }
        sent.push_back(data);
        return true;
    }

    void close(int /*status*/ = 1000, const std::string & /*reason*/ = "") {
        open.store(false, std::memory_order_release);
    }
};

// ----------------------------------------------------------------------------
// Case 1: Dangling WS pointer UAF stress across T2W callbacks, /close, reuse
// ----------------------------------------------------------------------------
void test_ws_audio_cb_and_reuse_uaf_stress() {
    auto octx = std::make_shared<omni_context>();
    std::atomic<bool> stop_emitter{false};
    std::atomic<int>  emitted_chunks{0};

    // Continuous background T2W emitter hammering omni_invoke_audio_output_cb
    std::thread t2w_emitter([&]() {
        const float samples[16] = {
            0.1f, -0.1f, 0.25f, -0.25f, 0.5f, -0.5f, 0.0f, 0.75f,
            -0.75f, 0.125f, -0.125f, 0.3f, -0.3f, 0.4f, -0.4f, 0.2f,
        };
        while (!stop_emitter.load(std::memory_order_relaxed)) {
            omni_invoke_audio_output_cb(octx.get(), samples, 16, 24000, false, octx->audio_generation.load());
            // Also feed degenerate inputs occasionally to verify defensive guards
            omni_invoke_audio_output_cb(octx.get(), nullptr, 16, 24000, false, octx->audio_generation.load());
            omni_invoke_audio_output_cb(octx.get(), samples, 0, 24000, false, octx->audio_generation.load());
            omni_invoke_audio_output_cb(octx.get(), samples, -4, 24000, false, octx->audio_generation.load());
            emitted_chunks.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::yield();
        }
    });

    SessionManager session_mgr;

    for (int iter = 0; iter < 60; ++iter) {
        auto fake_ws = std::make_unique<FakeWebSocket>();
        auto ws_lease = std::make_shared<WsTransportLease<FakeWebSocket>>(fake_ws.get());
        auto audio_state = std::make_shared<WsAudioCallbackState<FakeWebSocket>>();
        audio_state->ws_lease = ws_lease;

        const std::string sid = session_mgr.allocate();
        CHECK(!sid.empty());
        CHECK(session_mgr.activate(sid, octx));
        audio_state->session_id = sid;
        audio_state->response_id = sid + "_resp_1";
        audio_state->response_generation = octx->audio_generation.load();
        audio_state->accumulate = (iter % 3 == 0);

        session_mgr.set_close_callback(sid, [ws_lease, sid]() {
            auto guard = ws_lease->acquire();
            if (!guard) {
                return;
            }
            guard.get()->send(make_session_closed(sid, "client_closed").dump());
            guard.get()->close(1000, "client_closed");
        });

        omni_set_audio_output_cb(
            octx.get(),
            [audio_state, ctx = octx.get()](const float * samples, int n_samples, int /*sr*/, bool /*is_final*/, uint64_t generation) {
                audio_state->on_audio_chunk(
                    samples, n_samples, generation,
                    [&](uint64_t g) { return g == ctx->audio_generation.load(); },
                    [&](FakeWebSocket & active_ws,
                        const std::string & s,
                        const std::string & r,
                        std::chrono::steady_clock::time_point, const auto & accept_write) {
                        if (!accept_write()) {
                            return;
                        }
                        std::string b64 = float32_pcm_to_b64(samples, static_cast<size_t>(n_samples));
                        active_ws.send(make_audio_delta(s, r, b64).dump());
                    });
            });

        // Race a concurrent HTTP /close transport close on odd iterations.
        std::thread close_racer;
        if ((iter % 2) == 1) {
            close_racer = std::thread([&session_mgr, sid]() {
                std::this_thread::yield();
                session_mgr.request_transport_close(sid);
            });
        }

        // Let T2W emitter fire a few chunks into the live session.
        std::this_thread::sleep_for(std::chrono::microseconds(250));

        // Simulate exit path (matching ws_handler.cpp finalize_session order):
        // detach audio_state, clear callback (or prepare_for_reuse), clear close
        // callback, wait for all in-flight leases, THEN send terminal session.closed
        // (ensuring no audio_delta can trail session.closed), then DESTROY FakeWebSocket.
        audio_state->detach();
        if ((iter % 4) == 0) {
            // Exercise omni_prepare_for_reuse clearing audio_output_cb directly.
            omni_prepare_for_reuse(octx.get());
        } else {
            omni_clear_audio_output_cb(octx.get());
        }
        session_mgr.clear_close_callback(sid);
        ws_lease->detach_and_wait();

        if (fake_ws->is_open()) {
            fake_ws->send(make_session_closed(sid, "client_disconnected").dump());
            // Because audio callbacks were already detached and drained, the last
            // frame recorded on fake_ws must be session.closed (never a trailing audio_delta).
            std::lock_guard<std::mutex> slk(fake_ws->send_mtx);
            CHECK(!fake_ws->sent.empty() &&
                  fake_ws->sent.back().find("\"session.closed\"") != std::string::npos);
        }

        // Free FakeWebSocket on the heap while T2W emitter and close_racer are still active.
        fake_ws.reset();

        if (close_racer.joinable()) {
            close_racer.join();
        }
        session_mgr.close(sid);

        // Callback must remain cleared after teardown/reuse.
        {
            std::lock_guard<std::mutex> lk(octx->audio_output_cb_mtx);
            CHECK(!static_cast<bool>(octx->audio_output_cb));
        }
    }

    stop_emitter.store(true, std::memory_order_relaxed);
    t2w_emitter.join();
    CHECK(emitted_chunks.load() > 0);

    // Verify non-streaming accumulate mode captures samples cleanly and ignores invalid inputs.
    {
        auto fake_ws = std::make_unique<FakeWebSocket>();
        auto ws_lease = std::make_shared<WsTransportLease<FakeWebSocket>>(fake_ws.get());
        auto state = std::make_shared<WsAudioCallbackState<FakeWebSocket>>();
        state->ws_lease = ws_lease;
        state->accumulate = true;

        const float pcm[4] = {0.25f, -0.25f, 0.5f, -0.5f};
        omni_context ctx;
        ctx.audio_generation = 3;
        const auto first = omni_advance_audio_generation(&ctx);
        state->begin_response("first", first, std::chrono::steady_clock::now());
        state->accumulate = true;
        const auto is_current = [&](uint64_t generation) { return generation == ctx.audio_generation.load(); };
        const auto unexpected_send = [](FakeWebSocket &, const std::string &, const std::string &, auto, const auto &) {
            CHECK_MSG(false, "must not emit invalid or stale audio, or emit while accumulating");
        };
        state->on_audio_chunk(nullptr, 4, first, is_current, unexpected_send);
        state->on_audio_chunk(pcm, 0, first, is_current, unexpected_send);
        state->on_audio_chunk(pcm, 4, first - 1, is_current, unexpected_send);
        state->on_audio_chunk(pcm, 4, first, is_current, unexpected_send);
        CHECK(state->accum.size() == 4u);
        CHECK(std::fabs(state->accum[2] - 0.5f) < 1e-6f);

        state->accumulate = false;
        uint64_t second = 0;
        state->on_audio_chunk(pcm, 4, first, is_current,
            [&](FakeWebSocket &, const std::string &, const std::string & id, auto, const auto & accept_write) {
                CHECK(id == "first");
                // Transition while the callback is preparing PCM for its socket write.
                second = omni_advance_audio_generation(&ctx);
                state->begin_response("second", second, std::chrono::steady_clock::now());
                CHECK(!accept_write());
            });
        CHECK(second == first + 1);
        CHECK(state->accum.empty());
        state->on_audio_chunk(pcm, 4, first, is_current, unexpected_send);
        CHECK(!state->emitted_audio);
        state->on_audio_chunk(pcm, 4, second, is_current,
            [](FakeWebSocket & socket, const std::string &, const std::string & id, auto, const auto & accept_write) {
                if (accept_write()) {
                    socket.send(id);
                }
            });
        CHECK(fake_ws->sent == std::vector<std::string>{"second"});
        CHECK(state->emitted_audio);

        state->detach();
        ws_lease->detach_and_wait();
        fake_ws.reset();
    }
}

void test_ws_duplex_tick_keeps_inflight_audio() {
    FakeWebSocket ws;
    omni_context ctx;
    WsAudioCallbackState<FakeWebSocket> audio;
    audio.ws_lease = std::make_shared<WsTransportLease<FakeWebSocket>>(&ws);
    const auto generation = ctx.audio_generation.load();
    const auto current = [&](uint64_t g) { return g == ctx.audio_generation.load(); };
    const float pcm = 0.25f;
    audio.begin_response("tick1", generation, std::chrono::steady_clock::now());
    audio.on_audio_chunk(&pcm, 1, generation, current,
        [&](auto & transport, const auto &, const auto & id, auto, const auto & accept) {
            // The next full-duplex tick starts while this PCM is being prepared;
            // the speech continues in the same generation.
            audio.begin_response("tick2", generation, std::chrono::steady_clock::now());
            const bool allowed = accept();
            CHECK(allowed);
            if (allowed) transport.send(id);
        });
    CHECK(ws.sent == std::vector<std::string>{"tick1"});
    // PCM of the earlier response does not make tick2 a speaking response.
    CHECK(!audio.emitted_audio);

    audio.on_audio_chunk(&pcm, 1, generation, current,
        [&](auto &, const auto &, const auto &, auto, const auto & accept) {
            // A replacement turn or barge-in still fences pending PCM.
            audio.begin_response("replacement", omni_advance_audio_generation(&ctx),
                                 std::chrono::steady_clock::now());
            CHECK(!accept());
        });
    CHECK(ws.sent.size() == 1);
    CHECK(!audio.emitted_audio);
}

// ----------------------------------------------------------------------------
// Case 2: decode_thread (octx_mutex) vs /sessions/:id/close serialization race
// ----------------------------------------------------------------------------
void test_force_listen_then_next_append_decodes() {
    ggml_backend_load_all();
    auto model = make_duplex_hybrid_model();
    CHECK(model != nullptr);
    if (!model) return;
    auto llama_params = llama_context_default_params();
    llama_params.n_ctx = 4096;
    llama_params.n_batch = llama_params.n_ubatch = 32;
    llama_params.n_threads = llama_params.n_threads_batch = 1;
    llama_context_ptr llm(llama_init_from_model(model.get(), llama_params));
    CHECK(llm != nullptr);
    if (!llm) return;
    common_params params;
    params.n_ctx = 4096;
    params.n_batch = 32;
    params.cpuparams.n_threads = 1;
    auto ctx = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context, omni_free);
    ctx->owns_model = false;
    ctx->ctx_llama = llm.get();
    ctx->model = model.get();
    ctx->params = &params;
    ctx->duplex_mode = ctx->duplex_slot_protocol = ctx->async = true;
    ctx->media_type = 1;
    ctx->audio_voice_clone_prompt = "<|im_start|>abc abc abc";
    ctx->audio_assistant_prompt = "<|im_end|>cab cab";
    ctx->force_listen_count = 1;
    const bool started = omni_duplex_session_begin(ctx.get(), "", "");
    CHECK(started);
    if (!started) return;

    // Each force_listen append skips stream_decode, as in the WS handler.
    // Exceed the 32-frame admission limit across generations.
    uint64_t discarded_generation = 0;
    for (int index = 1; index <= 40; ++index) {
        discarded_generation = omni_advance_audio_generation(ctx.get());
        CHECK(stream_prefill(ctx.get(), "", "", index));
    }
    omni_advance_audio_generation(ctx.get());
    CHECK(stream_prefill(ctx.get(), "", "", 41));
    const OmniDuplexFrameTag discarded{40, discarded_generation};
    CHECK(!stream_decode(ctx.get(), "", -1, false, &discarded));
    const int prefix = ctx->n_past;
    CHECK(stream_decode(ctx.get(), "", -1, false));
    CHECK(ctx->n_past > prefix);
    CHECK(ctx->text_queue.size() == 1 && ctx->text_queue.front() == "__IS_LISTEN__");
}

void test_ws_response_transition_waits_for_committed_pcm() {
    using namespace std::chrono_literals;
    httplib::Server server;
    server.WebSocket("/audio", [&](const httplib::Request &, httplib::ws::WebSocket & ws) {
        omni_context ctx;
        WsAudioCallbackState<httplib::ws::WebSocket> audio;
        audio.ws_lease = std::make_shared<WsTransportLease<httplib::ws::WebSocket>>(&ws);
        const auto current = [&](uint64_t generation) { return generation == ctx.audio_generation.load(); };
        const auto advance = [&] { return omni_advance_audio_generation(&ctx); };
        audio.transition_response(ws, "first", std::chrono::steady_clock::now(), advance);
        const auto generation = ctx.audio_generation.load();
        std::promise<void> accepted, resume, attempting;
        auto ready = accepted.get_future();
        auto resume_write = resume.get_future();
        auto attempted = attempting.get_future();
        auto emit = std::async(std::launch::async, [&] {
            const float pcm = 0.25f;
            audio.on_audio_chunk(&pcm, 1, generation, current,
                [&](auto & transport, const auto &, const auto & id, auto, const auto & accept) {
                    CHECK(transport.send_if(id, [&] {
                        const bool allowed = accept();
                        accepted.set_value();
                        resume_write.wait();
                        return allowed;
                    }));
                });
        });
        const bool inside_write = ready.wait_for(2s) == std::future_status::ready;
        CHECK(inside_write);
        auto transition = std::async(std::launch::async, [&] {
            attempting.set_value();
            audio.transition_response(ws, "second", std::chrono::steady_clock::now(), advance);
        });
        CHECK(attempted.wait_for(2s) == std::future_status::ready);
        CHECK(transition.wait_for(30ms) == std::future_status::timeout);
        CHECK(current(generation));
        resume.set_value();
        emit.get();
        transition.get();
        CHECK(!current(generation));
        CHECK(ws.send("second"));
        std::string goodbye;
        ws.read(goodbye);
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    if (port <= 0) return;
    std::thread listener([&] { server.listen_after_bind(); });
    server.wait_until_ready();
    {
        httplib::ws::WebSocketClient client("ws://127.0.0.1:" + std::to_string(port) + "/audio");
        client.set_connection_timeout(5);
        client.set_read_timeout(5);
        const bool connected = client.connect();
        CHECK(connected);
        if (connected) {
            std::string event;
            CHECK(client.read(event) == httplib::ws::ReadResult::Text && event == "first");
            CHECK(client.read(event) == httplib::ws::ReadResult::Text && event == "second");
            client.send("done");
        }
    }
    server.stop();
    listener.join();
}

void test_completed_queue_delivers_last_fragment() {
    std::mutex mtx;
    std::condition_variable cv;
    for (const std::string last : { "final answer", "__IS_LISTEN__" }) {
        std::deque<std::string> queue{"first", last};
        bool done = true;
        std::string frag;
        CHECK(poll_omni_ws_fragment(mtx, cv, queue, done, frag) && frag == "first");
        CHECK(poll_omni_ws_fragment(mtx, cv, queue, done, frag) && frag == last);
        CHECK(!poll_omni_ws_fragment(mtx, cv, queue, done, frag));
    }
}

void test_decode_vs_close_serialization_race() {
    auto octx = std::make_shared<omni_context>();
    std::mutex octx_mutex;
    SessionManager session_mgr;

    std::atomic<int> in_decode{0};
    std::atomic<int> overlap_detected{0};

    for (int iter = 0; iter < 40; ++iter) {
        octx->break_event.store(false);
        {
            std::lock_guard<std::mutex> lk(octx->text_mtx);
            octx->text_queue.clear();
            octx->text_done_flag = false;
            octx->text_streaming = true;
        }

        auto fake_ws = std::make_unique<FakeWebSocket>();
        auto ws_lease = std::make_shared<WsTransportLease<FakeWebSocket>>(fake_ws.get());

        const std::string sid = session_mgr.allocate();
        CHECK(!sid.empty());
        CHECK(session_mgr.activate(sid, octx));
        session_mgr.set_close_callback(sid, [ws_lease, sid]() {
            auto guard = ws_lease->acquire();
            if (!guard) {
                return;
            }
            guard.get()->send(make_session_closed(sid, "client_closed").dump());
            guard.get()->close(1000, "client_closed");
        });

        std::atomic<bool> decode_entered{false};

        // Matches ws_handler.cpp decode_thread serialization contract:
        // hold octx_mutex for the entire duration of stream_decode.
        std::thread decode_thread([&]() {
            std::lock_guard<std::mutex> lock(octx_mutex);
            if (octx->break_event.load() || !session_mgr.is_active(sid)) {
                {
                    std::lock_guard<std::mutex> lk(octx->text_mtx);
                    octx->text_done_flag = true;
                }
                octx->text_cv.notify_all();
                return;
            }
            in_decode.fetch_add(1, std::memory_order_acq_rel);
            decode_entered.store(true, std::memory_order_release);

            // Simulate multi-step generation checking break_event.
            for (int step = 0; step < 50 && !octx->break_event.load(); ++step) {
                octx->n_past = step;
                {
                    std::lock_guard<std::mutex> lk(octx->text_mtx);
                    octx->text_queue.push_back("tok");
                }
                octx->text_cv.notify_one();
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }

            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_done_flag = true;
            }
            octx->text_cv.notify_all();
            in_decode.fetch_sub(1, std::memory_order_acq_rel);
        });

        // Closing cancels under the session id lock. The handler remains
        // the sole owner until it has joined the decoder and detached the lease.
        std::promise<void> cancellation;
        auto cancelled = cancellation.get_future();
        std::thread http_close([&]() {
            if ((iter % 2) == 0) {
                while (!decode_entered.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
            CHECK(session_mgr.request_stop(sid));
            CHECK(session_mgr.request_stop(sid));
            cancellation.set_value();
            CHECK(session_mgr.wait_closed(sid, std::chrono::seconds(5)));
        });

        cancelled.wait();
        CHECK(session_mgr.has_live_session());
        CHECK(!session_mgr.is_active(sid));
        CHECK(session_mgr.allocate().empty());
        CHECK(!session_mgr.wait_closed(sid, std::chrono::milliseconds(0)));
        decode_thread.join();
        session_mgr.clear_close_callback(sid);
        ws_lease->detach_and_wait();
        {
            std::lock_guard<std::mutex> lock(octx_mutex);
            if (in_decode.load(std::memory_order_acquire) != 0) {
                overlap_detected.fetch_add(1, std::memory_order_relaxed);
            }
            octx->break_event.store(false);
            CHECK(octx->generation_interrupted());
            omni_prepare_for_reuse(octx.get());
            session_mgr.close(sid);
            octx->session_stop_event.store(false);
        }
        const auto next = session_mgr.allocate();
        CHECK(session_mgr.activate(next, octx));
        CHECK(!session_mgr.request_stop(sid));
        CHECK(!octx->generation_interrupted());
        http_close.join();
        session_mgr.close(next);
        fake_ws.reset();

        // Stale close query after close must see null.
        CHECK(session_mgr.get_active_octx(sid) == nullptr);
        CHECK(!session_mgr.is_active(sid));
    }

    CHECK_MSG(overlap_detected.load() == 0,
              "omni_prepare_for_reuse must never overlap with active stream_decode");
}

// ----------------------------------------------------------------------------
// Case 3: SessionManager concurrent multi-instance UUID & lifecycle safety
// ----------------------------------------------------------------------------
void test_session_manager_concurrent_uuids() {
    constexpr int kThreads = 8;
    constexpr int kPerThread = 64;
    std::vector<std::vector<std::string>> ids(kThreads);
    std::vector<std::thread> threads;

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([t, &ids]() {
            SessionManager mgr;
            auto octx = std::make_shared<omni_context>();
            ids[t].reserve(kPerThread);
            for (int i = 0; i < kPerThread; ++i) {
                std::string sid = mgr.allocate();
                CHECK(sid.size() == 32u);
                // Second allocate while active/uninitialized must fail-fast.
                CHECK(mgr.allocate().empty());
                CHECK(mgr.activate(sid, octx));
                CHECK(mgr.is_active(sid));
                CHECK(mgr.get_active_octx(sid) == octx);
                mgr.close(sid);
                CHECK(!mgr.has_active());
                ids[t].push_back(std::move(sid));
            }
        });
    }

    for (auto & th : threads) {
        th.join();
    }

    std::set<std::string> unique_ids;
    for (const auto & vec : ids) {
        for (const auto & id : vec) {
            unique_ids.insert(id);
        }
    }
    CHECK(unique_ids.size() == static_cast<size_t>(kThreads * kPerThread));
}

// ----------------------------------------------------------------------------
// Case 4: Exhaustive valid + malformed WAV parsing checks
// ----------------------------------------------------------------------------
void append_u16(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_u32(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_tag(std::vector<uint8_t> & buf, const char tag[4]) {
    buf.insert(buf.end(), tag, tag + 4);
}

std::vector<uint8_t> build_wav(
        uint16_t audio_format,
        uint16_t num_channels,
        uint32_t sample_rate,
        uint16_t bits_per_sample,
        const std::vector<int16_t> & samples,
        bool add_odd_junk = false,
        bool data_before_fmt = false) {
    std::vector<uint8_t> body;

    auto emit_fmt = [&]() {
        append_tag(body, "fmt ");
        append_u32(body, 16u);
        append_u16(body, audio_format);
        append_u16(body, num_channels);
        append_u32(body, sample_rate);
        const uint16_t block_align = static_cast<uint16_t>(num_channels * (bits_per_sample / 8u));
        const uint32_t byte_rate = sample_rate * block_align;
        append_u32(body, byte_rate);
        append_u16(body, block_align);
        append_u16(body, bits_per_sample);
    };

    auto emit_data = [&]() {
        append_tag(body, "data");
        append_u32(body, static_cast<uint32_t>(samples.size() * sizeof(int16_t)));
        for (int16_t s : samples) {
            append_u16(body, static_cast<uint16_t>(s));
        }
    };

    if (add_odd_junk) {
        append_tag(body, "JUNK");
        append_u32(body, 3u); // odd chunk length -> requires 1 pad byte
        body.push_back('a');
        body.push_back('b');
        body.push_back('c');
        body.push_back(0); // RIFF word-alignment pad
    }

    if (data_before_fmt) {
        emit_data();
        emit_fmt();
    } else {
        emit_fmt();
        emit_data();
    }

    std::vector<uint8_t> wav;
    append_tag(wav, "RIFF");
    append_u32(wav, static_cast<uint32_t>(4u + body.size()));
    append_tag(wav, "WAVE");
    wav.insert(wav.end(), body.begin(), body.end());
    return wav;
}

void test_wav_parser_safety() {
    // 1. Valid mono 16-bit PCM WAV
    {
        auto wav = build_wav(1, 1, 24000, 16, {0, 16384, -16384, 32767});
        auto r = voxcpm2::parse_wav_pcm16_memory(wav);
        CHECK_MSG(r.ok(), r.error);
        CHECK(r.sample_rate == 24000);
        CHECK(r.pcm.size() == 4u);
        if (r.pcm.size() == 4u) {
            CHECK(std::fabs(r.pcm[0] - 0.0f) < 1e-6f);
            CHECK(std::fabs(r.pcm[1] - 0.5f) < 1e-6f);
            CHECK(std::fabs(r.pcm[2] + 0.5f) < 1e-6f);
        }
    }

    // 2. Valid stereo 16-bit PCM WAV with odd-length JUNK metadata + RIFF pad
    {
        auto wav = build_wav(1, 2, 16000, 16, {16384, 0, -16384, 16384}, /*add_odd_junk=*/true);
        auto r = voxcpm2::parse_wav_pcm16_memory(wav);
        CHECK_MSG(r.ok(), r.error);
        CHECK(r.sample_rate == 16000);
        CHECK(r.pcm.size() == 2u);
        if (r.pcm.size() == 2u) {
            CHECK(std::fabs(r.pcm[0] - 0.25f) < 1e-6f);
            CHECK(std::fabs(r.pcm[1] - 0.0f) < 1e-6f);
        }
    }

    // 3. Valid WAV where data chunk precedes fmt chunk
    {
        auto wav = build_wav(1, 1, 48000, 16, {8192, -8192}, false, /*data_before_fmt=*/true);
        auto r = voxcpm2::parse_wav_pcm16_memory(wav);
        CHECK_MSG(r.ok(), r.error);
        CHECK(r.sample_rate == 48000);
        CHECK(r.pcm.size() == 2u);
    }

    // 4. Empty / short / null payloads
    CHECK(!voxcpm2::parse_wav_pcm16_memory(nullptr, 0).ok());
    CHECK(!voxcpm2::parse_wav_pcm16_memory(std::vector<uint8_t>(43, 0)).ok());
    CHECK(!voxcpm2::parse_wav_pcm16_memory(std::vector<uint8_t>(44, 0)).ok());

    // 5. Negative signed chunk size (-8 == 0xFFFFFFF8) -> previously infinite loop!
    {
        std::vector<uint8_t> bad;
        append_tag(bad, "RIFF"); append_u32(bad, 36u); append_tag(bad, "WAVE");
        append_tag(bad, "JUNK"); append_u32(bad, 0xFFFFFFF8u); // -8 in int32
        bad.resize(64, 0);
        auto r = voxcpm2::parse_wav_pcm16_memory(bad);
        CHECK(!r.ok());
    }

    // 6. Oversized data chunk claiming 2 GiB in a 48-byte buffer -> previously heap OOB read!
    {
        auto bad = build_wav(1, 1, 16000, 16, {1000, 2000});
        // Overwrite "data" chunk size field (bytes 40..43) with 0x7FFFFFFF.
        bad[40] = 0xFF; bad[41] = 0xFF; bad[42] = 0xFF; bad[43] = 0x7F;
        auto r = voxcpm2::parse_wav_pcm16_memory(bad);
        CHECK(!r.ok());
    }

    // 7. bits_per_sample < 8 (0 and 4) -> previously SIGFPE divide-by-zero!
    for (uint16_t bps : {uint16_t(0), uint16_t(4), uint16_t(8), uint16_t(24), uint16_t(32)}) {
        auto bad = build_wav(1, 1, 16000, 16, {1000, 2000});
        bad[34] = static_cast<uint8_t>(bps & 0xFFu);
        bad[35] = static_cast<uint8_t>((bps >> 8) & 0xFFu);
        auto r = voxcpm2::parse_wav_pcm16_memory(bad);
        CHECK_MSG(!r.ok(), "must reject bits_per_sample=" + std::to_string(bps));
    }

    // 8. num_channels == 0 or excessive (65535)
    for (uint16_t ch : {uint16_t(0), uint16_t(32), uint16_t(65535)}) {
        auto bad = build_wav(1, 1, 16000, 16, {1000, 2000});
        bad[22] = static_cast<uint8_t>(ch & 0xFFu);
        bad[23] = static_cast<uint8_t>((ch >> 8) & 0xFFu);
        auto r = voxcpm2::parse_wav_pcm16_memory(bad);
        CHECK_MSG(!r.ok(), "must reject num_channels=" + std::to_string(ch));
    }

    // 9. Non-PCM audio_format (0, 3) and invalid sample rates (0, 500, 1000000)
    {
        auto bad_fmt = build_wav(3, 1, 16000, 16, {1000, 2000});
        CHECK(!voxcpm2::parse_wav_pcm16_memory(bad_fmt).ok());

        auto bad_sr0 = build_wav(1, 1, 0, 16, {1000, 2000});
        CHECK(!voxcpm2::parse_wav_pcm16_memory(bad_sr0).ok());

        auto bad_sr_hi = build_wav(1, 1, 1000000, 16, {1000, 2000});
        CHECK(!voxcpm2::parse_wav_pcm16_memory(bad_sr_hi).ok());
    }

    // 10. fmt chunk shorter than 16 bytes
    {
        std::vector<uint8_t> bad;
        append_tag(bad, "RIFF"); append_u32(bad, 40u); append_tag(bad, "WAVE");
        append_tag(bad, "fmt "); append_u32(bad, 8u);
        bad.insert(bad.end(), 8u, 0u);
        append_tag(bad, "data"); append_u32(bad, 4u);
        bad.insert(bad.end(), 4u, 0u);
        CHECK(!voxcpm2::parse_wav_pcm16_memory(bad).ok());
    }

    // 11. Inconsistent block_align & empty data chunk & payload cap
    {
        auto bad_align = build_wav(1, 1, 16000, 16, {1000, 2000});
        bad_align[32] = 8; bad_align[33] = 0; // claims 8 bytes/frame for mono 16-bit
        CHECK(!voxcpm2::parse_wav_pcm16_memory(bad_align).ok());

        auto empty_data = build_wav(1, 1, 16000, 16, {});
        CHECK(!voxcpm2::parse_wav_pcm16_memory(empty_data).ok());

        auto valid = build_wav(1, 1, 16000, 16, {1000, 2000, 3000, 4000});
        CHECK(!voxcpm2::parse_wav_pcm16_memory(valid, /*max_bytes=*/44u).ok());
    }

    // 12. File parser: valid WAV vs corrupt 0xFFFFFFFF data chunk (no 4 GiB OOM!)
    {
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const auto valid_path = tmp_dir / "test_omni_wav_valid.wav";
        const auto corrupt_path = tmp_dir / "test_omni_wav_corrupt.wav";

        auto valid = build_wav(1, 1, 24000, 16, {100, -200, 300});
        {
            std::ofstream f(valid_path, std::ios::binary);
            f.write(reinterpret_cast<const char *>(valid.data()), static_cast<std::streamsize>(valid.size()));
        }
        std::vector<int16_t> samples;
        int sr = 0, ch = 0;
        CHECK(voxcpm2::parse_wav_pcm16_file(valid_path.string(), samples, &sr, &ch));
        CHECK(sr == 24000 && ch == 1 && samples.size() == 3u && samples[1] == -200);

        auto corrupt = valid;
        corrupt[40] = 0xFF; corrupt[41] = 0xFF; corrupt[42] = 0xFF; corrupt[43] = 0xFF;
        {
            std::ofstream f(corrupt_path, std::ios::binary);
            f.write(reinterpret_cast<const char *>(corrupt.data()), static_cast<std::streamsize>(corrupt.size()));
        }
        CHECK(!voxcpm2::parse_wav_pcm16_file(corrupt_path.string(), samples, &sr, &ch));

        std::error_code ec;
        std::filesystem::remove(valid_path, ec);
        std::filesystem::remove(corrupt_path, ec);
    }
}

// ----------------------------------------------------------------------------
// Case 5: create_http_server() top-level exception & 404 safety over loopback
// ----------------------------------------------------------------------------
void test_http_server_exception_handler() {
    common_params params;
    params.timeout_read = 5;
    params.timeout_write = 5;

    auto svr = create_http_server(params);
    CHECK(svr != nullptr);
    if (!svr) {
        return;
    }

    svr->Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });
    svr->Post("/parse", [](const httplib::Request & req, httplib::Response & res) {
        auto parsed = nlohmann::json::parse(req.body);
        res.set_content(parsed.dump(), "application/json");
    });
    svr->Get("/boom", [](const httplib::Request &, httplib::Response &) {
        throw std::runtime_error("simulated handler failure");
    });

    // HTTP control must wake an idle WebSocket reader even if the peer
    // has not yet read or acknowledged the close frame.
    std::promise<void> reader_done;
    auto closed = reader_done.get_future();
    SessionManager sessions;
    svr->WebSocket("/shutdown", [&](const httplib::Request &, httplib::ws::WebSocket & ws) {
        auto lease = std::make_shared<WsTransportLease<httplib::ws::WebSocket>>(&ws);
        const auto sid = sessions.allocate();
        CHECK(sessions.activate(sid, std::make_shared<omni_context>(), [lease]() {
            auto guard = lease->acquire();
            if (guard) {
                guard.get()->shutdown_with_message("session.closed", httplib::ws::CloseStatus::Normal, "client_closed");
            }
        }));
        CHECK(ws.send(sid));
        std::string text;
        CHECK(ws.read(text) == httplib::ws::ReadResult::Fail);
        lease->detach_and_wait();
        sessions.close(sid);
        reader_done.set_value();
    });
    const int port = svr->bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    if (port <= 0) {
        return;
    }

    std::thread srv_thread([&]() { svr->listen_after_bind(); });
    svr->wait_until_ready();

    {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(5, 0);

        // Malformed JSON -> caught by top-level exception handler -> 400 JSON error
        auto r_bad_json = cli.Post("/parse", "{not valid json", "application/json");
        CHECK(r_bad_json != nullptr);
        if (r_bad_json) {
            CHECK(r_bad_json->status == 400);
            auto j = nlohmann::json::parse(r_bad_json->body);
            CHECK(j.contains("error") && j["error"]["type"] == "invalid_request_error");
        }

        // Unhandled std::runtime_error -> caught -> 500 JSON error
        auto r_boom = cli.Get("/boom");
        CHECK(r_boom != nullptr);
        if (r_boom) {
            CHECK(r_boom->status == 500);
            auto j = nlohmann::json::parse(r_boom->body);
            CHECK(j.contains("error") && j["error"]["type"] == "server_error");
        }

        // Unknown path -> 404 JSON error
        auto r_404 = cli.Get("/does-not-exist");
        CHECK(r_404 != nullptr);
        if (r_404) {
            CHECK(r_404->status == 404);
            auto j = nlohmann::json::parse(r_404->body);
            CHECK(j.contains("error") && j["error"]["type"] == "not_found_error");
        }

        // Server remains healthy after exceptions
        auto r_ok = cli.Get("/health");
        CHECK(r_ok != nullptr && r_ok->status == 200);
    }

    {
        httplib::ws::WebSocketClient client("ws://127.0.0.1:" + std::to_string(port) + "/shutdown");
        client.set_connection_timeout(5);
        client.set_read_timeout(5);
        const bool connected = client.connect();
        CHECK(connected);
        if (connected) {
            std::string sid;
            CHECK(client.read(sid) == httplib::ws::ReadResult::Text);
            auto stop = std::async(std::launch::async, [&]() { return sessions.request_stop(sid); });
            std::string event;
            CHECK(client.read(event) == httplib::ws::ReadResult::Text && event == "session.closed");
            CHECK(closed.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
            CHECK(client.read(event) == httplib::ws::ReadResult::Fail);
            CHECK(stop.get());
        }
    }
    svr->stop();
    if (srv_thread.joinable()) {
        srv_thread.join();
    }
}

// ----------------------------------------------------------------------------
// Case 6: Blocking-1 regression — early decode false/exception & idle client
//         disconnect before first token must never deadlock octx_mutex
// ----------------------------------------------------------------------------
void test_stream_early_exit_and_disconnect_no_deadlock() {
    auto octx = std::make_shared<omni_context>();
    std::mutex octx_mutex;

    // 6A. Worker returns false immediately without touching text_done_flag.
    {
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> op_lock(octx_mutex);
            octx->break_event.store(false);
            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_queue.clear();
                octx->text_done_flag = false;
            }

            std::thread worker([octx]() {
                OmniTextDoneGuard done_guard(octx->text_mtx, octx->text_cv, octx->text_done_flag);
                // Simulates duplex_decode() returning false early without setting text_done_flag.
                (void) octx;
            });

            bool ok = pump_omni_text_stream(
                octx->text_mtx, octx->text_cv, octx->text_queue, octx->text_done_flag,
                octx->break_event,
                [](const std::string &) { return true; },
                []() { return true; },
                std::chrono::milliseconds(50));

            worker.join();
            CHECK_MSG(ok, "early false worker exit should complete pump cleanly via OmniTextDoneGuard");
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK_MSG(elapsed_ms < 500, "early false worker exit must not hang holding octx_mutex");
        CHECK(octx_mutex.try_lock());
        octx_mutex.unlock();
    }

    // 6B. Worker throws exception; OmniTextDoneGuard + UseTtsRestoreGuard must unwind cleanly.
    {
        octx->use_tts = false;
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> op_lock(octx_mutex);
            octx->break_event.store(false);
            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_queue.clear();
                octx->text_done_flag = false;
            }

            std::thread worker([octx]() {
                OmniTextDoneGuard done_guard(octx->text_mtx, octx->text_cv, octx->text_done_flag);
                const bool prev_use_tts = octx->use_tts;
                struct UseTtsRestoreGuard {
                    omni_context * ctx;
                    bool prev;
                    ~UseTtsRestoreGuard() { ctx->use_tts = prev; }
                } restore{octx.get(), prev_use_tts};
                octx->use_tts = true;
                try {
                    throw std::runtime_error("simulated stream_decode exception");
                } catch (const std::exception &) {
                    // Caught at thread boundary; RAII guards restore use_tts and mark text_done_flag.
                }
            });

            bool ok = pump_omni_text_stream(
                octx->text_mtx, octx->text_cv, octx->text_queue, octx->text_done_flag,
                octx->break_event,
                [](const std::string &) { return true; },
                []() { return true; },
                std::chrono::milliseconds(50));

            worker.join();
            CHECK(ok);
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK_MSG(elapsed_ms < 500, "exception in decode worker must not hang consumer");
        CHECK_MSG(octx->use_tts == false, "use_tts must be restored after decode exception");
        CHECK(octx_mutex.try_lock());
        octx_mutex.unlock();
    }

    // 6C. Client disconnects before the first token is ever emitted (empty text_queue).
    {
        std::atomic<bool> sink_writable{true};
        std::atomic<bool> worker_saw_break{false};
        const auto t0 = std::chrono::steady_clock::now();

        std::thread disconnector([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            sink_writable.store(false, std::memory_order_release);
        });

        {
            std::lock_guard<std::mutex> op_lock(octx_mutex);
            octx->break_event.store(false);
            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_queue.clear();
                octx->text_done_flag = false;
            }

            std::thread worker([octx, &worker_saw_break]() {
                OmniTextDoneGuard done_guard(octx->text_mtx, octx->text_cv, octx->text_done_flag);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!octx->break_event.load() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                worker_saw_break.store(octx->break_event.load(), std::memory_order_release);
            });

            bool ok = pump_omni_text_stream(
                octx->text_mtx, octx->text_cv, octx->text_queue, octx->text_done_flag,
                octx->break_event,
                [](const std::string &) { return true; },
                [&]() { return sink_writable.load(std::memory_order_acquire); },
                std::chrono::milliseconds(25));

            worker.join();
            CHECK_MSG(!ok, "pump must return false when client disconnects before first token");
        }

        disconnector.join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK_MSG(worker_saw_break.load(), "idle disconnect must set break_event to abort worker");
        CHECK_MSG(elapsed_ms < 1000, "idle disconnect must release octx_mutex promptly");
        CHECK(octx_mutex.try_lock());
        octx_mutex.unlock();
    }
}

// ----------------------------------------------------------------------------
// Case 7: Blocking-2 regression — UNINITIALIZED WS session window must be
//         reported as live so /v1/stream/omni_init rejects concurrent init
// ----------------------------------------------------------------------------
void test_session_uninitialized_window_blocks_omni_init() {
    SessionManager mgr;
    auto octx = std::make_shared<omni_context>();

    CHECK(!mgr.has_live_session());
    CHECK(!mgr.has_active());

    // Allocate enters UNINITIALIZED (before activate()).
    const std::string sid1 = mgr.allocate();
    CHECK(!sid1.empty());
    CHECK_MSG(mgr.has_live_session(), "UNINITIALIZED session must be visible to /omni_init guard");
    CHECK(!mgr.has_active());
    CHECK(mgr.has_session(sid1));
    CHECK(!mgr.is_active(sid1));

    // Closing directly from UNINITIALIZED (e.g. fail_fast during prefill) releases the guard.
    mgr.close(sid1);
    CHECK(!mgr.has_live_session());
    CHECK(!mgr.has_active());

    // Allocate -> activate -> close full lifecycle.
    const std::string sid2 = mgr.allocate();
    CHECK(!sid2.empty());
    CHECK(mgr.has_live_session());
    CHECK(!mgr.has_active());

    CHECK(mgr.activate(sid2, octx));
    CHECK(mgr.has_live_session());
    CHECK(mgr.has_active());

    mgr.close(sid2);
    CHECK(!mgr.has_live_session());
    CHECK(!mgr.has_active());
}

} // namespace

void test_simplex_prefill_barrier() {
    using namespace std::chrono;
    LLMThreadInfo first(1);
    LLMThreadInfo other(1);
    LLMThreadInfo::Batch batch;
    first.start_worker();
    other.start_worker();
    auto input = std::make_unique<omni_embeds>();
    input->index = 42;
    CHECK(first.submit(std::move(input)));

    // Initially the first turn is queued but the worker has not run yet.
    auto decoder = std::async(std::launch::async, [&] { return first.wait_for_prefill(); });
    CHECK(decoder.wait_for(milliseconds(10)) == std::future_status::timeout);
    CHECK(first.take_batch(batch));
    CHECK(batch.size() == 1 && batch.front()->index == 42);
    CHECK(other.wait_for_prefill()); // independent context, nothing queued
    CHECK(decoder.wait_for(milliseconds(10)) == std::future_status::timeout);

    // More frames arrived while the KV writes for the first one ran.
    CHECK(first.submit(std::make_unique<omni_embeds>()));
    first.finish_batch();
    CHECK(decoder.wait_for(milliseconds(10)) == std::future_status::timeout);
    CHECK(first.take_batch(batch));
    CHECK(decoder.wait_for(milliseconds(10)) == std::future_status::timeout);
    first.finish_batch();
    if (decoder.wait_for(seconds(2)) != std::future_status::ready) {
        first.stop_worker();
    }
    CHECK(decoder.get());

    // Shutdown unblocks an encoder waiting for space and a waiting decoder.
    CHECK(first.submit(std::make_unique<omni_embeds>()));
    auto encoder = std::async(std::launch::async, [&] {
        return first.submit(std::make_unique<omni_embeds>());
    });
    auto cancelled = std::async(std::launch::async, [&] { return first.wait_for_prefill(); });
    CHECK(encoder.wait_for(milliseconds(10)) == std::future_status::timeout);
    CHECK(cancelled.wait_for(milliseconds(10)) == std::future_status::timeout);
    first.stop_worker();
    CHECK(!encoder.get());
    CHECK(!cancelled.get());
    CHECK(!first.take_batch(batch));

    // No abandoned input may spill into the next session.
    first.start_worker();
    CHECK(first.wait_for_prefill());
    first.stop_worker();
    other.stop_worker();
}

void test_stream_metrics() {
    omni_context ctx;
    ctx.n_past = 55;
    ctx.begin_decode_metrics();
    CHECK(ctx.published_decode_start.load() == 55);
    CHECK(ctx.published_kv_length.load() == 55);

    std::atomic<bool> finish{false};
    std::thread reader([&] {
        while (!finish.load()) {
            const int kv = ctx.published_kv_length.load(std::memory_order_relaxed);
            const int tts = ctx.published_tts_length.load(std::memory_order_relaxed);
            CHECK(kv >= 55 && kv <= 1055);
            CHECK(tts >= 0 && tts <= 1000);
        }
    });
    for (int i = 0; i < 1000; ++i) {
        ctx.append_tts_token(i);
        ++ctx.n_past;
        ctx.publish_kv_length();
    }
    ctx.discard_last_tts_token();
    finish.store(true);
    reader.join();
    CHECK(ctx.published_kv_length.load() - ctx.published_decode_start.load() == 1000);
    CHECK(ctx.published_tts_length.load() == 999);
    ctx.clear_tts_history();
    CHECK(ctx.published_tts_length.load() == 0);
}

// ----------------------------------------------------------------------------
// Case 8: session.init duplex options are validated at both payload levels
// ----------------------------------------------------------------------------
void test_session_init_duplex_config_parsing() {
    auto make_init = [](const json & payload) {
        json msg = json::object();
        msg["type"] = "session.init";
        msg["payload"] = payload;
        return parse_session_init(msg);
    };
    auto one = [](const char * key, const json & value) {
        json o = json::object();
        o[key] = value;
        return o;
    };

    // Omitted or null fields keep defaults and do not claim an explicit override.
    {
        ParsedSessionInit init = make_init(json::object());
        CHECK(init.ok);
        CHECK(init.session_config.ls_decision_mode == "auto");
        CHECK(std::fabs(init.session_config.ls_speak_threshold - 0.3f) < 1e-6f);
        CHECK(init.session_config.duplex_slot_protocol == -1);
        CHECK(!init.session_config.has_ls_decision_mode);
        CHECK(!init.session_config.has_ls_speak_threshold);
        CHECK(!init.session_config.has_duplex_slot_protocol);

        json nulls = json::object();
        nulls["ls_decision_mode"] = nullptr;
        nulls["ls_speak_threshold"] = nullptr;
        nulls["duplex_slot_protocol"] = nullptr;
        SessionConfig cfg;
        std::string err;
        CHECK(parse_session_config(nulls, cfg, err));
        CHECK(!cfg.has_ls_decision_mode && !cfg.has_ls_speak_threshold && !cfg.has_duplex_slot_protocol);
    }

    // Payload-level values are accepted; payload.config overrides them.
    {
        json payload = json::object();
        payload["ls_decision_mode"] = "binary";
        payload["ls_speak_threshold"] = 0.25;
        payload["duplex_slot_protocol"] = 1;
        ParsedSessionInit init = make_init(payload);
        CHECK(init.ok);
        CHECK(init.session_config.ls_decision_mode == "binary");
        CHECK(std::fabs(init.session_config.ls_speak_threshold - 0.25f) < 1e-6f);
        CHECK(init.session_config.duplex_slot_protocol == 1);
        CHECK(init.session_config.has_ls_decision_mode);
        CHECK(init.session_config.has_ls_speak_threshold);
        CHECK(init.session_config.has_duplex_slot_protocol);

        json cfg = json::object();
        cfg["ls_decision_mode"] = "logit_bias";
        cfg["ls_speak_threshold"] = 1.0;
        cfg["duplex_slot_protocol"] = 0;
        payload["config"] = cfg;
        ParsedSessionInit overridden = make_init(payload);
        CHECK(overridden.ok);
        CHECK(overridden.session_config.ls_decision_mode == "logit_bias");
        CHECK(std::fabs(overridden.session_config.ls_speak_threshold - 1.0f) < 1e-6f);
        CHECK(overridden.session_config.duplex_slot_protocol == 0);
    }

    // Invalid types, enum values, bounds, and integers must be rejected.
    const std::vector<json> invalid = {
        one("ls_decision_mode", "AUTO"),
        one("ls_decision_mode", 1),
        one("ls_speak_threshold", -0.01),
        one("ls_speak_threshold", 1.01),
        one("ls_speak_threshold", "0.25"),
        one("duplex_slot_protocol", 2),
        one("duplex_slot_protocol", -2),
        one("duplex_slot_protocol", 1.0),
        one("duplex_slot_protocol", true),
        one("duplex_slot_protocol", json(std::numeric_limits<uint64_t>::max())),
        one("duplex_slot_protocol", json(std::numeric_limits<int64_t>::min())),
        one("duplex_slot_protocol", json(std::numeric_limits<int64_t>::max())),
    };
    for (const json & obj : invalid) {
        SessionConfig cfg;
        std::string err;
        CHECK_MSG(!parse_session_config(obj, cfg, err), obj.dump());
        CHECK(!err.empty());
    }

    // Out-of-range integers must never narrow into an allowed -1/0/1 value.
    {
        json payload = json::object();
        payload["duplex_slot_protocol"] = json(std::numeric_limits<uint64_t>::max());
        ParsedSessionInit init = make_init(payload);
        CHECK(!init.ok);
        CHECK(!init.error.empty());

        json nested = json::object();
        nested["config"] = payload;
        ParsedSessionInit nested_init = make_init(nested);
        CHECK(!nested_init.ok);
        CHECK(!nested_init.error.empty());
    }
}

static void test_short_t2w_vocoder_seam() {
    using omni::flow::Token2Wav;
    using namespace omni::flow::token2wav_utils;
    constexpr int overlap = Token2Wav::kSourceCacheLen;
    constexpr int first_samples = 26 * Token2Wav::kSamplesPerMel;
    constexpr int next_samples = 50 * Token2Wav::kSamplesPerMel;
    const auto signal = [](int i) { return 0.01f * std::sin(i * 0.03f); };

    std::vector<float> first(first_samples);
    for (int i = 0; i < first_samples; ++i) {
        first[i] = signal(i);
    }
    std::vector<float> tail;
    crop_t_tail_b1(first, overlap, tail);
    first.resize(Token2Wav::emitted_samples(first.size(), false));

    std::vector<float> next(overlap + next_samples);
    for (size_t i = 0; i < next.size(); ++i) {
        next[i] = signal(first.size() + i);
    }
    std::vector<float> fade;
    ensure_hamming_window_2n(overlap, fade);
    fade_in_out_b1(next, tail, fade, overlap);
    CHECK(next.size() == overlap + next_samples);
    CHECK(std::abs(first.back() - next.front()) < 0.0012f);
    CHECK(std::abs(next[overlap - 1] - next[overlap]) < 0.0012f);
    CHECK(next[overlap] == signal(first_samples));
    CHECK(first.size() + Token2Wav::emitted_samples(next.size(), true) == first_samples + next_samples);
}

static void test_hift_snake_cast() {
    using omni::vocoder::hifigan2::hg2_snake;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({2 * 1024 * 1024, nullptr, false}), ggml_free);
    CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }
    constexpr int time = 67;
    constexpr int channels = 3;
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, time, 2);
    auto * input = static_cast<float *>(x->data);
    for (int64_t i = 0; i < ggml_nelements(x); ++i) {
        input[i] = 64.0f * std::sin(float(i) * 0.2f);
    }
    auto * view = ggml_permute(ctx.get(), x, 1, 0, 2, 3);
    auto * alpha = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, channels);
    const float slopes[channels] = {0.0f, 1e-8f, -1.25f};
    std::memcpy(alpha->data, slopes, sizeof(slopes));

    auto * snake_f32 = hg2_snake::hg_snake_build_graph(ctx.get(), view, alpha, true);
    auto * fused = hg2_snake::hg_snake_build_graph(ctx.get(), view, alpha, true, true);
    CHECK(snake_f32 != nullptr && fused != nullptr && fused->type == GGML_TYPE_F16);
    if (!snake_f32 || !fused || fused->type != GGML_TYPE_F16) {
        return;
    }
    auto * separate = ggml_cast(ctx.get(), snake_f32, GGML_TYPE_F16);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, separate);
    ggml_build_forward_expand(graph, fused);
    for (int threads : {1, 4}) {
        const auto status = ggml_graph_compute_with_ctx(ctx.get(), graph, threads);
        CHECK(status == GGML_STATUS_SUCCESS);
        if (status != GGML_STATUS_SUCCESS) {
            return;
        }
        CHECK(std::memcmp(separate->data, fused->data, ggml_nbytes(fused)) == 0);
        const auto * result = static_cast<const ggml_fp16_t *>(fused->data);
        for (int b = 0; b < 2; ++b) {
            for (int t = 0; t < time; ++t) {
                CHECK(result[b * channels * time + t] == ggml_fp32_to_fp16(input[(b * time + t) * channels]));
            }
        }
    }
}

static void test_causal_hift_pcm() {
    using namespace omni::vocoder::hifigan2;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({32 * 1024 * 1024, nullptr, false}), ggml_free);
    CHECK(context != nullptr);
    if (!context) {
        return;
    }
    auto * ctx = context.get();
    const auto weight = [ctx](int64_t kernel, int64_t in, int64_t out) {
        auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kernel, in, out);
        auto * data = static_cast<ggml_fp16_t *>(w->data);
        for (int64_t i = 0; i < ggml_nelements(w); ++i) {
            data[i] = ggml_fp32_to_fp16(float(i % 17 - 8) / float(32 * kernel * in));
        }
        return w;
    };
    const auto bias = [ctx](int64_t channels, float value = 0.015625f) {
        auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        auto * data = static_cast<float *>(b->data);
        std::fill_n(data, channels, value);
        return b;
    };
    const auto block = [&](hg2_resblock & rb, int channels, int kernel) {
        for (const int dilation : {1, 3, 5}) {
            rb.convs1.push_back({weight(kernel, channels, channels), bias(channels),
                                 kernel, dilation, (kernel - 1) * dilation, true});
            rb.convs2.push_back({weight(kernel, channels, channels), bias(channels),
                                 kernel, 1, kernel - 1, true});
            rb.activations1_alpha.push_back(bias(channels, dilation == 3 ? 0.0f : 0.75f));
            rb.activations2_alpha.push_back(bias(channels, 0.5f));
        }
    };

    hg2_hift_generator gen;
    gen.is_causal = true;
    CHECK(gen.dsp.hg_stft16_params_init(ctx));
    gen.conv_pre_weight = weight(5, 80, 9);
    gen.conv_pre_bias = bias(9);
    gen.up0_weight = weight(16, 9, 7);
    gen.up0_bias = bias(7);
    gen.up1_weight = weight(10, 7, 5);
    gen.up1_bias = bias(5);
    gen.up2_weight = weight(6, 5, 3);
    gen.up2_bias = bias(3);
    gen.source_down0_weight = weight(16, 18, 7);
    gen.source_down0_bias = bias(7);
    gen.source_down1_weight = weight(4, 18, 5);
    gen.source_down1_bias = bias(5);
    gen.source_down2_weight = weight(1, 18, 3);
    gen.source_down2_bias = bias(3);
    block(gen.source_rb0, 7, 7);
    block(gen.source_rb1, 5, 7);
    block(gen.source_rb2, 3, 11);
    gen.resblocks.resize(9);
    int index = 0;
    for (const int channels : {7, 5, 3}) {
        for (const int kernel : {3, 7, 11}) {
            block(gen.resblocks[index++], channels, kernel);
        }
    }
    gen.conv_post_weight = weight(7, 3, 18);
    gen.conv_post_bias = bias(18);

    constexpr int frames = 3;
    auto * mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, frames);
    auto * source = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, frames * gen.HG2_SAMPLES_PER_MEL);
    for (auto * input : {mel, source}) {
        auto * data = static_cast<float *>(input->data);
        for (int64_t i = 0; i < ggml_nelements(input); ++i) {
            data[i] = 0.125f * std::sin(float(i) * 0.0625f);
        }
    }

    ggml_tensor * reference = nullptr;
    CHECK(gen.build_graph_decode(ctx, mel, source, &reference));
    gen.use_cpu_custom_ops = true;
    ggml_tensor * optimized = nullptr;
    CHECK(gen.build_graph_decode(ctx, mel, source, &optimized));
    if (!reference || !optimized) {
        return;
    }
    CHECK(reference->ne[0] == source->ne[0]);
    CHECK(optimized->ne[0] == reference->ne[0]);
    if (optimized->ne[0] != reference->ne[0]) {
        return;
    }

    auto * graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, optimized);
    const auto * expected = static_cast<const float *>(reference->data);
    const auto * actual = static_cast<const float *>(optimized->data);
    std::vector<float> single_thread;
    for (int threads : {1, 4}) {
        const auto status = ggml_graph_compute_with_ctx(ctx, graph, threads);
        CHECK(status == GGML_STATUS_SUCCESS);
        if (status != GGML_STATUS_SUCCESS) {
            return;
        }
        float max_error = 0.0f;
        for (int64_t i = 0; i < optimized->ne[0]; ++i) {
            CHECK(std::isfinite(expected[i]));
            CHECK(std::isfinite(actual[i]));
            CHECK(std::abs(actual[i]) <= gen.audio_limit);
            max_error = std::max(max_error, std::abs(actual[i] - expected[i]));
        }
        CHECK_MSG(max_error < 1e-5f, std::to_string(max_error));
        if (single_thread.empty()) {
            single_thread.assign(actual, actual + optimized->ne[0]);
        } else {
            CHECK(std::equal(single_thread.begin(), single_thread.end(), actual));
        }
    }
}

int main() {
    test_vocoder_windowed_frames();
    test_vocoder_stft_roundtrip();
    test_vocoder_istft16_fused();
    test_vocoder_graph_cache_keys();
    test_vocoder_graph_arena_growth();
    test_short_t2w_vocoder_seam();
    test_stream_metrics();
    test_simplex_prefill_barrier();
    test_ws_audio_cb_and_reuse_uaf_stress();
    test_ws_duplex_tick_keeps_inflight_audio();
    test_ws_response_transition_waits_for_committed_pcm();
    test_force_listen_then_next_append_decodes();
    test_completed_queue_delivers_last_fragment();
    test_decode_vs_close_serialization_race();
    test_session_manager_concurrent_uuids();
    test_wav_parser_safety();
    test_http_server_exception_handler();
    test_stream_early_exit_and_disconnect_no_deadlock();
    test_session_uninitialized_window_blocks_omni_init();
    test_session_init_duplex_config_parsing();
    test_hift_snake_cast();
    test_causal_hift_pcm();

    const int failures = g_failures.load(std::memory_order_relaxed);
    if (failures != 0) {
        std::cerr << "test-server-omni-safety FAILED (" << failures << " failures)\n";
        return 1;
    }
    std::cout << "test-server-omni-safety PASSED\n";
    return 0;
}
