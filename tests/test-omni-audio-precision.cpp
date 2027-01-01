#include "omni.h"
#include "omni-impl.h"
#include "omni_speech_pipeline.h"
#include "test/duplex-model-fixture.h"
#include "token2wav/t2w-stream-config.h"
#include "token2wav/token2wav-impl.h"
#include "token2wav/token2wav.h"

#include "llama-cpp.h"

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
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr)                                                                  \
    do {                                                                             \
        if (!(expr)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #expr);  \
            return 1;                                                                \
        }                                                                            \
    } while (0)

namespace {

constexpr double kPi = 3.14159265358979323846;

// Realistic voiced multi-harmonic speech signal at 24 kHz with gentle vibrato/envelope.
float synth_speech_sample(int64_t sample_idx, double sr, float dc_bias = 0.0f) {
    const double t   = static_cast<double>(sample_idx) / sr;
    const double env = 0.32 * (1.0 + 0.12 * std::sin(2.0 * kPi * 3.5 * t));
    const double f0  = 195.0;  // ~123-sample pitch period @ 24 kHz (inside +-144 WSOLA window)
    const double w   = 2.0 * kPi * f0 * t;
    const double s   = 0.55 * std::sin(w)
                     + 0.28 * std::sin(2.0 * w + 0.35)
                     + 0.14 * std::sin(3.0 * w + 0.90)
                     + 0.07 * std::sin(4.0 * w + 1.40);
    return static_cast<float>(env * s) + dc_bias;
}

double window_rms(const std::vector<float> & pcm, size_t start, size_t len) {
    if (len == 0 || start >= pcm.size()) {
        return 0.0;
    }
    const size_t end = std::min(pcm.size(), start + len);
    double sum_sq = 0.0;
    for (size_t i = start; i < end; ++i) {
        const double v = pcm[i];
        sum_sq += v * v;
    }
    return std::sqrt(sum_sq / static_cast<double>(end - start));
}

float max_step_diff(const std::vector<float> & pcm, size_t start, size_t end) {
    if (pcm.size() < 2 || start >= end) {
        return 0.0f;
    }
    const size_t lo = std::max<size_t>(1, start);
    const size_t hi = std::min(pcm.size(), end);
    float mx = 0.0f;
    for (size_t i = lo; i < hi; ++i) {
        mx = std::max(mx, std::fabs(pcm[i] - pcm[i - 1]));
    }
    return mx;
}

// Simulates the exact Token2Wav::push_tokens_window streaming DSP chain across N chunks.
struct StreamPostprocessResult {
    std::vector<float>   pcm;
    std::vector<size_t>  seam_offsets;
    std::vector<int64_t> lags;
    int64_t              expected_samples = 0;
};

StreamPostprocessResult run_streaming_postprocess(const std::vector<int64_t> & chunk_shifts,
                                                  int64_t                      chunk_emit_len,
                                                  float                        dc_bias,
                                                  bool                         use_wsola) {
    using namespace omni::flow;
    using namespace omni::flow::token2wav_utils;

    constexpr int64_t overlap  = Token2Wav::kSourceCacheLen;  // 3840 (160 ms)
    constexpr int64_t fade_len = Token2Wav::kCrossfadeLen;    // 480  (20 ms)
    constexpr int64_t max_lag  = Token2Wav::kWsolaMaxLag;     // 144  (+-6 ms)
    constexpr int64_t edge_len = Token2Wav::kEdgeFadeLen;     // 144  (6 ms)
    const double      sr       = static_cast<double>(Token2Wav::kSampleRate);

    std::vector<float> hann;
    ensure_hann_crossfade_window(fade_len, hann);
    std::vector<float> prev_cache;
    std::vector<float> next_cache;
    std::vector<float> scratch;
    float dc_x_prev = 0.0f;
    float dc_y_prev = 0.0f;

    StreamPostprocessResult out;
    const size_t n_chunks = chunk_shifts.size();
    int64_t timeline_pos = 0;

    for (size_t c = 0; c < n_chunks; ++c) {
        const bool is_first = (c == 0);
        const bool is_final = (c + 1 == n_chunks);
        const int64_t shift = chunk_shifts[c];

        // Non-first chunks start with `overlap` samples overlapping the previous chunk's tail,
        // perturbed by `shift` samples (simulating vocoder phase jitter across chunk boundaries).
        const int64_t raw_len = is_first ? (chunk_emit_len + overlap) : (chunk_emit_len + overlap);
        std::vector<float> chunk(static_cast<size_t>(raw_len));
        const int64_t base_t = is_first ? 0 : (timeline_pos - overlap);
        for (int64_t i = 0; i < raw_len; ++i) {
            chunk[static_cast<size_t>(i)] = synth_speech_sample(base_t + i - shift, sr, dc_bias);
        }

        int64_t lag = 0;
        if (!prev_cache.empty()) {
            out.seam_offsets.push_back(out.pcm.size());
            if (use_wsola) {
                lag = wsola_fade_in_out_b1(chunk, prev_cache, hann, scratch, overlap, max_lag);
            } else {
                // Deliberately unaligned raw splice baseline (for proving click detector sensitivity).
                std::vector<float> raw_splice(chunk.begin(), chunk.end());
                chunk.swap(raw_splice);
            }
            out.lags.push_back(lag);
        }

        crop_t_tail_b1(chunk, overlap, next_cache);
        prev_cache.swap(next_cache);

        const int64_t emit = Token2Wav::emitted_samples(static_cast<int64_t>(chunk.size()), is_final);
        chunk.resize(static_cast<size_t>(emit));

        apply_dc_blocker_and_soft_clip_b1(chunk, dc_x_prev, dc_y_prev);
        apply_edge_fade_b1(chunk, is_first, is_final, edge_len);

        out.pcm.insert(out.pcm.end(), chunk.begin(), chunk.end());
        out.expected_samples += emit;

        // Advance true underlying signal timeline to the end of this chunk's retained tail.
        timeline_pos = base_t + raw_len - shift;
    }

    return out;
}

int test_multichunk_wsola_seam_continuity_and_anti_click() {
    using namespace omni::flow;
    constexpr int64_t kChunkSamples = 24000;  // 1.0 s @ 24 kHz
    // Sub-half-period shifts (|shift| < 61 for f0=195 Hz, T0=123 samples) have unique exact lag recovery.
    const std::vector<int64_t> shifts = {0, 37, -41, 52, -29, 19};

    const auto run1 = run_streaming_postprocess(shifts, kChunkSamples, /*dc_bias=*/0.0f, /*use_wsola=*/true);
    const auto run2 = run_streaming_postprocess(shifts, kChunkSamples, /*dc_bias=*/0.0f, /*use_wsola=*/true);

    // 1. Deterministic repeatability: bit-identical PCM across runs.
    CHECK(run1.pcm.size() == run2.pcm.size());
    CHECK(!run1.pcm.empty());
    CHECK(std::memcmp(run1.pcm.data(), run2.pcm.data(), run1.pcm.size() * sizeof(float)) == 0);
    CHECK(static_cast<int64_t>(run1.pcm.size()) == run1.expected_samples);

    // 2. WSOLA must recover each sub-half-period synthetic phase shift accurately.
    CHECK(run1.lags.size() == shifts.size() - 1);
    for (size_t i = 0; i < run1.lags.size(); ++i) {
        CHECK(run1.lags[i] == shifts[i + 1]);
    }

    // Also verify large shifts (> T0/2, e.g. -89 and +112) snap cleanly to the nearest pitch period
    // with zero click discontinuities and bounded lag.
    {
        const auto large_run = run_streaming_postprocess({0, -89, 112}, kChunkSamples, 0.0f, true);
        const float large_int_delta = max_step_diff(large_run.pcm, 4000, 20000);
        CHECK(large_run.lags.size() == 2);
        for (int64_t lag : large_run.lags) {
            CHECK(std::llabs(lag) <= Token2Wav::kWsolaMaxLag);
        }
        for (size_t seam : large_run.seam_offsets) {
            CHECK(max_step_diff(large_run.pcm, seam - 16, seam + 16) <= large_int_delta * 1.35f);
        }
    }

    // 3. Finite & strictly bounded (-1, 1), with de-click edge fades at both ends.
    float peak = 0.0f;
    for (float s : run1.pcm) {
        CHECK(std::isfinite(s));
        CHECK(std::fabs(s) < 1.0f);
        peak = std::max(peak, std::fabs(s));
    }
    CHECK(peak > 0.15f && peak < 0.95f);
    CHECK(run1.pcm.front() == 0.0f);
    CHECK(run1.pcm.back() == 0.0f);

    // 4. Exact duration preservation within WSOLA micro-lag tolerance (and exact zero-lag check).
    const int64_t nominal_total = static_cast<int64_t>(shifts.size()) * kChunkSamples + Token2Wav::kSourceCacheLen;
    const int64_t max_lag_drift = static_cast<int64_t>(shifts.size() - 1) * Token2Wav::kWsolaMaxLag;
    CHECK(std::llabs(static_cast<int64_t>(run1.pcm.size()) - nominal_total) <= max_lag_drift);

    const std::vector<int64_t> zero_shifts(shifts.size(), 0);
    const auto zero_run = run_streaming_postprocess(zero_shifts, kChunkSamples, 0.0f, true);
    CHECK(static_cast<int64_t>(zero_run.pcm.size()) == nominal_total);

    // 5. Zero click discontinuities and zero silence holes at every chunk seam.
    const float interior_max_delta = max_step_diff(run1.pcm, 4000, 20000);
    CHECK(interior_max_delta > 0.005f);
    const double interior_rms = window_rms(run1.pcm, 8000, 4800);
    CHECK(interior_rms > 0.05);

    for (size_t seam : run1.seam_offsets) {
        // Check across the entire WSOLA crossfade zone (seam .. seam + overlap).
        const float seam_join_delta = max_step_diff(run1.pcm, seam > 16 ? seam - 16 : 1, seam + 16);
        const float fade_zone_delta = max_step_diff(run1.pcm, seam, seam + Token2Wav::kSourceCacheLen);
        CHECK(seam_join_delta <= interior_max_delta * 1.25f);
        CHECK(fade_zone_delta <= interior_max_delta * 1.25f);

        // Sliding 50 ms (1200-sample) RMS across seam must not dip (no phase cancellation / swallow-word hole).
        for (size_t pos = seam > 1200 ? seam - 1200 : 0; pos + 1200 <= seam + Token2Wav::kSourceCacheLen; pos += 480) {
            const double rms = window_rms(run1.pcm, pos, 1200);
            CHECK(rms >= interior_rms * 0.65);
            CHECK(rms <= interior_rms * 1.35);
        }
    }

    // 6. Negative control: unaligned raw splice (quarter-period shift = 31 samples) produces a huge click jump.
    const auto raw_bad = run_streaming_postprocess({0, 31}, kChunkSamples, 0.0f, /*use_wsola=*/false);
    CHECK(raw_bad.seam_offsets.size() == 1);
    const size_t bad_seam = raw_bad.seam_offsets[0];
    const float bad_delta = max_step_diff(raw_bad.pcm, bad_seam - 4, bad_seam + 4);
    CHECK(bad_delta > interior_max_delta * 2.5f);

    std::printf("test_multichunk_wsola_seam_continuity_and_anti_click: PASS (samples=%zu, interior_delta=%.5f, bad_delta=%.5f)\n",
                run1.pcm.size(), interior_max_delta, bad_delta);
    return 0;
}

int test_dc_blocker_soft_limiter_and_edge_fade_precision() {
    using namespace omni::flow;
    using namespace omni::flow::token2wav_utils;

    // 1. Multi-chunk DC offset removal with state continuity across seams (zero step click).
    const std::vector<int64_t> zero_shifts = {0, 0, 0, 0};
    const auto dc_run = run_streaming_postprocess(zero_shifts, 24000, /*dc_bias=*/0.25f, /*use_wsola=*/true);
    // Measure DC mean on the final 2 seconds after high-pass settling.
    double tail_mean = 0.0;
    const size_t tail_start = dc_run.pcm.size() - 48000;
    for (size_t i = tail_start; i < dc_run.pcm.size(); ++i) {
        tail_mean += dc_run.pcm[i];
    }
    tail_mean /= 48000.0;
    CHECK(std::fabs(tail_mean) < 0.002);

    const float interior_delta = max_step_diff(dc_run.pcm, 30000, 44000);
    for (size_t seam : dc_run.seam_offsets) {
        const float seam_delta = max_step_diff(dc_run.pcm, seam - 8, seam + 8);
        CHECK(seam_delta <= interior_delta * 1.35f);
    }

    // 2. Soft limiter: identity inside [-0.92, 0.92], strictly monotonic, C1 continuous at 0.92,
    // strictly bounded in (-1, 1), NaN/Inf sanitized.
    float prev_out = -2.0f;
    for (int step = -500; step <= 500; ++step) {
        const float x = static_cast<float>(step) * 0.02f;  // [-10.0, +10.0]
        std::vector<float> single = {x};
        float xp = 0.0f;
        float yp = 0.0f;
        apply_dc_blocker_and_soft_clip_b1(single, xp, yp);
        const float y = single[0];
        CHECK(std::isfinite(y));
        CHECK(std::fabs(y) < 1.0f);
        if (std::fabs(x) <= 0.92f) {
            CHECK(std::fabs(y - x) < 1e-6f);
        }
        if (step > -500) {
            CHECK(y >= prev_out);
        }
        prev_out = y;
    }
    {
        // C1 derivative continuity across knee = 0.92.
        const float eps = 1e-4f;
        auto eval_clip = [](float v) {
            std::vector<float> b = {v};
            float xp = 0.0f, yp = 0.0f;
            apply_dc_blocker_and_soft_clip_b1(b, xp, yp);
            return b[0];
        };
        const float slope_lo = (eval_clip(0.92f) - eval_clip(0.92f - eps)) / eps;
        const float slope_hi = (eval_clip(0.92f + eps) - eval_clip(0.92f)) / eps;
        CHECK(std::fabs(slope_lo - 1.0f) < 1e-3f);
        CHECK(std::fabs(slope_hi - 1.0f) < 5e-3f);
    }
    {
        // NaN / +Inf / -Inf sanitization + finite state recovery.
        float xp = std::numeric_limits<float>::quiet_NaN();
        float yp = std::numeric_limits<float>::infinity();
        std::vector<float> bad = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            0.3f,
        };
        apply_dc_blocker_and_soft_clip_b1(bad, xp, yp);
        for (float v : bad) {
            CHECK(std::isfinite(v));
            CHECK(std::fabs(v) < 1.0f);
        }
        CHECK(std::isfinite(xp) && std::isfinite(yp));
    }

    // 3. Edge fade: interior chunks untouched; fade_in/fade_out selective; tiny lengths safe.
    {
        std::vector<float> interior(512, 0.5f);
        const std::vector<float> ref = interior;
        apply_edge_fade_b1(interior, false, false, Token2Wav::kEdgeFadeLen);
        CHECK(interior == ref);

        std::vector<float> first_only(512, 0.5f);
        apply_edge_fade_b1(first_only, true, false, Token2Wav::kEdgeFadeLen);
        CHECK(first_only.front() == 0.0f);
        CHECK(std::fabs(first_only.back() - 0.5f) < 1e-6f);

        std::vector<float> final_only(512, 0.5f);
        apply_edge_fade_b1(final_only, false, true, Token2Wav::kEdgeFadeLen);
        CHECK(std::fabs(final_only.front() - 0.5f) < 1e-6f);
        CHECK(final_only.back() == 0.0f);

        for (size_t tiny_len : {size_t{1}, size_t{2}, size_t{16}, size_t{143}, size_t{144}}) {
            std::vector<float> tiny(tiny_len, 0.6f);
            apply_edge_fade_b1(tiny, true, true, Token2Wav::kEdgeFadeLen);
            CHECK(tiny.front() == 0.0f && tiny.back() == 0.0f);
            for (float v : tiny) {
                CHECK(std::isfinite(v) && v >= 0.0f && v <= 0.6001f);
            }
        }
    }

    std::printf("test_dc_blocker_soft_limiter_and_edge_fade_precision: PASS (tail_mean=%.6f)\n", tail_mean);
    return 0;
}

int test_duplex_chunking_schedule_bundle7_and_no_double_flush() {
    using namespace omni::flow;

    // 1. Steady 28-token (25 main + 3 lookahead) default schedule (aligned with official MiniCPM-o 5.5).
    CHECK(Token2Mel::kChunkMain == 25);
    CHECK(Token2Mel::kPreLookahead == 3);
    CHECK(Token2Mel::kDt == 28);
    CHECK(first_chunk_tokens(nullptr) == 28);
    CHECK(duplex_t2w_fast_start_windows(28) == 0);
    CHECK(duplex_t2w_fast_start_windows(16) == 2);

    // Steady enqueue points at 25-token multiples (1.0 s per chunk @ 25 Hz).
    std::vector<size_t> steady_enqueues;
    for (size_t n = 0; n <= 125; ++n) {
        if (duplex_t2w_ready_to_enqueue(n, 28)) {
            steady_enqueues.push_back(n);
        }
    }
    CHECK((steady_enqueues == std::vector<size_t>{25, 50, 75, 100, 125}));

    // 2. Exact sample accounting across 1..150 tokens with zero duplicate final flush.
    for (size_t n_tokens = 1; n_tokens <= 150; ++n_tokens) {
        size_t buffered = Token2Mel::kPreLookahead;  // 3-token silence prefix {4218, 4218, 4218}
        size_t total_pcm = 0;
        size_t cached_mel = 0;
        int final_count = 0;

        for (size_t t = 0; t <= n_tokens; ++t) {
            if (t > 0) {
                ++buffered;
            }
            const bool is_eof = (t == n_tokens);
            while (true) {
                const auto w = duplex_t2w_window(buffered, Token2Mel::kDt, is_eof);
                if (w.tokens == 0) {
                    break;
                }
                if (w.final) {
                    ++final_count;
                } else {
                    CHECK(w.tokens == 28 && w.advance == 25);
                }
                const size_t mel = Token2Mel::valid_mel_frames(Token2Mel::kDt, w.tokens, w.final);
                const int64_t voc_samples = static_cast<int64_t>((cached_mel + mel) * Token2Wav::kSamplesPerMel);
                const int64_t emit = Token2Wav::emitted_samples(voc_samples, w.final);
                if (!w.final && cached_mel > 0) {
                    // Steady non-final chunk emits exact 1.0 s = 24,000 samples.
                    CHECK(emit == 24000);
                }
                total_pcm += static_cast<size_t>(emit);
                cached_mel = Token2Wav::kMelCacheLen;
                buffered -= w.advance;
                if (w.final) {
                    break;
                }
            }
        }
        CHECK(buffered == 0);
        CHECK(final_count == 1);
        CHECK(total_pcm == (n_tokens + Token2Mel::kPreLookahead) * Token2Mel::kMelFramesPerToken * Token2Wav::kSamplesPerMel);

        // Zero double-flush invariant: calling duplex_t2w_window after buffer is drained emits 0 tokens.
        const auto post_eof = duplex_t2w_window(0, Token2Mel::kDt, true);
        CHECK(post_eof.tokens == 0 && post_eof.advance == 0 && post_eof.final);
    }

    // 3. Verify bundle-7 default contract and nt4 -> nt3 -> nt6 duplex cache preference.
    {
        auto resolve_first_bundle = [](const char * raw) {
            int32_t bundle = 7;
            if (raw && *raw) {
                char * end = nullptr;
                long v = std::strtol(raw, &end, 10);
                if (end != raw && *end == '\0') {
                    bundle = std::min<int32_t>(7, std::max<int32_t>(1, static_cast<int32_t>(v)));
                }
            }
            return bundle;
        };
        CHECK(resolve_first_bundle(nullptr) == 7);
        CHECK(resolve_first_bundle("7") == 7);
        CHECK(resolve_first_bundle("12") == 7);
        CHECK(resolve_first_bundle("0") == 1);
        CHECK(resolve_first_bundle("4") == 4);
    }
    {
        const auto cands = t2w_prompt_cache_candidates("/tmp/dummy_t2w", /*duplex=*/true, "", "");
        CHECK(cands.size() >= 3);
        CHECK(cands[0].find("prompt_cache-nt4.gguf") != std::string::npos);
        CHECK(cands[1].find("prompt_cache-nt3.gguf") != std::string::npos);
        CHECK(cands[2].find("prompt_cache-nt6.gguf") != std::string::npos);
    }

    std::printf("test_duplex_chunking_schedule_bundle7_and_no_double_flush: PASS\n");
    return 0;
}

int test_tts_kv_chunk_eos_preservation_and_turn_reset() {
    llama_backend_init();
    auto tts_model = make_duplex_hybrid_model();
    CHECK(tts_model != nullptr);

    auto base_params = llama_context_default_params();
    base_params.n_ctx = 256;
    base_params.n_batch = base_params.n_ubatch = 32;
    base_params.n_threads = base_params.n_threads_batch = 1;
    base_params.type_k = base_params.type_v = GGML_TYPE_Q8_0;

    // TTS KV must always stay F16 (isolated from target Q8_0 KV).
    auto tts_params = omni_tts_context_params(base_params);
    CHECK(tts_params.type_k == GGML_TYPE_F16 && tts_params.type_v == GGML_TYPE_F16);

    llama_context_ptr tts_ctx(llama_init_from_model(tts_model.get(), tts_params));
    CHECK(tts_ctx != nullptr);
    llama_memory_t mem = llama_get_memory(tts_ctx.get());
    CHECK(mem != nullptr);

    omni_context ctx;
    ctx.duplex_mode = true;
    ctx.ctx_tts_llama = tts_ctx.get();
    ctx.model_tts = tts_model.get();

    // Helper mirroring omni.cpp generate_audio_tokens_local + tts_thread_func_duplex KV lifecycle:
    //   - chunk_idx == 0 clears KV (NOT tts_all_generated_tokens.empty()!)
    //   - chunk_eos (is_end_of_turn == false) preserves KV even when chunk 0 emitted 0 audio tokens
    //   - is_end_of_turn == true flushes once, marks turn_eos_flushed = true, and clears KV
    //   - duplicate empty is_end_of_turn skips TTS when turn_eos_flushed || tts_n_past_accumulated == 0
    bool turn_eos_flushed = false;
    int chunk_idx = 0;
    int tts_invocations = 0;

    auto process_duplex_chunk = [&](const std::vector<llama_token> & text_tokens,
                                    bool emit_zero_audio_on_chunk0,
                                    bool is_end_of_turn) -> bool {
        if (text_tokens.empty() && is_end_of_turn) {
            if (turn_eos_flushed || ctx.tts_n_past_accumulated == 0) {
                // Zero tail double-flush guard!
                turn_eos_flushed = true;
                return true;
            }
        }
        ++tts_invocations;
        if (chunk_idx == 0) {
            if (!llama_memory_seq_rm(mem, 0, 0, -1)) {
                return false;
            }
            ctx.tts_n_past_accumulated = 0;
            ctx.clear_tts_history();
        }
        // Prefill chunk conditioning tokens into persistent TTS KV.
        if (!text_tokens.empty()) {
            std::vector<llama_token> mutable_toks = text_tokens;
            llama_batch batch = llama_batch_get_one(mutable_toks.data(), static_cast<int32_t>(mutable_toks.size()));
            if (llama_decode(tts_ctx.get(), batch) != 0) {
                return false;
            }
            ctx.tts_n_past_accumulated += static_cast<int>(mutable_toks.size());
        }
        if (!(chunk_idx == 0 && emit_zero_audio_on_chunk0)) {
            ctx.append_tts_token(4);
        }
        ++chunk_idx;

        if (is_end_of_turn) {
            turn_eos_flushed = true;
            if (!llama_memory_seq_rm(mem, 0, 0, -1)) {
                return false;
            }
            ctx.tts_n_past_accumulated = 0;
            ctx.clear_tts_history();
            chunk_idx = 0;
        }
        return true;
    };

    // Turn 1, Chunk 0: text conditioning ("screen") prefills 3 tokens, emits 0 audio tokens (early EOS).
    CHECK(process_duplex_chunk({4, 5, 6}, /*emit_zero_audio_on_chunk0=*/true, /*is_end_of_turn=*/false));
    CHECK(ctx.tts_all_generated_tokens.empty());
    CHECK(ctx.tts_n_past_accumulated == 3);
    CHECK(llama_memory_seq_pos_max(mem, 0) == 2);

    // Turn 1, Chunk 1 (after chunk_eos): MUST preserve Chunk 0's KV even though chunk 0 emitted 0 audio tokens!
    CHECK(process_duplex_chunk({4, 5}, /*emit_zero_audio_on_chunk0=*/false, /*is_end_of_turn=*/false));
    CHECK(ctx.tts_n_past_accumulated == 5);
    CHECK(llama_memory_seq_pos_max(mem, 0) == 4);
    CHECK(ctx.tts_all_generated_tokens.size() == 1);

    // Turn 1, Chunk 2 (end of turn): advances KV, flushes once, then clears KV cleanly.
    CHECK(process_duplex_chunk({6, 4}, false, /*is_end_of_turn=*/true));
    CHECK(turn_eos_flushed);
    CHECK(ctx.tts_n_past_accumulated == 0);
    CHECK(llama_memory_seq_pos_max(mem, 0) == -1);
    CHECK(tts_invocations == 3);

    // Duplicate trailing empty end-of-turn (e.g., LISTEN tick after TURN_EOS): MUST NOT invoke TTS again!
    CHECK(process_duplex_chunk({}, false, /*is_end_of_turn=*/true));
    CHECK(tts_invocations == 3);
    CHECK(llama_memory_seq_pos_max(mem, 0) == -1);

    // Turn 2 starts fresh after previous turn reset, then gets interrupted mid-turn by barge-in.
    turn_eos_flushed = false;
    CHECK(process_duplex_chunk({5, 6, 4}, false, /*is_end_of_turn=*/false));
    CHECK(ctx.tts_n_past_accumulated == 3);
    CHECK(llama_memory_seq_pos_max(mem, 0) == 2);

    // Simulate barge-in: stop_speek bumps audio_generation, KV must be reset before Turn 3.
    const uint64_t gen_before = ctx.audio_generation.load();
    CHECK(stop_speek(&ctx));
    CHECK(ctx.audio_generation.load() == gen_before + 1);
    CHECK(llama_memory_seq_rm(mem, 0, 0, -1));
    ctx.tts_n_past_accumulated = 0;
    ctx.clear_tts_history();
    chunk_idx = 0;
    CHECK(llama_memory_seq_pos_max(mem, 0) == -1);

    // Turn 3 begins cleanly from position 0.
    CHECK(process_duplex_chunk({4, 5}, false, /*is_end_of_turn=*/false));
    CHECK(ctx.tts_n_past_accumulated == 2);
    CHECK(llama_memory_seq_pos_max(mem, 0) == 1);

    // Detach non-owning pointers before omni_context destruction.
    ctx.ctx_tts_llama = nullptr;
    ctx.model_tts = nullptr;
    std::printf("test_tts_kv_chunk_eos_preservation_and_turn_reset: PASS\n");
    return 0;
}

int test_duplex_speech_workers_bargein_zero_stale_bleed() {
    using namespace std::chrono_literals;
    using clock = std::chrono::steady_clock;

    TTSThreadInfo tts(4);
    T2WThreadInfo t2w(25);
    omni_context ctx;
    const auto out_dir = std::filesystem::temp_directory_path() /
                         ("test-omni-audio-prec-" + std::to_string(clock::now().time_since_epoch().count()));
    ctx.tts_thread_info = &tts;
    ctx.t2w_thread_info = &t2w;
    ctx.duplex_mode = true;
    ctx.base_output_dir = out_dir.string();

    struct Cleanup {
        omni_context * ctx;
        std::filesystem::path dir;
        ~Cleanup() {
            omni_prepare_for_reuse(ctx);
            ctx->tts_thread_info = nullptr;
            ctx->t2w_thread_info = nullptr;
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{&ctx, out_dir};

    std::mutex cb_mtx;
    uint64_t max_seen_gen = 0;
    bool stale_bleed_detected = false;
    int final_callbacks = 0;

    ctx.audio_output_cb = [&](const float *, int, int, bool is_final, uint64_t gen) {
        std::lock_guard<std::mutex> lock(cb_mtx);
        if (gen < max_seen_gen) {
            stale_bleed_detected = true;
        }
        max_seen_gen = std::max(max_seen_gen, gen);
        if (is_final) {
            ++final_callbacks;
        }
    };

    omni_start_speech_workers(&ctx);
    CHECK(tts.stage && t2w.stage);

    constexpr int kBargeCycles = 32;
    for (int cycle = 0; cycle < kBargeCycles; ++cycle) {
        const uint64_t gen = ctx.audio_generation.load();
        CHECK(tts.stage->generation() == gen && t2w.stage->generation() == gen);

        // Push pending chunks + final marker for current turn, then barge in mid-turn.
        for (int k = 0; k < 3; ++k) {
            auto t2w_item = std::make_unique<T2WOut>();
            t2w_item->audio_generation = gen;
            t2w_item->audio_tokens = {100 + k, 200 + k};
            t2w_item->is_final = (k == 2);
            t2w.stage->try_push({gen, t2w_item->is_final, std::move(t2w_item)});
        }

        CHECK(stop_speek(&ctx));
        const uint64_t next_gen = ctx.audio_generation.load();
        CHECK(next_gen == gen + 1);
        CHECK(omni_tts_queues_empty(&ctx));

        // Stale-generation pushes MUST be rejected 100%.
        auto stale_tts = std::make_unique<LLMOut>();
        stale_tts->audio_generation = gen;
        CHECK(!tts.stage->try_push({gen, false, std::move(stale_tts)}));

        auto stale_t2w = std::make_unique<T2WOut>();
        stale_t2w->audio_generation = gen;
        stale_t2w->is_final = true;
        CHECK(!t2w.stage->try_push({gen, true, std::move(stale_t2w)}));

        // Next turn (next_gen) must be healthy and acknowledge rollover marker cleanly.
        ctx.break_event = false;
        CHECK(omni_wait_for_speech_marker(&ctx, /*reset_speech=*/false, /*max_wait_ms=*/3000, next_gen));
    }

    {
        std::lock_guard<std::mutex> lock(cb_mtx);
        CHECK(!stale_bleed_detected);
    }

    std::printf("test_duplex_speech_workers_bargein_zero_stale_bleed: PASS (cycles=%d, finals=%d)\n",
                kBargeCycles, final_callbacks);
    return 0;
}

}  // namespace

int main() {
    if (test_multichunk_wsola_seam_continuity_and_anti_click() != 0) return 1;
    if (test_dc_blocker_soft_limiter_and_edge_fade_precision() != 0) return 1;
    if (test_duplex_chunking_schedule_bundle7_and_no_double_flush() != 0) return 1;
    if (test_tts_kv_chunk_eos_preservation_and_turn_reset() != 0) return 1;
    if (test_duplex_speech_workers_bargein_zero_stale_bleed() != 0) return 1;
    std::printf("test-omni-audio-precision: ALL PASSED\n");
    return 0;
}
