#include "omni.h"
#include "omni-impl.h"
#include "omni_speech_pipeline.h"
#include "token2wav/token2wav.h"
#include "token2wav-model-fixture.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <thread>

// Allows the same reproducer to link the untouched dev library. The normal
// test uses the explicit Android policy in the production worker.
namespace fs = std::filesystem;
using session_t = omni::flow::Token2WavSession;
static constexpr int sample_rate = omni::flow::Token2Wav::kSampleRate;
static constexpr int tokens_per_reply = 31; // Prefix + reply -> one full window and a nine-token final tail.

static void debug_dumps(const char * value) {
#ifdef _WIN32
    _putenv_s("OMNI_DUPLEX_DEBUG_DUMPS", value ? value : "");
#else
    if (value) setenv("OMNI_DUPLEX_DEBUG_DUMPS", value, 1);
    else unsetenv("OMNI_DUPLEX_DEBUG_DUMPS");
#endif
}

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

struct temp_directory {
    fs::path path = fs::temp_directory_path() /
        ("test-omni-t2w-output-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~temp_directory() { std::error_code ec; fs::remove_all(path, ec); }
};

static std::vector<std::vector<float>> reference_audio(session_t & session) {
    require(session.reset(), "reference reset failed");
    std::vector<std::vector<float>> result(2);
    const std::vector<int32_t> full(28, 4218), tail(tokens_per_reply + 3 - 25, 4218);
    require(session.feed_window(full, false, result[0]), "reference full window failed");
    require(session.feed_window(tail, true, result[1]), "reference final window failed");
    for (const auto & chunk : result) {
        require(!chunk.empty(), "empty reference chunk");
        for (float x : chunk) require(std::isfinite(x), "nonfinite reference sample");
    }
    return result;
}

static bool run_case(std::unique_ptr<session_t> & session, const fs::path & root,
                     const std::vector<std::vector<float>> & reference, const char * name,
                     bool android_policy, bool callback, const char * dumps, bool block_writes,
                     bool expect_files, bool duplex = false) {
    debug_dumps(dumps);
    require(session->reset(), "case reset failed");
    omni_context ctx;
    T2WThreadInfo queue(16);
    ctx.t2w_thread_info = &queue;
    ctx.duplex_mode = duplex;
    ctx.simplex_round_idx = 7;
    ctx.base_output_dir = (root / name).string();
    ctx.stream_decode_start_time = std::chrono::high_resolution_clock::now();
    ctx.token2wav_session = std::move(session);
    ctx.token2wav_initialized = true;
    ctx.t2w_thread_running = true;
    const int wav_base = duplex ? 0 : 7000;
    const auto output = fs::path(ctx.base_output_dir) / (duplex ? "tts_wav" : "round_007/tts_wav");
    // The TTS worker normally creates the duplex directory before T2W starts.
    if (duplex || block_writes) fs::create_directories(output);
    if (block_writes) {
        // A directory at the WAV filename reliably makes fopen("wb") fail,
        // including under root; do not rely on permission bits or a full disk.
        for (int i = 0; i < 2; ++i) fs::create_directory(output / ("wav_" + std::to_string(wav_base + i) + ".wav"));
    }

    std::vector<std::vector<float>> delivered;
    std::vector<bool> finals;
    bool callback_metadata_ok = true;
    const auto generation = ctx.audio_generation.load();
    if (callback) {
        omni_set_audio_output_cb(&ctx, [&](const float * pcm, int count, int rate, bool final, uint64_t gen) {
            callback_metadata_ok &= count > 0 && pcm && rate == sample_rate && gen == generation;
            if (count > 0 && pcm) delivered.emplace_back(pcm, pcm + count);
            finals.push_back(final);
        });
    }
    auto data = std::make_unique<T2WOut>();
    data->audio_tokens.assign(tokens_per_reply, 4218);
    data->audio_generation = generation;
    data->round_idx = ctx.simplex_round_idx;
    data->is_final = true;
    queue.queue.push(data.release());
    const auto ack = std::make_shared<OmniSpeechAck>();
    ack->deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    auto marker = std::make_unique<T2WOut>();
    marker->audio_generation = generation;
    marker->speech_ack = ack;
    queue.queue.push(marker.release());

    std::thread worker([&] {
        t2w_thread_func_cpp(&ctx, nullptr, android_policy);
    });
    bool completed, speech_ok;
    {
        std::unique_lock<std::mutex> lock(ctx.speek_mtx);
        completed = ctx.speek_cv.wait_until(lock, ack->deadline, [&] { return ack->result.has_value(); });
        speech_ok = ack->result.value_or(false);
    }
    {
        std::lock_guard<std::mutex> lock(queue.mtx);
        ctx.t2w_thread_running = false;
    }
    queue.cv.notify_all();
    worker.join();
    omni_clear_audio_output_cb(&ctx);
    session = std::move(ctx.token2wav_session);

    size_t files = 0, bytes = 0, wav_files = 0;
    if (fs::exists(ctx.base_output_dir)) {
        for (const auto & entry : fs::recursive_directory_iterator(ctx.base_output_dir)) {
            if (entry.is_regular_file()) {
                ++files;
                bytes += entry.file_size();
                if (entry.path().extension() == ".wav") ++wav_files;
            }
        }
    }
    size_t samples = 0;
    for (const auto & chunk : reference) samples += chunk.size();
    const double seconds = double(samples) / sample_rate;
    bool ok = completed && speech_ok == !(expect_files && block_writes);
    if (callback) {
        ok &= callback_metadata_ok && delivered == reference && finals.size() == 2 && !finals[0] && finals[1];
    } else {
        ok &= delivered.empty() && finals.empty();
    }
    if (expect_files) {
        ok &= files == (block_writes ? 1u : 3u) && wav_files == (block_writes ? 0u : 2u);
        int last = -1;
        std::ifstream(output / "generation_done.flag") >> last;
        ok &= last == wav_base + 1;
        if (!block_writes) {
            for (size_t i = 0; i < reference.size(); ++i) {
                const auto path = output / ("wav_" + std::to_string(wav_base + int(i)) + ".wav");
                std::ifstream wav(path, std::ios::binary);
                char header[44]{};
                wav.read(header, sizeof(header));
                ok &= std::string(header, 4) == "RIFF" && std::string(header + 8, 4) == "WAVE";
                ok &= fs::file_size(path) == 44 + 2 * reference[i].size();
                std::vector<int16_t> pcm(reference[i].size());
                wav.read(reinterpret_cast<char *>(pcm.data()), pcm.size() * sizeof(int16_t));
                ok &= bool(wav);
                for (size_t j = 0; j < pcm.size(); ++j) {
                    const float clipped = std::max(-1.0f, std::min(1.0f, reference[i][j]));
                    ok &= pcm[j] == static_cast<int16_t>(clipped * 32767.0f);
                }
            }
        }
    } else {
        ok &= files == 0;
    }
    std::printf("%s: %s samples=%zu seconds=%.3f callbacks=%zu final=%d ack=%d files=%zu bytes=%zu bytes/s=%.2f files/s=%.3f\n",
                name, ok ? "PASS" : "FAIL", samples, seconds, finals.size(),
                !finals.empty() && finals.back(), speech_ok, files, bytes, bytes / seconds, files / seconds);
    return ok;
}

int main() {
    try {
        temp_directory tmp;
        const auto model = tmp.path / "model";
        token2wav_model_fixture::write(model);
        size_t fixture_bytes = 0;
        for (const auto & entry : fs::directory_iterator(model)) fixture_bytes += entry.file_size();
        std::printf("Synthetic GGUF fixture: %zu bytes (fixed Token2Mel architecture; one-channel vocoder)\n", fixture_bytes);
        auto session = std::make_unique<session_t>();
        require(session->init_from_prompt_cache_gguf(
            (model / "encoder.gguf").string(), (model / "flow.gguf").string(), (model / "extra.gguf").string(),
            (model / "prompt.gguf").string(), (model / "vocoder.gguf").string(), "cpu", "cpu", 1), "fixture init failed");
        session->t2w.set_num_threads(2);
        const auto reference = reference_audio(*session);
        bool ok = true;
        ok &= run_case(session, tmp.path, reference, "simplex-callback", true, true, nullptr, false, false);
        ok &= run_case(session, tmp.path, reference, "simplex-debug", true, true, "1", false, true);
        ok &= run_case(session, tmp.path, reference, "simplex-no-callback", true, false, nullptr, false, true);
        ok &= run_case(session, tmp.path, reference, "desktop-callback", false, true, nullptr, false, true);
        ok &= run_case(session, tmp.path, reference, "simplex-blocked-callback", true, true, "0", true, false);
        ok &= run_case(session, tmp.path, reference, "simplex-blocked-file-sink", true, false, nullptr, true, true);
        ok &= run_case(session, tmp.path, reference, "duplex-callback", true, true, nullptr, false, false, true);
        ok &= run_case(session, tmp.path, reference, "duplex-debug", true, true, "1", false, true, true);
        debug_dumps(nullptr);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
