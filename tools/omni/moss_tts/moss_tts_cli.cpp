// MOSS-TTS CLI — 48 kHz stereo text-to-speech synthesis
//
// Usage:
//   llama-moss-tts-cli -m <moss_tts.gguf> -d <audio_decoder.gguf> -t "Hello world." -o out.wav

#include "moss_tts_runtime.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

struct CliOptions {
    std::string              model_path;
    std::string              decoder_path;
    std::string              encoder_path;
    std::string              text;
    std::string              language;
    std::string              instruction;
    std::string              quality;
    std::string              sound_event;
    std::string              ambient_sound;
    std::string              output_path = "output.wav";
    std::vector<std::string> reference_wavs;
    std::string              prompt_wav;

    int32_t  tokens             = -1;
    int32_t  max_frames         = 250;
    int32_t  min_frames         = 1;
    int32_t  first_chunk_frames = 4;
    int32_t  chunk_frames       = 8;
    int32_t  n_threads          = 4;
    int32_t  n_gpu_layers       = 0;
    uint32_t n_ctx              = 2048;
    uint64_t seed               = 42;

    bool    greedy        = false;
    bool    codes_only    = false;
    bool    streaming_log = false;
    float   text_temp     = 1.0f;
    int32_t text_top_k    = 50;
    float   text_top_p    = 1.0f;
    float   audio_temp    = 1.7f;
    int32_t audio_top_k   = 25;
    float   audio_top_p   = 0.8f;
    float   rep_penalty   = 1.0f;
};

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "MOSS-TTS CLI — 48 kHz Stereo Text-to-Speech Synthesis\n"
        "\n"
        "Usage: %s -m <moss_tts.gguf> [-d <decoder.gguf>] [-e <encoder.gguf>] -t <text> [options]\n"
        "\n"
        "Required:\n"
        "  -m, --model PATH             MOSS-TTS GGUF file\n"
        "  -t, --text TEXT              Input text to synthesize (supports [pause Xs])\n"
        "\n"
        "Audio codec:\n"
        "  -d, --decoder PATH           MOSS-Audio-Tokenizer decoder (or unified) GGUF\n"
        "  -e, --encoder PATH           MOSS-Audio-Tokenizer encoder GGUF (for voice cloning)\n"
        "  --codes-only                 Generate RVQ codes only without waveform decoding\n"
        "\n"
        "Prompt & Voice Cloning:\n"
        "  -o, --output PATH            Output 16-bit 48 kHz stereo WAV path (default: output.wav)\n"
        "  -l, --language LANG          Language code (e.g. zh, en)\n"
        "  --instruction TEXT           Optional speaking style instruction\n"
        "  --tokens N                   Optional target duration tokens hint\n"
        "  --quality TEXT               Optional quality tag\n"
        "  --sound-event TEXT           Optional sound event tag\n"
        "  --ambient-sound TEXT         Optional ambient sound tag\n"
        "  -r, --reference PATH         Reference WAV for voice cloning (repeatable)\n"
        "  --prompt-wav PATH            Prompt WAV for continuation mode\n"
        "\n"
        "Sampling & Runtime:\n"
        "  --greedy                     Deterministic greedy argmax decoding\n"
        "  --max-frames N               Maximum audio frames at 12.5 Hz (default: 250)\n"
        "  --min-frames N               Minimum frames before EOS (default: 1)\n"
        "  --first-chunk-frames N       First streaming decoder chunk size (default: 4)\n"
        "  --chunk-frames N             Steady-state streaming decoder chunk size (default: 8)\n"
        "  --text-temp F                Binary text head temperature (default: 1.0)\n"
        "  --text-top-k N               Binary text head top-k (default: 50)\n"
        "  --text-top-p F               Binary text head top-p (default: 1.0)\n"
        "  --audio-temp F               RVQ audio sampling temperature (default: 1.7)\n"
        "  --audio-top-k N              RVQ audio top-k (default: 25)\n"
        "  --audio-top-p F              RVQ audio top-p (default: 0.8)\n"
        "  --rep-penalty F              Per-channel audio repetition penalty (default: 1.0)\n"
        "  --seed N                     PRNG seed (default: 42)\n"
        "  -j, --threads N              CPU thread count (default: 4)\n"
        "  -ngl, --n-gpu-layers N       Global backbone layers to offload (default: 0)\n"
        "  --n-ctx N                    Global context length (default: 2048)\n"
        "  --stream                     Log each decoded stereo audio chunk as it arrives\n"
        "  -h, --help                   Show this help message\n",
        prog);
}

bool parse_i32(const char * s, int32_t & out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    errno       = 0;
    char * end  = nullptr;
    long   val  = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || val < std::numeric_limits<int32_t>::min() ||
        val > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

bool parse_u64(const char * s, uint64_t & out) {
    if (s == nullptr || s[0] == '\0' || s[0] == '-') {
        return false;
    }
    errno              = 0;
    char * end         = nullptr;
    unsigned long long val = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

bool parse_f32(const char * s, float & out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    errno       = 0;
    char * end  = nullptr;
    double val  = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = static_cast<float>(val);
    return true;
}

int parse_args(int argc, char ** argv, CliOptions & opt) {
    auto next_arg = [&](int & i, const char * flag) -> const char * {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: missing value for %s\n", flag);
            return nullptr;
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 2;
        } else if (arg == "-m" || arg == "--model") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.model_path = v;
        } else if (arg == "-d" || arg == "--decoder") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.decoder_path = v;
        } else if (arg == "-e" || arg == "--encoder") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.encoder_path = v;
        } else if (arg == "-t" || arg == "--text") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.text = v;
        } else if (arg == "-o" || arg == "--output") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.output_path = v;
        } else if (arg == "-l" || arg == "--language") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.language = v;
        } else if (arg == "--instruction") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.instruction = v;
        } else if (arg == "--quality") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.quality = v;
        } else if (arg == "--sound-event") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.sound_event = v;
        } else if (arg == "--ambient-sound") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.ambient_sound = v;
        } else if (arg == "-r" || arg == "--reference") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.reference_wavs.emplace_back(v);
        } else if (arg == "--prompt-wav") {
            const char * v = next_arg(i, arg.c_str());
            if (!v) return 1;
            opt.prompt_wav = v;
        } else if (arg == "--tokens") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.tokens)) {
                std::fprintf(stderr, "error: invalid --tokens value\n");
                return 1;
            }
        } else if (arg == "--max-frames") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.max_frames)) {
                std::fprintf(stderr, "error: invalid --max-frames value\n");
                return 1;
            }
        } else if (arg == "--min-frames") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.min_frames)) {
                std::fprintf(stderr, "error: invalid --min-frames value\n");
                return 1;
            }
        } else if (arg == "--first-chunk-frames") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.first_chunk_frames)) {
                std::fprintf(stderr, "error: invalid --first-chunk-frames value\n");
                return 1;
            }
        } else if (arg == "--chunk-frames") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.chunk_frames)) {
                std::fprintf(stderr, "error: invalid --chunk-frames value\n");
                return 1;
            }
        } else if (arg == "-j" || arg == "--threads") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.n_threads) || opt.n_threads <= 0) {
                std::fprintf(stderr, "error: invalid --threads value\n");
                return 1;
            }
        } else if (arg == "-ngl" || arg == "--n-gpu-layers") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.n_gpu_layers) || opt.n_gpu_layers < 0) {
                std::fprintf(stderr, "error: invalid --n-gpu-layers value\n");
                return 1;
            }
        } else if (arg == "--n-ctx") {
            int32_t      tmp = 0;
            const char * v   = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, tmp) || tmp <= 0) {
                std::fprintf(stderr, "error: invalid --n-ctx value\n");
                return 1;
            }
            opt.n_ctx = static_cast<uint32_t>(tmp);
        } else if (arg == "--seed") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_u64(v, opt.seed)) {
                std::fprintf(stderr, "error: invalid --seed value\n");
                return 1;
            }
        } else if (arg == "--text-temp") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_f32(v, opt.text_temp)) {
                std::fprintf(stderr, "error: invalid --text-temp value\n");
                return 1;
            }
        } else if (arg == "--text-top-k") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.text_top_k)) {
                std::fprintf(stderr, "error: invalid --text-top-k value\n");
                return 1;
            }
        } else if (arg == "--text-top-p") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_f32(v, opt.text_top_p)) {
                std::fprintf(stderr, "error: invalid --text-top-p value\n");
                return 1;
            }
        } else if (arg == "--audio-temp") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_f32(v, opt.audio_temp)) {
                std::fprintf(stderr, "error: invalid --audio-temp value\n");
                return 1;
            }
        } else if (arg == "--audio-top-k") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_i32(v, opt.audio_top_k)) {
                std::fprintf(stderr, "error: invalid --audio-top-k value\n");
                return 1;
            }
        } else if (arg == "--audio-top-p") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_f32(v, opt.audio_top_p)) {
                std::fprintf(stderr, "error: invalid --audio-top-p value\n");
                return 1;
            }
        } else if (arg == "--rep-penalty") {
            const char * v = next_arg(i, arg.c_str());
            if (!v || !parse_f32(v, opt.rep_penalty)) {
                std::fprintf(stderr, "error: invalid --rep-penalty value\n");
                return 1;
            }
        } else if (arg == "--greedy") {
            opt.greedy = true;
        } else if (arg == "--codes-only") {
            opt.codes_only = true;
        } else if (arg == "--stream") {
            opt.streaming_log = true;
        } else {
            std::fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            return 1;
        }
    }

    if (opt.model_path.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        print_usage(argv[0]);
        return 1;
    }
    if (opt.text.empty()) {
        std::fprintf(stderr, "error: --text is required\n");
        return 1;
    }
    if (!opt.codes_only && opt.decoder_path.empty()) {
        std::fprintf(stderr, "error: --decoder is required unless --codes-only is specified\n");
        return 1;
    }
    if (!opt.reference_wavs.empty() && !opt.prompt_wav.empty()) {
        std::fprintf(stderr, "error: --reference and --prompt-wav cannot be combined\n");
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    CliOptions opt;
    const int  parse_rc = parse_args(argc, argv, opt);
    if (parse_rc == 2) {
        return 0;
    }
    if (parse_rc != 0) {
        return parse_rc;
    }

    moss_tts::MossTtsRuntimeParams rparams{};
    rparams.n_threads    = opt.n_threads;
    rparams.n_gpu_layers = opt.n_gpu_layers;
    rparams.n_ctx        = opt.n_ctx;

    moss_tts::MossTtsRuntime runtime;
    std::string              err;

    const auto t_load_0 = std::chrono::steady_clock::now();
    if (!runtime.load(opt.model_path, opt.codes_only ? "" : opt.decoder_path, opt.encoder_path, rparams, &err)) {
        std::fprintf(stderr, "error: failed to load MOSS-TTS runtime: %s\n", err.c_str());
        return 1;
    }
    const auto   t_load_1 = std::chrono::steady_clock::now();
    const double load_s   = std::chrono::duration<double>(t_load_1 - t_load_0).count();
    std::fprintf(stderr, "[moss-tts] loaded in %.2fs (d=%u, n_vq=%u, decoder=%s, encoder=%s)\n",
                 load_s, runtime.global_hidden_size(), runtime.local_config().n_vq,
                 runtime.has_audio_decoder() ? "yes" : "no",
                 runtime.has_audio_encoder() ? "yes" : "no");

    moss_tts::MossTtsPromptRequest req{};
    req.text          = opt.text;
    req.language      = opt.language;
    req.instruction   = opt.instruction;
    req.tokens        = opt.tokens;
    req.quality       = opt.quality;
    req.sound_event   = opt.sound_event;
    req.ambient_sound = opt.ambient_sound;

    if (!opt.prompt_wav.empty()) {
        req.mode        = moss_tts::MossTtsPromptMode::CONTINUATION;
        size_t n_frames = 0;
        if (!runtime.encode_reference_wav_file(opt.prompt_wav, req.continuation_audio_codes, n_frames, &err)) {
            std::fprintf(stderr, "error: failed to encode prompt WAV %s: %s\n", opt.prompt_wav.c_str(), err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[moss-tts] encoded continuation prompt WAV: %zu frames\n", n_frames);
    } else if (!opt.reference_wavs.empty()) {
        req.mode = moss_tts::MossTtsPromptMode::GENERATION;
        for (const auto & wav_path : opt.reference_wavs) {
            std::vector<int32_t> codes;
            size_t               n_frames = 0;
            if (!runtime.encode_reference_wav_file(wav_path, codes, n_frames, &err)) {
                std::fprintf(stderr, "error: failed to encode reference WAV %s: %s\n", wav_path.c_str(), err.c_str());
                return 1;
            }
            std::fprintf(stderr, "[moss-tts] encoded reference WAV %s: %zu frames\n", wav_path.c_str(), n_frames);
            req.reference_audio_codes.push_back(std::move(codes));
        }
    }

    moss_tts::MossTtsSamplingParams sp{};
    sp.do_sample                = !opt.greedy;
    sp.text_temperature         = opt.text_temp;
    sp.text_top_k               = opt.text_top_k;
    sp.text_top_p               = opt.text_top_p;
    sp.audio_temperature        = opt.audio_temp;
    sp.audio_top_k              = opt.audio_top_k;
    sp.audio_top_p              = opt.audio_top_p;
    sp.audio_repetition_penalty = opt.rep_penalty;
    sp.seed                     = opt.seed;
    sp.max_new_frames           = opt.max_frames;
    sp.min_new_frames           = opt.min_frames;
    sp.first_chunk_frames       = opt.first_chunk_frames;
    sp.chunk_frames             = opt.chunk_frames;
    sp.decode_audio             = !opt.codes_only;

    moss_tts::MossTtsAudioChunkCallback chunk_cb = nullptr;
    if (opt.streaming_log) {
        chunk_cb = [](const float *, uint32_t ch, size_t n_samp, bool is_final) {
            std::fprintf(stderr, "[moss-tts] stream chunk: %u ch x %zu samples%s\n",
                         ch, n_samp, is_final ? " (final)" : "");
            return true;
        };
    }

    moss_tts::MossTtsSynthesisResult res{};
    const auto                       t_gen_0 = std::chrono::steady_clock::now();
    if (!runtime.synthesize(req, sp, res, chunk_cb, nullptr, &err)) {
        std::fprintf(stderr, "error: synthesis failed: %s\n", err.c_str());
        return 1;
    }
    const auto   t_gen_1 = std::chrono::steady_clock::now();
    const double gen_s   = std::chrono::duration<double>(t_gen_1 - t_gen_0).count();

    std::fprintf(stderr, "[moss-tts] prompt_tokens=%zu generated_frames=%zu eos=%s elapsed=%.2fs\n",
                 res.prompt_tokens, res.generated_frames, res.stopped_by_eos ? "yes" : "no", gen_s);

    if (!opt.codes_only) {
        if (res.pcm_planar.empty() || res.num_samples_per_channel == 0) {
            std::fprintf(stderr, "error: synthesis produced empty audio\n");
            return 1;
        }
        double sum_sq = 0.0;
        double peak   = 0.0;
        for (float v : res.pcm_planar) {
            const double dv = static_cast<double>(v);
            sum_sq += dv * dv;
            peak = std::max(peak, std::fabs(dv));
        }
        const double rms = std::sqrt(sum_sq / static_cast<double>(res.pcm_planar.size()));
        const double dur = static_cast<double>(res.num_samples_per_channel) / static_cast<double>(res.sample_rate);
        const double rtf = (dur > 0.0) ? (gen_s / dur) : 0.0;

        if (!moss_tts::write_wav_i16(opt.output_path, res.pcm_planar.data(), res.num_channels,
                                     res.num_samples_per_channel, res.sample_rate, &err)) {
            std::fprintf(stderr, "error: failed to write WAV: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr,
                     "[moss-tts] wrote %s: %u Hz, %u ch, %zu samples/ch (%.2fs), rms=%.4f, peak=%.4f, rtf=%.2f\n",
                     opt.output_path.c_str(), res.sample_rate, res.num_channels,
                     res.num_samples_per_channel, dur, rms, peak, rtf);
    }
    return 0;
}
