#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cpp-httplib/httplib.h>

#include "ws_handler.h"
#include "omni_ws_sync.h"
#include "session.h"
#include "protocol.h"
#include "omni.h"
#include "common.h"
#include "sampling.h"
#include "llama.h"
#include "log.h"
#include "audition.h"
#include "vision.h"
#include "token2wav/token2wav.h"

namespace fs = std::filesystem;

static double elapsed_ms(std::chrono::steady_clock::time_point start,
                         std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

static bool utf8_cont(unsigned char c) {
    return (c & 0xC0) == 0x80;
}

// Stream-safe UTF-8: emit only complete code points, hold an incomplete trailing
// byte sequence in `pending` until the next fragment, and replace invalid bytes
// with U+FFFD. Prevents broken multi-byte chars when text is chunked over WS.
static std::string sanitize_utf8_stream(std::string & pending,
                                        const std::string & fragment,
                                        bool flush = false) {
    static const std::string replacement = "\xEF\xBF\xBD";
    std::string input = pending + fragment;
    pending.clear();

    std::string out;
    size_t i = 0;
    while (i < input.size()) {
        const unsigned char c = static_cast<unsigned char>(input[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            i++;
            continue;
        }

        int need = 0;
        if (c >= 0xC2 && c <= 0xDF) {
            need = 1;
        } else if (c >= 0xE0 && c <= 0xEF) {
            need = 2;
        } else if (c >= 0xF0 && c <= 0xF4) {
            need = 3;
        } else {
            out += replacement;
            i++;
            continue;
        }

        if (i + need >= input.size()) {
            pending = input.substr(i);
            break;
        }

        bool ok = true;
        for (int j = 1; j <= need; ++j) {
            ok = ok && utf8_cont(static_cast<unsigned char>(input[i + j]));
        }
        if (ok && c == 0xE0) {
            ok = static_cast<unsigned char>(input[i + 1]) >= 0xA0;
        } else if (ok && c == 0xED) {
            ok = static_cast<unsigned char>(input[i + 1]) < 0xA0;
        } else if (ok && c == 0xF0) {
            ok = static_cast<unsigned char>(input[i + 1]) >= 0x90;
        } else if (ok && c == 0xF4) {
            ok = static_cast<unsigned char>(input[i + 1]) < 0x90;
        }

        if (!ok) {
            out += replacement;
            i++;
            continue;
        }

        out.append(input, i, need + 1);
        i += need + 1;
    }

    if (flush && !pending.empty()) {
        out += replacement;
        pending.clear();
    }
    return out;
}

// Build the metrics object attached to downlink events from current runtime
// state (KV length, TTS token count, vision tokens) plus the timings passed in.
static ProtocolMetrics make_runtime_metrics(omni_context * octx,
                                            double prefill_ms = 0.0,
                                            double generate_ms = 0.0,
                                            double wall_clock_ms = 0.0,
                                            int n_tokens = 0,
                                            int vision_slices = 0) {
    ProtocolMetrics metrics;
    metrics.backend = "llama.cpp-omni";
    if (octx) {
        metrics.kv_cache_length = std::max(0, octx->published_kv_length.load(std::memory_order_relaxed));
        metrics.n_tts_tokens = octx->published_tts_length.load(std::memory_order_relaxed);
        if (vision_slices > 0 && octx->ctx_vision) {
            metrics.vision_tokens = vision_slices * vision_n_output_tokens(octx->ctx_vision);
        }
    }
    metrics.prefill_ms = prefill_ms;
    metrics.generate_ms = generate_ms;
    metrics.wall_clock_ms = wall_clock_ms;
    metrics.cost_llm_ms = generate_ms;
    metrics.n_tokens = n_tokens;
    metrics.vision_slices = vision_slices;
    return metrics;
}

static std::string parent_dir(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? "." : path.substr(0, pos);
}

static std::string join_model_path(const std::string & dir, const std::string & rel) {
    if (dir.empty()) {
        return rel;
    }
    if (dir.back() == '/' || dir.back() == '\\') {
        return dir + rel;
    }
    return dir + "/" + rel;
}

std::string resolve_omni_component_path(const std::string & model_root,
                                        const std::vector<std::string> & candidates) {
    if (candidates.empty()) {
        return "";
    }
    std::error_code ec;
    for (const auto & rel : candidates) {
        const std::string candidate = join_model_path(model_root, rel);
        if (fs::exists(candidate, ec) && !ec) {
            return candidate;
        }
        ec.clear();
    }
    return join_model_path(model_root, candidates.front());
}

// Derive vision/audio/TTS sub-model paths from the directory of the main -m
// model (supports MiniCPM-o 5.5 and MiniCPM-o 4.5 layouts in priority order).
// Only fills paths left unset so explicit CLI overrides are preserved.
bool ensure_omni_model_paths(common_params & params) {
    if (params.model.path.empty()) {
        return false;
    }
    const std::string root = parent_dir(params.model.path);
    if (root.empty()) {
        return false;
    }
    if (params.vpm_model.empty()) {
        params.vpm_model = resolve_omni_component_path(root, {
            "vision/MiniCPM-o-5-vision-F16.gguf",
            "vision/mmproj-model-f16.gguf",
            "vision/MiniCPM-o-4_5-vision-F16.gguf",
        });
    }
    if (params.apm_model.empty()) {
        params.apm_model = resolve_omni_component_path(root, {
            "audio/MiniCPM-o-5-audio-F16.gguf",
            "audio/minicpmo-apm.gguf",
            "audio/MiniCPM-o-4_5-audio-F16.gguf",
        });
    }
    if (params.tts_model.empty()) {
        params.tts_model = resolve_omni_component_path(root, {
            "tts/MiniCPM-o-5-tts-F16.gguf",
            "tts/MiniCPM-o-4_5-tts-F16.gguf",
        });
    }
    if (params.tts_bin_dir.empty()) {
        const std::string default_tts_dir = join_model_path(root, "tts");
        std::error_code ec;
        if (fs::exists(default_tts_dir, ec) || params.tts_model.empty()) {
            params.tts_bin_dir = default_tts_dir;
        } else {
            params.tts_bin_dir = parent_dir(params.tts_model);
        }
    }
    LOG_INF("omni model paths: vision=%s audio=%s tts=%s tts_bin_dir=%s\n",
            params.vpm_model.c_str(), params.apm_model.c_str(),
            params.tts_model.c_str(), params.tts_bin_dir.c_str());
    return true;
}

// ============================================================================
// Optional MiniCPM-o 5.5 omni_context field wiring (SFINAE-guarded so builds
// stay green both before and after omni.h adds the 5.5 duplex fields)
// ============================================================================

namespace {

template <typename T, typename = void>
struct has_omni_ls_binary_mode : std::false_type {};
template <typename T>
struct has_omni_ls_binary_mode<T, std::void_t<decltype(std::declval<T &>().ls_binary_mode)>> : std::true_type {};

template <typename T, typename = void>
struct has_omni_ls_speak_threshold : std::false_type {};
template <typename T>
struct has_omni_ls_speak_threshold<T, std::void_t<decltype(std::declval<T &>().ls_speak_threshold)>> : std::true_type {};

template <typename T, typename = void>
struct has_omni_duplex_slot_protocol : std::false_type {};
template <typename T>
struct has_omni_duplex_slot_protocol<T, std::void_t<decltype(std::declval<T &>().duplex_slot_protocol)>> : std::true_type {};

template <typename Ctx>
int read_omni_ls_binary_mode(const Ctx * octx) {
    if constexpr (has_omni_ls_binary_mode<Ctx>::value) {
        return static_cast<int>(octx->ls_binary_mode);
    } else {
        (void) octx;
        return -1;
    }
}

template <typename Ctx>
void write_omni_ls_binary_mode(Ctx * octx, int val) {
    if constexpr (has_omni_ls_binary_mode<Ctx>::value) {
        using FieldT = std::decay_t<decltype(octx->ls_binary_mode)>;
        if constexpr (std::is_same_v<FieldT, bool>) {
            if (val >= 0) {
                octx->ls_binary_mode = (val != 0);
            }
        } else {
            octx->ls_binary_mode = static_cast<FieldT>(val);
        }
    } else {
        (void) octx;
        (void) val;
    }
}

template <typename Ctx>
float read_omni_ls_speak_threshold(const Ctx * octx) {
    if constexpr (has_omni_ls_speak_threshold<Ctx>::value) {
        return static_cast<float>(octx->ls_speak_threshold);
    } else {
        (void) octx;
        return 0.3f;
    }
}

template <typename Ctx>
void write_omni_ls_speak_threshold(Ctx * octx, float val) {
    if constexpr (has_omni_ls_speak_threshold<Ctx>::value) {
        octx->ls_speak_threshold = val;
    } else {
        (void) octx;
        (void) val;
    }
}

template <typename Ctx>
int read_omni_duplex_slot_protocol(const Ctx * octx) {
    if constexpr (has_omni_duplex_slot_protocol<Ctx>::value) {
        return static_cast<int>(octx->duplex_slot_protocol);
    } else {
        (void) octx;
        return -1;
    }
}

template <typename Ctx>
void write_omni_duplex_slot_protocol(Ctx * octx, int val) {
    if constexpr (has_omni_duplex_slot_protocol<Ctx>::value) {
        using FieldT = std::decay_t<decltype(octx->duplex_slot_protocol)>;
        if constexpr (std::is_same_v<FieldT, bool>) {
            if (val >= 0) {
                octx->duplex_slot_protocol = (val != 0);
            }
        } else {
            octx->duplex_slot_protocol = static_cast<FieldT>(val);
        }
    } else {
        (void) octx;
        (void) val;
    }
}

struct OmniContextDefaults {
    std::string omni_voice_clone_prompt;
    std::string omni_assistant_prompt;
    std::string audio_voice_clone_prompt;
    std::string audio_assistant_prompt;
    std::string ref_audio_path;
    int   ls_binary_mode = -1;
    float ls_speak_threshold = 0.3f;
    int   duplex_slot_protocol = -1;
    float length_penalty = 1.0f;
    float listen_prob_scale = 1.0f;
    int   force_listen_count = 3;
    int   max_new_speak_tokens_per_chunk = 26;
    float tts_temperature = 0.8f;
    bool  has_sampling_defaults = false;
    float sampling_temp = 0.8f;
    float sampling_top_p = 0.95f;
    int32_t sampling_top_k = 40;
};

std::mutex g_omni_defaults_mtx;
std::unordered_map<const omni_context *, OmniContextDefaults> g_omni_defaults;

bool lookup_omni_defaults(const omni_context * octx, OmniContextDefaults & out) {
    std::lock_guard<std::mutex> lk(g_omni_defaults_mtx);
    auto it = g_omni_defaults.find(octx);
    if (it == g_omni_defaults.end()) {
        return false;
    }
    out = it->second;
    return true;
}

void rebuild_omni_sampler_if_needed(omni_context * octx) {
    if (!octx || !octx->params || !octx->model || !octx->ctx_sampler) {
        return;
    }
    common_sampler_free(octx->ctx_sampler);
    octx->ctx_sampler = common_sampler_init(octx->model, octx->params->sampling);
}

void restore_omni_defaults(omni_context * octx) {
    if (!octx) {
        return;
    }
    OmniContextDefaults def;
    if (!lookup_omni_defaults(octx, def)) {
        return;
    }
    octx->omni_voice_clone_prompt  = def.omni_voice_clone_prompt;
    octx->omni_assistant_prompt    = def.omni_assistant_prompt;
    octx->audio_voice_clone_prompt = def.audio_voice_clone_prompt;
    octx->audio_assistant_prompt   = def.audio_assistant_prompt;
    octx->ref_audio_path           = def.ref_audio_path;
    octx->length_penalty           = def.length_penalty;
    octx->listen_prob_scale        = def.listen_prob_scale;
    octx->force_listen_count       = def.force_listen_count;
    octx->max_new_speak_tokens_per_chunk = def.max_new_speak_tokens_per_chunk;
    octx->tts_temperature          = def.tts_temperature;
    write_omni_ls_binary_mode(octx, def.ls_binary_mode);
    write_omni_ls_speak_threshold(octx, def.ls_speak_threshold);
    write_omni_duplex_slot_protocol(octx, def.duplex_slot_protocol);
    if (def.has_sampling_defaults && octx->params) {
        const bool sampling_changed =
            octx->params->sampling.temp  != def.sampling_temp  ||
            octx->params->sampling.top_p != def.sampling_top_p ||
            octx->params->sampling.top_k != def.sampling_top_k;
        octx->params->sampling.temp  = def.sampling_temp;
        octx->params->sampling.top_p = def.sampling_top_p;
        octx->params->sampling.top_k = def.sampling_top_k;
        if (sampling_changed) {
            rebuild_omni_sampler_if_needed(octx);
        }
    }
}

} // namespace

void snapshot_omni_defaults(omni_context * octx) {
    if (!octx) {
        return;
    }
    OmniContextDefaults def;
    def.omni_voice_clone_prompt  = octx->omni_voice_clone_prompt;
    def.omni_assistant_prompt    = octx->omni_assistant_prompt;
    def.audio_voice_clone_prompt = octx->audio_voice_clone_prompt;
    def.audio_assistant_prompt   = octx->audio_assistant_prompt;
    def.ref_audio_path           = octx->ref_audio_path;
    def.length_penalty           = octx->length_penalty;
    def.listen_prob_scale        = octx->listen_prob_scale;
    def.force_listen_count       = octx->force_listen_count;
    def.max_new_speak_tokens_per_chunk = octx->max_new_speak_tokens_per_chunk;
    def.tts_temperature          = octx->tts_temperature;
    def.ls_binary_mode           = read_omni_ls_binary_mode(octx);
    def.ls_speak_threshold       = read_omni_ls_speak_threshold(octx);
    def.duplex_slot_protocol     = read_omni_duplex_slot_protocol(octx);
    if (octx->params) {
        def.has_sampling_defaults = true;
        def.sampling_temp  = octx->params->sampling.temp;
        def.sampling_top_p = octx->params->sampling.top_p;
        def.sampling_top_k = octx->params->sampling.top_k;
    }
    std::lock_guard<std::mutex> lk(g_omni_defaults_mtx);
    g_omni_defaults[octx] = std::move(def);
}

void forget_omni_defaults(const omni_context * octx) {
    if (!octx) {
        return;
    }
    OmniContextDefaults def;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_omni_defaults_mtx);
        auto it = g_omni_defaults.find(octx);
        if (it != g_omni_defaults.end()) {
            def = it->second;
            found = true;
            g_omni_defaults.erase(it);
        }
    }
    if (found && def.has_sampling_defaults && octx->params) {
        octx->params->sampling.temp  = def.sampling_temp;
        octx->params->sampling.top_p = def.sampling_top_p;
        octx->params->sampling.top_k = def.sampling_top_k;
    }
}

void apply_omni_duplex_config(omni_context * octx,
                              const std::string & ls_decision_mode,
                              bool has_ls_decision_mode,
                              float ls_speak_threshold,
                              bool has_ls_speak_threshold,
                              int duplex_slot_protocol,
                              bool has_duplex_slot_protocol) {
    if (!octx) {
        return;
    }
    OmniContextDefaults def;
    const bool has_def = lookup_omni_defaults(octx, def);

    if (has_ls_decision_mode) {
        if (ls_decision_mode == "binary") {
            write_omni_ls_binary_mode(octx, 1);
        } else if (ls_decision_mode == "logit_bias") {
            write_omni_ls_binary_mode(octx, 0);
        } else {
            // "auto": restore the model-detected default from omni_init
            write_omni_ls_binary_mode(octx, has_def ? def.ls_binary_mode : -1);
        }
    }

    if (has_ls_speak_threshold) {
        write_omni_ls_speak_threshold(octx, ls_speak_threshold);
    }

    if (has_duplex_slot_protocol) {
        if (duplex_slot_protocol == 0 || duplex_slot_protocol == 1) {
            write_omni_duplex_slot_protocol(octx, duplex_slot_protocol);
        } else {
            // -1: auto — restore the model-detected default from omni_init
            write_omni_duplex_slot_protocol(octx, has_def ? def.duplex_slot_protocol : -1);
        }
    }

    if (octx->duplex_mode) {
        static const std::string kO45DuplexPrefix =
            "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
        static const std::string kO45DuplexSuffix = "<|audio_end|><|im_end|>\n";
        static const std::string kO55DuplexPrefix =
            "<|im_start|>system\nStreaming Omni Conversation.\n<|audio_start|>";
        static const std::string kO55DuplexSuffix = "<|audio_end|><|im_end|>";

        const bool slot_proto = (read_omni_duplex_slot_protocol(octx) > 0);
        const bool is_default_duplex_prompt =
            (octx->omni_voice_clone_prompt == kO45DuplexPrefix || octx->omni_voice_clone_prompt == kO55DuplexPrefix) &&
            (octx->omni_assistant_prompt   == kO45DuplexSuffix || octx->omni_assistant_prompt   == kO55DuplexSuffix);
        if (is_default_duplex_prompt) {
            const std::string & prefix = slot_proto ? kO55DuplexPrefix : kO45DuplexPrefix;
            const std::string & suffix = slot_proto ? kO55DuplexSuffix : kO45DuplexSuffix;
            octx->omni_voice_clone_prompt  = prefix;
            octx->omni_assistant_prompt    = suffix;
            octx->audio_voice_clone_prompt = prefix;
            octx->audio_assistant_prompt   = suffix;
        }
    }

    if (has_ls_decision_mode || has_ls_speak_threshold || has_duplex_slot_protocol) {
        LOG_INF("omni duplex config: ls_decision_mode=%s ls_speak_threshold=%.3f duplex_slot_protocol=%d\n",
                ls_decision_mode.c_str(), ls_speak_threshold, duplex_slot_protocol);
    }
}

void apply_omni_system_prompt(omni_context * octx,
                              const std::string & system_prompt,
                              bool duplex_mode,
                              bool use_ref_audio_slot) {
    if (!octx || system_prompt.empty()) {
        return;
    }

    const std::string kAudioStart = "<|audio_start|>";
    const std::string kAudioEnd   = "<|audio_end|>";
    const std::string kImEnd      = "<|im_end|>";
    const std::string kUserStart  = "<|im_start|>user\n";
    const bool slot_proto = duplex_mode && (read_omni_duplex_slot_protocol(octx) > 0);
    const std::string duplex_im_end = slot_proto ? kImEnd : (kImEnd + "\n");

    auto set_both = [&](const std::string & vc_prompt, const std::string & asst_prompt) {
        octx->omni_voice_clone_prompt  = vc_prompt;
        octx->omni_assistant_prompt    = asst_prompt;
        octx->audio_voice_clone_prompt = vc_prompt;
        octx->audio_assistant_prompt   = asst_prompt;
    };

    // Legacy raw assistant-suffix override (starts with <|audio_end|>)
    if (system_prompt.rfind(kAudioEnd, 0) == 0) {
        octx->omni_assistant_prompt  = system_prompt;
        octx->audio_assistant_prompt = system_prompt;
        return;
    }

    // Pre-formatted ChatML system prompt (starts with "<|")
    if (system_prompt.rfind("<|", 0) == 0) {
        const size_t pos_as = system_prompt.find(kAudioStart);
        const size_t pos_ae = (pos_as != std::string::npos)
            ? system_prompt.find(kAudioEnd, pos_as + kAudioStart.size())
            : std::string::npos;
        if (pos_as != std::string::npos && pos_ae != std::string::npos) {
            set_both(system_prompt.substr(0, pos_as + kAudioStart.size()),
                     system_prompt.substr(pos_ae));
            return;
        }

        const size_t pos_end = system_prompt.find(kImEnd);
        if (use_ref_audio_slot) {
            if (pos_end != std::string::npos) {
                std::string prefix = system_prompt.substr(0, pos_end);
                if (!prefix.empty() && prefix.back() != '\n') {
                    prefix += '\n';
                }
                std::string suffix = kAudioEnd + system_prompt.substr(pos_end);
                if (!duplex_mode && suffix.find("<|im_start|>user") == std::string::npos) {
                    if (!suffix.empty() && suffix.back() != '\n') {
                        suffix += '\n';
                    }
                    suffix += kUserStart;
                }
                set_both(prefix + kAudioStart, suffix);
            } else {
                std::string prefix = system_prompt;
                if (!prefix.empty() && prefix.back() != '\n') {
                    prefix += '\n';
                }
                const std::string suffix = duplex_mode
                    ? (kAudioEnd + duplex_im_end)
                    : (kAudioEnd + kImEnd + "\n" + kUserStart);
                set_both(prefix + kAudioStart, suffix);
            }
        } else {
            if (pos_end != std::string::npos) {
                std::string suffix = system_prompt.substr(pos_end);
                if (!duplex_mode && suffix.find("<|im_start|>user") == std::string::npos) {
                    if (!suffix.empty() && suffix.back() != '\n') {
                        suffix += '\n';
                    }
                    suffix += kUserStart;
                }
                set_both(system_prompt.substr(0, pos_end), suffix);
            } else {
                const std::string suffix = duplex_mode
                    ? duplex_im_end
                    : (kImEnd + "\n" + kUserStart);
                set_both(system_prompt, suffix);
            }
        }
        return;
    }

    // Plain-text custom system prompt: preserve ChatML framing and ref_audio slot
    // so stream_prefill(index=0) injects ref_audio cleanly alongside prompt_cache.gguf.
    std::string sp = system_prompt;
    while (!sp.empty() && (sp.back() == '\n' || sp.back() == '\r')) {
        sp.pop_back();
    }

    if (duplex_mode) {
        if (use_ref_audio_slot) {
            set_both("<|im_start|>system\n" + sp + "\n" + kAudioStart,
                     kAudioEnd + duplex_im_end);
        } else {
            set_both("<|im_start|>system\n" + sp,
                     duplex_im_end);
        }
    } else {
        if (use_ref_audio_slot) {
            set_both("<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n" + kAudioStart,
                     kAudioEnd + sp + kImEnd + "\n" + kUserStart);
        } else {
            set_both("<|im_start|>system\n" + sp,
                     kImEnd + "\n" + kUserStart);
        }
    }
}

static void clear_text_stream_state(omni_context * octx) {
    std::lock_guard<std::mutex> lk(octx->text_mtx);
    octx->text_queue.clear();
    octx->text_done_flag = false;
    octx->text_streaming = false;
}

static void stop_reusable_octx_threads(omni_context * octx) {
    omni_prepare_for_reuse(octx);
}

// Wipe per-session state on a reused context: stop threads, reset counters/flags,
// clear LLM/TTS/whisper KV caches, so the next session starts clean on the same
// loaded model. Used by the shared-octx reuse path in create_session_octx.
static void reset_octx_for_session(omni_context * octx, const ParsedSessionInit & init,
                                   const std::string & output_dir) {
    omni_clear_audio_output_cb(octx);
    stop_reusable_octx_threads(octx);
    restore_omni_defaults(octx);

    const bool duplex_mode = (init.mode == "full_duplex");
    octx->async = true;
    octx->duplex_mode = duplex_mode;
    octx->base_output_dir = output_dir;

    octx->session_stop_event.store(false);
    octx->break_event.store(false);
    octx->current_turn_ended = true; // a reused session starts between turns
    octx->llm_generation_done = false;
    octx->speek_done = true;

    octx->n_past = 0;
    octx->begin_decode_metrics();
    octx->n_keep = 0;
    octx->canvas_pos = {0, 0};
    octx->system_state_snapshot.clear();
    octx->system_snapshot_n_past = 0;
    octx->system_snapshot_canvas_pos = {0, 0};
    sliding_window_reset(octx);
    octx->system_prompt_initialized = false;
    octx->simplex_round_idx = 0;
    octx->wav_turn_base = 0;
    octx->round_start_positions.clear();
    octx->force_listen_used = 0;

    octx->clear_tts_history();
    octx->tts_token_buffer.clear();
    octx->tts_n_past_accumulated = 0;
    octx->tts_condition_saved = false;
    octx->tts_condition_embeddings.clear();
    octx->tts_condition_length = 0;
    octx->tts_condition_n_embd = 0;

    if (octx->token2wav_initialized && octx->token2wav_session) {
        octx->token2wav_session->reset();
        octx->token2wav_buffer = {4218, 4218, 4218};
        octx->token2wav_wav_idx = 0;
    }

    clear_text_stream_state(octx);

    if (octx->ctx_llama) {
        llama_memory_t mem = llama_get_memory(octx->ctx_llama);
        if (mem) {
            llama_memory_clear(mem, /*data=*/true);
        }
    }
    if (octx->ctx_tts_llama) {
        llama_memory_t mem = llama_get_memory(octx->ctx_tts_llama);
        if (mem) {
            llama_memory_clear(mem, /*data=*/true);
        }
    }
    if (octx->ctx_audio) {
        audition_whisper_clear_kv_cache(octx->ctx_audio);
        audition_reset_streaming_mel_state(octx->ctx_audio);
    }
    if (octx->ctx_vision) {
        vision_set_max_slice_nums(octx->ctx_vision, -1);
    }
}

// Apply the optional opaque init.config (sampling/decoding knobs, §6) and
// structured SessionConfig (MiniCPM-o 5.5 duplex options) onto context/params.
// Unknown/missing keys are left at model defaults.
static void apply_session_config(common_params & params, omni_context * octx, const ParsedSessionInit & init) {
    bool sampling_mutated = false;
    if (init.config.is_object()) {
        if (init.config.contains("length_penalty") && init.config.at("length_penalty").is_number()) {
            octx->length_penalty = init.config.at("length_penalty").get<float>();
        }
        if (init.config.contains("listen_prob_scale") && init.config.at("listen_prob_scale").is_number()) {
            octx->listen_prob_scale = init.config.at("listen_prob_scale").get<float>();
        }
        if (init.config.contains("force_listen_count") && init.config.at("force_listen_count").is_number_integer()) {
            octx->force_listen_count = init.config.at("force_listen_count").get<int>();
            octx->force_listen_used = 0;
        }
        if (init.config.contains("max_new_speak_tokens_per_chunk") && init.config.at("max_new_speak_tokens_per_chunk").is_number_integer()) {
            octx->max_new_speak_tokens_per_chunk = init.config.at("max_new_speak_tokens_per_chunk").get<int>();
        }
        if (init.config.contains("tts_temperature") && init.config.at("tts_temperature").is_number()) {
            octx->tts_temperature = init.config.at("tts_temperature").get<float>();
        }
        if (init.config.contains("temperature") && init.config.at("temperature").is_number()) {
            params.sampling.temp = init.config.at("temperature").get<float>();
            sampling_mutated = true;
        }
        if (init.config.contains("top_p") && init.config.at("top_p").is_number()) {
            params.sampling.top_p = init.config.at("top_p").get<float>();
            sampling_mutated = true;
        }
        if (init.config.contains("top_k") && init.config.at("top_k").is_number_integer()) {
            params.sampling.top_k = init.config.at("top_k").get<int>();
            sampling_mutated = true;
        }
    }
    if (sampling_mutated) {
        rebuild_omni_sampler_if_needed(octx);
    }

    const auto & sc = init.session_config;
    apply_omni_duplex_config(octx,
                             sc.ls_decision_mode, sc.has_ls_decision_mode,
                             sc.ls_speak_threshold, sc.has_ls_speak_threshold,
                             sc.duplex_slot_protocol, sc.has_duplex_slot_protocol);
}

// ============================================================================
// TempMediaFiles helpers
// ============================================================================

std::string TempMediaFiles::write_temp_file(const std::string & temp_dir, const std::string & prefix,
                                            const std::string & suffix, const void * data, size_t len) {
    fs::path dir(temp_dir);
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }
    std::string path = (dir / (prefix + suffix)).string();
    std::ofstream out(path, std::ios::binary);
    if (!out) return "";
    out.write(static_cast<const char *>(data), len);
    out.close();
    if (!out) return "";
    return path;
}

std::string TempMediaFiles::write_audio_wav(const std::string & b64, const std::string & temp_dir, int counter) {
    // Decode base64 → float32 PCM samples
    auto pcm = b64_to_float32_pcm(b64);
    if (pcm.empty()) return "";

    // Backend protocol audio payloads are mono float32 PCM in this path.
    int n_samples = static_cast<int>(pcm.size());
    int sample_rate = 16000;
    int n_channels = 1;
    int bits_per_sample = 32;
    int byte_rate = sample_rate * n_channels * bits_per_sample / 8;
    int block_align = n_channels * bits_per_sample / 8;
    int data_size = n_samples * block_align;
    int file_size = 36 + data_size;

    // Build minimal WAV header + PCM data
    std::vector<char> wav(44 + data_size);
    auto wr = [&](int offset, const char * s, int n) { memcpy(&wav[offset], s, n); };
    auto wi = [&](int offset, int32_t val) { memcpy(&wav[offset], &val, 4); };
    auto ws = [&](int offset, int16_t val) { memcpy(&wav[offset], &val, 2); };

    wr(0,  "RIFF", 4); wi(4,  file_size);
    wr(8,  "WAVE", 4);
    wr(12, "fmt ", 4); wi(16, 16);            // subchunk size = 16 for PCM
    ws(20, 3);                                 // audio format = IEEE float
    ws(22, static_cast<int16_t>(n_channels));
    wi(24, sample_rate); wi(28, byte_rate);
    ws(32, static_cast<int16_t>(block_align));
    ws(34, static_cast<int16_t>(bits_per_sample));
    wr(36, "data", 4); wi(40, data_size);
    memcpy(&wav[44], pcm.data(), data_size);

    return write_temp_file(temp_dir, "audio_", "." + std::to_string(counter) + ".wav", wav.data(), wav.size());
}

std::string TempMediaFiles::write_image_jpeg(const std::string & b64, const std::string & temp_dir, int counter) {
    auto raw = b64_decode(b64);
    if (raw.empty()) return "";
    return write_temp_file(temp_dir, "image_", "." + std::to_string(counter) + ".jpg", raw.data(), raw.size());
}

void TempMediaFiles::cleanup() {
    std::error_code ec;
    if (!audio_path.empty()) { fs::remove(audio_path, ec); audio_path.clear(); }
    if (!image_path.empty()) { fs::remove(image_path, ec); image_path.clear(); }
}

static std::string shell_quote(const std::string & value) {
    std::string out = "'";
    for (char c : value) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

static bool file_nonempty(const std::string & path) {
    std::error_code ec;
    return fs::exists(path, ec) && fs::file_size(path, ec) > 0;
}

struct ExtractedVideoMedia {
    std::string video_path;
    std::string audio_path;
    std::vector<std::string> frame_paths;
};

// Decode a base64 MP4 (turn_based `video` content item) to a temp file and use
// ffmpeg to split it into a mono 16k PCM WAV + up to `stack_frames` JPEG frames.
static ExtractedVideoMedia extract_video_mp4_media(const std::string & video_b64,
                                                   const std::string & temp_dir,
                                                   int counter,
                                                   int stack_frames) {
    ExtractedVideoMedia out;
    auto raw = b64_decode(video_b64);
    if (raw.empty()) {
        return out;
    }

    const int n_frames = std::max(1, std::min(stack_frames, 8));
    fs::path dir = fs::path(temp_dir) / ("video_" + std::to_string(counter));
    fs::create_directories(dir);

    out.video_path = (dir / "input.mp4").string();
    {
        std::ofstream f(out.video_path, std::ios::binary);
        if (!f) {
            return out;
        }
        f.write(reinterpret_cast<const char *>(raw.data()), raw.size());
    }
    if (!file_nonempty(out.video_path)) {
        return out;
    }

    std::string audio_path = (dir / "audio.wav").string();
    std::string audio_cmd =
        "ffmpeg -y -hide_banner -loglevel error -i " + shell_quote(out.video_path) +
        " -vn -ac 1 -ar 16000 -c:a pcm_f32le " + shell_quote(audio_path);
    if (std::system(audio_cmd.c_str()) == 0 && file_nonempty(audio_path)) {
        out.audio_path = audio_path;
    }

    std::string frame_pattern = (dir / "frame_%03d.jpg").string();
    std::string frame_cmd =
        "ffmpeg -y -hide_banner -loglevel error -i " + shell_quote(out.video_path) +
        " -an -frames:v " + std::to_string(n_frames) +
        " -q:v 2 " + shell_quote(frame_pattern);
    if (std::system(frame_cmd.c_str()) == 0) {
        for (int i = 1; i <= n_frames; ++i) {
            char name[32];
            snprintf(name, sizeof(name), "frame_%03d.jpg", i);
            std::string frame_path = (dir / name).string();
            if (file_nonempty(frame_path)) {
                out.frame_paths.push_back(frame_path);
            }
        }
    }

    return out;
}

static std::string truncate_for_prompt(const std::string & text, size_t max_chars) {
    if (text.size() <= max_chars) {
        return text;
    }
    return text.substr(0, max_chars) + "...";
}

static std::string first_system_text(const std::vector<ParsedMessage> & messages) {
    std::string text;
    for (const auto & msg : messages) {
        if (msg.role != "system" || msg.text.empty()) {
            continue;
        }
        if (!text.empty()) {
            text += "\n";
        }
        text += msg.text;
    }
    return text;
}

// Build the ChatML body for a turn: single-turn → just the last user text;
// multi-turn → the last up-to-8 non-system messages with role tags preserved
// (matching the Python backend instead of flattening history into one prompt).
static std::string build_turn_based_chatml_body(const std::vector<ParsedMessage> & messages,
                                                const ParsedMessage * last_user_msg) {
    if (!last_user_msg) {
        return "";
    }
    const std::string last_text = last_user_msg->text;
    if (last_text.empty()) {
        return "";
    }

    int non_system_count = 0;
    for (const auto & msg : messages) {
        if (msg.role != "system" && !msg.text.empty()) {
            non_system_count++;
        }
    }
    if (non_system_count <= 1) {
        return last_text;
    }

    std::vector<const ParsedMessage *> tail;
    tail.reserve(8);
    for (auto it = messages.rbegin(); it != messages.rend() && (int)tail.size() < 8; ++it) {
        if (it->role == "system" || it->text.empty()) {
            continue;
        }
        tail.push_back(&(*it));
    }
    std::reverse(tail.begin(), tail.end());

    std::string prompt;
    bool first_content = true;
    for (const ParsedMessage * msg : tail) {
        const bool is_last = (msg == last_user_msg);
        const std::string text = truncate_for_prompt(msg->text, 1200);

        if (first_content) {
            // stream_prefill(index=0) leaves KV at "<|im_start|>user\n".
            if (msg->role != "user") {
                prompt += "<|im_end|>\n<|im_start|>" + msg->role + "\n";
            }
            first_content = false;
        } else {
            prompt += "<|im_start|>" + msg->role + "\n";
        }

        prompt += text;
        if (!is_last) {
            prompt += "<|im_end|>\n";
        }
    }
    return prompt;
}

// Pick the system/assistant prompt templates for a turn: TTS path uses the
// voice-clone (ref-audio) system prompt; text-only path uses a plain system
// message. Respects custom system_text in both paths.
static void configure_turn_based_prompt(omni_context * octx,
                                        bool use_tts_template,
                                        const std::string & system_text) {
    if (!octx) {
        return;
    }

    if (!system_text.empty()) {
        apply_omni_system_prompt(octx, system_text, /*duplex_mode=*/false,
                                 /*use_ref_audio_slot=*/use_tts_template);
        return;
    }

    if (use_tts_template) {
        octx->audio_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        octx->audio_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n<|im_start|>user\n";
        octx->omni_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        octx->omni_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。<|im_end|>\n<|im_start|>user\n";
        return;
    }

    const std::string default_sys = "你是一个有用的助手。请准确、清晰地回答用户问题。";

    // Text-only turn-based chat follows the Python no-TTS path: a normal
    // system message followed by the first user turn. No voice-clone ref audio.
    octx->omni_voice_clone_prompt = "<|im_start|>system\n" + default_sys;
    octx->omni_assistant_prompt = "<|im_end|>\n<|im_start|>user\n";
    octx->audio_voice_clone_prompt = octx->omni_voice_clone_prompt;
    octx->audio_assistant_prompt = octx->omni_assistant_prompt;
}

// ============================================================================
// Session-level omni init helper
// ============================================================================

static std::shared_ptr<omni_context> create_session_octx(
        common_params & params, const ParsedSessionInit & init,
        llama_model * model, llama_context * ctx,
        std::shared_ptr<omni_context> & shared_octx,
        const std::string & output_dir) {
    int media_type = 2; // omni
    bool duplex_mode = (init.mode == "full_duplex");
    bool use_tts = init.use_tts;

    // Build params for omni_init
    auto & p = params;
    p.n_predict = 2048;
    ensure_omni_model_paths(p);

    // Reuse the server-owned context if it matches this session's mode (avoids
    // reloading the model); otherwise tear it down and build a fresh one.
    if (shared_octx && shared_octx->duplex_mode == duplex_mode && shared_octx->use_tts == use_tts) {
        reset_octx_for_session(shared_octx.get(), init, output_dir);
        apply_session_config(p, shared_octx.get(), init);
        if (!init.system_prompt.empty()) {
            apply_omni_system_prompt(shared_octx.get(), init.system_prompt, duplex_mode,
                                     use_tts || !init.ref_audio_b64.empty());
        }
        LOG_INF("create_session_octx: reused shared octx, duplex=%d, output_dir=%s\n",
                duplex_mode, output_dir.c_str());
        return shared_octx;
    }

    if (shared_octx) {
        omni_clear_audio_output_cb(shared_octx.get());
        forget_omni_defaults(shared_octx.get());
        shared_octx.reset();
    }

    omni_context * raw_octx = omni_init(&p, media_type, use_tts, p.tts_bin_dir, /*tts_gpu_layers*/99,
                                        /*token2wav_device*/"gpu:0", duplex_mode,
                                        model, ctx, output_dir);
    if (!raw_octx) {
        LOG_ERR("create_session_octx: omni_init failed\n");
        return nullptr;
    }

    auto octx = wrap_omni_context(raw_octx);
    octx->async = true;
    octx->duplex_mode = duplex_mode;
    snapshot_omni_defaults(octx.get());
    apply_session_config(p, octx.get(), init);

    // Voice clone / custom system prompt (preserves ref_audio & prompt_cache alignment)
    if (!init.system_prompt.empty()) {
        apply_omni_system_prompt(octx.get(), init.system_prompt, duplex_mode,
                                 use_tts || !init.ref_audio_b64.empty());
    }
    shared_octx = octx;

    LOG_INF("create_session_octx: session octx created, duplex=%d, output_dir=%s\n",
            duplex_mode, output_dir.c_str());
    return octx;
}

// ============================================================================
// Main WS handler
// ============================================================================

void handle_ws_backend(httplib::ws::WebSocket & ws,
                        SessionManager & session_mgr,
                        common_params & params_base,
                        llama_model * model,
                        llama_context * ctx,
                        std::shared_ptr<omni_context> & shared_octx,
                        std::mutex & octx_mutex) {
    const std::string temp_dir = (fs::temp_directory_path() / "omni_ws").string();
    fs::create_directories(temp_dir);
    int msg_counter = 0;
    std::vector<std::string> retained_media_files;

    std::string session_id;
    std::shared_ptr<omni_context> octx;
    auto ws_lease = std::make_shared<WsTransportLease<httplib::ws::WebSocket>>(&ws);
    auto audio_state = std::make_shared<WsAudioCallbackState<httplib::ws::WebSocket>>();
    audio_state->ws_lease = ws_lease;
    bool finalized = false;

    // Unified idempotent teardown — MUST be called without holding octx_mutex.
    // Detaches audio_output_cb and close_ws, waits for any in-flight async WS
    // callers to exit before ws goes out of scope, stops/recycles octx if still
    // owned by this session, removes temp media, and closes ws.
    auto finalize_session = [&](const std::string & reason) {
        if (finalized) {
            return;
        }
        finalized = true;

        // 1. Prevent any new async callback from entering and wait for in-flight
        //    audio_output_cb / request_transport_close callers to finish BEFORE
        //    emitting the terminal session.closed frame, so no audio_delta can
        //    trail session.closed.
        audio_state->detach();
        if (octx) {
            omni_clear_audio_output_cb(octx.get());
        }
        if (!session_id.empty()) {
            session_mgr.clear_close_callback(session_id);
        }
        ws_lease->detach_and_wait();

        if (!session_id.empty() && ws.is_open()) {
            std::string ev = make_session_closed(session_id, reason).dump();
            ws.send(ev);
        }

        // 2. This handler owns teardown, including for HTTP-initiated close.
        // Keep the session reserved until no reader can touch the old context.
        if (!session_id.empty()) {
            std::lock_guard<std::mutex> lock(octx_mutex);
            if (octx && session_mgr.has_session(session_id)) {
                stop_speek(octx.get());
                {
                    std::lock_guard<std::mutex> lk(octx->text_mtx);
                    octx->text_queue.clear();
                    octx->text_done_flag = true;
                }
                octx->text_cv.notify_all();
                omni_prepare_for_reuse(octx.get());
            }
            session_mgr.close(session_id);
            if (octx) {
                octx->session_stop_event.store(false);
            }
        }

        // 3. Remove temporary media files (non-throwing).
        std::error_code ec;
        for (const auto & path : retained_media_files) {
            fs::remove(path, ec);
        }
        retained_media_files.clear();

        ws.close();
    };

    // Guarantee safe teardown even if an unexpected exception unwinds this frame.
    struct SessionExitGuard {
        decltype(finalize_session) & fn;
        ~SessionExitGuard() { fn("internal_error"); }
    } exit_guard{finalize_session};

    // Helper: fail-fast — MUST NOT be invoked while holding octx_mutex.
    auto fail_fast = [&](const std::string & /*sid*/, const std::string & reason) {
        finalize_session(reason);
    };

    // Helper: send a JSON event over WS
    auto send_event = [&](const json & ev) -> bool {
        return ws.send(ev.dump());
    };

    struct DecodeThreadGuard {
        std::thread & thread;
        std::shared_ptr<omni_context> ctx_ref;
        ~DecodeThreadGuard() {
            if (thread.joinable()) {
                if (ctx_ref) {
                    stop_speek(ctx_ref.get());
                }
                thread.join();
            }
        }
    };

    // ================================================================
    // Step 1: Read first message — must be session.init
    // ================================================================
    std::string raw_first;
    auto read_result = ws.read(raw_first);
    if (read_result != httplib::ws::ReadResult::Text) {
        LOG_WRN("WS /backend: failed to read init message\n");
        finalized = true;
        return; // no session yet, just return
    }

    json first_msg;
    try {
        first_msg = json::parse(raw_first);
    } catch (...) {
        LOG_ERR("WS /backend: invalid JSON in init message\n");
        finalized = true;
        ws.close();
        return;
    }

    auto parsed_init = parse_session_init(first_msg);
    if (!parsed_init.ok) {
        LOG_ERR("WS /backend: session.init parse failed: %s\n", parsed_init.error.c_str());
        // Fail-fast without session — just close
        finalized = true;
        ws.close();
        return;
    }

    // ================================================================
    // Step 2: Allocate & activate session, create omni_context
    // ================================================================
    session_id = session_mgr.allocate();
    if (session_id.empty()) {
        // Already an active session
        LOG_ERR("WS /backend: session.init rejected — active session exists\n");
        finalized = true;
        ws.close();
        return;
    }
    audio_state->session_id = session_id;

    std::string session_output_dir = (fs::path(temp_dir) / session_id).string();

    {
        std::lock_guard<std::mutex> lock(octx_mutex);
        octx = create_session_octx(params_base, parsed_init, model, ctx, shared_octx, session_output_dir);
    }
    if (!octx) {
        fail_fast(session_id, "omni_init_failed");
        return;
    }

    // Full-duplex requires index=0 prefill before the first frame. This
    // initializes the system prompt and starts the duplex encoder/LLM pipeline.
    if (parsed_init.mode == "full_duplex" || !parsed_init.ref_audio_b64.empty()) {
        std::string voice_wav;
        if (!parsed_init.ref_audio_b64.empty()) {
            voice_wav = TempMediaFiles::write_audio_wav(parsed_init.ref_audio_b64, temp_dir, msg_counter++);
        }
        if (!parsed_init.ref_audio_b64.empty() && voice_wav.empty()) {
            fail_fast(session_id, "voice_audio_decode_failed");
            return;
        }
        bool voice_prefill_ok = false;
        {
            std::lock_guard<std::mutex> lock(octx_mutex);
            voice_prefill_ok = stream_prefill(octx.get(), voice_wav, /*img*/"", /*index*/0);
            if (voice_prefill_ok && octx->llm_thread_info) {
                octx->llm_thread_info->start = std::chrono::steady_clock::now();
            }
        }
        if (!voice_wav.empty()) {
            std::error_code ec;
            fs::remove(voice_wav, ec);
        }
        if (!voice_prefill_ok) {
            LOG_ERR("WS /backend: voice prefill failed\n");
            fail_fast(session_id, "voice_prefill_failed");
            return;
        }
    }

    // Activate session
    bool activated = false;
    {
        std::lock_guard<std::mutex> lock(octx_mutex);
        activated = session_mgr.activate(session_id, octx, [ws_lease, sid = session_id]() {
            auto guard = ws_lease->acquire();
            if (guard) {
                guard.get()->shutdown_with_message(make_session_closed(sid, "client_closed").dump(),
                                                   httplib::ws::CloseStatus::Normal, "client_closed");
            }
        });
    }
    if (!activated) {
        LOG_ERR("WS /backend: session activate failed for %s\n", session_id.c_str());
        fail_fast(session_id, "activate_failed");
        return;
    }

    // Send session.created
    send_event(make_session_created(session_id, parsed_init.mode, make_runtime_metrics(octx.get())));

    LOG_INF("WS /backend: session %s activated, mode=%s\n", session_id.c_str(), parsed_init.mode.c_str());

    // ================================================================
    // Setup audio output callback — sends audio_delta events via WS
    // ================================================================
    std::weak_ptr<omni_context> octx_weak = octx;
    omni_set_audio_output_cb(
        octx.get(),
        [audio_state, octx_weak](const float * samples, int n_samples, int /*sample_rate*/, bool /*is_final*/, uint64_t generation) {
            auto octx_locked = octx_weak.lock();
            if (!octx_locked) {
                return;
            }
            audio_state->on_audio_chunk(
                samples, n_samples, generation,
                [&](uint64_t g) {
                    return g == octx_locked->audio_generation.load() && !octx_locked->session_stop_event.load();
                },
                [&](httplib::ws::WebSocket & active_ws,
                    const std::string & sid,
                    const std::string & rid,
                    std::chrono::steady_clock::time_point resp_start, const auto & accept_write) {
                    std::string b64 = float32_pcm_to_b64(samples, static_cast<size_t>(n_samples));
                    ProtocolMetrics metrics = make_runtime_metrics(
                        octx_locked.get(), 0.0, 0.0, elapsed_ms(resp_start));
                    json ev = make_audio_delta(sid, rid, b64, metrics);
                    active_ws.send_if(ev.dump(), accept_write);
                });
        });

    // ================================================================
    // Step 3: Read loop — process input.append messages
    // ================================================================
    std::string raw;
    int response_seq = 0;
    // A forced-listen tick skips decode and leaves its prefill unconsumed;
    // the next tick advances the generation again to retire it.
    bool retire_previous_tick = false;

    while (true) {
        read_result = ws.read(raw);
        if (read_result != httplib::ws::ReadResult::Text || !session_mgr.is_active(session_id)) {
            break; // WS closed or error
        }

        json msg;
        try {
            msg = json::parse(raw);
        } catch (...) {
            fail_fast(session_id, "invalid_json");
            return;
        }

        // Validate message type
        std::string msg_type;
        if (msg.contains("type") && msg.at("type").is_string()) {
            msg_type = msg.at("type").get<std::string>();
        }

        if (msg_type != "input.append") {
            // Unknown or invalid type after init → fail-fast
            LOG_ERR("WS /backend: unexpected message type '%s' from session %s\n",
                    msg_type.c_str(), session_id.c_str());
            fail_fast(session_id, "unexpected_message_type");
            return;
        }

        auto parsed_input = parse_input_append(msg);
        if (!parsed_input.ok) {
            fail_fast(session_id, "invalid_input");
            return;
        }

        const auto t_request_start = std::chrono::steady_clock::now();
        response_seq++;
        std::string response_id = session_id + "_resp_" + std::to_string(response_seq);
        audio_state->transition_response(ws, response_id, t_request_start, [&] {
            // An ordinary full-duplex tick continues the current speech. Advancing
            // the generation would drop queued TTS/Token2Wav work and reset their
            // streaming state. Replacement turns and forced listens still cancel.
            if (parsed_init.mode == "full_duplex" && !parsed_input.force_listen && !retire_previous_tick) {
                return octx->audio_generation.load();
            }
            return omni_advance_audio_generation(octx.get());
        });
        retire_previous_tick = parsed_input.force_listen;

        // Branch: full_duplex vs turn_based. The input shape MUST match the
        // session mode (schema §7.4 / network §7): turn_based MUST carry
        // `messages`, full_duplex MUST NOT. A mismatch is a fatal protocol
        // violation, not a recoverable branch.
        if (parsed_init.mode == "turn_based") {
            // ================================================================
            // Turn-based input processing
            // ================================================================
            if (parsed_input.messages.is_null()) {
                fail_fast(session_id, "mode_mismatch");
                return;
            }
            auto parsed_msgs = parse_messages_array(parsed_input.messages);
            if (parsed_msgs.empty()) {
                fail_fast(session_id, "empty_messages");
                return;
            }

            TempMediaFiles tmp_files;
            std::vector<std::string> extra_image_paths;
            std::vector<std::string> turn_temp_paths;
            int turn_vision_slices = 0;

            // Images: take all images from the last user message
            const ParsedMessage * last_user_msg = nullptr;
            for (auto it = parsed_msgs.rbegin(); it != parsed_msgs.rend(); ++it) {
                if (it->role == "user") {
                    last_user_msg = &(*it);
                    break;
                }
            }

            if (last_user_msg) {
                int input_index = ++msg_counter;
                for (const auto & img_b64 : last_user_msg->image_b64s) {
                    std::string ipath = TempMediaFiles::write_image_jpeg(img_b64, temp_dir, input_index);
                    if (!ipath.empty()) {
                        tmp_files.image_path = ipath; // last image wins
                    }
                }
                // Audio: use the first audio from the last user message
                if (!last_user_msg->audio_b64s.empty()) {
                    tmp_files.audio_path = TempMediaFiles::write_audio_wav(
                        last_user_msg->audio_b64s[0], temp_dir, input_index);
                }
                for (size_t i = 0; i < last_user_msg->video_b64s.size(); ++i) {
                    const int stack_frames = i < last_user_msg->video_stack_frames.size()
                                           ? last_user_msg->video_stack_frames[i]
                                           : 1;
                    ExtractedVideoMedia video = extract_video_mp4_media(
                        last_user_msg->video_b64s[i], temp_dir, ++msg_counter, stack_frames);
                    if (!video.video_path.empty()) {
                        turn_temp_paths.push_back(video.video_path);
                    }
                    if (!video.audio_path.empty() && tmp_files.audio_path.empty()) {
                        tmp_files.audio_path = video.audio_path;
                    } else if (!video.audio_path.empty()) {
                        turn_temp_paths.push_back(video.audio_path);
                    }
                    for (const auto & frame_path : video.frame_paths) {
                        if (tmp_files.image_path.empty()) {
                            tmp_files.image_path = frame_path;
                        } else {
                            extra_image_paths.push_back(frame_path);
                        }
                    }
                    if (video.frame_paths.empty()) {
                        tmp_files.cleanup();
                        for (const auto & path : turn_temp_paths) fs::remove(path);
                        fail_fast(session_id, "video_decode_failed");
                        return;
                    }
                }
            }

            // The page opens a fresh backend session for every turn. Match the
            // Python backend by preserving message roles in ChatML instead of
            // summarizing history into a single natural-language prompt.
            std::string system_text = first_system_text(parsed_msgs);
            if (system_text.empty()) {
                system_text = parsed_init.system_prompt;
            }
            std::string prompt = build_turn_based_chatml_body(parsed_msgs, last_user_msg);

            turn_vision_slices = (tmp_files.image_path.empty() ? 0 : 1) + (int)extra_image_paths.size();
            double prefill_ms = 0.0;
            double generate_ms = 0.0;

            // Prefill with text + audio + image/video frames
            std::string prefill_error;
            {
                const auto t_prefill_start = std::chrono::steady_clock::now();
                std::lock_guard<std::mutex> lock(octx_mutex);
                if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                    prefill_error = "client_closed";
                } else {
                    if (octx->params) {
                        octx->params->n_predict = parsed_input.max_new_tokens;
                    }
                    octx->length_penalty = parsed_input.length_penalty;
                    const bool prev_use_tts = octx->use_tts;
                    octx->use_tts = parsed_input.use_tts_template;
                    configure_turn_based_prompt(octx.get(), parsed_input.use_tts_template, system_text);
                    if (!octx->system_prompt_initialized) {
                        if (!stream_prefill(octx.get(), /*aud*/"", /*img*/"", /*index*/0)) {
                            prefill_error = "system_prefill_failed";
                        }
                    }
                    if (prefill_error.empty()) {
                        int input_index = msg_counter > 0 ? msg_counter : ++msg_counter;
                        if (!stream_prefill(octx.get(), tmp_files.audio_path, tmp_files.image_path,
                                            input_index, parsed_input.max_slice_nums, prompt)) {
                            prefill_error = "prefill_failed";
                        }
                    }
                    if (prefill_error.empty()) {
                        for (const auto & image_path : extra_image_paths) {
                            if (!stream_prefill(octx.get(), /*aud*/"", image_path,
                                                ++msg_counter, parsed_input.max_slice_nums, /*text*/"")) {
                                prefill_error = "video_frame_prefill_failed";
                                break;
                            }
                        }
                    }
                    octx->use_tts = prev_use_tts;
                    if (prefill_error.empty()) {
                        prefill_ms = elapsed_ms(t_prefill_start);
                    }
                }
            }
            if (!prefill_error.empty()) {
                tmp_files.cleanup();
                std::error_code ec;
                for (const auto & path : extra_image_paths) fs::remove(path, ec);
                for (const auto & path : turn_temp_paths) fs::remove(path, ec);
                if (prefill_error == "client_closed") {
                    goto cleanup;
                }
                fail_fast(session_id, prefill_error);
                return;
            }

            if (!tmp_files.audio_path.empty()) retained_media_files.push_back(tmp_files.audio_path);
            if (!tmp_files.image_path.empty()) retained_media_files.push_back(tmp_files.image_path);
            for (const auto & path : extra_image_paths) retained_media_files.push_back(path);
            for (const auto & path : turn_temp_paths) retained_media_files.push_back(path);
            tmp_files.audio_path.clear();
            tmp_files.image_path.clear();

            if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                goto cleanup;
            }

            // Decode
            bool streaming = parsed_input.streaming;
            std::string full_text;
            std::string utf8_pending;
            std::string full_audio_b64;

            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_queue.clear();
                octx->text_done_flag = false;
                octx->text_streaming = true;
            }

            // Non-streaming + TTS: collect PCM during decode/drain and return it
            // in response.done.audio. Streaming keeps emitting audio deltas.
            {
                std::lock_guard<std::mutex> lk(audio_state->mtx);
                audio_state->accumulate = !streaming;
                audio_state->accum.clear();
            }

            const auto t_generate_start = std::chrono::steady_clock::now();
            std::atomic<double> decode_elapsed_ms{0.0};
            std::atomic<bool> drain_timed_out{false};
            std::thread decode_thread([octx, &octx_mutex, &session_mgr, session_id,
                                       debug_dir = session_output_dir,
                                       use_tts_for_turn = parsed_input.use_tts_template,
                                       t_generate_start, &decode_elapsed_ms, &drain_timed_out]() {
                OmniTextDoneGuard done_guard(octx->text_mtx, octx->text_cv, octx->text_done_flag);
                std::lock_guard<std::mutex> lock(octx_mutex);
                if (octx->break_event.load() || !session_mgr.is_active(session_id)) {
                    return;
                }
                const bool prev_use_tts = octx->use_tts;
                struct UseTtsRestoreGuard {
                    omni_context * ctx;
                    bool prev;
                    ~UseTtsRestoreGuard() { ctx->use_tts = prev; }
                } tts_restore{octx.get(), prev_use_tts};
                octx->use_tts = use_tts_for_turn;
                try {
                    stream_decode(octx.get(), debug_dir, -1);
                    decode_elapsed_ms.store(elapsed_ms(t_generate_start));
                    if (use_tts_for_turn && !octx->break_event.load()) {
                        if (!omni_duplex_drain_tts_audio(octx.get(), /*max_wait_ms*/120000, /*idle_ms*/3000)) {
                            drain_timed_out.store(true);
                        }
                    }
                } catch (const std::exception & e) {
                    LOG_ERR("WS /backend turn_based stream_decode threw: %s\n", e.what());
                } catch (...) {
                    LOG_ERR("WS /backend turn_based stream_decode threw unknown exception\n");
                }
            });
            DecodeThreadGuard decode_guard{decode_thread, octx};

            bool ws_disconnected = false;
            while (true) {
                std::string frag;
                if (!poll_omni_ws_fragment(octx->text_mtx, octx->text_cv, octx->text_queue,
                                           octx->text_done_flag, frag)) {
                    break;
                }

                if (!frag.empty()) {
                    if (frag == "__IS_LISTEN__") {
                        // Express listen via the kind=listen delta channel
                        // (schema §5.1 / network §6.3) in both streaming and
                        // non-streaming (non-streaming deltas allowed per
                        // network §4.2). response.done.reason stays turn_end.
                        if (!send_event(make_listen_delta(
                            session_id, response_id,
                            make_runtime_metrics(octx.get(), prefill_ms,
                                                 elapsed_ms(t_generate_start),
                                                 elapsed_ms(t_request_start), 0,
                                                 turn_vision_slices)))) {
                            ws_disconnected = true;
                        }
                        break;
                    } else if (frag == "__END_OF_TURN__") {
                        // handled by response.done
                    } else {
                        const std::string text = sanitize_utf8_stream(utf8_pending, frag);
                        full_text += text;
                        if (streaming && !text.empty()) {
                            if (!send_event(make_text_delta(
                                session_id, response_id, text,
                                make_runtime_metrics(octx.get(), prefill_ms,
                                                     elapsed_ms(t_generate_start),
                                                     elapsed_ms(t_request_start), 0,
                                                     turn_vision_slices)))) {
                                ws_disconnected = true;
                                break;
                            }
                        }
                    }
                }

                if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                    ws_disconnected = true;
                    break;
                }
            }

            if (ws_disconnected) {
                stop_speek(octx.get());
                if (decode_thread.joinable()) decode_thread.join();
                goto cleanup;
            }

            if (decode_thread.joinable()) decode_thread.join();
            generate_ms = decode_elapsed_ms.load();
            if (generate_ms <= 0.0) {
                generate_ms = elapsed_ms(t_generate_start);
            }
            if (drain_timed_out.load()) {
                LOG_WRN("WS /backend: timed out waiting for TTS audio drain for session %s\n",
                        session_id.c_str());
            }
            if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                goto cleanup;
            }
            {
                const std::string text = sanitize_utf8_stream(utf8_pending, "", true);
                full_text += text;
                if (streaming && !text.empty()) {
                    send_event(make_text_delta(
                        session_id, response_id, text,
                        make_runtime_metrics(octx.get(), prefill_ms, generate_ms,
                                             elapsed_ms(t_request_start), 0,
                                             turn_vision_slices)));
                }
            }

            // Non-streaming: hand the buffered PCM to response.done.audio and
            // stop accumulating so later turns / full-duplex stream normally.
            {
                std::lock_guard<std::mutex> lk(audio_state->mtx);
                if (audio_state->accumulate && !audio_state->accum.empty()) {
                    full_audio_b64 = float32_pcm_to_b64(
                        audio_state->accum.data(), audio_state->accum.size());
                }
                audio_state->accumulate = false;
                audio_state->accum.clear();
            }

            // Send response.done (streaming may have sent deltas already, but done is always sent)
            ProtocolMetrics done_metrics = make_runtime_metrics(
                octx.get(), prefill_ms, generate_ms, elapsed_ms(t_request_start),
                std::max(0, octx->published_kv_length.load(std::memory_order_relaxed) -
                            octx->published_decode_start.load(std::memory_order_relaxed)), turn_vision_slices);
            if (parsed_input.use_tts_template) {
                done_metrics.cost_tts_ms = std::max(
                    0.0, done_metrics.wall_clock_ms - prefill_ms - generate_ms);
            }
            // reason is a turn-completion reason (network §6.6); the listen
            // decision is conveyed via the kind=listen delta above, not here.
            send_event(make_response_done(session_id, response_id, full_text,
                                          full_audio_b64, "turn_end",
                                          done_metrics));

        } else {
            // ================================================================
            // Full-duplex input processing
            // ================================================================
            // full_duplex MUST NOT carry turn_based `messages` (schema §7.4).
            if (!parsed_input.messages.is_null()) {
                fail_fast(session_id, "mode_mismatch");
                return;
            }
            if (parsed_input.audio_b64.empty()) {
                fail_fast(session_id, "missing_audio");
                return;
            }

            TempMediaFiles tmp_files;
            int input_index = ++msg_counter;
            double prefill_ms = 0.0;
            int turn_vision_slices = parsed_input.video_frames_b64.empty() ? 0 : 1;

            // Write audio to temp WAV
            if (!parsed_input.audio_b64.empty()) {
                tmp_files.audio_path = TempMediaFiles::write_audio_wav(
                    parsed_input.audio_b64, temp_dir, input_index);
            }

            // Write first video frame to temp image
            if (!parsed_input.video_frames_b64.empty()) {
                tmp_files.image_path = TempMediaFiles::write_image_jpeg(
                    parsed_input.video_frames_b64[0], temp_dir, input_index);
            }

            // Prefill
            std::string prefill_error;
            {
                const auto t_prefill_start = std::chrono::steady_clock::now();
                std::lock_guard<std::mutex> lock(octx_mutex);
                if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                    prefill_error = "client_closed";
                } else if (!stream_prefill(octx.get(), tmp_files.audio_path, tmp_files.image_path,
                                           input_index, parsed_input.max_slice_nums)) {
                    prefill_error = "prefill_failed";
                } else {
                    prefill_ms = elapsed_ms(t_prefill_start);
                }
            }
            if (!prefill_error.empty()) {
                tmp_files.cleanup();
                if (prefill_error == "client_closed") {
                    goto cleanup;
                }
                fail_fast(session_id, prefill_error);
                return;
            }

            if (!tmp_files.audio_path.empty()) retained_media_files.push_back(tmp_files.audio_path);
            if (!tmp_files.image_path.empty()) retained_media_files.push_back(tmp_files.image_path);
            tmp_files.audio_path.clear();
            tmp_files.image_path.clear();

            // force_listen: caller forces this step to LISTEN — skip decoding
            // and immediately report a listen delta, then wait for next input.
            if (parsed_input.force_listen) {
                if (!send_event(make_listen_delta(
                    session_id, response_id,
                    make_runtime_metrics(octx.get(), prefill_ms, 0.0,
                                         elapsed_ms(t_request_start), 0,
                                         turn_vision_slices)))) {
                    goto cleanup;
                }
                continue;
            }

            if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                goto cleanup;
            }

            // Decode: start background thread, poll text_queue on this thread
            std::string debug_dir = session_output_dir;

            // Reset text streaming state
            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_queue.clear();
                octx->text_done_flag = false;
                octx->text_streaming = true;
            }

            const auto t_generate_start = std::chrono::steady_clock::now();
            bool decode_ok = false;
            std::thread decode_thread([octx, &octx_mutex, &session_mgr, session_id, debug_dir, &decode_ok]() {
                OmniTextDoneGuard done_guard(octx->text_mtx, octx->text_cv, octx->text_done_flag);
                std::lock_guard<std::mutex> lock(octx_mutex);
                if (octx->break_event.load() || !session_mgr.is_active(session_id)) {
                    return;
                }
                try {
                    decode_ok = stream_decode(octx.get(), debug_dir, -1);
                } catch (const std::exception & e) {
                    LOG_ERR("WS /backend full_duplex stream_decode threw: %s\n", e.what());
                } catch (...) {
                    LOG_ERR("WS /backend full_duplex stream_decode threw unknown exception\n");
                }
            });
            DecodeThreadGuard decode_guard{decode_thread, octx};

            // Collect full text for response.done
            std::string full_text;
            std::string utf8_pending;
            bool ws_disconnected = false;
            bool listened = false;

            // Poll text_queue
            while (true) {
                std::string frag;
                if (!poll_omni_ws_fragment(octx->text_mtx, octx->text_cv, octx->text_queue,
                                           octx->text_done_flag, frag)) {
                    break;
                }

                if (!frag.empty()) {
                    if (frag == "__IS_LISTEN__") {
                        // Model switched to listen
                        listened = true;
                        if (!send_event(make_listen_delta(
                            session_id, response_id,
                            make_runtime_metrics(octx.get(), prefill_ms,
                                                 elapsed_ms(t_generate_start),
                                                 elapsed_ms(t_request_start), 0,
                                                 turn_vision_slices)))) {
                            ws_disconnected = true;
                        }
                        break; // Done for this input
                    } else if (frag == "__END_OF_TURN__") {
                        // Turn ended — will be handled by response.done
                    } else {
                        // Text delta
                        const std::string text = sanitize_utf8_stream(utf8_pending, frag);
                        full_text += text;
                        if (!text.empty()) {
                            if (!send_event(make_text_delta(
                                session_id, response_id, text,
                                make_runtime_metrics(octx.get(), prefill_ms,
                                                     elapsed_ms(t_generate_start),
                                                     elapsed_ms(t_request_start), 0,
                                                     turn_vision_slices)))) {
                                ws_disconnected = true;
                                break;
                            }
                        }
                    }
                }

                // Check if session was closed externally
                if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                    ws_disconnected = true;
                    break;
                }
            }

            if (ws_disconnected) {
                stop_speek(octx.get());
                if (decode_thread.joinable()) {
                    decode_thread.join();
                }
                goto cleanup;
            }

            if (decode_thread.joinable()) {
                decode_thread.join();
            }
            if (!session_mgr.is_active(session_id) || octx->break_event.load()) {
                goto cleanup;
            }
            if (!decode_ok) {
                LOG_WRN("WS /backend discarded full_duplex decode for response %s\n", response_id.c_str());
                // Cancel partial speech and any prefill this decode left unconsumed.
                ws.with_write_lock([&] { omni_advance_audio_generation(octx.get()); });
                if (!send_event(make_response_done(
                        session_id, response_id, full_text, "", "decode_failed",
                        make_runtime_metrics(octx.get(), prefill_ms, elapsed_ms(t_generate_start),
                                             elapsed_ms(t_request_start), 0, turn_vision_slices)))) {
                    goto cleanup;
                }
                continue;
            }
            double generate_ms = elapsed_ms(t_generate_start);
            {
                const std::string text = sanitize_utf8_stream(utf8_pending, "", true);
                if (!text.empty()) {
                    full_text += text;
                    send_event(make_text_delta(
                        session_id, response_id, text,
                        make_runtime_metrics(octx.get(), prefill_ms,
                                             elapsed_ms(t_generate_start),
                                             elapsed_ms(t_request_start), 0,
                                             turn_vision_slices)));
                }
            }
            bool emitted_audio = false;
            {
                std::lock_guard<std::mutex> lk(audio_state->mtx);
                emitted_audio = audio_state->emitted_audio;
            }
            // Trailing PCM of the previous speech can arrive during a listen step.
            if (!full_text.empty() || (emitted_audio && !listened)) {
                // Full-duplex speak responses also need an explicit completion
                // boundary; pure listen steps are represented by listen delta only.
                send_event(make_response_done(
                    session_id, response_id, full_text, /*audio_base64*/"",
                    "turn_end",
                    make_runtime_metrics(octx.get(), prefill_ms, generate_ms,
                                         elapsed_ms(t_request_start), 0,
                                         turn_vision_slices)));
            }
        }
    }

cleanup:

    // ================================================================
    // Step 4: WS disconnect — cleanup
    // ================================================================
    LOG_INF("WS /backend: session %s disconnected\n", session_id.c_str());
    finalize_session("client_disconnected");
}
