#include "omni-impl.h"
#include "vision.h"
#include "audition.h"
#include "duplex-cpu-budget.h"
#include "omni.h"
#include "omni-prefix-snapshot.h"
#include "sidecar-paths.h"
#include "omni_speech_pipeline.h"
#include "token2wav/token2wav-impl.h"
#include "token2wav/t2w-stream-config.h"
#include "voxcpm2/voxcpm2_wav.h"

#include "llama.h"
#include "src/llama-ext.h"
#include "src/llama-kv-config.h"
#include "src/llama-thread-affinity.h"
#include "common/common.h"
#include "common/sampling.h"
#include "common/speculative.h"
#include "common/common-runtime-config.h"
#include "gguf.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include <optional>
#include <iostream>
#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <locale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>
#include <set>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <deque>
#include <filesystem>
#include <future>
#include <type_traits>
#include <unordered_map>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <sstream>
#include <random>
#include <cstdarg>
#include <signal.h>

#ifdef __ANDROID__
#include <android/log.h>
// The Android app and llama-common already load liblog. Keep libomni
// linkable on its own without adding a direct build dependency here.
#pragma weak __android_log_print

void OmniDuplexPerf::emit(Turn & turn) {
    if (!__android_log_print) {
        turn = {};
        return;
    }
    const auto ratio = [](double n, double d) { return d > 0 ? n / d : 0.0; };
    __android_log_print(ANDROID_LOG_INFO, "OmniPerf",
        "turn_id=%llu outcome=%s vpm_ms=%.1f apm_ms=%.1f silent_elided=%" PRId64 " "
        "prefill_tok=%" PRId64 " prefill_ms=%.1f prefill_tps=%.1f decode_tok=%" PRId64 " decode_ms=%.1f decode_tps=%.1f "
        "draft_ms=%.1f verify_ms=%.1f b1_calls=%" PRId64 " verify_calls=%" PRId64 " b1_ms=%.1f tts_wait_ms=%.1f "
        "dspark_drafted=%" PRId64 " dspark_accepted=%" PRId64 " tts_ms=%.1f tts_rtf=%.3f t2w_ms=%.1f t2w_rtf=%.3f audio_dur_ms=%.1f "
        "b1_step0_calls=%" PRId64 " b1_step0_ms=%.1f b1_no_rows_calls=%" PRId64 " b1_no_rows_ms=%.1f "
        "b1_empty_draft_calls=%" PRId64 " b1_empty_draft_ms=%.1f b1_suspended_calls=%" PRId64 " b1_suspended_ms=%.1f "
        "b1_unavailable_calls=%" PRId64 " b1_unavailable_ms=%.1f b1_empty_confidence_calls=%" PRId64 " b1_empty_confidence_ms=%.1f",
        static_cast<unsigned long long>(turn.id), turn.outcome,
        turn.vpm_ms, turn.apm_ms, turn.silent_elided,
        turn.prefill_tok, turn.prefill_ms, ratio(1000.0 * turn.prefill_tok, turn.prefill_ms),
        turn.decode_tok, turn.decode_ms, ratio(1000.0 * turn.decode_tok, turn.decode_ms),
        turn.draft_ms, turn.verify_ms, turn.b1_calls, turn.verify_calls, turn.b1_ms, turn.tts_wait_ms,
        turn.dspark_drafted, turn.dspark_accepted, turn.tts_ms, ratio(turn.tts_ms, turn.audio_ms),
        turn.t2w_ms, ratio(turn.t2w_ms, turn.audio_ms), turn.audio_ms,
        turn.reasons[OmniDuplexB1Stats::step0].calls, turn.reasons[OmniDuplexB1Stats::step0].ms,
        turn.reasons[OmniDuplexB1Stats::no_rows].calls, turn.reasons[OmniDuplexB1Stats::no_rows].ms,
        turn.reasons[OmniDuplexB1Stats::empty_draft].calls, turn.reasons[OmniDuplexB1Stats::empty_draft].ms,
        turn.reasons[OmniDuplexB1Stats::suspended].calls, turn.reasons[OmniDuplexB1Stats::suspended].ms,
        turn.reasons[OmniDuplexB1Stats::unavailable].calls, turn.reasons[OmniDuplexB1Stats::unavailable].ms,
        turn.empty_confidence.calls, turn.empty_confidence.ms);
    turn = {};
}

void OmniDuplexPerf::reset() {
    std::lock_guard<std::mutex> lock(mtx);
    for (auto & turn : turns) {
        turn = {};
    }
    total = {};
    active_id = 0;
    next_id = 0;
}

std::string OmniDuplexPerf::snapshot_json() {
    std::lock_guard<std::mutex> lock(mtx);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(3)
        << "{\"prefill_tokens\":" << total.prefill_tok
        << ",\"prefill_ms\":" << total.prefill_ms
        << ",\"decode_tokens\":" << total.decode_tok
        << ",\"decode_ms\":" << total.decode_ms
        << ",\"dspark_accepted\":" << total.dspark_accepted
        << ",\"dspark_drafted\":" << total.dspark_drafted
        << ",\"tts_audio_ms\":" << total.tts_audio_ms
        << ",\"tts_compute_ms\":" << total.tts_ms
        << ",\"t2w_audio_ms\":" << total.audio_ms
        << ",\"t2w_compute_ms\":" << total.t2w_ms
        << ",\"vpm_frames\":" << total.vpm_frames
        << ",\"vpm_ms\":" << total.vpm_ms
        << ",\"silent_elided\":" << total.silent_elided
        << ",\"turns\":" << next_id
        << ",\"b1_calls\":" << total.b1_calls << ",\"b1_ms\":" << total.b1_ms;
    const char * names[] = {"step0", "no_rows", "empty_draft", "suspended", "unavailable"};
    for (size_t i = 0; i < total.reasons.size(); ++i) {
        out << ",\"b1_" << names[i] << "_calls\":" << total.reasons[i].calls
            << ",\"b1_" << names[i] << "_ms\":" << total.reasons[i].ms;
    }
    out << ",\"b1_empty_confidence_calls\":" << total.empty_confidence.calls
        << ",\"b1_empty_confidence_ms\":" << total.empty_confidence.ms << '}';
    return out.str();
}

uint64_t OmniDuplexPerf::begin() {
    std::lock_guard<std::mutex> lock(mtx);
    if (!active_id) {
        active_id = ++next_id;
        auto & turn = turns[active_id % capacity];
        if (turn.id) {
            // The audio worker has fallen more than a full ring behind.
            turn.outcome = "error";
            emit(turn);
        }
        turn.id = active_id;
    }
    return active_id;
}

void OmniDuplexPerf::finish(uint64_t id, const char * outcome, bool wait_for_audio) {
    update(id, [&](Turn & turn) {
        if (active_id == id) {
            active_id = 0;
        }
        turn.outcome = outcome;
        if (!wait_for_audio || turn.audio_done) {
            if (turn.audio_error) {
                turn.outcome = "error";
            }
            emit(turn);
        }
    });
}

void OmniDuplexPerf::finish_audio(uint64_t id) {
    update(id, [](Turn & turn) {
        turn.audio_done = true;
        if (turn.outcome) {
            if (turn.audio_error) {
                turn.outcome = "error";
            }
            emit(turn);
        }
    });
}

void OmniDuplexPerf::interrupt() {
    std::lock_guard<std::mutex> lock(mtx);
    active_id = 0;
    for (auto & turn : turns) {
        if (turn.id) {
            turn.outcome = "barge_in";
            emit(turn);
        }
    }
}

// Keep directories, control characters, and unbounded inputs out of logcat.
static std::string omni_perf_filename(const std::string & path) {
    const size_t start = path.find_last_of("/\\") + 1;
    auto name = path.substr(start, 128);
    for (char & c : name) {
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.')) {
            c = '_';
        }
    }
    return name.empty() ? "none" : name;
}

static int omni_perf_prompt_timesteps(const std::string & path) {
    gguf_init_params params{};
    params.no_alloc = true;
    auto * gguf = gguf_init_from_file(path.c_str(), params);
    int nt = 10;
    if (gguf) {
        const int64_t key = gguf_find_key(gguf, "mtmd.prompt_cache.n_timesteps");
        if (key >= 0 && gguf_get_kv_type(gguf, key) == GGUF_TYPE_INT32) {
            const int value = gguf_get_val_i32(gguf, key);
            if (value > 0) {
                nt = value;
            }
        }
        gguf_free(gguf);
    }
    return nt;
}

static const char * omni_perf_backend(const char * name) {
    if (!name) {
        return "none";
    }
    if (std::strncmp(name, "HTP", 3) == 0) {
        return "HTP";
    }
    if (std::strncmp(name, "Vulkan", 6) == 0 || std::strncmp(name, "vulkan", 6) == 0 ||
        std::strcmp(name, "vk") == 0) {
        return "Vulkan";
    }
    if (std::strcmp(name, "CPU") == 0 || std::strcmp(name, "cpu") == 0) {
        return "CPU";
    }
    return "auto";
}
#endif

#ifdef _WIN32
    #include <windows.h>
    #include <direct.h>
    #include <io.h>
    #include <process.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    // Windows compatibility macros
    #define popen  _popen
    #define pclose _pclose
    #define unlink _unlink
    #define stat   _stat
    #define S_IFDIR _S_IFDIR
#else
    #include <sys/mman.h>
    #include <sys/time.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <sys/wait.h>
    #include <unistd.h>
    #include <dirent.h>
#endif

// ============================================================
// Cross-platform helper: recursive directory creation
// Replaces "mkdir -p" shell command for Windows compatibility
// ============================================================
static bool cross_platform_mkdir_p(const std::string& path) {
    if (path.empty()) return false;
    
    std::string normalized = path;
#ifdef _WIN32
    for (char& c : normalized) {
        if (c == '/') c = '\\';
    }
    size_t pos = 0;
    if (normalized.size() >= 2 && normalized[1] == ':') {
        pos = 2;
        if (normalized.size() > 2 && normalized[2] == '\\') pos = 3;
    }
    while (pos < normalized.size() && normalized[pos] == '\\') pos++;
    
    while (pos < normalized.size()) {
        pos = normalized.find('\\', pos);
        if (pos == std::string::npos) pos = normalized.size();
        std::string sub = normalized.substr(0, pos);
        if (!sub.empty()) {
            struct _stat info;
            if (_stat(sub.c_str(), &info) != 0) {
                if (_mkdir(sub.c_str()) != 0 && errno != EEXIST) {
                    return false;
                }
            }
        }
        if (pos < normalized.size()) pos++;
    }
    return true;
#else
    for (char& c : normalized) {
        if (c == '\\') c = '/';
    }
    size_t pos = 0;
    if (!normalized.empty() && normalized[0] == '/') pos = 1;
    while (pos < normalized.size()) {
        pos = normalized.find('/', pos);
        if (pos == std::string::npos) pos = normalized.size();
        std::string sub = normalized.substr(0, pos);
        if (!sub.empty()) {
            struct stat info;
            if (::stat(sub.c_str(), &info) != 0) {
                if (mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST) {
                    return false;
                }
            }
        }
        if (pos < normalized.size()) pos++;
    }
    return true;
#endif
}

// 前向声明：Python Token2Wav 服务函数（定义在文件后面）
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
static bool start_python_t2w_service(struct omni_context * ctx_omni);
static void stop_python_t2w_service(struct omni_context * ctx_omni);
static bool send_python_t2w_command(struct omni_context * ctx_omni, const std::string& cmd_json, std::string& response);
static bool init_python_t2w_model(struct omni_context * ctx_omni, const std::string& device);
static bool set_python_t2w_ref_audio(struct omni_context * ctx_omni, const std::string& ref_audio_path);
static bool process_python_t2w_tokens(struct omni_context * ctx_omni, const std::vector<int32_t>& tokens, bool last_chunk, const std::string& output_path, double& inference_time_ms, double& audio_duration);
static bool reset_python_t2w_cache(struct omni_context * ctx_omni);
#else
static bool start_python_t2w_service(struct omni_context * ctx_omni);
static void stop_python_t2w_service(struct omni_context * ctx_omni);
#endif

static bool read_wav_pcm16_data(const std::string & wav_path, std::vector<int16_t> & pcm) {
    return voxcpm2::parse_wav_pcm16_file(wav_path, pcm);
}


//
// Forward declarations
//
void print_with_timestamp(const char* format, ...);

// ==================== 特殊 Token 分类 ====================
// 
// 双工模式下，模型生成的特殊 token 分为以下几类：
// 
// 1. 状态切换 Token:
//    - <|speak|>: 模型决定开始说话
//    - <|listen|>: 模型决定开始听（双工）
// 
// 2. Chunk 终止 Token:
//    - <|chunk_eos|>: 语义 chunk 结束，仍在同一轮内
//    - <|chunk_tts_eos|>: TTS chunk 结束，触发 TTS 处理
// 
// 3. 轮次/序列终止 Token:
//    - <|turn_eos|>: 当前轮次结束，可切换回 listen
//    - <|tts_eos|>: 旧版 TTS 结束（单工模式）
//    - </s>: 序列完全结束
//
// Python 参考 (MiniCPMODuplex):
//   CHUNK_EOS_TOKEN_ID = 128261
//   CHUNK_TTS_EOS_TOKEN_ID = 128268
//   TURN_EOS_TOKEN_ID = 128260
//   LISTEN_TOKEN_ID = 128267
//   SPEAK_TOKEN_ID = 128266

enum class OmniTokenType {
    NORMAL,           // 普通 token (文本、audio code 等)
    SPEAK,            // <|speak|> - 开始说话
    LISTEN,           // <|listen|> - 开始听 (双工)
    CHUNK_EOS,        // <|chunk_eos|> - 语义 chunk 结束
    CHUNK_TTS_EOS,    // <|chunk_tts_eos|> - TTS chunk 结束
    TURN_EOS,         // <|turn_eos|> - 轮次结束
    TTS_EOS,          // <|tts_eos|> - 旧版 TTS 结束 (单工)
    EOS               // </s> - 序列结束
};

// 获取 token 类型
static OmniTokenType get_token_type(struct omni_context * ctx, llama_token token) {
    if (token == ctx->special_token_speak) {
        return OmniTokenType::SPEAK;
    } else if (token == ctx->special_token_listen) {
        return OmniTokenType::LISTEN;
    } else if (token == ctx->special_token_chunk_eos) {
        return OmniTokenType::CHUNK_EOS;
    } else if (token == ctx->special_token_chunk_tts_eos) {
        return OmniTokenType::CHUNK_TTS_EOS;
    } else if (token == ctx->special_token_turn_eos) {
        return OmniTokenType::TURN_EOS;
    } else if (token == ctx->special_token_tts_eos) {
        return OmniTokenType::TTS_EOS;
    } else if (token == ctx->special_token_eos) {
        return OmniTokenType::EOS;
    }
    return OmniTokenType::NORMAL;
}

// 检查是否是会话/轮次结束 token
bool omni_is_end_token(struct omni_context * ctx, llama_token token) {
    OmniTokenType type = get_token_type(ctx, token);
    
    if (ctx->duplex_mode) {
        // 双工模式:
        // - chunk_eos/chunk_tts_eos: 结束当前 stream_decode 调用，Python server 管理多轮
        // - listen: 结束当前发言段
        // - turn_eos/tts_eos/eos: 在 stream_decode 内层循环中单独处理（设 llm_finish + is_end_of_turn）
        return 
            (ctx->duplex_slot_protocol && type == OmniTokenType::TURN_EOS) ||
            type == OmniTokenType::LISTEN ||      // 双工模式下 <|listen|> 结束当前发言
            type == OmniTokenType::CHUNK_EOS ||   // <|chunk_eos|> 结束当前 chunk
            type == OmniTokenType::CHUNK_TTS_EOS; // <|chunk_tts_eos|> 结束当前 TTS chunk
    } else {
        const auto * vocab = ctx->model ? llama_model_get_vocab(ctx->model) : nullptr;
        // The vocabulary includes <|im_end|> and other EOG tokens distinct from EOS.
        return token >= 0 && (type == OmniTokenType::TTS_EOS || type == OmniTokenType::EOS ||
                              (vocab && llama_vocab_is_eog(vocab, token)));
    }
}

// 检查是否是 chunk 结束 token (但不是会话结束)
static bool is_chunk_end_token(struct omni_context * ctx, llama_token token) {
    OmniTokenType type = get_token_type(ctx, token);
    return type == OmniTokenType::CHUNK_EOS || 
           type == OmniTokenType::CHUNK_TTS_EOS;
}

// 获取 token 类型名称（用于日志）
static const char * get_token_type_name(OmniTokenType type) {
    switch (type) {
        case OmniTokenType::NORMAL:        return "NORMAL";
        case OmniTokenType::SPEAK:         return "SPEAK";
        case OmniTokenType::LISTEN:        return "LISTEN";
        case OmniTokenType::CHUNK_EOS:     return "CHUNK_EOS";
        case OmniTokenType::CHUNK_TTS_EOS: return "CHUNK_TTS_EOS";
        case OmniTokenType::TURN_EOS:      return "TURN_EOS";
        case OmniTokenType::TTS_EOS:       return "TTS_EOS";
        case OmniTokenType::EOS:           return "EOS";
        default:                           return "UNKNOWN";
    }
}

//
// omni structure
//
struct unit_buffer {
    std::vector<float> buffer;
    std::string text;
    bool completed = false;
    int unit_n_past = 0;
    float duration;
};

struct omni_output {
    std::vector<unit_buffer *> output;
    int idx;
};

// 前向声明
struct OmniPrefillFailure {
    const char * stage = "pre_dequeue";
    const char * reason = nullptr;
    int decode_rc = 0;
    int submitted_rows = 0;
    int64_t requested_rows = 0;

    static bool fail(OmniPrefillFailure * failure, const char * reason, int rows = 0, int rc = 0) {
        if (failure) {
            failure->reason = reason;
            failure->submitted_rows = rows;
            failure->decode_rc = rc;
        }
        return false;
    }
};

static bool kv_cache_slide_window(struct omni_context* ctx_omni, common_params* params, int chunk_size,
                                  OmniPrefillFailure * failure = nullptr,
                                  std::unique_lock<std::mutex> * llama_lock = nullptr,
                                  std::optional<uint64_t> expected_generation = std::nullopt);
static bool omni_requires_snapshot_rollover(const struct omni_context * ctx_omni);
static void omni_save_system_state_snapshot(struct omni_context * ctx_omni);
static bool omni_restore_system_state_snapshot(struct omni_context * ctx_omni, bool reset_tts_and_t2w,
                                               OmniPrefillFailure * failure = nullptr,
                                               std::unique_lock<std::mutex> * llama_lock = nullptr,
                                               std::optional<uint64_t> expected_generation = std::nullopt);
static void omni_speculative_reset(struct omni_context * ctx_omni);
static void omni_speculative_shift_kv(struct omni_context * ctx_omni, llama_pos rm_p0, llama_pos rm_p1, llama_pos shift_p1, llama_pos delta);
static void omni_speculative_process_tokens(struct omni_context * ctx_omni, const llama_token * tokens, const llama_pos * pos_1d, int32_t n_tokens, bool last_only_logits = true);
static void omni_speculative_process_embd_slice(struct omni_context * ctx_omni, const float * embd_slice, const llama_pos * pos_slice, int32_t n_tokens);

std::string omni_format_duplex_event_text(
        const struct omni_context * ctx_omni,
        const std::string & raw_user_text) {
    if (raw_user_text.empty()) {
        return std::string();
    }
    std::string event_text = raw_user_text;
    if (ctx_omni != nullptr && ctx_omni->duplex_slot_protocol && ctx_omni->slot_token_input_event_start >= 0) {
        const size_t f = event_text.find_first_not_of(" \t\r\n");
        const size_t l = event_text.find_last_not_of(" \t\r\n");
        if (f != std::string::npos) {
            event_text = event_text.substr(f, l - f + 1);
            if (event_text.compare(0, 18, "<input_event_slot>") != 0) {
                event_text = "<input_event_slot><standalone_event>" + event_text +
                             "</standalone_event></input_event_slot>";
            }
        } else {
            event_text.clear();
        }
    }
    return event_text;
}

void omni_apply_duplex_step_logit_masks(
        const struct omni_context * ctx_omni,
        float * logits,
        int decode_step_idx) {
    if (ctx_omni == nullptr || logits == nullptr || !ctx_omni->duplex_mode) {
        return;
    }

    // 0. MiniCPM-o 5.5 Duplex Slot Protocol: mask all slot boundary tokens at every decode step
    if (ctx_omni->duplex_slot_protocol) {
        const llama_token slot_tokens[] = {
            ctx_omni->slot_token_user_video_start,
            ctx_omni->slot_token_user_video_end,
            ctx_omni->slot_token_user_audio_start,
            ctx_omni->slot_token_user_audio_end,
            ctx_omni->slot_token_input_event_start,
            ctx_omni->slot_token_input_event_end,
            ctx_omni->slot_token_standalone_event_start,
            ctx_omni->slot_token_standalone_event_end,
            ctx_omni->slot_token_ai_spoken_start,
            ctx_omni->slot_token_ai_spoken_end,
            ctx_omni->slot_token_ai_fc_start,
            ctx_omni->slot_token_ai_fc_end,
        };
        for (llama_token st : slot_tokens) {
            if (st >= 0) {
                logits[st] = -INFINITY;
            }
        }
    }

    // 1. Binary Listen/Speak mode (MiniCPM-o 5.5) vs legacy listen_prob_scale bias
    if (ctx_omni->ls_binary_mode &&
        ctx_omni->special_token_listen >= 0 &&
        ctx_omni->special_token_speak >= 0) {
        if (decode_step_idx > 0) {
            logits[ctx_omni->special_token_listen] = -INFINITY;
            logits[ctx_omni->special_token_speak]  = -INFINITY;
        }
    } else {
        if (ctx_omni->special_token_listen >= 0) {
            const float listen_bias = (ctx_omni->listen_prob_scale - 1.0f) * 2.0f;
            logits[ctx_omni->special_token_listen] += listen_bias;
        }
    }

    // 2. Forbid <|tts_pad|> in duplex mode
    if (ctx_omni->special_token_tts_pad >= 0) {
        logits[ctx_omni->special_token_tts_pad] = -INFINITY;
    }

    // 3. Length penalty on <|turn_eos|> in duplex mode
    if (ctx_omni->length_penalty != 1.0f && ctx_omni->special_token_turn_eos >= 0) {
        const float eos_logit = logits[ctx_omni->special_token_turn_eos];
        if (eos_logit > 0.0f) {
            logits[ctx_omni->special_token_turn_eos] = eos_logit / ctx_omni->length_penalty;
        } else {
            logits[ctx_omni->special_token_turn_eos] = eos_logit * ctx_omni->length_penalty;
        }
    }
}

static void omni_sync_htp_contexts(struct omni_context * ctx_omni) {
    if (!ctx_omni) {
        return;
    }
    if (ctx_omni->ctx_llama != nullptr) {
        llama_synchronize(ctx_omni->ctx_llama);
    }
    if (ctx_omni->ctx_dft != nullptr) {
        llama_synchronize(ctx_omni->ctx_dft);
    }
}

static void omni_sync_htp_backends_mid_graph(struct omni_context * ctx_omni) {
    if (!ctx_omni) {
        return;
    }
    if (ctx_omni->ctx_llama != nullptr) {
        llama_moe_sync_htp_backends(ctx_omni->ctx_llama);
    }
    if (ctx_omni->ctx_dft != nullptr) {
        llama_moe_sync_htp_backends(ctx_omni->ctx_dft);
    }
}

static std::mutex & omni_llama_ctx_registry_mtx() {
    static std::mutex mtx;
    return mtx;
}

static std::unordered_map<const llama_context *, omni_context *> & omni_llama_ctx_registry() {
    static std::unordered_map<const llama_context *, omni_context *> reg;
    return reg;
}

static void omni_register_llama_context(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->ctx_llama) {
        return;
    }
    std::lock_guard<std::mutex> lk(omni_llama_ctx_registry_mtx());
    omni_llama_ctx_registry()[ctx_omni->ctx_llama] = ctx_omni;
}

static void omni_unregister_llama_context(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->ctx_llama) {
        return;
    }
    std::lock_guard<std::mutex> lk(omni_llama_ctx_registry_mtx());
    auto & reg = omni_llama_ctx_registry();
    auto it = reg.find(ctx_omni->ctx_llama);
    if (it != reg.end() && it->second == ctx_omni) {
        reg.erase(it);
    }
}

static struct omni_context * omni_find_context_for_llama(const llama_context * ctx_llama) {
    if (!ctx_llama) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(omni_llama_ctx_registry_mtx());
    auto & reg = omni_llama_ctx_registry();
    auto it = reg.find(ctx_llama);
    return it != reg.end() ? it->second : nullptr;
}

static OmniHtpLlmGuard omni_make_htp_llm_guard(
        struct omni_context * ctx_omni,
        bool enable_bubble_yield = true) {
    const bool enabled = ctx_omni != nullptr && ctx_omni->htp_bubble_yield_enabled;
    return OmniHtpLlmGuard(
        ctx_omni ? &ctx_omni->htp_arbiter : nullptr,
        enabled,
        enable_bubble_yield,
        [ctx_omni]() { omni_sync_htp_contexts(ctx_omni); },
        [ctx_omni]() { omni_sync_htp_backends_mid_graph(ctx_omni); });
}

static void omni_attach_vision_htp_arbiter(struct omni_context * ctx_omni, struct vision_ctx * vctx) {
    if (!ctx_omni || !vctx) {
        return;
    }
    const char * bname = vision_backend_name(vctx);
    const bool is_htp = (bname != nullptr && std::strncmp(bname, "HTP", 3) == 0);
    if (!is_htp || !ctx_omni->htp_bubble_yield_enabled || ctx_omni->ctx_llama == nullptr) {
        vision_set_htp_yield_hooks(vctx, nullptr);
        return;
    }
    vision_htp_yield_hooks hooks{};
    hooks.user_data    = &ctx_omni->htp_arbiter;
    hooks.acquire      = [](void * ud) { static_cast<OmniHtpArbiter *>(ud)->acquire_vision(); };
    hooks.should_yield = [](void * ud) -> bool { return static_cast<OmniHtpArbiter *>(ud)->should_yield_vision(); };
    hooks.yield        = [](void * ud) { static_cast<OmniHtpArbiter *>(ud)->yield_vision(); };
    hooks.release      = [](void * ud) { static_cast<OmniHtpArbiter *>(ud)->release_vision(); };
    hooks.max_stages   = 0;
    vision_set_htp_yield_hooks(vctx, &hooks);
    print_with_timestamp("Vision: attached fine-grained HTP arbiter on %s (bubble_yield=1)\n", bname);
}

static void omni_log_htp_arbiter_stats(const struct omni_context * ctx_omni, const char * tag) {
    if (!ctx_omni) {
        return;
    }
    const auto s = ctx_omni->htp_arbiter.stats();
    vision_lock_wait_stats vw{};
    if (const vision_ctx * vctx = ctx_omni->ctx_vision.load(std::memory_order_acquire)) {
        vision_get_lock_wait_stats(vctx, &vw);
    }
    if (s.vit_acquires > 0 || s.llm_bubble_yields > 0 || vw.acquires > 0) {
        const uint64_t vit_acq = s.vit_acquires > 0 ? s.vit_acquires : vw.acquires;
        const double vit_wait_avg_ms = s.vit_acquires > 0
            ? ((double) s.vit_wait_ns_sum / 1e6 / (double) s.vit_acquires)
            : (vw.acquires > 0 ? ((double) vw.wait_ns_sum / 1e6 / (double) vw.acquires) : 0.0);
        const double vit_wait_max_ms = s.vit_acquires > 0
            ? ((double) s.vit_wait_ns_max / 1e6)
            : ((double) vw.wait_ns_max / 1e6);
        const double llm_wait_avg_ms = s.llm_acquires > 0
            ? ((double) s.llm_wait_ns_sum / 1e6 / (double) s.llm_acquires)
            : 0.0;
        const double llm_reacq_avg_ms = s.llm_bubble_yields > 0
            ? ((double) s.llm_bubble_reacquire_ns_sum / 1e6 / (double) s.llm_bubble_yields)
            : 0.0;
        print_with_timestamp(
            "[prof] htp_arbiter(%s): bubble_yield=%d vit_acq=%llu vit_wait_avg=%.2fms vit_wait_max=%.2fms "
            "llm_acq=%llu llm_wait_avg=%.2fms llm_wait_max=%.2fms "
            "llm_bubble_yields=%llu llm_reacq_avg=%.2fms llm_reacq_max=%.2fms "
            "vit_stage_yields=%llu vit_stage_wait_sum=%.2fms\n",
            tag ? tag : "end",
            ctx_omni->htp_bubble_yield_enabled ? 1 : 0,
            (unsigned long long) vit_acq,
            vit_wait_avg_ms,
            vit_wait_max_ms,
            (unsigned long long) s.llm_acquires,
            llm_wait_avg_ms,
            (double) s.llm_wait_ns_max / 1e6,
            (unsigned long long) s.llm_bubble_yields,
            llm_reacq_avg_ms,
            (double) s.llm_bubble_reacquire_ns_max / 1e6,
            (unsigned long long) s.vit_stage_yields,
            (double) s.vit_stage_wait_ns_sum / 1e6);
    }
}

static void omni_speculative_reset(struct omni_context * ctx_omni) {
    if (!ctx_omni) {
        return;
    }
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
    ctx_omni->spec_suspended = false;
    ctx_omni->spec_prompt_tokens.clear();
    if (ctx_omni->ctx_dft != nullptr) {
        llama_memory_t dft_mem = llama_get_memory(ctx_omni->ctx_dft);
        if (dft_mem) {
            llama_memory_clear(dft_mem, /*data=*/true);
        }
    }
    if (ctx_omni->ctx_spec != nullptr) {
        common_speculative_begin(ctx_omni->ctx_spec, 0, ctx_omni->spec_prompt_tokens);
    }
}

static void omni_suspend_draft(struct omni_context * ctx_omni) {
    if (!ctx_omni || ctx_omni->ctx_spec == nullptr) {
        return;
    }
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
    common_speculative_get_draft_params(ctx_omni->ctx_spec, 0) = {};
    common_speculative_begin(ctx_omni->ctx_spec, 0, {});
    omni_speculative_reset(ctx_omni);
    ctx_omni->spec_suspended = true;
    LOG_WRN("omni: draft state lost synchronization; using target-only decode\n");
}

static void omni_speculative_shift_kv(
        struct omni_context * ctx_omni,
        llama_pos rm_p0,
        llama_pos rm_p1,
        llama_pos shift_p1,
        llama_pos delta) {
    if (!ctx_omni || ctx_omni->ctx_spec == nullptr || ctx_omni->spec_suspended) {
        return;
    }
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
    if (!common_speculative_finish(ctx_omni->ctx_spec, 0)) {
        omni_suspend_draft(ctx_omni);
        return;
    }
    if (ctx_omni->ctx_dft != nullptr) {
        llama_memory_t dft_mem = llama_get_memory(ctx_omni->ctx_dft);
        if (!dft_mem || !llama_memory_seq_rm(dft_mem, 0, rm_p0, rm_p1)) {
            omni_suspend_draft(ctx_omni);
            return;
        }
        if (delta != 0 && shift_p1 > rm_p1) {
            llama_memory_seq_add(dft_mem, 0, rm_p1, shift_p1, delta);
        }
    }
    if (delta == 0 && rm_p1 < 0 && rm_p0 >= 0 &&
        (size_t) rm_p0 < ctx_omni->spec_prompt_tokens.size()) {
        ctx_omni->spec_prompt_tokens.resize((size_t) rm_p0);
    } else if (delta < 0 && rm_p1 > rm_p0) {
        const size_t n_drop = (size_t) (rm_p1 - rm_p0);
        if ((size_t) rm_p0 + n_drop <= ctx_omni->spec_prompt_tokens.size()) {
            ctx_omni->spec_prompt_tokens.erase(
                ctx_omni->spec_prompt_tokens.begin() + rm_p0,
                ctx_omni->spec_prompt_tokens.begin() + rm_p0 + (ptrdiff_t) n_drop);
        } else {
            ctx_omni->spec_prompt_tokens.clear();
        }
    }
    common_speculative_begin(ctx_omni->ctx_spec, 0, ctx_omni->spec_prompt_tokens);
}

static void omni_speculative_process_tokens(
        struct omni_context * ctx_omni,
        const llama_token * tokens,
        const llama_pos * pos_1d,
        int32_t n_tokens,
        bool last_only_logits) {
    if (!ctx_omni || ctx_omni->ctx_spec == nullptr || ctx_omni->spec_suspended || tokens == nullptr || pos_1d == nullptr || n_tokens <= 0) {
        return;
    }
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);

    llama_seq_id seq_zero = 0;
    std::vector<int32_t> n_seq_id((size_t) n_tokens, 1);
    std::vector<llama_seq_id *> seq_id((size_t) n_tokens, &seq_zero);
    std::vector<int8_t> logits((size_t) n_tokens, last_only_logits ? 0 : 1);
    if (last_only_logits) {
        logits[(size_t) n_tokens - 1] = 1;
    }

    llama_batch spec_batch = {
        /* .n_tokens = */ n_tokens,
        /* .token    = */ const_cast<llama_token *>(tokens),
        /* .embd     = */ nullptr,
        /* .pos      = */ const_cast<llama_pos *>(pos_1d),
        /* .n_seq_id = */ n_seq_id.data(),
        /* .seq_id   = */ seq_id.data(),
        /* .logits   = */ logits.data(),
    };
    if (!common_speculative_process(ctx_omni->ctx_spec, spec_batch)) {
        omni_suspend_draft(ctx_omni);
        return;
    }
    ctx_omni->spec_prompt_tokens.insert(ctx_omni->spec_prompt_tokens.end(), tokens, tokens + n_tokens);
}

bool omni_commit_verified_prefix(
        omni_context & ctx,
        const llama_batch & verified,
        int32_t n_committed,
        OmniCanvasPosState start) {
    auto htp_guard = omni_make_htp_llm_guard(&ctx, /*enable_bubble_yield=*/false);
    const llama_pos end = start.pos + n_committed;
    if (n_committed < verified.n_tokens) {
        auto * memory = llama_get_memory(ctx.ctx_llama);
        if (!memory || !llama_memory_seq_rm(memory, 0, end, -1)) {
            LOG_ERR("Duplex decode: failed to trim unaccepted target KV rows\n");
            return false;
        }
        llama_moe_spec_feedback(ctx.ctx_llama, n_committed - 1);
    }

    omni_speculative_process_tokens(&ctx, verified.token, verified.pos, n_committed, false);
    if (!ctx.spec_suspended && ctx.ctx_dft) {
        auto * memory = llama_get_memory(ctx.ctx_dft);
        if (!memory || !llama_memory_seq_rm(memory, 0, end, -1)) {
            LOG_ERR("Duplex decode: failed to trim unaccepted draft KV rows\n");
            return false;
        }
    }

    ctx.n_past += n_committed;
    ctx.canvas_pos = {end, start.text_pos + n_committed};
    return true;
}

static void omni_speculative_process_embd_slice(
        struct omni_context * ctx_omni,
        const float * embd_slice,
        const llama_pos * pos_slice,
        int32_t n_tokens) {
    if (!ctx_omni || ctx_omni->ctx_spec == nullptr || ctx_omni->spec_suspended || ctx_omni->ctx_dft == nullptr ||
        pos_slice == nullptr || n_tokens <= 0) {
        return;
    }
    const struct llama_model * model_dft = llama_get_model(ctx_omni->ctx_dft);
    if (model_dft == nullptr) {
        return;
    }
    // Only feature-based drafts (DFlash / DSpark / DSpine, which have target_layer_ids_n > 0)
    // inject target layer features without consuming token IDs.
    if (llama_model_target_layer_ids_n(model_dft) == 0 && !llama_model_is_dspine(model_dft)) {
        return;
    }
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    const bool dft_is_mrope = (omni_model_n_pos_per_embd(model_dft) > 1);
    if (!dft_is_mrope) {
        for (int32_t i = 1; i < n_tokens; ++i) {
            if (pos_slice[i] != pos_slice[i - 1] + 1) {
                return;
            }
        }
    }

    std::vector<llama_token> dummy_tokens((size_t) n_tokens, 0);
    llama_seq_id seq_zero = 0;
    std::vector<int32_t> n_seq_id((size_t) n_tokens, 1);
    std::vector<llama_seq_id *> seq_id((size_t) n_tokens, &seq_zero);
    std::vector<int8_t> logits((size_t) n_tokens, 0);
    logits[(size_t) n_tokens - 1] = 1;

    // When LLAMA_DSPARK_MEDIA_FEATURES=1 is active (set by Android JNI), pass the true
    // embedding batch so common_speculative_impl_draft_dflash preserves all 4 planar M-RoPE
    // position rows; otherwise fall back to a synthetic token header so standalone CLI
    // invocations without LLAMA_DSPARK_MEDIA_FEATURES still populate ctx_dft KV during prefill.
    const bool use_media_embd_batch =
        embd_slice != nullptr && common_runtime_config::from_env().dspark_media_features;

    llama_batch spec_batch = {
        /* .n_tokens = */ n_tokens,
        /* .token    = */ use_media_embd_batch ? nullptr : dummy_tokens.data(),
        /* .embd     = */ use_media_embd_batch ? const_cast<float *>(embd_slice) : nullptr,
        /* .pos      = */ const_cast<llama_pos *>(pos_slice),
        /* .n_seq_id = */ n_seq_id.data(),
        /* .seq_id   = */ seq_id.data(),
        /* .logits   = */ logits.data(),
    };
    if (!common_speculative_process(ctx_omni->ctx_spec, spec_batch)) {
        omni_suspend_draft(ctx_omni);
        return;
    }
    ctx_omni->spec_prompt_tokens.insert(
        ctx_omni->spec_prompt_tokens.end(), dummy_tokens.begin(), dummy_tokens.end());
}

//
// MiniCPM-o 5.5 helpers: Canvas M-RoPE, Binary Listen/Speak, Hybrid/M-RoPE snapshot safety
//
int omni_model_n_pos_per_embd(const struct llama_model * model) {
    if (!model) {
        return 1;
    }
    const enum llama_rope_type rt = llama_model_rope_type(model);
    return (rt == LLAMA_ROPE_TYPE_MROPE || rt == LLAMA_ROPE_TYPE_IMROPE) ? 4 : 1;
}

static int32_t omni_canvas_round_linspace(int32_t coord, int32_t grid, int32_t canvas) {
    if (grid <= 1 || canvas <= 1) {
        return 0;
    }
    const double v = (double) coord * (double) (canvas - 1) / (double) (grid - 1);
    const double fl = std::floor(v);
    const double diff = v - fl;
    int32_t r;
    if (diff > 0.5) {
        r = (int32_t) fl + 1;
    } else if (diff < 0.5) {
        r = (int32_t) fl;
    } else {
        // Python round() breaks ties to even
        r = (((int32_t) fl) % 2 == 0) ? (int32_t) fl : (int32_t) fl + 1;
    }
    return std::min(r, canvas - 1);
}

void omni_fill_mrope_pos_1d(
        std::vector<llama_pos> & pos_out,
        int n_tokens,
        int n_pos_per_embd,
        OmniCanvasPosState & state) {
    if (n_tokens <= 0) {
        pos_out.clear();
        return;
    }
    if (n_pos_per_embd == 4) {
        pos_out.resize((size_t) n_tokens * 4);
        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos p = state.pos + i;
            pos_out[0 * n_tokens + i] = p; // KV cell.pos (monotonic) / T
            pos_out[1 * n_tokens + i] = p; // H (y)
            pos_out[2 * n_tokens + i] = p; // W (x)
            pos_out[3 * n_tokens + i] = p; // Temporal RoPE T under section_order="zyxt"
        }
    } else {
        pos_out.resize((size_t) n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            pos_out[i] = state.pos + i;
        }
    }
    state.pos      += n_tokens;
    state.text_pos += n_tokens;
}

int omni_fill_mrope_pos_image_group(
        std::vector<llama_pos> & pos_out,
        const OmniCanvasImageGroupSpec & spec,
        int n_pos_per_embd,
        OmniCanvasPosState & state) {
    if (spec.llm_th <= 0 || spec.llm_tw <= 0) {
        pos_out.clear();
        return 0;
    }

    const bool has_slices = (spec.slice_rows > 0 && spec.slice_cols > 0 &&
                             spec.slice_gh > 0 && spec.slice_gw > 0);
    const int n_thumb = spec.llm_th * spec.llm_tw;
    const int n_slices = has_slices ? (spec.slice_rows * spec.slice_cols) : 0;
    const int n_slice_toks = has_slices ? (spec.slice_gh * spec.slice_gw) : 0;

    int total_tokens = n_thumb;
    if (spec.has_image_tags) {
        total_tokens += 2; // <image> + </image>
    }
    if (has_slices) {
        total_tokens += n_slices * (n_slice_toks + (spec.has_slice_tags ? 2 : 0));
        if (spec.has_trailing_newline) {
            total_tokens += 1;
        }
    }

    if (n_pos_per_embd != 4) {
        omni_fill_mrope_pos_1d(pos_out, total_tokens, 1, state);
        return total_tokens;
    }

    const int32_t canvas_H = has_slices ? (spec.slice_rows * spec.slice_gh) : spec.llm_th;
    const int32_t canvas_W = has_slices ? (spec.slice_cols * spec.slice_gw) : spec.llm_tw;
    const int32_t base     = state.pos;
    const int32_t halo_lo  = std::max(base - 1, 0);

    pos_out.resize((size_t) total_tokens * 4);
    int idx = 0;
    auto push_pos = [&](int32_t t, int32_t h, int32_t w) {
        pos_out[0 * total_tokens + idx] = t;
        pos_out[1 * total_tokens + idx] = h;
        pos_out[2 * total_tokens + idx] = w;
        pos_out[3 * total_tokens + idx] = t; // Temporal RoPE T under section_order="zyxt"
        state.text_pos += 1;
        idx += 1;
    };

    // 1. <image> opening halo
    if (spec.has_image_tags) {
        push_pos(base, halo_lo, halo_lo);
    }

    // 2. Thumbnail (overview) grid: stretched over canvas via banker's round(linspace) if sliced, else arange
    for (int r = 0; r < spec.llm_th; ++r) {
        const int32_t h_off = has_slices ? omni_canvas_round_linspace(r, spec.llm_th, canvas_H) : r;
        for (int c = 0; c < spec.llm_tw; ++c) {
            const int32_t w_off = has_slices ? omni_canvas_round_linspace(c, spec.llm_tw, canvas_W) : c;
            push_pos(base, base + h_off, base + w_off);
        }
    }

    // 3. </image> closing halo
    if (spec.has_image_tags) {
        push_pos(base, base + canvas_H, base + canvas_W);
    }

    // 4. Optional row-major slices
    if (has_slices) {
        for (int sr = 0; sr < spec.slice_rows; ++sr) {
            const int32_t row_base = base + sr * spec.slice_gh;
            for (int sc = 0; sc < spec.slice_cols; ++sc) {
                const int32_t col_base = base + sc * spec.slice_gw;
                if (spec.has_slice_tags) {
                    push_pos(base, row_base, col_base);
                }
                for (int r = 0; r < spec.slice_gh; ++r) {
                    for (int c = 0; c < spec.slice_gw; ++c) {
                        push_pos(base, row_base + r, col_base + c);
                    }
                }
                if (spec.has_slice_tags) {
                    push_pos(base, row_base + spec.slice_gh - 1, col_base + spec.slice_gw - 1);
                }
            }
        }
        if (spec.has_trailing_newline) {
            push_pos(base, base + canvas_H, base + canvas_W);
        }
    }

    state.pos = base + std::max(canvas_H, canvas_W) + 1;
    return total_tokens;
}

bool omni_binary_listen_speak_decide(
        float logit_listen,
        float logit_speak,
        float threshold,
        bool mid_turn_locked,
        bool interrupted) {
    if (mid_turn_locked && !interrupted) {
        return true;
    }
    const float diff = logit_listen - logit_speak;
    float p_speak = 0.0f;
    if (diff > 80.0f) {
        p_speak = 0.0f;
    } else if (diff < -80.0f) {
        p_speak = 1.0f;
    } else {
        p_speak = 1.0f / (1.0f + std::exp(diff));
    }
    return p_speak > threshold;
}

static bool omni_requires_snapshot_rollover(const struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->ctx_llama) {
        return false;
    }
    const struct llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    if (!model) {
        return false;
    }
    if (omni_model_n_pos_per_embd(model) > 1 ||
        llama_model_is_hybrid(model) ||
        llama_model_is_recurrent(model)) {
        return true;
    }
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (mem && !llama_memory_can_shift(mem)) {
        return true;
    }
    return false;
}

static void omni_discard_system_state_snapshot(omni_context * ctx_omni) {
    ctx_omni->duplex_prefix_key.reset();
    ctx_omni->duplex_audio_prefix.reset();
    std::vector<uint8_t>().swap(ctx_omni->system_state_snapshot);
    std::vector<uint8_t>().swap(ctx_omni->system_dft_state_snapshot);
    std::vector<llama_token>().swap(ctx_omni->system_snapshot_spec_tokens);
    ctx_omni->system_snapshot_n_past = 0;
    ctx_omni->system_snapshot_canvas_pos = {};
}

static void omni_park_duplex_prefix(omni_context * ctx_omni) {
    ctx_omni->parked_duplex_prefix = omni_context::ParkedDuplexPrefix{
        std::move(*ctx_omni->duplex_prefix_key), std::move(ctx_omni->duplex_audio_prefix),
        std::move(ctx_omni->system_state_snapshot), std::move(ctx_omni->system_dft_state_snapshot),
        std::move(ctx_omni->system_snapshot_spec_tokens), ctx_omni->system_snapshot_n_past,
        ctx_omni->system_snapshot_canvas_pos};
    omni_discard_system_state_snapshot(ctx_omni);
}

static void omni_unpark_duplex_prefix(omni_context * ctx_omni) {
    auto & parked = *ctx_omni->parked_duplex_prefix;
    ctx_omni->duplex_prefix_key = std::move(parked.key);
    ctx_omni->duplex_audio_prefix = std::move(parked.audio);
    ctx_omni->system_state_snapshot = std::move(parked.llm);
    ctx_omni->system_dft_state_snapshot = std::move(parked.draft);
    ctx_omni->system_snapshot_spec_tokens = std::move(parked.spec_tokens);
    ctx_omni->system_snapshot_n_past = parked.n_past;
    ctx_omni->system_snapshot_canvas_pos = parked.canvas_pos;
    ctx_omni->parked_duplex_prefix.reset();
}

static void omni_save_system_state_snapshot(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->ctx_llama) {
        return;
    }
    ctx_omni->system_snapshot_n_past = ctx_omni->n_past;
    ctx_omni->system_snapshot_canvas_pos = ctx_omni->canvas_pos;
    if (!omni_requires_snapshot_rollover(ctx_omni)) {
        ctx_omni->system_state_snapshot.clear();
        ctx_omni->system_dft_state_snapshot.clear();
        ctx_omni->system_snapshot_spec_tokens.clear();
        return;
    }
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
    const size_t snap_size = llama_state_seq_get_size(ctx_omni->ctx_llama, 0);
    if (snap_size == 0) {
        ctx_omni->system_state_snapshot.clear();
        ctx_omni->system_dft_state_snapshot.clear();
        ctx_omni->system_snapshot_spec_tokens.clear();
        return;
    }
    ctx_omni->system_state_snapshot.resize(snap_size);
    const size_t written = llama_state_seq_get_data(
        ctx_omni->ctx_llama,
        ctx_omni->system_state_snapshot.data(),
        ctx_omni->system_state_snapshot.size(),
        0);
    if (written != snap_size) {
        ctx_omni->system_state_snapshot.clear();
        ctx_omni->system_dft_state_snapshot.clear();
        ctx_omni->system_snapshot_spec_tokens.clear();
        LOG_WRN("omni: failed to capture system_state_snapshot (size=%zu)\n", snap_size);
        return;
    }
    ctx_omni->system_state_snapshot.resize(written);
    ctx_omni->system_dft_state_snapshot.clear();
    if (ctx_omni->ctx_spec != nullptr && !ctx_omni->spec_suspended &&
        !common_speculative_finish(ctx_omni->ctx_spec, 0)) {
        omni_suspend_draft(ctx_omni);
    }
    ctx_omni->system_snapshot_spec_tokens = ctx_omni->spec_prompt_tokens;
    if (ctx_omni->ctx_dft != nullptr && !ctx_omni->spec_suspended) {
        const size_t dft_snap_size = llama_state_seq_get_size(ctx_omni->ctx_dft, 0);
        if (dft_snap_size > 0) {
            ctx_omni->system_dft_state_snapshot.resize(dft_snap_size);
            const size_t dft_written = llama_state_seq_get_data(
                ctx_omni->ctx_dft,
                ctx_omni->system_dft_state_snapshot.data(),
                ctx_omni->system_dft_state_snapshot.size(),
                0);
            if (dft_written == dft_snap_size) {
                ctx_omni->system_dft_state_snapshot.resize(dft_written);
            } else {
                ctx_omni->system_dft_state_snapshot.clear();
            }
        }
    }
    if (ctx_omni->ctx_spec != nullptr) {
        common_speculative_begin(ctx_omni->ctx_spec, 0, ctx_omni->spec_prompt_tokens);
    }
    print_with_timestamp("omni: captured system_state_snapshot (%zu bytes, n_past=%d, canvas_pos=%d/%d)\n",
                         written, ctx_omni->system_snapshot_n_past,
                         ctx_omni->system_snapshot_canvas_pos.pos,
                         ctx_omni->system_snapshot_canvas_pos.text_pos);
}

static void omni_reset_tts_state(omni_context * ctx_omni) {
    if (ctx_omni->ctx_tts_llama) {
        if (llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama)) {
            llama_memory_clear(mem, true);
        }
    }
    ctx_omni->tts_n_past_accumulated = 0;
    ctx_omni->clear_tts_history();
    ctx_omni->tts_condition_saved = false;
    ctx_omni->tts_token_buffer.clear();
}

using LLMSpeechQueue = OmniStageQueue<LLMOut>;
using T2WSpeechQueue = OmniStageQueue<T2WOut>;

static bool omni_audio_current(omni_context * ctx, uint64_t generation) {
    return generation == ctx->audio_generation.load() && !ctx->session_stop_event.load();
}

static bool omni_claim_speech_rollover(omni_context * ctx, OmniSpeechAck & ack, uint64_t generation) {
    std::lock_guard<std::mutex> lock(ctx->speek_mtx);
    if (ack.claim != OmniSpeechAck::Claim::pending || std::chrono::steady_clock::now() >= ack.deadline ||
        !omni_audio_current(ctx, generation) || ctx->generation_interrupted() || !ctx->tts_thread_running) {
        return false;
    }
    ack.claim = OmniSpeechAck::Claim::claimed;
    return true;
}

static void omni_complete_speech_marker(omni_context * ctx, const std::shared_ptr<OmniSpeechAck> & ack,
                                        uint64_t generation, bool ok) {
    {
        std::lock_guard<std::mutex> lock(ctx->speek_mtx);
        ack->result = ok && omni_audio_current(ctx, generation) &&
                      std::chrono::steady_clock::now() < ack->deadline;
    }
    ctx->speek_cv.notify_all();
}

template <typename T>
static bool omni_push_speech(OmniStageQueue<T> & queue, typename OmniStageQueue<T>::Item item,
                             std::chrono::steady_clock::time_point deadline =
                                 std::chrono::steady_clock::time_point::max()) {
    const bool final = item.is_final;
    bool queued = queue.try_push(std::move(item));
    if (queued && !final) {
        return true;
    }

    auto stats = queue.telemetry();
    uint64_t waited = 0;
    if (!queued) {
        const auto before = stats.push_wait_us;
        queued = queue.push(std::move(item), deadline);
        stats = queue.telemetry();
        waited = stats.push_wait_us - before;
    }
    if (waited || final) {
        const char * edge = std::is_same<T, LLMOut>::value ? "LLM->TTS" : "TTS->T2W";
        LOG_INF("Omni speech %s: tts_wait_ms=%.3f overlap_ratio=%.3f depth=%zu\n",
                edge, waited / 1000.0, stats.overlap_ratio, stats.depth);
    }
    return queued;
}

bool omni_wait_for_speech_marker(omni_context * ctx, bool reset_speech, int max_wait_ms,
                                 std::optional<uint64_t> expected_generation) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    const auto deadline = start + std::chrono::milliseconds(max_wait_ms);
    try {
        auto marker = std::make_unique<LLMOut>();
        marker->reset_speech = reset_speech;
        uint64_t generation;
        std::shared_ptr<LLMSpeechQueue> stage;
        auto & tts = *ctx->tts_thread_info;
        {
            std::lock_guard<std::mutex> lock(ctx->speek_mtx);
            if (!ctx->tts_thread_running || ctx->session_stop_event.load(std::memory_order_acquire) ||
                ctx->generation_interrupted()) {
                return false;
            }
            generation = ctx->audio_generation.load(std::memory_order_acquire);
            if (expected_generation.has_value() && generation != *expected_generation) {
                return false;
            }
            stage = tts.stage;
        }
        marker->audio_generation = generation;
        const auto ack = std::make_shared<OmniSpeechAck>();
        ack->deadline = deadline;
        marker->speech_ack = ack;
        if (stage) {
            if (!omni_push_speech(*stage, {generation, !reset_speech, std::move(marker)}, deadline)) {
                return false;
            }
        } else {
            {
                std::lock_guard<std::mutex> lock(tts.mtx);
                if (!ctx->tts_thread_running || !omni_audio_current(ctx, generation) ||
                    ctx->generation_interrupted()) {
                    return false;
                }
                tts.queue.push(marker.get());
                marker.release();
            }
            tts.cv.notify_all();
        }

        std::unique_lock<std::mutex> lock(ctx->speek_mtx);
        const auto finished = [&] {
            return (ack->result && (!*ack->result || !reset_speech || ack->tts_reset_done)) ||
                   !omni_audio_current(ctx, generation) || !ctx->tts_thread_running;
        };
        const bool completed = ctx->speek_cv.wait_until(lock, deadline, finished);
        // Both workers enforce the deadline when publishing success. The
        // waiter can reacquire the mutex after that deadline.
        const bool ok = completed && ack->result.value_or(false) &&
                        omni_audio_current(ctx, generation) && (!reset_speech || ack->tts_reset_done);
        if (!ok) {
            ack->claim = OmniSpeechAck::Claim::cancelled;
        }
        lock.unlock();
        LOG_INF("Omni speech %s: speech_barrier_wait_ms=%.3f\n", reset_speech ? "rollover" : "EOF",
                std::chrono::duration<double, std::milli>(clock::now() - start).count());
        return ok;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

// TTS forwards the marker after its last queued chunk. Token2Wav finalizes
// its buffered speech and resets its stream before the TTS KV is reset.
// Releases llama_lock across the blocking speech drain so shared-HTP vision
// encodes can keep running, and always re-acquires llama_lock before returning.
bool omni_reset_speech_for_rollover(omni_context * ctx_omni, std::unique_lock<std::mutex> * llama_lock,
                                    int max_wait_ms, std::optional<uint64_t> expected_generation) {
    if (!ctx_omni) {
        return false;
    }
    struct ScopedMutexUnlock {
        std::unique_lock<std::mutex> * lock = nullptr;
        bool unlocked = false;

        explicit ScopedMutexUnlock(std::unique_lock<std::mutex> * lk) : lock(lk) {
            if (lock && lock->owns_lock()) {
                lock->unlock();
                unlocked = true;
            }
        }

        ~ScopedMutexUnlock() {
            if (unlocked && lock && !lock->owns_lock()) {
                lock->lock();
            }
        }

        ScopedMutexUnlock(const ScopedMutexUnlock &) = delete;
        ScopedMutexUnlock & operator=(const ScopedMutexUnlock &) = delete;
    };

    ScopedMutexUnlock unlock_llama(llama_lock);
    if (!ctx_omni->tts_thread.joinable()) {
        if (ctx_omni->t2w_thread.joinable()) {
            return false;
        }
        auto still_current = [&] {
            if (ctx_omni->session_stop_event.load(std::memory_order_acquire) ||
                ctx_omni->generation_interrupted()) {
                return false;
            }
            if (expected_generation.has_value() && !omni_audio_current(ctx_omni, *expected_generation)) {
                return false;
            }
            return true;
        };
        if (!still_current()) {
            return false;
        }
        if (ctx_omni->token2wav_session) {
            std::lock_guard<std::mutex> vk_lk(ctx_omni->vulkan_mtx);
            if (!still_current()) {
                return false;
            }
            if (!ctx_omni->token2wav_session->reset()) {
                return false;
            }
        }
        if (!still_current()) {
            return false;
        }
        ctx_omni->token2wav_buffer = {4218, 4218, 4218};
        omni_reset_tts_state(ctx_omni);
        return true;
    }
    return omni_wait_for_speech_marker(ctx_omni, true, max_wait_ms, expected_generation);
}

static void omni_forward_speech_marker(omni_context * ctx_omni, const LLMOut & marker) {
    const auto complete = [&](bool ok) {
        omni_complete_speech_marker(ctx_omni, marker.speech_ack, marker.audio_generation, ok);
    };
    if (!omni_audio_current(ctx_omni, marker.audio_generation)) {
        complete(false);
        return;
    }
    if (!ctx_omni->t2w_thread_info || !ctx_omni->t2w_thread.joinable()) {
        if (!marker.reset_speech ||
            !omni_claim_speech_rollover(ctx_omni, *marker.speech_ack, marker.audio_generation)) {
            complete(false);
            return;
        }
        const bool ok = !ctx_omni->token2wav_session || ctx_omni->token2wav_session->reset();
        ctx_omni->token2wav_buffer = {4218, 4218, 4218};
        complete(ok);
        return;
    }
    try {
        auto out = std::make_unique<T2WOut>();
        out->speech_ack = marker.speech_ack;
        out->audio_generation = marker.audio_generation;
        out->reset_speech = marker.reset_speech;
        auto & t2w = *ctx_omni->t2w_thread_info;
        if (t2w.stage) {
            if (!omni_push_speech(*t2w.stage, {marker.audio_generation, true, std::move(out)},
                                  marker.speech_ack->deadline)) {
                complete(false);
            }
            return;
        }

        bool queued = false;
        {
            std::lock_guard<std::mutex> lock(t2w.mtx);
            if (ctx_omni->t2w_thread_running && !ctx_omni->generation_interrupted() &&
                omni_audio_current(ctx_omni, marker.audio_generation)) {
                t2w.queue.push(out.get());
                out.release();
                queued = true;
            }
        }
        if (queued) {
            t2w.cv.notify_one();
        } else {
            complete(false);
        }
    } catch (const std::bad_alloc &) {
        complete(false);
    }
}

template <typename ResetFn>
static void omni_process_speech_marker(omni_context * ctx, const LLMOut & marker, ResetFn reset_tts) {
    omni_forward_speech_marker(ctx, marker);
    if (!marker.reset_speech) {
        return;
    }
    auto & ack = *marker.speech_ack;
    {
        std::unique_lock<std::mutex> lock(ctx->speek_mtx);
        const auto ready = [&] {
            return ack.result.has_value() || !omni_audio_current(ctx, marker.audio_generation) ||
                   !ctx->tts_thread_running;
        };
        if (!ctx->speek_cv.wait_until(lock, ack.deadline, ready) ||
            std::chrono::steady_clock::now() >= ack.deadline ||
            !ack.result.value_or(false) || !omni_audio_current(ctx, marker.audio_generation)) {
            return;
        }
    }
    reset_tts();
    {
        std::lock_guard<std::mutex> lock(ctx->speek_mtx);
        if (ack.claim == OmniSpeechAck::Claim::cancelled || !omni_audio_current(ctx, marker.audio_generation) ||
            std::chrono::steady_clock::now() >= ack.deadline) {
            return;
        }
        ctx->speek_done = true;
        ack.tts_reset_done = true;
    }
    ctx->speek_cv.notify_all();
}

// The caller owns the LLM context. The warm reset has already emptied memory.
static bool omni_load_system_sequence(omni_context * ctx_omni, bool warm_begin) {
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
    if (ctx_omni->ctx_spec) {
        // An empty begin discards deferred DSpark feature rows. A begin with
        // the saved prompt may flush them into the freshly restored draft KV.
        common_speculative_get_draft_params(ctx_omni->ctx_spec, 0) = {};
        common_speculative_begin(ctx_omni->ctx_spec, 0, {});
    }

    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!warm_begin) {
        llama_memory_clear(mem, true);
    }
    const auto & target = ctx_omni->system_state_snapshot;
    const size_t loaded = llama_state_seq_set_data(ctx_omni->ctx_llama, target.data(), target.size(), 0);
    bool restored = loaded == target.size();
    if (restored) {
        ctx_omni->n_past = ctx_omni->system_snapshot_n_past;
        ctx_omni->canvas_pos = ctx_omni->system_snapshot_canvas_pos;
    } else {
        LOG_ERR("omni: system prefix restore read %zu/%zu bytes\n",
                loaded, target.size());
        llama_memory_clear(mem, true);
        ctx_omni->n_past = 0;
        ctx_omni->canvas_pos = {0, 0};
        ctx_omni->system_prompt_initialized = false;
    }
    if (ctx_omni->ctx_spec) {
        ctx_omni->spec_prompt_tokens.clear();
        if (ctx_omni->ctx_dft) {
            llama_memory_t dft_mem = llama_get_memory(ctx_omni->ctx_dft);
            if (!warm_begin) {
                llama_memory_clear(dft_mem, true);
            }
            const auto & draft = ctx_omni->system_dft_state_snapshot;
            ctx_omni->spec_suspended = true;
            if (restored && !draft.empty()) {
                if (llama_state_seq_set_data(ctx_omni->ctx_dft, draft.data(), draft.size(), 0) == draft.size()) {
                    ctx_omni->spec_prompt_tokens = ctx_omni->system_snapshot_spec_tokens;
                    ctx_omni->spec_suspended = false;
                } else {
                    LOG_WRN("omni: draft snapshot restore failed; clearing draft KV\n");
                    llama_memory_clear(dft_mem, true);
                    restored = !warm_begin;
                }
            }
        } else if (restored) {
            ctx_omni->spec_prompt_tokens = ctx_omni->system_snapshot_spec_tokens;
        }
        common_speculative_begin(ctx_omni->ctx_spec, 0, ctx_omni->spec_prompt_tokens);
    }

    return restored;
}

static bool omni_restore_system_state_snapshot(struct omni_context * ctx_omni, bool reset_tts_and_t2w,
                                               OmniPrefillFailure * failure,
                                               std::unique_lock<std::mutex> * llama_lock,
                                               std::optional<uint64_t> expected_generation) {
    if (!ctx_omni || !ctx_omni->ctx_llama) {
        return OmniPrefillFailure::fail(failure, "missing_context");
    }
    if (ctx_omni->system_state_snapshot.empty()) {
        ctx_omni->system_snapshot_restore_failed = true;
        LOG_ERR("omni: KV rollover cannot proceed without a system prompt snapshot\n");
        return OmniPrefillFailure::fail(failure, "missing_system_snapshot");
    }
    const uint64_t expected_gen = expected_generation.value_or(ctx_omni->audio_generation.load());
    if (reset_tts_and_t2w) {
        if (!omni_reset_speech_for_rollover(ctx_omni, llama_lock, 10000, expected_gen)) {
            LOG_ERR("omni: KV rollover could not synchronize with the speech workers\n");
            return OmniPrefillFailure::fail(failure, "speech_rollover_failed");
        }
        // Re-validate session & generation invariants after potentially releasing llama_mtx.
        if (ctx_omni->session_stop_event.load(std::memory_order_acquire) ||
            ctx_omni->generation_interrupted() ||
            !omni_audio_current(ctx_omni, expected_gen)) {
            return OmniPrefillFailure::fail(failure, "interrupted");
        }
        if (!ctx_omni->ctx_llama) {
            return OmniPrefillFailure::fail(failure, "missing_context");
        }
        if (ctx_omni->system_state_snapshot.empty()) {
            ctx_omni->system_snapshot_restore_failed = true;
            return OmniPrefillFailure::fail(failure, "missing_system_snapshot");
        }
    }

    const int old_n_past = ctx_omni->n_past;
    const bool restored = omni_load_system_sequence(ctx_omni, /*warm_begin=*/ false);
    ctx_omni->system_snapshot_restore_failed = !restored;
    if (ctx_omni->ctx_sampler) {
        common_sampler_reset(ctx_omni->ctx_sampler);
    }
    {
        std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
        ctx_omni->tool_call_parse_state = {};
        ctx_omni->live_duplex_reset_on_next_speak = true;
    }
    ctx_omni->current_turn_ended = true;
    ctx_omni->slide_last_was_listen = true;
    ctx_omni->round_start_positions.clear();
    sliding_window_reset(ctx_omni);
    ctx_omni->system_preserve_length = ctx_omni->n_past;
    // The packet encoder can already be processing the next audio frame.
    // Its streaming mel state is independent of the restored LLM KV.
    ctx_omni->publish_kv_length();
    if (!restored) {
        return OmniPrefillFailure::fail(failure, "system_snapshot_restore_failed");
    }
    print_with_timestamp("omni: hybrid/M-RoPE snapshot rollover done: n_past %d -> %d (canvas_pos=%d/%d)\n",
                         old_n_past, ctx_omni->n_past,
                         ctx_omni->canvas_pos.pos, ctx_omni->canvas_pos.text_pos);
    return true;
}

// Helper to prefill an embedding buffer using explicit planar 1D or 4D positions
static bool prefill_with_emb_pos(
        struct omni_context * ctx_omni,
        common_params * params,
        float * embed,
        int n_pos,
        const std::vector<llama_pos> & pos_all,
        int n_batch,
        int * n_past,
        OmniPrefillFailure * failure = nullptr) {
    if (n_pos <= 0) {
        return true;
    }
    const struct llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    const int n_embd = llama_model_n_embd(model);
    const int n_pos_per_embd = omni_model_n_pos_per_embd(model);
    if ((int) pos_all.size() < n_pos * n_pos_per_embd) {
        LOG_ERR("%s: pos_all size (%zu) < n_pos * n_pos_per_embd (%d * %d)\n",
                __func__, pos_all.size(), n_pos, n_pos_per_embd);
        return OmniPrefillFailure::fail(failure, "invalid_embedding_positions");
    }

    const int eff_batch = omni_prefill_batch_rows(n_batch, (int) llama_n_batch(ctx_omni->ctx_llama));
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    std::vector<llama_pos> pos_slice;
    for (int i = 0; i < n_pos; i += eff_batch) {
        if (i > 0) {
            htp_guard.yield_if_contended();
        }
        int n_eval = std::min(n_pos - i, eff_batch);
        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd     = (embed + (size_t) i * n_embd);
        if (n_eval == n_pos) {
            batch.pos = const_cast<llama_pos *>(pos_all.data());
        } else if (n_pos_per_embd > 1) {
            pos_slice.resize((size_t) n_eval * n_pos_per_embd);
            for (int s = 0; s < n_pos_per_embd; ++s) {
                std::memcpy(
                    pos_slice.data() + (size_t) s * n_eval,
                    pos_all.data() + (size_t) s * n_pos + i,
                    (size_t) n_eval * sizeof(llama_pos));
            }
            batch.pos = pos_slice.data();
        } else {
            batch.pos = const_cast<llama_pos *>(pos_all.data() + i);
        }
        if (const int rc = llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval (i=%d, n_eval=%d, n_pos=%d, n_pos_per_embd=%d)\n",
                    __func__, i, n_eval, n_pos, n_pos_per_embd);
            return OmniPrefillFailure::fail(failure, "decode_embeddings_with_positions", n_eval, rc);
        }
        omni_speculative_process_embd_slice(ctx_omni, batch.embd, batch.pos, n_eval);
        *n_past += n_eval;
    }
    (void) params;
    return true;
}

//
// omni mtmd embed
//
bool omni_eval_embed(llama_context * ctx_llama, const struct omni_embed * omni_embed, int n_batch, int * n_past) {
    omni_context * ctx_omni = omni_find_context_for_llama(ctx_llama);
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    const struct llama_model * model = llama_get_model(ctx_llama);
    const int n_embd         = llama_model_n_embd(model);
    const int n_pos_per_embd = omni_model_n_pos_per_embd(model);
    OmniCanvasPosState local_pos{ *n_past, *n_past };

    for (int i = 0; i < omni_embed->n_pos; i += n_batch) {
        if (i > 0) {
            htp_guard.yield_if_contended();
        }
        int n_eval = omni_embed->n_pos - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd     = (omni_embed->embed + (size_t) i * n_embd);
        std::vector<llama_pos> pos_vec;
        omni_fill_mrope_pos_1d(pos_vec, n_eval, n_pos_per_embd, local_pos);
        batch.pos = pos_vec.data();

        if (llama_decode(ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            return false;
        }
        *n_past += n_eval;
    }
    return true;
}

static bool prefill_with_emb(struct omni_context * ctx_omni, common_params * params, float* embed, int n_pos, int n_batch, int*n_past,
                             OmniPrefillFailure * failure) {
    if (!kv_cache_slide_window(ctx_omni, params, n_pos, failure)) {
        return false;
    }

    const struct llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    const int n_embd         = llama_model_n_embd(model);
    const int n_pos_per_embd = omni_model_n_pos_per_embd(model);
    if (n_pos_per_embd == 1) {
        ctx_omni->canvas_pos.pos = *n_past;
        ctx_omni->canvas_pos.text_pos = *n_past;
    } else if (*n_past == 0) {
        ctx_omni->canvas_pos = {0, 0};
    }

    const int eff_batch = std::max(1, n_batch);
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    for (int i = 0; i < n_pos; i += eff_batch) {
        if (i > 0) {
            htp_guard.yield_if_contended();
        }
        int n_eval = std::min(n_pos - i, eff_batch);
        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd     = (embed + (size_t) i * n_embd);
        std::vector<llama_pos> pos_vec;
        OmniCanvasPosState next_pos = ctx_omni->canvas_pos;
        omni_fill_mrope_pos_1d(pos_vec, n_eval, n_pos_per_embd, next_pos);
        batch.pos = pos_vec.data();

        if (const int rc = llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            return OmniPrefillFailure::fail(failure, "decode_embeddings", n_eval, rc);
        }
        omni_speculative_process_embd_slice(ctx_omni, batch.embd, pos_vec.data(), n_eval);
        ctx_omni->canvas_pos = next_pos;
        *n_past += n_eval;
    }
    return true;
}

bool prefill_with_emb(omni_context * ctx, common_params * params, float * embed, int n_pos, int n_batch, int * n_past) {
    return prefill_with_emb(ctx, params, embed, n_pos, n_batch, n_past, nullptr);
}

// 与 prefill_with_emb 类似，但会将每次 decode 的 hidden_state 保存并拼接到 hidden_states 中
// hidden_states 由函数内部分配空间，大小为 n_pos * n_embd * sizeof(float)，调用者负责释放
bool prefill_emb_with_hidden(struct omni_context * ctx_omni, common_params * params, float* embed, int n_pos, int n_batch, int* n_past, float *& hidden_states) {
    if (n_pos == 0) {
        hidden_states = nullptr;
        return true;
    }

    if (!kv_cache_slide_window(ctx_omni, params, n_pos)) {
        return false;
    }

    const struct llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    const int n_embd         = llama_model_n_embd(model);
    const int n_pos_per_embd = omni_model_n_pos_per_embd(model);
    if (n_pos_per_embd == 1) {
        ctx_omni->canvas_pos.pos = *n_past;
        ctx_omni->canvas_pos.text_pos = *n_past;
    } else if (*n_past == 0) {
        ctx_omni->canvas_pos = {0, 0};
    }

    // 在函数内部分配空间
    hidden_states = (float *)malloc((size_t) n_pos * n_embd * sizeof(float));
    if (hidden_states == nullptr) {
        LOG_ERR("%s : failed to allocate memory for hidden_states\n", __func__);
        return false;
    }

    int tokens_processed = 0;

    const int eff_batch = std::max(1, n_batch);
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    for (int i = 0; i < n_pos; i += eff_batch) {
        if (i > 0) {
            htp_guard.yield_if_contended();
        }
        int n_eval = std::min(n_pos - i, eff_batch);

        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd     = (embed + (size_t) i * n_embd);
        std::vector<llama_pos> pos_vec;
        OmniCanvasPosState next_pos = ctx_omni->canvas_pos;
        omni_fill_mrope_pos_1d(pos_vec, n_eval, n_pos_per_embd, next_pos);
        batch.pos = pos_vec.data();

        // 启用 embeddings 输出
        llama_set_embeddings(ctx_omni->ctx_llama, true);

        if (llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            llama_set_embeddings(ctx_omni->ctx_llama, false);
            free(hidden_states);
            hidden_states = nullptr;
            return false;
        }

        // 获取当前 batch 的 embeddings 并复制到 hidden_states
        float * emb = llama_get_embeddings(ctx_omni->ctx_llama);
        if (emb != nullptr) {
            memcpy(hidden_states + (size_t) tokens_processed * n_embd, emb, (size_t) n_eval * n_embd * sizeof(float));
        }

        llama_set_embeddings(ctx_omni->ctx_llama, false);

        omni_speculative_process_embd_slice(ctx_omni, batch.embd, pos_vec.data(), n_eval);
        ctx_omni->canvas_pos = next_pos;
        *n_past += n_eval;
        tokens_processed += n_eval;
    }
    return true;
}

static bool load_file_to_bytes(const char* path, unsigned char** bytesOut, long *sizeOut) {
    auto file = fopen(path, "rb");
    if (file == NULL) {
        LOG_ERR("%s: can't read file %s\n", __func__, path);
        return false;
    }

    fseek(file, 0, SEEK_END);
    auto fileSize = ftell(file);
    fseek(file, 0, SEEK_SET);

    auto buffer = (unsigned char *)malloc(fileSize); // Allocate memory to hold the file data
    if (buffer == NULL) {
        LOG_ERR("%s: failed to alloc %ld bytes for file %s\n", __func__, fileSize, path);
        perror("Memory allocation error");
        fclose(file);
        return false;
    }
    errno = 0;
    size_t ret = fread(buffer, 1, fileSize, file); // Read the file into the buffer
    if (ferror(file)) {
        die_fmt("read error: %s", strerror(errno));
    }
    if (ret != (size_t) fileSize) {
        die("unexpectedly reached end of file");
    }
    fclose(file); // Close the file

    *bytesOut = buffer;
    *sizeOut = fileSize;
    return true;
}

void omni_embed_free(struct omni_embed * embed) {
    free(embed->embed);
    free(embed);
}

// 🔧 [高清模式] 返回分离的 chunk embeds（二维 vector）
// 返回值: vision_chunks[0] = overview, vision_chunks[1..n] = slices
// 支持可变 token 数与动态 grid 几何（MiniCPM-o 5.5 + 4.5）
static bool encode_image_with_vision_chunks(vision_ctx * ctx_vision, int n_threads, const vision_image_u8 * img,
                                            std::vector<std::vector<float>> & vision_chunks,
                                            OmniVisionGridInfo * out_grid = nullptr,
                                            double * encode_ms = nullptr) {
    const int64_t t_img_enc_start_us = ggml_time_us();
    vision_image_f32_batch img_res_v;
    img_res_v.entries.resize(0);
    img_res_v.entries.clear();
    if (!vision_image_preprocess(ctx_vision, img, &img_res_v)) {
        LOG_ERR("%s: unable to preprocess image\n", __func__);
        img_res_v.entries.clear();
        return false;
    }

    const int n_embd = vision_n_mmproj_embd(ctx_vision);
    if (n_embd <= 0) {
        LOG_ERR("%s: invalid vision embedding dimension %d\n", __func__, n_embd);
        return false;
    }
    const int n_total = (int) img_res_v.entries.size();
    if (n_total <= 0) {
        LOG_ERR("%s: preprocess returned 0 entries\n", __func__);
        return false;
    }

    vision_chunks.clear();
    vision_chunks.resize(n_total);

    int ov_gh = 0, ov_gw = 0;
    vision_image_grid_dims(ctx_vision, img_res_v.entries[0].get(), &ov_gh, &ov_gw);
    const int ov_tokens = vision_n_output_tokens_for_image(ctx_vision, img_res_v.entries[0].get());
    if (ov_tokens <= 0) {
        LOG_ERR("%s: invalid overview token count %d\n", __func__, ov_tokens);
        return false;
    }
    int total_tokens = ov_tokens;

    int sl_gh = 0, sl_gw = 0;
    const int n_slices = n_total - 1;
    bool slices_uniform = (n_slices > 1);
    int uniform_slice_tokens = 0;
    if (n_slices > 0) {
        vision_image_grid_dims(ctx_vision, img_res_v.entries[1].get(), &sl_gh, &sl_gw);
        uniform_slice_tokens = vision_n_output_tokens_for_image(ctx_vision, img_res_v.entries[1].get());
        if (uniform_slice_tokens <= 0) {
            LOG_ERR("%s: invalid slice token count %d\n", __func__, uniform_slice_tokens);
            return false;
        }
        const int ref_nx = img_res_v.entries[1]->nx;
        const int ref_ny = img_res_v.entries[1]->ny;
        for (int i = 2; i < n_total; ++i) {
            const int slice_tokens = vision_n_output_tokens_for_image(ctx_vision, img_res_v.entries[i].get());
            if (slice_tokens <= 0) {
                LOG_ERR("%s: invalid slice %d token count %d\n", __func__, i, slice_tokens);
                return false;
            }
            if (img_res_v.entries[i]->nx != ref_nx ||
                img_res_v.entries[i]->ny != ref_ny ||
                slice_tokens != uniform_slice_tokens) {
                slices_uniform = false;
                break;
            }
        }
    }

    if (out_grid) {
        out_grid->llm_th     = ov_gh;
        out_grid->llm_tw     = ov_gw;
        out_grid->slice_rows = n_slices > 0 ? img_res_v.grid_y : 0;
        out_grid->slice_cols = n_slices > 0 ? img_res_v.grid_x : 0;
        out_grid->slice_gh   = sl_gh;
        out_grid->slice_gw   = sl_gw;
    }

    const bool use_batched = vision_get_batch_encode(ctx_vision) && (n_slices > 1) && slices_uniform;

    // The vision APIs include their internal scheduler mutex wait. Time the
    // encode calls separately from image loading, preprocessing and slice copies.
    auto time_encode = [encode_ms](auto encode) {
        const int64_t start_us = encode_ms ? ggml_time_us() : 0;
        const bool ok = encode();
        if (encode_ms) {
            *encode_ms += (ggml_time_us() - start_us) / 1000.0;
        }
        return ok;
    };

    // 1) encode the overview image (entry 0)
    {
        const int64_t t_step_us = ggml_time_us();
        vision_chunks[0].resize((size_t) n_embd * ov_tokens);
        bool encoded = time_encode([&] {
            return vision_image_encode(ctx_vision, n_threads, img_res_v.entries[0].get(), vision_chunks[0].data());
        });
        if (!encoded) {
            LOG_ERR("Unable to encode overview image\n");
            return false;
        }
        LOG_INF("%s: overview encoded in %8.2f ms (%d tokens, grid %dx%d)\n",
                __func__, (ggml_time_us() - t_step_us) / 1000.0, ov_tokens, ov_gh, ov_gw);
    }

    // 2) encode slices
    if (n_slices > 0) {
        if (use_batched) {
            // batched encoding: group all uniform-size slices into a single batch
            const int64_t t_batch_us = ggml_time_us();
            vision_image_f32_batch slice_batch;
            for (int i = 1; i < n_total; i++) {
                slice_batch.entries.push_back(std::move(img_res_v.entries[i]));
            }

            const size_t per_image_floats = (size_t) n_embd * uniform_slice_tokens;
            std::vector<float> batched_output(per_image_floats * n_slices);
            bool encoded = time_encode([&] {
                return vision_image_batch_encode(ctx_vision, n_threads, &slice_batch, batched_output.data());
            });
            if (!encoded) {
                LOG_ERR("Unable to batch-encode %d slices\n", n_slices);
                return false;
            }

            // split batched output into individual chunks
            for (int i = 0; i < n_slices; i++) {
                vision_chunks[1 + i].resize(per_image_floats);
                std::memcpy(vision_chunks[1 + i].data(),
                            batched_output.data() + (size_t) i * per_image_floats,
                            per_image_floats * sizeof(float));
            }
            total_tokens += n_slices * uniform_slice_tokens;

            LOG_INF("%s: %d slices batch-encoded in %8.2f ms (%d tokens/slice)\n",
                    __func__, n_slices, (ggml_time_us() - t_batch_us) / 1000.0, uniform_slice_tokens);
        } else {
            // serial path: encode every slice individually (entries[1..n_total-1])
            const int64_t t_step_us = ggml_time_us();
            for (int i = 1; i < n_total; i++) {
                const int sl_tokens = vision_n_output_tokens_for_image(ctx_vision, img_res_v.entries[i].get());
                if (sl_tokens <= 0) {
                    LOG_ERR("Invalid token count %d for slice %d of %d\n", sl_tokens, i, n_slices);
                    return false;
                }
                vision_chunks[i].resize((size_t) n_embd * sl_tokens);
                bool encoded = time_encode([&] {
                    return vision_image_encode(ctx_vision, n_threads, img_res_v.entries[i].get(), vision_chunks[i].data());
                });
                if (!encoded) {
                    LOG_ERR("Unable to encode slice %d of %d\n", i, n_slices);
                    return false;
                }
                total_tokens += sl_tokens;
            }
            LOG_INF("%s: %d slice(s) encoded serially in %8.2f ms\n", __func__, n_slices, (ggml_time_us() - t_step_us) / 1000.0);
        }
    }

    const int64_t t_img_enc_end_us = ggml_time_us();
    float t_img_enc_ms = (t_img_enc_end_us - t_img_enc_start_us) / 1000.0;
    LOG_INF("\n%s: image encoded in %8.2f ms by vision (%d chunks, %d total tokens, grid: %dx%d)\n",
            __func__, t_img_enc_ms, n_total, total_tokens,
            img_res_v.grid_x, img_res_v.grid_y);

    return true;
}

static int query_gpu_memory_used_mb(int device_id = 0) {
#ifdef GGML_USE_CUDA
    size_t free_bytes = 0, total_bytes = 0;
    ggml_backend_cuda_get_device_memory(device_id, &free_bytes, &total_bytes);
    if (total_bytes == 0) return -1;
    return (int)((total_bytes - free_bytes) / (1024 * 1024));
#else
    (void) device_id;
    return -1;
#endif
}

void omni_bench_vision(struct vision_ctx * ctx_vision, int n_threads, const char * image_path) {
    unsigned char* image_bytes;
    long image_bytes_length;
    if (!load_file_to_bytes(image_path, &image_bytes, &image_bytes_length)) {
        LOG_ERR("bench: failed to load %s\n", image_path);
        return;
    }
    vision_image_u8 * img = vision_image_u8_init();
    if (!vision_image_load_from_bytes(image_bytes, image_bytes_length, img)) {
        vision_image_u8_free(img);
        free(image_bytes);
        LOG_ERR("bench: can't load image\n");
        return;
    }
    free(image_bytes);

    int n_embd = vision_n_mmproj_embd(ctx_vision);
    int n_tokens = vision_n_output_tokens(ctx_vision);
    if (n_embd <= 0 || n_tokens <= 0) {
        vision_image_u8_free(img);
        LOG_ERR("bench: invalid vision dimensions (n_embd=%d n_tokens=%d)\n", n_embd, n_tokens);
        return;
    }
    const int per_image_floats = n_embd * n_tokens;
    const int bench_runs = 3;

    const int baseline_vram = query_gpu_memory_used_mb();
    LOG_INF("\n================================================================\n");
    LOG_INF("  Vision Encoding Benchmark: Serial vs Batched (GPU %d)\n", 0);
    LOG_INF("================================================================\n");
    LOG_INF("Image: %s\n", image_path);
    LOG_INF("Per-slice: %d embd x %d tokens = %d floats (%.1f MB)\n",
            n_embd, n_tokens, per_image_floats, per_image_floats * 4.0f / 1048576.0f);
    LOG_INF("Baseline VRAM: %d MB\n", baseline_vram);
    LOG_INF("NOTE: VRAM figures are device-wide (cudaMemGetInfo), single-point samples, "
            "NOT per-process peak; they include other processes on the same GPU.\n");
    LOG_INF("Bench runs per config: %d\n\n", bench_runs);

    struct bench_result {
        int max_slice_cfg;
        int actual_slices;
        int grid_x, grid_y;
        double serial_ms;
        double batch_ms;
        double speedup;
        int vram_serial_mb;
        int vram_batch_mb;
        double max_diff;
        double avg_diff;
    };
    std::vector<bench_result> results;

    const int slice_configs[] = {1, 2, 3, 4, 6, 8, 9, 12, 16, 20, 25, 30, 36};
    const int n_configs = sizeof(slice_configs) / sizeof(slice_configs[0]);

    // warmup with 1 slice
    vision_set_max_slice_nums(ctx_vision, 1);
    {
        vision_image_f32_batch warmup_batch;
        vision_image_preprocess(ctx_vision, img, &warmup_batch);
        if (!warmup_batch.entries.empty()) {
            std::vector<float> tmp(per_image_floats);
            vision_image_encode(ctx_vision, n_threads, warmup_batch.entries[0].get(), tmp.data());
        }
    }

    for (int ci = 0; ci < n_configs; ci++) {
        int max_s = slice_configs[ci];
        vision_set_max_slice_nums(ctx_vision, max_s);

        vision_image_f32_batch img_res_v;
        if (!vision_image_preprocess(ctx_vision, img, &img_res_v)) {
            LOG_ERR("bench: preprocess failed for max_slice=%d\n", max_s);
            continue;
        }

        const int n_total = (int)img_res_v.entries.size();
        const int n_slices = n_total - 1;

        if (n_slices < 2) {
            LOG_INF("[max_slice=%2d] grid=%dx%d => %d slice(s), skipping (need >=2)\n",
                    max_s, img_res_v.grid_x, img_res_v.grid_y, n_slices);
            continue;
        }

        LOG_INF("\n--- max_slice_nums=%2d => grid=%dx%d, %d slices ---\n",
                max_s, img_res_v.grid_x, img_res_v.grid_y, n_slices);

        bench_result br;
        br.max_slice_cfg = max_s;
        br.actual_slices = n_slices;
        br.grid_x = img_res_v.grid_x;
        br.grid_y = img_res_v.grid_y;

        // --- serial encoding ---
        std::vector<std::vector<float>> serial_out(n_slices);
        double serial_total = 0;
        for (int r = 0; r < bench_runs; r++) {
            const int64_t t0 = ggml_time_us();
            for (int i = 0; i < n_slices; i++) {
                serial_out[i].resize(per_image_floats);
                vision_image_encode(ctx_vision, n_threads, img_res_v.entries[1 + i].get(), serial_out[i].data());
            }
            double ms = (ggml_time_us() - t0) / 1000.0;
            serial_total += ms;
            LOG_INF("  serial  run %d: %8.2f ms\n", r, ms);
        }
        br.serial_ms = serial_total / bench_runs;
        br.vram_serial_mb = query_gpu_memory_used_mb();

        // --- batched encoding ---
        std::vector<float> batch_out(per_image_floats * n_slices);
        double batch_total = 0;
        for (int r = 0; r < bench_runs; r++) {
            vision_image_f32_batch slice_batch;
            for (int i = 0; i < n_slices; i++) {
                vision_image_f32_ptr cp(new vision_image_f32(*img_res_v.entries[1 + i]));
                slice_batch.entries.push_back(std::move(cp));
            }
            const int64_t t0 = ggml_time_us();
            vision_image_batch_encode(ctx_vision, n_threads, &slice_batch, batch_out.data());
            double ms = (ggml_time_us() - t0) / 1000.0;
            batch_total += ms;
            LOG_INF("  batched run %d: %8.2f ms\n", r, ms);
        }
        br.batch_ms = batch_total / bench_runs;
        br.vram_batch_mb = query_gpu_memory_used_mb();
        br.speedup = br.serial_ms / br.batch_ms;

        // --- correctness ---
        double max_d = 0, sum_d = 0;
        int n_vals = per_image_floats * n_slices;
        for (int i = 0; i < n_slices; i++) {
            for (int j = 0; j < per_image_floats; j++) {
                double d = std::abs((double)serial_out[i][j] - (double)batch_out[i * per_image_floats + j]);
                if (d > max_d) max_d = d;
                sum_d += d;
            }
        }
        br.max_diff = max_d;
        br.avg_diff = sum_d / n_vals;

        LOG_INF("  => serial=%7.1f ms  batch=%7.1f ms  speedup=%.2fx  vram_s=%dMB vram_b=%dMB  max_diff=%.3e avg_diff=%.3e\n",
                br.serial_ms, br.batch_ms, br.speedup,
                br.vram_serial_mb, br.vram_batch_mb, br.max_diff, br.avg_diff);

        results.push_back(br);
    }
    vision_image_u8_free(img);

    // === summary table ===
    LOG_INF("\n\n================================================================\n");
    LOG_INF("                      SUMMARY TABLE\n");
    LOG_INF("================================================================\n");
    LOG_INF("%-6s %-6s %-8s %-10s %-10s %-8s %-10s %-10s %-10s %-10s\n",
            "MaxS", "Grid", "Slices", "Serial(ms)", "Batch(ms)", "Speedup",
            "VRAM_S(MB)", "VRAM_B(MB)", "MaxDiff", "AvgDiff");
    LOG_INF("%-6s %-6s %-8s %-10s %-10s %-8s %-10s %-10s %-10s %-10s\n",
            "------", "------", "--------", "----------", "----------", "--------",
            "----------", "----------", "----------", "----------");
    for (auto & r : results) {
        char grid_str[16];
        snprintf(grid_str, sizeof(grid_str), "%dx%d", r.grid_x, r.grid_y);
        LOG_INF("%-6d %-6s %-8d %-10.1f %-10.1f %-8.2f %-10d %-10d %-10.3e %-10.3e\n",
                r.max_slice_cfg, grid_str, r.actual_slices,
                r.serial_ms, r.batch_ms, r.speedup,
                r.vram_serial_mb, r.vram_batch_mb,
                r.max_diff, r.avg_diff);
    }
    LOG_INF("================================================================\n");
    LOG_INF("Baseline VRAM (model loaded, no encoding): %d MB\n", baseline_vram);
    LOG_INF("VRAM_S/VRAM_B are device-wide single-point samples (not per-process peak).\n");
    LOG_INF("================================================================\n\n");
}

// 保留原有函数用于兼容（将所有 chunk 拼成一个 flat buffer）
static bool encode_image_with_vision(vision_ctx * ctx_vision, int n_threads, const vision_image_u8 * img, float * image_embd, int * n_img_pos) {
    std::vector<std::vector<float>> vision_chunks;
    if (!encode_image_with_vision_chunks(ctx_vision, n_threads, img, vision_chunks)) {
        return false;
    }

    const int n_embd = vision_n_mmproj_embd(ctx_vision);
    if (n_embd <= 0) {
        LOG_ERR("%s: invalid vision embedding dimension %d\n", __func__, n_embd);
        return false;
    }
    int n_img_pos_out = 0;

    for (size_t i = 0; i < vision_chunks.size(); i++) {
        const int chunk_tokens = (n_embd > 0) ? (int) (vision_chunks[i].size() / n_embd) : 0;
        if (chunk_tokens > 0) {
            std::memcpy(image_embd + (size_t) n_img_pos_out * n_embd,
                        vision_chunks[i].data(),
                        vision_chunks[i].size() * sizeof(float));
            n_img_pos_out += chunk_tokens;
        }
    }
    *n_img_pos = n_img_pos_out;
    LOG_INF("%s: image embedding created: %d tokens from %d chunks\n", __func__, *n_img_pos, (int)vision_chunks.size());

    return true;
}

static void build_vision_image_from_data(const stbi_uc * data, int nx, int ny, vision_image_u8 * img) {
    img->nx = nx;
    img->ny = ny;
    img->buf.resize(3 * nx * ny);
    std::memcpy(img->buf.data(), data, img->buf.size());
}

bool vision_image_load_from_bytes(const unsigned char * bytes, size_t bytes_length, struct vision_image_u8 * img) {
    int nx, ny, nc;
    auto * data = stbi_load_from_memory(bytes, bytes_length, &nx, &ny, &nc, 3);
    if (!data) {
        LOG_ERR("%s: failed to decode image bytes\n", __func__);
        return false;
    }
    build_vision_image_from_data(data, nx, ny, img);
    stbi_image_free(data);
    return true;
}

struct omni_embed * omni_image_embed_make_with_bytes(struct vision_ctx * ctx_vision, int n_threads, const unsigned char * image_bytes, int image_bytes_length) {
    if (!ctx_vision) return nullptr;
    vision_image_u8 * img = vision_image_u8_init();
    if (!vision_image_load_from_bytes(image_bytes, image_bytes_length, img)) {
        vision_image_u8_free(img);
        LOG_ERR("%s: can't load image from bytes, is it a valid image?", __func__);
        return NULL;
    }

    std::vector<std::vector<float>> vision_chunks;
    if (!encode_image_with_vision_chunks(ctx_vision, n_threads, img, vision_chunks)) {
        vision_image_u8_free(img);
        LOG_ERR("%s: cannot encode image, aborting\n", __func__);
        return NULL;
    }
    vision_image_u8_free(img);

    const int n_embd = vision_n_mmproj_embd(ctx_vision);
    if (n_embd <= 0) {
        LOG_ERR("%s: invalid vision embedding dimension %d\n", __func__, n_embd);
        return NULL;
    }
    size_t total_floats = 0;
    for (const auto & ch : vision_chunks) {
        total_floats += ch.size();
    }
    float * image_embed = (float *) malloc(total_floats * sizeof(float));
    if (!image_embed) {
        LOG_ERR("Unable to allocate memory for image embeddings (%zu floats)\n", total_floats);
        return NULL;
    }
    size_t offset = 0;
    for (const auto & ch : vision_chunks) {
        if (!ch.empty()) {
            std::memcpy(image_embed + offset, ch.data(), ch.size() * sizeof(float));
            offset += ch.size();
        }
    }

    auto result = (omni_embed*) malloc(sizeof(omni_embed));
    result->embed = image_embed;
    result->n_pos = (n_embd > 0) ? (int) (total_floats / (size_t) n_embd) : 0;
    return result;
}

struct omni_embed * omni_image_embed_make_with_filename(struct vision_ctx * ctx_vision, int n_threads, std::string image_path) {
    if (!ctx_vision) return nullptr;
    unsigned char* image_bytes;
    long image_bytes_length;
    auto loaded = load_file_to_bytes(image_path.c_str(), &image_bytes, &image_bytes_length);
    if (!loaded) {
        LOG_ERR("%s: failed to load %s\n", __func__, image_path.c_str());
        return NULL;
    }
    LOG_INF("%s: omni_image_embed_make_with_filename: %s\n", __func__, image_path.c_str());
    omni_embed *embed = omni_image_embed_make_with_bytes(ctx_vision, n_threads, image_bytes, image_bytes_length);
    free(image_bytes);

    return embed;
}

// 🔧 [高清模式] 创建带 chunks 的 vision embed（用于 V2.6 slice schema & MiniCPM-o 5.5 Canvas M-RoPE）
// 返回的 vector: [0] = overview, [1..n] = slices
bool omni_image_embed_make_chunks_with_filename(struct vision_ctx * ctx_vision, int n_threads,
                                                 std::string image_path,
                                                 std::vector<std::vector<float>> & vision_chunks,
                                                 OmniVisionGridInfo * out_grid = nullptr,
                                                 double * encode_ms = nullptr) {
    if (!ctx_vision) return false;
    unsigned char* image_bytes;
    long image_bytes_length;
    auto loaded = load_file_to_bytes(image_path.c_str(), &image_bytes, &image_bytes_length);
    if (!loaded) {
        LOG_ERR("%s: failed to load %s\n", __func__, image_path.c_str());
        return false;
    }

    vision_image_u8 * img = vision_image_u8_init();
    if (!vision_image_load_from_bytes(image_bytes, image_bytes_length, img)) {
        vision_image_u8_free(img);
        free(image_bytes);
        LOG_ERR("%s: can't load image from bytes, is it a valid image?", __func__);
        return false;
    }
    free(image_bytes);

    bool success = encode_image_with_vision_chunks(ctx_vision, n_threads, img, vision_chunks, out_grid, encode_ms);
    vision_image_u8_free(img);

    if (success) {
        LOG_INF("%s: created %d vision chunks from %s\n", __func__, (int)vision_chunks.size(), image_path.c_str());
    }
    return success;
}

bool audition_read_binary_file(const char * fname, std::vector<uint8_t> * buf_res) {
    FILE * f = fopen(fname, "rb");
    if (!f) {
        LOG_ERR("Unable to open file %s: %s\n", fname, strerror(errno));
        return false;
    }
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf_res->resize(file_size);

    size_t n_read = fread(buf_res->data(), 1, file_size, f);
    fclose(f);
    if (n_read != (size_t)file_size) {
        LOG_ERR("Failed to read entire file %s\n", fname);
        return false;
    }

    return true;
}

static struct omni_embed * omni_audio_embed_make_with_bytes(
        audition_ctx * ctx_audio, int n_threads, const audition_audio_u8 * audio, std::mutex * vulkan_mtx = nullptr) {
    // audition_audio_preprocess() allocates *out_mel itself; a pre-allocated object would leak.
    audition_audio_f32 * res_auds = nullptr;
    // printf("omni_audio_embed_make_with_bytes 1 :\n");
    if (!audition_audio_preprocess(ctx_audio, audio, &res_auds)) {
        LOG_ERR("%s: failed to preprocess audio file\n", __func__);
        audition_audio_f32_free(res_auds);
        return NULL;
    }
    // printf("omni_audio_embed_make_with_bytes 2 :\n");
    // 分配空间
    int n_embd = audition_n_mmproj_embd(ctx_audio);
    int n_tokens = audition_n_output_tokens(ctx_audio, res_auds);
    if (n_embd <= 0 || n_tokens <= 0 || size_t(n_tokens) > std::vector<float>().max_size() / size_t(n_embd)) {
        audition_audio_f32_free(res_auds);
        return nullptr;
    }
    std::vector<float> output_buffer(size_t(n_embd) * n_tokens);
    
    if (!audition_audio_encode(ctx_audio, n_threads, res_auds, output_buffer.data(), output_buffer.size(), vulkan_mtx)) {
        LOG_ERR("%s: cannot encode audio, aborting\n", __func__);
        audition_audio_f32_free(res_auds);
        return NULL;
    }
    // printf("omni_audio_embed_make_with_bytes 4 :\n");
    auto result = (omni_embed*)malloc(sizeof(omni_embed));
    if (!result) {
        audition_audio_f32_free(res_auds);
        return nullptr;
    }
    result->embed = (float *)malloc(output_buffer.size() * sizeof(float));
    if (!result->embed) {
        free(result);
        audition_audio_f32_free(res_auds);
        LOG_ERR("%s: failed to allocate memory for audio embeddings\n", __func__);
        return NULL;
    }
    std::memcpy(result->embed, output_buffer.data(), output_buffer.size() * sizeof(float));
    result->n_pos = n_tokens;
    
    audition_audio_f32_free(res_auds);
    // printf("===audio embed tokens: %d %d\n", result->n_pos, ret.buf.size() / ret.n_len);
    return result;
}

static struct omni_embed * omni_audio_embed_make_with_filename(
        audition_ctx * ctx_audio, int n_threads, const std::string & audio_path, std::mutex * vulkan_mtx) {
    audition_audio_u8 audio{};
    if (!audition_read_binary_file(audio_path.c_str(), &audio.buf)) {
        LOG_ERR("%s: failed to read audio file %s\n", __func__, audio_path.c_str());
        return nullptr;
    }
    auto * embed = omni_audio_embed_make_with_bytes(ctx_audio, n_threads, &audio, vulkan_mtx);
    if (!embed) {
        LOG_ERR("%s: failed to preprocess audio file, %s\n", __func__, audio_path.c_str());
    }
    return embed;
}

struct omni_embed * omni_audio_embed_make_with_filename(audition_ctx * ctx, int n_threads, std::string audio_path) {
    return omni_audio_embed_make_with_filename(ctx, n_threads, audio_path, nullptr);
}

static struct omni_embed * omni_encode_audio_file_locked(
        struct omni_context * ctx_omni,
        int n_threads,
        const std::string & audio_path,
        const audition_audio_u8 * audio = nullptr) {
    if (!ctx_omni || !ctx_omni->ctx_audio) {
        return nullptr;
    }
    if (audio) {
        return omni_audio_embed_make_with_bytes(ctx_omni->ctx_audio, n_threads, audio, &ctx_omni->vulkan_mtx);
    }
    return omni_audio_embed_make_with_filename(ctx_omni->ctx_audio, n_threads, audio_path, &ctx_omni->vulkan_mtx);
}

//
// omni llm eval
//
static bool kv_cache_slide_window(struct omni_context* ctx_omni, common_params* params, int chunk_size,
                                  OmniPrefillFailure * failure,
                                  std::unique_lock<std::mutex> * llama_lock,
                                  std::optional<uint64_t> expected_generation) {
    if (ctx_omni->system_snapshot_restore_failed.load()) {
        return OmniPrefillFailure::fail(failure, "system_snapshot_restore_failed");
    }
    const int n_ctx = params->n_ctx;

    // The duplex pipeline reserves capacity before writing a whole unit.
    // Its nested evals must never restore a snapshot mid-unit or after sampling.
    if (ctx_omni->duplex_mode && ctx_omni->async && ctx_omni->duplex &&
        ctx_omni->system_prompt_initialized && omni_requires_snapshot_rollover(ctx_omni)) {
        return (int64_t) ctx_omni->n_past + chunk_size <= llama_n_ctx_seq(ctx_omni->ctx_llama) ||
               OmniPrefillFailure::fail(failure, "kv_capacity");
    }

    // ==================== 双工模式：按轮次边界智能清理 ====================
    if (ctx_omni->duplex_mode) {
        const int duplex_trigger = std::max(ctx_omni->n_keep, n_ctx - 2048);

        if (ctx_omni->n_past + chunk_size < duplex_trigger) {
            return true;
        }

        // defer：生成中 / TTS 忙 / 正在 SPEAK 时不滑窗，除非快要撞上 n_ctx 硬限制
        bool generating    = ctx_omni->text_streaming;
        bool tts_busy      = !ctx_omni->speek_done;
        bool mid_speak     = !ctx_omni->slide_last_was_listen.load();
        bool force_slide   = (ctx_omni->n_past + chunk_size >= n_ctx - 512);

        if (!force_slide && (generating || tts_busy || mid_speak)) {
            return true;
        }
        if (force_slide) {
            print_with_timestamp("⚠️ slide FORCE: n_past=%d approaching n_ctx=%d\n",
                                 ctx_omni->n_past, n_ctx);
        }

        // Hybrid GDN+Attention / M-RoPE models cannot shift KV via seq_add (asserts n_pos_per_embd==1)
        // and partial seq_rm desyncs recurrent state. Perform clean snapshot rollover instead.
        if (omni_requires_snapshot_rollover(ctx_omni)) {
            print_with_timestamp("⚠️ slide HYBRID ROLLOVER (duplex): n_past=%d, chunk=%d, n_ctx=%d\n",
                                 ctx_omni->n_past, chunk_size, n_ctx);
            return omni_restore_system_state_snapshot(
                ctx_omni, /*reset_tts_and_t2w=*/ true, failure, llama_lock, expected_generation);
        }

        const uint64_t expected_gen = expected_generation.value_or(ctx_omni->audio_generation.load());
        int old_n_past = ctx_omni->n_past;
        const std::vector<int> rounds = ctx_omni->round_start_positions;
        const int total_rounds = (int)rounds.size();

        print_with_timestamp("⚠️ slide TRIGGERED: n_past=%d, chunk=%d, trigger=%d, n_ctx=%d, n_keep=%d, rounds=%d\n",
                             ctx_omni->n_past, chunk_size, duplex_trigger, n_ctx,
                             ctx_omni->n_keep, total_rounds);

        if (total_rounds < 2) {
            // 轮次边界不足（一轮超长对话）：不做全量清空，尽量保留最近一段 KV。
            // 原行为是丢掉 [n_keep, n_past)，模型立刻失忆 → 连续长对话下触发后模型会
            // 陷入长时间 LISTEN / 彻底失控（case 3、case 4）。
            // 改为按 tail window 保留最近 target_keep_tokens，通过左移 KV 对齐位置。
            const int target_keep_tokens = std::max(n_ctx / 4, 2048);
            int keep_from = ctx_omni->n_past - target_keep_tokens;
            keep_from = std::max(keep_from, ctx_omni->n_keep);
            int n_discard = keep_from - ctx_omni->n_keep;

            if (n_discard <= 0) {
                print_with_timestamp("⚠️ slide skipped (rounds<2): nothing to discard (n_past=%d, target_keep=%d)\n",
                                     ctx_omni->n_past, target_keep_tokens);
            } else {
                if (ctx_omni->ctx_tts_llama) {
                    if (!omni_reset_speech_for_rollover(ctx_omni, llama_lock, 10000, expected_gen)) {
                        return OmniPrefillFailure::fail(failure, "speech_rollover_failed");
                    }
                    if (ctx_omni->session_stop_event.load(std::memory_order_acquire) ||
                        ctx_omni->generation_interrupted() ||
                        !omni_audio_current(ctx_omni, expected_gen) ||
                        !ctx_omni->ctx_llama) {
                        return OmniPrefillFailure::fail(failure, "interrupted");
                    }
                    old_n_past = ctx_omni->n_past;
                    if (keep_from > old_n_past || keep_from <= ctx_omni->n_keep) {
                        return true;
                    }
                    n_discard = keep_from - ctx_omni->n_keep;
                }
                {
                    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
                    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
                    if (mem) {
                        if (!llama_memory_seq_rm(mem, 0, ctx_omni->n_keep, keep_from)) {
                            return OmniPrefillFailure::fail(failure, "kv_seq_rm_failed");
                        }
                        llama_memory_seq_add(mem, 0, keep_from, ctx_omni->n_past, -n_discard);
                    } else {
                        return OmniPrefillFailure::fail(failure, "missing_kv_memory");
                    }
                    omni_speculative_shift_kv(ctx_omni, ctx_omni->n_keep, keep_from, old_n_past, -n_discard);
                }
                ctx_omni->n_past -= n_discard;
                // 没有可信的 round boundary 了，清空以避免后续按错位的 boundary 切割
                ctx_omni->round_start_positions.clear();
                print_with_timestamp("⚠️ slide DONE: rounds<2 tail-keep: n_past %d→%d, freed %d (kept last %d), TTS KV cleared\n",
                                     old_n_past, ctx_omni->n_past, n_discard, target_keep_tokens);
            }
        } else {
            // 保留约 n_ctx/4 的上下文，按 round boundary 对齐截断
            const int target_keep_tokens = std::max(n_ctx / 4, 2048);
            const int min_keep_from_pos  = ctx_omni->n_past - target_keep_tokens;

            int keep_from = rounds[total_rounds - 2];
            for (int i = 0; i <= total_rounds - 2; i++) {
                if (rounds[i] >= min_keep_from_pos) {
                    keep_from = rounds[i];
                    break;
                }
            }
            keep_from = std::max(keep_from, ctx_omni->n_keep);

            int n_discard = keep_from - ctx_omni->n_keep;

            if (n_discard <= 0) {
                print_with_timestamp("⚠️ slide: nothing to discard (keep_from=%d <= n_keep=%d)\n",
                                     keep_from, ctx_omni->n_keep);
            } else {
                if (ctx_omni->ctx_tts_llama) {
                    if (!omni_reset_speech_for_rollover(ctx_omni, llama_lock, 10000, expected_gen)) {
                        return OmniPrefillFailure::fail(failure, "speech_rollover_failed");
                    }
                    if (ctx_omni->session_stop_event.load(std::memory_order_acquire) ||
                        ctx_omni->generation_interrupted() ||
                        !omni_audio_current(ctx_omni, expected_gen) ||
                        !ctx_omni->ctx_llama) {
                        return OmniPrefillFailure::fail(failure, "interrupted");
                    }
                    old_n_past = ctx_omni->n_past;
                    if (keep_from > old_n_past || keep_from <= ctx_omni->n_keep) {
                        return true;
                    }
                    n_discard = keep_from - ctx_omni->n_keep;
                }
                {
                    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
                    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
                    if (mem) {
                        if (!llama_memory_seq_rm(mem, 0, ctx_omni->n_keep, keep_from)) {
                            return OmniPrefillFailure::fail(failure, "kv_seq_rm_failed");
                        }
                        llama_memory_seq_add(mem, 0, keep_from, ctx_omni->n_past, -n_discard);
                    } else {
                        return OmniPrefillFailure::fail(failure, "missing_kv_memory");
                    }
                    omni_speculative_shift_kv(ctx_omni, ctx_omni->n_keep, keep_from, old_n_past, -n_discard);
                }
                ctx_omni->n_past -= n_discard;

                std::vector<int> new_rounds;
                for (int rpos : ctx_omni->round_start_positions) {
                    if (rpos > keep_from) {
                        new_rounds.push_back(rpos - n_discard);
                    }
                }
                ctx_omni->round_start_positions = std::move(new_rounds);


                print_with_timestamp("⚠️ slide DONE: n_past %d→%d, freed %d, boundaries_kept=%d, TTS KV cleared\n",
                                     old_n_past, ctx_omni->n_past, n_discard,
                                     (int)ctx_omni->round_start_positions.size());
            }
        }
        return true;
    }

    // ==================== 非双工模式：原有滑窗逻辑 ====================
    if (ctx_omni->n_past + chunk_size < n_ctx) {
        return true;
    }

    if (omni_requires_snapshot_rollover(ctx_omni)) {
        print_with_timestamp("⚠️ slide HYBRID ROLLOVER (simplex): n_past=%d, chunk_size=%d, n_ctx=%d\n",
                             ctx_omni->n_past, chunk_size, n_ctx);
        return omni_restore_system_state_snapshot(ctx_omni, /*reset_tts_and_t2w=*/ true, failure);
    }
    
    print_with_timestamp("⚠️ KV Cache 滑动窗口触发: n_past=%d, chunk_size=%d, n_ctx=%d, n_keep=%d, 轮次数=%zu\n",
                         ctx_omni->n_past, chunk_size, n_ctx, ctx_omni->n_keep, 
                         ctx_omni->round_start_positions.size());
    
    int n_discard = 0;
    int delete_end_pos = ctx_omni->n_keep;
    
    if (ctx_omni->max_preserved_context > 0 && ctx_omni->round_start_positions.size() >= 1) {
        const auto& rounds = ctx_omni->round_start_positions;
        int cumulative_length = 0;
        int keep_from_round = rounds.size();
        int total_rounds = rounds.size();
        
        for (int i = total_rounds - 1; i >= 0; --i) {
            int round_start = (i == 0) ? ctx_omni->n_keep : rounds[i - 1];
            int round_end = rounds[i];
            int round_length = round_end - round_start;
            
            if (cumulative_length + round_length > ctx_omni->max_preserved_context) {
                break;
            }
            
            cumulative_length += round_length;
            keep_from_round = i;
        }
        
        if (keep_from_round >= total_rounds) {
            keep_from_round = total_rounds - 1;
        }
        
        int delete_start = ctx_omni->n_keep;
        delete_end_pos = (keep_from_round == 0) ? ctx_omni->n_keep : rounds[keep_from_round - 1];
        
        n_discard = std::max(0, delete_end_pos - delete_start);
    }

    if (n_discard == 0) {
        const int n_left = ctx_omni->n_past - ctx_omni->n_keep;
        n_discard = n_left / 2;
        delete_end_pos = ctx_omni->n_keep + n_discard;
        if (n_discard <= 0) {
            return true;
        }
    }

    {
        auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
        if (!mem || !llama_memory_seq_rm(mem, 0, ctx_omni->n_keep, delete_end_pos)) {
            return OmniPrefillFailure::fail(failure, "kv_seq_rm_failed");
        }
        llama_memory_seq_add(mem, 0, delete_end_pos, ctx_omni->n_past, -n_discard);
        std::vector<int> new_rounds;
        for (int pos : ctx_omni->round_start_positions) {
            if (pos >= delete_end_pos) {
                new_rounds.push_back(pos - n_discard);
            }
        }
        ctx_omni->round_start_positions = std::move(new_rounds);

        int old_n_past = ctx_omni->n_past;
        omni_speculative_shift_kv(ctx_omni, ctx_omni->n_keep, delete_end_pos, old_n_past, -n_discard);
        ctx_omni->n_past -= n_discard;
        print_with_timestamp("⚠️ KV Cache 滑动窗口完成: n_past %d→%d\n", old_n_past, ctx_omni->n_past);
    }
    return true;
}

static bool eval_tokens(struct omni_context* ctx_omni, common_params* params, std::vector<llama_token> tokens, int n_batch, int * n_past, bool get_emb = false,
                        OmniPrefillFailure * failure = nullptr) {
    int N = (int) tokens.size();
    if (!kv_cache_slide_window(ctx_omni, params, N, failure)) {
        return false;
    }

    const int n_pos_per_embd = omni_model_n_pos_per_embd(llama_get_model(ctx_omni->ctx_llama));
    if (n_pos_per_embd == 1) {
        ctx_omni->canvas_pos.pos = *n_past;
        ctx_omni->canvas_pos.text_pos = *n_past;
    } else if (*n_past == 0) {
        ctx_omni->canvas_pos = {0, 0};
    }

    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    for (int i = 0; i < N; i += n_batch) {
        if (i > 0) {
            htp_guard.yield_if_contended();
        }
        int n_eval = (int) tokens.size() - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        if (n_eval == 0)
            break;
        if (get_emb) {
            llama_set_embeddings(ctx_omni->ctx_llama, true);
        }
        // llama_batch_get_one 返回的 batch.pos 可能是 nullptr，需要手动设置
        llama_batch batch = llama_batch_get_one(&tokens[i], n_eval);
        std::vector<llama_pos> pos_vec;
        if (batch.pos == nullptr) {
            pos_vec.resize(n_eval);
            batch.pos = pos_vec.data();
        }
        const llama_pos base_pos = (n_pos_per_embd == 4) ? ctx_omni->canvas_pos.pos : *n_past;
        for (int j = 0; j < n_eval; j++) {
            batch.pos[j] = base_pos + j;
        }

        if (const int rc = llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval. token %d/%d (batch size %d, n_past %d)\n", __func__, i, N, n_batch, *n_past);
            if (get_emb) {
                llama_set_embeddings(ctx_omni->ctx_llama, false);
            }
            return OmniPrefillFailure::fail(failure, "decode_tokens", n_eval, rc);
        }
        if (get_emb) {
            llama_set_embeddings(ctx_omni->ctx_llama, false);
        }
        omni_speculative_process_tokens(ctx_omni, &tokens[i], batch.pos, n_eval, /*last_only_logits=*/true);
        *n_past += n_eval;
        ctx_omni->canvas_pos.pos      = base_pos + n_eval;
        ctx_omni->canvas_pos.text_pos += n_eval;
    }
    return true;
}

// 与 eval_tokens 类似，但会将每次 decode 的 hidden_state 保存并拼接到 hidden_states 中
// hidden_states 由函数内部分配空间，大小为 N * n_embd * sizeof(float)，调用者负责释放
static bool eval_tokens_with_hidden(struct omni_context* ctx_omni, common_params* params, std::vector<llama_token> tokens, int n_batch, int * n_past, float *& hidden_states) {
    int N = (int) tokens.size();
    if (N == 0) {
        hidden_states = nullptr;
        return true;
    }

    if (!kv_cache_slide_window(ctx_omni, params, N)) {
        return false;
    }

    const struct llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    const int n_embd = llama_model_n_embd(model);
    const int n_pos_per_embd = omni_model_n_pos_per_embd(model);
    if (n_pos_per_embd == 1) {
        ctx_omni->canvas_pos.pos = *n_past;
        ctx_omni->canvas_pos.text_pos = *n_past;
    } else if (*n_past == 0) {
        ctx_omni->canvas_pos = {0, 0};
    }

    // 在函数内部分配空间
    hidden_states = (float *)malloc((size_t) N * n_embd * sizeof(float));
    if (hidden_states == nullptr) {
        LOG_ERR("%s : failed to allocate memory for hidden_states\n", __func__);
        return false;
    }

    int tokens_processed = 0;

    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    for (int i = 0; i < N; i += n_batch) {
        if (i > 0) {
            htp_guard.yield_if_contended();
        }
        int n_eval = (int) tokens.size() - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        if (n_eval == 0)
            break;

        // 启用 embeddings 输出
        llama_set_embeddings(ctx_omni->ctx_llama, true);
        // llama_batch_get_one 返回的 batch.pos 可能是 nullptr，需要手动设置
        llama_batch batch = llama_batch_get_one(&tokens[i], n_eval);
        std::vector<llama_pos> pos_vec;
        if (batch.pos == nullptr) {
            pos_vec.resize(n_eval);
            batch.pos = pos_vec.data();
        }
        const llama_pos base_pos = (n_pos_per_embd == 4) ? ctx_omni->canvas_pos.pos : *n_past;
        for (int j = 0; j < n_eval; j++) {
            batch.pos[j] = base_pos + j;
        }

        if (llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval. token %d/%d (batch size %d, n_past %d)\n", __func__, i, N, n_batch, *n_past);
            llama_set_embeddings(ctx_omni->ctx_llama, false);
            free(hidden_states);
            hidden_states = nullptr;
            return false;
        }

        // 获取当前 batch 的 embeddings 并复制到 hidden_states
        float * emb = llama_get_embeddings(ctx_omni->ctx_llama);
        if (emb != nullptr) {
            // 将当前 batch 的 embeddings 复制到 hidden_states 的对应位置
            memcpy(hidden_states + (size_t) tokens_processed * n_embd, emb, (size_t) n_eval * n_embd * sizeof(float));
        }

        llama_set_embeddings(ctx_omni->ctx_llama, false);

        omni_speculative_process_tokens(ctx_omni, &tokens[i], batch.pos, n_eval, /*last_only_logits=*/false);
        *n_past += n_eval;
        ctx_omni->canvas_pos.pos      = base_pos + n_eval;
        ctx_omni->canvas_pos.text_pos += n_eval;
        tokens_processed += n_eval;
    }
    return true;
}

static bool eval_id(struct omni_context * ctx_omni, common_params* params, int id, int * n_past) {
    std::vector<llama_token> tokens;
    tokens.push_back(id);
    return eval_tokens(ctx_omni, params, tokens, 1, n_past);
}

static bool eval_id_with_hidden(struct omni_context * ctx_omni, common_params* params, int id, int * n_past, float *& hidden_states) {
    std::vector<llama_token> tokens;
    tokens.push_back(id);
    return eval_tokens_with_hidden(ctx_omni, params, tokens, 1, n_past, hidden_states);
}

static bool eval_string(struct omni_context * ctx_omni, common_params* params, const char* str, int n_batch, int * n_past, bool add_bos, bool get_emb = false,
                        OmniPrefillFailure * failure = nullptr) {
    std::string              str2     = str;
    std::vector<llama_token> embd_inp = common_tokenize(ctx_omni->ctx_llama, str2, add_bos, true);
    return eval_tokens(ctx_omni, params, embd_inp, n_batch, n_past, get_emb, failure);
}

static bool eval_string_with_hidden(struct omni_context * ctx_omni, common_params* params, const char* str, int n_batch, int * n_past, bool add_bos, float *& hidden_states) {
    std::string              str2     = str;
    std::vector<llama_token> embd_inp = common_tokenize(ctx_omni->ctx_llama, str2, add_bos, true);
    return eval_tokens_with_hidden(ctx_omni, params, embd_inp, n_batch, n_past, hidden_states);
}

static const char * sample(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past) {
    llama_token id = -1;
    {
        auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
        id = common_sampler_sample(smpl, ctx_omni->ctx_llama, -1);
        common_sampler_accept(smpl, id, true);
    }
    static std::string ret;
    if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)), id)) {
        ret = "</s>";
    } else {
        ret = common_token_to_piece(ctx_omni->ctx_llama, id);
    }
    eval_id(ctx_omni, params, id, n_past);
    return ret.c_str();
}

static const char * sample_with_hidden(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past, float *& hidden_states) {
    llama_token id = -1;
    {
        auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
        id = common_sampler_sample(smpl, ctx_omni->ctx_llama, -1);
        common_sampler_accept(smpl, id, true);
    }
    static std::string ret;
    if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)), id)) {
        ret = "</s>";
    } else {
        ret = common_token_to_piece(ctx_omni->ctx_llama, id);
    }
    return eval_id_with_hidden(ctx_omni, params, id, n_past, hidden_states) ? ret.c_str() : nullptr;
}

static const char * llama_loop(struct omni_context * ctx_omni, common_params *params, struct common_sampler * smpl, int &n_past) {
    const char * tmp = sample(smpl, ctx_omni, params, &n_past);
    return tmp;
}

// 修改sample_with_hidden来返回token ID（通过引用参数）
// 🔧 [双工模式] 支持 listen_prob_scale 参数，增加 <|listen|> 的采样概率
// 🔧 [双工模式] 支持 forbidden_token_ids，禁止采样 <|tts_pad|> 等 token
static llama_token sample_omni_token(common_sampler * smpl, omni_context * ctx_omni, int decode_step_idx) {
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
    float * logits = llama_get_logits_ith(ctx_omni->ctx_llama, -1);

    llama_token id = -1;
    bool use_binary_ls_step0 = false;

    // 🔧 [双工模式] 在采样前调整 logits
    if (ctx_omni->duplex_mode && logits != nullptr) {
        if (ctx_omni->ls_binary_mode &&
            ctx_omni->special_token_listen >= 0 &&
            ctx_omni->special_token_speak >= 0 &&
            decode_step_idx == 0) {
            const float logit_listen = logits[ctx_omni->special_token_listen];
            const float logit_speak  = logits[ctx_omni->special_token_speak];
            const bool mid_turn_locked = !ctx_omni->current_turn_ended.load(std::memory_order_acquire);
            const bool interrupted     = ctx_omni->generation_interrupted();
            const bool choose_speak = omni_binary_listen_speak_decide(
                logit_listen, logit_speak, ctx_omni->ls_speak_threshold,
                mid_turn_locked, interrupted);
            id = choose_speak ? ctx_omni->special_token_speak : ctx_omni->special_token_listen;
            if (choose_speak) {
                ctx_omni->current_turn_ended = false;
            }
            use_binary_ls_step0 = true;
        }
        omni_apply_duplex_step_logit_masks(ctx_omni, logits, decode_step_idx);
    }

    // 🔧 [Length Penalty] 调整 EOS token 的 logit 值（单工模式）
    if (!ctx_omni->duplex_mode && ctx_omni->length_penalty != 1.0f && ctx_omni->special_token_tts_eos >= 0) {
        if (logits != nullptr) {
            float eos_logit = logits[ctx_omni->special_token_tts_eos];
            if (eos_logit > 0) {
                logits[ctx_omni->special_token_tts_eos] = eos_logit / ctx_omni->length_penalty;
            } else {
                logits[ctx_omni->special_token_tts_eos] = eos_logit * ctx_omni->length_penalty;
            }
        }
    }

    if (!use_binary_ls_step0) {
        id = common_sampler_sample(smpl, ctx_omni->ctx_llama, -1);
    }
    common_sampler_accept(smpl, id, true);
    return id;
}

static const char * sample_with_hidden_and_token(
        common_sampler * smpl, omni_context * ctx_omni, common_params * params,
        int * n_past, float *& hidden_states, llama_token & token_id, int decode_step_idx) {
    const llama_token id = token_id = sample_omni_token(smpl, ctx_omni, decode_step_idx);
    static std::string ret;
    if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)), id)) {
        ret = "</s>";
    } else {
        ret = common_token_to_piece(ctx_omni->ctx_llama, id);
    }
    return eval_id_with_hidden(ctx_omni, params, id, n_past, hidden_states) ? ret.c_str() : nullptr;
}

static const char * llama_loop_with_hidden(struct omni_context * ctx_omni, common_params *params, struct common_sampler * smpl, int &n_past, float *& hidden_states) {
    llama_token dummy_token;
    const char * tmp = sample_with_hidden_and_token(smpl, ctx_omni, params, &n_past, hidden_states, dummy_token, -1);
    return tmp;
}

// 新增：返回token ID的版本
static const char * llama_loop_with_hidden_and_token(struct omni_context * ctx_omni, common_params *params, struct common_sampler * smpl, int &n_past, float *& hidden_states, llama_token & token_id, int decode_step_idx = -1) {
    const char * tmp = sample_with_hidden_and_token(smpl, ctx_omni, params, &n_past, hidden_states, token_id, decode_step_idx);
    return tmp;
}

//
// TTS specific helper functions
//

// Helper function to get RNG from sampler chain for multinomial sampling
// Uses common_sampler_get_rng() from common/sampling.cpp
// This ensures audio_bos sampling uses the same RNG as non-audio_bos sampling
static std::mt19937* get_sampler_rng(struct common_sampler * smpl) {
    void* rng_ptr = common_sampler_get_rng(smpl);
    return static_cast<std::mt19937*>(rng_ptr);
}

// ==============================================================================
// Projector Semantic 实现 (精度验证版本)
// 使用 ggml 后端进行计算，支持 CUDA 加速
// forward(x): relu(linear1(x)) -> linear2
// ==============================================================================
bool projector_init(projector_model & model, const std::string & fname, bool use_cuda) {
    ggml_context * ctx_meta_raw = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta_raw,
    };

    const gguf_context_ptr ctx_gguf(gguf_init_from_file(fname.c_str(), params));
    const ggml_context_ptr ctx_meta(ctx_meta_raw);
    if (!ctx_gguf || !ctx_meta) {
        LOG_ERR("Projector: failed to open '%s'\n", fname.c_str());
        return false;
    }

#ifdef GGML_USE_CUDA
    if (use_cuda) {
        model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, NULL);
        if (!model.backend) {
            model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        }
    } else {
        model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    }
#else
    (void)use_cuda;
    model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
#endif

    if (!model.backend) {
        LOG_ERR("Projector: failed to init backend\n");
        return false;
    }

    model.buf_type = ggml_backend_get_default_buffer_type(model.backend);

    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    size_t ctx_size = ggml_tensor_overhead() * 8;
    struct ggml_init_params ctx_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    model.ctx_w = ggml_init(ctx_params);

    auto match_name = [](const char * name, const char * suffix) -> bool {
        if (strcmp(name, suffix) == 0) return true;
        std::string pref1 = std::string("projector_semantic.") + suffix;
        if (strcmp(name, pref1.c_str()) == 0) return true;
        std::string pref2 = std::string("tts.projector_semantic.") + suffix;
        return strcmp(name, pref2.c_str()) == 0;
    };

    std::vector<std::pair<int64_t, struct ggml_tensor *>> matched_tensors;
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
        enum ggml_type type = gguf_get_tensor_type(ctx_gguf.get(), i);
        struct ggml_tensor * meta_t = ggml_get_tensor(ctx_meta.get(), name);
        if (!meta_t) continue;

        struct ggml_tensor * tensor = nullptr;
        if (match_name(name, "linear1.weight")) {
            const int64_t in_dim  = meta_t->ne[0];
            const int64_t out_dim = meta_t->ne[1];
            tensor = ggml_new_tensor_2d(model.ctx_w, type, in_dim, out_dim);
            model.layer.linear1_weight = tensor;
            model.hparams.in_dim  = (int32_t) in_dim;
            model.hparams.out_dim = (int32_t) out_dim;
        } else if (match_name(name, "linear1.bias")) {
            tensor = ggml_new_tensor_1d(model.ctx_w, type, meta_t->ne[0]);
            model.layer.linear1_bias = tensor;
        } else if (match_name(name, "linear2.weight")) {
            tensor = ggml_new_tensor_2d(model.ctx_w, type, meta_t->ne[0], meta_t->ne[1]);
            model.layer.linear2_weight = tensor;
        } else if (match_name(name, "linear2.bias")) {
            tensor = ggml_new_tensor_1d(model.ctx_w, type, meta_t->ne[0]);
            model.layer.linear2_bias = tensor;
        } else {
            continue;
        }

        if (tensor) {
            ggml_set_name(tensor, name);
            matched_tensors.emplace_back(i, tensor);
        }
    }

    if (!model.layer.linear1_weight || !model.layer.linear1_bias ||
        !model.layer.linear2_weight || !model.layer.linear2_bias) {
        LOG_ERR("Projector: missing required linear1/linear2 tensors in '%s'\n", fname.c_str());
        projector_free(model);
        return false;
    }

    model.buf_w = ggml_backend_alloc_ctx_tensors(model.ctx_w, model.backend);
    if (!model.buf_w) {
        LOG_ERR("Projector: failed to allocate backend buffer\n");
        projector_free(model);
        return false;
    }

    const std::unique_ptr<FILE, decltype(&fclose)> f(fopen(fname.c_str(), "rb"), fclose);
    if (!f) {
        LOG_ERR("Projector: failed to open file for reading\n");
        projector_free(model);
        return false;
    }

    for (const auto & item : matched_tensors) {
        const int64_t i = item.first;
        struct ggml_tensor * tensor = item.second;
        const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);

        size_t offset = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), i);
        fseek(f.get(), (long) offset, SEEK_SET);

        size_t tensor_size = ggml_nbytes(tensor);
        const std::unique_ptr<void, decltype(&free)> data(malloc(tensor_size), free);
        if (!data || fread(data.get(), 1, tensor_size, f.get()) != tensor_size) {
            LOG_ERR("Projector: failed to read tensor %s\n", name);
            projector_free(model);
            return false;
        }

        ggml_backend_tensor_set(tensor, data.get(), 0, tensor_size);
    }

    model.initialized = true;
    LOG_INF("Projector: initialized from '%s' (in_dim=%d, out_dim=%d)\n",
            fname.c_str(), model.hparams.in_dim, model.hparams.out_dim);
    return true;
}

void projector_free(projector_model & model) {
    if (model.ctx_w) ggml_free(model.ctx_w);
    if (model.buf_w) ggml_backend_buffer_free(model.buf_w);
    if (model.backend) ggml_backend_free(model.backend);
    model.ctx_w = nullptr;
    model.buf_w = nullptr;
    model.backend = nullptr;
    model.initialized = false;
}

static struct ggml_cgraph * projector_build_graph(projector_model & model, struct ggml_context * ctx, struct ggml_tensor * input) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    
    // linear1 + relu
    struct ggml_tensor * hidden = ggml_mul_mat(ctx, model.layer.linear1_weight, input);
    hidden = ggml_add(ctx, hidden, model.layer.linear1_bias);
    hidden = ggml_relu(ctx, hidden);
    
    // linear2
    struct ggml_tensor * output = ggml_mul_mat(ctx, model.layer.linear2_weight, hidden);
    output = ggml_add(ctx, output, model.layer.linear2_bias);
    
    ggml_build_forward_expand(gf, output);
    return gf;
}

std::vector<float> projector_forward(projector_model & model, const float * input_data, int n_tokens) {
    const int in_dim = model.hparams.in_dim;
    const int out_dim = model.hparams.out_dim;
    
    // 🔧 [安全检查] 验证参数
    if (n_tokens <= 0 || n_tokens > 10000) {
        LOG_ERR("projector_forward: invalid n_tokens=%d\n", n_tokens);
        return {};
    }
    if (in_dim <= 0 || in_dim > 10000 || out_dim <= 0 || out_dim > 10000) {
        LOG_ERR("projector_forward: invalid dimensions in_dim=%d, out_dim=%d\n", in_dim, out_dim);
        return {};
    }
    
    size_t ctx_size = ggml_tensor_overhead() * 10 + ggml_graph_overhead();
    struct ggml_init_params params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(params);
    
    struct ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_dim, n_tokens);
    ggml_set_name(input, "input");
    ggml_set_input(input);
    
    struct ggml_cgraph * gf = projector_build_graph(model, ctx, input);
    
    ggml_backend_buffer_t buf_compute = ggml_backend_alloc_ctx_tensors(ctx, model.backend);
    if (!buf_compute) {
        LOG_ERR("Projector: failed to allocate compute buffer\n");
        ggml_free(ctx);
        return {};
    }
    
    ggml_backend_tensor_set(input, input_data, 0, n_tokens * in_dim * sizeof(float));
    
    enum ggml_status status = ggml_backend_graph_compute(model.backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("Projector: graph compute failed with status %d\n", (int)status);
        ggml_backend_buffer_free(buf_compute);
        ggml_free(ctx);
        return {};
    }
    
    struct ggml_tensor * output = ggml_graph_node(gf, ggml_graph_n_nodes(gf) - 1);
    std::vector<float> result(n_tokens * out_dim);
    ggml_backend_tensor_get(output, result.data(), 0, n_tokens * out_dim * sizeof(float));
    
    ggml_backend_buffer_free(buf_compute);
    ggml_free(ctx);
    
    return result;
}
// ==============================================================================

static void tts_weights_free(struct omni_context * ctx_omni) {
    float ** weights[] = {
        &ctx_omni->emb_code_weight,
        &ctx_omni->emb_text_weight,
        &ctx_omni->projector_semantic_linear1_weight,
        &ctx_omni->projector_semantic_linear1_bias,
        &ctx_omni->projector_semantic_linear2_weight,
        &ctx_omni->projector_semantic_linear2_bias,
        &ctx_omni->head_code_weight,
    };
    for (float ** weight : weights) {
        free(*weight);
        *weight = nullptr;
    }
    free(ctx_omni->head_code_weight_f16);
    ctx_omni->head_code_weight_f16 = nullptr;
    free(ctx_omni->emb_text_weight_f16_owned);
#if !defined(_WIN32)
    if (ctx_omni->emb_text_mmap_size != 0) {
        munmap(ctx_omni->emb_text_mmap_addr, ctx_omni->emb_text_mmap_size);
    }
#endif
    ctx_omni->emb_text_weight_f16 = nullptr;
    ctx_omni->emb_text_weight_f16_owned = nullptr;
    ctx_omni->emb_text_mmap_addr = nullptr;
    ctx_omni->emb_text_mmap_size = 0;
}

// Load TTS weights from GGUF file.
static bool load_tts_weights(
        omni_context * ctx_omni, const char * tts_model_path, const std::shared_future<int> * target_width) {
    std::unique_ptr<FILE, decltype(&fclose)> file(ggml_fopen(tts_model_path, "rb"), fclose);
    if (!file) {
        LOG_ERR("TTS: failed to open GGUF file: %s\n", tts_model_path);
        return false;
    }

    // Parse metadata and read tensor data through the same open file.
    struct ggml_context * ctx_meta_raw = nullptr;
    const struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta_raw,
    };
    const gguf_context_ptr gguf(gguf_init_from_file_ptr(file.get(), params));
    const ggml_context_ptr ctx_meta(ctx_meta_raw);
    if (!gguf || !ctx_meta) {
        LOG_ERR("TTS: failed to load GGUF metadata: %s\n", tts_model_path);
        return false;
    }
    const gguf_context * ctx_gguf = gguf.get();

#if defined(_WIN32)
    const auto seek = _fseeki64;
    const auto tell = _ftelli64;
#else
    const auto seek = fseeko;
    const auto tell = ftello;
#endif
    if (seek(file.get(), 0, SEEK_END) != 0) {
        LOG_ERR("TTS: failed to seek GGUF file: %s\n", tts_model_path);
        return false;
    }
    const auto file_size = tell(file.get());
    if (file_size < 0) {
        LOG_ERR("TTS: failed to determine GGUF file size: %s\n", tts_model_path);
        return false;
    }

    // Roll back any weights loaded before a later tensor fails to load.
    std::unique_ptr<omni_context, decltype(&tts_weights_free)> weights(ctx_omni, tts_weights_free);

    auto tensor_slice = [&](const ggml_tensor * tensor, size_t & offset, size_t & size) {
        const int64_t tid = gguf_find_tensor(ctx_gguf, tensor->name);
        const size_t data_offset = gguf_get_data_offset(ctx_gguf);
        const size_t tensor_offset = gguf_get_tensor_offset(ctx_gguf, tid);
        size = gguf_get_tensor_size(ctx_gguf, tid);
        if (data_offset > (uint64_t) file_size || tensor_offset > (uint64_t) file_size - data_offset ||
            tensor_offset > SIZE_MAX - data_offset ||
            size > (uint64_t) file_size - data_offset - tensor_offset) {
            LOG_ERR("TTS: tensor %s extends past the end of the GGUF file\n", tensor->name);
            return false;
        }
        offset = data_offset + tensor_offset;
        return true;
    };

    auto read_tensor = [&](const ggml_tensor * tensor, size_t offset, size_t size, void * dst) {
        if (seek(file.get(), offset, SEEK_SET) != 0 || fread(dst, 1, size, file.get()) != size) {
            LOG_ERR("TTS: failed to read tensor %s\n", tensor->name);
            return false;
        }
        return true;
    };

    auto read_f32 = [&](const ggml_tensor * tensor, float *& dst) {
        size_t offset;
        size_t size;
        if (!tensor_slice(tensor, offset, size)) {
            return false;
        }
        const int64_t n = ggml_nelements(tensor);
        if (n <= 0 || (uint64_t) n > SIZE_MAX / sizeof(float)) {
            LOG_ERR("TTS: invalid element count for tensor %s\n", tensor->name);
            return false;
        }
        dst = (float *) malloc((size_t) n * sizeof(float));
        if (!dst) {
            LOG_ERR("TTS: failed to allocate tensor %s\n", tensor->name);
            return false;
        }
        if (tensor->type == GGML_TYPE_F32) {
            return read_tensor(tensor, offset, size, dst);
        }

        const auto * traits = ggml_get_type_traits(tensor->type);
        if (!traits || !traits->to_float) {
            LOG_ERR("TTS: no to_float converter for tensor %s (type %d)\n", tensor->name, (int) tensor->type);
            return false;
        }
        const std::unique_ptr<void, decltype(&free)> data(malloc(size), free);
        if (!data) {
            LOG_ERR("TTS: failed to allocate read buffer for tensor %s\n", tensor->name);
            return false;
        }
        if (!read_tensor(tensor, offset, size, data.get())) {
            return false;
        }
        traits->to_float(data.get(), dst, n);
        return true;
    };

    auto read_emb_text_f16 = [&](const ggml_tensor * tensor) {
        size_t offset;
        size_t size;
        if (!tensor_slice(tensor, offset, size)) {
            return false;
        }
#if !defined(_WIN32)
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size > 0 && offset % alignof(ggml_fp16_t) == 0) {
            const size_t delta = offset % (size_t) page_size;
            if (size <= SIZE_MAX - delta) {
                const size_t map_size = delta + size;
                void * addr = mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fileno(file.get()), offset - delta);
                if (addr != MAP_FAILED) {
                    ctx_omni->emb_text_mmap_addr = addr;
                    ctx_omni->emb_text_mmap_size = map_size;
                    ctx_omni->emb_text_weight_f16 = reinterpret_cast<const ggml_fp16_t *>((const char *) addr + delta);
                    return true;
                }
            }
        }
#endif
        auto * data = (ggml_fp16_t *) malloc(size);
        if (!data) {
            LOG_ERR("TTS: failed to allocate tensor %s\n", tensor->name);
            return false;
        }
        ctx_omni->emb_text_weight_f16_owned = data;
        if (!read_tensor(tensor, offset, size, data)) {
            return false;
        }
        ctx_omni->emb_text_weight_f16 = data;
        return true;
    };

    auto transpose = [](float *& data, int64_t rows, int64_t cols) {
        auto * transposed = (float *) malloc((size_t) rows * (size_t) cols * sizeof(float));
        if (!transposed) {
            LOG_ERR("TTS: failed to allocate transposed weights\n");
            return false;
        }
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < cols; ++col) {
                transposed[col * rows + row] = data[row * cols + col];
            }
        }
        free(data);
        data = transposed;
        return true;
    };

    auto read_kv_int = [&](const char * key, int & out_val) -> bool {
        const int64_t kid = gguf_find_key(ctx_gguf, key);
        if (kid < 0) return false;
        const enum gguf_type kt = gguf_get_kv_type(ctx_gguf, kid);
        if (kt == GGUF_TYPE_UINT32) {
            out_val = (int) gguf_get_val_u32(ctx_gguf, kid);
            return true;
        }
        if (kt == GGUF_TYPE_INT32) {
            out_val = (int) gguf_get_val_i32(ctx_gguf, kid);
            return true;
        }
        if (kt == GGUF_TYPE_UINT64) {
            out_val = (int) gguf_get_val_u64(ctx_gguf, kid);
            return true;
        }
        if (kt == GGUF_TYPE_INT64) {
            out_val = (int) gguf_get_val_i64(ctx_gguf, kid);
            return true;
        }
        return false;
    };

    auto read_kv_str = [&](const char * key) -> std::string {
        const int64_t kid = gguf_find_key(ctx_gguf, key);
        if (kid < 0 || gguf_get_kv_type(ctx_gguf, kid) != GGUF_TYPE_STRING) {
            return {};
        }
        const char * s = gguf_get_val_str(ctx_gguf, kid);
        return s ? std::string(s) : std::string();
    };

    auto find_tts_tensor = [&](const char * base_name) -> struct ggml_tensor * {
        if (gguf_find_tensor(ctx_gguf, base_name) >= 0) {
            return ggml_get_tensor(ctx_meta.get(), base_name);
        }
        std::string prefixed = std::string("tts.") + base_name;
        if (gguf_find_tensor(ctx_gguf, prefixed.c_str()) >= 0) {
            return ggml_get_tensor(ctx_meta.get(), prefixed.c_str());
        }
        return nullptr;
    };

    int kv_llm_hidden_size   = 0;
    int kv_audio_bos_id      = -1;
    int kv_text_eos_id       = -1;
    int kv_num_text_tokens   = 0;
    int kv_num_audio_tokens  = 0;
    read_kv_int("minicpmtts.llm_hidden_size", kv_llm_hidden_size);
    read_kv_int("minicpmtts.audio_bos_token_id", kv_audio_bos_id);
    read_kv_int("minicpmtts.text_eos_token_id", kv_text_eos_id);
    read_kv_int("minicpmtts.num_text_tokens", kv_num_text_tokens);
    read_kv_int("minicpmtts.num_audio_tokens", kv_num_audio_tokens);
    const std::string kv_head_code_layout = read_kv_str("minicpmtts.head_code_layout");

    // Load emb_code.0.weight: (num_audio_tokens=6562, hidden_size=768)
    struct ggml_tensor * emb_code_tensor = find_tts_tensor("emb_code.0.weight");
    if (emb_code_tensor) {
        int64_t dim0 = emb_code_tensor->ne[0];
        int64_t dim1 = emb_code_tensor->ne[1];

        int64_t expected_num_audio_tokens = kv_num_audio_tokens > 0 ? kv_num_audio_tokens : 6562;
        int64_t num_audio_tokens = 0;
        int64_t hidden_size = 0;

        if (ggml_n_dims(emb_code_tensor) > 2 || dim0 <= 0 || dim1 <= 0 || dim0 > INT_MAX || dim1 > INT_MAX) {
            LOG_ERR("TTS: emb_code.0.weight has invalid shape [%ld, %ld]\n", (long) dim0, (long) dim1);
            return false;
        }
        if (dim1 == expected_num_audio_tokens) {
            hidden_size = dim0;
            num_audio_tokens = dim1;
        } else if (dim0 == expected_num_audio_tokens) {
            num_audio_tokens = dim0;
            hidden_size = dim1;
        } else {
            hidden_size = std::min(dim0, dim1);
            num_audio_tokens = std::max(dim0, dim1);
        }

        if (!read_f32(emb_code_tensor, ctx_omni->emb_code_weight)) {
            return false;
        }

        ctx_omni->emb_code_vocab_size = (int) num_audio_tokens;
        ctx_omni->emb_code_hidden_size = (int) hidden_size;
        ctx_omni->emb_code_stored_as_transposed = false;
    } else {
        LOG_ERR("TTS: Tensor emb_code.0.weight not found in GGUF file (this is OK if using token IDs)\n");
    }

    // Load emb_text.weight: dynamic vocab_size (e.g. 248144 for o5.5, 152064 for o4.5) and hidden_size (768)
    struct ggml_tensor * emb_text_tensor = find_tts_tensor("emb_text.weight");
    if (emb_text_tensor) {
        int64_t dim0 = emb_text_tensor->ne[0];
        int64_t dim1 = emb_text_tensor->ne[1];

        if (ggml_n_dims(emb_text_tensor) > 2 || dim0 <= 0 || dim1 <= 0 || dim0 > INT_MAX || dim1 > INT_MAX) {
            LOG_ERR("TTS: emb_text.weight has invalid shape [%ld, %ld]\n", (long) dim0, (long) dim1);
            return false;
        }

        // In GGML row-major layout: ne[0] = hidden_size (innermost), ne[1] = vocab_size (outer)
        if (dim0 > dim1) {
            LOG_ERR("TTS: emb_text.weight has unexpected transposed GGML shape [%ld, %ld]\n",
                    (long) dim0, (long) dim1);
            return false;
        }

        const int64_t hidden_size = dim0;
        const int64_t vocab_size  = dim1;
        if (kv_num_text_tokens > 0 && kv_num_text_tokens != vocab_size) {
            LOG_WRN("TTS: emb_text.weight vocab=%ld differs from minicpmtts.num_text_tokens=%d, using tensor dim\n",
                    (long) vocab_size, kv_num_text_tokens);
        }

        const bool loaded = emb_text_tensor->type == GGML_TYPE_F16
            ? read_emb_text_f16(emb_text_tensor)
            : read_f32(emb_text_tensor, ctx_omni->emb_text_weight);
        if (!loaded) {
            return false;
        }

        ctx_omni->emb_text_vocab_size     = (int) vocab_size;
        ctx_omni->tts_emb_text_vocab_size = (int) vocab_size;
        ctx_omni->emb_text_hidden_size    = (int) hidden_size;

        // Resolve TTS audio_bos and text_eos token IDs dynamically
        const bool is_o55_vocab = (ctx_omni->tts_emb_text_vocab_size > 200000);
        ctx_omni->tts_audio_bos_token_id = (kv_audio_bos_id >= 0) ? kv_audio_bos_id : (is_o55_vocab ? 248100 : 151687);
        ctx_omni->tts_text_eos_token_id  = (kv_text_eos_id  >= 0) ? kv_text_eos_id  : (is_o55_vocab ? 248101 : 151692);
        print_with_timestamp("TTS: emb_text loaded (vocab=%d, hidden=%d, audio_bos=%d, text_eos=%d)\n",
                             ctx_omni->tts_emb_text_vocab_size, ctx_omni->emb_text_hidden_size,
                             ctx_omni->tts_audio_bos_token_id, ctx_omni->tts_text_eos_token_id);
    } else {
        LOG_ERR("TTS: Tensor emb_text.weight not found in GGUF file\n");
        return false;
    }

    // Load projector_semantic weights dynamically (in_dim=2048 for o5.5, 4096 for o4.5; out_dim=768)
    const char * projector_names[] = {
        "projector_semantic.linear1.weight",
        "projector_semantic.linear1.bias",
        "projector_semantic.linear2.weight",
        "projector_semantic.linear2.bias"
    };

    float ** projector_ptrs[] = {
        &ctx_omni->projector_semantic_linear1_weight,
        &ctx_omni->projector_semantic_linear1_bias,
        &ctx_omni->projector_semantic_linear2_weight,
        &ctx_omni->projector_semantic_linear2_bias
    };

    struct ggml_tensor * l1_w_t = find_tts_tensor(projector_names[0]);
    struct ggml_tensor * l1_b_t = find_tts_tensor(projector_names[1]);
    int64_t proj_out_dim = l1_b_t ? l1_b_t->ne[0] : (int64_t) ctx_omni->emb_text_hidden_size;
    if (proj_out_dim <= 0) proj_out_dim = 768;

    int64_t proj_in_dim = kv_llm_hidden_size > 0 ? (int64_t) kv_llm_hidden_size : 0;
    if (l1_w_t) {
        if (l1_w_t->ne[1] == proj_out_dim) {
            proj_in_dim = l1_w_t->ne[0];
        } else if (l1_w_t->ne[0] == proj_out_dim) {
            proj_in_dim = l1_w_t->ne[1];
        } else if (proj_in_dim <= 0) {
            proj_in_dim = l1_w_t->ne[0];
        }
    }
    if (proj_in_dim <= 0) {
        // Bundles normally supply the dimension in GGUF metadata or in the
        // projector weights. Wait for the target only for legacy sidecars.
        const int width = target_width ? target_width->get() : ctx_omni->llm_n_embd;
        proj_in_dim = width > 0 ? width : 4096;
    }

    int64_t expected_shapes_pytorch[][2] = {
        {proj_out_dim, proj_in_dim},   // linear1.weight: (out_features, in_features)
        {proj_out_dim, 0},             // linear1.bias (1D)
        {proj_out_dim, proj_out_dim},  // linear2.weight: (out_features, out_features)
        {proj_out_dim, 0}              // linear2.bias (1D)
    };

    int64_t expected_shapes_transposed[][2] = {
        {proj_in_dim, proj_out_dim},   // linear1.weight: (in_features, out_features)
        {proj_out_dim, 0},             // linear1.bias (1D)
        {proj_out_dim, proj_out_dim},  // linear2.weight: square
        {proj_out_dim, 0}              // linear2.bias (1D)
    };

    for (int i = 0; i < 4; i++) {
        const ggml_tensor * tensor = find_tts_tensor(projector_names[i]);
        if (!tensor) {
            LOG_ERR("TTS: Tensor %s not found in GGUF file\n", projector_names[i]);
            return false;
        }

        const int64_t dim0 = tensor->ne[0];
        const int64_t dim1 = ggml_n_dims(tensor) > 1 ? tensor->ne[1] : 0;
        const bool is_pytorch_shape = dim0 == expected_shapes_pytorch[i][0] &&
                                      dim1 == expected_shapes_pytorch[i][1];
        const bool is_transposed_shape = dim0 == expected_shapes_transposed[i][0] &&
                                         dim1 == expected_shapes_transposed[i][1];
        if (ggml_n_dims(tensor) > 2 || (!is_pytorch_shape && !is_transposed_shape)) {
            LOG_ERR("TTS: %s has unexpected shape [%ld, %ld]\n", projector_names[i], (long) dim0, (long) dim1);
            return false;
        }
        if (!read_f32(tensor, *projector_ptrs[i])) {
            return false;
        }
        const bool need_transpose = i % 2 == 0 && is_pytorch_shape &&
                                    (!is_transposed_shape || (i == 0 && proj_in_dim == proj_out_dim));
        if (need_transpose && !transpose(*projector_ptrs[i], expected_shapes_pytorch[i][0], expected_shapes_pytorch[i][1])) {
            return false;
        }
    }

    ctx_omni->projector_semantic_input_dim  = (int) proj_in_dim;
    ctx_omni->projector_semantic_output_dim = (int) proj_out_dim;
    print_with_timestamp("TTS: projector_semantic loaded (in_dim=%d, out_dim=%d)\n",
                         ctx_omni->projector_semantic_input_dim, ctx_omni->projector_semantic_output_dim);

    // Load head_code.0.weight: target in-memory layout is row-major [num_audio_tokens, hidden_size]
    struct ggml_tensor * head_code_tensor = find_tts_tensor("head_code.0.weight");
    if (head_code_tensor) {
        int64_t dim0 = head_code_tensor->ne[0];
        int64_t dim1 = (ggml_n_dims(head_code_tensor) > 1) ? head_code_tensor->ne[1] : 0;

        int64_t expected_hidden_size = ctx_omni->emb_text_hidden_size > 0 ? ctx_omni->emb_text_hidden_size : 768;
        int64_t expected_num_audio_tokens = kv_num_audio_tokens > 0
            ? kv_num_audio_tokens
            : (ctx_omni->emb_code_vocab_size > 0 ? ctx_omni->emb_code_vocab_size : 6562);

        const bool valid_dims =
            (dim0 == expected_hidden_size && dim1 == expected_num_audio_tokens) ||
            (dim0 == expected_num_audio_tokens && dim1 == expected_hidden_size);
        if (ggml_n_dims(head_code_tensor) > 2 || !valid_dims) {
            LOG_ERR("TTS: head_code.0.weight has unexpected shape [%ld, %ld], expected [%ld, %ld] or [%ld, %ld]\n",
                    (long) dim0, (long) dim1,
                    (long) expected_hidden_size, (long) expected_num_audio_tokens,
                    (long) expected_num_audio_tokens, (long) expected_hidden_size);
            return false;
        }
        float * head_code_f32_raw = nullptr;
        const bool head_code_read_ok = read_f32(head_code_tensor, head_code_f32_raw);
        std::unique_ptr<float, decltype(&free)> head_code_f32(head_code_f32_raw, free);
        if (!head_code_read_ok) {
            return false;
        }

        // Legacy o4.5 GGUFs omit the layout KV and store the head transposed.
        if (kv_head_code_layout != "row_major") {
            float * raw = head_code_f32.release();
            const bool transpose_ok = transpose(raw, expected_hidden_size, expected_num_audio_tokens);
            head_code_f32.reset(raw);
            if (!transpose_ok) {
                return false;
            }
        }

        const size_t n_elems = (size_t) expected_num_audio_tokens * (size_t) expected_hidden_size;
        auto * head_code_f16 = static_cast<ggml_fp16_t *>(malloc(n_elems * sizeof(ggml_fp16_t)));
        if (!head_code_f16) {
            return false;
        }
        ggml_fp32_to_fp16_row(head_code_f32.get(), head_code_f16, (int64_t) n_elems);
        head_code_f32.reset();
        ctx_omni->head_code_weight_f16 = head_code_f16;
        ctx_omni->head_code_weight = nullptr;
        ctx_omni->head_code_hidden_size = (int) expected_hidden_size;
        ctx_omni->head_code_num_audio_tokens = (int) expected_num_audio_tokens;
    } else {
        LOG_ERR("TTS: Tensor head_code.0.weight not found in GGUF file\n");
        return false;
    }

    weights.release();
    return true;
}

bool load_tts_weights_from_gguf(omni_context * ctx_omni, const char * tts_model_path) {
    return load_tts_weights(ctx_omni, tts_model_path, nullptr);
}

bool tts_text_embedding_lookup(const struct omni_context * ctx_omni, llama_token token_id, float * embedding_out, int tts_n_embd) {
    if (!ctx_omni->has_tts_emb_text()) {
        LOG_ERR("TTS: emb_text_weight not loaded\n");
        return false;
    }
    if (token_id < 0 || token_id >= ctx_omni->emb_text_vocab_size) {
        LOG_ERR("TTS: token_id %d out of range [0, %d)\n", token_id, ctx_omni->emb_text_vocab_size);
        return false;
    }
    if (tts_n_embd != ctx_omni->emb_text_hidden_size) {
        LOG_ERR("TTS: tts_n_embd (%d) != emb_text_hidden_size (%d)\n", tts_n_embd, ctx_omni->emb_text_hidden_size);
        return false;
    }

    const size_t row_offset = (size_t) token_id * tts_n_embd;
    if (ctx_omni->emb_text_weight) {
        memcpy(embedding_out, ctx_omni->emb_text_weight + row_offset, (size_t) tts_n_embd * sizeof(float));
    } else {
        ggml_fp16_to_fp32_row(ctx_omni->emb_text_weight_f16 + row_offset, embedding_out, tts_n_embd);
    }
    return true;
}

// TTS的projector_semantic层实现
// 功能：将LLM hidden states（4096维）投影到TTS hidden_dim（768维）
// 输入：llm_hidden_states (float*, n_tokens * 4096), n_tokens, llm_n_embd (4096)
// 输出：projected_hidden_states (float*, n_tokens * 768), tts_n_embd (768)
// 
// 权重存储格式：
//   - PyTorch nn.Linear(in_features, out_features)的权重形状是(out_features, in_features)
//   - GGUF可能存储为(out_features, in_features)或(in_features, out_features)
//   - 加载时会自动检测并转置为(in_features, out_features)格式以便矩阵乘法
//   - linear1_weight: 转置后存储为(4096, 768) - 存储在ctx_omni->projector_semantic_linear1_weight
//   - linear1_bias: (768,) - 存储在ctx_omni->projector_semantic_linear1_bias
//   - linear2_weight: (768, 768) - 存储在ctx_omni->projector_semantic_linear2_weight
//   - linear2_bias: (768,) - 存储在ctx_omni->projector_semantic_linear2_bias
// 
// 矩阵乘法实现：
//   对每个token的hidden state：
//     hidden_proj = ReLU(linear1(hidden) + bias1)  // (1, 4096) @ (4096, 768) = (1, 768)
//     hidden_proj = linear2(hidden_proj) + bias2    // (1, 768) @ (768, 768) = (1, 768)
//   归一化在调用者中完成（使用normalize_l2_per_token）
static bool tts_projector_semantic(struct omni_context * ctx_omni, 
                                    const float * llm_hidden_states, int n_tokens, int llm_n_embd,
                                    float * projected_hidden_states, int tts_n_embd) {
    // 优先使用新的 ggml 实现 (精度验证版本)
    if (ctx_omni->projector.initialized) {
        // 检查维度
        if (llm_n_embd != ctx_omni->projector.hparams.in_dim) {
            LOG_ERR("TTS: llm_n_embd (%d) != projector in_dim (%d)\n", 
                    llm_n_embd, ctx_omni->projector.hparams.in_dim);
            return false;
        }
        if (tts_n_embd != ctx_omni->projector.hparams.out_dim) {
            LOG_ERR("TTS: tts_n_embd (%d) != projector out_dim (%d)\n", 
                    tts_n_embd, ctx_omni->projector.hparams.out_dim);
            return false;
        }
        
        // 使用 ggml 后端计算
        std::vector<float> result = projector_forward(ctx_omni->projector, llm_hidden_states, n_tokens);
        if (result.empty()) {
            LOG_ERR("TTS: projector_forward failed\n");
            return false;
        }
        
        // 复制结果
        memcpy(projected_hidden_states, result.data(), n_tokens * tts_n_embd * sizeof(float));
        return true;
    }
    
    // Fallback: 使用旧的 float* 权重实现
    // Check if weights are loaded
    if (!ctx_omni->projector_semantic_linear1_weight || 
        !ctx_omni->projector_semantic_linear1_bias ||
        !ctx_omni->projector_semantic_linear2_weight ||
        !ctx_omni->projector_semantic_linear2_bias) {
        LOG_ERR("TTS: projector_semantic weights not loaded (both ggml and legacy)\n");
        return false;
    }
    
    // Check dimensions
    if (llm_n_embd != ctx_omni->projector_semantic_input_dim) {
        LOG_ERR("TTS: llm_n_embd (%d) != projector_semantic_input_dim (%d)\n", 
                llm_n_embd, ctx_omni->projector_semantic_input_dim);
        return false;
    }
    
    if (tts_n_embd != ctx_omni->projector_semantic_output_dim) {
        LOG_ERR("TTS: tts_n_embd (%d) != projector_semantic_output_dim (%d)\n", 
                tts_n_embd, ctx_omni->projector_semantic_output_dim);
        return false;
    }
    
    const int input_dim = ctx_omni->projector_semantic_input_dim;   // 4096
    const int output_dim = ctx_omni->projector_semantic_output_dim; // 768
    
    // Process each token (legacy CPU implementation)
    for (int t = 0; t < n_tokens; t++) {
        const float * hidden = llm_hidden_states + t * input_dim;
        float * output = projected_hidden_states + t * output_dim;
        
        // Temporary buffer for intermediate results
        std::vector<float> temp(output_dim);
        
        // Step 1: linear1: temp = hidden @ linear1_weight + linear1_bias
        for (int j = 0; j < output_dim; j++) {
            float sum = ctx_omni->projector_semantic_linear1_bias[j];
            for (int i = 0; i < input_dim; i++) {
                sum += hidden[i] * ctx_omni->projector_semantic_linear1_weight[i * output_dim + j];
            }
            temp[j] = sum;
        }
        
        // Step 2: ReLU activation
        for (int j = 0; j < output_dim; j++) {
            temp[j] = (temp[j] > 0.0f) ? temp[j] : 0.0f;
        }
        
        // Step 3: linear2: output = temp @ linear2_weight + linear2_bias
        for (int j = 0; j < output_dim; j++) {
            float sum = ctx_omni->projector_semantic_linear2_bias[j];
            for (int i = 0; i < output_dim; i++) {
                sum += temp[i] * ctx_omni->projector_semantic_linear2_weight[i * output_dim + j];
            }
            output[j] = sum;
        }
    }
    
    return true;
}

// 辅助函数：L2归一化（对每个token的embedding分别归一化）
// 匹配Python的 F.normalize(hidden_embeds, p=2, dim=-1)
// 注意：PyTorch的F.normalize使用sqrt(sum(x^2) + eps)，然后除以norm
static void normalize_l2_per_token(float * embeddings, int n_tokens, int n_embd, float eps = 1e-8f) {
    for (int t = 0; t < n_tokens; t++) {
        float * vec = embeddings + t * n_embd;
        
        // Calculate L2 norm (matching PyTorch: sqrt(sum(x^2) + eps))
        float norm_sq = 0.0f;
        for (int i = 0; i < n_embd; i++) {
            float val = vec[i];
            norm_sq += val * val;
        }
        // PyTorch F.normalize: norm = sqrt(sum(x^2) + eps), then x = x / norm
        float norm = std::sqrt(norm_sq + eps);
        
        // Normalize: divide by norm (matching PyTorch F.normalize with p=2, dim=-1)
        // CRITICAL: Always normalize, even if norm is very small (eps ensures norm > 0)
        if (norm > 0.0f) {
            float inv_norm = 1.0f / norm;
            for (int i = 0; i < n_embd; i++) {
                vec[i] *= inv_norm;
            }
        } else {
            // If norm is zero (shouldn't happen), set to unit vector
            LOG_WRN("TTS: WARNING - zero norm detected for token %d, setting to unit vector\n", t);
            float inv_sqrt_n = 1.0f / std::sqrt((float)n_embd);
            for (int i = 0; i < n_embd; i++) {
                vec[i] = inv_sqrt_n;
            }
        }
        
        // Verify normalization (always check to catch bugs)
        float verify_norm_sq = 0.0f;
        for (int i = 0; i < n_embd; i++) {
            float val = vec[i];
            verify_norm_sq += val * val;
        }
        float verify_norm = std::sqrt(verify_norm_sq);
        if (std::abs(verify_norm - 1.0f) > 0.01f) {
            LOG_ERR("TTS: ERROR - normalization verification failed for token %d: norm=%.6f (expected ~1.0), norm_sq=%.6f\n", 
                    t, verify_norm, verify_norm_sq);
        }
    }
}
static bool eval_tokens_tts(struct omni_context* ctx_omni, common_params* params, std::vector<llama_token> tokens, int n_batch, int * n_past_tts) {
    fflush(stdout);
    int N = (int) tokens.size();
    if ((int64_t) *n_past_tts + N > llama_n_ctx(ctx_omni->ctx_tts_llama)) {
        LOG_ERR("%s: TTS tokens exceed context capacity\n", __func__);
        return false;
    }
    fflush(stdout);
    // Note: TTS model might need different KV cache management
    // For now, we'll use a simple approach similar to LLM
    fflush(stdout);
    fflush(stdout);
    for (int i = 0; i < N; i += n_batch) {
        fflush(stdout);
        int n_eval = (int) tokens.size() - i;
        fflush(stdout);
        if (n_eval > n_batch) {
            n_eval = n_batch;
            fflush(stdout);
        }
        if (n_eval == 0) {
            fflush(stdout);
            break;
        }
        fflush(stdout);
        
        // Use llama_batch_get_one and manually set pos
        // Note: llama_batch_get_one may return batch with nullptr pos, so we need to handle it
        llama_batch batch = llama_batch_get_one(&tokens[i], n_eval);
        fflush(stdout);
        
        // If batch.pos is nullptr, we need to allocate it
        std::vector<llama_pos> pos_vec;
        if (batch.pos == nullptr) {
            fflush(stdout);
            pos_vec.resize(n_eval);
            batch.pos = pos_vec.data();
        }
        
        // Set pos values to ensure correct KV cache position
        for (int j = 0; j < n_eval; j++) {
            batch.pos[j] = *n_past_tts + j;
        }
        fflush(stdout);
        
        // Enable embeddings output for TTS model (needed for head_code logits calculation)
        llama_set_embeddings(ctx_omni->ctx_tts_llama, true);
        fflush(stdout);
        int decode_ret = llama_decode(ctx_omni->ctx_tts_llama, batch);
        
        // Keep embeddings enabled for sample_tts_token to use
        
        if (decode_ret != 0) {
            LOG_ERR("%s : failed to eval TTS tokens. token %d/%d (batch size %d, n_past %d), decode_ret=%d\n", 
                    __func__, i, N, n_batch, *n_past_tts, decode_ret);
            return false;
        }
        *n_past_tts += n_eval;
    }
    return true;
}

static bool eval_string_tts(struct omni_context * ctx_omni, common_params* params, const char* str, int n_batch, int * n_past_tts, bool add_bos) {
    std::string              str2     = str;
    std::vector<llama_token> embd_inp = common_tokenize(ctx_omni->ctx_tts_llama, str2, add_bos, true);
    return eval_tokens_tts(ctx_omni, params, embd_inp, n_batch, n_past_tts);
}

// 使用embedding作为TTS输入的prefill函数（类似prefill_with_emb，但针对TTS模型）
bool prefill_with_emb_tts(struct omni_context* ctx_omni, common_params* params, float* embed, int n_pos, int n_batch, int* n_past_tts) {
    // 🔧 [安全检查] 验证输入参数
    if (n_pos <= 0) {
        LOG_ERR("%s: invalid n_pos=%d, skipping\n", __func__, n_pos);
        return false;
    }
    if (n_pos > 10000) {
        LOG_ERR("%s: n_pos=%d seems too large, likely data corruption\n", __func__, n_pos);
        return false;
    }
    if (!ctx_omni->ctx_tts_llama || !ctx_omni->model_tts) {
        LOG_ERR("%s: TTS model not loaded\n", __func__);
        return false;
    }
    if ((int64_t) *n_past_tts + n_pos > llama_n_ctx(ctx_omni->ctx_tts_llama)) {
        LOG_ERR("%s: TTS embeddings exceed context capacity\n", __func__);
        return false;
    }
    
    n_batch = std::min(n_batch, (int) llama_n_batch(ctx_omni->ctx_tts_llama));
    if (n_batch <= 0) {
        LOG_ERR("%s: invalid TTS batch size %d\n", __func__, n_batch);
        return false;
    }

    int n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
    
    // 🔧 [安全检查] 验证 n_embd 是合理值
    if (n_embd <= 0 || n_embd > 10000) {
        LOG_ERR("%s: invalid n_embd=%d from TTS model, likely model corruption\n", __func__, n_embd);
        return false;
    }
    
    // 🔧 [安全检查] 检查乘法溢出
    if (n_pos > (INT_MAX / n_embd)) {
        LOG_ERR("%s: n_pos=%d * n_embd=%d would overflow\n", __func__, n_pos, n_embd);
        return false;
    }
    
    // Save simplex condition metadata.
    if (!ctx_omni->duplex_mode && !ctx_omni->tts_condition_saved) {
        ctx_omni->tts_condition_embeddings.resize(n_pos * n_embd);
        std::memcpy(ctx_omni->tts_condition_embeddings.data(), embed, n_pos * n_embd * sizeof(float));
        ctx_omni->tts_condition_length = n_pos;
        ctx_omni->tts_condition_n_embd = n_embd;
        ctx_omni->tts_condition_saved = true;
    }
    
    // Save the starting position before the loop
    int text_start_pos = *n_past_tts;
    
    // Check if we need to save all hidden states (for alignment testing)
    const char* save_hidden_states_dir = getenv("TTS_SAVE_HIDDEN_STATES_DIR");
    bool save_all_hidden_states = (save_hidden_states_dir != nullptr);
    
    llama_pos single_pos;
    std::vector<llama_pos> positions;
    const int position_count = std::min(n_pos, n_batch);
    if (position_count > 1) {
        positions.resize(position_count);
    }
    llama_set_embeddings(ctx_omni->ctx_tts_llama, true);
    for (int i = 0; i < n_pos; i += n_batch) {
        const int n_eval = std::min(n_pos - i, n_batch);
        
        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd = (embed + i * n_embd);  // 使用embedding作为输入
        
        // 设置pos值以确保正确的KV cache位置
        // Python: pos_ids = torch.arange(text_start_pos, text_start_pos + condition_length)
        // C++: batch.pos[j] = text_start_pos + i + j (where i is the offset within the current batch)
        batch.pos = n_eval == 1 ? &single_pos : positions.data();
        for (int j = 0; j < n_eval; ++j) {
            batch.pos[j] = text_start_pos + i + j;
        }

        if (llama_decode(ctx_omni->ctx_tts_llama, batch)) {
            LOG_ERR("%s : failed to eval TTS embeddings. pos %d/%d (batch size %d, n_past %d)\n", 
                    __func__, i, n_pos, n_batch, *n_past_tts);
            llama_set_embeddings(ctx_omni->ctx_tts_llama, false);
            return false;
        }
        
        // Save hidden states for each token in the batch (for alignment testing)
        // Note: llama_get_embeddings_ith uses negative indices relative to the end of the batch
        // For a batch of n_eval tokens: -1 is last, -2 is second-to-last, ..., -n_eval is first
        if (save_all_hidden_states) {
            for (int j = 0; j < n_eval; j++) {
                int token_idx = text_start_pos + i + j;
                // Get j-th token in current batch: j=0 -> -n_eval (first), j=n_eval-1 -> -1 (last)
                int llama_idx = j - n_eval;
                const float* hidden_state = llama_get_embeddings_ith(ctx_omni->ctx_tts_llama, llama_idx);
                if (hidden_state) {
                    char filepath[512];
                    snprintf(filepath, sizeof(filepath), "%s/hidden_states_%03d.bin", save_hidden_states_dir, token_idx);
                    FILE* f = fopen(filepath, "wb");
                    if (f) {
                        fwrite(&token_idx, sizeof(int32_t), 1, f);
                        fwrite(&n_embd, sizeof(int32_t), 1, f);
                        fwrite(hidden_state, sizeof(float), n_embd, f);
                        fclose(f);
                    }
                } else {
                    LOG_WRN("TTS: Failed to get hidden state for token %d (llama_idx=%d)\n", token_idx, llama_idx);
                }
            }
        }
        
        // Keep embeddings enabled for sample_tts_token to use
    }
    
    // Update n_past_tts after all tokens are processed
    *n_past_tts = text_start_pos + n_pos;
    
    return true;
}

// Save logits to file for Python comparison
static void save_logits_to_file(const char* filepath, const float* logits, int num_tokens, int token_index) {
    char full_path[512];
    snprintf(full_path, sizeof(full_path), "%s/logits_%03d.bin", filepath, token_index);
    
    FILE* f = fopen(full_path, "wb");
    if (!f) {
        LOG_ERR("Failed to open logits file for writing: %s\n", full_path);
        return;
    }
    
    // Write: token_index (int32), num_tokens (int32), logits (float32 array)
    fwrite(&token_index, sizeof(int32_t), 1, f);
    fwrite(&num_tokens, sizeof(int32_t), 1, f);
    fwrite(logits, sizeof(float), num_tokens, f);
    fclose(f);
}

// Save hidden states to file for Python comparison
static void save_hidden_states_to_file(const char* filepath, const float* hidden_states, int hidden_size, int token_index) {
    char full_path[512];
    snprintf(full_path, sizeof(full_path), "%s/hidden_states_%03d.bin", filepath, token_index);
    
    FILE* f = fopen(full_path, "wb");
    if (!f) {
        LOG_ERR("Failed to open hidden states file for writing: %s\n", full_path);
        return;
    }
    
    // Write: token_index (int32), hidden_size (int32), hidden_states (float32 array)
    fwrite(&token_index, sizeof(int32_t), 1, f);
    fwrite(&hidden_size, sizeof(int32_t), 1, f);
    fwrite(hidden_states, sizeof(float), hidden_size, f);
    fclose(f);
}

// Keep the legacy softmax accumulation order and uniform RNG draw.
static int random_sampling_tts(float * logits, int count, std::mt19937 & rng) {
    const float max_logit = *std::max_element(logits, logits + count);
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        logits[i] = expf(logits[i] - max_logit);
        sum += logits[i];
    }

    const float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
    float cumulative = 0.0f;
    for (int i = 0; i < count; ++i) {
        cumulative += logits[i] / sum;
        if (r <= cumulative) {
            return i;
        }
    }
    return count - 1;
}

void omni_tts_apply_repetition_penalty(float * logits, int count, llama_token audio_bos,
                                      const std::vector<llama_token> * history, bool simplex) {
    if (!history) {
        return;
    }

    // Take the last 8/16 valid audio tokens, counting each token once in simplex.
    const int window = simplex ? 8 : 16;
    int tokens[16];
    int frequencies[16] = {};
    int unique = 0;
    int seen = 0;
    for (auto it = history->rbegin(); it != history->rend() && seen < window; ++it) {
        const int64_t relative = (int64_t) *it - audio_bos;
        if (relative < 0 || relative >= count) {
            continue;
        }
        ++seen;
        int * slot = std::find(tokens, tokens + unique, relative);
        if (slot == tokens + unique) {
            tokens[unique++] = (int) relative;
        }
        ++frequencies[slot - tokens];
    }

    for (int i = 0; i < unique; ++i) {
        float & logit = logits[tokens[i]];
        const float alpha = simplex ? 1.05f : powf(1.05f, (float) frequencies[i]);
        if (logit >= 0.0f) {
            logit /= alpha;
        } else {
            logit *= alpha;
        }
    }
}

int omni_tts_sample_nucleus(const float * logits, int count, std::mt19937 & rng,
                            std::vector<std::pair<float, int>> & candidates) {
    constexpr float top_p = 0.85f;
    constexpr int top_k = 25;
    constexpr int min_keep = 3;
    const float max_logit = *std::max_element(logits, logits + count);
    candidates.resize(count);
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float weight = expf(logits[i] - max_logit);
        candidates[i] = {weight, i};
        sum += weight;
    }
    for (auto & candidate : candidates) {
        candidate.first /= sum;
    }

    // Include one extra entry to detect ties across the top-k boundary.
    const auto descending = [](const auto & a, const auto & b) { return a.first > b.first; };
    const int prefix = std::min(count, top_k + 1);
    std::partial_sort(candidates.begin(), candidates.begin() + prefix, candidates.end(), descending);
    for (int i = 1; i < prefix; ++i) {
        if (candidates[i - 1].first == candidates[i].first) {
            // Match the legacy full sort's ordering of equal probabilities.
            for (int j = 0; j < count; ++j) {
                candidates[j] = {expf(logits[j] - max_logit) / sum, j};
            }
            std::sort(candidates.begin(), candidates.end(), descending);
            break;
        }
    }

    float filtered_sum = 0.0f;
    int keep = 0;
    while (keep < std::min(count, top_k) && (keep < min_keep || filtered_sum < top_p)) {
        filtered_sum += candidates[keep++].first;
    }

    const float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
    float cumulative = 0.0f;
    for (int i = 0; i < keep; ++i) {
        cumulative += candidates[i].first / filtered_sum;
        if (r <= cumulative) {
            return candidates[i].second;
        }
    }
    return candidates[keep - 1].second;
}

bool omni_tts_use_argmax(float llm_temperature, float tts_temperature) {
    return llm_temperature <= 0.0f || tts_temperature <= 0.0f || !std::isfinite(tts_temperature);
}

float omni_tts_effective_temperature(float tts_temperature) {
    if (!std::isfinite(tts_temperature) || tts_temperature <= 0.0f) {
        return 0.0f;
    }
    return std::max(tts_temperature, 1e-4f);
}

int omni_tts_select_argmax(const float * logits, int count, int eos_idx, bool force_no_eos) {
    if (!logits || count <= 0) {
        return 0;
    }
    int best_idx = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < count; ++i) {
        if (force_no_eos && i == eos_idx) {
            continue;
        }
        const float v = logits[i];
        if (!std::isfinite(v)) {
            continue;
        }
        if (best_idx < 0 || v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx >= 0 ? best_idx : 0;
}

// Accelerated [num_audio_tokens x hidden_size] ([6562 x 768]) TTS head_code projection (FP32 fallback).
void omni_tts_head_code_logits_f32(
    const float * hidden_state,
    const float * head_code_w,
    int           num_audio_tokens,
    int           hidden_size,
    float *       audio_logits
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(4)
#endif
    for (int i = 0; i < num_audio_tokens; ++i) {
        const float * row = head_code_w + (size_t) i * (size_t) hidden_size;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        int j = 0;
        for (; j + 3 < hidden_size; j += 4) {
            sum0 += hidden_state[j + 0] * row[j + 0];
            sum1 += hidden_state[j + 1] * row[j + 1];
            sum2 += hidden_state[j + 2] * row[j + 2];
            sum3 += hidden_state[j + 3] * row[j + 3];
        }
        float sum = (sum0 + sum1) + (sum2 + sum3);
        for (; j < hidden_size; ++j) {
            sum += hidden_state[j] * row[j];
        }
        audio_logits[i] = sum;
    }
}

// Accelerated [num_audio_tokens x hidden_size] ([6562 x 768]) TTS head_code projection (FP16 weights, FP32 accumulation).
void omni_tts_head_code_logits_f16(
    const float *       hidden_state,
    const ggml_fp16_t * head_code_w,
    int                 num_audio_tokens,
    int                 hidden_size,
    float *             audio_logits
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(4)
#endif
    for (int i = 0; i < num_audio_tokens; ++i) {
        const ggml_fp16_t * row = head_code_w + (size_t) i * (size_t) hidden_size;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 15 < hidden_size; j += 16) {
            const uint16x8_t w01 = vld1q_u16(row + j);
            const uint16x8_t w23 = vld1q_u16(row + j + 8);
            const float32x4_t wf0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w01)));
            const float32x4_t wf1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w01)));
            const float32x4_t wf2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w23)));
            const float32x4_t wf3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w23)));
            acc0 = vfmaq_f32(acc0, vld1q_f32(hidden_state + j),      wf0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(hidden_state + j + 4),  wf1);
            acc2 = vfmaq_f32(acc2, vld1q_f32(hidden_state + j + 8),  wf2);
            acc3 = vfmaq_f32(acc3, vld1q_f32(hidden_state + j + 12), wf3);
        }
        for (; j + 3 < hidden_size; j += 4) {
            const float32x4_t wf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(row + j)));
            acc0 = vfmaq_f32(acc0, vld1q_f32(hidden_state + j), wf);
        }
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        for (; j < hidden_size; ++j) {
            sum += hidden_state[j] * ggml_fp16_to_fp32(row[j]);
        }
        audio_logits[i] = sum;
#else
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        int j = 0;
        for (; j + 3 < hidden_size; j += 4) {
            sum0 += hidden_state[j + 0] * ggml_fp16_to_fp32(row[j + 0]);
            sum1 += hidden_state[j + 1] * ggml_fp16_to_fp32(row[j + 1]);
            sum2 += hidden_state[j + 2] * ggml_fp16_to_fp32(row[j + 2]);
            sum3 += hidden_state[j + 3] * ggml_fp16_to_fp32(row[j + 3]);
        }
        float sum = (sum0 + sum1) + (sum2 + sum3);
        for (; j < hidden_size; ++j) {
            sum += hidden_state[j] * ggml_fp16_to_fp32(row[j]);
        }
        audio_logits[i] = sum;
#endif
    }
}

static void compute_tts_head_code_logits(
    const omni_context * ctx_omni,
    const float *        hidden_state,
    int                  num_audio_tokens,
    int                  hidden_size,
    float *              audio_logits
) {
    if (ctx_omni->head_code_weight_f16 != nullptr) {
        omni_tts_head_code_logits_f16(hidden_state, ctx_omni->head_code_weight_f16, num_audio_tokens, hidden_size, audio_logits);
    } else {
        omni_tts_head_code_logits_f32(hidden_state, ctx_omni->head_code_weight, num_audio_tokens, hidden_size, audio_logits);
    }
}

static bool eval_tts_code(omni_context * ctx, common_params * params, int code, int * n_past) {
    const int width = ctx->emb_code_hidden_size;
    float * embedding = ctx->emb_code_weight + (size_t) code * width;
    if (ctx->emb_code_stored_as_transposed) {
        auto & row = ctx->tts_code_embedding;
        row.resize(width);
        for (int j = 0; j < width; ++j) {
            row[j] = ctx->emb_code_weight[(size_t) j * ctx->emb_code_vocab_size + code];
        }
        embedding = row.data();
    }
    return prefill_with_emb_tts(ctx, params, embedding, 1, 1, n_past);
}

// ==================== 单工版本的 sample_tts_token ====================
// 直接从 omni_sinplex.cpp 复制，保证单工模式行为完全一致
// 🔧 [与 Python 对齐] 添加 is_final_text_chunk 参数：
//    - 非 final chunk：采样到 EOS 时不 prefill，避免污染 KV cache
//    - final chunk：采样到 EOS 时正常 prefill
static llama_token sample_tts_token_simplex(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past_tts, const std::vector<llama_token> * all_generated_tokens, int token_index_in_chunk, bool force_no_eos = false, bool is_final_text_chunk = false) {
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = ctx_omni->head_code_num_audio_tokens > 0 ? ctx_omni->head_code_num_audio_tokens : 6562;
    const int eos_relative_idx = num_audio_tokens - 1;  // EOS token relative index: 6561
    
    // 单工版本：is_audio_bos 只有在整个生成过程的第一个 token 时才为 true
    bool is_audio_bos = (all_generated_tokens == nullptr || all_generated_tokens->empty()) && (token_index_in_chunk == 0);
    if (is_audio_bos) {
        print_with_timestamp("TTS simplex: is_audio_bos=true (first audio token)\n");
    }
    
    // The caller has already evaluated this chunk (or the final text EOS/BOS).
    // Empty audio history can also mean that earlier text chunks emitted EOS
    // immediately; clearing KV here would discard their conditioning.
    
    // 使用 head_code 层计算 audio logits
    const float * hidden_state = llama_get_embeddings_ith(ctx_omni->ctx_tts_llama, -1);
    if (hidden_state == nullptr) {
        LOG_ERR("TTS simplex: failed to get hidden state\n");
        return 0;
    }
    
    if (!ctx_omni->has_tts_head_code()) {
        LOG_ERR("TTS simplex: head_code weight not loaded\n");
        return 0;
    }
    
    if (ctx_omni->head_code_hidden_size != 768 || ctx_omni->head_code_num_audio_tokens != num_audio_tokens) {
        LOG_ERR("TTS simplex: head_code dimensions mismatch\n");
        return 0;
    }
    
    auto & audio_logits = ctx_omni->tts_logits;
    audio_logits.resize(num_audio_tokens);
    const int hidden_size = ctx_omni->head_code_hidden_size;
    
    compute_tts_head_code_logits(ctx_omni, hidden_state, num_audio_tokens, hidden_size, audio_logits.data());
    
    const bool use_argmax = omni_tts_use_argmax(params->sampling.temp, ctx_omni->tts_temperature);
    
    int selected_relative_idx;
    if (use_argmax) {
        if (force_no_eos) {
            audio_logits[eos_relative_idx] = -std::numeric_limits<float>::infinity();
        }
        selected_relative_idx = omni_tts_select_argmax(
            audio_logits.data(), num_audio_tokens, eos_relative_idx, force_no_eos);
    } else {
        const float tts_temp = omni_tts_effective_temperature(ctx_omni->tts_temperature);
        for (float & logit : audio_logits) {
            logit /= tts_temp;
        }
        if (!is_audio_bos) {
            omni_tts_apply_repetition_penalty(audio_logits.data(), num_audio_tokens,
                                             audio_bos_token_id, all_generated_tokens, true);
        }

        // Step 3: 如果 force_no_eos=true，将 EOS logit 设为 -inf
        if (force_no_eos) {
            audio_logits[eos_relative_idx] = -std::numeric_limits<float>::infinity();
        }
        
        // Step 4: 🔧 [与 Python 对齐] 使用 multinomial 采样 (无 top-p/top-k)
        // Python: scores = F.softmax(logits, dim=-1)
        //         next_token = torch.multinomial(scores, num_samples=1)
        auto * rng = get_sampler_rng(smpl);
        std::optional<std::mt19937> fallback;
        if (!rng) {
            rng = &fallback.emplace(std::random_device{}());
        }
        selected_relative_idx = random_sampling_tts(audio_logits.data(), num_audio_tokens, *rng);
    }
    
    if (selected_relative_idx < 0 || selected_relative_idx >= num_audio_tokens) {
        selected_relative_idx = 0;
    }
    
    const llama_token id = audio_bos_token_id + selected_relative_idx;
    int relative_idx = selected_relative_idx;
    
    common_sampler_accept(smpl, id, true);
    
    // 🔧 [与 Python 对齐] 检测是否采样到 EOS
    bool is_eos = (relative_idx == eos_relative_idx);
    
    // 🔧 [与 Python 对齐] EOS prefill 逻辑：
    // Python 中 EOS token 不会被加入 all_generated_tokens，所以下一轮不会 forward 进 TTS
    // C++ 中需要显式控制：
    //   - 非 final chunk：采样到 EOS 时不 prefill，直接返回（让调用方知道已结束）
    //   - final chunk：整个生成结束，prefill EOS（如果需要的话，保持状态一致性）
    if (is_eos && !is_final_text_chunk) {
        // 非 final chunk 采样到 EOS，不 prefill，直接返回
        // 这样 TTS 模型的 KV cache 不会包含 EOS，下一个 chunk 可以继续使用
        return id;
    }
    
    // 使用 emb_code 获取 embedding，然后通过 prefill_with_emb_tts 输入模型
    if (ctx_omni->emb_code_weight != nullptr && relative_idx >= 0 && relative_idx < ctx_omni->emb_code_vocab_size) {
        if (!eval_tts_code(ctx_omni, params, relative_idx, n_past_tts)) {
            LOG_ERR("TTS simplex: failed to decode audio token embedding\n");
            return 0;
        }
    } else {
        LOG_ERR("TTS simplex: emb_code not available\n");
        return 0;
    }
    
    return id;
}

static llama_token sample_tts_token(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past_tts, const std::vector<llama_token> * all_generated_tokens, const std::vector<llama_token> * chunk_generated_tokens, int token_index_in_chunk, bool force_no_eos, bool is_final_text_chunk = false) {
    // Debug: Save logits directory (set via environment variable)
    const char* logits_debug_dir = getenv("TTS_LOGITS_DEBUG_DIR");
    
    // TTS model constants
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = ctx_omni->head_code_num_audio_tokens > 0 ? ctx_omni->head_code_num_audio_tokens : 6562;  // head_code output size
    
    // 🔧 [差异2修复] 分离两个概念，与 Python generate_chunk 对齐：
    // 1. is_first_token_overall: 整个生成过程的第一个 token
    //    Python TTSStreamingGenerator: audio_bos = len(self.all_generated_tokens) == 0 and t == 0
    // 2. is_chunk_first_token: 当前 chunk 的第一个 token（用于跳过 sampling processors）
    //    Python generate_chunk: if t == 0: audio_bos = True
    //    Python generate_chunk 中，每个 chunk 的第一个 token 不应用 repetition penalty 和 warpers
    
    bool is_first_token_overall = (all_generated_tokens == nullptr || all_generated_tokens->empty()) && (token_index_in_chunk == 0);
    
    // 🔧 [单双工适配] skip_processors: 控制是否跳过 sampling processors
    // - 双工模式：每个 chunk 的第一个 token 都跳过（与 Python generate_chunk 对齐）
    //   Python generate_chunk: if t == 0: audio_bos = True
    // - 单工模式：只有整个生成过程的第一个 token 跳过（与 Python TTSStreamingGenerator 对齐）
    //   Python: audio_bos = len(self.all_generated_tokens) == 0 and t == 0
    bool skip_processors;
    if (ctx_omni->duplex_mode) {
        // 双工模式：每个 chunk 的第一个 token 都跳过
        skip_processors = (token_index_in_chunk == 0);
    } else {
        // 单工模式：只有整个生成过程的第一个 token 跳过
        skip_processors = is_first_token_overall;
    }
    
    // 只在第一个token时打印
    if (is_first_token_overall) {
        print_with_timestamp("TTS sample: is_first_token_overall=true, duplex_mode=%d\n", ctx_omni->duplex_mode);
    }
    
    // 1. 获取TTS模型的最后一个位置的hidden state
    // hidden_state shape: (hidden_size=768,)
    const float * hidden_state = llama_get_embeddings_ith(ctx_omni->ctx_tts_llama, -1);
    if (hidden_state == nullptr) {
        LOG_ERR("TTS: failed to get hidden state from TTS model\n");
        return 0;
    }
    
    // Debug: Save hidden states to file for Python comparison
    if (logits_debug_dir != nullptr) {
        int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
        save_hidden_states_to_file(logits_debug_dir, hidden_state, hidden_size, token_index_in_chunk);
    }
    
    // 2. 检查head_code权重是否已加载
    if (!ctx_omni->has_tts_head_code()) {
        LOG_ERR("TTS: head_code weight not loaded\n");
        return 0;
    }
    
    if (ctx_omni->head_code_hidden_size != 768 || ctx_omni->head_code_num_audio_tokens != num_audio_tokens) {
        LOG_ERR("TTS: head_code dimensions mismatch: expected (768, 6562), got (%d, %d)\n",
                ctx_omni->head_code_hidden_size, ctx_omni->head_code_num_audio_tokens);
        return 0;
    }
    
    // 3. 使用head_code层计算audio token的logits
    // logits = hidden_state @ head_code_weight
    // hidden_state: (768,), head_code_weight: [6562, 768] (转置后存储) -> logits: (6562,)
    auto & audio_logits = ctx_omni->tts_logits;
    audio_logits.resize(num_audio_tokens);
    const int hidden_size = ctx_omni->head_code_hidden_size;
    
    // ⚡ 优化：head_code_weight_f16已转置为[6562, 768] FP16，每行连续存储
    compute_tts_head_code_logits(ctx_omni, hidden_state, num_audio_tokens, hidden_size, audio_logits.data());
    
    int eos_relative_idx = num_audio_tokens - 1;  // EOS token relative index: 6561
    
    // Debug: Save raw logits to file for Python comparison
    if (logits_debug_dir != nullptr) {
        save_logits_to_file(logits_debug_dir, audio_logits.data(), num_audio_tokens, token_index_in_chunk);
    }
    
    // Save hidden state and logits for comparison (before evaluation)
    const char* output_dir = getenv("TTS_OUTPUT_DIR");
    if (output_dir != nullptr) {
        // Save hidden state (for first token only)
        if (token_index_in_chunk == 0) {
            char hidden_state_path[512];
            snprintf(hidden_state_path, sizeof(hidden_state_path), "%s/cpp_first_hidden_state.bin", output_dir);
            FILE* f_hidden = fopen(hidden_state_path, "wb");
            if (f_hidden) {
                fwrite(hidden_state, sizeof(float), hidden_size, f_hidden);
                fclose(f_hidden);
            }
        }
        
        // Save logits for all tokens (for debugging)
        char logits_path[512];
        snprintf(logits_path, sizeof(logits_path), "%s/cpp_logits_token_%d.bin", output_dir, token_index_in_chunk);
        FILE* f_logits = fopen(logits_path, "wb");
        if (f_logits) {
            fwrite(audio_logits.data(), sizeof(float), num_audio_tokens, f_logits);
            fclose(f_logits);
        }
    }
    
    // Get temperature from params or session config (for argmax mode)
    const bool use_argmax = omni_tts_use_argmax(params->sampling.temp, ctx_omni->tts_temperature);
    
    int selected_relative_idx;
    if (use_argmax) {
        // Deterministic sampling: select argmax (highest logit), respecting force_no_eos.
        const bool mask_eos = ctx_omni->duplex_mode && force_no_eos;
        if (mask_eos) {
            audio_logits[eos_relative_idx] = -std::numeric_limits<float>::infinity();
        }
        selected_relative_idx = omni_tts_select_argmax(
            audio_logits.data(), num_audio_tokens, eos_relative_idx, mask_eos);
    } else {
        const float tts_temp = omni_tts_effective_temperature(ctx_omni->tts_temperature);
        for (float & logit : audio_logits) {
            logit /= tts_temp;
        }
        if (!skip_processors) {
            const auto * history = ctx_omni->duplex_mode && chunk_generated_tokens
                ? chunk_generated_tokens : all_generated_tokens;
            omni_tts_apply_repetition_penalty(audio_logits.data(), num_audio_tokens,
                                             audio_bos_token_id, history, false);
        }

        // 🔧 [差异1修复] 在采样前阻止 EOS token 被采样
        // Python generate_chunk: if force_no_stop or t < min_new_tokens: logits[:, eos_token] = -torch.inf
        // 这样可以确保在达到 min_new_tokens 之前不会生成 EOS
        if (ctx_omni->duplex_mode && force_no_eos) {
            int eos_relative_idx = num_audio_tokens - 1;  // EOS token relative index: 6561
            audio_logits[eos_relative_idx] = -std::numeric_limits<float>::infinity();
        }
        
        auto * rng = get_sampler_rng(smpl);
        std::optional<std::mt19937> fallback;
        if (!rng) {
            rng = &fallback.emplace(std::random_device{}());
        }
        selected_relative_idx = omni_tts_sample_nucleus(audio_logits.data(), num_audio_tokens,
                                                       *rng, ctx_omni->tts_candidates);
    }
    
    // 5. 验证采样结果在有效范围内
    if (selected_relative_idx < 0 || selected_relative_idx >= num_audio_tokens) {
        LOG_ERR("TTS: invalid selected index %d, should be in [0, %d)\n", 
                selected_relative_idx, num_audio_tokens);
        // Fallback: use first token
        selected_relative_idx = 0;
    }
    
    // Convert relative index to absolute token ID
    const llama_token id = audio_bos_token_id + selected_relative_idx;
    int relative_idx = selected_relative_idx;
    
    common_sampler_accept(smpl, id, true);
    
    // 🔧 [与 Python 对齐] 检测是否采样到 EOS
    int eos_relative_idx_check = num_audio_tokens - 1;  // EOS token relative index: 6561
    bool is_eos = (relative_idx == eos_relative_idx_check);
    
    // 🔧 [与 Python 对齐] EOS prefill 逻辑：
    // Python 中 EOS token 不会被加入 all_generated_tokens，所以下一轮不会 forward 进 TTS
    // C++ 中需要显式控制：
    //   - 非 final chunk：采样到 EOS 时不 prefill，直接返回（让调用方知道已结束）
    //   - final chunk：整个生成结束，prefill EOS（如果需要的话，保持状态一致性）
    if (ctx_omni->duplex_mode && is_eos && !is_final_text_chunk) {
        // 非 final chunk 采样到 EOS，不 prefill，直接返回
        // 这样 TTS 模型的 KV cache 不会包含 EOS，下一个 chunk 可以继续使用
        return id;
    }
    
    // 9. 使用emb_code将audio token ID转换为embedding，然后使用prefill_with_emb_tts
    // 这样可以避免token ID超出词汇表范围的问题
    if (ctx_omni->emb_code_weight != nullptr && relative_idx >= 0 && relative_idx < ctx_omni->emb_code_vocab_size) {
        if (!eval_tts_code(ctx_omni, params, relative_idx, n_past_tts)) {
            LOG_ERR("TTS: failed to decode audio token embedding\n");
            return 0;
        }
    } else {
        // Fallback: use token IDs (may fail if token ID exceeds vocab size)
        LOG_ERR("TTS: emb_code not available, falling back to token IDs (may fail if token exceeds vocab)\n");
        std::vector<llama_token> tokens;
        tokens.push_back(id);
        if (!eval_tokens_tts(ctx_omni, params, tokens, 1, n_past_tts)) {
            LOG_ERR("TTS: failed to decode audio token ID (token may exceed vocab size)\n");
            return 0;
        }
    }
    
    return id;
}

// Check if a token is an audio token (based on config: num_audio_tokens = 6562)
// Audio tokens are typically in a specific range
static bool is_audio_token(llama_token token, int audio_bos_token_id = 151687, int num_audio_tokens = 6562) {
    // Audio tokens are typically in range [audio_bos_token_id, audio_bos_token_id + num_audio_tokens)
    // Check if token is in the audio token range
    return (token >= audio_bos_token_id && token < audio_bos_token_id + num_audio_tokens);
}

// Simple UTF-8 incomplete byte checker
// Returns the number of incomplete bytes at the end of the string
// Returns 0 if the string ends with a complete UTF-8 sequence
static size_t findIncompleteUtf8(const std::string& str) {
    if (str.empty()) return 0;
    
    size_t len = str.length();
    
    // Check from the end backwards to find incomplete UTF-8 sequences
    size_t pos = len;
    int expected_continuation_bytes = 0;
    
    while (pos > 0) {
        unsigned char c = (unsigned char)str[pos - 1];
        
        if ((c & 0x80) == 0) {
            // ASCII character (0xxxxxxx), complete sequence
            break;
        } else if ((c & 0xC0) == 0x80) {
            // Continuation byte (10xxxxxx), part of a multi-byte sequence
            expected_continuation_bytes++;
            pos--;
        } else if ((c & 0xE0) == 0xC0) {
            // 2-byte sequence start (110xxxxx)
            // Should have exactly 1 continuation byte after it
            if (expected_continuation_bytes == 1) {
                // Complete 2-byte sequence
                break;
            } else {
                // Incomplete: missing continuation byte(s)
                return len - pos + 1;  // Return incomplete bytes including the start byte
            }
        } else if ((c & 0xF0) == 0xE0) {
            // 3-byte sequence start (1110xxxx)
            // Should have exactly 2 continuation bytes after it
            if (expected_continuation_bytes == 2) {
                // Complete 3-byte sequence
                break;
            } else {
                // Incomplete: missing continuation byte(s)
                return len - pos + 1;  // lead byte plus the continuation bytes present
            }
        } else if ((c & 0xF8) == 0xF0) {
            // 4-byte sequence start (11110xxx)
            // Should have exactly 3 continuation bytes after it
            if (expected_continuation_bytes == 3) {
                // Complete 4-byte sequence
                break;
            } else {
                // Incomplete: missing continuation byte(s)
                return len - pos + 1;  // lead byte plus the continuation bytes present
            }
        } else {
            // Invalid UTF-8 byte pattern (should not happen in valid UTF-8)
            // Treat as complete to avoid breaking valid text
            break;
        }
    }
    
    // If we've checked all bytes and still have expected continuation bytes,
    // the sequence is incomplete
    if (pos == 0 && expected_continuation_bytes > 0) {
        return len;
    }
    
    return 0;  // String ends with complete UTF-8 sequence
}

// ==================== 滑动窗口实现 (#39) ====================
// 基于 Python sliding_utils.py 和 stream_decoder.py

/**
 * 重置滑动窗口状态
 */
void sliding_window_reset(struct omni_context * ctx_omni) {
    if (!ctx_omni) return;
    
    int old_unit_count = ctx_omni->unit_history.size();
    
    ctx_omni->unit_history.clear();
    ctx_omni->next_unit_id = 0;
    ctx_omni->pending_unit_id = -1;
    ctx_omni->pending_unit_start_cache_len = 0;
    ctx_omni->system_preserve_length = 0;
    ctx_omni->position_offset = 0;
    ctx_omni->current_turn_id = 0;

    // 统计信息
    ctx_omni->sliding_event_count = 0;
    ctx_omni->total_dropped_tokens = 0;
    ctx_omni->total_dropped_units = 0;
    ctx_omni->total_dropped_turns = 0;
    ctx_omni->total_unit_fallbacks = 0;
    
    if (old_unit_count > 0) {
        print_with_timestamp("[SW] reset: cleared %d units, all sliding window state reset\n", old_unit_count);
    }
}

/**
 * 获取当前 KV cache 长度
 */
static int get_cache_length(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->ctx_llama) return 0;
    return ctx_omni->n_past;
}

/**
 * 注册 unit 开始
 * 在每个 unit（音频/视频/omni chunk）处理开始时调用
 * @return 返回分配的 unit_id
 */
int sliding_window_register_unit_start(struct omni_context * ctx_omni) {
    if (!ctx_omni) return -1;
    
    ctx_omni->pending_unit_id = ctx_omni->next_unit_id;
    ctx_omni->pending_unit_start_cache_len = get_cache_length(ctx_omni);
    
    print_with_timestamp("[SW] unit_start: pending_unit_id=%d, cache_len=%d, preserve=%d, units=%zu\n",
                        ctx_omni->pending_unit_id,
                        ctx_omni->pending_unit_start_cache_len,
                        ctx_omni->system_preserve_length,
                        ctx_omni->unit_history.size());
    
    return ctx_omni->pending_unit_id;
}

/**
 * 注册 unit 结束
 * 在每个 unit 处理完成后调用，记录该 unit 的信息
 */
void sliding_window_register_unit_end(struct omni_context * ctx_omni, 
                                      const std::string & input_type,
                                      const std::vector<llama_token> & generated_tokens,
                                      bool is_listen) {
    if (!ctx_omni) return;
    
    if (ctx_omni->pending_unit_id < 0) {
        print_with_timestamp("[SW] WARNING: register_unit_end called without register_unit_start\n");
        return;
    }
    
    int current_cache_len = get_cache_length(ctx_omni);
    int unit_len = current_cache_len - ctx_omni->pending_unit_start_cache_len;
    
    if (unit_len > 0) {
        UnitEntry entry;
        entry.unit_id = ctx_omni->pending_unit_id;
        entry.length = unit_len;
        entry.type = input_type;
        entry.generated_tokens = generated_tokens;
        entry.is_listen = is_listen;
        // 归属到当前正在构建的 turn；turn 边界处由 stream_decode 负责 current_turn_id++
        entry.turn_id = ctx_omni->current_turn_id;

        ctx_omni->unit_history.push_back(entry);

        print_with_timestamp("[SW] unit_end: unit_id=%d type=%s len=%d gen_tokens=%zu is_listen=%d turn_id=%d | cache=%d preserve=%d total_units=%zu\n",
                            entry.unit_id, entry.type.c_str(), entry.length,
                            entry.generated_tokens.size(), entry.is_listen, entry.turn_id,
                            current_cache_len, ctx_omni->system_preserve_length,
                            ctx_omni->unit_history.size());
    } else {
        print_with_timestamp("[SW] WARNING: unit_end: unit_id=%d has zero length (start=%d, current=%d), not recorded\n",
                            ctx_omni->pending_unit_id, ctx_omni->pending_unit_start_cache_len, current_cache_len);
    }
    
    ctx_omni->pending_unit_id = -1;
    ctx_omni->pending_unit_start_cache_len = 0;
    ctx_omni->next_unit_id++;
}

/**
 * 注册 system prompt
 * 在 system prompt prefill 完成后调用，记录保护长度
 */
void sliding_window_register_system_prompt(struct omni_context * ctx_omni) {
    if (!ctx_omni) return;
    
    ctx_omni->system_preserve_length = get_cache_length(ctx_omni);
    print_with_timestamp("[SW] system_prompt registered: preserve_length=%d (will be protected from sliding)\n",
                        ctx_omni->system_preserve_length);
}

/**
 * 从 KV cache 中删除指定数量的 tokens
 * 删除位于 [preserve, preserve + length) 区间的 tokens
 *
 * 实现要点：
 *   1. llama_memory_seq_rm 只是把指定区间的 KV 标记为空，
 *      并不会移动后面 token 的 position；
 *   2. 因此必须紧接着调用 llama_memory_seq_add(... , -length)，
 *      把 [preserve + length, cache_len_before) 范围内剩余 token 的 position
 *      整体向前平移 length，使 KV 中的 position 重新连续；
 *   3. 否则下一次 llama_decode 会报
 *      "inconsistent sequence positions: X = old_pmax, Y = n_past, requires Y = X + 1"
 *      这与 kv_cache_slide_window 里采用的策略保持一致。
 */
bool sliding_window_drop_tokens_from_cache(struct omni_context * ctx_omni, int length) {
    if (!ctx_omni || !ctx_omni->ctx_llama || length <= 0) {
        print_with_timestamp("[SW] drop_tokens: invalid params (length=%d)\n", length);
        return false;
    }

    if (omni_requires_snapshot_rollover(ctx_omni)) {
        print_with_timestamp("[SW] drop_tokens: hybrid/M-RoPE memory cannot seq_add, performing snapshot rollover\n");
        return omni_restore_system_state_snapshot(ctx_omni, /*reset_tts_and_t2w=*/ true);
    }
    
    int cache_len_before = get_cache_length(ctx_omni);
    int preserve = ctx_omni->system_preserve_length;
    
    if (cache_len_before <= preserve) {
        print_with_timestamp("[SW] drop_tokens: cache_len=%d <= preserve=%d, nothing to drop\n",
                            cache_len_before, preserve);
        return false;
    }
    
    int available = cache_len_before - preserve;
    if (available < length) {
        print_with_timestamp("[SW] drop_tokens: cannot drop %d tokens, only %d available (cache=%d, preserve=%d)\n",
                            length, available, cache_len_before, preserve);
        return false;
    }
    
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem) {
        print_with_timestamp("[SW] drop_tokens: failed to get llama memory\n");
        return false;
    }
    
    // 1) 删除 [preserve, preserve + length) 区间的 KV
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
    bool success = llama_memory_seq_rm(mem, 0, preserve, preserve + length);
    
    if (success) {
        // 2) 把后段 [preserve + length, cache_len_before) 的 position
        //    整体往前平移 length，保证 KV 中 position 连续，下一次 decode 不会触发
        //    "inconsistent sequence positions" 错误。
        //    与 kv_cache_slide_window 的处理方式一致。
        if (cache_len_before > preserve + length) {
            llama_memory_seq_add(mem, 0, preserve + length, cache_len_before, -length);
        }
        omni_speculative_shift_kv(ctx_omni, preserve, preserve + length, cache_len_before, -length);

        ctx_omni->n_past = cache_len_before - length;

        // position_offset 字段已不再用于位置修正，仅保留累计值用于诊断/兼容旧日志
        ctx_omni->position_offset += length;

        print_with_timestamp("[SW] drop_tokens: SUCCESS, dropped %d tokens from [%d, %d), shifted [%d, %d) by -%d, cache %d -> %d\n",
                            length, preserve, preserve + length,
                            preserve + length, cache_len_before, length,
                            cache_len_before, ctx_omni->n_past);
    } else {
        print_with_timestamp("[SW] drop_tokens: FAILED to drop %d tokens\n", length);
    }
    
    return success;
}

/**
 * 删除指定的 unit
 */
static bool sliding_window_drop_unit(struct omni_context * ctx_omni, int unit_id) {
    if (!ctx_omni) return false;
    
    // 查找 unit
    auto it = std::find_if(ctx_omni->unit_history.begin(), ctx_omni->unit_history.end(),
                          [unit_id](const UnitEntry& e) { return e.unit_id == unit_id; });
    
    if (it == ctx_omni->unit_history.end()) {
        print_with_timestamp("[SW] drop_unit: unit_id=%d not found\n", unit_id);
        return false;
    }
    
    int total_len = it->length;
    if (total_len <= 0) {
        print_with_timestamp("[SW] drop_unit: unit_id=%d has zero length, removing from history\n", unit_id);
        ctx_omni->unit_history.erase(it);
        return false;
    }
    
    int cache_before = get_cache_length(ctx_omni);
    if (!sliding_window_drop_tokens_from_cache(ctx_omni, total_len)) {
        print_with_timestamp("[SW] drop_unit: failed to drop %d tokens for unit_id=%d\n", total_len, unit_id);
        return false;
    }
    if (ctx_omni->unit_history.empty()) {
        return true; // Snapshot rollover invalidated the unit iterator.
    }
    
    int cache_after = get_cache_length(ctx_omni);
    print_with_timestamp("[SW] 🗑️ DROPPED unit_id=%d type=%s len=%d gen_tokens=%zu | cache %d -> %d, offset=%d\n",
                        it->unit_id, it->type.c_str(), it->length, it->generated_tokens.size(),
                        cache_before, cache_after, ctx_omni->position_offset);
    
    ctx_omni->unit_history.erase(it);
    return true;
}

/**
 * 🔧 [turn 级滑窗] 删除最早的一个已完成 turn（按 turn 粒度一次性丢）
 *
 * 行为：
 *   1. 在 unit_history 里找到第一条非 system unit 的 turn_id（记为 earliest）。
 *   2. 如果 earliest >= current_turn_id，说明 unit_history 里只剩下当前还没收尾的 turn，
 *      这种情况下函数返回 false，交给上层退化成按 unit 删。
 *   3. 否则收集"前缀"中所有非 system 且 turn_id == earliest 的 unit，把它们的 length
 *      累加起来一次性从 KV cache 中丢掉，并从 unit_history 里擦除对应条目。
 *
 * 设计依据：
 *   - UnitEntry 是按时间顺序 push 进 unit_history 的，turn_id 单调不降，
 *     所以最小 turn_id 的 unit 一定集中在 unit_history 的前缀段。
 *   - 用一次 sliding_window_drop_tokens_from_cache(total_len) 来移动 KV，
 *     比 per-unit 循环调用更省：只做一次 llama_memory_seq_rm + 一次 seq_add。
 *
 * @return true 成功丢掉一个完整 turn；false 表示当前没有"已完成且非 system"的 turn 可丢
 */
static bool sliding_window_drop_next_turn(struct omni_context * ctx_omni) {
    if (!ctx_omni || ctx_omni->unit_history.empty()) {
        return false;
    }

    // 1) 找到最早一条非 system unit 的 turn_id
    int earliest_turn = -1;
    for (const auto & e : ctx_omni->unit_history) {
        if (e.type == "system") continue;
        earliest_turn = e.turn_id;
        break;
    }
    if (earliest_turn < 0) {
        // 只剩 system 条目，没什么可丢的
        return false;
    }

    // 2) 判断这个 turn 是否已经完结
    //    - current_turn_id 指向"正在构建中的 turn"，它 ≥ earliest_turn
    //    - 只有当 earliest_turn < current_turn_id 时，earliest_turn 才真正已经收尾，
    //      这时按 turn 一次性丢掉才安全（不会把活跃轮次从中间砍半）
    //    - 否则（只剩当前 turn）返回 false，让 enforce 退化到按 unit 丢
    if (earliest_turn >= ctx_omni->current_turn_id) {
        print_with_timestamp("[SW] drop_next_turn: only current turn (turn_id=%d) left in history, "
                             "fall back to unit-level drop\n", earliest_turn);
        return false;
    }

    // 3) 收集前缀里所有 turn_id == earliest_turn 的非 system unit
    //    （遇到 turn_id 更大的 unit 就停；system 单独跳过但不打断）
    int total_len = 0;
    int n_units   = 0;
    for (const auto & e : ctx_omni->unit_history) {
        if (e.type == "system") continue;
        if (e.turn_id != earliest_turn) break;
        total_len += e.length;
        n_units++;
    }

    if (total_len <= 0 || n_units == 0) {
        // 理论上不会走到这里（turn 内若全是零长度 unit 也没必要丢），保底
        print_with_timestamp("[SW] drop_next_turn: turn_id=%d has no droppable length (n_units=%d)\n",
                             earliest_turn, n_units);
        return false;
    }

    int cache_before = get_cache_length(ctx_omni);
    if (!sliding_window_drop_tokens_from_cache(ctx_omni, total_len)) {
        print_with_timestamp("[SW] drop_next_turn: drop_tokens_from_cache failed "
                             "(turn_id=%d, total_len=%d)\n", earliest_turn, total_len);
        return false;
    }
    if (ctx_omni->unit_history.empty()) {
        return true;
    }

    // 4) 从 unit_history 里擦除刚刚丢掉的 n_units 条非 system unit（保留可能混入的 system 条目）
    int removed = 0;
    for (auto it = ctx_omni->unit_history.begin();
         it != ctx_omni->unit_history.end() && removed < n_units; ) {
        if (it->type == "system") { ++it; continue; }
        if (it->turn_id != earliest_turn) break;  // 防御性：不该跨 turn
        it = ctx_omni->unit_history.erase(it);
        removed++;
    }

    int cache_after = get_cache_length(ctx_omni);
    print_with_timestamp("[SW] 🗑️ DROPPED turn_id=%d: %d units, %d tokens | cache %d -> %d, "
                         "remaining_units=%zu, current_turn_id=%d\n",
                         earliest_turn, n_units, total_len,
                         cache_before, cache_after,
                         ctx_omni->unit_history.size(), ctx_omni->current_turn_id);
    return true;
}

/**
 * 删除最早的一个非 system unit
 */
static bool sliding_window_drop_next_unit(struct omni_context * ctx_omni) {
    if (!ctx_omni) return false;
    
    for (const auto& entry : ctx_omni->unit_history) {
        // 跳过 system 类型
        if (entry.type == "system") {
            print_with_timestamp("[SW] drop_next_unit: skipping system unit_id=%d\n", entry.unit_id);
            continue;
        }
        
        print_with_timestamp("[SW] drop_next_unit: attempting to drop unit_id=%d\n", entry.unit_id);
        if (sliding_window_drop_unit(ctx_omni, entry.unit_id)) {
            return true;
        }
    }
    
    print_with_timestamp("[SW] drop_next_unit: no droppable unit found in %zu units\n", ctx_omni->unit_history.size());
    return false;
}

/**
 * 执行滑动窗口策略
 * 当 cache 长度超过高水位线时，循环移除最早的 unit，直到降到低水位线以下
 * 
 * @return true 如果执行了滑窗操作，false 如果没有需要滑窗
 */
bool sliding_window_enforce(struct omni_context * ctx_omni) {
    if (!ctx_omni) return false;
    
    const auto& cfg = ctx_omni->sliding_window_config;
    
    // 检查是否启用滑窗
    if (cfg.mode == "off") {
        return false;
    }
    
    int cache_len_before = get_cache_length(ctx_omni);
    
    // 检查是否超过高水位线
    if (cache_len_before <= cfg.high_water_tokens) {
        return false;  // 未超过高水位线，不触发
    }

    if (omni_requires_snapshot_rollover(ctx_omni)) {
        print_with_timestamp("[SW] ⚡ HYBRID/M-ROPE ROLLOVER: cache=%d > high_water=%d -> restoring system snapshot\n",
                             cache_len_before, cfg.high_water_tokens);
        if (!omni_restore_system_state_snapshot(ctx_omni, /*reset_tts_and_t2w=*/ true)) {
            return false;
        }
        ctx_omni->sliding_event_count++;
        ctx_omni->total_dropped_tokens += std::max(0, cache_len_before - ctx_omni->n_past);
        return true;
    }
    
    // 🔧 [增量开发] 只有新增的 "turn" 模式才走 turn-first / unit-fallback 的新路径，
    //   其它任何已有模式（"basic"/"context"/未来扩展）继续按 unit 粒度丢，保证老行为一字不动。
    const bool turn_mode = (cfg.mode == "turn");

    if (turn_mode) {
        print_with_timestamp("[SW] ⚡ SLIDING TRIGGERED: mode=turn cache=%d > high_water=%d, target=low_water=%d, "
                            "current_turn_id=%d, units=%zu\n",
                            cache_len_before, cfg.high_water_tokens, cfg.low_water_tokens,
                            ctx_omni->current_turn_id, ctx_omni->unit_history.size());
    } else {
        // 老日志格式保持原样，避免已有分析脚本/对照测试被扰动
        print_with_timestamp("[SW] ⚡ SLIDING TRIGGERED: cache=%d > high_water=%d, target=low_water=%d\n",
                            cache_len_before, cfg.high_water_tokens, cfg.low_water_tokens);
    }

    // 命名约定（与 omni_context 字段对齐，避免 turn / 非 turn 两套含义混淆）：
    //   dropped_turns      : 本次 enforce 里"整 turn 丢"成功的次数
    //   dropped_units      : 本次 enforce 里被移除的 UnitEntry 总条目数
    //                        （turn 模式 = 整 turn 丢带走的 + fallback 丢的；非 turn 模式 = 按 unit 丢的）
    //   unit_fallbacks     : 仅 turn 模式 —— 整 turn 丢不动退化到按 unit 丢的次数
    int dropped_turns   = 0;
    int dropped_units   = 0;
    int unit_fallbacks  = 0;
    int cache_len = cache_len_before;

    while (cache_len > cfg.low_water_tokens) {
        bool dropped_one = false;

        if (turn_mode) {
            // 🔧 [turn 级滑窗 + unit 级兜底]
            //   - 主策略：整 turn 丢（把"用户输入 + 模型回复"当一块记忆），语义连贯；
            //   - 兜底：当 unit_history 里只剩下当前还没收尾的 turn（drop_next_turn 返回 false）
            //     时退化到按 unit 丢，避免"一轮超长、整 turn 又丢不动"把长对话卡死。
            int units_before = (int)ctx_omni->unit_history.size();
            if (sliding_window_drop_next_turn(ctx_omni)) {
                dropped_turns++;
                dropped_units += units_before - (int)ctx_omni->unit_history.size();
                dropped_one = true;
            } else if (sliding_window_drop_next_unit(ctx_omni)) {
                unit_fallbacks++;   // fallback 计数（turn 模式专属）
                dropped_units++;    // 同时计入总量
                dropped_one = true;
            }
        } else {
            // 原有行为：按 unit 丢（basic / context / 其它未列模式）
            if (sliding_window_drop_next_unit(ctx_omni)) {
                dropped_units++;
                dropped_one = true;
            }
        }

        if (!dropped_one) {
            print_with_timestamp("[SW] enforce_window: no more %s to drop, stopping (cache=%d, units=%zu)\n",
                                turn_mode ? "turns/units" : "units",
                                cache_len, ctx_omni->unit_history.size());
            break;
        }
        cache_len = get_cache_length(ctx_omni);
    }

    // 兼容旧返回语义：是否发生过任意"丢"动作
    int dropped_actions = dropped_turns + (turn_mode ? unit_fallbacks : dropped_units);
    if (dropped_units > 0 || dropped_turns > 0) {
        // 更新统计
        ctx_omni->sliding_event_count++;
        ctx_omni->total_dropped_tokens    += cache_len_before - cache_len;
        ctx_omni->total_dropped_units     += dropped_units;     // 两种模式语义统一：被移除的 UnitEntry 总数
        ctx_omni->total_dropped_turns     += dropped_turns;     // 仅 turn 模式 > 0
        ctx_omni->total_unit_fallbacks    += unit_fallbacks;    // 仅 turn 模式 > 0

        // 一致性检查
        int expected = ctx_omni->system_preserve_length;
        for (const auto& u : ctx_omni->unit_history) {
            expected += u.length;
        }
        bool is_consistent = (expected == cache_len);

        if (turn_mode) {
            print_with_timestamp("[SW] ✅ SLIDING DONE: cache %d -> %d, "
                                "dropped %d turns + %d unit-fallbacks (total %d unit entries removed), "
                                "remaining %zu units | consistency: expected=%d actual=%d %s\n",
                                cache_len_before, cache_len,
                                dropped_turns, unit_fallbacks, dropped_units,
                                ctx_omni->unit_history.size(),
                                expected, cache_len, is_consistent ? "✓" : "✗ MISMATCH!");
        } else {
            // 保持老日志格式不变，方便已有分析脚本 / 对照测试
            print_with_timestamp("[SW] ✅ SLIDING DONE: cache %d -> %d, dropped %d units, remaining %zu units | "
                                "consistency: expected=%d actual=%d %s\n",
                                cache_len_before, cache_len, dropped_units,
                                ctx_omni->unit_history.size(),
                                expected, cache_len, is_consistent ? "✓" : "✗ MISMATCH!");
        }

        if (!is_consistent) {
            print_with_timestamp("[SW] ❌ CONSISTENCY ERROR! preserve=%d + sum(units)=%d != cache=%d, offset=%d\n",
                                ctx_omni->system_preserve_length,
                                expected - ctx_omni->system_preserve_length,
                                cache_len, ctx_omni->position_offset);
        }
    }

    return dropped_actions > 0;
}

//
// omni main
//
// ============================================================================
// ===== DUPLEX PIPELINE - 前置声明与结构体定义 ===============================
// 完整实现位于本文件后段 "===== DUPLEX PIPELINE (Stage 1) ====" 区域。
// 这里的前置声明让 omni_stop_threads / omni_free（它们位于 duplex 实现之前）
// 能够安全引用 DuplexPipeline 成员和 duplex_stop_threads 函数。
// ============================================================================

struct DuplexEncodeReq {
    std::string aud_fname;
    std::shared_ptr<const audition_audio_u8> aud_wav;  // In-memory WAV, exclusive with aud_fname.
    std::string img_fname;
    std::shared_ptr<const vision_image_u8> raw_rgb;
    std::string user_text;
    int         index;
    int         max_slice_nums;  // -1 = 使用全局
};

struct DuplexPrefillPacket {
    std::vector<std::vector<float>> vision_embed;  // [0]=overview, [1..]=slices
    OmniVisionGridInfo              vision_grid;
    std::vector<float>              audio_embed;
    std::string                     user_text;
    int                             index = 0;
    uint64_t                        generation = 0;
#ifdef __ANDROID__
    double vpm_ms = 0, apm_ms = 0, prefill_ms = 0;
    int prefill_tok = 0;
    bool silent_elided = false;
    bool encode_error = false;
#endif
};

struct DuplexAudioTask {
    using clock = std::chrono::steady_clock;

    DuplexEncodeReq request;
    std::unique_ptr<DuplexPrefillPacket> packet = std::make_unique<DuplexPrefillPacket>();
    uint64_t generation = 0;
    clock::time_point submitted = clock::now();
    uint64_t vision_seq = 0;
    bool vision_requested = false;
    bool vision_required_for_event = false;
    bool has_audio_or_text = false;
};

struct DuplexVisionJob {
    using clock = std::chrono::steady_clock;

    std::string img_fname;
    std::shared_ptr<const vision_image_u8> raw_rgb;
    int         index = 0;
    int         max_slice_nums = -1;
    uint64_t    generation = 0;
    uint64_t    seq = 0;
    clock::time_point submitted_at = clock::now();
    bool        required_for_event = false;
};

struct DuplexReadyVision {
    using clock = std::chrono::steady_clock;

    std::vector<std::vector<float>> vision_embed;
    OmniVisionGridInfo              vision_grid;
    int         index = 0;
    uint64_t    generation = 0;
    uint64_t    seq = 0;
    clock::time_point submitted_at = clock::now();
    clock::time_point ready_at = clock::now();
    double      encode_ms = 0.0;
    bool        required_for_event = false;
};

using DuplexAudioQueue = OmniStageQueue<DuplexAudioTask>;

struct DuplexDecodeReq {
    bool               generate_audio = true;
    std::string        debug_dir;
    int                round_idx = -1;
    int                frame_id = -1;
    uint64_t           generation = 0;
    std::atomic<bool>  done{false};
    std::atomic<bool>  ok{false};
};

// Duplex Stage 3: 特殊 token 的 embedding 查表。
// 仅在 duplex 路径启动后懒加载；失败时 initialized=false，fused prefill 路径
// 会回退到 per-chunk 多次 llama_decode 的老逻辑，保证永远不退化。
struct DuplexTokenEmbCache {
    bool initialized = false;
    int  hidden_size = 0;
    // text → embedding buffer（length = n_tokens * hidden_size）。
    // key 是 duplex_do_prefill_one 里用到的固定字符串："<unit><image>" / "</image>" / "<slice>" / "</slice>" / "\n" / "<unit>"
    std::unordered_map<std::string, std::vector<float>> text_emb;
    std::unordered_map<std::string, int>                text_ntok;
    // On-demand token_embd.weight row dequantization metadata for fused event_text
    std::string   gguf_path;
    uint64_t      tok_embd_file_offset   = 0;
    size_t        tok_embd_bytes_per_row = 0;
    int64_t       tok_embd_vocab         = 0;
    enum ggml_type tok_embd_type         = GGML_TYPE_COUNT;
    std::unordered_map<llama_token, std::vector<float>> tok_row_cache;
};

struct DuplexPipeline {
    // ---------- control ----------
    std::atomic<bool> running{false};
    std::atomic<bool> llm_exited{false};

    // Audio-first encoder lanes:
    // - audio_queue is strict FIFO (single-owner DuplexAudioTask) so audio units never block on VPM.
    // - vision_mtx is a strict leaf lock protecting the bounded 1-slot latest-frame-wins
    //   pending/ready vision slots and drop-stale telemetry (never nested with llm_mtx/llama_mtx/speek_mtx).
    std::mutex encoder_submit_mtx;
    DuplexAudioQueue audio_queue{4};
    std::atomic<int> pending_audio_count{0};

    std::mutex vision_mtx;
    std::condition_variable vision_cv;
    bool vision_stopped = false;
    int  vision_budget_ms = 400;
    uint64_t next_vision_seq = 0;
    // Vision sequence retirement state (all guarded by vision_mtx):
    // - in_flight_vision_seq: seq currently executing on vision_thread (0 if idle).
    // - vision_retired_watermark: contiguous prefix [1..watermark] where every seq has
    //   finished (encoded, dropped, cancelled, or errored). Never advances past in_flight_vision_seq.
    // - vision_out_of_order_finished: finished seqs above vision_retired_watermark.
    uint64_t in_flight_vision_seq = 0;
    uint64_t vision_retired_watermark = 0;
    std::set<uint64_t> vision_out_of_order_finished;
    DuplexVisionJob::clock::time_point last_vision_submitted_at{};
    // Mandatory explicit image+text events: strict FIFO queue + per-seq ready map so
    // back-to-back events never overwrite each other and camera traffic never displaces them.
    std::deque<DuplexVisionJob> event_vision_queue;
    std::unordered_map<uint64_t, DuplexReadyVision> ready_event_visions;
    // Best-effort 1-slot latest-frame-wins camera lane.
    std::optional<DuplexVisionJob>   vision_pending;
    std::optional<DuplexReadyVision> ready_vision;
    OmniDuplexVisionStats            vision_stats;

    std::thread vision_thread;
    std::thread audio_thread;

    std::thread llm_thread;
    std::queue<std::unique_ptr<DuplexPrefillPacket>> prefill_queue;
    std::deque<OmniDuplexFrameTag> legacy_frames;
    std::mutex llm_mtx;
    std::condition_variable llm_cv;
    static constexpr int PREFILL_CAP = 32;

    DuplexDecodeReq * pending_decode = nullptr;
    std::condition_variable decode_done_cv;

    // Stage 3: special-token embedding 查表（懒加载）
    DuplexTokenEmbCache emb_cache;

    // Frames admitted to the audio lane, including completed packets
    // awaiting LLM prefill. Retire each frame after prefill or cancellation.
    std::atomic<int> in_flight_prefill{0};
    std::condition_variable in_flight_cv;
};

static void duplex_discard_stale_vision(omni_context * ctx, DuplexPipeline & dup, bool stop_lane = false);

static void duplex_start_threads(omni_context * ctx_omni, common_params * params);
static void duplex_stop_threads(omni_context * ctx_omni);
static bool duplex_prefill(omni_context * ctx_omni,
                           const std::string & aud_fname,
                           const std::string & img_fname,
                           int index, int max_slice_nums,
                           const std::string & user_text, const OmniDuplexFrameTag * tag,
                           std::shared_ptr<const vision_image_u8> raw_rgb,
                           std::shared_ptr<const audition_audio_u8> aud_wav);
static bool duplex_decode(omni_context * ctx_omni,
                          const std::string & debug_dir,
                          int round_idx, bool generate_audio, const OmniDuplexFrameTag * tag);

// 读取 omni_output 互斥
std::mutex buffer_mutex;

void print_with_timestamp(const char* format, ...)
{
    // 获取当前时间
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    
    // 格式化时间戳
    std::tm buf;
#ifdef _WIN32
    localtime_s(&buf, &in_time_t);
#else
    localtime_r(&in_time_t, &buf);
#endif
    char timestamp[16] = {};
    std::strftime(timestamp, sizeof(timestamp), "%H:%M:%S", &buf);

    // Keep timestamp and message together across the init lanes.
    static std::mutex output_mutex;
    const std::lock_guard<std::mutex> lock(output_mutex);
    std::printf("%s.%03d ", timestamp, static_cast<int>(ms.count()));
    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
}

static struct llama_model * llama_init(common_params * params, std::string model_path) {
    llama_model_params model_params = common_model_params_to_llama(*params);
    llama_model * model = llama_load_model_from_file(model_path.c_str(), model_params);
    if (model == NULL) {
        LOG_ERR("%s: unable to load model\n" , __func__);
        return NULL;
    }
    return model;
}

// TTS专用模型加载 - 支持独立的GPU层数设置，并隔离 LLM 的 MoE / Hexagon 配置
static llama_model * llama_init_tts(common_params * params, const std::string & model_path,
                                    int n_gpu_layers_override, ggml_backend_dev_t vulkan) {
    llama_model_params model_params = common_model_params_to_llama(*params);
    model_params.partial_load = true;  // TTS GGUF contains extra tensors (emb_code, head_code, projector_*) beyond standard llama

    // Isolate TTS from the LLM's LES MoE / residual projection configuration
    model_params.moe_experts_path    = nullptr;
    model_params.moe_slot_bank       = 0;
    model_params.residual_proj_path  = nullptr;
    model_params.residual_proj_scale = 0.0f;

    if (n_gpu_layers_override >= 0) {
        model_params.n_gpu_layers = n_gpu_layers_override;
    }
    ggml_backend_dev_t devices[] = { vulkan, nullptr };
    if (model_params.n_gpu_layers == 0 || vulkan) {
        // An empty list selects CPU. A Vulkan override excludes target accelerators and placements.
        model_params.devices = devices;
        model_params.tensor_buft_overrides = nullptr;
        model_params.tensor_split = nullptr;
        model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
        model_params.main_gpu = vulkan ? 0 : -1;
    }

    llama_model * model = llama_load_model_from_file(model_path.c_str(), model_params);
    if (model == NULL) {
        LOG_ERR("%s: unable to load TTS model\n" , __func__);
        return NULL;
    }
    return model;
}

llama_context_params omni_duplex_htp_context_params(llama_context_params params, const char * kv_override,
                                                   bool paging_env_selected) {
    if (kv_override && *kv_override) {
        const std::string_view value(kv_override);
        if (value == "f16") {
            params.type_k = params.type_v = GGML_TYPE_F16;
        } else if (value == "q8_0") {
            params.type_k = params.type_v = GGML_TYPE_Q8_0;
        } else {
            LOG_WRN("omni_init: invalid OMNI_KV_TYPE; expected f16 or q8_0, keeping configured KV types\n");
        }
    }

    // At 4096 tokens the resident Q8_0 cache for MiniCPM-o 5.5 costs 42.5 MiB.
    // Keep the backing stable during duplex turns unless the caller selected paging.
    if (params.n_ctx > 0 && params.n_ctx <= 4096 &&
            params.type_k == GGML_TYPE_Q8_0 && params.type_v == GGML_TYPE_Q8_0 &&
            !params.kv_paged_explicit && !paging_env_selected) {
        params.kv_paged = false;
        params.kv_paged_explicit = true;
    }
    return params;
}

static int32_t tts_env_int(const char * name, int32_t min, int32_t max, int32_t fallback) {
    const char * raw = common_runtime_config::raw_env(name);
    int32_t value;
    if (common_runtime_config::parse_i32_env(raw, value) && value >= min && value <= max) {
        return value;
    }
    if (raw && *raw) {
        LOG_WRN("TTS: ignoring invalid %s (expected %d through %d)\n", name, min, max);
    }
    return fallback;
}

int32_t omni_tts_vulkan_layers() {
    return tts_env_int("OMNI_TTS_N_GPU_LAYERS", 0, INT32_MAX, -1);
}

llama_context_params omni_tts_context_params(llama_context_params params) {
    params.embeddings_only = true;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.n_batch = std::min<uint32_t>(params.n_batch, 512);
    params.n_ubatch = std::min<uint32_t>(params.n_ubatch, 512);
    const int32_t threads = tts_env_int("OMNI_TTS_N_THREADS", 1, GGML_MAX_N_THREADS, 0);
    params.n_threads = threads > 0 ? threads : std::clamp<int32_t>(params.n_threads, 1, 4);
    params.n_threads_batch = threads > 0 ? threads : std::clamp<int32_t>(params.n_threads_batch, 1, 4);
    return params;
}

uint32_t omni_tts_threadpool_poll(bool is_android, bool duplex_mode, const char * env_override) {
    if (env_override && *env_override) {
        char * end = nullptr;
        errno = 0;
        const long value = std::strtol(env_override, &end, 10);
        if (errno == 0 && end != env_override && *end == '\0' && value >= 0 && value <= 100) {
            return static_cast<uint32_t>(value);
        }
        LOG_WRN("TTS: ignoring invalid OMNI_TTS_POLL (expected 0 through 100)\n");
    }
    // Keep intra-graph CPU barriers warm with a minimal spin tail (poll=1)
    // during active duplex TTS token bursts, while sleeping promptly between turns.
    return (is_android && duplex_mode) ? 1u : 0u;
}

bool omni_apply_cpumask_to_current_thread(const bool * cpumask, bool mask_valid) {
#if defined(__linux__)
    if (!mask_valid || cpumask == nullptr) {
        return false;
    }
    cpu_set_t current;
    CPU_ZERO(&current);
    if (sched_getaffinity(0, sizeof(current), &current) != 0) {
        return false;
    }
    cpu_set_t requested;
    CPU_ZERO(&requested);
    const int limit = std::min<int>(GGML_MAX_N_THREADS, CPU_SETSIZE);
    for (int i = 0; i < limit; ++i) {
        if (cpumask[i]) {
            CPU_SET(i, &requested);
        }
    }
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &requested, &current);
    if (CPU_COUNT(&effective) == 0) {
        return false;
    }
    return sched_setaffinity(0, sizeof(effective), &effective) == 0;
#else
    (void) cpumask;
    (void) mask_valid;
    return false;
#endif
}

static bool omni_apply_ctx_cpu_affinity(const omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->params || !ctx_omni->params->cpuparams.mask_valid) {
        return false;
    }
    return omni_apply_cpumask_to_current_thread(
        ctx_omni->params->cpuparams.cpumask, ctx_omni->params->cpuparams.mask_valid);
}

using OmniThreadpool = std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)>;
struct OmniContextThreadpoolPair {
    OmniThreadpool decode{nullptr, ggml_threadpool_free};
    OmniThreadpool batch{nullptr, ggml_threadpool_free};
};
static std::mutex omni_context_threadpools_mutex;
static std::unordered_map<const llama_context *, OmniContextThreadpoolPair> omni_context_threadpools;

static void omni_free_context_threadpool(llama_context * lctx) {
    if (!lctx) {
        return;
    }
    decltype(omni_context_threadpools)::node_type entry;
    {
        std::lock_guard<std::mutex> lock(omni_context_threadpools_mutex);
        entry = omni_context_threadpools.extract(lctx);
    }
    if (entry) {
        llama_synchronize(lctx);
        llama_detach_threadpool(lctx);
        entry.mapped().batch.reset();
        entry.mapped().decode.reset();
    }
}

static void omni_free_draft(omni_context * ctx_omni) {
    // Free speculative decoding state and draft model BEFORE freeing target ctx_llama / model
    if (ctx_omni->ctx_spec) {
        common_speculative_free(ctx_omni->ctx_spec);
        ctx_omni->ctx_spec = nullptr;
    }
    if (ctx_omni->owns_dft) {
        if (ctx_omni->ctx_dft) {
            omni_free_context_threadpool(ctx_omni->ctx_dft);
            llama_free(ctx_omni->ctx_dft);
            ctx_omni->ctx_dft = nullptr;
        }
        if (ctx_omni->model_dft) {
            llama_model_free(ctx_omni->model_dft);
            ctx_omni->model_dft = nullptr;
        }
        ctx_omni->owns_dft = false;
    }
}

static void omni_attach_context_threadpool(llama_context * lctx,
                                           const common_cpu_params & cpuparams,
                                           const common_cpu_params & cpuparams_batch,
                                           const llama_context_params & params) {
    const int decode_threads = params.n_threads;
    if (!lctx || (!cpuparams.mask_valid && !cpuparams_batch.mask_valid) || decode_threads <= 0) {
        return;
    }
    const int batch_threads = params.n_threads_batch > 0 ? params.n_threads_batch : decode_threads;

    auto tpp = ggml_threadpool_params_from_cpu_params(cpuparams);
    tpp.n_threads = decode_threads;
    if (!cpuparams.mask_valid) {
        std::memset(tpp.cpumask, 0, sizeof(tpp.cpumask));
    }
    OmniThreadpool decode_pool(
        cpuparams.mask_valid ? ggml_threadpool_new_scoped(&tpp) : ggml_threadpool_new(&tpp),
        ggml_threadpool_free);
    if (!decode_pool) {
        LOG_WRN("%s: failed to create scoped CPU threadpool\n", __func__);
        return;
    }

    ggml_threadpool_t decode_raw = decode_pool.get();
    ggml_threadpool_t batch_raw = decode_raw;
    OmniThreadpool batch_pool(nullptr, ggml_threadpool_free);
    const bool batch_differs =
        batch_threads != decode_threads ||
        cpuparams_batch.mask_valid != cpuparams.mask_valid ||
        cpuparams_batch.poll != cpuparams.poll ||
        cpuparams_batch.priority != cpuparams.priority ||
        cpuparams_batch.strict_cpu != cpuparams.strict_cpu ||
        (cpuparams_batch.mask_valid &&
         std::memcmp(cpuparams_batch.cpumask, cpuparams.cpumask, GGML_MAX_N_THREADS) != 0);
    if (batch_differs) {
        auto tpp_batch = ggml_threadpool_params_from_cpu_params(cpuparams_batch);
        tpp_batch.n_threads = batch_threads;
        if (!cpuparams_batch.mask_valid) {
            std::memset(tpp_batch.cpumask, 0, sizeof(tpp_batch.cpumask));
        }
        batch_pool.reset(cpuparams_batch.mask_valid
            ? ggml_threadpool_new_scoped(&tpp_batch)
            : ggml_threadpool_new(&tpp_batch));
        if (batch_pool) {
            batch_raw = batch_pool.get();
        }
    }

    {
        std::lock_guard<std::mutex> lock(omni_context_threadpools_mutex);
        omni_context_threadpools.insert_or_assign(
            lctx, OmniContextThreadpoolPair{std::move(decode_pool), std::move(batch_pool)});
    }
    // Under OpenMP, ggml_graph_compute indexes workers[0..n_threads-1] without
    // clamping against threadpool->n_threads. Ensure batch threads never exceed
    // the attached batch pool's capacity when falling back to decode_raw.
    const int effective_batch_threads = (batch_raw == decode_raw)
        ? std::min(batch_threads, decode_threads)
        : batch_threads;
    llama_set_n_threads(lctx, decode_threads, effective_batch_threads);
    llama_attach_threadpool(lctx, decode_raw, batch_raw);
}

static void omni_attach_tts_threadpool(omni_context * owner, llama_context * tts,
                                      const common_cpu_params & cpuparams, const llama_context_params & params,
                                      const omni::duplex_cpu::stage & budget, bool apply_cpumask,
                                      uint32_t tts_poll) {
    if (!tts) {
        return;
    }
    const auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const auto reg = cpu ? ggml_backend_dev_backend_reg(cpu) : nullptr;
    if (!reg) {
        return;
    }
    const auto pool_new = reinterpret_cast<decltype(&ggml_threadpool_new)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new"));
    const auto pool_free = reinterpret_cast<decltype(&ggml_threadpool_free)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"));
    if (!pool_new || !pool_free) {
        return;
    }

    auto tpp = ggml_threadpool_params_from_cpu_params(cpuparams);
    tpp.n_threads = params.n_threads;
    tpp.poll = tts_poll;
    ggml_threadpool * raw_pool = nullptr;
    decltype(&ggml_threadpool_free) free_fn = pool_free;
    if (budget.threads > 0) {
        raw_pool = omni::duplex_cpu::make_pool(budget, tpp.poll);
        free_fn = ggml_threadpool_free;
    } else if (apply_cpumask && cpuparams.mask_valid) {
        // ggml_threadpool_new_scoped applies sched_setaffinity on Android (__linux__).
        raw_pool = ggml_threadpool_new_scoped(&tpp);
        free_fn = ggml_threadpool_free;
    } else {
        // Keep TTS workers off a narrow non-prime mask when duplex TTS + vocoder
        // would oversubscribe the masked cores alongside MoE I/O.
        std::memset(tpp.cpumask, 0, sizeof(tpp.cpumask));
        raw_pool = pool_new(&tpp);
    }
    OmniThreadpool pool(raw_pool, free_fn);
    if (!pool) {
        LOG_WRN("%s: failed to create persistent TTS threadpool\n", __func__);
        return;
    }

    if (budget.threads > 0) {
#ifdef __ANDROID__
        if (__android_log_print) {
            __android_log_print(ANDROID_LOG_INFO, "OmniPerf",
                "Duplex TTS: %d pinned CPU threads (poll=%u)", budget.threads, tpp.poll);
        }
#else
        LOG_INF("Duplex TTS: %d pinned CPU threads (poll=%u)\n", budget.threads, tpp.poll);
#endif
    }
    ggml_threadpool_t pool_ptr = pool.get();
    {
        std::lock_guard<std::mutex> lock(omni_context_threadpools_mutex);
        omni_context_threadpools.insert_or_assign(
            tts, OmniContextThreadpoolPair{std::move(pool), OmniThreadpool{nullptr, ggml_threadpool_free}});
    }
    // The shared pool also bounds the workers available to OpenMP batch graphs.
    const int pool_n_threads = budget.threads > 0 ? budget.threads : tpp.n_threads;
    llama_set_n_threads(tts, params.n_threads, std::min(params.n_threads_batch, pool_n_threads));
    llama_attach_threadpool(tts, pool_ptr, pool_ptr);
    if (owner) {
        owner->tts_threadpool = pool_ptr;
        owner->tts_threadpool_n_threads = pool_n_threads;
    }
}

static void omni_free_tts_context(omni_context * owner, llama_context * tts) {
    if (owner) {
        owner->tts_threadpool = nullptr;
        owner->tts_threadpool_n_threads = 0;
    }
    omni_free_context_threadpool(tts);
    llama_free(tts);
}

bool omni_parallel_init_enabled() {
    const char * value = std::getenv("OMNI_PARALLEL_INIT");
    return value == nullptr || std::strcmp(value, "1") == 0;
}

bool omni_run_parallel_init(const std::array<omni_init_lane, 3> & lanes) {
    // The guard also joins Lane B if creating the Lane C thread fails.
    struct workers {
        std::thread vulkan;
        std::thread cpu;

        ~workers() {
            if (vulkan.joinable()) {
                vulkan.join();
            }
            if (cpu.joinable()) {
                cpu.join();
            }
        }
    };

    std::array<bool, 3> success{};
    const auto run = [&](size_t lane) {
        try {
            success[lane] = lanes[lane]();
        } catch (const std::exception & e) {
            LOG_ERR("omni_init: lane %zu failed: %s\n", lane, e.what());
        } catch (...) {
            LOG_ERR("omni_init: lane %zu failed with an unknown exception\n", lane);
        }
    };

    try {
        workers threads;
        threads.vulkan = std::thread(run, 1);
        threads.cpu = std::thread(run, 2);
        run(0);
    } catch (const std::system_error & e) {
        LOG_ERR("omni_init: could not start init workers: %s\n", e.what());
        return false;
    }
    return success[0] && success[1] && success[2];
}

static bool omni_has_only_device(const std::vector<ggml_backend_dev_t> & devices, ggml_backend_dev_t device) {
    return devices.size() == 2 && devices[0] == device && devices[1] == nullptr;
}

static std::optional<std::string> omni_init_env(const char * name) {
    if (const char * value = std::getenv(name)) {
        return std::string(value);
    }
    return std::nullopt;
}

using vision_handle = std::unique_ptr<vision_ctx, decltype(&vision_free)>;

static vision_handle omni_load_vision(omni_context * ctx_omni, const std::string & path,
                                      double & lane_htp_ms, double & lane_vk_ms, bool share_htp) {
    const OmniScopedCpuAffinity vision_affinity(
        ctx_omni && ctx_omni->params ? ctx_omni->params->cpuparams.cpumask : nullptr,
        ctx_omni && ctx_omni->params && ctx_omni->params->cpuparams.mask_valid);
    using clock = std::chrono::steady_clock;
    auto elapsed_ms = [](clock::time_point start) {
        return std::chrono::duration<double, std::milli>(clock::now() - start).count();
    };
    std::string vision_lower = path;
    std::transform(vision_lower.begin(), vision_lower.end(), vision_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const bool is_pad4320_gguf = (vision_lower.find("pad4320") != std::string::npos);
    const char * htp_vision_env = std::getenv("OMNI_VISION_ALLOW_HTP");
    const bool htp_env_disabled = (htp_vision_env != nullptr && std::strcmp(htp_vision_env, "0") == 0);
    const bool allow_htp_shared = share_htp && is_pad4320_gguf && !htp_env_disabled &&
                                  ctx_omni->ctx_llama != nullptr;

    vision_context_params vparams;
    vparams.use_gpu           = true;
    vparams.verbosity         = GGML_LOG_LEVEL_INFO;
    vparams.coreml_model_path = nullptr;
    vparams.allow_htp_shared  = allow_htp_shared;
    vparams.compute_mtx       = allow_htp_shared ? &ctx_omni->llama_mtx : nullptr;
    vparams.vulkan_mtx        = &ctx_omni->vulkan_mtx;

    auto stage_started = clock::now();
    bool used_shared_htp = allow_htp_shared;
    vision_handle ctx_vision(vision_init(path.c_str(), vparams), vision_free);
    (allow_htp_shared ? lane_htp_ms : lane_vk_ms) += elapsed_ms(stage_started);
    if (ctx_vision == nullptr && allow_htp_shared) {
        LOG_WRN("%s: shared HTP vision_init failed (tight VMEM/rpcmem); retrying on non-HTP fallback\n",
                __func__);
        used_shared_htp          = false;
        vparams.allow_htp_shared = false;
        vparams.compute_mtx      = nullptr;
        vparams.vulkan_mtx       = &ctx_omni->vulkan_mtx;
        stage_started = clock::now();
        ctx_vision.reset(vision_init(path.c_str(), vparams));
        lane_vk_ms += elapsed_ms(stage_started);
    }
    if (ctx_vision) {
        const char * backend_name = vision_backend_name(ctx_vision.get());
        if (used_shared_htp && backend_name && std::strncmp(backend_name, "HTP", 3) == 0) {
            vision_set_compute_mutex(ctx_vision.get(), &ctx_omni->llama_mtx);
            print_with_timestamp("Vision: loaded pad4320 projector on %s (shared_htp=%d)\n",
                                 backend_name, 1);
        } else if (backend_name && std::strncmp(backend_name, "Vulkan", 6) == 0) {
            vision_set_compute_mutex(ctx_vision.get(), &ctx_omni->vulkan_mtx);
            print_with_timestamp("Vision: loaded projector on %s (shared_htp=0, vulkan_mtx=1)\n",
                                 backend_name);
        }
    }

    // 🔧 [batch encode 开关] 由 common_params 控制（默认关闭）
    if (ctx_vision) {
        vision_set_batch_encode(ctx_vision.get(), ctx_omni->params->vpm_batch_encode);
        if (used_shared_htp) {
            omni_attach_vision_htp_arbiter(ctx_omni, ctx_vision.get());
        }
    }

    // Set CoreML model path if available (for vision ANE acceleration)
    // Note: .mlmodelc is a directory, not a file, so use stat instead of ifstream
    if (ctx_vision && !ctx_omni->params->vision_coreml_model_path.empty()) {
        struct stat coreml_stat;
        if (stat(ctx_omni->params->vision_coreml_model_path.c_str(), &coreml_stat) == 0) {
            vision_set_coreml_model_path(ctx_vision.get(), ctx_omni->params->vision_coreml_model_path.c_str());
            LOG_INF("Vision CoreML model path set to: %s\n", ctx_omni->params->vision_coreml_model_path.c_str());
        } else {
            LOG_WRN("Vision CoreML model path does not exist: %s, skipping ANE\n", ctx_omni->params->vision_coreml_model_path.c_str());
        }
    }
    return ctx_vision;
}

bool omni_vision_loaded(const omni_context * ctx) {
    return ctx &&
           (ctx->ctx_vision.load(std::memory_order_acquire) != nullptr ||
            ctx->duplex_vision_hook_active.load(std::memory_order_acquire));
}

int omni_resolve_duplex_vision_budget_ms(int configured_budget_ms, const char * env_override) {
    int32_t parsed = configured_budget_ms;
    if (env_override != nullptr && *env_override != '\0') {
        int32_t env_val = 0;
        if (common_runtime_config::parse_i32_env(env_override, env_val)) {
            parsed = env_val;
        }
    }
    if (parsed < 0) {
        return -1;
    }
    return std::min(parsed, 60000);
}

bool omni_duplex_get_vision_stats(const omni_context * ctx, OmniDuplexVisionStats * out) {
    if (!ctx || !out) {
        return false;
    }
    std::lock_guard<std::mutex> lifecycle_lock(const_cast<omni_context *>(ctx)->duplex_lifecycle_mtx);
    if (!ctx->duplex) {
        return false;
    }
    std::lock_guard<std::mutex> vlock(ctx->duplex->vision_mtx);
    *out = ctx->duplex->vision_stats;
    return true;
}

void omni_duplex_set_encoder_hooks(omni_context * ctx,
                                   omni_duplex_vision_encode_hook_t vision_hook,
                                   omni_duplex_audio_encode_hook_t audio_hook) {
    if (!ctx) {
        return;
    }
    ctx->duplex_vision_encode_hook = std::move(vision_hook);
    ctx->duplex_audio_encode_hook = std::move(audio_hook);
    ctx->duplex_vision_hook_active.store(
        static_cast<bool>(ctx->duplex_vision_encode_hook), std::memory_order_release);
}

static uint64_t omni_vision_available_bytes() {
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.compare(0, 13, "MemAvailable:") == 0) {
            std::istringstream value(line.substr(13));
            uint64_t kib = 0;
            return value >> kib && kib <= UINT64_MAX / 1024 ? kib * 1024 : 0;
        }
    }
    return 0;
}

bool omni_enable_vision_with_memory_probe(omni_context * ctx, const std::string & path,
                                          const std::function<uint64_t()> & available_bytes,
                                          bool enforce_low_ram_ceiling) {
    if (!ctx || !ctx->params || ctx->session_stop_event.load()) {
        return false;
    }
    std::lock_guard<std::mutex> upgrade_lock(ctx->vision_upgrade_mtx);
    if (ctx->session_stop_event.load()) {
        return false;
    }
    if (omni_vision_loaded(ctx)) {
        return true;
    }

    try {
        std::error_code file_error;
        if (!std::filesystem::is_regular_file(path, file_error)) {
            return false;
        }
        const uintmax_t model_size = std::filesystem::file_size(path, file_error);
        if (file_error || model_size == 0) {
            return false;
        }

        // The live target and any validated speculative draft are already
        // accounted for by MemAvailable. Allow 200 MiB for staging above
        // the 600 MiB floor required after the encoder is loaded.
        constexpr uint64_t runtime_floor = 600 * 1024ULL * 1024;
        constexpr uint64_t staging_reserve = 800 * 1024ULL * 1024;
        const uint64_t available = available_bytes();
        if (available < staging_reserve ||
                model_size > available - staging_reserve) {
            LOG_WRN("%s: insufficient memory headroom for vision\n", __func__);
            return false;
        }

        double htp_ms = 0;
        double gpu_ms = 0;
        constexpr uint64_t shared_htp_headroom = 2 * 1024ULL * 1024 * 1024;
        const bool has_htp_headroom = available - model_size >= shared_htp_headroom;
        llama_moe_io_telemetry moe{};
        const bool has_moe_telemetry = (has_htp_headroom || enforce_low_ram_ceiling) &&
            llama_moe_get_io_telemetry(ctx->ctx_llama, &moe);
        if (enforce_low_ram_ceiling && (!has_moe_telemetry || moe.window_width <= 0 ||
                moe.window_width > 16 || moe.window_max_rows != 1)) {
            LOG_WRN("%s: live MoE window exceeds or cannot verify the low-RAM video ceiling\n", __func__);
            return false;
        }
        // The live voice window can grow before the first frame arrives. Keep
        // projector mappings off its HTP session at wide windows or when the
        // frame graph and camera would have little memory left after staging.
        const bool share_htp = omni_can_share_vision_htp(has_htp_headroom, has_moe_telemetry, moe.window_width);
        if (!share_htp) {
            LOG_INF("%s: isolating hot vision upgrade (W=%d, post-load estimate=%" PRIu64 " MiB)\n",
                    __func__, moe.window_width, (available - model_size) / (1024 * 1024));
        }
        auto staged = omni_load_vision(ctx, path, htp_ms, gpu_ms, share_htp);
        if (!staged || vision_n_mmproj_embd(staged.get()) != ctx->llm_n_embd) {
            return false;
        }
        if (available_bytes() < runtime_floor) {
            LOG_WRN("%s: insufficient memory after vision staging\n", __func__);
            return false;
        }

        {
            // Native compute boundary: prefill/decode and shared HTP access use
            // llama_mtx. Readers acquire the pointer once per media unit. Voice
            // units can remain queued or encoding audio across publication.
            // The stop path sets session_stop_event under speek_mtx.
            std::scoped_lock publish_lock(ctx->llama_mtx, ctx->speek_mtx);
            if (ctx->session_stop_event.load()) {
                return false;
            }
            const bool staged_on_htp = share_htp && std::strncmp(vision_backend_name(staged.get()), "HTP", 3) == 0;
            if (staged_on_htp || enforce_low_ram_ceiling) {
                llama_moe_io_telemetry live{};
                const bool has_live_telemetry = llama_moe_get_io_telemetry(ctx->ctx_llama, &live);
                if (!omni_can_share_vision_htp(true, has_live_telemetry, live.window_width) ||
                        (staged_on_htp && live.window_width > moe.window_width) ||
                        (enforce_low_ram_ceiling && (live.window_width > 16 || live.window_max_rows != 1))) {
                    LOG_WRN("%s: live MoE envelope no longer admits the staged vision context (W=%d)\n",
                            __func__, live.window_width);
                    return false;
                }
            }
            ctx->ctx_vision.store(staged.release(), std::memory_order_release);
        }
        return true;
    } catch (const std::exception & e) {
        LOG_ERR("%s: vision staging failed: %s\n", __func__, e.what());
        return false;
    }
}

bool omni_enable_vision(omni_context * ctx, const std::string & path, bool enforce_low_ram_ceiling) {
    return omni_enable_vision_with_memory_probe(ctx, path, omni_vision_available_bytes, enforce_low_ram_ceiling);
}

struct omni_context * omni_init(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                int tts_gpu_layers, const std::string & token2wav_device, bool duplex_mode,
                                llama_model * existing_model, llama_context * existing_ctx,
                                const std::string & base_output_dir, bool audio_use_gpu,
                                const std::string & prompt_cache_override) try {
    using clock = std::chrono::steady_clock;
    const auto started = clock::now();
    const auto elapsed_ms = [](clock::time_point since) {
        return std::chrono::duration<double, std::milli>(clock::now() - since).count();
    };

    // Serialize session startups, including registry changes and Vulkan fallback.
    static std::mutex init_mtx;
    const std::lock_guard<std::mutex> init_lock(init_mtx);
    print_with_timestamp("=== omni_init start\n");
    const bool want_parallel = omni_parallel_init_enabled();
    if (use_tts) {
        omni::flow::token2wav_load_backends();
    }
    llama_backend_init();
    llama_numa_init(params->numa);
    // Initialize CPU tables, feature detection and KMP_BLOCKTIME through the
    // selected CPU backend, including builds with dynamically loaded backends.
    const ggml_backend_ptr cpu_bootstrap(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!cpu_bootstrap) {
        LOG_ERR("omni_init: CPU backend initialization failed\n");
        return nullptr;
    }

    const auto vision_override = omni_init_env("Omni_BACKEND_DEVICE").value_or("");
    const auto audition_override = omni_init_env("MTMD_BACKEND_DEVICE").value_or("");
    const auto vision_htp = omni_init_env("OMNI_VISION_ALLOW_HTP");
    const auto env_prompt_cache = omni_init_env("OMNI_T2W_PROMPT_CACHE");
    const std::string resolved_prompt_cache = omni::flow::resolve_t2w_prompt_cache_override(
        prompt_cache_override, env_prompt_cache.value_or(""));
    const auto vocoder_device = omni_init_env("OMNI_VOC_DEVICE");
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
    const auto python_gpu = omni_init_env("PYTHON_T2W_GPU");
    const auto cuda_visible = omni_init_env("CUDA_VISIBLE_DEVICES");
#endif

    // Each lane fills only its own resource slots. Keep them private until the
    // join, then assemble the session. omni_free handles rollback in dependency order.
    auto pending = std::unique_ptr<omni_context, decltype(&omni_free)>(new omni_context(), omni_free);
    auto * ctx_omni = pending.get();
    ctx_omni->use_tts = use_tts;
#ifdef __ANDROID__
    std::string perf_prompt_cache = "none", perf_vocoder = "none";
    const char * perf_t2m_request = "none";
    const char * perf_vocoder_request = "none";
    int perf_nt = 0;
#endif

    auto file_exists_local = [](const std::string & p) -> bool {
        if (p.empty()) return false;
        std::ifstream f(p, std::ios::binary);
        return f.good();
    };
    auto first_existing_local = [&](const std::vector<std::string> & cands) -> std::string {
        for (const auto & c : cands) {
            if (file_exists_local(c)) return c;
        }
        return cands.empty() ? std::string() : cands.back();
    };
    auto strip_trailing_slashes = [](std::string p) -> std::string {
        while (p.size() > 1 && (p.back() == '/' || p.back() == '\\')) {
            p.pop_back();
        }
        return p;
    };
    auto parent_dir_local = [&](const std::string & p) -> std::string {
        std::string clean = strip_trailing_slashes(p);
        const size_t slash = clean.find_last_of("/\\");
        return (slash != std::string::npos && slash > 0) ? clean.substr(0, slash) : std::string();
    };
    std::string model_base_dir = ".";
    if (!params->model.path.empty()) {
        const std::string pdir = parent_dir_local(params->model.path);
        if (!pdir.empty()) {
            model_base_dir = pdir;
        }
    }
    // Support both flat layout (<bundle>/*.gguf) and Hexagon bundle layout (<bundle>/models/*.gguf)
    std::vector<std::string> sidecar_roots;
    auto add_sidecar_root = [&](const std::string & dir) {
        if (dir.empty()) return;
        std::string clean = strip_trailing_slashes(dir);
        if (std::find(sidecar_roots.begin(), sidecar_roots.end(), clean) == sidecar_roots.end()) {
            sidecar_roots.push_back(clean);
        }
    };
    add_sidecar_root(model_base_dir);
    add_sidecar_root(parent_dir_local(model_base_dir));
    if (!tts_bin_dir.empty()) {
        add_sidecar_root(parent_dir_local(tts_bin_dir));
    }
    auto expand_sidecar_cands = [&](const std::vector<std::string> & rel_paths) -> std::vector<std::string> {
        std::vector<std::string> cands;
        for (const auto & rel : rel_paths) {
            for (const auto & root : sidecar_roots) {
                cands.push_back(root + rel);
            }
        }
        if (cands.empty() && !rel_paths.empty()) {
            cands.push_back(model_base_dir + rel_paths.back());
        }
        return cands;
    };
    if (params->apm_model.empty()) {
        params->apm_model = first_existing_local(expand_sidecar_cands({
            "/audio/MiniCPM-o-5-audio-Q8_0.gguf",
            "/audio/MiniCPM-o-5-audio-F16.gguf",
            "/audio/minicpmo-apm.gguf",
            "/audio/MiniCPM-o-4_5-audio-F16.gguf",
        }));
    }
    if (media_type == 2 && params->vpm_model.empty()) {
        if (duplex_mode) {
            // The compact 16x head produces 64 tokens per square video frame.
            const char * override = std::getenv("OMNI_VISION_PRECISION");
            auto precision = omni_sidecars::parse_precision(override);
            if (precision == omni_sidecars::precision::f32 ||
                (override && *override && precision == omni_sidecars::precision::automatic)) {
                LOG_WRN("Vision: invalid OMNI_VISION_PRECISION (expected f16 or q8_0); using auto\n");
                precision = omni_sidecars::precision::automatic;
            }
            params->vpm_model = omni_sidecars::resolve_duplex_vision(sidecar_roots, precision);
            if (params->vpm_model.empty()) {
                LOG_WRN("Vision: no duplex projector found for OMNI_VISION_PRECISION=%s\n",
                        override && *override ? override : "auto");
            }
        } else {
            // The 4x head produces 256 tokens per square tile for simplex OCR/VQA.
            params->vpm_model = first_existing_local(expand_sidecar_cands({
                "/vision/MiniCPM-o-5-vision-4x-Q8_0-pad4320.gguf",
                "/vision/MiniCPM-o-5-vision-4x-F16-pad4320.gguf",
                "/vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf",
                "/vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
                "/vision/MiniCPM-o-5-vision-F16.gguf",
                "/vision/mmproj-model-f16.gguf",
                "/vision/MiniCPM-o-4_5-vision-F16.gguf",
            }));
        }
    }
    if (use_tts && params->tts_model.empty()) {
        std::vector<std::string> tts_cands;
        const std::string clean_tts_dir = strip_trailing_slashes(tts_bin_dir);
        for (const char * fname : {
                 "MiniCPM-o-5-tts-Q8_0.gguf",
                 "MiniCPM-o-5-tts-F16.gguf",
                 "MiniCPM-o-4_5-tts-F16.gguf" }) {
            if (!clean_tts_dir.empty()) {
                tts_cands.push_back(clean_tts_dir + "/" + fname);
            }
            for (const auto & root : sidecar_roots) {
                tts_cands.push_back(root + "/tts/" + fname);
            }
        }
        params->tts_model = first_existing_local(tts_cands);
    }

    const std::string projector_path = use_tts ? first_existing_local({
        tts_bin_dir + "/projector.gguf",
        tts_bin_dir + "/MiniCPM-o-5-projector-F16.gguf",
        tts_bin_dir + "/MiniCPM-o-4_5-projector-F16.gguf",
        params->tts_model,
    }) : std::string();
    std::string encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf, prompt_cache_gguf;
    std::string dev_t2m_lower = token2wav_device;
    std::transform(dev_t2m_lower.begin(), dev_t2m_lower.end(), dev_t2m_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::string coreml_model_path;
    bool all_files_exist = false;
    const char * precision_override = nullptr;
    const auto has_prompt_file = [](const std::string & path) {
        if (path.empty()) return false;
        std::ifstream stream(path, std::ios::binary);
        return stream.good() && stream.peek() != std::char_traits<char>::eof();
    };
    const int first_window = duplex_mode
        ? omni::flow::first_chunk_tokens(std::getenv("OMNI_T2W_FIRST_CHUNK_TOKENS"))
        : omni::flow::Token2Mel::kDt;
    const auto requested_nt = omni_init_env("OMNI_T2W_NT").value_or("");
    std::vector<std::string> prompt_caches;
    const auto find_prompt_bundle = [&](const std::string & t2w_dir) -> std::string {
        for (const auto & dir : {t2w_dir, t2w_dir + "/prompt_bundle_en", t2w_dir + "/prompt_bundle_zh"}) {
            omni::flow::Token2Mel::PromptBundle prompt;
            if (has_prompt_file(dir + "/spk_f32.bin") &&
                omni::flow::Token2Mel::load_prompt_bundle_dir(dir, prompt)) {
                return dir;
            }
        }
        return {};
    };
    std::string selected_prompt_bundle;
    if (use_tts) {
        precision_override = std::getenv("OMNI_T2W_PRECISION");
        const auto precision = omni_sidecars::parse_precision(precision_override);
        if (precision_override && *precision_override && precision == omni_sidecars::precision::automatic) {
            LOG_WRN("Token2Wav: invalid OMNI_T2W_PRECISION (expected f16, f32 or q8_0); using auto\n");
        }
        std::vector<std::string> candidates;
        const auto tts_root = parent_dir_local(tts_bin_dir.empty() ? parent_dir_local(params->tts_model) : tts_bin_dir);
        if (!tts_root.empty()) candidates.push_back(tts_root + "/token2wav-gguf");
        for (const auto & root : sidecar_roots) {
            const auto candidate = root + "/token2wav-gguf";
            if (std::find(candidates.begin(), candidates.end(), candidate) == candidates.end()) {
                candidates.push_back(candidate);
            }
        }
        candidates.push_back("tools/omni/token2wav-gguf");
        for (const auto & dir : candidates) {
            auto paths = omni_sidecars::resolve_token2wav(dir, precision);
            if (!paths) continue;
            auto caches = omni::flow::t2w_prompt_cache_candidates(
                dir, duplex_mode, resolved_prompt_cache, requested_nt);
            caches.erase(std::remove_if(caches.begin(), caches.end(), [](const std::string & path) {
                return !omni::flow::t2w_prompt_cache_is_usable(path);
            }), caches.end());
            auto bundle = caches.empty() ? find_prompt_bundle(dir) : std::string();
            if (caches.empty() && bundle.empty()) continue;
            ctx_omni->token2wav_model_dir = dir;
            encoder_gguf = std::move(paths.encoder);
            flow_matching_gguf = std::move(paths.flow_matching);
            flow_extra_gguf = std::move(paths.flow_extra);
            vocoder_gguf = std::move(paths.vocoder);
            prompt_caches = std::move(caches);
            selected_prompt_bundle = std::move(bundle);
            all_files_exist = true;
            break;
        }
        if (ctx_omni->token2wav_model_dir.empty()) ctx_omni->token2wav_model_dir = candidates.front();
        // CoreML 后端选择：通过 params->token2wav_coreml_model_path 控制。
        // - 空字符串（默认）：纯 GPU/GGUF 路径，不启用 CoreML。
        // - "auto"：自动在 token2wav-gguf 目录查找 CoreML 模型。
        // - 具体路径：使用指定 CoreML 模型。
        if (!params->token2wav_coreml_model_path.empty()) {
            if (params->token2wav_coreml_model_path == "auto") {
                // 与 GGUF 文件同级目录下查找
                std::string auto_pkg = ctx_omni->token2wav_model_dir + "/coreml_minicpmo45_t2w_dit.mlpackage";
                std::ifstream probe(auto_pkg + "/Manifest.json");
                if (probe.good()) {
                    coreml_model_path = auto_pkg;
                } else {
                    // fallback: 尝试带完整文件名
                    auto_pkg = ctx_omni->token2wav_model_dir + "/coreml_minicpmo45_t2w_dit_f16_chunk56_cache600.mlpackage";
                    std::ifstream probe2(auto_pkg + "/Manifest.json");
                    if (probe2.good()) {
                        coreml_model_path = auto_pkg;
                    } else {
                        print_with_timestamp("Token2Wav: CoreML auto mode, but no CoreML model found in %s\n",
                                             ctx_omni->token2wav_model_dir.c_str());
                    }
                }
            } else {
                coreml_model_path = params->token2wav_coreml_model_path;
            }
        }
        if (!coreml_model_path.empty()) {
            print_with_timestamp("Token2Wav: CoreML model = %s\n", coreml_model_path.c_str());
        }
    }

    std::string vision_lower = params->vpm_model;
    std::transform(vision_lower.begin(), vision_lower.end(), vision_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const bool allow_htp_vision = media_type == 2 && vision_lower.find("pad4320") != std::string::npos &&
                                  vision_htp != "0";

    auto speculative = params->speculative;
    auto target_sampling = params->sampling;
    const auto htp0 = ggml_backend_dev_by_name("HTP0");
    const auto vulkan0 = ggml_backend_dev_by_name("Vulkan0");
    const bool borrowed = existing_model && existing_ctx;
    const auto model_on_htp0 = [&](const llama_model * loaded) {
        return loaded && llama_model_n_devices(loaded) == 1 && llama_model_get_device(loaded, 0) == htp0;
    };
    const auto no_buffer_overrides = [](const auto & overrides) {
        return overrides.empty() || overrides.front().pattern == nullptr;
    };

    // Explicit device lists avoid llama's automatic multi-GPU discovery.
    const bool target_htp = borrowed
        ? llama_get_model(existing_ctx) == existing_model && model_on_htp0(existing_model)
        : params->n_gpu_layers != 0 && params->split_mode != LLAMA_SPLIT_MODE_TENSOR &&
          omni_has_only_device(params->devices, htp0);
    const bool draft_htp = speculative.draft.ctx_dft
        ? model_on_htp0(llama_get_model(speculative.draft.ctx_dft))
        : !speculative.has_dft() ||
          (params->split_mode != LLAMA_SPLIT_MODE_TENSOR &&
           omni_has_only_device(speculative.draft.devices, htp0) &&
           no_buffer_overrides(speculative.draft.tensor_buft_overrides));

    int tts_layers = tts_gpu_layers;
#ifdef __ANDROID__
    // Keep the backbone on CPU while Token2Mel uses Vulkan and the target uses HTP.
    if (tts_layers < 0) {
        tts_layers = 0;
    }
#endif
    ggml_backend_dev_t tts_vulkan = nullptr;
    if (use_tts && !params->tts_model.empty()) {
        const int32_t override_layers = omni_tts_vulkan_layers();
        if (override_layers >= 0) {
            tts_vulkan = override_layers > 0 ? vulkan0 : nullptr;
            tts_layers = tts_vulkan ? override_layers : 0;
            if (override_layers > 0 && !tts_vulkan) {
                LOG_WRN("TTS: Vulkan0 unavailable, using CPU\n");
            }
        }
    }
    const bool cpu_tts = use_tts && (tts_layers == 0 || (tts_layers < 0 && params->n_gpu_layers == 0));
    const bool vulkan_t2w = dev_t2m_lower == "vulkan" || dev_t2m_lower == "vulkan:0" ||
                            dev_t2m_lower == "vulkan0" || dev_t2m_lower == "vk" || dev_t2m_lower == "vk:0";
#ifdef GGML_USE_CUDA
    const bool cpu_vocoder = vocoder_device == "cpu";
#else
    const bool cpu_vocoder = !vocoder_device || vocoder_device == "cpu";
#endif
    bool parallel = want_parallel && htp0 && vulkan0 && target_htp && draft_htp &&
                    (!speculative.draft.ctx_tgt || speculative.draft.ctx_tgt == existing_ctx) &&
                    no_buffer_overrides(params->tensor_buft_overrides) &&
                    (media_type != 2 || (allow_htp_vision && (vision_override.empty() || vision_override == "HTP0"))) &&
                    audio_use_gpu && (audition_override.empty() || audition_override == "Vulkan0") &&
                    cpu_tts && vulkan_t2w && cpu_vocoder &&
                    !params->load_progress_callback && !params->cb_eval &&
                    params->vision_coreml_model_path.empty() && params->token2wav_coreml_model_path.empty() &&
                    !ctx_omni->use_python_token2wav &&
                    !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_ACCEL);
#ifdef _WIN32
    // ggml_time_init writes the Windows clock frequency during model loads.
    parallel = false;
#endif
    // Opening the first HTP session can update the DSP search-path environment.
    // Retain a reference so the target, Vision and draft reuse that session.
    const ggml_backend_ptr htp_session(parallel ? ggml_backend_dev_init(htp0, nullptr) : nullptr);
    parallel = parallel && htp_session != nullptr;
    const double bootstrap_ms = elapsed_ms(started);

    double lane_htp_ms = 0.0;
    double lane_vk_ms = 0.0;
    double lane_cpu_tts_ms = 0.0;
    double split_vocoder_ms = 0.0;
    double split_token2mel_ms = 0.0;
    const auto timed = [&](double & total, const auto & stage) {
        const auto began = clock::now();
        const bool ok = stage();
        total += elapsed_ms(began);
        return ok;
    };

    std::promise<int> target_width;
    const auto target_width_ready = target_width.get_future().share();
    const auto load_target_model = [&] {
        if (borrowed) {
            print_with_timestamp("=== omni_init: reusing existing LLM model and context\n");
            ctx_omni->model = existing_model;
            ctx_omni->ctx_llama = existing_ctx;
            ctx_omni->owns_model = false;  // 不拥有模型，omni_free 时不释放

            // 🔧 [模式切换修复] 清理 LLM 的 KV cache，避免位置冲突
            // 当从一个模式切换到另一个模式时，需要清理旧的 KV cache
            //
            // NOTE: 这里过去用的是 llama_memory_seq_rm(mem, 0, 0, -1)。
            // 在新版 llama.cpp (upstream sync 之后) 里, llama_kv_cache::seq_rm 加了
            //   GGML_ASSERT(seq_id == -1 || (size_t) seq_id < seq_to_stream.size())
            // 在 ISWA / hybrid 组合里部分内部 kv 的 seq_to_stream 尚未覆盖 seq_id=0 时会 abort，
            // 导致 llama-server.exe 直接 crash(退出码 3)。
            // 模式切换语义上我们只是想把 LLM KV cache 全部重置，改用官方
            // llama_memory_clear 更安全 —— 它按 n_stream 遍历重置 cells/heads，
            // 不依赖 seq_to_stream 的状态。
            llama_memory_t mem = llama_get_memory(existing_ctx);
            if (mem) {
                llama_memory_clear(mem, /*data=*/true);
                print_with_timestamp("=== omni_init: cleared LLM KV cache for mode switch\n");
            }
        } else {
            // 加载新模型
            print_with_timestamp("=== omni_init: loading new LLM model\n");
            ctx_omni->model = llama_init(params, params->model.path);
        }
        return ctx_omni->model ? llama_model_n_embd(ctx_omni->model) : 0;
    };
    const auto init_target = [&] {
        try {
            ctx_omni->llm_n_embd = load_target_model();
        } catch (...) {
            target_width.set_value(0);
            throw;
        }
        target_width.set_value(ctx_omni->llm_n_embd);
        if (!ctx_omni->model) {
            return false;
        }
        if (!borrowed) {
            llama_context_params ctx_params = common_context_params_to_llama(*params);
            ctx_params.n_ctx                = params->n_ctx;

            if (duplex_mode && !params->no_kv_offload &&
                params->split_mode != LLAMA_SPLIT_MODE_TENSOR && model_on_htp0(ctx_omni->model)) {
                const auto kv_override = omni_init_env("OMNI_KV_TYPE");
                const auto kv_runtime = llama_kv_runtime_config::from_env();
                ctx_params = omni_duplex_htp_context_params(
                    ctx_params, kv_override ? kv_override->c_str() : nullptr, kv_runtime.kv_paged >= 0);
                LOG_INF("omni_init: standalone duplex HTP target KV K=%s V=%s n_ctx=%u paging=%s\n",
                    ggml_type_name(ctx_params.type_k), ggml_type_name(ctx_params.type_v), ctx_params.n_ctx,
                    ctx_params.kv_paged_explicit ? (ctx_params.kv_paged ? "on" : "off") : "runtime default");
            }

            ctx_omni->ctx_llama = llama_new_context_with_model(ctx_omni->model, ctx_params);
            if (!ctx_omni->ctx_llama) {
                LOG_ERR("%s: error: failed to create the llama_context\n" , __func__);
                return false;
            }
            ctx_omni->owns_model = true;  // 拥有模型，omni_free 时需要释放
            if ((params->cpuparams.mask_valid || params->cpuparams_batch.mask_valid) && ctx_params.n_threads > 0) {
                omni_attach_context_threadpool(
                    ctx_omni->ctx_llama, params->cpuparams, params->cpuparams_batch, ctx_params);
            }
        }

        ctx_omni->ctx_sampler = common_sampler_init(ctx_omni->model, target_sampling);
        return ctx_omni->ctx_sampler != nullptr;
    };
    // Detect duplex CPU budget BEFORE narrowing affinity so OMNI_DUPLEX_CPU_AFFINITY=1
    // still sees the full SoC core topology.
#if defined(__ANDROID__)
    constexpr bool is_android = true;
#else
    constexpr bool is_android = false;
#endif
    const uint32_t tts_poll = cpu_tts
        ? omni_tts_threadpool_poll(is_android, duplex_mode, common_runtime_config::raw_env("OMNI_TTS_POLL"))
        : 0u;
    const bool video_speech_budget = tts_env_int("OMNI_DUPLEX_VIDEO_SPEECH_BUDGET", 0, 1, 0) == 1;
    const auto speech_options = omni_video_speech_cpu_options(
        omni::duplex_cpu::parse_options(
            common_runtime_config::raw_env("OMNI_DUPLEX_CPU_AFFINITY"),
            common_runtime_config::raw_env("OMNI_DUPLEX_TTS_THREADS"),
            common_runtime_config::raw_env("OMNI_DUPLEX_VOCODER_THREADS")),
        video_speech_budget, duplex_mode, media_type == 2, cpu_tts, cpu_vocoder);
    const auto speech_cpu = duplex_mode && cpu_tts && cpu_vocoder && params->numa == GGML_NUMA_STRATEGY_DISABLED
        ? omni::duplex_cpu::detect(speech_options) : omni::duplex_cpu::budget{};
    if (video_speech_budget && duplex_mode && media_type == 2) {
#ifdef __ANDROID__
        if (__android_log_print) {
            __android_log_print(ANDROID_LOG_INFO, "OmniPerf",
                "Duplex video speech budget plan: TTS=%d vocoder=%d tts_poll=%u vocoder_poll=0 (0=existing settings)",
                speech_cpu.tts.threads, speech_cpu.vocoder.threads, tts_poll);
        }
#else
        LOG_INF("Duplex video speech budget plan: TTS=%d vocoder=%d tts_poll=%u vocoder_poll=0 (0=existing settings)\n",
                speech_cpu.tts.threads, speech_cpu.vocoder.threads, tts_poll);
#endif
    }
    const auto default_tts_ctx_params = omni_tts_context_params(common_context_params_to_llama(*params));
    const int planned_tts_threads = speech_cpu.tts.threads > 0
        ? speech_cpu.tts.threads
        : std::max(1, static_cast<int>(default_tts_ctx_params.n_threads));
    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int planned_voc_threads = speech_cpu.vocoder.threads > 0
        ? speech_cpu.vocoder.threads
        : std::clamp(hw_threads, 1, 4);
    ctx_omni->apply_cpumask_to_speech =
        speech_cpu.tts.threads == 0 && speech_cpu.vocoder.threads == 0 &&
        omni_should_apply_cpumask_to_speech(
            params->cpuparams.cpumask, params->cpuparams.mask_valid,
            duplex_mode, cpu_tts, cpu_vocoder, planned_tts_threads, planned_voc_threads);
    const auto init_tts = [&] {
        const OmniScopedCpuAffinity tts_init_affinity(
            params->cpuparams.cpumask, ctx_omni->apply_cpumask_to_speech);
        if (use_tts && !params->tts_model.empty()) {
            print_with_timestamp("=== omni_init: loading TTS model\n");
            // 使用TTS专用的模型加载函数，支持独立的GPU层数设置
            // tts_gpu_layers 从 omni_init 参数传入，-1 表示使用与LLM相同的设置
            print_with_timestamp("TTS model: loading with n_gpu_layers=%d\n", tts_layers);
            ctx_omni->model_tts = llama_init_tts(params, params->tts_model, tts_layers, tts_vulkan);
            if (!ctx_omni->model_tts) {
                LOG_ERR("%s: error: failed to init TTS model from %s\n", __func__, params->tts_model.c_str());
                return false;
            }

            auto tts_ctx_params = omni_tts_context_params(common_context_params_to_llama(*params));
            if (speech_cpu.tts.threads > 0) {
                tts_ctx_params.n_threads = tts_ctx_params.n_threads_batch = speech_cpu.tts.threads;
            }
            print_with_timestamp("TTS context: threads=%d batch_threads=%d n_ctx=%u n_batch=%u n_ubatch=%u flash_attn=%s KV=f16\n",
                                 tts_ctx_params.n_threads, tts_ctx_params.n_threads_batch, tts_ctx_params.n_ctx,
                                 tts_ctx_params.n_batch, tts_ctx_params.n_ubatch,
                                 llama_flash_attn_type_name(tts_ctx_params.flash_attn_type));

            ctx_omni->ctx_tts_llama = llama_new_context_with_model(ctx_omni->model_tts, tts_ctx_params);
            if (!ctx_omni->ctx_tts_llama) {
                LOG_ERR("%s: error: failed to create the TTS llama_context\n", __func__);
                return false;
            }

            if (tts_ctx_params.n_threads > 0 && cpu_tts) {
                omni_attach_tts_threadpool(ctx_omni, ctx_omni->ctx_tts_llama, params->cpuparams, tts_ctx_params,
                                           speech_cpu.tts, ctx_omni->apply_cpumask_to_speech, tts_poll);
            }

            // 创建 TTS 的采样器
            // 🔧 TTS流式采样参数 - 与 Python ras_sampling 对齐：
            // Python TTSSamplingParams 默认 temperature=0.8 (modeling_minicpmo.py line 75)
            common_params_sampling tts_sampling = parallel ? params->sampling : target_sampling;
            tts_sampling.temp = ctx_omni->tts_temperature;  // [与 Python 对齐] TTSSamplingParams.temperature
            tts_sampling.top_p = 0.85f;  // 🔧 [与 Python 对齐] TTSSamplingParams.top_p=0.85             // 🔧 [与 Python streaming 对齐] top_p=0.8
            tts_sampling.top_k = 25;               // top_k = 25 (ras_sampling 参数)
            tts_sampling.penalty_repeat = 1.05f;   // repetition_penalty = 1.05
            tts_sampling.min_p = 0.01f;            // min_p = 0.01
            // Python: CustomRepetitionPenaltyLogitsProcessorRepeat(repetition_penalty, num_code, 16)
            tts_sampling.penalty_last_n = 16;      // past_window = 16 (与Python对齐)
            ctx_omni->ctx_tts_sampler = common_sampler_init(ctx_omni->model_tts, tts_sampling);
            if (!ctx_omni->ctx_tts_sampler) {
                return false;
            }
            print_with_timestamp("TTS sampler: temp=%.2f, top_p=%.2f, top_k=%d, rep_penalty=%.2f\n",
                                tts_sampling.temp, tts_sampling.top_p, tts_sampling.top_k, tts_sampling.penalty_repeat);


            // Load TTS weights from GGUF file
            print_with_timestamp("TTS: loading weights from GGUF (emb_code, emb_text, projector_semantic, head_code)...\n");
            if (!load_tts_weights(ctx_omni, params->tts_model.c_str(), &target_width_ready)) {
                LOG_ERR("%s: error: failed to load TTS weights from %s\n", __func__, params->tts_model.c_str());
                return false;
            }
            print_with_timestamp("TTS: weights loaded successfully\n");

            // Load Projector Semantic from GGUF file (auto-discover o5.5 -> generic -> o4.5 -> embedded in TTS GGUF)
            print_with_timestamp("Projector: loading from %s\n", projector_path.c_str());
            if (projector_init(ctx_omni->projector, projector_path, /*use_cuda=*/!parallel)) {
                print_with_timestamp("Projector: loaded successfully (in_dim=%d, out_dim=%d)\n",
                                     ctx_omni->projector.hparams.in_dim, ctx_omni->projector.hparams.out_dim);
            } else {
                print_with_timestamp("Projector: failed to load, will use fallback implementation\n");
            }
        }
        return true;
    };
    const auto init_audition = [&] {
        if (params->apm_model.empty()) {
            LOG_ERR("omni_init: apm_model path is empty\n");
            return false;
        }
        ctx_omni->ctx_audio = audition_init(params->apm_model.c_str(),
                {audio_use_gpu, GGML_LOG_LEVEL_INFO, parallel ? vulkan0 : nullptr});
        return ctx_omni->ctx_audio != nullptr;
    };

    bool vision_used_shared_htp = false;
    const auto init_vision = [&](bool shared_htp, ggml_backend_dev_t pinned) {
        vision_context_params vparams;
        vparams.allow_htp_shared = shared_htp;
        vparams.compute_mtx = shared_htp ? &ctx_omni->llama_mtx : nullptr;
        vparams.init_device = pinned;
        vparams.vulkan_mtx = &ctx_omni->vulkan_mtx;

        ctx_omni->ctx_vision = vision_init(params->vpm_model.c_str(), vparams);
        vision_used_shared_htp = false;
        if (ctx_omni->ctx_vision) {
            const char * backend_name = vision_backend_name(ctx_omni->ctx_vision);
            if (shared_htp && backend_name && std::strncmp(backend_name, "HTP", 3) == 0) {
                vision_used_shared_htp = true;
                print_with_timestamp("Vision: loaded pad4320 projector on %s (shared_htp=1)\n",
                                     backend_name);
            } else if (backend_name && std::strncmp(backend_name, "Vulkan", 6) == 0) {
                print_with_timestamp("Vision: loaded projector on %s (shared_htp=0, vulkan_mtx=1)\n",
                                     backend_name);
            }
        }
        return ctx_omni->ctx_vision != nullptr;
    };
    const auto fallback_vision = [&] {
        LOG_WRN("omni_init: shared HTP Vision init failed, retrying on non-HTP fallback\n");
        vision_used_shared_htp = false;
        if (init_vision(false, parallel ? vulkan0 : nullptr) || !parallel) {
            return true;
        }
        vision_context_params cpu_params;
        cpu_params.use_gpu = false;
        ctx_omni->ctx_vision = vision_init(params->vpm_model.c_str(), cpu_params);
        return true; // Vision is optional when neither backend can load the sidecar.
    };

    const auto publish_token2wav = [&](bool use_vulkan) {
        ctx_omni->t2w_first_window = ctx_omni->token2wav_session->t2w.first_chunk_tokens();
        ctx_omni->token2wav_initialized = true;
        ctx_omni->token2wav_use_vulkan  = use_vulkan;
        // Initialize token2wav buffer with 3 silence tokens (4218) as Python does
        // Python: buffer = [4218] * 3  # 预先放入3个前缀静音token
        ctx_omni->token2wav_buffer.clear();
        ctx_omni->token2wav_buffer = {4218, 4218, 4218};
        ctx_omni->token2wav_wav_idx = 0;
        print_with_timestamp("Token2Wav: initialized successfully\n");
    };

    const auto init_token2wav = [&] {
        if (!use_tts) {
            return true;
        }
        const std::string device_token2mel = parallel ? "Vulkan0" : token2wav_device;
        dev_t2m_lower = device_token2mel;
        std::transform(dev_t2m_lower.begin(), dev_t2m_lower.end(), dev_t2m_lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const std::string & t2w_dir = ctx_omni->token2wav_model_dir;
        if (all_files_exist && !ctx_omni->use_python_token2wav) {
            print_with_timestamp("Token2Wav: all model files found (enc=%s, fm=%s, extra=%s, voc=%s), initializing session...\n",
                                 encoder_gguf.c_str(), flow_matching_gguf.c_str(),
                                 flow_extra_gguf.c_str(), vocoder_gguf.c_str());
            ctx_omni->token2wav_session = std::make_unique<omni::flow::Token2WavSession>();
            ctx_omni->token2wav_session->t2w.set_first_chunk_tokens(first_window);

            // Vocoder 设备策略：
            //   CUDA: vocoder 跟随 token2wav_device（GPU），因为 CUDA kernel launch 开销低
            //   Metal (macOS): vocoder 强制用 CPU，因为 vocoder 有大量小操作，
            //     Metal kernel dispatch 开销累积后远慢于 CPU 直接计算
            //   可通过 OMNI_VOC_DEVICE 环境变量覆盖
            const char * voc_dev_env = vocoder_device ? vocoder_device->c_str() : nullptr;
            std::string device_vocoder;
            if (voc_dev_env) {
                device_vocoder = voc_dev_env;
                print_with_timestamp("Token2Wav: vocoder device overridden by OMNI_VOC_DEVICE=%s\n", voc_dev_env);
            } else {
#ifdef GGML_USE_CUDA
                device_vocoder = token2wav_device;
                print_with_timestamp("Token2Wav: CUDA detected, vocoder using GPU (%s)\n", device_vocoder.c_str());
#else
                device_vocoder = "cpu";
                print_with_timestamp("Token2Wav: non-CUDA backend, vocoder using CPU for better performance\n");
#endif
            }

            const int bundle_timesteps = (vocoder_gguf.find("causal_hift") != std::string::npos) ? 10 : 5;

            bool init_ok = false;
#ifdef __ANDROID__
            bool loaded_cache = false;
            bool cpu_retry = false;
#endif
            init_ok = ctx_omni->token2wav_session->init_from_prompt_cache_candidates(
                encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_caches,
                vocoder_gguf, device_token2mel, device_vocoder, 0, 1.0f, coreml_model_path, prompt_cache_gguf, speech_cpu.vocoder);
#ifdef __ANDROID__
            loaded_cache = init_ok;
#endif
            std::string prompt_bundle_dir = selected_prompt_bundle;
            if (!init_ok && prompt_bundle_dir.empty()) {
                prompt_bundle_dir = find_prompt_bundle(t2w_dir);
                if (prompt_bundle_dir.empty()) {
                    prompt_bundle_dir = find_prompt_bundle("tools/omni/assets/default_ref_audio");
                }
            }
            if (!init_ok && !prompt_bundle_dir.empty()) {
                print_with_timestamp("Token2Wav: prompt_cache missing/failed, fallback to prompt_bundle from %s (timesteps=%d)\n",
                                     prompt_bundle_dir.c_str(), bundle_timesteps);
                init_ok = ctx_omni->token2wav_session->init_from_prompt_bundle(
                        encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_bundle_dir,
                        vocoder_gguf, device_token2mel, device_vocoder, bundle_timesteps, 1.0f, "", speech_cpu.vocoder);
            }
            // Retry on CPU with the same weights for precision A/B runs.
            bool t2w_used_gpu = init_ok && (
                (dev_t2m_lower.find("vulkan") != std::string::npos) ||
                (dev_t2m_lower.find("gpu")    != std::string::npos));
            if (!init_ok) {
                print_with_timestamp("Token2Wav: GPU init failed, trying CPU mode...\n");
                t2w_used_gpu = false;
#ifdef __ANDROID__
                cpu_retry = true;
#endif
                ctx_omni->token2wav_session.reset();
                ctx_omni->token2wav_session = std::make_unique<omni::flow::Token2WavSession>();
                ctx_omni->token2wav_session->t2w.set_first_chunk_tokens(first_window);
                init_ok = ctx_omni->token2wav_session->init_from_prompt_cache_candidates(
                    encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_caches,
                    vocoder_gguf, "cpu", "cpu", 0, 1.0f, "", prompt_cache_gguf, speech_cpu.vocoder);
#ifdef __ANDROID__
                loaded_cache = init_ok;
#endif
                if (!init_ok && !prompt_bundle_dir.empty()) {
                    init_ok = ctx_omni->token2wav_session->init_from_prompt_bundle(
                            encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_bundle_dir,
                            vocoder_gguf, "cpu", "cpu", bundle_timesteps, 1.0f, "", speech_cpu.vocoder);
                }
            }

            if (init_ok) {
                if (!prompt_cache_gguf.empty()) {
                    print_with_timestamp("Token2Wav: using prompt_cache from %s\n", prompt_cache_gguf.c_str());
                }
#ifdef __ANDROID__
                perf_prompt_cache = loaded_cache ? omni_perf_filename(prompt_cache_gguf) : "none";
                perf_vocoder = omni_perf_filename(vocoder_gguf);
                perf_nt = loaded_cache ? omni_perf_prompt_timesteps(prompt_cache_gguf) : bundle_timesteps;
                perf_t2m_request = cpu_retry ? "CPU" : omni_perf_backend(device_token2mel.c_str());
                perf_vocoder_request = cpu_retry ? "CPU" : omni_perf_backend(device_vocoder.c_str());
#endif
                publish_token2wav(t2w_used_gpu);
            } else {
                ctx_omni->token2wav_session.reset();
                print_with_timestamp("Token2Wav: initialization failed\n");
            }
        } else if (!ctx_omni->use_python_token2wav) {
            print_with_timestamp("Token2Wav: no complete model set in %s for OMNI_T2W_PRECISION=%s\n",
                                 t2w_dir.c_str(), precision_override && *precision_override ? precision_override : "auto");
        }

        return true;
    };
    bool discard_spec = false;
    const auto init_draft = [&] {
        const bool has_explicit_spec_type = std::any_of(
            speculative.types.begin(), speculative.types.end(),
            [](enum common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });
        if (!has_explicit_spec_type && speculative.draft.mparams.path.empty()) {
            return true;
        }

        llama_memory_t tgt_mem = llama_get_memory(ctx_omni->ctx_llama);
        const uint32_t tgt_rs_seq = llama_n_rs_seq(ctx_omni->ctx_llama);
        if (tgt_rs_seq == 0 && !(tgt_mem && llama_memory_can_seq_rm_part(tgt_mem))) {
            print_with_timestamp(
                "omni_init: target context lacks partial seq_rm / RS rollback; speculative decoding disabled\n");
            return true;
        }
        try {
            if (speculative.has_dft() && speculative.draft.ctx_dft == nullptr) {
                const auto & params_spec = speculative.draft;
                print_with_timestamp("omni_init: loading speculative draft model '%s'\n",
                                     params_spec.mparams.path.c_str());

                common_params params_dft = *params;
                params_dft.devices               = params_spec.devices;
                if (params_dft.devices.empty() && ctx_omni->model != nullptr) {
                    const int32_t n_dev = llama_model_n_devices(ctx_omni->model);
                    if (n_dev > 0) {
                        params_dft.devices.reserve(static_cast<size_t>(n_dev) + 1u);
                        for (int32_t i = 0; i < n_dev; ++i) {
                            if (ggml_backend_dev_t dev = llama_model_get_device(ctx_omni->model, i)) {
                                params_dft.devices.push_back(dev);
                            }
                        }
                        if (!params_dft.devices.empty()) {
                            params_dft.devices.push_back(nullptr);
                        }
                    }
                }
                params_dft.model                 = params_spec.mparams;
                params_dft.n_gpu_layers          = params_spec.n_gpu_layers;
                params_dft.cache_type_k          = params_spec.cache_type_k;
                params_dft.cache_type_v          = params_spec.cache_type_v;
                const auto merge_draft_cpu_params = [](common_cpu_params & dst, const common_cpu_params & src,
                                                       int fallback_threads) {
                    if (src.n_threads > 0) {
                        dst.n_threads = src.n_threads;
                    } else if (fallback_threads > 0) {
                        dst.n_threads = fallback_threads;
                    }
                    if (src.mask_valid) {
                        std::memcpy(dst.cpumask, src.cpumask, sizeof(dst.cpumask));
                        dst.mask_valid = true;
                        dst.strict_cpu = src.strict_cpu;
                    }
                    if (src.priority != GGML_SCHED_PRIO_NORMAL) {
                        dst.priority = src.priority;
                    }
                    if (src.poll != 50u) {
                        dst.poll = src.poll;
                    }
                };
                merge_draft_cpu_params(params_dft.cpuparams, params_spec.cpuparams, -1);
                merge_draft_cpu_params(params_dft.cpuparams_batch, params_spec.cpuparams_batch,
                                       params_spec.cpuparams.n_threads);
                params_dft.tensor_buft_overrides = params_spec.tensor_buft_overrides;
                params_dft.moe_experts.clear();
                params_dft.moe_slot_bank = 0;
                params_dft.moe_k_prefill = 0;
                params_dft.moe_k_decode  = 0;
                params_dft.moe_k_decode_cycle.clear();
                params_dft.moe_k_decode_schedule.clear();

                llama_model_params mparams_dft = common_model_params_to_llama(params_dft);
                llama_model * model_dft = llama_model_load_from_file(
                    params_dft.model.path.c_str(), mparams_dft);
                if (model_dft == nullptr) {
                    throw std::runtime_error("failed to load draft GGUF: " + params_dft.model.path);
                }
                ctx_omni->model_dft = model_dft;
                ctx_omni->owns_dft  = true;

                common_speculative_validate_a4_models(speculative, ctx_omni->model, model_dft);

                llama_context_params cparams_dft = common_context_params_to_llama(params_dft);
                if (speculative.a4_selected()) {
                    cparams_dft.pooling_type = LLAMA_POOLING_TYPE_NONE;
                }
                cparams_dft.n_seq_max = 1;
                cparams_dft.n_rs_seq  = 0;
                const bool is_dspine_draft = llama_model_is_dspine(model_dft);
                const uint32_t dft_ubatch_cap = is_dspine_draft ? 32u : 128u;
                if (cparams_dft.n_ubatch > dft_ubatch_cap) {
                    cparams_dft.n_ubatch = dft_ubatch_cap;
                }
                if (cparams_dft.n_batch > dft_ubatch_cap) {
                    cparams_dft.n_batch = dft_ubatch_cap;
                }
                const uint32_t dft_n_ctx_train = (uint32_t) llama_model_n_ctx_train(model_dft);
                if (dft_n_ctx_train > 0 && cparams_dft.n_ctx > dft_n_ctx_train) {
                    cparams_dft.n_ctx = dft_n_ctx_train;
                }
                const bool dft_has_swa = llama_model_n_swa(model_dft) > 0 && !cparams_dft.swa_full;
                if (!dft_has_swa && cparams_dft.n_ctx > 32768u) {
                    cparams_dft.n_ctx = 32768u;
                }
                cparams_dft.ctx_other = ctx_omni->ctx_llama;

                llama_context * ctx_dft = llama_init_from_model(model_dft, cparams_dft);
                if (ctx_dft == nullptr) {
                    throw std::runtime_error("failed to create draft llama_context");
                }
                ctx_omni->ctx_dft = ctx_dft;
                if ((params_dft.cpuparams.mask_valid || params_dft.cpuparams_batch.mask_valid) &&
                    cparams_dft.n_threads > 0) {
                    omni_attach_context_threadpool(
                        ctx_dft, params_dft.cpuparams, params_dft.cpuparams_batch, cparams_dft);
                }
                speculative.draft.ctx_tgt = ctx_omni->ctx_llama;
                speculative.draft.ctx_dft = ctx_dft;
            } else if (speculative.draft.ctx_tgt == nullptr) {
                speculative.draft.ctx_tgt = ctx_omni->ctx_llama;
            }

            ctx_omni->ctx_spec = common_speculative_init(speculative, /*n_seq=*/1);
            if (ctx_omni->ctx_spec != nullptr) {
                if (ctx_omni->model_dft != nullptr && ctx_omni->owns_dft) {
                    llama_model_compact_draft_vocab(ctx_omni->model_dft);
                }
                common_speculative_begin(ctx_omni->ctx_spec, 0, ctx_omni->spec_prompt_tokens);
                print_with_timestamp(
                    "omni_init: speculative decoding initialized (types=%s, draft='%s', n_max=%d, p_min=%.2f, tgt_rs_seq=%u)\n",
                    common_speculative_type_name_str(speculative.types).c_str(),
                    speculative.draft.mparams.path.c_str(),
                    speculative.draft.n_max,
                    (double) speculative.draft.p_min,
                    tgt_rs_seq);
            } else {
                print_with_timestamp(
                    "omni_init: common_speculative_init returned nullptr; falling back cleanly to 1-token target decode\n");
            }
        } catch (const std::exception & e) {
            discard_spec = true;
            print_with_timestamp(
                "omni_init: speculative init failed (%s); falling back cleanly to nullptr\n",
                e.what());
        }
        return true;
    };

    const auto request_vulkan_cache_flush = [vulkan0] {
        if (vulkan0) {
            auto reg = ggml_backend_dev_backend_reg(vulkan0);
            auto flush = reinterpret_cast<void (*)()>(
                ggml_backend_reg_get_proc_address(reg, "ggml_vk_pipeline_cache_request_flush"));
            if (flush) {
                flush();
            }
        }
    };

    if (parallel) {
        // The bundled prompt cache lets the Vulkan lane finish Token2Mel
        // independently. Other prompt and backend combinations use the
        // existing loader, including its GPU-to-CPU retry order.
        const bool split_token2wav = all_files_exist && !prompt_caches.empty();
        auto split_session = split_token2wav ? std::make_unique<omni::flow::Token2WavSession>() : nullptr;
        if (split_session) {
            split_session->t2w.set_first_chunk_tokens(first_window);
        }
        if (!omni_run_parallel_init({
                [&] {
                    const OmniScopedCpuAffinity htp_lane_affinity(
                        params->cpuparams.cpumask, params->cpuparams.mask_valid);
                    return timed(lane_htp_ms, [&] {
                        if (!init_target()) {
                            return false;
                        }
                        if (allow_htp_vision) {
                            init_vision(true, htp0);
                        }
                        return init_draft();
                    });
                },
                [&] {
                    const OmniScopedCpuAffinity vk_lane_affinity(
                        params->cpuparams.cpumask, params->cpuparams.mask_valid);
                    return timed(lane_vk_ms, [&] {
                        if (!init_audition()) {
                            return false;
                        }
                        if (!split_session) {
                            return init_token2wav();
                        }
                        timed(split_token2mel_ms, [&] {
                            for (const auto & cache : prompt_caches) {
                                if (split_session->t2w.prepare_token2mel_from_cache(
                                        encoder_gguf, flow_matching_gguf, flow_extra_gguf, cache, "Vulkan0")) {
                                    prompt_cache_gguf = cache;
                                    return true;
                                }
                            }
                            return false;
                        });
                        return true;
                    });
                },
                [&] {
                    const OmniScopedCpuAffinity speech_lane_affinity(
                        params->cpuparams.cpumask, ctx_omni->apply_cpumask_to_speech);
                    return timed(lane_cpu_tts_ms, [&] {
                        if (split_session) {
                            // TTS auxiliary weights may wait for the target
                            // embedding width. Load HiFT before that wait.
                            timed(split_vocoder_ms, [&] {
                                return split_session->t2w.prepare_vocoder(vocoder_gguf, "cpu", first_window, speech_cpu.vocoder);
                            });
                        }
                        return init_tts();
                    });
                },
            })) {
            return nullptr;
        }
        if (split_session) {
            if (split_session->t2w.finish_prepared_stream()) {
                ctx_omni->token2wav_session = std::move(split_session);
                publish_token2wav(true);
#ifdef __ANDROID__
                perf_prompt_cache = omni_perf_filename(prompt_cache_gguf);
                perf_vocoder = omni_perf_filename(vocoder_gguf);
                perf_nt = omni_perf_prompt_timesteps(prompt_cache_gguf);
                perf_t2m_request = omni_perf_backend("Vulkan0");
                perf_vocoder_request = "CPU";
#endif
            } else {
                split_session.reset();
                LOG_WRN("omni_init: split Token2Wav load failed, retrying with the standard loader\n");
                const OmniScopedCpuAffinity speech_fallback_affinity(
                    params->cpuparams.cpumask, ctx_omni->apply_cpumask_to_speech);
                timed(lane_vk_ms, init_token2wav);
            }
        }
        request_vulkan_cache_flush();
        if (allow_htp_vision && !ctx_omni->ctx_vision) {
            const OmniScopedCpuAffinity vision_fallback_affinity(
                params->cpuparams.cpumask, params->cpuparams.mask_valid);
            timed(lane_vk_ms, fallback_vision);
        }
    } else {
        {
            const OmniScopedCpuAffinity non_speech_affinity(
                params->cpuparams.cpumask, params->cpuparams.mask_valid);
            if (!timed(lane_htp_ms, init_target)) {
                return nullptr;
            }
        }
        if (!timed(lane_cpu_tts_ms, init_tts)) {
            return nullptr;
        }
        {
            const OmniScopedCpuAffinity non_speech_affinity(
                params->cpuparams.cpumask, params->cpuparams.mask_valid);
            if (!timed(lane_vk_ms, init_audition)) {
                return nullptr;
            }
            if (media_type == 2) {
                const bool vision_ok = timed(allow_htp_vision ? lane_htp_ms : lane_vk_ms,
                                             [&] { return init_vision(allow_htp_vision, nullptr); });
                if (!vision_ok && allow_htp_vision) {
                    timed(lane_vk_ms, fallback_vision);
                }
            }
        }
        {
            const OmniScopedCpuAffinity speech_affinity(
                params->cpuparams.cpumask, ctx_omni->apply_cpumask_to_speech);
            timed(lane_vk_ms, init_token2wav);
        }
        {
            const OmniScopedCpuAffinity draft_affinity(
                params->cpuparams.cpumask, params->cpuparams.mask_valid);
            timed(lane_htp_ms, init_draft);
        }
        request_vulkan_cache_flush();
    }

    if (discard_spec || ctx_omni->ctx_spec == nullptr) {
        omni_free_draft(ctx_omni);
    }

    // All lanes have joined. Assemble the session and then publish it.
    ctx_omni->htp_bubble_yield_enabled = omni_htp_bubble_yield_enabled_from_env();
    ctx_omni->omni_emb.resize((size_t)(64 + 10 + 1) * (size_t) ctx_omni->llm_n_embd);
    ctx_omni->audio_emb.resize((size_t)(10 + 1) * (size_t) ctx_omni->llm_n_embd);
    if (ctx_omni->ctx_vision) {
        vision_set_batch_encode(ctx_omni->ctx_vision, params->vpm_batch_encode);
        if (vision_used_shared_htp) {
            omni_attach_vision_htp_arbiter(ctx_omni, ctx_omni->ctx_vision.load(std::memory_order_acquire));
        }
        if (!params->vision_coreml_model_path.empty()) {
            struct stat coreml_stat;
            if (stat(params->vision_coreml_model_path.c_str(), &coreml_stat) == 0) {
                vision_set_coreml_model_path(ctx_omni->ctx_vision, params->vision_coreml_model_path.c_str());
                LOG_INF("Vision CoreML model path set to: %s\n", params->vision_coreml_model_path.c_str());
            } else {
                LOG_WRN("Vision CoreML model path does not exist: %s, skipping ANE\n",
                        params->vision_coreml_model_path.c_str());
            }
        }
    }

    ctx_omni->media_type = media_type;
    ctx_omni->use_tts = use_tts;
    ctx_omni->duplex_mode = duplex_mode;
    ctx_omni->base_output_dir = base_output_dir;  // 🔧 [多实例支持] 设置可配置的输出目录
    print_with_timestamp("media_type = %d, duplex_mode = %d, base_output_dir = %s\n", media_type, duplex_mode, base_output_dir.c_str());
    // 🔧 [对齐 Python MiniCPM-o-4_5-latest] prompt 格式
    // Python default_tts_chat_template:
    //   {% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}
    //   {% if add_generation_prompt %}{{ '<|im_start|>assistant\n' + think_str + '<|tts_bos|>' }}{% endif %}
    //
    // Python audio_assistant 模式的 system prompt:
    //   vc_prompt_prefix = "模仿音频样本的音色并生成新的内容。"
    //   vc_prompt_suffix = "你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。"
    //   sys_msgs = {"role": "system", "content": [vc_prompt_prefix, ref_audio, vc_prompt_suffix]}
    //
    // 完整格式 (audio_assistant 模式):
    //   <|im_start|>system
    //   模仿音频样本的音色并生成新的内容。
    //   <|audio_start|>[ref_audio_embed]<|audio_end|>你的任务是用这种声音模式来当一个助手。...
    //   <|im_end|>
    //   <|im_start|>user
    //   <|audio_start|>[user_audio_embed]<|audio_end|>
    //   <|im_end|>
    //   <|im_start|>assistant
    //   <think>
    //
    //   </think>
    //
    //   <|tts_bos|>
    //
    // 注意: voice_clone_prompt 是 system prompt 的 prefix，assistant_prompt 是 system prompt 的 suffix
    //       stream_decode 会添加实际的 assistant generation prompt
    if (duplex_mode) {
        // 🔧 [与 Python 对齐] Audio 双工模式：嵌入参考音频
        // 双工模式不需要 <|im_start|>user\n，用 <unit> 标记用户输入
        ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
        ctx_omni->audio_assistant_prompt = "<|audio_end|><|im_end|>\n";

        // 🔧 [修复] Omni 双工模式：也需要嵌入参考音频，格式与 Audio 双工相同
        ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
        ctx_omni->omni_assistant_prompt = "<|audio_end|><|im_end|>\n";
    } else {
        // 🔧 [与 Python 对齐] 非双工模式 Audio 格式 (audio_assistant 模式)
        // 格式: <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n
        // 🔧 [整合] 在 sys prompt 末尾直接添加 <|im_start|>user\n，不再在 stream_prefill 里动态添加
        // 这样更稳妥，不依赖 Python 端的 counter 重置
        ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        ctx_omni->audio_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n<|im_start|>user\n";

        // Omni 模式（非双工）：与 Audio 模式类似，末尾也添加 <|im_start|>user\n
        ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        ctx_omni->omni_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。<|im_end|>\n<|im_start|>user\n";
    }

    ctx_omni->llm_thread_info = new LLMThreadInfo(1000);
    if (ctx_omni->use_tts) {
        LOG_INF("init tts....");
        ctx_omni->tts_thread_info = new TTSThreadInfo(8);
        ctx_omni->omni_output = new omni_output();
        ctx_omni->tts_bin_dir = tts_bin_dir;

        // Initialize T2W thread info
        LOG_INF("init t2w....");
        ctx_omni->t2w_thread_info = new T2WThreadInfo(25);  // Queue size of 10 chunks

        // ==================== 初始化 Python Token2Wav ====================
        // 🔧 默认使用 Python Token2Wav（精度更高）
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
        // 设置 Python T2W 脚本目录和模型目录
        // Python T2W 脚本目录：tools/omni/pyt2w/
        // Python T2W 模型目录：dependencies/token2wav/

        // 计算 Python T2W 脚本目录（相对于 tts_bin_dir）
        // tts_bin_dir 通常是 /xxx/tools/omni/convert/gguf/token2wav-gguf
        // 我们需要 /xxx/tools/omni/pyt2w
        std::string t2w_script_dir = tts_bin_dir;  // /xxx/tools/omni/convert/gguf/token2wav-gguf
        // 回退到 tools/omni/
        size_t convert_pos = t2w_script_dir.find("/convert/gguf/tts");
        if (convert_pos != std::string::npos) {
            t2w_script_dir = t2w_script_dir.substr(0, convert_pos) + "/pyt2w";
        } else if ((convert_pos = t2w_script_dir.find("/convert/gguf")) != std::string::npos) {
            t2w_script_dir = t2w_script_dir.substr(0, convert_pos) + "/pyt2w";
        } else {
            // 尝试从当前工作目录构建
            t2w_script_dir = "./tools/omni/pyt2w";
        }
        ctx_omni->python_t2w_script_dir = t2w_script_dir;

        // Python T2W 模型目录（stepaudio2 模型）
        // 默认路径：相对于 script_dir 的 token2wav 子目录
        ctx_omni->python_t2w_model_dir = t2w_script_dir + "/token2wav";

        // 参考音频路径
        std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";

        print_with_timestamp("Python T2W: script_dir=%s, model_dir=%s\n",
                             ctx_omni->python_t2w_script_dir.c_str(),
                             ctx_omni->python_t2w_model_dir.c_str());

        if (ctx_omni->use_python_token2wav) {
            print_with_timestamp("Python T2W: 使用 Python Token2Wav 实现\n");

            // 🔧 Python T2W GPU 配置
            // C++ LLM+TTS 占用约 22GB，Python T2W 占用约 3.3GB
            // 单卡 24GB 放不下，需要配置独立 GPU
            //
            // 通过环境变量 PYTHON_T2W_GPU 配置独立 GPU
            // 例如: export PYTHON_T2W_GPU=1  # Python T2W 使用 GPU 1
            //
            // 优先级：PYTHON_T2W_GPU 环境变量 > 外部 CUDA_VISIBLE_DEVICES > token2wav_device
            const char* env_python_t2w_gpu = python_gpu ? python_gpu->c_str() : nullptr;
            if (env_python_t2w_gpu && strlen(env_python_t2w_gpu) > 0) {
                ctx_omni->python_t2w_dedicated_gpu = env_python_t2w_gpu;
            }

            ctx_omni->python_t2w_gpu_id = "";

            if (!ctx_omni->python_t2w_dedicated_gpu.empty()) {
                // 使用配置的独立 GPU
                ctx_omni->python_t2w_gpu_id = ctx_omni->python_t2w_dedicated_gpu;
                print_with_timestamp("Python T2W: 使用独立 GPU %s (C++ 和 Python 分开)\n", ctx_omni->python_t2w_gpu_id.c_str());
            } else {
                const char* env_cuda_visible = cuda_visible ? cuda_visible->c_str() : nullptr;
                if (env_cuda_visible && strlen(env_cuda_visible) > 0) {
                    // 外部已设置，Python 子进程会继承，不需要额外设置
                    print_with_timestamp("Python T2W: 继承外部 CUDA_VISIBLE_DEVICES=%s (与 C++ 共用)\n", env_cuda_visible);
                } else if (token2wav_device.find("gpu") != std::string::npos) {
                    // 外部未设置，从 token2wav_device 提取
                    size_t colon_pos = token2wav_device.find(':');
                    if (colon_pos != std::string::npos) {
                        ctx_omni->python_t2w_gpu_id = token2wav_device.substr(colon_pos + 1);
                    } else {
                        ctx_omni->python_t2w_gpu_id = "0";
                    }
                    print_with_timestamp("Python T2W: 设置 CUDA_VISIBLE_DEVICES=%s (与 C++ 共用)\n", ctx_omni->python_t2w_gpu_id.c_str());
                } else {
                    print_with_timestamp("Python T2W: CPU 模式\n");
                }
            }

            // 启动 Python 服务
            if (start_python_t2w_service(ctx_omni)) {
                // 初始化模型
                if (init_python_t2w_model(ctx_omni, token2wav_device)) {
                    // 设置参考音频
                    if (set_python_t2w_ref_audio(ctx_omni, ref_audio_path)) {
                        print_with_timestamp("Python T2W: 初始化成功\n");
                    } else {
                        print_with_timestamp("Python T2W: 设置参考音频失败\n");
                        ctx_omni->use_python_token2wav = false;
                    }
                } else {
                    print_with_timestamp("Python T2W: 初始化模型失败\n");
                    ctx_omni->use_python_token2wav = false;
                }
            } else {
                print_with_timestamp("Python T2W: 启动服务失败\n");
                ctx_omni->use_python_token2wav = false;
            }

            // 如果 Python 初始化失败，回退到 C++ 实现
            if (!ctx_omni->use_python_token2wav) {
#else
        if (ctx_omni->use_python_token2wav) {
            (void) start_python_t2w_service(ctx_omni);
            ctx_omni->use_python_token2wav = false;
            if (!ctx_omni->use_python_token2wav) {
#endif
                print_with_timestamp("Python T2W: 回退到 C++ 实现\n");
            }
        } else {
            print_with_timestamp("Token2Wav: 使用 C++ 实现\n");
        }
    }
    ctx_omni->async = true;

    // ==================== 初始化特殊 Token ID ====================
    // 从 LLM 词表中查找并缓存特殊 token ID
    // 这些 token 用于控制双工模式下的状态切换

    const struct llama_vocab * vocab = llama_model_get_vocab(ctx_omni->model);
    if (vocab) {
        // 使用 llama_tokenize 直接将字符串转换为 token ID
        // parse_special=true 确保特殊 token 被正确解析
        auto find_token = [&](const char * token_str) -> llama_token {
            llama_token tokens[4];  // 预留空间
            int n_tokens = llama_tokenize(vocab, token_str, strlen(token_str), tokens, 4, false, true);
            if (n_tokens == 1) {
                return tokens[0];
            }
            // 如果 tokenize 失败，尝试遍历词表查找（使用 special=true）
            int n_vocab = llama_vocab_n_tokens(vocab);
            for (int i = 0; i < n_vocab; i++) {
                char buf[128];
                int len = llama_token_to_piece(vocab, i, buf, sizeof(buf), 0, true);  // special=true
                if (len > 0 && len < (int)sizeof(buf)) {
                    buf[len] = '\0';
                    if (strcmp(buf, token_str) == 0) {
                        return i;
                    }
                }
            }
            return -1;
        };

        ctx_omni->special_token_speak = find_token("<|speak|>");
        ctx_omni->special_token_listen = find_token("<|listen|>");
        ctx_omni->special_token_chunk_eos = find_token("<|chunk_eos|>");
        ctx_omni->special_token_chunk_tts_eos = find_token("<|chunk_tts_eos|>");
        ctx_omni->special_token_turn_eos = find_token("<|turn_eos|>");
        ctx_omni->special_token_tts_eos = find_token("<|tts_eos|>");
        ctx_omni->special_token_eos = llama_vocab_eos(vocab);

        // 同时初始化 tts_bos_token_id（用于双工模式强制继续说话）
        llama_token tts_bos = find_token("<|tts_bos|>");
        if (tts_bos >= 0) {
            ctx_omni->tts_bos_token_id = tts_bos;
        }
        // 初始化 </unit> token（用于双工模式 chunk 边界标记）
        ctx_omni->special_token_unit_end = find_token("</unit>");

        // 🔧 [双工模式] 初始化 <|tts_pad|> token（双工模式下禁止采样此 token）
        // Python: self.forbidden_token_ids = [self.tts_pad_id] + list(bad_token_ids)
        ctx_omni->special_token_tts_pad = find_token("<|tts_pad|>");

        // ==================== MiniCPM-o 5.5 Duplex Slot Boundary Tokens ====================
        ctx_omni->slot_token_user_video_start       = find_token("<user_video_slot>");
        ctx_omni->slot_token_user_video_end         = find_token("</user_video_slot>");
        ctx_omni->slot_token_user_audio_start       = find_token("<user_audio_slot>");
        ctx_omni->slot_token_user_audio_end         = find_token("</user_audio_slot>");
        ctx_omni->slot_token_input_event_start      = find_token("<input_event_slot>");
        ctx_omni->slot_token_input_event_end        = find_token("</input_event_slot>");
        ctx_omni->slot_token_standalone_event_start = find_token("<standalone_event>");
        ctx_omni->slot_token_standalone_event_end   = find_token("</standalone_event>");
        ctx_omni->slot_token_ai_spoken_start        = find_token("<ai_spoken_slot>");
        ctx_omni->slot_token_ai_spoken_end          = find_token("</ai_spoken_slot>");
        ctx_omni->slot_token_ai_fc_start            = find_token("<ai_non_spoken_slot>");
        if (ctx_omni->slot_token_ai_fc_start < 0) {
            ctx_omni->slot_token_ai_fc_start = find_token("<ai_fc_slot>");
        }
        ctx_omni->slot_token_ai_fc_end              = find_token("</ai_non_spoken_slot>");
        if (ctx_omni->slot_token_ai_fc_end < 0) {
            ctx_omni->slot_token_ai_fc_end = find_token("</ai_fc_slot>");
        }

        const bool has_duplex_slots =
            ctx_omni->slot_token_user_video_start >= 0 &&
            ctx_omni->slot_token_user_video_end   >= 0 &&
            ctx_omni->slot_token_user_audio_start >= 0 &&
            ctx_omni->slot_token_user_audio_end   >= 0 &&
            ctx_omni->slot_token_ai_spoken_start  >= 0 &&
            ctx_omni->slot_token_ai_spoken_end    >= 0;
        if (has_duplex_slots) {
            ctx_omni->duplex_slot_protocol = true;
            ctx_omni->ls_binary_mode = true;
            if (ctx_omni->duplex_mode) {
                ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nStreaming Omni Conversation.\n<|audio_start|>";
                ctx_omni->audio_assistant_prompt   = "<|audio_end|><|im_end|>";
                ctx_omni->omni_voice_clone_prompt  = "<|im_start|>system\nStreaming Omni Conversation.\n<|audio_start|>";
                ctx_omni->omni_assistant_prompt    = "<|audio_end|><|im_end|>";
            }
            print_with_timestamp("omni_init: auto-enabled MiniCPM-o 5.5 duplex_slot_protocol & ls_binary_mode (threshold=%.2f)\n",
                                 ctx_omni->ls_speak_threshold);
        }

        if (ctx_omni->duplex_mode && ctx_omni->duplex_slot_protocol && ctx_omni->ctx_audio) {
            audition_set_streaming_mel_floor(ctx_omni->ctx_audio, true);
            print_with_timestamp("omni_init: enabled streaming mel floor under 5s for duplex slot protocol\n");
        }

        // Populate dynamic special/control token filter list for TTS text condition building
        ctx_omni->tts_filtered_token_ids.clear();
        auto add_filtered = [&](llama_token t) {
            if (t >= 0 && std::find(ctx_omni->tts_filtered_token_ids.begin(),
                                    ctx_omni->tts_filtered_token_ids.end(), t) == ctx_omni->tts_filtered_token_ids.end()) {
                ctx_omni->tts_filtered_token_ids.push_back(t);
            }
        };
        const char * filtered_names[] = {
            "<think>", "</think>",
            "<|listen|>", "<|speak|>",
            "<|chunk_eos|>", "<|chunk_tts_eos|>", "<|turn_eos|>",
            "<|tts_eos|>", "<|tts_bos|>", "<|tts_pad|>",
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<unit>", "</unit>",
            "<user_video_slot>", "</user_video_slot>",
            "<user_audio_slot>", "</user_audio_slot>",
            "<input_event_slot>", "</input_event_slot>",
            "<standalone_event>", "</standalone_event>",
            "<tool_response_event>", "</tool_response_event>",
            "<ai_spoken_slot>", "</ai_spoken_slot>",
            "<ai_non_spoken_slot>", "</ai_non_spoken_slot>",
            "<ai_fc_slot>", "</ai_fc_slot>",
            "<|non_spoken_eos|>", "<|non_spoken_budget_reached|>",
            "<|non_spoken_hold|>", "<|non_spoken_abort|>",
        };
        for (const char * name : filtered_names) {
            add_filtered(find_token(name));
        }
        add_filtered(ctx_omni->special_token_eos);
    }

#ifdef __ANDROID__
    const auto & spec_types = params->speculative.types;
    const bool has_dspark = ctx_omni->ctx_spec && ctx_omni->ctx_dft &&
        std::find(spec_types.begin(), spec_types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != spec_types.end();
    const auto * draft_model = has_dspark ? llama_get_model(ctx_omni->ctx_dft) : nullptr;
    const auto draft_device = draft_model && llama_model_n_devices(draft_model) > 0
        ? llama_model_get_device(draft_model, 0) : nullptr;
    const auto vision_name = ctx_omni->ctx_vision ? omni_perf_filename(params->vpm_model) : "none";
    const auto draft_name = has_dspark ? omni_perf_filename(params->speculative.draft.mparams.path) : "none";
    if (__android_log_print) {
        __android_log_print(ANDROID_LOG_INFO, "OmniPerf",
            "init prompt_cache=%s vocoder=%s vision=%s dspark=%s nt=%d "
            "token2mel_backend_requested=%s vocoder_backend_requested=%s vision_backend=%s dspark_backend=%s",
            perf_prompt_cache.c_str(), perf_vocoder.c_str(), vision_name.c_str(), draft_name.c_str(), perf_nt,
            perf_t2m_request, perf_vocoder_request,
            omni_perf_backend(ctx_omni->ctx_vision ? vision_backend_name(ctx_omni->ctx_vision) : nullptr),
            omni_perf_backend(draft_device ? ggml_backend_dev_name(draft_device) : (draft_model ? "CPU" : nullptr)));
    }
#endif

    // ANE/CoreML warmup: pre-load models into NPU to avoid first-inference latency
    omni_warmup_ane(ctx_omni);

    char timing[320];
    std::snprintf(timing, sizeof(timing),
                  "OmniInitTiming: mode=%s bootstrap_ms=%.1f lane_htp_ms=%.1f lane_vk_ms=%.1f "
                  "lane_cpu_tts_ms=%.1f split_token2mel_ms=%.1f split_vocoder_ms=%.1f total_ms=%.1f",
                  parallel ? "parallel" : "serial", bootstrap_ms, lane_htp_ms, lane_vk_ms,
                  lane_cpu_tts_ms, split_token2mel_ms, split_vocoder_ms, elapsed_ms(started));
#ifdef __ANDROID__
    if (__android_log_print) {
        __android_log_print(ANDROID_LOG_INFO, "OmniPerf", "%s", timing);
    }
#else
    LOG_INF("%s\n", timing);
#endif
    print_with_timestamp("=== omni_init success: ctx_llama = %p\n", (void*)ctx_omni->ctx_llama);
    if (ctx_omni->ctx_spec) {
        params->speculative.draft.ctx_tgt = speculative.draft.ctx_tgt;
        params->speculative.draft.ctx_dft = speculative.draft.ctx_dft;
    }
    // Sampler initialization can disable backend sampling for grammar or
    // reasoning budgets. Publish that change once the lane readers are done.
    params->sampling.backend_sampling = target_sampling.backend_sampling;
    ctx_omni->params = params;
    omni_register_llama_context(ctx_omni);
    return pending.release();
} catch (const std::exception & e) {
    LOG_ERR("omni_init failed: %s\n", e.what());
    return nullptr;
} catch (...) {
    LOG_ERR("omni_init failed with an unknown exception\n");
    return nullptr;
}

//
// ANE/CoreML warmup — pre-load models into NPU to avoid first-inference latency
//
void omni_warmup_ane(struct omni_context * ctx_omni) {
#if defined(__APPLE__)
    if (!ctx_omni) return;

    LOG_INF("%s: starting ANE/CoreML warmup...\n", __func__);

    // 1. Vision ANE warmup
    if (auto * vision = ctx_omni->ctx_vision.load(std::memory_order_acquire)) {
        vision_coreml_warmup(vision);
    }

    // 2. Future: audio ANE warmup
    // if (ctx_omni->ctx_audio) {
    //     audition_coreml_warmup(ctx_omni->ctx_audio);
    // }

    // 3. Future: other module ANE warmup
    // ...

    LOG_INF("%s: ANE/CoreML warmup finished\n", __func__);
#else
    (void)ctx_omni;
#endif
}

bool omni_tts_queues_empty(struct omni_context * ctx_omni) {
    bool tts_empty = true, t2w_empty = true;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        if (ctx_omni->tts_thread_info && ctx_omni->tts_thread_info->stage) {
            return ctx_omni->tts_thread_info->stage->telemetry().depth == 0 &&
                   ctx_omni->t2w_thread_info->stage->telemetry().depth == 0;
        }
    }
    if (ctx_omni->tts_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
        tts_empty = ctx_omni->tts_thread_info->queue.empty();
    }
    if (ctx_omni->t2w_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
        t2w_empty = ctx_omni->t2w_thread_info->queue.empty();
    }
    return tts_empty && t2w_empty;
}

static void duplex_mark_vision_seq_finished(DuplexPipeline & dup, uint64_t seq) {
    if (seq == 0 || seq <= dup.vision_retired_watermark) {
        return;
    }
    dup.vision_out_of_order_finished.insert(seq);
    while (!dup.vision_out_of_order_finished.empty()) {
        const uint64_t next = *dup.vision_out_of_order_finished.begin();
        if (next != dup.vision_retired_watermark + 1) {
            break;
        }
        if (dup.in_flight_vision_seq != 0 && next >= dup.in_flight_vision_seq) {
            break;
        }
        dup.vision_retired_watermark = next;
        dup.vision_out_of_order_finished.erase(dup.vision_out_of_order_finished.begin());
    }
}

static bool duplex_is_vision_seq_finished(const DuplexPipeline & dup, uint64_t seq) {
    if (seq == 0) {
        return true;
    }
    if (dup.in_flight_vision_seq == seq) {
        return false;
    }
    return seq <= dup.vision_retired_watermark ||
           dup.vision_out_of_order_finished.find(seq) != dup.vision_out_of_order_finished.end();
}

static void duplex_discard_stale_vision(omni_context * ctx, DuplexPipeline & dup, bool stop_lane) {
    std::optional<DuplexVisionJob>   dropped_pending;
    std::optional<DuplexReadyVision> dropped_ready;
    std::deque<DuplexVisionJob>      dropped_event_jobs;
    std::vector<DuplexReadyVision>   dropped_event_ready;
    {
        std::lock_guard<std::mutex> lock(dup.vision_mtx);
        if (stop_lane) {
            dup.vision_stopped = true;
        }
        if (!dup.event_vision_queue.empty()) {
            std::deque<DuplexVisionJob> kept_events;
            while (!dup.event_vision_queue.empty()) {
                DuplexVisionJob job = std::move(dup.event_vision_queue.front());
                dup.event_vision_queue.pop_front();
                if (stop_lane || !ctx || !omni_audio_current(ctx, job.generation)) {
                    duplex_mark_vision_seq_finished(dup, job.seq);
                    dropped_event_jobs.push_back(std::move(job));
                    ++dup.vision_stats.cancelled_generation;
                } else {
                    kept_events.push_back(std::move(job));
                }
            }
            dup.event_vision_queue = std::move(kept_events);
        }
        if (dup.vision_pending.has_value() &&
            (stop_lane || !ctx || !omni_audio_current(ctx, dup.vision_pending->generation))) {
            duplex_mark_vision_seq_finished(dup, dup.vision_pending->seq);
            dropped_pending = std::move(dup.vision_pending);
            dup.vision_pending.reset();
            ++dup.vision_stats.cancelled_generation;
        }
        if (dup.ready_vision.has_value() &&
            (stop_lane || !ctx || !omni_audio_current(ctx, dup.ready_vision->generation))) {
            dropped_ready = std::move(dup.ready_vision);
            dup.ready_vision.reset();
            ++dup.vision_stats.cancelled_generation;
        }
        for (auto it = dup.ready_event_visions.begin(); it != dup.ready_event_visions.end(); ) {
            if (stop_lane || !ctx || !omni_audio_current(ctx, it->second.generation)) {
                dropped_event_ready.push_back(std::move(it->second));
                it = dup.ready_event_visions.erase(it);
                ++dup.vision_stats.cancelled_generation;
            } else {
                ++it;
            }
        }
    }
    dup.vision_cv.notify_all();
    // Destroy dropped_pending / dropped_ready / dropped_event_jobs / dropped_event_ready outside vision_mtx.
}

static void duplex_signal_stop(DuplexPipeline & dup) {
    {
        std::lock_guard<std::mutex> lock(dup.llm_mtx);
        dup.running = false;
    }
    duplex_discard_stale_vision(nullptr, dup, /*stop_lane=*/ true);
    dup.audio_queue.close();
    dup.llm_cv.notify_all();
    dup.decode_done_cv.notify_all();
    dup.in_flight_cv.notify_all();
}

// Signal only. The owning operation joins the workers before freeing their state.
void omni_stop_threads(struct omni_context * ctx_omni) {
    if (ctx_omni->llm_thread_info) {
        ctx_omni->llm_thread_info->stop_worker();
    }
    {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        if (ctx_omni->tts_thread_info && ctx_omni->tts_thread_info->stage) {
            if (!ctx_omni->session_stop_event.load()) {
                ctx_omni->tts_thread_info->stage->bump_generation();
                ctx_omni->t2w_thread_info->stage->bump_generation();
                ctx_omni->audio_generation.fetch_add(1);
            }
            ctx_omni->tts_thread_running = false;
            ctx_omni->t2w_thread_running = false;
            ctx_omni->tts_thread_info->stage->close();
            ctx_omni->t2w_thread_info->stage->close();
        }
    }
    if (ctx_omni->tts_thread_info) {
        auto & tts = *ctx_omni->tts_thread_info;
        {
            std::lock_guard<std::mutex> lock(tts.mtx);
            ctx_omni->tts_thread_running = false;
            while (!tts.queue.empty()) {
                delete tts.queue.front();
                tts.queue.pop();
            }
        }
        tts.cv.notify_all();
    }
    if (ctx_omni->t2w_thread_info) {
        auto & t2w = *ctx_omni->t2w_thread_info;
        {
            std::lock_guard<std::mutex> lock(t2w.mtx);
            ctx_omni->t2w_thread_running = false;
            while (!t2w.queue.empty()) {
                delete t2w.queue.front();
                t2w.queue.pop();
            }
        }
        t2w.cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        ctx_omni->speek_cv.notify_all();
    }
    std::lock_guard<std::mutex> lock(ctx_omni->duplex_lifecycle_mtx);
    if (ctx_omni->duplex != nullptr) {
        duplex_signal_stop(*ctx_omni->duplex);
    }
}

std::string omni_get_session_perf_stats(struct omni_context * ctx_omni) {
#ifdef __ANDROID__
    if (ctx_omni != nullptr) {
        return ctx_omni->duplex_perf.snapshot_json();
    }
#else
    (void) ctx_omni;
#endif
    return "{}";
}

void omni_set_audio_output_cb(struct omni_context * ctx_omni, audio_output_cb_t cb) {
    if (ctx_omni == nullptr) {
        return;
    }
    audio_output_cb_t prev;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->audio_output_cb_mtx);
        prev = std::move(ctx_omni->audio_output_cb);
        ctx_omni->audio_output_cb = std::move(cb);
    }
}

void omni_clear_audio_output_cb(struct omni_context * ctx_omni) {
    omni_set_audio_output_cb(ctx_omni, nullptr);
}

static bool omni_dispatch_audio(struct omni_context * ctx_omni,
                                const float * samples, int n_samples,
                                int sample_rate, bool is_final, uint64_t generation) {
    if (ctx_omni == nullptr) {
        return false;
    }
    audio_output_cb_t cb;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->audio_output_cb_mtx);
        cb = ctx_omni->audio_output_cb;
    }
    // Accept the tagged PCM under the same lock that publishes cancellation.
    // The sink owns this accepted delivery, including any I/O it performs.
    {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        if (!omni_audio_current(ctx_omni, generation)) {
            return false;
        }
    }
    if (cb) {
        cb(samples, n_samples, sample_rate, is_final, generation);
    }
    return true;
}

void omni_invoke_audio_output_cb(struct omni_context * ctx_omni,
                                const float * samples, int n_samples,
                                int sample_rate, bool is_final, uint64_t generation) {
    if (ctx_omni) {
        omni_dispatch_audio(ctx_omni, samples, n_samples, sample_rate, is_final, generation);
    }
}

// Reset a context between backend-protocol sessions: end any duplex session,
// stop+join the LLM/TTS/token2wav worker threads and drain their queues, while
// keeping the loaded model alive so the next session can reuse this context.
void omni_prepare_for_reuse(struct omni_context * ctx_omni) {
    if (ctx_omni == nullptr) {
        return;
    }

    // Clear session-scoped audio callback before stopping threads so queued
    // T2W outputs cannot fire into a closing/reused session.
    omni_clear_audio_output_cb(ctx_omni);

    omni_request_stop(ctx_omni);
    if (ctx_omni->duplex_session) {
        omni_duplex_session_end(ctx_omni);
    }
    duplex_stop_threads(ctx_omni);

    if (ctx_omni->llm_thread_info) {
        ctx_omni->llm_thread_info->stop_worker();
    }
    if (ctx_omni->llm_thread.joinable()) {
        ctx_omni->llm_thread.join();
    }

    if (ctx_omni->tts_thread.joinable()) {
        ctx_omni->tts_thread.join();
    }

    if (ctx_omni->t2w_thread.joinable()) {
        ctx_omni->t2w_thread.join();
    }

    if (ctx_omni->tts_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
        while (!ctx_omni->tts_thread_info->queue.empty()) {
            delete ctx_omni->tts_thread_info->queue.front();
            ctx_omni->tts_thread_info->queue.pop();
        }
    }
    if (ctx_omni->t2w_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
        while (!ctx_omni->t2w_thread_info->queue.empty()) {
            delete ctx_omni->t2w_thread_info->queue.front();
            ctx_omni->t2w_thread_info->queue.pop();
        }
    }

    {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        if (ctx_omni->tts_thread_info) {
            ctx_omni->tts_thread_info->stage.reset();
        }
        if (ctx_omni->t2w_thread_info) {
            ctx_omni->t2w_thread_info->stage.reset();
        }
    }

    if (ctx_omni->ctx_audio) {
        audition_reset_streaming_mel_state(ctx_omni->ctx_audio);
    }
    if (ctx_omni->ctx_llama != nullptr) {
        // Persist learned per-layer hot-expert history once all duplex/LLM workers
        // have joined so sessions kept alive for reuse survive process termination.
        llama_moe_save_hot_cache(ctx_omni->ctx_llama, /*force=*/true);
    }
    omni_speculative_reset(ctx_omni);
    {
        std::lock_guard<std::mutex> tlock(ctx_omni->text_mtx);
        ctx_omni->tool_call_parse_state = {};
        ctx_omni->live_duplex_spoken_text.clear();
        ctx_omni->live_duplex_is_speaking = false;
        ctx_omni->live_duplex_reset_on_next_speak = false;
    }
    {
        std::lock_guard<std::mutex> ftlock(ctx_omni->frame_timing_mtx);
        ctx_omni->frame_timing.clear();
    }

    ctx_omni->session_stop_event = false;
    ctx_omni->break_event = false;
    print_with_timestamp("omni_prepare_for_reuse: inference threads stopped and queues cleared\n");
}

void omni_reset_session_for_reuse(omni_context * ctx_omni) {
    if (!ctx_omni) {
        return;
    }
    omni_prepare_for_reuse(ctx_omni);

    ctx_omni->audio_generation.fetch_add(1);
    // Start like a fresh context: not inside a turn. A stale "mid-turn" state
    // forces SPEAK at the first binary listen/speak decision of the next call.
    ctx_omni->current_turn_ended = true;
    ctx_omni->llm_generation_done = false;
    ctx_omni->ended_with_listen = false;
    ctx_omni->slide_last_was_listen = true;
    ctx_omni->set_speech_done(true);
    ctx_omni->simplex_round_idx = 0;
    ctx_omni->wav_turn_base = 0;
    ctx_omni->round_start_positions.clear();
    ctx_omni->force_listen_used = 0;
    ctx_omni->tts_barge_reset = false;
    ctx_omni->t2w_barge_reset = false;

    if (ctx_omni->ctx_llama) {
        auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
        llama_synchronize(ctx_omni->ctx_llama);
        // On a hit the snapshot overwrites all live rows. A miss clears data
        // before the first decode, including the recurrent backend buffers.
        llama_memory_clear(llama_get_memory(ctx_omni->ctx_llama), /*data=*/ !ctx_omni->duplex_prefix_key);
    }
    common_sampler_reset(ctx_omni->ctx_sampler);
    common_sampler_reset(ctx_omni->ctx_tts_sampler);
    if (ctx_omni->ctx_audio) {
        audition_whisper_clear_kv_cache(ctx_omni->ctx_audio);
    }

    omni_reset_tts_state(ctx_omni);
    ctx_omni->tts_condition_embeddings.clear();
    ctx_omni->tts_condition_length = 0;
    ctx_omni->tts_condition_n_embd = 0;
    if (ctx_omni->token2wav_initialized && ctx_omni->token2wav_session) {
        // Reset to the voice preset's prompt cache loaded by omni_init.
        ctx_omni->token2wav_session->reset();
        ctx_omni->token2wav_buffer = {4218, 4218, 4218};
        ctx_omni->token2wav_wav_idx = 0;
    }

    ctx_omni->n_past = 0;
    ctx_omni->n_keep = 0;
    ctx_omni->canvas_pos = {};
    ctx_omni->begin_decode_metrics();
    if (!ctx_omni->duplex_prefix_key) {
        omni_discard_system_state_snapshot(ctx_omni);
    }
    sliding_window_reset(ctx_omni);
    ctx_omni->system_prompt_initialized = false;
    ctx_omni->system_snapshot_restore_failed = false;

    {
        std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
        ctx_omni->text_queue.clear();
        ctx_omni->text_done_flag = false;
        ctx_omni->text_streaming = false;
    }
}

void omni_free(struct omni_context * ctx_omni) {
    if (ctx_omni == nullptr) {
        return;
    }
    omni_clear_audio_output_cb(ctx_omni);

    omni_request_stop(ctx_omni);
    if (ctx_omni->duplex_session) {
        omni_duplex_session_end(ctx_omni);
    }
    duplex_stop_threads(ctx_omni);

    // 等待 llm 和 tts thread 停止
    if (ctx_omni->llm_thread_info) {
        ctx_omni->llm_thread_info->stop_worker();
    }
    if (ctx_omni->llm_thread.joinable()) {
        ctx_omni->llm_thread.join(); // Wait for the thread to finish
    }
 
    if (ctx_omni->use_tts) {
        if (ctx_omni->tts_thread.joinable()) {
            ctx_omni->tts_thread_info->cv.notify_all(); // Wake up the thread if it's waiting
            ctx_omni->tts_thread.join(); // Wait for the thread to finish
        }
        
        // Stop T2W thread
        if (ctx_omni->t2w_thread.joinable()) {
            ctx_omni->t2w_thread_info->cv.notify_all(); // Wake up the thread if it's waiting
            ctx_omni->t2w_thread.join(); // Wait for the thread to finish
        }
    }
    
    omni_discard_system_state_snapshot(ctx_omni);
    ctx_omni->parked_duplex_prefix.reset();
    vision_free(ctx_omni->ctx_vision.exchange(nullptr));
    audition_free(ctx_omni->ctx_audio);
    
    if (ctx_omni->use_tts) {
        omni_free_tts_context(ctx_omni, ctx_omni->ctx_tts_llama);
        llama_free_model(ctx_omni->model_tts);
        common_sampler_free(ctx_omni->ctx_tts_sampler);

        if (ctx_omni->tts_condition_graph.initialized) {
            tts_condition_graph_free(ctx_omni);
        }
        
        tts_weights_free(ctx_omni);

        // Free C++ Token2Wav session
        if (ctx_omni->token2wav_session) {
            ctx_omni->token2wav_session.reset();
            ctx_omni->token2wav_initialized = false;
            LOG_INF("Token2Wav (C++): session released\n");
        }
        
        // 🔧 停止 Python Token2Wav 服务
        if (ctx_omni->python_t2w_initialized) {
            stop_python_t2w_service(ctx_omni);
        }
        
        // Free ggml-based projector model
        projector_free(ctx_omni->projector);
    }
    
    omni_free_draft(ctx_omni);
    if (ctx_omni->params) {
        ctx_omni->params->speculative.draft.ctx_dft = nullptr;
        ctx_omni->params->speculative.draft.ctx_tgt = nullptr;
    }

    omni_unregister_llama_context(ctx_omni);
    // 🔧 [单双工适配] 只有在拥有模型时才释放 LLM model 和 context
    // 如果是外部传入的模型（模型复用），则不释放
    if (ctx_omni->owns_model) {
        omni_free_context_threadpool(ctx_omni->ctx_llama);
        llama_free(ctx_omni->ctx_llama);
        llama_free_model(ctx_omni->model);
    } else if (ctx_omni->ctx_llama != nullptr) {
        // Borrowed contexts outlive omni_free(); flush learned duplex hot-expert
        // history now while all Omni worker threads are stopped.
        llama_moe_save_hot_cache(ctx_omni->ctx_llama, /*force=*/true);
    }
    common_sampler_free(ctx_omni->ctx_sampler);
    // delete ctx_omni->ctx_tts;
    delete ctx_omni->llm_thread_info;
    delete ctx_omni->audio_input_manager;
    
    // omni_output 还要把里面 output 的每个元素也 delete 下
    if (ctx_omni->use_tts) {
        delete ctx_omni->tts_thread_info;
        delete ctx_omni->t2w_thread_info;
        
        // omni_output 还要把里面 output 的每个元素也 delete 下
        if (ctx_omni->omni_output) {
            for (auto &buffer : ctx_omni->omni_output->output) {
                delete buffer;
            }
            ctx_omni->omni_output->output.clear(); // Clear the vector
            delete ctx_omni->omni_output;
        }
    }

    // NOTE: do NOT call llama_backend_free() here — the backend/model is shared
    // and owned by the server; freeing it would break the still-running process.
    delete ctx_omni;
}

// ==================== 语言设置函数 ====================
// 设置语言并更新 system prompt（zh=中文，en=英文）
// 基于 Python MiniCPM-o-4_5 modeling_minicpmo.py 中的 audio_assistant 模式 prompt
void omni_set_language(struct omni_context * ctx_omni, const std::string & lang) {
    if (ctx_omni == nullptr) {
        print_with_timestamp("omni_set_language: ctx_omni is null\n");
        return;
    }
    
    ctx_omni->language = lang;
    print_with_timestamp("omni_set_language: setting language to '%s'\n", lang.c_str());
    
    if (ctx_omni->duplex_mode) {
        if (ctx_omni->duplex_slot_protocol) {
            ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nStreaming Omni Conversation.\n<|audio_start|>";
            ctx_omni->audio_assistant_prompt   = "<|audio_end|><|im_end|>";
            ctx_omni->omni_voice_clone_prompt  = "<|im_start|>system\nStreaming Omni Conversation.\n<|audio_start|>";
            ctx_omni->omni_assistant_prompt    = "<|audio_end|><|im_end|>";
        } else {
            // 双工模式（o4.5）：prompt 固定使用英文（与 Python 对齐）
            ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
            ctx_omni->audio_assistant_prompt = "<|audio_end|><|im_end|>\n";
            ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
            ctx_omni->omni_assistant_prompt = "<|audio_end|><|im_end|>\n";
        }
    } else {
        // 非双工模式（audio_assistant 模式）：根据语言设置 prompt
        if (lang == "en") {
            // 英文 prompt（来自 Python modeling_minicpmo.py）
            ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nClone the voice in the provided audio prompt.\n<|audio_start|>";
            ctx_omni->audio_assistant_prompt = "<|audio_end|>Please assist users while maintaining this voice style. Please answer the user's questions seriously and in a high quality. Please chat with the user in a highly human-like and oral style. You are a helpful assistant developed by ModelBest: MiniCPM-Omni.<|im_end|>\n<|im_start|>user\n";
            
            ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\nClone the voice in the provided audio prompt.\n<|audio_start|>";
            ctx_omni->omni_assistant_prompt = "<|audio_end|>Please assist users while maintaining this voice style. Please answer the user's questions seriously and in a high quality. Please chat with the user in a highly human-like and oral style.<|im_end|>\n<|im_start|>user\n";
        } else {
            // 中文 prompt（默认，来自 Python modeling_minicpmo.py）
            ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
            ctx_omni->audio_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n<|im_start|>user\n";
            
            ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
            ctx_omni->omni_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。<|im_end|>\n<|im_start|>user\n";
        }
    }
    
    // 🔧 [关键] 重置 system_prompt_initialized，让下次 stream_prefill(index=0) 重新 prefill system prompt
    ctx_omni->system_prompt_initialized = false;
    
    print_with_timestamp("omni_set_language: prompts updated for language '%s', system_prompt_initialized reset to false\n", lang.c_str());
}

static void process_audio(struct omni_context * ctx_omni, struct omni_embed * embeds, common_params * params, bool save_spk_emb=false) {
    LOG_INF("%s: audio token past: %d\n", __func__, ctx_omni->n_past);
    auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
    omni_eval_embed(ctx_omni->ctx_llama, embeds, params->n_batch, &ctx_omni->n_past);
    LOG_INF("%s: audio token past after eval: %d\n", __func__, ctx_omni->n_past);
}

static bool eval_prefix(omni_context * ctx_omni, common_params * params) {
    return eval_string(ctx_omni, params, "<|im_start|>user\n", params->n_batch, &ctx_omni->n_past, false);
}

void eval_prefix_with_hidden(struct omni_context* ctx_omni, common_params* params, float *& hidden_states){
    std::string prefix = "<|im_start|>user\n";
    std::cout << "prefix : " << prefix << std::endl;
    eval_string_with_hidden(ctx_omni, params, prefix.c_str(), params->n_batch, &ctx_omni->n_past, false, hidden_states);
}

/**
 * LLM线程函数：负责处理多模态（视觉+音频）嵌入的前缀填充（prefill）
 * 
 * 这个函数在一个独立线程中运行，主要职责是：
 * 1. 从队列中获取视觉和音频嵌入数据
 * 2. 将嵌入数据组合成LLM可以处理的格式
 * 3. 执行前缀填充，为后续的文本生成做准备
 * 4. 协调与解码线程的同步
 * 
 */
// Helper: prefill vision chunks (overview + optional slices) with variable per-chunk token counts
// and Canvas M-RoPE 4D positions when running on an M-RoPE / IMRoPE model.
static bool omni_prefill_vision_chunks(
        struct omni_context * ctx_omni,
        common_params * params,
        const std::vector<std::vector<float>> & vision_chunks,
        const OmniVisionGridInfo & grid,
        bool emit_unit_prefix,
        bool emit_video_slot_tags,
        OmniPrefillFailure * failure = nullptr) {
    if (vision_chunks.empty()) {
        return true;
    }
    const struct llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    const int hidden_size    = llama_model_n_embd(model);
    const int n_pos_per_embd = omni_model_n_pos_per_embd(model);
    const int n_chunks       = (int) vision_chunks.size();
    const bool has_slices    = (n_chunks > 1);
    const int ov_tokens      = (hidden_size > 0) ? (int) (vision_chunks[0].size() / (size_t) hidden_size) : 0;

    if (emit_unit_prefix) {
        if (!eval_string(ctx_omni, params, "<unit>", params->n_batch, &ctx_omni->n_past, false, false, failure)) {
            return false;
        }
    }
    if (emit_video_slot_tags) {
        if (!eval_string(ctx_omni, params, "<user_video_slot>", params->n_batch, &ctx_omni->n_past, false, false, failure)) {
            return false;
        }
    }

    if (n_pos_per_embd != 4) {
        if (!eval_string(ctx_omni, params, "<image>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
        if (!prefill_with_emb(ctx_omni, params, const_cast<float *>(vision_chunks[0].data()), ov_tokens, params->n_batch, &ctx_omni->n_past, failure)) return false;
        if (!eval_string(ctx_omni, params, "</image>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
        if (has_slices) {
            for (int i = 1; i < n_chunks; ++i) {
                const int sl_tokens = (hidden_size > 0) ? (int) (vision_chunks[i].size() / (size_t) hidden_size) : 0;
                if (!eval_string(ctx_omni, params, "<slice>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
                if (!prefill_with_emb(ctx_omni, params, const_cast<float *>(vision_chunks[i].data()), sl_tokens, params->n_batch, &ctx_omni->n_past, failure)) return false;
                if (!eval_string(ctx_omni, params, "</slice>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
            }
            if (!eval_string(ctx_omni, params, "\n", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
        }
    } else {
        // 4D Canvas M-RoPE multi-step path:
        // Note: token batches require strictly increasing slot-0 pos (p0 < seq_pos_min),
        // while embedding batches allow p0 <= seq_pos_min. We keep H, W on the exact canvas grid
        // anchored at `base` and advance slot-0 pos cleanly so every batch satisfies llama-batch checks.
        int ov_gh = grid.llm_th;
        int ov_gw = grid.llm_tw;
        if (ov_gh <= 0 || ov_gw <= 0 || ov_gh * ov_gw != ov_tokens) {
            ov_gh = 1;
            ov_gw = ov_tokens;
        }
        int sl_rows = has_slices ? grid.slice_rows : 0;
        int sl_cols = has_slices ? grid.slice_cols : 0;
        int sl_gh   = has_slices ? grid.slice_gh   : 0;
        int sl_gw   = has_slices ? grid.slice_gw   : 0;
        if (has_slices && (sl_rows <= 0 || sl_cols <= 0 || sl_rows * sl_cols != n_chunks - 1)) {
            sl_rows = 1;
            sl_cols = n_chunks - 1;
        }
        if (has_slices && (sl_gh <= 0 || sl_gw <= 0)) {
            const int sl0_toks = (hidden_size > 0) ? (int) (vision_chunks[1].size() / (size_t) hidden_size) : 0;
            sl_gh = 1;
            sl_gw = sl0_toks;
        }
        const int32_t canvas_H = has_slices ? (sl_rows * sl_gh) : ov_gh;
        const int32_t canvas_W = has_slices ? (sl_cols * sl_gw) : ov_gw;

        if (ctx_omni->n_past == 0) {
            ctx_omni->canvas_pos = {0, 0};
        }
        const int32_t base = ctx_omni->canvas_pos.pos;

        // <image> token at pos = base
        if (!eval_string(ctx_omni, params, "<image>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
        const int32_t ov_t = ctx_omni->canvas_pos.pos - 1; // == base (matches p0 for embedding batch)

        // Overview embeddings with Canvas 2D (H, W)
        {
            std::vector<llama_pos> pos_4d((size_t) ov_tokens * 4);
            for (int idx = 0; idx < ov_tokens; ++idx) {
                const int r = (ov_gw > 0) ? (idx / ov_gw) : 0;
                const int c = (ov_gw > 0) ? (idx % ov_gw) : idx;
                const int32_t h_off = has_slices ? omni_canvas_round_linspace(r, ov_gh, canvas_H) : r;
                const int32_t w_off = has_slices ? omni_canvas_round_linspace(c, ov_gw, canvas_W) : c;
                pos_4d[0 * ov_tokens + idx] = ov_t;
                pos_4d[1 * ov_tokens + idx] = base + h_off;
                pos_4d[2 * ov_tokens + idx] = base + w_off;
                pos_4d[3 * ov_tokens + idx] = base; // Temporal RoPE T under section_order="zyxt"
            }
            if (!prefill_with_emb_pos(ctx_omni, params, const_cast<float *>(vision_chunks[0].data()),
                                      ov_tokens, pos_4d, params->n_batch, &ctx_omni->n_past, failure)) {
                return false;
            }
            ctx_omni->canvas_pos.text_pos += ov_tokens;
        }

        // </image> token (pos = base + 1 > ov_t)
        if (!eval_string(ctx_omni, params, "</image>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;

        if (has_slices) {
            for (int i = 1; i < n_chunks; ++i) {
                const int s_idx = i - 1;
                const int sr = (sl_cols > 0) ? (s_idx / sl_cols) : 0;
                const int sc = (sl_cols > 0) ? (s_idx % sl_cols) : s_idx;
                const int sl_tokens = (hidden_size > 0) ? (int) (vision_chunks[i].size() / (size_t) hidden_size) : 0;

                if (!eval_string(ctx_omni, params, "<slice>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
                const int32_t sl_t = ctx_omni->canvas_pos.pos - 1;

                std::vector<llama_pos> pos_4d((size_t) sl_tokens * 4);
                const int cur_gw = (sl_gw > 0 && sl_gh * sl_gw == sl_tokens) ? sl_gw : sl_tokens;
                for (int idx = 0; idx < sl_tokens; ++idx) {
                    const int r = (cur_gw > 0) ? (idx / cur_gw) : 0;
                    const int c = (cur_gw > 0) ? (idx % cur_gw) : idx;
                    pos_4d[0 * sl_tokens + idx] = sl_t;
                    pos_4d[1 * sl_tokens + idx] = base + sr * sl_gh + r;
                    pos_4d[2 * sl_tokens + idx] = base + sc * sl_gw + c;
                    pos_4d[3 * sl_tokens + idx] = base; // Temporal RoPE T under section_order="zyxt"
                }
                if (!prefill_with_emb_pos(ctx_omni, params, const_cast<float *>(vision_chunks[i].data()),
                                          sl_tokens, pos_4d, params->n_batch, &ctx_omni->n_past, failure)) {
                    return false;
                }
                ctx_omni->canvas_pos.text_pos += sl_tokens;

                if (!eval_string(ctx_omni, params, "</slice>", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
            }
            if (!eval_string(ctx_omni, params, "\n", params->n_batch, &ctx_omni->n_past, false, false, failure)) return false;
        }

        // Advance canvas_pos.pos to at least base + max(canvas_H, canvas_W) + 1
        ctx_omni->canvas_pos.pos = std::max(ctx_omni->canvas_pos.pos, base + std::max(canvas_H, canvas_W) + 1);
    }

    if (emit_video_slot_tags) {
        if (!eval_string(ctx_omni, params, "</user_video_slot>", params->n_batch, &ctx_omni->n_past, false, false, failure)) {
            return false;
        }
    }
    return true;
}

void llm_thread_func(omni_context* ctx_omni, common_params* params){
    llama_set_current_thread_name("omni-llm");
    omni_apply_ctx_cpu_affinity(ctx_omni);
    print_with_timestamp("LLM thread started\n");
    // 获取模型的隐藏层维度，用于计算token数量
    const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    
    // ========== 主循环：持续处理嵌入数据 ==========
    LLMThreadInfo::Batch llm_embeds;
    while (ctx_omni->llm_thread_info->take_batch(llm_embeds)) {
        {
            // 🔧 [诊断] 打印 prefill 开始时的 n_past
            print_with_timestamp("LLM thread: start prefill, n_past=%d, n_keep=%d, n_ctx=%d\n",
                                 ctx_omni->n_past, ctx_omni->n_keep, params->n_ctx);
            
            // 🔧 [修复] prefill 阶段不清除 KV cache，保持累积
            // 无论单工还是双工模式，prefill 都是累积用户输入
            // KV cache 只在以下情况清除：
            //   1. 新会话开始（通过 reset API）
            //   2. 滑动窗口触发（context 满了）
            print_with_timestamp("LLM thread: prefill continuing, n_past=%d (no KV cache clear)\n", ctx_omni->n_past);
            
            print_with_timestamp("Batch processing %zu llm prefill\n", llm_embeds.size());

            // 🔧 [与 Python 对齐] 只有非双工模式才添加 <|im_start|>user\n
            // 双工模式: 直接用 <unit> 标记用户输入开始，不需要 <|im_start|>user\n
            // 非双工模式: <|im_start|>system....<|im_end|>\n<|im_start|>user\n<|audio_start|>audio<|audio_end|><|im_end|>\n<|im_start|>assistant...
            // 🔧 [整合] <|im_start|>user\n 已在 sys prompt 末尾添加（第一轮），
            // 后续轮次在 stream_decode 结束时添加
            // 不再需要在这里动态添加

            // 🔧 [重构] 逐个处理嵌入数据，正确添加特殊标记
            // 遍历所有嵌入数据
            for (int il = 0; il < (int)llm_embeds.size(); ++il) {
                std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                auto embeds = std::move(llm_embeds[il]);
                
                // 🔧 [#39 滑动窗口] 注册 unit 开始
                if (ctx_omni->sliding_window_config.mode != "off") {
                    sliding_window_register_unit_start(ctx_omni);
                }
                
                // ========== 子分支1：处理包含视觉嵌入的数据 ==========
                // 🔧 [高清模式] vision_embed 现在是二维 vector: [0]=overview, [1..n]=slices
                if (embeds->vision_embed.size() > 0){
                    int n_chunks = (int)embeds->vision_embed.size();
                    int n_audio_tokens = embeds->audio_embed.size() / hidden_size;
                    bool has_audio = (n_audio_tokens > 0);
                    bool has_slices = (n_chunks > 1);
                    const bool use_slot_proto = ctx_omni->duplex_mode && ctx_omni->duplex_slot_protocol;

                    omni_prefill_vision_chunks(
                        ctx_omni, params,
                        embeds->vision_embed, embeds->vision_grid,
                        /*emit_unit_prefix=*/ ctx_omni->duplex_mode,
                        /*emit_video_slot_tags=*/ use_slot_proto);

                    print_with_timestamp("Omni模式: %d vision chunks, %d audio tokens, has_slices=%d, slot_proto=%d\n",
                                        n_chunks, n_audio_tokens, has_slices, (int) use_slot_proto);

                    // 音频部分
                    if (has_audio) {
                        if (use_slot_proto) {
                            eval_string(ctx_omni, params, "<user_audio_slot>", params->n_batch, &ctx_omni->n_past, false);
                            prefill_with_emb(ctx_omni, params, embeds->audio_embed.data(), n_audio_tokens,
                                            params->n_batch, &ctx_omni->n_past);
                            eval_string(ctx_omni, params, "</user_audio_slot>", params->n_batch, &ctx_omni->n_past, false);
                        } else {
                            if (!ctx_omni->duplex_mode) {
                                eval_string(ctx_omni, params, "<|audio_start|>", params->n_batch, &ctx_omni->n_past, false);
                            }
                            prefill_with_emb(ctx_omni, params, embeds->audio_embed.data(), n_audio_tokens,
                                            params->n_batch, &ctx_omni->n_past);
                            if (!ctx_omni->duplex_mode) {
                                eval_string(ctx_omni, params, "<|audio_end|>", params->n_batch, &ctx_omni->n_past, false);
                            }
                        }
                    }
                    if (!embeds->user_text.empty()) {
                        const std::string event_text = use_slot_proto
                            ? omni_format_duplex_event_text(ctx_omni, embeds->user_text)
                            : embeds->user_text;
                        if (!event_text.empty()) {
                            eval_string(ctx_omni, params, event_text.c_str(), params->n_batch, &ctx_omni->n_past, false);
                            if (ctx_omni->duplex_mode) {
                                ctx_omni->force_listen_used  = ctx_omni->force_listen_count;
                                ctx_omni->current_turn_ended = false;
                            }
                        }
                    }
                    if (use_slot_proto) {
                        eval_string(ctx_omni, params, "<ai_spoken_slot>", params->n_batch, &ctx_omni->n_past, false);
                    }
                }
                // ========== 子分支2：处理只有音频嵌入的数据（纯音频模式） ==========
                else if (!embeds->audio_embed.empty()) {
                    int n_audio_tokens = embeds->audio_embed.size() / hidden_size;
                    const bool use_slot_proto = ctx_omni->duplex_mode && ctx_omni->duplex_slot_protocol;
                    print_with_timestamp("用户语音: %d audio tokens (slot_proto=%d)\n", n_audio_tokens, (int) use_slot_proto);

                    if (use_slot_proto) {
                        eval_string(ctx_omni, params, "<unit><user_audio_slot>", params->n_batch, &ctx_omni->n_past, false);
                        prefill_with_emb(ctx_omni, params, embeds->audio_embed.data(), n_audio_tokens,
                                        params->n_batch, &ctx_omni->n_past);
                        eval_string(ctx_omni, params, "</user_audio_slot>", params->n_batch, &ctx_omni->n_past, false);
                        if (!embeds->user_text.empty()) {
                            std::string event_text = embeds->user_text;
                            if (ctx_omni->slot_token_input_event_start >= 0) {
                                const size_t f = event_text.find_first_not_of(" \t\r\n");
                                const size_t l = event_text.find_last_not_of(" \t\r\n");
                                if (f != std::string::npos) {
                                    event_text = event_text.substr(f, l - f + 1);
                                    if (event_text.compare(0, 18, "<input_event_slot>") != 0) {
                                        event_text = "<input_event_slot><standalone_event>" + event_text +
                                                     "</standalone_event></input_event_slot>";
                                    }
                                } else {
                                    event_text.clear();
                                }
                            }
                            if (!event_text.empty()) {
                                eval_string(ctx_omni, params, event_text.c_str(), params->n_batch, &ctx_omni->n_past, false);
                                ctx_omni->force_listen_used  = ctx_omni->force_listen_count;
                                ctx_omni->current_turn_ended = false;
                            }
                        }
                        eval_string(ctx_omni, params, "<ai_spoken_slot>", params->n_batch, &ctx_omni->n_past, false);
                    } else {
                        if (ctx_omni->duplex_mode) {
                            eval_string(ctx_omni, params, "<unit>", params->n_batch, &ctx_omni->n_past, false);
                        } else {
                            eval_string(ctx_omni, params, "<|audio_start|>", params->n_batch, &ctx_omni->n_past, false);
                        }
                        prefill_with_emb(ctx_omni, params, embeds->audio_embed.data(), n_audio_tokens,
                                        params->n_batch, &ctx_omni->n_past);
                        if (!ctx_omni->duplex_mode) {
                            eval_string(ctx_omni, params, "<|audio_end|>", params->n_batch, &ctx_omni->n_past, false);
                        }
                        if (!embeds->user_text.empty()) {
                            eval_string(ctx_omni, params, embeds->user_text.c_str(), params->n_batch, &ctx_omni->n_past, false);
                            if (ctx_omni->duplex_mode) {
                                ctx_omni->force_listen_used  = ctx_omni->force_listen_count;
                                ctx_omni->current_turn_ended = false;
                            }
                        }
                    }
                }
                // 子分支3：纯文本输入（turn-based chat 文本对话）
                // 单工：assistant_prompt 末尾已带 <|im_start|>user\n，文本本身不需要
                //       任何 <|audio_start|>/<|audio_end|> 之类的 modality 包裹。
                // 双工：与音频对齐，先 <unit> 再写入文本。
                else if (!embeds->user_text.empty()) {
                    const bool use_slot_proto = ctx_omni->duplex_mode && ctx_omni->duplex_slot_protocol;
                    if (ctx_omni->duplex_mode) {
                        eval_string(ctx_omni, params, "<unit>", params->n_batch, &ctx_omni->n_past, false);
                    }
                    std::string event_text = embeds->user_text;
                    if (use_slot_proto && ctx_omni->slot_token_input_event_start >= 0) {
                        const size_t f = event_text.find_first_not_of(" \t\r\n");
                        const size_t l = event_text.find_last_not_of(" \t\r\n");
                        if (f != std::string::npos) {
                            event_text = event_text.substr(f, l - f + 1);
                            if (event_text.compare(0, 18, "<input_event_slot>") != 0) {
                                event_text = "<input_event_slot><standalone_event>" + event_text +
                                             "</standalone_event></input_event_slot>";
                            }
                        } else {
                            event_text.clear();
                        }
                    }
                    if (!event_text.empty()) {
                        eval_string(ctx_omni, params, event_text.c_str(), params->n_batch, &ctx_omni->n_past, false);
                        if (ctx_omni->duplex_mode) {
                            ctx_omni->force_listen_used  = ctx_omni->force_listen_count;
                            ctx_omni->current_turn_ended = false;
                        }
                    }
                    if (use_slot_proto) {
                        eval_string(ctx_omni, params, "<ai_spoken_slot>", params->n_batch, &ctx_omni->n_past, false);
                    }
                }
                
                // 🔧 [#39 滑动窗口] 注册 unit 结束
                if (ctx_omni->sliding_window_config.mode != "off") {
                    std::string input_type = embeds->vision_embed.size() > 0 ? "omni"
                                           : !embeds->audio_embed.empty()    ? "audio"
                                           :                                   "text";
                    sliding_window_register_unit_end(ctx_omni, input_type, {}, false);
                }
                
            }
            
            // 🔧 [诊断] 打印 prefill 结束后的 n_past
            print_with_timestamp("LLM thread: prefill done, n_past=%d, n_keep=%d, 本次消耗 %d tokens, duplex_mode=%d\n",
                                 ctx_omni->n_past, ctx_omni->n_keep, 
                                 ctx_omni->n_past - ctx_omni->n_keep,
                                 ctx_omni->duplex_mode);
            
            // 🔧 [#39 滑动窗口] prefill 完成后检查是否需要滑窗
            if (ctx_omni->sliding_window_config.mode != "off") {
                std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                sliding_window_enforce(ctx_omni);
            }
        }
        
        ctx_omni->publish_kv_length();
        ctx_omni->llm_thread_info->finish_batch();
    }
}

static const std::vector<llama_token> g_special_token_ids = {
    151667,  // <think>
    151668,  // </think>
    151704,  // <|tts_eos|> - TTS 结束标记
    151706,  // <|speak|> - 🔧 Python 的 chunk_speak_token_ids 会过滤此 token
    151705,  // <|listen|> - 双工模式切换到听的标记
    151718,  // <|chunk_eos|> - chunk 结束标记
    151721,  // <|chunk_tts_eos|> - TTS chunk 结束标记
    151717,  // <|turn_eos|> - 轮次结束标记
    271,     // <reserved_182> (newline, appears near think tags)
};

// Known empty token IDs (from file_loader.py)
// WARNING: These tokens were incorrectly marked as "empty" but they actually decode to real text!
// 99692 = "好的", 104314 = "给你", 99526 = "讲"
// DO NOT add tokens here without verifying they actually decode to empty string!
static const std::set<llama_token> g_known_empty_token_ids = {
    // Intentionally empty - no tokens confirmed to decode to truly empty strings
};

// Dynamic TTS token validator (MiniCPM-o 5.5 + 4.5):
// Replaces legacy hardcoded `tid >= 150000` cutoff with dynamic vocab limit & resolved special tokens.
bool omni_is_valid_tts_token(const struct omni_context * ctx_omni, llama_token tid) {
    if (tid < 0) {
        return false;
    }

    if (ctx_omni) {
        const int vocab_limit = ctx_omni->tts_emb_text_vocab_size > 0
            ? ctx_omni->tts_emb_text_vocab_size
            : ctx_omni->emb_text_vocab_size;
        if (vocab_limit > 0 && tid >= vocab_limit) {
            return false;
        }

        // Check dynamically resolved filtered token IDs
        for (llama_token fid : ctx_omni->tts_filtered_token_ids) {
            if (tid == fid) {
                return false;
            }
        }

        // Direct checks against cached special/slot token fields (works even without omni_init)
        const llama_token direct_specials[] = {
            ctx_omni->special_token_speak,
            ctx_omni->special_token_listen,
            ctx_omni->special_token_chunk_eos,
            ctx_omni->special_token_chunk_tts_eos,
            ctx_omni->special_token_turn_eos,
            ctx_omni->special_token_tts_eos,
            ctx_omni->special_token_eos,
            ctx_omni->tts_bos_token_id,
            ctx_omni->special_token_unit_end,
            ctx_omni->special_token_tts_pad,
            ctx_omni->slot_token_user_video_start,
            ctx_omni->slot_token_user_video_end,
            ctx_omni->slot_token_user_audio_start,
            ctx_omni->slot_token_user_audio_end,
            ctx_omni->slot_token_input_event_start,
            ctx_omni->slot_token_input_event_end,
            ctx_omni->slot_token_standalone_event_start,
            ctx_omni->slot_token_standalone_event_end,
            ctx_omni->slot_token_ai_spoken_start,
            ctx_omni->slot_token_ai_spoken_end,
            ctx_omni->slot_token_ai_fc_start,
            ctx_omni->slot_token_ai_fc_end,
        };
        for (llama_token sid : direct_specials) {
            if (sid >= 0 && tid == sid) {
                return false;
            }
        }
    } else {
        for (llama_token sid : g_special_token_ids) {
            if (tid == sid) {
                return false;
            }
        }
    }

    if (g_known_empty_token_ids.find(tid) != g_known_empty_token_ids.end()) {
        return false;
    }

    return true;
}

// Helper function to check if a token should be filtered out
static bool is_valid_tts_token(const struct omni_context * ctx_omni, llama_token tid) {
    return omni_is_valid_tts_token(ctx_omni, tid);
}

OmniToolCallParseState::Result OmniToolCallParseState::consume(std::string_view piece) {
    constexpr std::string_view open_tag = "<tool_call";
    constexpr std::string_view close_tag = "</tool_call>";
    Result result;
    bool resolve_previous = mode == Mode::speech && tag_prefix != 0;
    bool suppressed = mode != Mode::speech;

    for (char ch : piece) {
        switch (mode) {
            case Mode::speech: {
                if (tag_prefix == 1) {
                    closing_prefix = ch == '/';
                }
                const std::string_view tag = closing_prefix ? close_tag : open_tag;
                if (ch == tag[tag_prefix]) {
                    if (++tag_prefix == tag.size()) {
                        mode = closing_prefix ? Mode::speech : Mode::opening_tag;
                        tag_prefix = 0;
                        resolve_previous = false;
                        suppressed = true;
                    }
                } else {
                    // The mismatch disproves the candidate from the previous
                    // piece. The current byte can itself begin a new tag.
                    result.release_pending |= resolve_previous;
                    resolve_previous = false;
                    tag_prefix = ch == '<' ? 1 : 0;
                }
                break;
            }
            case Mode::opening_tag:
                if (ch == '>') {
                    mode = Mode::payload;
                }
                break;
            case Mode::payload:
                if (in_string) {
                    if (escaped) {
                        escaped = false;
                    } else if (ch == '\\') {
                        escaped = true;
                    } else if (ch == '"') {
                        in_string = false;
                    }
                } else if (ch == close_tag[tag_prefix]) {
                    if (++tag_prefix == close_tag.size()) {
                        mode = Mode::speech;
                        tag_prefix = 0;
                    }
                } else {
                    tag_prefix = ch == '<' ? 1 : 0;
                    in_string = ch == '"';
                }
                break;
        }
    }
    result.hold = !suppressed && mode == Mode::speech && tag_prefix != 0;
    result.speak = !suppressed && !result.hold;
    return result;
}

static std::string omni_spoken_piece(std::string piece) {
    for (const char * token : {"<|tts_eos|>", "</s>", "<|listen|>", "<|turn_eos|>",
                              "<|chunk_eos|>", "<|chunk_tts_eos|>"}) {
        const size_t pos = piece.find(token);
        if (pos != std::string::npos) {
            piece.erase(pos);
        }
    }
    for (const char * token : {"<|speak|>", "<think>", "</think>"}) {
        for (size_t pos = piece.find(token); pos != std::string::npos; pos = piece.find(token)) {
            piece.erase(pos, std::strlen(token));
        }
    }
    return piece;
}

static int omni_collect_spoken_token(omni_context * ctx_omni, llama_token id, const char * piece,
                                    const float * hidden, int n_embd, std::vector<llama_token> & ids,
                                    std::vector<float> & rows, std::string & spoken_text,
                                    std::vector<size_t> * piece_lengths = nullptr) {
    std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
    auto & state = ctx_omni->tool_call_parse_state;
    const auto type = get_token_type(ctx_omni, id);
    if (ctx_omni->generation_interrupted() || type == OmniTokenType::TURN_EOS ||
        type == OmniTokenType::TTS_EOS || type == OmniTokenType::EOS || type == OmniTokenType::LISTEN ||
        (!ctx_omni->duplex_mode && omni_is_end_token(ctx_omni, id))) {
        state = {};
        return 0;
    }
    if (id >= 0 && id == ctx_omni->slot_token_ai_fc_start) {
        state.pending.clear();
        state.in_fc_slot = true;
        return 0;
    }
    if (id >= 0 && id == ctx_omni->slot_token_ai_fc_end) {
        state.in_fc_slot = false;
        return 0;
    }
    // Protocol delimiters between ticks are outside the XML stream.
    if (state.in_fc_slot || type != OmniTokenType::NORMAL || !piece || !*piece) {
        return 0;
    }

    const auto emit = [&](llama_token token, const std::string & text, const float * row) {
        ids.push_back(token);
        rows.insert(rows.end(), row, row + n_embd);
        spoken_text += text;
        if (piece_lengths) {
            piece_lengths->push_back(text.size());
        }
        if (ctx_omni->duplex_mode && !text.empty()) {
            if (ctx_omni->live_duplex_reset_on_next_speak ||
                (ctx_omni->slide_last_was_listen.load() && !ctx_omni->live_duplex_is_speaking)) {
                ctx_omni->live_duplex_spoken_text.clear();
                ctx_omni->live_duplex_reset_on_next_speak = false;
            }
            ctx_omni->live_duplex_spoken_text += text;
            ctx_omni->live_duplex_is_speaking = true;
        }
    };

    const size_t start = ids.size();
    const auto result = state.consume(piece);
    if (result.release_pending) {
        for (const auto & token : state.pending) {
            emit(token.id, token.text, token.hidden.data());
        }
        state.pending.clear();
    } else if (!result.hold) {
        state.pending.clear();
    }
    if (hidden && is_valid_tts_token(ctx_omni, id)) {
        if (result.speak) {
            emit(id, omni_spoken_piece(piece), hidden);
        } else if (result.hold) {
            state.pending.push_back({id, omni_spoken_piece(piece), std::vector<float>(hidden, hidden + n_embd)});
        }
    }
    return (int) (ids.size() - start);
}

// Helper function to filter special tokens (matching Python file_loader.py logic)
static void filter_special_tokens(
    const struct omni_context * ctx_omni,
    std::vector<llama_token>& token_ids,
    std::vector<float>& hidden_states,
    int n_embd
) {
    // Validate input: hidden_states should have size = token_ids.size() * n_embd
    if (hidden_states.size() != token_ids.size() * n_embd) {
        LOG_ERR("filter_special_tokens: hidden_states size (%zu) != token_ids.size() * n_embd (%zu * %d)\n",
                hidden_states.size(), token_ids.size(), n_embd);
        return;  // Don't filter if sizes don't match
    }

    size_t original_size = token_ids.size();

    // Filter out special/control tokens and out-of-vocab tokens
    // IMPORTANT: Keep token_ids and hidden_states aligned by filtering them together
    std::vector<llama_token> filtered_token_ids;
    std::vector<float> filtered_hidden_states;
    
    for (size_t i = 0; i < token_ids.size(); ++i) {
        llama_token tid = token_ids[i];
        
        // Use the shared is_valid_tts_token function
        if (!is_valid_tts_token(ctx_omni, tid)) continue;
        
        // Keep this token and its corresponding hidden state
        filtered_token_ids.push_back(tid);
        // Copy corresponding hidden state (n_embd floats per token)
        for (int j = 0; j < n_embd; ++j) {
            filtered_hidden_states.push_back(hidden_states[i * n_embd + j]);
        }
    }
    
    // Filter out leading empty tokens (already handled by is_valid_tts_token for known_empty_token_ids)
    size_t start_idx = 0;
    for (size_t i = 0; i < filtered_token_ids.size(); ++i) {
        if (g_known_empty_token_ids.find(filtered_token_ids[i]) == g_known_empty_token_ids.end()) {
            start_idx = i;
            break;
        }
    }
    
    // Apply start_idx filter to both token_ids and hidden_states
    if (start_idx > 0) {
        filtered_token_ids.erase(filtered_token_ids.begin(), filtered_token_ids.begin() + start_idx);
        filtered_hidden_states.erase(filtered_hidden_states.begin(), 
                                     filtered_hidden_states.begin() + start_idx * n_embd);
    }
    
    // Validate alignment after filtering
    if (filtered_hidden_states.size() != filtered_token_ids.size() * n_embd) {
        LOG_ERR("filter_special_tokens: alignment error after filtering! token_ids.size()=%zu, hidden_states.size()=%zu, n_embd=%d\n",
                filtered_token_ids.size(), filtered_hidden_states.size(), n_embd);
        return;  // Don't update if alignment is broken
    }
    
    // Update input vectors
    token_ids = filtered_token_ids;
    hidden_states = filtered_hidden_states;
    
    if (original_size != token_ids.size()) {
    }
}

// Reserve KV space before conditioning so a rollover never interrupts sampling.
static int tts_reserve_chunk(omni_context * ctx_omni, int condition_tokens, int max_audio_tokens,
                             int & n_past_tts, bool two_phases = false) {
    const int32_t tts_ctx_cap = (int32_t) llama_n_ctx(ctx_omni->ctx_tts_llama);
    const int phases = two_phases ? 2 : 1;
    const int transition_tokens = two_phases ? 2 : 0; // text EOS and audio BOS
    const int available = tts_ctx_cap - condition_tokens - transition_tokens - 1;
    const int audio_budget = std::min(max_audio_tokens, available / phases);
    if (audio_budget <= 0) {
        LOG_ERR("TTS: context of %d tokens is too small for a chunk with %d conditioning tokens\n",
                tts_ctx_cap, condition_tokens);
        return 0;
    }

    const int needed_tokens = condition_tokens + transition_tokens + phases * audio_budget;
    if ((int64_t) n_past_tts + needed_tokens >= tts_ctx_cap) {
        if (llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama)) {
            llama_memory_clear(mem, true);
        }
        ctx_omni->tts_n_past_accumulated = 0;
        n_past_tts = 0;
    }
    return audio_budget;
}

// ==============================================================================
// 单工版本的 TTS Audio Token Generation
// 直接从 omni_sinplex.cpp 复制，保证单工模式行为完全一致
// ==============================================================================
static bool generate_audio_tokens_local_simplex(
    struct omni_context * ctx_omni,
    common_params * params,
    const std::vector<float>& merged_embeddings,
    int n_tokens,
    int tts_n_embd,
    int chunk_idx,
    std::vector<int32_t>& output_audio_tokens,
    uint64_t audio_generation,
    const std::string& output_dir = "",
    bool is_final_text_chunk = false  // 🔧 [与 Python 对齐] 是否是最后一个 text chunk
) {
    print_with_timestamp("TTS Simplex: generating audio tokens for chunk %d (n_tokens=%d, tts_n_embd=%d)\n",
                        chunk_idx, n_tokens, tts_n_embd);
    
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = ctx_omni->head_code_num_audio_tokens > 0 ? ctx_omni->head_code_num_audio_tokens : 6562;
    // 🔧 [与 Python 对齐] Python: max_new_token=500，每个 LLM condition 生成直到 EOS
    // 然后每 25 个 tokens yield 一次
    constexpr int max_audio_tokens_per_phase = 500;
    
    if (!ctx_omni->ctx_tts_llama || !ctx_omni->model_tts) {
        LOG_ERR("TTS Simplex: TTS model not loaded\n");
        return false;
    }
    
    if (!ctx_omni->has_tts_head_code() || !ctx_omni->emb_code_weight) {
        LOG_ERR("TTS Simplex: TTS weights not loaded\n");
        return false;
    }
    
    if (merged_embeddings.size() != (size_t)(n_tokens * tts_n_embd)) {
        LOG_ERR("TTS Simplex: merged_embeddings size mismatch: %zu != %d * %d\n",
                merged_embeddings.size(), n_tokens, tts_n_embd);
        return false;
    }
    
    // 🔧 [修复] 在 prefill 之前动态添加 audio_bos embedding
    // Python 中 audio_bos 是在 TTS 类内部（TTSStreamingGenerator.generate_with_buffer）添加的
    // 每个 chunk 都会加 audio_bos: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
    std::vector<float> condition_with_bos = merged_embeddings;  // 复制一份
    int extra_tokens = 0;  // 额外添加的 tokens 数量
    
    // 🔧 [修复 text_eos_embed 时机] text_eos_embed 不再在 condition 构建阶段添加
    // 原因：一个 text chunk 会生成多个 audio chunk，text_eos_embed 放在 condition 中
    // 会导致所有 audio chunk 都受到影响。正确做法是在第一轮 audio 生成结束（EOS）后，
    // 再注入 text_eos_embed + audio_bos 做第二轮生成，这样只影响最后一批 audio tokens。
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;  // TTS 的 text_eos_token_id
    
    // 🔧 [与 Python 对齐] 只添加 audio_bos（总是添加）
    // Python: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
    std::vector<float> audio_bos_embed(tts_n_embd, 0.0f);
    if (tts_text_embedding_lookup(ctx_omni, audio_bos_token_id, audio_bos_embed.data(), tts_n_embd)) {
        condition_with_bos.insert(condition_with_bos.end(), 
                                  audio_bos_embed.begin(), audio_bos_embed.end());
        extra_tokens++;
        print_with_timestamp("TTS Simplex: 在 prefill 前添加 audio_bos (chunk_idx=%d, new_size=%zu)\n", 
                            chunk_idx, condition_with_bos.size() / tts_n_embd);
    } else {
        LOG_ERR("TTS Simplex: failed to get audio_bos embedding\n");
    }
    int n_tokens_with_bos = n_tokens + extra_tokens;  // 包含 audio_bos
    
    // Save condition embeddings (包含 audio_bos)
    ctx_omni->tts_condition_embeddings = condition_with_bos;
    ctx_omni->tts_condition_length = n_tokens_with_bos;
    ctx_omni->tts_condition_n_embd = tts_n_embd;
    ctx_omni->tts_condition_saved = true;
    
    int n_past_tts = 0;
    if (chunk_idx == 0) {
        // 第一个 chunk：清空 KV cache
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
        if (mem) {
            llama_memory_seq_rm(mem, 0, 0, -1);
            print_with_timestamp("TTS Simplex: first chunk - cleared KV cache\n");
        }
        ctx_omni->tts_n_past_accumulated = 0;
        ctx_omni->clear_tts_history();
        ctx_omni->tts_token_buffer.clear();  // 🔧 [与 Python 对齐] 新轮对话清空 buffer
        print_with_timestamp("TTS Simplex: first chunk - cleared tts_all_generated_tokens and tts_token_buffer\n");
    } else {
        n_past_tts = ctx_omni->tts_n_past_accumulated;
        print_with_timestamp("TTS Simplex: chunk %d - keeping KV cache, n_past_tts=%d\n", chunk_idx, n_past_tts);
    }
    const int max_audio_tokens = tts_reserve_chunk(ctx_omni, n_tokens_with_bos, max_audio_tokens_per_phase,
                                                  n_past_tts, is_final_text_chunk);
    if (max_audio_tokens == 0) {
        return false;
    }
    
    // 使用包含 audio_bos 的 condition 进行 prefill
    if (!prefill_with_emb_tts(ctx_omni, params, 
                              condition_with_bos.data(),
                              n_tokens_with_bos, params->n_batch, &n_past_tts)) {
        LOG_ERR("TTS Simplex: prefill_with_emb_tts failed\n");
        return false;
    }
    print_with_timestamp("TTS Simplex: prefill completed, n_past_tts=%d\n", n_past_tts);
    
    // Reuse persistent TTS sampler (owned by ctx_omni) to avoid per-chunk allocation.
    struct common_sampler * tts_sampler = ctx_omni->ctx_tts_sampler;
    bool owned_tts_sampler = false;
    if (!tts_sampler) {
        common_params_sampling tts_sampling = params->sampling;
        tts_sampling.temp = ctx_omni->tts_temperature;
        tts_sampling.top_k = 25;
        tts_sampling.penalty_repeat = 1.05f;
        tts_sampling.min_p = 0.01f;
        tts_sampling.penalty_last_n = 16;
        tts_sampler = common_sampler_init(ctx_omni->model_tts, tts_sampling);
        if (!tts_sampler) {
            LOG_ERR("TTS Simplex: failed to create sampler\n");
            return false;
        }
        owned_tts_sampler = true;
    }
    
    output_audio_tokens.clear();
    
    // 🔧 [与 Python 对齐] 统一使用 tts_token_buffer 管理，和 Python _token_buffer 一致
    // Python chunk_size=25，每凑够 25 个才 yield
    const int CHUNK_SIZE = 25;  // 与 Python TTSStreamingGenerator.chunk_size=25 对齐
    
    // 🔧 [与 Python 对齐] 不强制最小生成数量，让 TTS 自然决定何时结束
    const int min_new_tokens = 0;
    
    // 🔧 [修复 text_eos_embed 时机] 两阶段生成：
    // Phase 1: 不带 text_eos_embed，正常生成 audio tokens 直到 EOS
    // Phase 2 (仅 is_final_text_chunk): 注入 text_eos_embed + audio_bos，生成最后一批 audio tokens
    // 这样 text_eos_embed 只影响最后一批 audio tokens，而非整个 text chunk 的所有 audio
    bool need_phase2 = false;  // 是否需要第二阶段生成
    
    // ===== Phase 1: 正常生成（不带 text_eos_embed） =====
    for (int t = 0; t < max_audio_tokens; ++t) {
        // 🔧 [P0-立即打断] 检测 break_event，立即停止 TTS 生成
        if (ctx_omni->break_event.load()) {
            print_with_timestamp("TTS Simplex: break_event detected at step %d, stopping immediately\n", t);
            break;
        }
        
        // 🔧 [修复过早EOS] 如果还没达到 min_new_tokens，阻止 EOS 被采样
        bool force_no_eos = (t < min_new_tokens);
        
        // Phase 1 始终使用 is_final_text_chunk=false：EOS 不 prefill，保持 KV cache 干净
        llama_token sampled_token_abs = sample_tts_token_simplex(
            tts_sampler,
            ctx_omni,
            params,
            &n_past_tts,
            &ctx_omni->tts_all_generated_tokens,
            t,
            force_no_eos,
            false  // Phase 1: 不 prefill EOS，留给 Phase 2 处理
        );
        
        if (sampled_token_abs == 0) {
            LOG_ERR("TTS Simplex: sample_tts_token failed at step %d\n", t);
            break;
        }
        
        int relative_idx = sampled_token_abs - audio_bos_token_id;
        if (relative_idx < 0 || relative_idx >= num_audio_tokens) {
            LOG_ERR("TTS Simplex: invalid token ID %d at step %d\n", sampled_token_abs, t);
            break;
        }
        
        output_audio_tokens.push_back(relative_idx);
        ctx_omni->append_tts_token(sampled_token_abs);
        
        // 🔧 [与 Python 对齐] EOS token 检测
        bool is_eos = (relative_idx == num_audio_tokens - 1);
        if (is_eos) {
            print_with_timestamp("TTS Simplex Phase1: EOS token at step %d\n", t + 1);
            output_audio_tokens.pop_back();
            ctx_omni->discard_last_tts_token();
            // 如果是最后一个 text chunk，需要进入 Phase 2
            if (is_final_text_chunk) {
                need_phase2 = true;
                print_with_timestamp("TTS Simplex: is_final_text_chunk=true, will enter Phase 2 for text_eos_embed\n");
            }
        } else {
            // 🔧 [与 Python 对齐] 非 EOS token 加入 tts_token_buffer
            ctx_omni->tts_token_buffer.push_back(relative_idx);
        }
        
        // 🔧 [与 Python 对齐] 当 buffer >= chunk_size 时，yield 出 chunk_size 个
        while ((int)ctx_omni->tts_token_buffer.size() >= CHUNK_SIZE && ctx_omni->t2w_thread_info) {
            T2WOut *t2w_out = new T2WOut();
            t2w_out->audio_generation = audio_generation;
            t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                         ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
            t2w_out->is_final = false;
            t2w_out->round_idx = ctx_omni->simplex_round_idx;
            
            {
                std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                ctx_omni->t2w_thread_info->queue.push(t2w_out);
            }
            ctx_omni->t2w_thread_info->cv.notify_one();
            
            print_with_timestamp("TTS Simplex Phase1: yield %d tokens 到 T2W (step %d, buffer=%zu)\n", 
                                CHUNK_SIZE, t + 1, ctx_omni->tts_token_buffer.size());
            ctx_omni->tts_token_buffer.erase(ctx_omni->tts_token_buffer.begin(), 
                                              ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
        }
        
        if (t < 5 || (t + 1) % 25 == 0) {
            print_with_timestamp("TTS Simplex Phase1: token %d/%d: rel_id=%d\n", t + 1, max_audio_tokens, relative_idx);
        }
        
        // 如果是 EOS，退出 Phase 1 循环
        if (is_eos) {
            break;
        }
    }
    
    // ===== Phase 2: 注入 text_eos_embed，生成最后一批 audio tokens =====
    // 仅在 is_final_text_chunk 且 Phase 1 正常结束（EOS）时执行
    if (need_phase2 && !ctx_omni->break_event.load()) {
        print_with_timestamp("TTS Simplex Phase2: injecting text_eos_embed + audio_bos at n_past=%d\n", n_past_tts);
        
        // 注入 text_eos_embed 到 TTS KV cache
        std::vector<float> text_eos_embed(tts_n_embd, 0.0f);
        bool inject_ok = false;
        if (tts_text_embedding_lookup(ctx_omni, text_eos_token_id, text_eos_embed.data(), tts_n_embd)) {
            if (prefill_with_emb_tts(ctx_omni, params, text_eos_embed.data(), 1, 1, &n_past_tts)) {
                print_with_timestamp("TTS Simplex Phase2: text_eos_embed injected, n_past=%d\n", n_past_tts);
                
                // 再注入 audio_bos，开始新一轮 audio 生成
                std::vector<float> audio_bos_embed2(tts_n_embd, 0.0f);
                if (tts_text_embedding_lookup(ctx_omni, audio_bos_token_id, audio_bos_embed2.data(), tts_n_embd)) {
                    if (prefill_with_emb_tts(ctx_omni, params, audio_bos_embed2.data(), 1, 1, &n_past_tts)) {
                        print_with_timestamp("TTS Simplex Phase2: audio_bos injected, n_past=%d, starting final generation\n", n_past_tts);
                        inject_ok = true;
                    }
                }
            }
        }
        
        if (inject_ok) {
            // Phase 2 生成循环：text_eos_embed 已注入，生成最后的 audio tokens
            for (int t2 = 0; t2 < max_audio_tokens; ++t2) {
                if (ctx_omni->break_event.load()) {
                    print_with_timestamp("TTS Simplex Phase2: break_event at step %d\n", t2);
                    break;
                }
                
                // Phase 2 使用 is_final_text_chunk=true：EOS 会被 prefill
                llama_token sampled_token_abs = sample_tts_token_simplex(
                    tts_sampler,
                    ctx_omni,
                    params,
                    &n_past_tts,
                    &ctx_omni->tts_all_generated_tokens,
                    t2,
                    false,  // 不强制阻止 EOS
                    true    // Phase 2: is_final，EOS 会被 prefill
                );
                
                if (sampled_token_abs == 0) {
                    LOG_ERR("TTS Simplex Phase2: sample failed at step %d\n", t2);
                    break;
                }
                
                int relative_idx = sampled_token_abs - audio_bos_token_id;
                if (relative_idx < 0 || relative_idx >= num_audio_tokens) {
                    LOG_ERR("TTS Simplex Phase2: invalid token %d at step %d\n", sampled_token_abs, t2);
                    break;
                }
                
                output_audio_tokens.push_back(relative_idx);
                ctx_omni->append_tts_token(sampled_token_abs);
                
                bool is_eos = (relative_idx == num_audio_tokens - 1);
                if (is_eos) {
                    print_with_timestamp("TTS Simplex Phase2: EOS at step %d (final end)\n", t2 + 1);
                    output_audio_tokens.pop_back();
                    ctx_omni->discard_last_tts_token();
                } else {
                    ctx_omni->tts_token_buffer.push_back(relative_idx);
                }
                
                // yield audio chunks
                while ((int)ctx_omni->tts_token_buffer.size() >= CHUNK_SIZE && ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_generation = audio_generation;
                    t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                                 ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
                    t2w_out->is_final = false;
                    t2w_out->round_idx = ctx_omni->simplex_round_idx;
                    {
                        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                    print_with_timestamp("TTS Simplex Phase2: yield %d tokens 到 T2W\n", CHUNK_SIZE);
                    ctx_omni->tts_token_buffer.erase(ctx_omni->tts_token_buffer.begin(), 
                                                      ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
                }
                
                if (is_eos) {
                    break;
                }
            }
        } else {
            LOG_ERR("TTS Simplex Phase2: failed to inject text_eos_embed/audio_bos\n");
        }
    }
    
    // 🔧 [与 Python 对齐] chunk 结束时，tts_token_buffer 中可能有剩余的 tokens (< CHUNK_SIZE)
    // 这些 tokens 保留在 buffer 中，等下一个 text chunk 继续累积
    // 只有 is_final_text_chunk 时才 flush 所有剩余
    print_with_timestamp("TTS Simplex: chunk 结束，tts_token_buffer 剩余 %zu tokens (保留等下一个 chunk)\n", 
                        ctx_omni->tts_token_buffer.size());
    
    // 🔧 [与 Python 对齐] 只有最后一个 text chunk 时才 flush 剩余的 buffer
    // Python: if finished.all() and text_finished: yield all remaining; buffer = []
    if (is_final_text_chunk && !ctx_omni->tts_token_buffer.empty() && ctx_omni->t2w_thread_info) {
        T2WOut *t2w_out = new T2WOut();
        t2w_out->audio_generation = audio_generation;
        t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                     ctx_omni->tts_token_buffer.end());
        t2w_out->is_final = false;  // 注意：这里不设 is_final=true，is_final 由 tts_thread_func 在 llm_finish 时发送
        t2w_out->round_idx = ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
        
        {
            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
            ctx_omni->t2w_thread_info->queue.push(t2w_out);
        }
        ctx_omni->t2w_thread_info->cv.notify_one();
        
        print_with_timestamp("TTS Simplex: is_final_text_chunk=true, flush 剩余 %zu tokens 从 tts_token_buffer\n", 
                            ctx_omni->tts_token_buffer.size());
        ctx_omni->tts_token_buffer.clear();
    }
    
    // 🔧 [与 Python 对齐] 只有 duplex_mode 时才发送 is_chunk_end 信号
    // 单工模式下，T2W 依赖滑动窗口机制，中间 chunk 不需要 flush
    if (ctx_omni->duplex_mode && ctx_omni->t2w_thread_info) {
        T2WOut *t2w_out = new T2WOut();
        t2w_out->audio_generation = audio_generation;
        t2w_out->audio_tokens.clear();  // 空的 token 列表
        t2w_out->is_final = false;  // Not final (turn not ended)
        t2w_out->is_chunk_end = true;  // 🔧 标记 chunk 结束，T2W 需要 flush buffer
        t2w_out->round_idx = ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
        
        {
            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
            ctx_omni->t2w_thread_info->queue.push(t2w_out);
        }
        ctx_omni->t2w_thread_info->cv.notify_one();
        print_with_timestamp("TTS Simplex: 发送 is_chunk_end=true 信号\n");
    }
    
    if (owned_tts_sampler) {
        common_sampler_free(tts_sampler);
    }
    
    print_with_timestamp("TTS Simplex: generated %zu audio tokens for chunk %d\n",
                        output_audio_tokens.size(), chunk_idx);
    
    // 🔧 [诊断] 输出前几个和后几个 audio tokens，帮助定位重复问题
    if (output_audio_tokens.size() > 0) {
        std::string first_tokens = "";
        std::string last_tokens = "";
        int show_count = std::min((int)output_audio_tokens.size(), 5);
        for (int i = 0; i < show_count; i++) {
            first_tokens += std::to_string(output_audio_tokens[i]) + " ";
        }
        for (int i = std::max(0, (int)output_audio_tokens.size() - 5); i < (int)output_audio_tokens.size(); i++) {
            last_tokens += std::to_string(output_audio_tokens[i]) + " ";
        }
        print_with_timestamp("TTS Simplex: chunk %d first tokens: [%s], last tokens: [%s]\n",
                            chunk_idx, first_tokens.c_str(), last_tokens.c_str());
    }
    
    ctx_omni->tts_n_past_accumulated = n_past_tts;
    print_with_timestamp("TTS Simplex: updated tts_n_past_accumulated=%d, total_generated_tokens=%zu\n", 
                        ctx_omni->tts_n_past_accumulated, ctx_omni->tts_all_generated_tokens.size());
    
    // Save tokens to file if output_dir is specified
    if (!output_dir.empty() && !output_audio_tokens.empty()) {
        std::string tokens_file = output_dir + "/audio_tokens_chunk_" + std::to_string(chunk_idx) + ".bin";
        FILE* f = fopen(tokens_file.c_str(), "wb");
        if (f) {
            fwrite(output_audio_tokens.data(), sizeof(int32_t), output_audio_tokens.size(), f);
            fclose(f);
        }
    }
    
    return !output_audio_tokens.empty();
}

// ==============================================================================
// Local TTS Audio Token Generation
// Uses the verified TTS model to generate audio tokens from merged_embeddings
// ==============================================================================
static bool omni_enqueue_duplex_audio(omni_context * ctx_omni, std::unique_ptr<T2WOut> chunk) {
    auto & t2w = *ctx_omni->t2w_thread_info;
    const uint64_t generation = chunk->audio_generation;
    if (!ctx_omni->t2w_thread_running || !omni_audio_current(ctx_omni, generation)) {
        return false;
    }
    if (t2w.stage) {
        const bool final = chunk->is_final;
        return omni_push_speech(*t2w.stage, {generation, final, std::move(chunk)});
    }
    {
        std::lock_guard<std::mutex> lock(t2w.mtx);
        if (!ctx_omni->t2w_thread_running || !omni_audio_current(ctx_omni, generation)) {
            return false;
        }
        t2w.queue.push(chunk.get());
        chunk.release();
    }
    t2w.cv.notify_one();
    return true;
}

static bool generate_audio_tokens_local(
    struct omni_context * ctx_omni,
    common_params * params,
    const std::vector<float>& merged_embeddings,
    int n_tokens,
    int tts_n_embd,
    int chunk_idx,
    std::vector<int32_t>& output_audio_tokens,
    bool is_end_of_turn,
    const std::string & output_dir,
    uint64_t perf_turn_id,
    uint64_t audio_generation,
    const OmniSpeechTiming & timing
) {
    auto * llm_queue = ctx_omni->tts_thread_info->stage.get();
    auto * audio_queue = ctx_omni->t2w_thread_info ? ctx_omni->t2w_thread_info->stage.get() : nullptr;
    auto conditioning = LLMSpeechQueue::measure_work(llm_queue, LLMSpeechQueue::Stage::consumer);
    auto conditioning_audio = T2WSpeechQueue::measure_work(audio_queue, T2WSpeechQueue::Stage::producer);
#ifdef __ANDROID__
    struct TtsPerf {
        omni_context * ctx;
        uint64_t turn_id;
        int64_t start_us;
        bool recorded = false;

        void record(bool ok, size_t generated_tokens = 0) {
            if (turn_id && !recorded) {
                const double ms = (ggml_time_us() - start_us) / 1000.0;
                ctx->duplex_perf.record(turn_id, [&](OmniDuplexPerf::Turn & turn) {
                    turn.tts_ms += ms;
                    // One codec token spans two 480-sample mel frames at 24 kHz.
                    turn.tts_audio_ms += 40.0 * generated_tokens;
                    turn.audio_error |= !ok;
                });
                recorded = true;
            }
        }

        ~TtsPerf() { record(false); }
    } perf{ctx_omni, perf_turn_id, perf_turn_id ? ggml_time_us() : 0};
#endif
    print_with_timestamp("TTS Local: generating audio tokens for chunk %d (n_tokens=%d, tts_n_embd=%d, emb_size=%zu)\n", 
                         chunk_idx, n_tokens, tts_n_embd, merged_embeddings.size());
    
    // 🔧 [安全检查] 验证输入参数
    // 🔧 [修复尾音问题] 当 is_end_of_turn=true 时，允许 n_tokens=0
    // 因为我们会添加 text_eos_embed 和 audio_bos，让 TTS 生成最后的 audio tokens
    if (n_tokens < 0) {
        LOG_ERR("TTS Local: invalid n_tokens=%d\n", n_tokens);
        return false;
    }
    if (n_tokens == 0 && !is_end_of_turn) {
        LOG_ERR("TTS Local: n_tokens=0 but is_end_of_turn=false, nothing to generate\n");
        return false;
    }
    if (n_tokens > 10000) {
        LOG_ERR("TTS Local: n_tokens=%d seems too large, likely data corruption\n", n_tokens);
        return false;
    }
    if (tts_n_embd <= 0 || tts_n_embd > 10000) {
        LOG_ERR("TTS Local: invalid tts_n_embd=%d\n", tts_n_embd);
        return false;
    }
    
    // 🔧 [DEBUG] 记录特殊情况
    if (n_tokens == 0 && is_end_of_turn) {
        print_with_timestamp("TTS Local: n_tokens=0 but is_end_of_turn=true, will add text_eos_embed and generate final tokens\n");
    }
    
    // TTS model constants
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = ctx_omni->head_code_num_audio_tokens > 0 ? ctx_omni->head_code_num_audio_tokens : 6562;
    // 🔧 [单双工适配] max_audio_tokens:
    // - 双工模式: 非末块 25 (对齐官方 modeling_minicpmo.py: for t in range(26) 返回 new_tokens[:, 0:t]，
    //   即最多 25 个有效 audio token，不把多余的第 26 个 token 写进 KV 或发给 Token2Wav)；
    //   末块 (is_end_of_turn=true) 最多 26 步直到 EOS。
    // - 单工模式: 500 (允许更长的生成，靠 EOS 结束)
    const int max_audio_tokens_per_chunk = ctx_omni->duplex_mode ? (is_end_of_turn ? 26 : 25) : 500;
    print_with_timestamp("TTS Local: mode=%s, max_audio_tokens=%d\n", 
                         ctx_omni->duplex_mode ? "duplex" : "simplex", max_audio_tokens_per_chunk);
    
    // Verify TTS model is loaded
    if (!ctx_omni->ctx_tts_llama || !ctx_omni->model_tts) {
        LOG_ERR("TTS Local: TTS model not loaded\n");
        return false;
    }
    
    // Verify TTS weights are loaded
    if (!ctx_omni->has_tts_head_code() || !ctx_omni->emb_code_weight) {
        LOG_ERR("TTS Local: TTS weights not loaded (head_code or emb_code)\n");
        return false;
    }
    
    // Verify merged_embeddings size
    if (merged_embeddings.size() != (size_t)(n_tokens * tts_n_embd)) {
        LOG_ERR("TTS Local: merged_embeddings size mismatch: %zu != %d * %d\n",
                merged_embeddings.size(), n_tokens, tts_n_embd);
        return false;
    }

    if (!ctx_omni->tts_thread_running || !omni_audio_current(ctx_omni, audio_generation)) {
        return false;
    }

    struct TtsAbortState {
        omni_context * ctx = nullptr;
        uint64_t generation = 0;
    };
    struct TtsAbortGuard {
        llama_context * lctx = nullptr;
        TtsAbortState state;
        TtsAbortGuard(omni_context * ctx, uint64_t gen)
            : lctx(ctx ? ctx->ctx_tts_llama : nullptr), state{ctx, gen} {
            if (lctx) {
                llama_set_abort_callback(lctx, [](void * data) -> bool {
                    const auto * s = static_cast<const TtsAbortState *>(data);
                    return !s || !s->ctx ||
                           !s->ctx->tts_thread_running.load(std::memory_order_relaxed) ||
                           s->ctx->session_stop_event.load(std::memory_order_relaxed) ||
                           s->ctx->audio_generation.load(std::memory_order_relaxed) != s->generation;
                }, &state);
            }
        }
        ~TtsAbortGuard() {
            if (lctx) {
                llama_set_abort_callback(lctx, nullptr, nullptr);
            }
        }
        TtsAbortGuard(const TtsAbortGuard &) = delete;
        TtsAbortGuard & operator=(const TtsAbortGuard &) = delete;
    } tts_abort_guard(ctx_omni, audio_generation);
    
    // 🔧 [修复] 在 prefill 之前动态添加 text_eos_embed（如果是轮次结束）和 audio_bos embedding
    // Python TTSStreamingGenerator.generate_with_buffer 逻辑：
    //   if text_finished: condition = torch.cat([condition, self.text_eos_embed], dim=1)
    //   condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
    std::vector<float> condition_with_bos = merged_embeddings;  // 复制一份
    int extra_tokens = 0;
    
    // 🔧 [与 Python 对齐] 如果是轮次结束，先添加 text_eos_embed
    // Python: if text_finished: condition = torch.cat([condition, self.text_eos_embed], dim=1)
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;  // TTS 的 text_eos_token_id
    if (is_end_of_turn) {
        std::vector<float> text_eos_embed(tts_n_embd, 0.0f);
        if (tts_text_embedding_lookup(ctx_omni, text_eos_token_id, text_eos_embed.data(), tts_n_embd)) {
            condition_with_bos.insert(condition_with_bos.end(), 
                                      text_eos_embed.begin(), text_eos_embed.end());
            extra_tokens++;
            print_with_timestamp("TTS Local: is_end_of_turn=true, 添加 text_eos_embed (chunk_idx=%d, new_size=%zu)\n", 
                                chunk_idx, condition_with_bos.size() / tts_n_embd);
        } else {
            LOG_WRN("TTS Local: failed to get text_eos embedding\n");
        }
    }
    
    // 🔧 [与 Python 对齐] 然后添加 audio_bos（总是添加）
    // Python: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
    std::vector<float> audio_bos_embed(tts_n_embd, 0.0f);
    if (tts_text_embedding_lookup(ctx_omni, audio_bos_token_id, audio_bos_embed.data(), tts_n_embd)) {
        condition_with_bos.insert(condition_with_bos.end(), 
                                  audio_bos_embed.begin(), audio_bos_embed.end());
        extra_tokens++;
        print_with_timestamp("TTS Local: 在 prefill 前添加 audio_bos (chunk_idx=%d, new_size=%zu)\n", 
                            chunk_idx, condition_with_bos.size() / tts_n_embd);
    } else {
        LOG_ERR("TTS Local: failed to get audio_bos embedding\n");
    }
    int n_tokens_with_bos = n_tokens + extra_tokens;  // 包含 text_eos_embed（如果有）和 audio_bos
    
    int n_past_tts = 0;
    if (chunk_idx == 0) {
        ctx_omni->tts_n_past_accumulated = 0;  // 重置累计 n_past
        ctx_omni->clear_tts_history();
        if (!ctx_omni->duplex_mode) {
            ctx_omni->tts_token_buffer.clear();  // 🔧 [与 Python 对齐] 新轮对话清空 buffer（仅单工模式）
        }
        print_with_timestamp("TTS Local: first chunk - cleared tts_all_generated_tokens and tts_token_buffer\n");
    } else {
        // 后续 chunk：保持 KV cache，继续使用累计的 n_past
        n_past_tts = ctx_omni->tts_n_past_accumulated;
        print_with_timestamp("TTS Local: chunk %d - keeping KV cache, n_past_tts=%d\n", chunk_idx, n_past_tts);
    }
    const int max_audio_tokens = tts_reserve_chunk(ctx_omni, n_tokens_with_bos, max_audio_tokens_per_chunk, n_past_tts);
    if (max_audio_tokens == 0) {
        return false;
    }
    if (chunk_idx == 0) {
        // Start the first chunk of a turn from fresh KV. Do NOT clear KV on
        // chunk_idx > 0 when chunk 0 emitted 0 audio tokens (early EOS), or
        // chunk 0's text conditioning ("屏幕") is erased before chunk 1 speaks it.
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
        if (!mem || !llama_memory_seq_rm(mem, 0, 0, -1)) {
            LOG_ERR("TTS Local: failed to clear KV for first chunk\n");
            return false;
        }
        n_past_tts = 0;
    }
    // 使用包含 audio_bos 的 condition 进行 prefill
    if (!ctx_omni->tts_thread_running || !omni_audio_current(ctx_omni, audio_generation)) {
        return false;
    }
    if (!prefill_with_emb_tts(ctx_omni, params, 
                              condition_with_bos.data(),
                              n_tokens_with_bos, params->n_batch, &n_past_tts)) {
        if (omni_audio_current(ctx_omni, audio_generation) && ctx_omni->tts_thread_running) {
            LOG_ERR("TTS Local: prefill_with_emb_tts failed\n");
        }
        return false;
    }
    print_with_timestamp("TTS Local: prefill completed, n_past_tts=%d\n", n_past_tts);
    
    // 2. Reuse persistent TTS sampler (owned by ctx_omni) to avoid per-chunk init/free.
    struct common_sampler * tts_sampler = ctx_omni->ctx_tts_sampler;
    bool owned_tts_sampler = false;
    if (!tts_sampler) {
        common_params_sampling tts_sampling = params->sampling;
        tts_sampling.temp = ctx_omni->tts_temperature;
        tts_sampling.top_p = 0.85f;
        tts_sampling.top_k = 25;
        tts_sampling.penalty_repeat = 1.05f;
        tts_sampling.min_p = 0.01f;
        tts_sampling.penalty_last_n = 16;
        tts_sampler = common_sampler_init(ctx_omni->model_tts, tts_sampling);
        if (!tts_sampler) {
            LOG_ERR("TTS Local: failed to create sampler\n");
            return false;
        }
        owned_tts_sampler = true;
    }
    
    // 3. Generate audio tokens with streaming to T2W queue
    output_audio_tokens.clear();
    // Token history spans chunks and is reset at turn boundaries.
    
    // 🔧 [差异3修复] 当前 chunk 的 tokens，用于 repetition penalty
    // Python generate_chunk: input_ids_sliced = new_tokens[:, 0:t]  # 只用当前 chunk 内的 tokens
    std::vector<llama_token> chunk_generated_tokens;
    
    // 🔧 [单双工适配] min_new_tokens 逻辑
    // - 双工模式: 与官方 MiniCPM-o 5.5 utils.py generate_tts_chunk 对齐:
    //   min_new_tokens = 0 if end_of_turn or host.tts_text_start_pos == 0 else max_new_token
    //   首块 (chunk_idx == 0) 允许自然提前 EOS，避免首词只有 1-2 token 时被强行拉长/重复。
    // - 单工模式: 设置最小 100 个 tokens，防止 TTS 过早生成 EOS
    const int min_new_tokens = ctx_omni->duplex_mode ?
        ((is_end_of_turn || chunk_idx == 0) ? 0 : max_audio_tokens_per_chunk) :
        100;  // 🔧 单工模式：至少生成 100 个 tokens 防止过早 EOS
    
    const int first_window = ctx_omni->t2w_first_window;
    const bool cpp_duplex = ctx_omni->duplex_mode && !ctx_omni->use_python_token2wav;
    std::vector<int32_t> stream_buffer;
    bool generation_ok = true;

    conditioning.finish();
    conditioning_audio.finish();

    for (int t = 0; t < max_audio_tokens; ++t) {
        if (!ctx_omni->tts_thread_running || ctx_omni->session_stop_event.load() ||
            audio_generation != ctx_omni->audio_generation.load()) {
            generation_ok = false;
            break;
        }
        // 🔧 [差异1修复] 计算 force_no_eos
        // Python generate_chunk: if force_no_stop or t < min_new_tokens: logits[:, eos_token] = -torch.inf
        // 如果还没达到 min_new_tokens，阻止 EOS 被采样（在采样前设置 EOS logit 为 -inf）
        bool force_no_eos = (t < min_new_tokens);
        
        // Sample next token
        // 🔧 [差异2&3修复] 传入：
        // - all_generated_tokens: 用于判断是否是整个生成过程的第一个 token
        // - chunk_generated_tokens: 用于 repetition penalty（只用当前 chunk 的 tokens）
        // - t: token_index_in_chunk，用于判断是否跳过 sampling processors
        // - force_no_eos: 是否阻止 EOS（用于 min_new_tokens 逻辑）
        // - is_end_of_turn: 是否是 final chunk（EOS 是否应加入 KV cache）
        auto tts_work = LLMSpeechQueue::measure_work(llm_queue, LLMSpeechQueue::Stage::consumer);
        auto audio_work = T2WSpeechQueue::measure_work(audio_queue, T2WSpeechQueue::Stage::producer);
        llama_token sampled_token_abs = sample_tts_token(
            tts_sampler,
            ctx_omni,
            params,
            &n_past_tts,
            &ctx_omni->tts_all_generated_tokens,  // 用于判断 is_first_token_overall
            &chunk_generated_tokens,               // 🔧 [差异3修复] 用于 repetition penalty
            t,                                     // token_index_in_chunk
            force_no_eos,                          // 🔧 [差异1修复] 阻止 EOS
            is_end_of_turn                         // 🔧 [与 Python 对齐] EOS 是否加入 KV cache
        );
        
        if (!ctx_omni->tts_thread_running || !omni_audio_current(ctx_omni, audio_generation)) {
            generation_ok = false;
            break;
        }
        if (sampled_token_abs == 0) {
            LOG_ERR("TTS Local: sample_tts_token failed at step %d\n", t);
            generation_ok = false;
            break;
        }
        
        // Convert to relative index and check EOS
        int relative_idx = sampled_token_abs - audio_bos_token_id;
        if (relative_idx < 0 || relative_idx >= num_audio_tokens) {
            LOG_ERR("TTS Local: invalid token ID %d (relative_idx: %d) at step %d\n",
                    sampled_token_abs, relative_idx, t);
            generation_ok = false;
            break;
        }
        
        // Store token (as absolute ID for internal use, will convert to relative for output)
        output_audio_tokens.push_back(relative_idx);  // Store relative ID for token2wav
        stream_buffer.push_back(relative_idx);  // Also add to stream buffer
        ctx_omni->append_tts_token(sampled_token_abs);
        // 🔧 [差异3修复] 添加到当前 chunk 的列表
        chunk_generated_tokens.push_back(sampled_token_abs);
        
        // 🔧 [与 Python 对齐] EOS token 检测 - 必须在流式推送之前
        // Python: if next_id.eq(self.eos_token).any(): finished[:] = True; else: 添加到 buffer
        // 如果是 EOS，立即从 buffer 中移除，防止被推送到 T2W
        bool is_eos = (relative_idx == num_audio_tokens - 1);
        if (is_eos) {
            output_audio_tokens.pop_back();
            stream_buffer.pop_back();
            chunk_generated_tokens.pop_back();
            ctx_omni->discard_last_tts_token();
            // 不 break，继续执行后续逻辑（包括可能的流式推送剩余 tokens）
        }
        
        tts_work.finish();
        audio_work.finish();

        // Let the final T2W window drain the turn's tail in one flush.
        const bool ready = cpp_duplex
            ? omni::flow::duplex_t2w_enqueue_mid_chunk(
                ctx_omni->tts_all_generated_tokens.size(), first_window, is_eos || t + 1 == max_audio_tokens)
            : stream_buffer.size() >= omni::flow::Token2Mel::kChunkMain;
        if (ready && !stream_buffer.empty() && ctx_omni->t2w_thread_info && !is_end_of_turn) {
            auto t2w_out = std::make_unique<T2WOut>();
            t2w_out->perf_turn_id = perf_turn_id;
            t2w_out->audio_generation = audio_generation;
            t2w_out->timing = timing;
            t2w_out->audio_tokens = std::move(stream_buffer);
            t2w_out->is_final = false;
            t2w_out->is_chunk_end = false;  // 🔧 中间推送，不是 chunk 结束
            t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
            
            if (!omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out))) {
                generation_ok = false;
                break;
            }
            stream_buffer.clear();
        }
        
        // 如果是 EOS，在完成上述处理后退出循环
        if (is_eos) {
            break;
        }
    }
#ifdef __ANDROID__
    // Publish TTS timing before the final message can be consumed by T2W.
    perf.record(generation_ok, output_audio_tokens.size());
#endif
    if (ctx_omni->t2w_thread_info && generation_ok) {
        auto t2w_out = std::make_unique<T2WOut>();
        t2w_out->perf_turn_id = perf_turn_id;
        t2w_out->audio_generation = audio_generation;
        t2w_out->timing = timing;
        t2w_out->audio_tokens = std::move(stream_buffer);
        // 🔧 [与 Python 对齐] is_end_of_turn 时传 is_final=true，让 T2W 立即 flush 所有 buffer
        // Python: token2wav.stream(..., last_chunk=is_last_chunk) 其中 is_last_chunk = end_of_turn
        t2w_out->is_final = is_end_of_turn;
        t2w_out->is_chunk_end = !is_end_of_turn;  // 非 turn 结束时才用 is_chunk_end
        t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
        
        generation_ok = omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
    }
    
    // Cleanup fallback sampler if allocated locally
    if (owned_tts_sampler) {
        common_sampler_free(tts_sampler);
    }
    
    const bool still_current = omni_audio_current(ctx_omni, audio_generation);
    if (!still_current) {
        return false;
    }

    // 🔧 更新累计 n_past，用于下一个 chunk 的 KV cache 位置
    // Python: self.text_start_pos += condition_length + len(chunk_generated_tokens)
    ctx_omni->tts_n_past_accumulated = n_past_tts;
    
    // Save tokens to file if output_dir is specified
    if (!output_dir.empty() && !output_audio_tokens.empty()) {
        std::string tokens_file = output_dir + "/audio_tokens_chunk_" + std::to_string(chunk_idx) + ".bin";
        FILE* f = fopen(tokens_file.c_str(), "wb");
        if (f) {
            fwrite(output_audio_tokens.data(), sizeof(int32_t), output_audio_tokens.size(), f);
            fclose(f);
        }
    }
    
    return generation_ok || (!audio_queue && !output_audio_tokens.empty());
}

// Helper function to play WAV file (not available on iOS/Android)
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
static void play_wav_file(const std::string& wav_file_path) {
#ifndef _WIN32
    // Play audio asynchronously using fork() to avoid blocking TTS thread
    pid_t pid = fork();
    if (pid == 0) {
        #ifdef __APPLE__
            execl("/usr/bin/afplay", "afplay", wav_file_path.c_str(), (char*)NULL);
        #else
            execl("/usr/bin/aplay", "aplay", wav_file_path.c_str(), (char*)NULL);
        #endif
        _exit(1);
    } else if (pid > 0) {
        // Parent process: continue without waiting
    } else {
        std::string play_cmd;
        #ifdef __APPLE__
            play_cmd = "afplay \"" + wav_file_path + "\" &";
        #else
            play_cmd = "aplay \"" + wav_file_path + "\" &";
        #endif
        LOG_WRN("TTS: fork() failed, using system() fallback for audio playback\n");
        system(play_cmd.c_str());
    }
#endif
    // Windows: no-op (audio playback handled by frontend)
}
#endif // !TARGET_OS_IPHONE && !defined(__ANDROID__)


// Helper function to move old output directory to old_output/<id>/ (not available on iOS/Android)
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
static void move_old_output_to_archive() {
    const std::string base_output_dir = "./tools/omni/output";
    const std::string old_output_base_dir = "./old_output";
    
    // Helper function to check if directory exists and has content
    auto dir_has_content = [](const std::string& dir_path) -> bool {
        struct stat info;
        if (stat(dir_path.c_str(), &info) != 0) {
            return false;  // Directory doesn't exist
        }
        if (!(info.st_mode & S_IFDIR)) {
            return false;  // Not a directory
        }
        
        // Check if directory has any files/subdirectories
#ifdef _WIN32
        std::string cmd = "dir /b \"" + dir_path + "\" 2>NUL | findstr /r \".\" >NUL 2>&1";
#else
        std::string cmd = "test -n \"$(ls -A " + dir_path + " 2>/dev/null)\"";
#endif
        int ret = system(cmd.c_str());
        return (ret == 0);  // Returns 0 if directory has content
    };
    
    // Helper function to create directory
    auto create_dir = [](const std::string& dir_path) -> bool {
        struct stat info;
        if (stat(dir_path.c_str(), &info) != 0) {
            // Directory doesn't exist, try to create it
            if (!cross_platform_mkdir_p(dir_path)) {
                LOG_ERR("Failed to create output directory: %s\n", dir_path.c_str());
                return false;
            }
            return true;
        } else if (!(info.st_mode & S_IFDIR)) {
            LOG_ERR("Output path exists but is not a directory: %s\n", dir_path.c_str());
            return false;
        }
        return true;
    };
    
    // Helper function to find next available ID in old_output directory
    auto get_next_output_id = [](const std::string& old_output_base) -> int {
        // Ensure old_output base directory exists
        cross_platform_mkdir_p(old_output_base);
        
        // Find maximum ID in old_output directory
        int max_id = -1;
#ifdef _WIN32
        std::string find_cmd = "dir /b \"" + old_output_base + "\" 2>NUL";
#else
        std::string find_cmd = "ls -1 " + old_output_base + " 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1";
#endif
        FILE* pipe = popen(find_cmd.c_str(), "r");
        if (pipe) {
            char buffer[128];
#ifdef _WIN32
            // On Windows, read all entries and find the max numeric ID
            while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
                std::string result(buffer);
                while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
                    result.pop_back();
                }
                if (!result.empty()) {
                    try {
                        int id = std::stoi(result);
                        if (id > max_id) max_id = id;
                    } catch (...) {}
                }
            }
#else
            if (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
                std::string result(buffer);
                // Remove trailing newline
                while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
                    result.pop_back();
                }
                if (!result.empty()) {
                    try {
                        max_id = std::stoi(result);
                    } catch (...) {
                        max_id = -1;
                    }
                }
            }
#endif
            pclose(pipe);
        }
        
        return max_id + 1;  // Next ID is max_id + 1 (or 0 if no existing IDs)
    };
    
    // Check if output directory has content
    bool output_has_content = false;
    
    // Check if base output directory exists and has content
    if (dir_has_content(base_output_dir)) {
        output_has_content = true;
    } else {
        // Check subdirectories
        if (dir_has_content(base_output_dir + "/llm_debug") || 
            dir_has_content(base_output_dir + "/tts_txt") ||
            dir_has_content(base_output_dir + "/tts_wav")) {
            output_has_content = true;
        }
    }
    
    if (output_has_content) {
        int next_id = get_next_output_id(old_output_base_dir);
        std::string old_output_dir = old_output_base_dir + "/" + std::to_string(next_id);
        
        // Create old_output/<id> directory
        if (!create_dir(old_output_dir)) {
            LOG_ERR("Failed to create old_output directory: %s\n", old_output_dir.c_str());
        } else {
            // Move entire output directory contents to old_output/<id>/
            // Use find + xargs for more reliable moving
#ifdef _WIN32
            std::string move_cmd = "robocopy \"" + base_output_dir + "\" \"" + old_output_dir + "\" /E /MOVE >NUL 2>&1";
            system(move_cmd.c_str());
            // robocopy returns non-zero on success (exit codes < 8 are success)
            // Re-create the base output dir since robocopy /MOVE removes it
            cross_platform_mkdir_p(base_output_dir);
#else
            std::string move_cmd = "find " + base_output_dir + " -mindepth 1 -maxdepth 1 -exec mv {} " + old_output_dir + "/ \\; 2>/dev/null";
            int ret = system(move_cmd.c_str());
            if (ret == 0) {
            } else {
                // Fallback: try simple mv command
                std::string fallback_cmd = "sh -c 'cd " + base_output_dir + " && mv * " + old_output_dir + "/ 2>/dev/null || true'";
                ret = system(fallback_cmd.c_str());
                if (ret == 0) {
                } else {
                    LOG_WRN("Failed to move old output directory (may be empty or already moved)\n");
                }
            }
#endif
        }
    } else {
    }
}
#endif // !TARGET_OS_IPHONE && !defined(__ANDROID__)

// ==============================================================================
// TTS Thread Function - Duplex Mode
// 双工模式专用的 TTS 线程函数
// 与单工版本的主要差异：
// 1. 不需要 simplex_round_idx 管理和 round_XXX 输出目录
// 2. TTS KV cache 跨 chunk 保持（由 is_end_of_turn 控制是否重置）
// 3. 使用 generate_audio_tokens_local（双工版本，max_audio_tokens=26）
// ==============================================================================
static bool omni_duplex_debug_dumps_enabled() {
    const char * value = std::getenv("OMNI_DUPLEX_DEBUG_DUMPS");
    return value && std::strcmp(value, "1") == 0;
}

void tts_thread_func_duplex(struct omni_context * ctx_omni, common_params *params) {
    llama_set_current_thread_name("omni-tts");
    if (ctx_omni && ctx_omni->apply_cpumask_to_speech) {
        omni_apply_ctx_cpu_affinity(ctx_omni);
    }
    // TTS model state
    int tts_n_past = 0;
    std::vector<llama_token> audio_tokens;
    std::vector<llama_token> all_audio_tokens;
    bool tts_finish = false;
    bool llm_finish = false;
    int chunk_idx = 0;
    std::string incomplete_bytes;
    
    // 双工模式：固定输出目录（不使用 round_XXX 子目录）
    // 🔧 [多实例支持] 使用可配置的 base_output_dir
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    const bool dump_debug = omni_duplex_debug_dumps_enabled();
    const std::string llm_debug_output_dir = base_output_dir + "/llm_debug";
    const std::string tts_wav_output_dir = base_output_dir + "/tts_wav";
    
    // Helper function to create directory
    auto create_dir = [](const std::string& dir_path) {
        if (!cross_platform_mkdir_p(dir_path)) {
            LOG_ERR("Failed to create output directory: %s\n", dir_path.c_str());
            return false;
        }
        return true;
    };
    
    // 创建输出目录
    const std::string token_dump_dir = dump_debug ? tts_wav_output_dir : std::string{};
    if (dump_debug) {
        create_dir(llm_debug_output_dir);
    }
    create_dir(tts_wav_output_dir);
    
    // TTS model constants
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int audio_eos_token_id = audio_bos_token_id + 6561;
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;
    const int num_audio_tokens = ctx_omni->head_code_num_audio_tokens > 0 ? ctx_omni->head_code_num_audio_tokens : 6562;
    
    // 🔧 [诊断] 用于追踪所有 decode 调用
    int decode_call_idx = 0;
    
    // 🔧 [修复重复生成问题] 标志位：当前 turn 是否已经执行过 turn_eos flush
    bool turn_eos_flushed = false;

    auto & tts = *ctx_omni->tts_thread_info;
    auto * stage = tts.stage.get();
    std::optional<uint64_t> buffered_generation;
    if (!stage) {
        buffered_generation = ctx_omni->audio_generation.load();
    }
    const auto reset_speech = [&] {
        omni_reset_tts_state(ctx_omni);
        turn_eos_flushed = false;
        llm_finish = false;
        tts_finish = false;
        chunk_idx = 0;
        tts_n_past = 0;
        audio_tokens.clear();
        all_audio_tokens.clear();
        incomplete_bytes.clear();
    };

    print_with_timestamp("TTS thread (duplex mode) started\n");
    while (ctx_omni->tts_thread_running) {
        if (!stage && ctx_omni->tts_barge_reset.exchange(false, std::memory_order_acq_rel)) {
            reset_speech();
            buffered_generation = ctx_omni->audio_generation.load();
            continue;
        }

        std::string llm_text = "";
        std::vector<llama_token> current_chunk_token_ids;
        std::vector<float> current_chunk_hidden_states;
        int current_chunk_n_embd = 0;
        
        // 🔧 [修复双工缺字问题] 从 LLMOut 获取 is_end_of_turn 状态
        bool accumulated_is_end_of_turn = false;
        uint64_t perf_turn_id = 0;
        uint64_t audio_generation = 0;
        OmniSpeechTiming timing;

        // Native dequeue moves a single envelope out before touching its payload.
        {
            std::unique_ptr<LLMOut> native;
            std::unique_lock<std::mutex> lock(tts.mtx, std::defer_lock);
            auto & queue = tts.queue;
            if (stage) {
                auto item = stage->pop();
                if (!item || !ctx_omni->tts_thread_running || ctx_omni->session_stop_event.load()) {
                    if (item && item->payload && item->payload->speech_ack) {
                        omni_complete_speech_marker(ctx_omni, item->payload->speech_ack, item->generation, false);
                    }
                    break;
                }
                audio_generation = item->generation;
                if (!omni_audio_current(ctx_omni, audio_generation)) {
                    if (item->payload && item->payload->speech_ack) {
                        omni_complete_speech_marker(ctx_omni, item->payload->speech_ack, audio_generation, false);
                    }
                    const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                    if (!ctx_omni->session_stop_event.load(std::memory_order_acquire) &&
                        buffered_generation != live_gen) {
                        reset_speech();
                        buffered_generation = live_gen;
                    }
                    continue;
                }
                native = std::move(item->payload);
                accumulated_is_end_of_turn = item->is_final && !native->speech_ack;
            } else {
                lock.lock();
                tts.cv.wait(lock, [&] {
                    return !queue.empty() || !ctx_omni->tts_thread_running ||
                           ctx_omni->tts_barge_reset.load() || ctx_omni->session_stop_event.load();
                });
                if (!ctx_omni->tts_thread_running || ctx_omni->session_stop_event.load()) {
                    break;
                }
                if (ctx_omni->tts_barge_reset.load()) {
                    continue;
                }
                audio_generation = ctx_omni->audio_generation.load();
                if (buffered_generation != audio_generation) {
                    lock.unlock();
                    reset_speech();
                    buffered_generation = audio_generation;
                    continue;
                }
            }

            if (native ? bool(native->speech_ack) : (!queue.empty() && queue.front()->speech_ack)) {
                auto marker = std::move(native);
                if (!marker) {
                    marker.reset(queue.front());
                    queue.pop();
                    lock.unlock();
                    tts.cv.notify_all();
                }
                omni_process_speech_marker(ctx_omni, *marker, [&] {
                    reset_speech();
                    buffered_generation = marker->audio_generation;
                });
                continue;
            }

            if (native) {
                if (buffered_generation != audio_generation) {
                    reset_speech();
                    buffered_generation = audio_generation;
                }
                timing = native->timing;
                perf_turn_id = native->perf_turn_id;
                llm_finish |= native->llm_finish;
                llm_text = std::move(native->text);
                current_chunk_token_ids = std::move(native->token_ids);
                current_chunk_hidden_states = std::move(native->hidden_states);
                current_chunk_n_embd = native->n_embd;
            } else {
                while (!queue.empty() && !queue.front()->speech_ack) {
                    LLMOut * next = queue.front();
                    if (next->audio_generation == audio_generation &&
                        perf_turn_id && next->perf_turn_id != perf_turn_id) {
                        break;
                    }
                    std::unique_ptr<LLMOut> item(next);
                    queue.pop();
                    if (item->audio_generation != audio_generation) {
                        continue;
                    }
                    perf_turn_id = item->perf_turn_id;
                    llm_finish |= item->llm_finish;
                    llm_text += item->text;
                    if (!item->token_ids.empty() && !item->hidden_states.empty()) {
                        current_chunk_token_ids.insert(current_chunk_token_ids.end(),
                                                       item->token_ids.begin(), item->token_ids.end());
                        current_chunk_hidden_states.insert(current_chunk_hidden_states.end(),
                                                           item->hidden_states.begin(), item->hidden_states.end());
                        current_chunk_n_embd = item->n_embd;
                    }
                    if (item->is_end_of_turn) {
                        accumulated_is_end_of_turn = true;
                        break;
                    }
                }
                lock.unlock();
                tts.cv.notify_all();
            }

            if (!omni_audio_current(ctx_omni, audio_generation)) {
                continue;
            }
            // Only reset turn_eos_flushed when real speech tokens arrive (in the has_llm_data
            // branch below); resetting on perf_turn_id alone allows a trailing empty LISTEN tick
            // after TURN_EOS to re-enter the empty flush path on a cleared TTS KV cache.

            // 双工模式：如果有新数据，继续处理
            // 🔧 [关键诊断] 每次取出 LLMOut 后都打印状态
            // 🔧 [修复双工缺字问题] 使用 accumulated_is_end_of_turn 而非全局状态
            print_with_timestamp("TTS Duplex: after queue - speek_done=%d, llm_finish=%d, token_ids.size=%zu, is_end_of_turn=%d, llm_text.len=%zu\n",
                                ctx_omni->speek_done ? 1 : 0,
                                llm_finish ? 1 : 0,
                                current_chunk_token_ids.size(),
                                accumulated_is_end_of_turn ? 1 : 0,
                                llm_text.size());
            
            if (ctx_omni->speek_done && !current_chunk_token_ids.empty()) {
                if (ctx_omni->duplex_mode && turn_eos_flushed && chunk_idx > 0) {
                    // Previous turn already flushed; ensure clean TTS state for the new turn.
                    chunk_idx = 0;
                    tts_n_past = 0;
                    audio_tokens.clear();
                    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                    if (mem) {
                        llama_memory_seq_rm(mem, 0, 0, -1);
                    }
                    ctx_omni->tts_n_past_accumulated = 0;
                    ctx_omni->clear_tts_history();
                    ctx_omni->tts_condition_saved = false;
                }
                ctx_omni->set_speech_done(false);
            } else if (ctx_omni->speek_done && llm_finish) {
                if (ctx_omni->duplex_mode && accumulated_is_end_of_turn) {
                    ctx_omni->set_speech_done(false);
                    print_with_timestamp("TTS Duplex: is_end_of_turn=true, will call TTS to flush buffer\n");
                } else {
                    // LISTEN/CHUNK_EOS 且没有实际文本
                    decode_call_idx++;
                    llm_finish = false;
                    llm_text.clear();
                    
                    if (ctx_omni->t2w_thread_info) {
                        auto t2w_out = std::make_unique<T2WOut>();
                        t2w_out->perf_turn_id = perf_turn_id;
                        t2w_out->audio_generation = audio_generation;
                        t2w_out->timing = timing;
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = false;
                        t2w_out->is_chunk_end = true;
                        t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                        omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
                    }
                    continue;
                }
            }
        }
            
        std::string& response = llm_text;
        // 处理不完整的 UTF-8 字节
        if (!incomplete_bytes.empty()) {
            response = incomplete_bytes + response;
            incomplete_bytes.clear();
        }
        size_t incomplete_len = findIncompleteUtf8(response);
        if (incomplete_len > 0 && incomplete_len <= response.size()) {
            incomplete_bytes = response.substr(response.size() - incomplete_len, incomplete_len);
            response = response.substr(0, response.size() - incomplete_len);
        }

        // TTS conditioning consumes the chunk's token ids and hidden states, not the text.
        // A chunk whose text is only the start of a multi-byte character still carries speech.
        const bool has_llm_tokens = (!current_chunk_token_ids.empty() && !current_chunk_hidden_states.empty() && current_chunk_n_embd > 0);

        // Skip empty responses
        if (response.empty() && !has_llm_tokens && !llm_finish && !accumulated_is_end_of_turn) {
            if (ctx_omni->speek_done) {
                llm_finish = false;
                if (ctx_omni->duplex_mode && !accumulated_is_end_of_turn) {
                    // 保持状态
                } else {
                    // 轮次结束，重置 TTS 状态
                    chunk_idx = 0;
                    tts_n_past = 0;
                    audio_tokens.clear();
                    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                    if (mem) {
                        llama_memory_seq_rm(mem, 0, 0, -1);
                    }
                    ctx_omni->tts_n_past_accumulated = 0;
                    ctx_omni->clear_tts_history();
                    ctx_omni->tts_condition_saved = false;
                }
            }
            continue;
        }
            
        // Handle empty final chunk (do NOT common_tokenize on synthetic TTS vocab)
        if (response.empty() && !has_llm_tokens && llm_finish) {
            ctx_omni->set_speech_done(true);
            ctx_omni->warmup_done = true;
            
            if (ctx_omni->duplex_mode && !accumulated_is_end_of_turn) {
                // LISTEN/CHUNK_EOS
                if (ctx_omni->t2w_thread_info) {
                    auto t2w_out = std::make_unique<T2WOut>();
                    t2w_out->perf_turn_id = perf_turn_id;
                    t2w_out->audio_generation = audio_generation;
                    t2w_out->timing = timing;
                    t2w_out->audio_tokens.clear();
                    t2w_out->is_final = false;
                    t2w_out->is_chunk_end = true;
                    t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                    omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
                }
                tts_finish = false;
                llm_finish = false;
                continue;
            } else if (ctx_omni->duplex_mode && accumulated_is_end_of_turn) {
                // turn 结束，继续调用 TTS flush buffer
                print_with_timestamp("TTS Duplex: empty final chunk but is_end_of_turn=true, will call TTS to flush buffer\n");
            } else {
                // 非双工模式
                if (ctx_omni->t2w_thread_info) {
                    auto t2w_out = std::make_unique<T2WOut>();
                    t2w_out->perf_turn_id = perf_turn_id;
                    t2w_out->audio_generation = audio_generation;
                    t2w_out->timing = timing;
                    t2w_out->audio_tokens.clear();
                    t2w_out->is_final = true;
                    t2w_out->is_chunk_end = false;
                    t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                    omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
                }
                tts_finish = false;
                llm_finish = false;
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                if (mem && !ctx_omni->duplex_mode) {
                    llama_memory_seq_rm(mem, 0, 0, -1);
                }
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->clear_tts_history();
                ctx_omni->tts_condition_saved = false;
                continue;
            }
        }
        
        // Check for LLM data
        bool has_llm_data = (!current_chunk_token_ids.empty() && !current_chunk_hidden_states.empty() && current_chunk_n_embd > 0);
        
        if (has_llm_data) {
            int current_chunk_idx = chunk_idx;
            
            // 收到有效 LLM 数据，重置 turn_eos_flushed 标志位
            if (turn_eos_flushed) {
                turn_eos_flushed = false;
            }
            
            print_with_timestamp("TTS Duplex: processing chunk_idx=%d, n_tokens=%zu, is_end_of_turn=%d\n",
                                chunk_idx, current_chunk_token_ids.size(), accumulated_is_end_of_turn ? 1 : 0);
            
            // 安全检查
            if (current_chunk_n_embd <= 0 || current_chunk_n_embd > 16384) {
                LOG_ERR("TTS Duplex: invalid current_chunk_n_embd=%d\n", current_chunk_n_embd);
                continue;
            }
            
            size_t expected_hidden_size = current_chunk_token_ids.size() * current_chunk_n_embd;
            if (current_chunk_hidden_states.size() != expected_hidden_size) {
                LOG_ERR("TTS Duplex: hidden_states size mismatch\n");
                continue;
            }
            
            // Filter special tokens
            int n_tokens_orig = (int)(current_chunk_hidden_states.size() / current_chunk_n_embd);
            std::vector<llama_token> filtered_token_ids = current_chunk_token_ids;
            std::vector<float> filtered_hidden_states = current_chunk_hidden_states;
            filter_special_tokens(ctx_omni, filtered_token_ids, filtered_hidden_states, current_chunk_n_embd);
            int n_tokens_filtered = (int)(filtered_hidden_states.size() / current_chunk_n_embd);
            
            if (n_tokens_filtered <= 0) {
                continue;
            }
            
            if (!omni_audio_current(ctx_omni, audio_generation) || !ctx_omni->tts_thread_running) {
                if (!ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                    const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                    if (buffered_generation != live_gen) {
                        reset_speech();
                        buffered_generation = live_gen;
                    }
                }
                continue;
            }

            // Compute merged embeddings
            const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
            std::vector<float> merged_embeddings;
            bool merged_success = false;

            if (ctx_omni->has_tts_emb_text() && ctx_omni->projector.initialized) {
                if (!ctx_omni->tts_condition_graph.initialized) {
                    tts_condition_graph_init(ctx_omni);
                }
                int graph_tts_n_embd = 0;
                if (ctx_omni->tts_condition_graph.initialized &&
                    tts_condition_graph_forward(ctx_omni,
                                                filtered_token_ids.data(),
                                                filtered_hidden_states.data(),
                                                n_tokens_filtered,
                                                current_chunk_n_embd,
                                                merged_embeddings,
                                                graph_tts_n_embd)) {
                    if (graph_tts_n_embd == tts_n_embd) {
                        merged_success = true;
                    } else {
                        LOG_ERR("TTS Duplex: condition graph tts_n_embd mismatch: got %d, expected %d\n",
                                graph_tts_n_embd, tts_n_embd);
                        merged_embeddings.clear();
                    }
                }
            }

            if (!merged_success && ctx_omni->has_tts_emb_text() && ctx_omni->projector_semantic_linear1_weight) {
                // Fallback path when ggml projector/condition graph is unavailable
                std::vector<float> llm_embeds(n_tokens_filtered * tts_n_embd, 0.0f);
                bool emb_text_success = true;
                for (int i = 0; i < n_tokens_filtered; i++) {
                    if (!tts_text_embedding_lookup(ctx_omni, filtered_token_ids[i], llm_embeds.data() + i * tts_n_embd, tts_n_embd)) {
                        emb_text_success = false;
                        break;
                    }
                }
                
                if (emb_text_success) {
                    // Step 2: projector_semantic
                    std::vector<float> projected_hidden(n_tokens_filtered * tts_n_embd, 0.0f);
                    bool projector_success = tts_projector_semantic(ctx_omni, filtered_hidden_states.data(),
                                                                     n_tokens_filtered, current_chunk_n_embd,
                                                                     projected_hidden.data(), tts_n_embd);
                    
                    if (projector_success) {
                        // Step 3: Normalize
                        normalize_l2_per_token(projected_hidden.data(), n_tokens_filtered, tts_n_embd);
                        
                        // Step 4: Merge (generate_audio_tokens_local appends [text_eos_embed, audio_bos_embed])
                        size_t merge_size = (size_t)n_tokens_filtered * tts_n_embd;
                        merged_embeddings.resize(merge_size);
                        for (size_t i = 0; i < merge_size; i++) {
                            merged_embeddings[i] = llm_embeds[i] + projected_hidden[i];
                        }
                        
                        merged_success = true;
                    }
                }
            }
            
            // 🔧 [双工模式] 保存 LLM debug 数据（追加模式，统一放在 llm_debug 目录）
            // Save LLM debug data: text, token_ids, hidden_states, and merged embeddings
            if (dump_debug) {
                // 1. Save LLM text output (追加模式，只记录纯文本，不记录 special tokens)
                {
                    // 从 llm_text 中过滤掉 special tokens
                    std::string clean_text = llm_text;
                    // 移除所有 [[XXX]] 格式的 special token 标记
                    size_t pos = 0;
                    while ((pos = clean_text.find("[[")) != std::string::npos) {
                        size_t end_pos = clean_text.find("]]", pos);
                        if (end_pos != std::string::npos) {
                            clean_text.erase(pos, end_pos - pos + 2);
                        } else {
                            break;
                        }
                    }
                    // 移除多余的空格
                    while (clean_text.find("  ") != std::string::npos) {
                        size_t space_pos = clean_text.find("  ");
                        clean_text.erase(space_pos, 1);
                    }
                    // 去除首尾空格
                    while (!clean_text.empty() && clean_text[0] == ' ') clean_text.erase(0, 1);
                    while (!clean_text.empty() && clean_text.back() == ' ') clean_text.pop_back();
                    
                    // 只有非空文本才记录
                    if (!clean_text.empty()) {
                        std::string text_file = llm_debug_output_dir + "/llm_text.txt";
                        FILE *f_text = fopen(text_file.c_str(), "a");
                        if (f_text) {
                            fprintf(f_text, "%s\n", clean_text.c_str());
                            fclose(f_text);
                        }
                    }
                    decode_call_idx++;
                }
                
                // 2. Save LLM token IDs (追加模式)
                std::string token_ids_file = llm_debug_output_dir + "/llm_token_ids.txt";
                FILE *f_tokens = fopen(token_ids_file.c_str(), "a");
                if (f_tokens) {
                    fprintf(f_tokens, "[chunk_%d] ", current_chunk_idx);
                    for (size_t i = 0; i < current_chunk_token_ids.size(); ++i) {
                        fprintf(f_tokens, "%d", current_chunk_token_ids[i]);
                        if (i < current_chunk_token_ids.size() - 1) fprintf(f_tokens, " ");
                    }
                    fprintf(f_tokens, "\n");
                    fclose(f_tokens);
                }
                
                // 3. Save LLM hidden states (追加模式，文本格式)
                int n_tokens_orig = (int)(current_chunk_hidden_states.size() / current_chunk_n_embd);
                std::string hidden_txt_file = llm_debug_output_dir + "/llm_hidden_states.txt";
                FILE *f_hidden_txt = fopen(hidden_txt_file.c_str(), "a");
                if (f_hidden_txt) {
                    fprintf(f_hidden_txt, "[chunk_%d] Hidden States (shape: [%d, %d]):\n", current_chunk_idx, n_tokens_orig, current_chunk_n_embd);
                    for (int i = 0; i < n_tokens_orig; ++i) {
                        fprintf(f_hidden_txt, "  Token %d: %.6f %.6f %.6f ... (first 3 values)\n", i,
                                current_chunk_hidden_states[i * current_chunk_n_embd + 0],
                                current_chunk_hidden_states[i * current_chunk_n_embd + 1],
                                current_chunk_hidden_states[i * current_chunk_n_embd + 2]);
                    }
                    fclose(f_hidden_txt);
                }
                
                // 4. Save merged embeddings (追加模式) if successfully computed
                if (merged_success && !merged_embeddings.empty()) {
                    std::string merged_txt_file = llm_debug_output_dir + "/merged_embeddings.txt";
                    FILE *f_merged_txt = fopen(merged_txt_file.c_str(), "a");
                    if (f_merged_txt) {
                        fprintf(f_merged_txt, "[chunk_%d] Merged Embeddings (shape: [%d, %d]):\n", current_chunk_idx, n_tokens_filtered, tts_n_embd);
                        for (int i = 0; i < n_tokens_filtered; ++i) {
                            fprintf(f_merged_txt, "  Token %d: %.6f %.6f %.6f ... (first 3 values)\n", i,
                                    merged_embeddings[i * tts_n_embd + 0],
                                    merged_embeddings[i * tts_n_embd + 1],
                                    merged_embeddings[i * tts_n_embd + 2]);
                        }
                        fclose(f_merged_txt);
                    }
                }
            }
            
            // Generate audio tokens using duplex version
            // 🔧 [修复尾音问题] 当 is_end_of_turn=true 时，即使 merged_embeddings 为空，
            // 也要调用 TTS 生成（只添加 text_eos_embed），让 TTS flush 它的 buffer
            bool should_call_tts = (merged_success && !merged_embeddings.empty()) || 
                                   (accumulated_is_end_of_turn && ctx_omni->duplex_mode);
            
            if (should_call_tts) {
                std::vector<int32_t> audio_tokens_out;
                bool is_end_of_turn = accumulated_is_end_of_turn;
                
                if (merged_embeddings.empty() && is_end_of_turn) {
                    print_with_timestamp("TTS Duplex: is_end_of_turn=true with empty embeddings, calling TTS to flush\n");
                    n_tokens_filtered = 0;
                }
                
                bool tts_gen_success = generate_audio_tokens_local(ctx_omni, params, merged_embeddings,
                                                n_tokens_filtered, tts_n_embd, current_chunk_idx,
                                                audio_tokens_out, is_end_of_turn, token_dump_dir, perf_turn_id, audio_generation, timing);
                
                if (!omni_audio_current(ctx_omni, audio_generation) || !ctx_omni->tts_thread_running) {
                    if (!ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                        const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                        if (buffered_generation != live_gen) {
                            reset_speech();
                            buffered_generation = live_gen;
                        }
                    }
                    continue;
                }
                if (tts_gen_success) {
                    all_audio_tokens.insert(all_audio_tokens.end(), audio_tokens_out.begin(), audio_tokens_out.end());
                    
                    if (is_end_of_turn && ctx_omni->duplex_mode) {
                        turn_eos_flushed = true;
                    }
                }
            }
            
            ++chunk_idx;
            llm_text.clear();
            response.clear();
            
            // Handle final chunk
            if (llm_finish) {
                tts_finish = true;
                ctx_omni->set_speech_done(true);
                ctx_omni->warmup_done = true;
                
                
                if (ctx_omni->duplex_mode && !accumulated_is_end_of_turn) {
                    // LISTEN/CHUNK_EOS: 保持 TTS 状态
                    if (ctx_omni->t2w_thread_info) {
                        auto t2w_out = std::make_unique<T2WOut>();
                        t2w_out->perf_turn_id = perf_turn_id;
                        t2w_out->audio_generation = audio_generation;
                        t2w_out->timing = timing;
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = false;
                        t2w_out->is_chunk_end = true;
                        t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                        omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
                    }
                    llm_finish = false;
                    tts_finish = false;
                } else {
                    // 真正的轮次结束
                    if (ctx_omni->t2w_thread_info && !turn_eos_flushed) {
                        auto t2w_out = std::make_unique<T2WOut>();
                        t2w_out->perf_turn_id = perf_turn_id;
                        t2w_out->audio_generation = audio_generation;
                        t2w_out->timing = timing;
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = true;
                        t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                        omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
                    }
                    // 清除 TTS KV cache
                    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                    if (mem) {
                        llama_memory_seq_rm(mem, 0, 0, -1);
                    }
                    ctx_omni->tts_n_past_accumulated = 0;
                    ctx_omni->clear_tts_history();
                    ctx_omni->tts_condition_saved = false;
                    chunk_idx = 0;
                    tts_n_past = 0;
                    audio_tokens.clear();
                    all_audio_tokens.clear();
                    llm_finish = false;
                    tts_finish = false;
                }
            }
            continue;
        } else if (ctx_omni->duplex_mode && accumulated_is_end_of_turn) {
            // turn 结束但没有新数据：仅在 TTS 仍有未 flush 的上下文时生成收尾 audio token；
            // 若已 flush 或 TTS KV 为空（例如 TURN_EOS 后的 LISTEN 或无正文空轮次），
            // 禁止在空 KV 上调用 generate_audio_tokens_local，避免幻觉出 26-token (1.16s) 尾音。
            if (turn_eos_flushed || ctx_omni->tts_n_past_accumulated == 0) {
                print_with_timestamp("TTS Duplex: skipping empty end-of-turn flush (turn_eos_flushed=%d, tts_n_past=%d)\n",
                                     turn_eos_flushed ? 1 : 0, ctx_omni->tts_n_past_accumulated);
                if (ctx_omni->t2w_thread_info) {
                    auto t2w_out = std::make_unique<T2WOut>();
                    t2w_out->perf_turn_id = perf_turn_id;
                    t2w_out->audio_generation = audio_generation;
                    t2w_out->timing = timing;
                    t2w_out->audio_tokens.clear();
                    t2w_out->is_final = true;
                    t2w_out->is_chunk_end = false;
                    t2w_out->round_idx = -1;
                    omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
                }
                turn_eos_flushed = true;
            } else {
                print_with_timestamp("TTS Duplex: no LLM data but is_end_of_turn=true, calling TTS to flush buffer\n");
                
                const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
                std::vector<float> empty_embeddings;
                std::vector<int32_t> audio_tokens_out;
                int n_tokens_for_tts = 0;
                int current_chunk_idx = chunk_idx;
                
                bool tts_gen_success = generate_audio_tokens_local(ctx_omni, params, empty_embeddings,
                                                n_tokens_for_tts, tts_n_embd, current_chunk_idx,
                                                audio_tokens_out, true, token_dump_dir, perf_turn_id, audio_generation, timing);
                
                if (!omni_audio_current(ctx_omni, audio_generation) || !ctx_omni->tts_thread_running) {
                    if (!ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                        const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                        if (buffered_generation != live_gen) {
                            reset_speech();
                            buffered_generation = live_gen;
                        }
                    }
                    continue;
                }
                if (tts_gen_success) {
                    all_audio_tokens.insert(all_audio_tokens.end(), audio_tokens_out.begin(), audio_tokens_out.end());
                } else {
                    if (ctx_omni->t2w_thread_info) {
                        auto t2w_out = std::make_unique<T2WOut>();
                        t2w_out->perf_turn_id = perf_turn_id;
                        t2w_out->audio_generation = audio_generation;
                        t2w_out->timing = timing;
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = true;
                        t2w_out->is_chunk_end = false;
                        t2w_out->round_idx = ctx_omni->duplex_mode ? -1 : ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                        omni_enqueue_duplex_audio(ctx_omni, std::move(t2w_out));
                    }
                }
                
                turn_eos_flushed = true;
            }
            
            // 重置 TTS 状态
            llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
            if (mem) {
                llama_memory_seq_rm(mem, 0, 0, -1);
            }
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->clear_tts_history();
            ctx_omni->tts_condition_saved = false;
            chunk_idx = 0;
            tts_n_past = 0;
            audio_tokens.clear();
            all_audio_tokens.clear();
            llm_finish = false;
            tts_finish = false;
            ctx_omni->set_speech_done(true);
            ctx_omni->warmup_done = true;
            
            llm_text.clear();
            response.clear();
            continue;
        } else {
            llm_text.clear();
            response.clear();
            continue;
        }
    }
    
    print_with_timestamp("TTS thread (duplex mode) stopped\n");
}

void tts_thread_func(struct omni_context * ctx_omni, common_params *params) {
    llama_set_current_thread_name("omni-tts");
    if (ctx_omni && ctx_omni->apply_cpumask_to_speech) {
        omni_apply_ctx_cpu_affinity(ctx_omni);
    }
    // TTS model state
    int tts_n_past = 0;  // TTS model's n_past counter
    std::vector<llama_token> audio_tokens;  // Collected audio tokens
    std::vector<llama_token> all_audio_tokens;  // All audio tokens collected across all chunks
    std::string debug_dir = "";
    bool tts_finish = false;
    bool llm_finish = false;
    int chunk_idx = 0;
    std::string incomplete_bytes;
    
    // 🔧 [多实例支持] 使用可配置的 base_output_dir
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    
    // Helper function to create directory
    struct stat info;
    auto create_dir = [](const std::string& dir_path) {
        struct stat info;
        if (stat(dir_path.c_str(), &info) != 0) {
            // Directory doesn't exist, try to create it
            if (!cross_platform_mkdir_p(dir_path)) {
                LOG_ERR("Failed to create output directory: %s\n", dir_path.c_str());
                return false;
            }
            return true;
        } else if (!(info.st_mode & S_IFDIR)) {
            LOG_ERR("Output path exists but is not a directory: %s\n", dir_path.c_str());
            return false;
        }
        return true;
    };
    
    // 🔧 [单工模式] Helper function to get round-specific output directory
    // 单工模式下返回 output/round_XXX，双工模式下返回 output
    auto get_round_output_dir = [&]() -> std::string {
        if (!ctx_omni->duplex_mode) {
            // 单工模式：使用 round_XXX 子目录
            char round_dir[512];
            snprintf(round_dir, sizeof(round_dir), "%s/round_%03d", base_output_dir.c_str(), ctx_omni->simplex_round_idx);
            return std::string(round_dir);
        } else {
            // 双工模式：直接使用 base_output_dir
            return base_output_dir;
        }
    };
    
    // 🔧 [单工模式] 动态目录路径（每轮开始时更新）
    std::string current_round_dir = get_round_output_dir();
    std::string tts_output_dir = current_round_dir + "/tts_txt";
    std::string llm_debug_output_dir = current_round_dir + "/llm_debug";
    std::string tts_wav_output_dir = current_round_dir + "/tts_wav";
    
    // 记录上一次创建目录的 round_idx，避免重复创建
    int last_created_round_idx = -1;
    
    // 🔧 [单工模式] Helper function to update output directories for current round
    auto update_output_dirs = [&]() {
        current_round_dir = get_round_output_dir();
        tts_output_dir = current_round_dir + "/tts_txt";
        llm_debug_output_dir = current_round_dir + "/llm_debug";
        tts_wav_output_dir = current_round_dir + "/tts_wav";
        
        // 只在新的 round 时创建目录
        if (ctx_omni->simplex_round_idx != last_created_round_idx || ctx_omni->duplex_mode) {
            create_dir(tts_output_dir);
            create_dir(llm_debug_output_dir);
            create_dir(tts_wav_output_dir);
            last_created_round_idx = ctx_omni->simplex_round_idx;
            
            if (!ctx_omni->duplex_mode) {
                print_with_timestamp("TTS: 创建单工模式输出目录: %s\n", current_round_dir.c_str());
            }
        }
    };
    
    // 初始创建目录
    update_output_dirs();
    
    // TTS model constants from config.json
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int audio_eos_token_id = audio_bos_token_id + 6561;
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;  // 用于文本结束检测
    const int spk_emb_token_id = 21143;
    const int num_audio_tokens = ctx_omni->head_code_num_audio_tokens > 0 ? ctx_omni->head_code_num_audio_tokens : 6562;
    const int max_audio_tokens = 1000;  // Maximum audio tokens to generate per text chunk
    
    // WAV timing log file (will be created in current round directory)
    auto create_wav_timing_file = [&]() {
        std::string wav_timing_file = tts_wav_output_dir + "/wav_timing.txt";
        FILE* f_timing = fopen(wav_timing_file.c_str(), "w");
        if (f_timing) {
            fprintf(f_timing, "# WAV file generation timing log\n");
            fprintf(f_timing, "# Format: chunk_index, elapsed_time_ms (since stream_decode start), file_size_bytes, request_duration_ms\n");
            fprintf(f_timing, "# Time 0 is when stream_decode() function starts\n");
            fclose(f_timing);
        }
    };
    create_wav_timing_file();

    print_with_timestamp("TTS thread started\n");

    // Per-chunk LLM/TTS debug artifacts are opt-in, as in tts_thread_func_duplex.
    const bool dump_debug = omni_duplex_debug_dumps_enabled();
    // 🔧 [单工模式] 标志位：当前 break_event 是否已经递增过 round_idx
    // 防止在等待 T2W 线程清除 break_event 期间重复递增
    bool break_round_incremented = false;
    bool last_speek_done = false;
    uint64_t buffered_generation = ctx_omni->audio_generation.load();
    const auto reset_speech = [&] {
        omni_reset_tts_state(ctx_omni);
        llm_finish = false;
        tts_finish = false;
        chunk_idx = 0;
        tts_n_past = 0;
        audio_tokens.clear();
        all_audio_tokens.clear();
        incomplete_bytes.clear();
    };

    // Multi Round Persistent Loop
    while(ctx_omni->tts_thread_running) {
        
        if (!ctx_omni->tts_thread_running) {
            break;
        }
        
        // 🔧 [P0-打断检测] 检测 break_event 并清空队列、重置状态
        if (ctx_omni->break_event.load()) {
            // 清空 TTS 队列（队列元素类型是 LLMOut*）
            {
                std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
                auto& queue = ctx_omni->tts_thread_info->queue;
                while (!queue.empty()) {
                    LLMOut *llm_out = queue.front();
                    queue.pop();
                    delete llm_out;
                }
            }
            
            // 🔧 [单工模式] 打断时递增 round 索引（只递增一次！）
            if (!ctx_omni->duplex_mode && !break_round_incremented) {
                ctx_omni->simplex_round_idx++;
                // 🔧 [移除] wav_turn_base 的递增移到 T2W 线程的打断处理中
                // 原因：避免竞态条件，确保 T2W 先处理完当前轮次的所有数据再递增
                // ctx_omni->wav_turn_base += 1000;  // 已移到 T2W 线程
                break_round_incremented = true;  // 标记已递增，防止重复
                print_with_timestamp("TTS: 打断触发，下一轮 round_idx=%d\n", ctx_omni->simplex_round_idx);
            }
            
            // 重置状态
            llm_finish = false;
            tts_finish = false;
            chunk_idx = 0;
            tts_n_past = 0;
            audio_tokens.clear();
            all_audio_tokens.clear();
            incomplete_bytes.clear();  // 🔧 [多轮对话修复] 清理不完整的 UTF-8 字节
            // 🔧 [多轮对话修复] 清理 TTS 累积状态，避免混淆
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->clear_tts_history();
            ctx_omni->tts_condition_saved = false;
            // 不清除 break_event，让 T2W 线程也能检测到
            continue;
        }
        
        // 🔧 [单工模式] break_event 被 T2W 线程清除后，重置标志位
        if (break_round_incremented && !ctx_omni->break_event.load()) {
            break_round_incremented = false;
        }

        uint64_t audio_generation = ctx_omni->audio_generation.load();
        std::string llm_text = "";
        // 保存当前chunk的token IDs和hidden states用于TTS条件生成
        std::vector<llama_token> current_chunk_token_ids;
        std::vector<float> current_chunk_hidden_states;
        int current_chunk_n_embd = 0;
            
        // Always wait for queue if not finished, or if finished but need to reset state
        if (!llm_finish || (llm_finish && llm_text.empty())) {
            std::unique_lock<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
                
            auto& queue = ctx_omni->tts_thread_info->queue;
            // 🔧 [P0-打断检测] 在等待时也监听 break_event
            ctx_omni->tts_thread_info->cv.wait(lock, [&] { 
                return !queue.empty() || !ctx_omni->tts_thread_running || ctx_omni->generation_interrupted();
            });
            
            // 检测到 break_event 时跳过当前处理
            if (ctx_omni->break_event.load()) {
                lock.unlock();
                continue;
            }
                
            if (!ctx_omni->tts_thread_running) {
                break;
            }
            if (!queue.empty() && queue.front()->reset_speech) {
                std::unique_ptr<LLMOut> marker(queue.front());
                queue.pop();
                lock.unlock();
                ctx_omni->tts_thread_info->cv.notify_all();
                omni_process_speech_marker(ctx_omni, *marker, reset_speech);
                continue;
            }
            // 🔧 [关键修复] 每次只处理一个 chunk，不要一次性取出所有
            // 之前的问题：while (!queue.empty()) 会取出所有 chunk，导致：
            // - llm_text 累积了多个 chunk 的文本
            // - 但 token_ids/hidden_states 被覆盖，只保留最后一个 chunk
            // - TTS 用 10 token 的 condition 去生成 20 token 文本的语音 → 内容丢失！
            // 
            // Python 逻辑：每次只处理一个 chunk，生成对应的 audio tokens
            if (!queue.empty()) {
                std::unique_ptr<LLMOut> llm_out(queue.front());
                queue.pop();
                lock.unlock();
                ctx_omni->tts_thread_info->cv.notify_all();
                audio_generation = llm_out->audio_generation;
                if (!omni_audio_current(ctx_omni, audio_generation)) {
                    continue;
                }
                if (buffered_generation != audio_generation) {
                    reset_speech();
                    buffered_generation = audio_generation;
                }
                llm_finish |= llm_out->llm_finish;
                // 只取一个 chunk 的数据
                if (!ctx_omni->speek_done || ctx_omni->duplex_mode) {
                    llm_text = llm_out->text;  // 注意：= 而不是 +=
                    debug_dir = llm_out->debug_dir;
                }
                // 保存这一个 chunk 的 token IDs 和 hidden states
                if (!llm_out->token_ids.empty() && !llm_out->hidden_states.empty()) {
                    current_chunk_token_ids = llm_out->token_ids;
                    current_chunk_hidden_states = llm_out->hidden_states;
                    current_chunk_n_embd = llm_out->n_embd;
                    
                    // 🔧 [诊断日志] 打印 TTS 接收到的数据
                    std::string token_ids_str = "";
                    for (size_t i = 0; i < current_chunk_token_ids.size() && i < 20; i++) {
                        token_ids_str += std::to_string(current_chunk_token_ids[i]);
                        if (i < current_chunk_token_ids.size() - 1 && i < 19) token_ids_str += " ";
                    }
                    if (current_chunk_token_ids.size() > 20) token_ids_str += "...";
                    
                    print_with_timestamp("TTS<-LLM: chunk_idx=%d, text='%s', n_tokens=%zu, hidden_size=%zu, token_ids=[%s]\n",
                                        chunk_idx,
                                        llm_text.c_str(),
                                        current_chunk_token_ids.size(),
                                        current_chunk_hidden_states.size(),
                                        token_ids_str.c_str());
                }
            } else {
                lock.unlock();
                ctx_omni->tts_thread_info->cv.notify_all();
            }
            
            // 🔧 [诊断] 打印取出数据后的关键状态
            print_with_timestamp("TTS: after queue pop - speek_done=%d, llm_finish=%d, llm_text.empty=%d, token_ids.size=%zu\n",
                                ctx_omni->speek_done.load(), llm_finish, llm_text.empty(), current_chunk_token_ids.size());
            
            // If speek_done is true but we received llm_finish=true, handle state transition
            if (ctx_omni->speek_done && llm_finish) {
                print_with_timestamp("TTS: speek_done=true and llm_finish=true, resetting state for next round\n");
                // 🔧 [关键修复 - 与 Python 对齐] 在双工模式下，如果有新数据，应该继续处理
                // Python: 每次 streaming_generate 调用都会独立处理，不会因为之前的状态跳过
                if (ctx_omni->duplex_mode && !current_chunk_token_ids.empty()) {
                    // 双工模式下有新数据，重置 speek_done 并继续处理
                    ctx_omni->set_speech_done(false);
                    // 不执行 continue，继续后续的 TTS 处理
                } else {
                    // 没有新数据，或者非双工模式：重置状态并跳过
                    llm_finish = false;
                    llm_text.clear();
                    chunk_idx = 0;
                    tts_n_past = 0;
                    audio_tokens.clear();
                    // 🔧 [多轮对话修复] 清理 TTS 累积状态
                    ctx_omni->tts_n_past_accumulated = 0;
                    ctx_omni->clear_tts_history();
                    ctx_omni->tts_condition_saved = false;
                    continue;  // Skip processing and wait for next input
                }
            }
        }
            
        std::string& response = llm_text;
        // 拼接上一个循环保存的不完整字节
        if (!incomplete_bytes.empty()) {
            print_with_timestamp("TTS: prepending incomplete_bytes (len=%zu) to response (len=%zu)\n", 
                                incomplete_bytes.length(), response.length());
            response = incomplete_bytes + response;
            incomplete_bytes.clear();
        }
        // 检查当前响应是否有不完整的 UTF-8 序列
        size_t incomplete_len = findIncompleteUtf8(response);
        if (incomplete_len > 0 && incomplete_len <= response.size()) {
            print_with_timestamp("TTS: detected incomplete UTF-8 sequence at end: incomplete_len=%zu, response_len=%zu\n", 
                                incomplete_len, response.length());
            // 保存不完整的字节
            incomplete_bytes = response.substr(response.size() - incomplete_len, incomplete_len);
            // 仅处理完整的部分
            response = response.substr(0, response.size() - incomplete_len);
            print_with_timestamp("TTS: after truncation: response_len=%zu, incomplete_bytes_len=%zu\n", 
                                response.length(), incomplete_bytes.length());
        } else {
            // 确保没有残留的不完整字节
            incomplete_bytes.clear();
        }
        
        // 🔧 [诊断] 打印 response 状态
        print_with_timestamp("TTS: before empty check - response.empty=%d, response='%s', llm_finish=%d\n",
                            response.empty(), response.substr(0, 50).c_str(), llm_finish);
        
        // TTS conditioning consumes the chunk's token ids and hidden states, not the text.
        // A chunk whose text is only the start of a multi-byte character still carries speech.
        const bool has_llm_tokens = (!current_chunk_token_ids.empty() && !current_chunk_hidden_states.empty() && current_chunk_n_embd > 0);

        // Skip empty responses (but allow processing if llm_finish is true to handle end of generation)
        if (response.empty() && !has_llm_tokens && !llm_finish) {
            // If speek_done is true but we're still getting empty responses, just continue waiting
            // Don't reset speek_done here - let stream_prefill reset it after it wakes up
            if (ctx_omni->speek_done) {
                print_with_timestamp("TTS: speek_done=true with empty response, keeping state (waiting for stream_prefill)\n");
                llm_finish = false;
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                // 🔧 [多轮对话修复] 清理 TTS 累积状态
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->clear_tts_history();
                ctx_omni->tts_condition_saved = false;
                // NOTE: 不重置 speek_done，让 stream_prefill 完成等待后重置
            }
            continue;
        }
        fflush(stdout);
            
        // 🔧 [修复] 空 response + llm_finish 的提前检查
        // 必须在 tokenize 之前检查，因为空字符串 tokenize 可能返回非空结果（BOS token）
        if (response.empty() && !has_llm_tokens && llm_finish) {
            // 🔧 [修复] 当收到 llm_finish=true 但没有新数据时，
            // 需要 flush tts_token_buffer 中剩余的 tokens，并发送 is_final=true 到 T2W
            print_with_timestamp("TTS: received llm_finish=true with no data, finalizing (tts_token_buffer=%zu)\n",
                                ctx_omni->tts_token_buffer.size());
            
            // 🔧 [修复] Flush tts_token_buffer 中剩余的 tokens 到 T2W
            if (ctx_omni->t2w_thread_info && !ctx_omni->tts_token_buffer.empty()) {
                T2WOut *t2w_out = new T2WOut();
                t2w_out->audio_generation = audio_generation;
                t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                             ctx_omni->tts_token_buffer.end());
                t2w_out->is_final = false;  // 先发送剩余 tokens
                t2w_out->round_idx = ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                {
                    std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    ctx_omni->t2w_thread_info->queue.push(t2w_out);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
                print_with_timestamp("TTS: flushed %zu remaining tokens from tts_token_buffer\n", 
                                    ctx_omni->tts_token_buffer.size());
                ctx_omni->tts_token_buffer.clear();
            }
            
            // 🔧 [修复] 发送 is_final=true 到 T2W，让 T2W 写入 generation_done.flag
            if (ctx_omni->t2w_thread_info) {
                // 🔧 保存当前 round_idx 用于 T2W（递增前的值）
                int current_round_idx = ctx_omni->simplex_round_idx;
                
                // 单工模式：递增 round_idx
                if (!ctx_omni->duplex_mode) {
                    ctx_omni->simplex_round_idx++;
                    print_with_timestamp("TTS: 单工模式轮次结束，下一轮 round_idx=%d\n", ctx_omni->simplex_round_idx);
                }
                
                T2WOut *t2w_final = new T2WOut();
                t2w_final->audio_generation = audio_generation;
                t2w_final->audio_tokens.clear();
                t2w_final->is_final = true;
                t2w_final->round_idx = current_round_idx;  // 🔧 使用递增前的值
                {
                    std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    ctx_omni->t2w_thread_info->queue.push(t2w_final);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
                print_with_timestamp("TTS: sent is_final=true to T2W (llm_finish with no data)\n");
            }
            
            ctx_omni->set_speech_done(true);
            ctx_omni->warmup_done = true;  // 第一轮对话结束，后续 prefill 需要等待
            print_with_timestamp("TTS: finished processing all chunks (llm_finish with no data path)\n");
            // 非双工模式或真正的轮次结束：完全重置
            tts_finish = false;
            llm_finish = false;
            chunk_idx = 0;
            tts_n_past = 0;
            audio_tokens.clear();
            // 🔧 [多轮对话修复] 清理 TTS 累积状态
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->clear_tts_history();
            ctx_omni->tts_condition_saved = false;
            continue;
        }
        
        // 2. 根据Python实现，将LLM输出转换为TTS条件（hidden_text_merge模式）
        // Python流程：
        //   1. 使用TTS的emb_text层（152064词表）处理LLM token: llm_embeds = self.tts.emb_text(yield_chunk_token_ids)
        //   2. 使用projector_semantic将LLM hidden states（4096维）投影到TTS hidden_dim（768维）:
        //      hidden_embeds = self.tts.projector_semantic(output.last_hidden_states)
        //   3. 归一化: hidden_embeds = F.normalize(hidden_embeds, p=2, dim=-1)
        //   4. 合并: tts_embeds = llm_embeds + hidden_embeds
        //   5. 添加audio_bos_token的embedding
        //   6. 将tts_embeds作为condition传递给TTS（使用batch.embd而不是token IDs）
        fflush(stdout);
        
        // 🔧 [诊断] 打印 current_chunk_n_embd 的值，确认数据是否正确传递
        print_with_timestamp("TTS: DEBUG before has_llm_data - token_ids.size=%zu, hidden_states.size=%zu, n_embd=%d\n",
                            current_chunk_token_ids.size(), current_chunk_hidden_states.size(), current_chunk_n_embd);
        
        // 使用从队列中获取的token IDs和hidden states
        bool has_llm_data = (!current_chunk_token_ids.empty() && !current_chunk_hidden_states.empty() && current_chunk_n_embd > 0);
        
        // 🔧 [移除] 之前这里有一段"等待 50ms 并累积更多消息"的逻辑
        // 这会导致多个 chunk 被合并，破坏了"每次只处理一个 chunk"的逻辑
        // Python 不会累积多个 chunk，而是每个 chunk 独立处理
        // llm_finish 标志会在下一次从队列取数据时正确捕获
        
        // 🔧 [诊断日志] 打印关键数据状态
        print_with_timestamp("TTS: has_llm_data=%d, token_ids=%zu, hidden_states=%zu, n_embd=%d, llm_finish=%d\n",
                             has_llm_data, current_chunk_token_ids.size(), 
                             current_chunk_hidden_states.size(), current_chunk_n_embd, llm_finish);
        
        // // 🔧 [调试] 打印传给 TTS 的 token IDs
        // if (has_llm_data) {
        //     for (size_t i = 0; i < current_chunk_token_ids.size(); i++) {
        //     }
            
        //     // 打印每个 token 对应的 hidden state 前3个值
        //     for (size_t i = 0; i < current_chunk_token_ids.size(); i++) {
        //         size_t offset = i * current_chunk_n_embd;
        //     }
        // }
        
        if (has_llm_data) {
            // 🔧 [单工模式] 在每轮第一个 chunk 时更新输出目录
            // 确保每轮数据保存在独立的 round_XXX 子目录下
            if (chunk_idx == 0 && !ctx_omni->duplex_mode) {
                update_output_dirs();
                create_wav_timing_file();
            }
            
            // Save current chunk_idx to ensure consistent directory naming
            // This is important because chunk_idx will be incremented after processing
            int current_chunk_idx = chunk_idx;
            
            // 🔧 [安全检查] 防止除零和异常值导致的崩溃
            if (current_chunk_n_embd <= 0 || current_chunk_n_embd > 16384) {
                LOG_ERR("TTS: invalid current_chunk_n_embd=%d, skipping chunk %d\n", 
                        current_chunk_n_embd, current_chunk_idx);
                continue;
            }
            
            // 🔧 [安全检查] 验证 hidden_states 大小合理性
            if (current_chunk_hidden_states.size() > 100000000) {  // 100M floats = ~400MB，作为上限
                LOG_ERR("TTS: hidden_states size too large (%zu), possible corruption, skipping chunk %d\n", 
                        current_chunk_hidden_states.size(), current_chunk_idx);
                continue;
            }
            
            // 🔧 [安全检查] 验证 token_ids 和 hidden_states 的对齐关系
            size_t expected_hidden_size = current_chunk_token_ids.size() * current_chunk_n_embd;
            if (current_chunk_hidden_states.size() != expected_hidden_size) {
                LOG_ERR("TTS: hidden_states size mismatch: got %zu, expected %zu (tokens=%zu * n_embd=%d), skipping chunk %d\n",
                        current_chunk_hidden_states.size(), expected_hidden_size, 
                        current_chunk_token_ids.size(), current_chunk_n_embd, current_chunk_idx);
                continue;
            }
            
            // CRITICAL FIX: Filter special tokens before computing merged_embeddings
            // This ensures merged_embeddings match Python's computation (which filters tokens)
            // Note: We keep original data for saving debug files, but use filtered data for merged_embeddings
            int n_tokens_orig = (int)(current_chunk_hidden_states.size() / current_chunk_n_embd);
            
            std::vector<llama_token> filtered_token_ids = current_chunk_token_ids;
            std::vector<float> filtered_hidden_states = current_chunk_hidden_states;
            filter_special_tokens(ctx_omni, filtered_token_ids, filtered_hidden_states, current_chunk_n_embd);
            
            int n_tokens_filtered = (int)(filtered_hidden_states.size() / current_chunk_n_embd);
            
            // 🔧 [诊断日志] 打印过滤前后的 token 数量
            print_with_timestamp("TTS: n_tokens_orig=%d, n_tokens_filtered=%d (filtered %d special tokens)\n",
                                 n_tokens_orig, n_tokens_filtered, n_tokens_orig - n_tokens_filtered);
            
            // 注意：C++ 的 hidden state 收集方式和 Python 不同：
            // - Python: forward(T_{i-1}) → 收集 H_{i-1} → 采样 T_i（需要延迟调整）
            // - C++: 采样 T_i → forward(T_i) → 收集 H_i（不需要延迟！）
            // 所以 C++ 的 T_i 直接对应 H_i = forward(T_i)，对齐已经正确
            
            
            // 🔧 [安全检查] 如果所有 token 都被过滤掉了，跳过处理
            if (n_tokens_filtered <= 0) {
                LOG_WRN("TTS: all tokens filtered out, skipping chunk %d\n", current_chunk_idx);
                continue;  // 跳过这个 chunk
            }
            
            // Compute merged embeddings (llm_embeds + projected_hidden) for saving
            // This matches Python implementation: tts_embeds = llm_embeds + hidden_embeds
            // IMPORTANT: Use filtered data to match Python's behavior
            const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
            std::vector<float> merged_embeddings;  // 合并后的embedding
            bool merged_success = false;
            
            // 🔧 [与 Python 对齐] is_final_text_chunk 需要在外层声明，供后面调用使用
            // 🔧 [修复] 当 llm_finish=true 时，这是最后一个 text chunk，需要设置 is_final_text_chunk=true
            // 这样 TTS 会 flush 剩余的 tts_token_buffer，并正确处理 text_eos_embed
            bool is_final_text_chunk = llm_finish;
            
            if (ctx_omni->has_tts_emb_text() && ctx_omni->projector.initialized) {
                if (!ctx_omni->tts_condition_graph.initialized) {
                    tts_condition_graph_init(ctx_omni);
                }

                int graph_tts_n_embd = 0;
                if (ctx_omni->tts_condition_graph.initialized &&
                    tts_condition_graph_forward(ctx_omni,
                                                filtered_token_ids.data(),
                                                filtered_hidden_states.data(),
                                                n_tokens_filtered,
                                                current_chunk_n_embd,
                                                merged_embeddings,
                                                graph_tts_n_embd)) {
                    if (graph_tts_n_embd == tts_n_embd) {
                        merged_success = true;
                    } else {
                        LOG_ERR("TTS: condition graph tts_n_embd mismatch: got %d, expected %d\n",
                                graph_tts_n_embd, tts_n_embd);
                        merged_embeddings.clear();
                    }
                } else {
                    print_with_timestamp("TTS: WARNING - condition graph failed, skipping merged embedding computation\n");
                }
            } else {
                print_with_timestamp("TTS: WARNING - TTS condition graph weights not loaded, skipping merged embedding computation\n");
            }
            
            // Save LLM debug data: text, token_ids, hidden_states, and merged embeddings
            if (dump_debug) {
                // Create chunk-specific directory
                std::string chunk_dir = llm_debug_output_dir + "/chunk_" + std::to_string(current_chunk_idx);
                create_dir(chunk_dir);
                
                // 1. Save LLM text output
                std::string text_file = chunk_dir + "/llm_text.txt";
                FILE *f_text = fopen(text_file.c_str(), "w");
                if (f_text) {
                    fprintf(f_text, "%s", response.c_str());
                    fclose(f_text);
                }
                
                // 2. Save LLM token IDs (original, before filtering)
                std::string token_ids_file = chunk_dir + "/llm_token_ids.txt";
                FILE *f_tokens = fopen(token_ids_file.c_str(), "w");
                if (f_tokens) {
                    for (size_t i = 0; i < current_chunk_token_ids.size(); ++i) {
                        fprintf(f_tokens, "%d", current_chunk_token_ids[i]);
                        if (i < current_chunk_token_ids.size() - 1) fprintf(f_tokens, " ");
                    }
                    fprintf(f_tokens, "\n");
                    fclose(f_tokens);
                }
                
                // 3. Save LLM hidden states (binary format, original before filtering)
                std::string hidden_file = chunk_dir + "/llm_hidden_states.bin";
                FILE *f_hidden = fopen(hidden_file.c_str(), "wb");
                if (f_hidden) {
                    // Write header: n_tokens, n_embd
                    int32_t header[2] = {n_tokens_orig, current_chunk_n_embd};
                    fwrite(header, sizeof(int32_t), 2, f_hidden);
                    // Write hidden states data
                    fwrite(current_chunk_hidden_states.data(), sizeof(float), current_chunk_hidden_states.size(), f_hidden);
                    fclose(f_hidden);
                }
                
                // 4. Save LLM hidden states as text (for easy inspection)
                std::string hidden_txt_file = chunk_dir + "/llm_hidden_states.txt";
                FILE *f_hidden_txt = fopen(hidden_txt_file.c_str(), "w");
                if (f_hidden_txt) {
                    fprintf(f_hidden_txt, "Hidden States (shape: [%d, %d]):\n", n_tokens_orig, current_chunk_n_embd);
                    for (int i = 0; i < n_tokens_orig; ++i) {
                        fprintf(f_hidden_txt, "Token %d: ", i);
                        for (int j = 0; j < current_chunk_n_embd; ++j) {
                            fprintf(f_hidden_txt, "%.6f", current_chunk_hidden_states[i * current_chunk_n_embd + j]);
                            if (j < current_chunk_n_embd - 1) fprintf(f_hidden_txt, " ");
                        }
                        fprintf(f_hidden_txt, "\n");
                    }
                    fclose(f_hidden_txt);
                }
                
                // 5. Save merged embeddings (binary format) if successfully computed
                if (merged_success && !merged_embeddings.empty()) {
                    std::string merged_file = chunk_dir + "/merged_embeddings.bin";
                    FILE *f_merged = fopen(merged_file.c_str(), "wb");
                    if (f_merged) {
                        // Write header: n_tokens, tts_n_embd (using filtered token count)
                        int32_t header[2] = {n_tokens_filtered, tts_n_embd};
                        fwrite(header, sizeof(int32_t), 2, f_merged);
                        // Write merged embeddings data
                        fwrite(merged_embeddings.data(), sizeof(float), merged_embeddings.size(), f_merged);
                        fclose(f_merged);
                    }
                    
                    // 6. Save merged embeddings as text (for easy inspection)
                    std::string merged_txt_file = chunk_dir + "/merged_embeddings.txt";
                    FILE *f_merged_txt = fopen(merged_txt_file.c_str(), "w");
                    if (f_merged_txt) {
                        fprintf(f_merged_txt, "Merged Embeddings (shape: [%d, %d]):\n", n_tokens_filtered, tts_n_embd);
                        fprintf(f_merged_txt, "# Formula: merged_embeds = emb_text(filtered_token_ids) + normalize(projector_semantic(filtered_hidden_states))\n");
                        fprintf(f_merged_txt, "# Note: Special tokens have been filtered before computation (matching Python behavior)\n");
                        for (int i = 0; i < n_tokens_filtered; ++i) {
                            fprintf(f_merged_txt, "Token %d: ", i);
                            for (int j = 0; j < tts_n_embd; ++j) {
                                fprintf(f_merged_txt, "%.6f", merged_embeddings[i * tts_n_embd + j]);
                                if (j < tts_n_embd - 1) fprintf(f_merged_txt, " ");
                            }
                            fprintf(f_merged_txt, "\n");
                        }
                        fclose(f_merged_txt);
                        print_with_timestamp("TTS: saved merged embeddings (text) to %s\n", merged_txt_file.c_str());
                    }
                } else {
                    print_with_timestamp("TTS: skipped saving merged embeddings (computation failed or weights not available)\n");
                }
            }
            
            // Generate audio tokens using local TTS model (if merged_embeddings available)
            // or fall back to TTS server
            std::string wav_file_path;
            bool is_final_chunk = llm_finish;
            bool tts_success = false;
            
            // Use local TTS model if merged_embeddings were successfully computed
            if (merged_success && !merged_embeddings.empty()) {
                std::vector<int32_t> audio_tokens;
                
                // 🔧 [单双工适配] 根据 duplex_mode 选择不同的函数
                bool tts_gen_success = false;
                // 🔧 [与 Python 对齐] 传递 is_final_text_chunk，用于 flush buffer
                tts_gen_success = generate_audio_tokens_local_simplex(ctx_omni, params, merged_embeddings,
                                                n_tokens_filtered, tts_n_embd, current_chunk_idx,
                                                audio_tokens, audio_generation, dump_debug ? tts_wav_output_dir : std::string(),
                                                is_final_text_chunk);
                if (tts_gen_success) {
                    tts_success = true;
                    
                    // Save audio tokens for external token2wav processing (backup)
                    // token2wav expects relative token IDs (0-6561)
                    std::string tokens_txt_file = tts_wav_output_dir + "/audio_tokens_chunk_" + 
                                                  std::to_string(current_chunk_idx) + ".txt";
                    FILE* f_tokens = dump_debug ? fopen(tokens_txt_file.c_str(), "w") : nullptr;
                    if (f_tokens) {
                        for (size_t i = 0; i < audio_tokens.size(); ++i) {
                            fprintf(f_tokens, "%d", audio_tokens[i]);
                            if (i < audio_tokens.size() - 1) fprintf(f_tokens, ",");
                        }
                        fprintf(f_tokens, "\n");
                        fclose(f_tokens);
                    }
                    
                    // Accumulate all audio tokens for final WAV generation
                    all_audio_tokens.insert(all_audio_tokens.end(), 
                                           audio_tokens.begin(), audio_tokens.end());
                    
                    // 🔧 [与 Python 流式双工对齐] tokens 已在 generate_audio_tokens_local 内部流式推送
                    // T2W 端的 buffer 会持续累积，并按滑动窗口处理，保留 lookahead
                    // Python 逻辑：buffer 滑动 CHUNK_SIZE (25)，保留 pre_lookahead (3)
                    
                    // Also save audio tokens to file for the chunk (for debugging)
                    // This is separate from the token2wav sliding window
                } else {
                    LOG_ERR("TTS Local: failed for chunk %d\n", current_chunk_idx);
                }
            }
            
            // Always increment chunk_idx after processing
            // This ensures each chunk gets its own directory and data is not overwritten
            ++chunk_idx;
            
            // Clear processed text
            llm_text.clear();
            response.clear();
            
            // If this is the final chunk, mark as finished and merge all WAV files
            if (llm_finish) {
                // 🔧 [与 Python 对齐] LLM 完成时，flush 剩余的 tts_token_buffer
                // 因为 is_final_text_chunk 的判断可能不准确（队列时序问题）
                if (!ctx_omni->tts_token_buffer.empty() && ctx_omni->t2w_thread_info) {
                    print_with_timestamp("TTS: llm_finish=true, flushing remaining %zu tokens from tts_token_buffer\n",
                                        ctx_omni->tts_token_buffer.size());
                    
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_generation = audio_generation;
                    if (t2w_out) {
                        t2w_out->audio_tokens.assign(
                            ctx_omni->tts_token_buffer.begin(),
                            ctx_omni->tts_token_buffer.end()
                        );
                        t2w_out->is_final = false;  // 还不是最后一个，后面还有 turn_end 的 is_final
                        t2w_out->round_idx = ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                        
                        {
                            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                            ctx_omni->t2w_thread_info->queue.push(t2w_out);
                        }
                        ctx_omni->t2w_thread_info->cv.notify_one();
                    }
                    ctx_omni->tts_token_buffer.clear();
                }
                
                tts_finish = true;
                ctx_omni->set_speech_done(true);
                ctx_omni->warmup_done = true;  // 第一轮对话结束，后续 prefill 需要等待
                print_with_timestamp("TTS: finished processing all chunks\n");
                
                // Python: end_of_turn = last_id in turn_terminator_token_ids
                
                // 🔧 保存当前 round_idx 用于 T2W（递增前的值）
                int current_round_idx = ctx_omni->simplex_round_idx;
                
                // 🔧 [单工模式] 先递增 round 索引，再发送 is_final
                // 这样 T2W 线程在处理完 is_final 后能立即检测到新的 round_idx
                // 避免竞态条件导致下一轮数据写入旧目录
                if (!ctx_omni->duplex_mode) {
                    ctx_omni->simplex_round_idx++;
                    print_with_timestamp("TTS: 单工模式轮次结束，下一轮 round_idx=%d\n", ctx_omni->simplex_round_idx);
                }
                
                // 🔧 发送 is_final=true 到 T2W 队列，通知 T2W 重置 buffer
                // 注意：T2W 端只在双工模式下调用 Token2WavSession::reset()
                // 单工模式下只重置 token_buffer 为静音 tokens，不调用 reset()
                // 🔧 [修复最后一个字没说完] 移除 !all_audio_tokens.empty() 条件
                // 原因：is_final=true 必须发送，否则 T2W 不会 flush 最后的 buffer
                if (ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_generation = audio_generation;
                    t2w_out->audio_tokens.clear();  // 空tokens，只是通知final
                    t2w_out->is_final = true;
                    t2w_out->round_idx = current_round_idx;  // 🔧 使用递增前的值
                    {
                        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                    print_with_timestamp("TTS: sent is_final=true to T2W queue (turn end)\n");
                }
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->clear_tts_history();
                // 🔧 [修复竞态条件] 不在这里重置 tts_condition_saved
                // 原因：新一轮的 generate_audio_tokens_local 会在 chunk_idx == 0 时重新设置
                // 如果在这里重置，可能与新一轮的 TTS 处理产生竞态条件
                // 旧版单工代码也没有在这里重置
                if (ctx_omni->duplex_mode) {
                    ctx_omni->tts_condition_saved = false;
                }
                
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                all_audio_tokens.clear();
                llm_finish = false;
                tts_finish = false;
                // 🔧 [移除] wav_turn_base 的递增移到 T2W 线程的 is_final 处理中
                // 原因：避免竞态条件，确保 T2W 先处理完当前轮次的所有数据再递增
                // ctx_omni->wav_turn_base += 1000;  // 已移到 T2W 线程
            }
            
            continue;  // Skip the rest of the TTS processing
        } else {
            // Clear processed text and continue
            llm_text.clear();
            response.clear();
            continue;
        }
        
        // OLD TTS PROCESSING CODE BELOW (DISABLED)
        // All code below is disabled and replaced by TTS service calls above
        #if 0
        // 准备TTS输入：使用合并后的embedding（hidden_text_merge模式）
        const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
        std::vector<float> tts_condition_embeddings;  // 合并后的embedding
        std::vector<llama_token> input_tokens;  // Fallback: 如果无法生成embedding，使用token IDs
        
        if (has_llm_data) {
            // 步骤1: 使用TTS的emb_text层处理LLM token IDs
            int n_tokens = (int)current_chunk_token_ids.size();
            std::vector<float> llm_embeds(n_tokens * tts_n_embd, 0.0f);
            bool emb_text_success = true;
            
            for (int i = 0; i < n_tokens; i++) {
                llama_token token_id = current_chunk_token_ids[i];
                float * emb = llm_embeds.data() + i * tts_n_embd;
                if (!tts_text_embedding_lookup(ctx_omni, token_id, emb, tts_n_embd)) {
                    emb_text_success = false;
                    break;
                }
            }
            
            if (emb_text_success) {
                // 步骤2: 使用projector_semantic投影LLM hidden states
                // 验证hidden states的shape
                
                // 打印前几个hidden state的值用于调试
                if (current_chunk_hidden_states.size() >= 5) {
                }
                
                std::vector<float> projected_hidden(n_tokens * tts_n_embd, 0.0f);
                bool projector_success = tts_projector_semantic(ctx_omni,
                                                                 current_chunk_hidden_states.data(),
                                                                 n_tokens,
                                                                 current_chunk_n_embd,
                                                                 projected_hidden.data(),
                                                                 tts_n_embd);
                
                if (projector_success) {
                    // 打印投影后的前几个值
                    if (projected_hidden.size() >= 5) {
                    }
                    
                    // 步骤3: 归一化projected hidden states
                    normalize_l2_per_token(projected_hidden.data(), n_tokens, tts_n_embd);
                    
                    // 打印归一化后的前几个值
                    if (projected_hidden.size() >= 5) {
                    }
                    
                    // 步骤4: 合并: tts_embeds = llm_embeds + hidden_embeds
                    // 🔧 [安全检查] 防止创建过大的 vector 导致崩溃
                    size_t cond_size = (size_t)n_tokens * tts_n_embd;
                    if (n_tokens <= 0 || n_tokens > 10000 || 
                        tts_n_embd <= 0 || tts_n_embd > 10000 ||
                        cond_size > 100000000) {  // 100M elements max
                        LOG_ERR("TTS: invalid condition size: n_tokens=%d, tts_n_embd=%d, cond_size=%zu\n",
                                n_tokens, tts_n_embd, cond_size);
                        break;  // 跳过这个 chunk
                    }
                    tts_condition_embeddings.resize(cond_size);
                    for (size_t i = 0; i < cond_size; i++) {
                        tts_condition_embeddings[i] = llm_embeds[i] + projected_hidden[i];
                    }
                    
                    // 打印合并后的前几个值
                    if (tts_condition_embeddings.size() >= 5) {
                    }
                    
                    // Save LLM debug data: text, hidden states, and merged embeddings
                    {
                        // Create chunk-specific directory
                        std::string chunk_dir = llm_debug_output_dir + "/chunk_" + std::to_string(chunk_idx);
                        create_dir(chunk_dir);
                        
                        // 1. Save LLM text output
                        std::string text_file = chunk_dir + "/llm_text.txt";
                        FILE *f_text = fopen(text_file.c_str(), "w");
                        if (f_text) {
                            fprintf(f_text, "%s", response.c_str());
                            fclose(f_text);
                        }
                        
                        // 2. Save LLM token IDs
                        std::string token_ids_file = chunk_dir + "/llm_token_ids.txt";
                        FILE *f_tokens = fopen(token_ids_file.c_str(), "w");
                        if (f_tokens) {
                            fprintf(f_tokens, "Token IDs (%zu):\n", current_chunk_token_ids.size());
                            for (size_t i = 0; i < current_chunk_token_ids.size(); ++i) {
                                fprintf(f_tokens, "%d", current_chunk_token_ids[i]);
                                if (i < current_chunk_token_ids.size() - 1) fprintf(f_tokens, " ");
                            }
                            fprintf(f_tokens, "\n");
                            fclose(f_tokens);
                        }
                        
                        // 3. Save LLM hidden states (binary format for precision)
                        std::string hidden_file = chunk_dir + "/llm_hidden_states.bin";
                        FILE *f_hidden = fopen(hidden_file.c_str(), "wb");
                        if (f_hidden) {
                            // Write header: n_tokens, n_embd
                            int32_t header[2] = {n_tokens, current_chunk_n_embd};
                            fwrite(header, sizeof(int32_t), 2, f_hidden);
                            // Write hidden states data
                            fwrite(current_chunk_hidden_states.data(), sizeof(float), current_chunk_hidden_states.size(), f_hidden);
                            fclose(f_hidden);
                        }
                        
                        // 4. Save LLM hidden states as text (for easy inspection)
                        std::string hidden_txt_file = chunk_dir + "/llm_hidden_states.txt";
                        FILE *f_hidden_txt = fopen(hidden_txt_file.c_str(), "w");
                        if (f_hidden_txt) {
                            fprintf(f_hidden_txt, "Hidden States (shape: [%d, %d]):\n", n_tokens, current_chunk_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_hidden_txt, "Token %d: ", i);
                                for (int j = 0; j < current_chunk_n_embd; ++j) {
                                    fprintf(f_hidden_txt, "%.6f", current_chunk_hidden_states[i * current_chunk_n_embd + j]);
                                    if (j < current_chunk_n_embd - 1) fprintf(f_hidden_txt, " ");
                                }
                                fprintf(f_hidden_txt, "\n");
                            }
                            fclose(f_hidden_txt);
                        }
                        
                        // 5. Save merged embeddings (binary format)
                        std::string merged_file = chunk_dir + "/merged_embeddings.bin";
                        FILE *f_merged = fopen(merged_file.c_str(), "wb");
                        if (f_merged) {
                            // Write header: n_tokens, tts_n_embd
                            int32_t header[2] = {n_tokens, tts_n_embd};
                            fwrite(header, sizeof(int32_t), 2, f_merged);
                            // Write merged embeddings data
                            fwrite(tts_condition_embeddings.data(), sizeof(float), tts_condition_embeddings.size(), f_merged);
                            fclose(f_merged);
                        }
                        
                        // 6. Save merged embeddings as text (for easy inspection)
                        std::string merged_txt_file = chunk_dir + "/merged_embeddings.txt";
                        FILE *f_merged_txt = fopen(merged_txt_file.c_str(), "w");
                        if (f_merged_txt) {
                            fprintf(f_merged_txt, "Merged Embeddings (shape: [%d, %d]):\n", n_tokens, tts_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_merged_txt, "Token %d: ", i);
                                for (int j = 0; j < tts_n_embd; ++j) {
                                    fprintf(f_merged_txt, "%.6f", tts_condition_embeddings[i * tts_n_embd + j]);
                                    if (j < tts_n_embd - 1) fprintf(f_merged_txt, " ");
                                }
                                fprintf(f_merged_txt, "\n");
                            }
                            fclose(f_merged_txt);
                        }
                        
                        // 7. Save intermediate results: llm_embeds and projected_hidden
                        std::string llm_embeds_file = chunk_dir + "/llm_embeds.txt";
                        FILE *f_llm_embeds = fopen(llm_embeds_file.c_str(), "w");
                        if (f_llm_embeds) {
                            fprintf(f_llm_embeds, "LLM Embeddings from emb_text (shape: [%d, %d]):\n", n_tokens, tts_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_llm_embeds, "Token %d: ", i);
                                for (int j = 0; j < tts_n_embd; ++j) {
                                    fprintf(f_llm_embeds, "%.6f", llm_embeds[i * tts_n_embd + j]);
                                    if (j < tts_n_embd - 1) fprintf(f_llm_embeds, " ");
                                }
                                fprintf(f_llm_embeds, "\n");
                            }
                            fclose(f_llm_embeds);
                        }
                        
                        std::string projected_file = chunk_dir + "/projected_hidden.txt";
                        FILE *f_projected = fopen(projected_file.c_str(), "w");
                        if (f_projected) {
                            fprintf(f_projected, "Projected Hidden States (shape: [%d, %d], after normalization):\n", n_tokens, tts_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_projected, "Token %d: ", i);
                                for (int j = 0; j < tts_n_embd; ++j) {
                                    fprintf(f_projected, "%.6f", projected_hidden[i * tts_n_embd + j]);
                                    if (j < tts_n_embd - 1) fprintf(f_projected, " ");
                                }
                                fprintf(f_projected, "\n");
                            }
                            fclose(f_projected);
                        }
                    }
                    
                    // 🔧 [修复] 不在 merge embed 阶段添加 audio_bos
                    // audio_bos 将在 prefill 之前动态添加
                } else {
                    emb_text_success = false;
                }
            }
            
            if (!emb_text_success) {
                // Fallback: 使用token IDs
                input_tokens.insert(input_tokens.end(), current_chunk_token_ids.begin(), current_chunk_token_ids.end());
                input_tokens.push_back(audio_bos_token_id);
            }
        } else {
            // 没有LLM数据，使用text_tokens作为fallback
            input_tokens.insert(input_tokens.end(), text_tokens.begin(), text_tokens.end());
            input_tokens.push_back(audio_bos_token_id);
        }
        
        // 3. Reset TTS KV cache ONLY when starting a completely new round (speek_done was true and we're starting fresh)
        // IMPORTANT: Python's TTSStreamingGenerator maintains past_key_values across chunks:
        //   - First call: past_key_values = None (reset)
        //   - Subsequent chunks: past_key_values = self.past_key_values (continue)
        //   - Only reset on end_of_turn or new round
        // We should NOT clear KV cache for each new chunk from LLM if LLM is still generating
        // Only clear when speek_done was true (indicating a new round)
        fflush(stdout);
        
        // Only reset if we're starting a new round (speek_done was true, meaning previous round finished)
        // AND we have previous state (tts_n_past > 0)
        // This matches Python behavior: reset only on end_of_turn or new round
        bool should_reset = (last_speek_done && ctx_omni->speek_done == false && tts_n_past > 0);
        last_speek_done = ctx_omni->speek_done;
        
        if (should_reset) {
            fflush(stdout);
            // Clear KV cache to start fresh for new round
            llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
            if (mem) {
                llama_memory_seq_rm(mem, 0, 0, -1);
            } else {
            }
            fflush(stdout);
            tts_n_past = 0;
        } else {
            fflush(stdout);
        }
        
        // 4. Evaluate input (使用embedding或token IDs)
        // Python: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
        // Python: condition_length = current_condition.shape[1]
        // Python: pos_ids = torch.arange(self.text_start_pos, self.text_start_pos + condition_length)
        // Python: self.text_start_pos += condition_length + len(chunk_generated_tokens)
        if (!tts_condition_embeddings.empty()) {
            // 🔧 [修复] 在 prefill 之前动态添加 audio_bos embedding
            // Python 中 audio_bos 是在 TTS 类内部（TTSStreamingGenerator.generate_with_buffer）添加的
            // 每个 chunk 都会加 audio_bos: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
            std::vector<float> audio_bos_embed(tts_n_embd, 0.0f);
            if (tts_text_embedding_lookup(ctx_omni, audio_bos_token_id, audio_bos_embed.data(), tts_n_embd)) {
                // Append audio_bos to tts_condition_embeddings
                tts_condition_embeddings.insert(tts_condition_embeddings.end(), 
                                                audio_bos_embed.begin(), audio_bos_embed.end());
                print_with_timestamp("TTS: 在 prefill 前添加 audio_bos (chunk_idx=%d, new_size=%zu)\n", 
                                    chunk_idx, tts_condition_embeddings.size() / tts_n_embd);
            } else {
                LOG_ERR("TTS: failed to get audio_bos embedding for prefill\n");
            }
            
            // 使用合并后的embedding作为输入（正确的实现方式）
            int condition_length = (int)(tts_condition_embeddings.size() / tts_n_embd);
            fflush(stdout);
            
            // 使用prefill_emb_with_hidden类似的逻辑，但针对TTS模型
            // Python: prefill时，position_ids从text_start_pos开始，到text_start_pos + condition_length
            // C++: batch.pos[j] = tts_n_past + j，其中tts_n_past对应text_start_pos
            int n_pos = condition_length;
            int text_start_pos_before = tts_n_past;  // 保存prefill前的text_start_pos
            if (!prefill_with_emb_tts(ctx_omni, params, tts_condition_embeddings.data(), n_pos, params->n_batch, &tts_n_past)) {
                LOG_ERR("Failed to evaluate TTS input embeddings\n");
                // Clear the processed text to prevent infinite loop
                llm_text.clear();
                response.clear();
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                // 🔧 [多轮对话修复] 清理 TTS 累积状态
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->clear_tts_history();
                ctx_omni->tts_condition_saved = false;
                fflush(stdout);
                continue;
            }
                int condition_length_processed = tts_n_past - text_start_pos_before;
        } else {
            // Fallback: 使用token IDs作为输入
            fflush(stdout);
            fflush(stdout);
            if (!eval_tokens_tts(ctx_omni, params, input_tokens, params->n_batch, &tts_n_past)) {
                LOG_ERR("Failed to evaluate TTS input tokens\n");
                // Clear the processed text to prevent infinite loop
                llm_text.clear();
                response.clear();
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                // 🔧 [多轮对话修复] 清理 TTS 累积状态
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->clear_tts_history();
                ctx_omni->tts_condition_saved = false;
                fflush(stdout);
                continue;
            }
        }
        
        // 4. Generate audio tokens using TTS model
        // Following Python flow: decode 1 token at a time, accumulate to buffer, yield when buffer reaches 25 tokens
        audio_tokens.clear();
        bool audio_gen_finish = false;
        int audio_token_count = 0;
        
        // Limit audio tokens per chunk: 25 tokens per chunk (each chunk corresponds to ~10 LLM tokens)
        // 每一轮的限制：LLM生成10个token → TTS生成25个token
        // 接下来LLM再生成10个token → TTS再生成25个token，以此类推
        int text_token_count = (int)text_tokens.size();
        // Fixed at 25 tokens per chunk (matching Python's audio_token_chunk_size=25)
        int max_audio_tokens_for_text = 25;
        
        // Buffer for accumulating audio tokens (yield when reaching 25 tokens, matching Python chunk_size=25)
        const int audio_token_chunk_size = 25;  // Yield size matching Python
        std::vector<llama_token> audio_token_buffer;
        
        // 🔧 [差异3修复] 当前 chunk 的 tokens，用于 repetition penalty
        std::vector<llama_token> chunk_generated_tokens_tts;
        
        // Generate audio tokens one by one (matching Python decode flow)
        while (audio_token_count < max_audio_tokens_for_text && !audio_gen_finish && !ctx_omni->speek_done) {
            fflush(stdout);
            
            // Decode 1 audio token at a time (matching Python: each decode generates 1 token)
            // 🔧 [差异2&3修复] 传入：
            // - all_audio_tokens: 用于判断 is_first_token_overall
            // - chunk_generated_tokens_tts: 用于 repetition penalty（只用当前 chunk 的 tokens）
            // - audio_token_count: token_index_in_chunk，用于判断 is_chunk_first_token
            // - force_no_eos: false（这个路径已有 25 tokens 的限制，不需要额外阻止 EOS）
            llama_token audio_token = sample_tts_token_simplex(ctx_omni->ctx_tts_sampler, ctx_omni, params, &tts_n_past, &all_audio_tokens, &chunk_generated_tokens_tts, audio_token_count, false);
            fflush(stdout);
            
            audio_token_buffer.push_back(audio_token);
            audio_tokens.push_back(audio_token);
            all_audio_tokens.push_back(audio_token);
            chunk_generated_tokens_tts.push_back(audio_token);  // 🔧 [差异3修复]
            audio_token_count++;
            
            // Check for end of audio generation
            bool is_audio = is_audio_token(audio_token, audio_bos_token_id, num_audio_tokens);
            int relative_idx = audio_token - audio_bos_token_id;
            fflush(stdout);
            
            // Check for audio EOS token (relative index 6561, absolute 158248)
            // Note: EOS token should only end audio generation for current chunk, not set speek_done
            // speek_done should only be set when llm_finish is true
            if (audio_token == audio_eos_token_id || relative_idx == 6561) {
                fflush(stdout);
                audio_gen_finish = true;
                // Only set tts_finish if LLM has also finished, otherwise continue to next chunk
                if (llm_finish) {
                    tts_finish = true;
                }
                break;
            }
            
            // Yield when buffer reaches chunk_size (25 tokens), matching Python yield logic
            if (audio_token_buffer.size() >= audio_token_chunk_size) {
                fflush(stdout);
                
                // Push audio tokens to T2W queue for token2wav processing
                if (ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_generation = audio_generation;
                    t2w_out->audio_tokens = audio_token_buffer;  // Copy the 25 tokens
                    t2w_out->is_final = false;  // Not final, more chunks may come
                    t2w_out->round_idx = ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                    
                    {
                        std::unique_lock<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        // Check if queue has space
                        while (ctx_omni->t2w_thread_info->queue.size() >= ctx_omni->t2w_thread_info->MAX_QUEUE_SIZE) {
                            // Wait for space in queue (with timeout to avoid deadlock)
                            lock.unlock();
                            std::this_thread::sleep_for(std::chrono::milliseconds(10));
                            lock.lock();
                        }
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                }
                
                // Yield this chunk (create unit_buffer and save)
                // Note: In Python, each yield creates a chunk, but here we create one buffer per 25-token chunk
                struct unit_buffer *res = new unit_buffer();
                res->text = response;
                res->unit_n_past = ctx_omni->n_past;
                res->completed = false;  // Not completed yet, more tokens may come
                
                // TODO: Convert audio tokens to audio waveform
                // For now, create a placeholder buffer
                res->buffer.resize(audio_token_chunk_size * 100);  // Placeholder size
                
                if (!res->buffer.empty()) {
                    // 读写使用 mutex 保护
                    std::unique_lock<std::mutex> lock(buffer_mutex);
                    ctx_omni->omni_output->output.push_back(res);
                    ctx_omni->omni_output->idx += 1;
                } else {
                    delete res;
                }
                
                // Clear buffer after yield, matching Python behavior
                audio_token_buffer.clear();
            }
        }
        
        // If we exited the loop because we reached max_audio_tokens_for_text (25 tokens per chunk),
        // mark audio_gen_finish as true to indicate this chunk is complete
        // This allows the next iteration to process the next chunk from LLM (if LLM is still generating)
        if (!audio_gen_finish && audio_token_count >= max_audio_tokens_for_text && !ctx_omni->speek_done) {
            fflush(stdout);
            audio_gen_finish = true;
        }
        fflush(stdout);
        
        // Save audio tokens to file for debugging/analysis
        // Note: Save relative indices (0-6561) for token2wav compatibility
        if (!audio_tokens.empty()) {
            // Always save to fixed output directory
            const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
            std::string token_file = tts_output_dir + "/tts_audio_tokens_chunk_" + std::to_string(chunk_idx) + ".txt";
            FILE *f = fopen(token_file.c_str(), "w");
            if (f) {
                fprintf(f, "Text: %s\n", response.c_str());
                fprintf(f, "Audio tokens (%zu) [relative_index]:\n", audio_tokens.size());
                for (size_t i = 0; i < audio_tokens.size(); ++i) {
                    int absolute_id = audio_tokens[i];
                    int relative_idx = absolute_id - audio_bos_token_id;
                    // Verify token is in valid range
                    if (absolute_id < audio_bos_token_id || relative_idx >= 6562) {
                        LOG_ERR("TTS: WARNING - token %d (relative_idx=%d) is outside valid range [%d, %d)\n", 
                                absolute_id, relative_idx, audio_bos_token_id, audio_bos_token_id + 6562);
                        // Still save relative index, but mark as invalid
                        relative_idx = -1;  // Mark as invalid
                    }
                    // Save relative index only (for token2wav compatibility)
                    fprintf(f, "%d", relative_idx);
                    if (i < audio_tokens.size() - 1) fprintf(f, ",");
                }
                fprintf(f, "\n");
                fclose(f);
            } else {
                LOG_ERR("Failed to open file for writing: %s\n", token_file.c_str());
            }
        }
        
        // Create final unit_buffer for remaining tokens in buffer (if any)
        if (!audio_token_buffer.empty()) {
            // Push remaining tokens to T2W queue (final chunk)
            if (ctx_omni->t2w_thread_info) {
                T2WOut *t2w_out = new T2WOut();
                t2w_out->audio_generation = audio_generation;
                t2w_out->audio_tokens = audio_token_buffer;  // Copy remaining tokens
                t2w_out->is_final = (audio_gen_finish || llm_finish);  // Mark as final if generation finished
                t2w_out->round_idx = ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                
                {
                    std::unique_lock<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    // Check if queue has space
                    while (ctx_omni->t2w_thread_info->queue.size() >= ctx_omni->t2w_thread_info->MAX_QUEUE_SIZE) {
                        lock.unlock();
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        lock.lock();
                    }
                    ctx_omni->t2w_thread_info->queue.push(t2w_out);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
            }
            
            struct unit_buffer *res = new unit_buffer();
            res->text = response;
            res->unit_n_past = ctx_omni->n_past;
            res->completed = (audio_gen_finish || llm_finish);
            
            // TODO: Convert audio tokens to audio waveform
            res->buffer.resize(audio_token_buffer.size() * 100);  // Placeholder size
            
            if (!res->buffer.empty()) {
                // 读写使用 mutex 保护
                std::unique_lock<std::mutex> lock(buffer_mutex);
                ctx_omni->omni_output->output.push_back(res);
                ctx_omni->omni_output->idx += 1;
            } else {
                delete res;
            }
        }
        
        // Clear processed text after generating audio tokens for this chunk
        // This ensures we wait for new text in the next iteration instead of reprocessing the same text
        // Python: self.text_start_pos += condition_length + len(chunk_generated_tokens)
        // C++: tts_n_past is already updated during prefill (condition_length) and decode (len(chunk_generated_tokens))
        // So tts_n_past already equals text_start_pos after this chunk
        int condition_length_final = (int)(tts_condition_embeddings.empty() ? input_tokens.size() : (tts_condition_embeddings.size() / tts_n_embd));
        int chunk_generated_tokens_count = (int)audio_tokens.size();
        fflush(stdout);
        
        llm_text.clear();
        response.clear();
        ++chunk_idx;
        
        if (ctx_omni->speek_done) {
            // 可能是外部强行打断了，清除内部所有状态
            printf("speek done setted by outside, clear all internal states\n");
            tts_finish = true;
            // Reset TTS model state by clearing KV cache
            // Note: This might need llama_kv_cache_clear or similar function
            tts_n_past = 0;
        }
        
        // Only finish and set speek_done when BOTH LLM and TTS have finished
        // If only audio_gen_finish is true but llm_finish is false, continue to next chunk
        if (llm_finish && (tts_finish || audio_gen_finish)) {
            // Save all collected audio tokens to a summary file
            if (!all_audio_tokens.empty()) {
                // Always save to fixed output directory
                // Note: Save relative indices (0-6561) for token2wav compatibility
                const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
                std::string summary_file = tts_output_dir + "/tts_all_audio_tokens_summary.txt";
                FILE *f = fopen(summary_file.c_str(), "w");
                if (f) {
                    fprintf(f, "Total audio tokens: %zu\n", all_audio_tokens.size());
                    fprintf(f, "Audio token range: relative [0, %d) (absolute [%d, %d))\n", 
                            6562, audio_bos_token_id, audio_bos_token_id + 6562);
                    fprintf(f, "Audio tokens [relative_index]:\n");
                    int invalid_count = 0;
                    for (size_t i = 0; i < all_audio_tokens.size(); ++i) {
                        int absolute_id = all_audio_tokens[i];
                        int relative_idx = absolute_id - audio_bos_token_id;
                        // Verify token is in valid range
                        if (absolute_id < audio_bos_token_id || relative_idx >= 6562 || relative_idx < 0) {
                            LOG_ERR("TTS: WARNING - token %d (relative_idx=%d) is outside valid range [%d, %d)\n", 
                                    absolute_id, relative_idx, audio_bos_token_id, audio_bos_token_id + 6562);
                            relative_idx = -1;  // Mark as invalid
                            invalid_count++;
                        }
                        // Save relative index only (for token2wav compatibility)
                        fprintf(f, "%d", relative_idx);
                        if (i < all_audio_tokens.size() - 1) {
                            if ((i + 1) % 20 == 0) fprintf(f, "\n");
                            else fprintf(f, " ");
                        }
                    }
                    fprintf(f, "\n");
                    if (invalid_count > 0) {
                        fprintf(f, "WARNING: Found %d tokens outside valid range [%d, %d)\n", 
                                invalid_count, audio_bos_token_id, audio_bos_token_id + 6562);
                    }
                    fclose(f);
                    fflush(stdout);
                } else {
                    LOG_ERR("Failed to open summary file for writing: %s\n", summary_file.c_str());
                }
            }
            
            // 🔧 [与 Python 流式双工对齐] 发送 is_final=true 到 T2W 队列，flush 剩余 buffer
            // Python: is_last_chunk=True 时会 flush 所有剩余 tokens
            // T2W 端 buffer 已经累积了所有 tokens，这里只是通知它 flush
            if (ctx_omni->t2w_thread_info && !all_audio_tokens.empty()) {
                T2WOut *t2w_out = new T2WOut();
                t2w_out->audio_generation = audio_generation;
                t2w_out->audio_tokens.clear();  // 空tokens，只是通知final
                t2w_out->is_final = true;
                t2w_out->round_idx = ctx_omni->simplex_round_idx;  // 🔧 传递轮次索引
                
                {
                    std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    ctx_omni->t2w_thread_info->queue.push(t2w_out);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
            }
            
            // 旧代码（已禁用，改用T2W线程处理）
            /*
            if (ctx_omni->token2wav_initialized && ctx_omni->token2wav_session && 
                !ctx_omni->token2wav_buffer.empty()) {
                // ... 旧的同步处理代码 ...
            }
            */
            
            // 兼容旧代码的变量定义（避免编译错误）
            bool _unused_final_wav_placeholder = false;
            if (_unused_final_wav_placeholder && ctx_omni->token2wav_initialized && ctx_omni->token2wav_session && 
                !ctx_omni->token2wav_buffer.empty()) {
                std::vector<float> final_wav;
                if (ctx_omni->token2wav_session->feed_window(ctx_omni->token2wav_buffer, true, final_wav)) {
                    if (!final_wav.empty()) {
                        const int sample_rate = omni::flow::Token2Wav::kSampleRate;
                        std::string wav_path = tts_wav_output_dir + "/wav_" + 
                                               std::to_string(ctx_omni->token2wav_wav_idx) + ".wav";
                        
                        // Convert float to int16 and write WAV
                        const int16_t num_channels = 1;
                        const int16_t bits_per_sample = 16;
                        const int16_t block_align = num_channels * (bits_per_sample / 8);
                        const int32_t byte_rate = sample_rate * block_align;
                        
                        std::vector<int16_t> pcm(final_wav.size());
                        for (size_t i = 0; i < final_wav.size(); ++i) {
                            float x = final_wav[i];
                            if (!std::isfinite(x)) x = 0.0f;
                            x = std::max(-1.0f, std::min(1.0f, x));
                            float y = x * 32767.0f;
                            if (y >= 32767.0f) pcm[i] = 32767;
                            else if (y <= -32768.0f) pcm[i] = -32768;
                            else pcm[i] = (int16_t)y;
                        }
                        
                        uint32_t data_bytes = (uint32_t)(pcm.size() * sizeof(int16_t));
                        uint32_t riff_size = 36u + data_bytes;
                        
                        FILE* f_wav = fopen(wav_path.c_str(), "wb");
                        if (f_wav) {
                            fwrite("RIFF", 1, 4, f_wav);
                            fwrite(&riff_size, 4, 1, f_wav);
                            fwrite("WAVE", 1, 4, f_wav);
                            fwrite("fmt ", 1, 4, f_wav);
                            uint32_t fmt_size = 16;
                            uint16_t audio_format = 1;
                            fwrite(&fmt_size, 4, 1, f_wav);
                            fwrite(&audio_format, 2, 1, f_wav);
                            fwrite(&num_channels, 2, 1, f_wav);
                            fwrite(&sample_rate, 4, 1, f_wav);
                            fwrite(&byte_rate, 4, 1, f_wav);
                            fwrite(&block_align, 2, 1, f_wav);
                            fwrite(&bits_per_sample, 2, 1, f_wav);
                            fwrite("data", 1, 4, f_wav);
                            fwrite(&data_bytes, 4, 1, f_wav);
                            fwrite(pcm.data(), 1, data_bytes, f_wav);
                            fclose(f_wav);
                        }
                        ctx_omni->token2wav_wav_idx++;
                    }
                }
                
                // Reset buffer for next round (re-initialize with 3 silence tokens)
                ctx_omni->token2wav_buffer.clear();
                ctx_omni->token2wav_buffer = {4218, 4218, 4218};
                ctx_omni->token2wav_wav_idx = 0;
            }
            
            tts_finish = false;
            chunk_idx = 0;
            llm_finish = false;
            tts_n_past = 0;  // Reset TTS model state
            audio_tokens.clear();
            all_audio_tokens.clear();  // Clear for next round
            printf("\ntts finished\n");

            ctx_omni->set_speech_done(true);
            ctx_omni->warmup_done = true;  // 第一轮对话结束，后续 prefill 需要等待
        } else if (audio_gen_finish && !llm_finish) {
            // Current chunk finished (either reached 25 tokens or EOS token) but LLM is still generating
            // Reset audio_gen_finish to allow processing next chunk from LLM
            // This ensures: LLM生成10个token → TTS生成25个token → LLM再生成10个token → TTS再生成25个token
            fflush(stdout);
            audio_gen_finish = false;  // Reset for next chunk
            // Note: llm_text and response are already cleared above, so we'll wait for next chunk in the next iteration
        }
        #endif  // End of disabled old TTS processing code
    }
}

// ======================= Python Token2Wav 服务管理函数 =======================

// 启动 Python Token2Wav 服务进程
static bool start_python_t2w_service(struct omni_context * ctx_omni) {
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
    if (ctx_omni->python_t2w_initialized) {
        return true;  // 已经启动
    }
    
    // 构建 Python 脚本路径
    std::string script_path = ctx_omni->python_t2w_script_dir + "/token2wav_service.py";
    
    // 检查脚本是否存在
    FILE* check = fopen(script_path.c_str(), "r");
    if (!check) {
        LOG_ERR("Python T2W: 脚本不存在: %s\n", script_path.c_str());
        return false;
    }
    fclose(check);
    
    print_with_timestamp("Python T2W: 启动服务进程 %s\n", script_path.c_str());
    
    // 创建管道
#ifdef _WIN32
    // Windows: use CreateProcess with pipes for bidirectional communication
    SECURITY_ATTRIBUTES sa;
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = NULL;
    
    HANDLE hStdinRead, hStdinWrite, hStdoutRead, hStdoutWrite;
    
    if (!CreatePipe(&hStdinRead, &hStdinWrite, &sa, 0)) {
        LOG_ERR("Python T2W: CreatePipe (stdin) 失败\n");
        return false;
    }
    SetHandleInformation(hStdinWrite, HANDLE_FLAG_INHERIT, 0);
    
    if (!CreatePipe(&hStdoutRead, &hStdoutWrite, &sa, 0)) {
        LOG_ERR("Python T2W: CreatePipe (stdout) 失败\n");
        CloseHandle(hStdinRead);
        CloseHandle(hStdinWrite);
        return false;
    }
    SetHandleInformation(hStdoutRead, HANDLE_FLAG_INHERIT, 0);
    
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.hStdInput = hStdinRead;
    si.hStdOutput = hStdoutWrite;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.dwFlags |= STARTF_USESTDHANDLES;
    
    ZeroMemory(&pi, sizeof(pi));
    
    // Set environment if needed
    if (!ctx_omni->python_t2w_gpu_id.empty()) {
        _putenv_s("CUDA_VISIBLE_DEVICES", ctx_omni->python_t2w_gpu_id.c_str());
    }
    
    std::string win_cmd = "python \"" + script_path + "\"";
    char cmd_buf[2048];
    strncpy(cmd_buf, win_cmd.c_str(), sizeof(cmd_buf) - 1);
    cmd_buf[sizeof(cmd_buf) - 1] = '\0';
    
    if (!CreateProcessA(NULL, cmd_buf, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
        LOG_ERR("Python T2W: CreateProcess 失败, error=%lu\n", GetLastError());
        CloseHandle(hStdinRead);
        CloseHandle(hStdinWrite);
        CloseHandle(hStdoutRead);
        CloseHandle(hStdoutWrite);
        return false;
    }
    
    CloseHandle(hStdinRead);
    CloseHandle(hStdoutWrite);
    CloseHandle(pi.hThread);
    
    ctx_omni->python_t2w_pid = (int)(intptr_t)pi.hProcess;
    
    // Convert HANDLEs to FILE*
    int stdin_fd = _open_osfhandle((intptr_t)hStdinWrite, 0);
    int stdout_fd = _open_osfhandle((intptr_t)hStdoutRead, 0);
    
    if (stdin_fd < 0 || stdout_fd < 0) {
        LOG_ERR("Python T2W: _open_osfhandle 失败\n");
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hProcess);
        return false;
    }
    
    ctx_omni->python_t2w_stdin = _fdopen(stdin_fd, "w");
    ctx_omni->python_t2w_stdout = _fdopen(stdout_fd, "r");
    
#else
    // POSIX implementation using fork/pipe
    int stdin_pipe[2];
    int stdout_pipe[2];
    
    if (pipe(stdin_pipe) != 0 || pipe(stdout_pipe) != 0) {
        LOG_ERR("Python T2W: 创建管道失败\n");
        return false;
    }
    
    pid_t pid = fork();
    if (pid < 0) {
        LOG_ERR("Python T2W: fork 失败\n");
        return false;
    }
    
    if (pid == 0) {
        // 子进程
        close(stdin_pipe[1]);   // 关闭写端
        close(stdout_pipe[0]);  // 关闭读端
        
        dup2(stdin_pipe[0], STDIN_FILENO);
        dup2(stdout_pipe[1], STDOUT_FILENO);
        
        close(stdin_pipe[0]);
        close(stdout_pipe[1]);
        
        // 🔧 设置 CUDA_VISIBLE_DEVICES 环境变量（必须在 import torch 之前）
        // 这样 Python 子进程只能看到指定的 GPU
        if (!ctx_omni->python_t2w_gpu_id.empty()) {
            setenv("CUDA_VISIBLE_DEVICES", ctx_omni->python_t2w_gpu_id.c_str(), 1);
        }
        
        // 执行 Python 脚本 (使用 conda Python)
        execlp("python3", "python3", script_path.c_str(), (char*)NULL);
        
        // 如果 execlp 失败
        _exit(1);
    }
    
    // 父进程
    close(stdin_pipe[0]);   // 关闭读端
    close(stdout_pipe[1]);  // 关闭写端
    
    ctx_omni->python_t2w_pid = pid;
    ctx_omni->python_t2w_stdin = fdopen(stdin_pipe[1], "w");
    ctx_omni->python_t2w_stdout = fdopen(stdout_pipe[0], "r");
#endif
    
    if (!ctx_omni->python_t2w_stdin || !ctx_omni->python_t2w_stdout) {
        LOG_ERR("Python T2W: fdopen 失败\n");
        stop_python_t2w_service(ctx_omni);
        return false;
    }
    
    // 设置为行缓冲
    setvbuf(ctx_omni->python_t2w_stdin, NULL, _IOLBF, 0);
    setvbuf(ctx_omni->python_t2w_stdout, NULL, _IOLBF, 0);
    
    // 等待服务就绪
    char buffer[4096];
    if (fgets(buffer, sizeof(buffer), ctx_omni->python_t2w_stdout)) {
        print_with_timestamp("Python T2W: 服务响应: %s", buffer);
        // 检查是否就绪
        if (strstr(buffer, "\"status\":\"ready\"") || strstr(buffer, "\"status\": \"ready\"")) {
            ctx_omni->python_t2w_initialized = true;
            print_with_timestamp("Python T2W: 服务就绪\n");
            return true;
        }
    }
    
    LOG_ERR("Python T2W: 服务未能正常启动\n");
    stop_python_t2w_service(ctx_omni);
    return false;
#else
    (void) ctx_omni;
    LOG_WRN("Python T2W: subprocess service is not supported on mobile platforms (Android/iOS)\n");
    return false;
#endif // !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
}

// 停止 Python Token2Wav 服务进程
static void stop_python_t2w_service(struct omni_context * ctx_omni) {
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
    if (ctx_omni->python_t2w_stdin) {
        // 发送退出命令
        fprintf(ctx_omni->python_t2w_stdin, "{\"cmd\":\"quit\"}\n");
        fflush(ctx_omni->python_t2w_stdin);
        fclose(ctx_omni->python_t2w_stdin);
        ctx_omni->python_t2w_stdin = nullptr;
    }
    
    if (ctx_omni->python_t2w_stdout) {
        fclose(ctx_omni->python_t2w_stdout);
        ctx_omni->python_t2w_stdout = nullptr;
    }
    
    if (ctx_omni->python_t2w_pid > 0) {
        // 等待子进程退出
#ifdef _WIN32
        HANDLE hProcess = (HANDLE)(intptr_t)ctx_omni->python_t2w_pid;
        // Wait briefly for process to exit gracefully
        if (WaitForSingleObject(hProcess, 500) == WAIT_TIMEOUT) {
            // Force terminate if still running
            TerminateProcess(hProcess, 1);
            WaitForSingleObject(hProcess, 1000);
        }
        CloseHandle(hProcess);
#else
        int status;
        waitpid(ctx_omni->python_t2w_pid, &status, WNOHANG);
        
        // 如果还没退出，发送 SIGTERM
        if (kill(ctx_omni->python_t2w_pid, 0) == 0) {
            kill(ctx_omni->python_t2w_pid, SIGTERM);
            usleep(100000);  // 等待 100ms
            
            // 如果还没退出，发送 SIGKILL
            if (kill(ctx_omni->python_t2w_pid, 0) == 0) {
                kill(ctx_omni->python_t2w_pid, SIGKILL);
            }
        }
        
        waitpid(ctx_omni->python_t2w_pid, &status, 0);
#endif
        ctx_omni->python_t2w_pid = -1;
    }
    
    ctx_omni->python_t2w_initialized = false;
    print_with_timestamp("Python T2W: 服务已停止\n");
#else
    (void) ctx_omni;
#endif // !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
}

#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
// 发送命令到 Python 服务并获取响应
static bool send_python_t2w_command(struct omni_context * ctx_omni, const std::string& cmd_json, std::string& response) {
    if (!ctx_omni->python_t2w_initialized || !ctx_omni->python_t2w_stdin || !ctx_omni->python_t2w_stdout) {
        return false;
    }
    
    // 发送命令
    fprintf(ctx_omni->python_t2w_stdin, "%s\n", cmd_json.c_str());
    fflush(ctx_omni->python_t2w_stdin);
    
    // 读取响应
    char buffer[8192];
    if (fgets(buffer, sizeof(buffer), ctx_omni->python_t2w_stdout)) {
        response = buffer;
        // 去掉末尾换行
        while (!response.empty() && (response.back() == '\n' || response.back() == '\r')) {
            response.pop_back();
        }
        return true;
    }
    
    return false;
}

// 初始化 Python Token2Wav 模型
static bool init_python_t2w_model(struct omni_context * ctx_omni, const std::string& device) {
    if (!ctx_omni->python_t2w_initialized) {
        if (!start_python_t2w_service(ctx_omni)) {
            return false;
        }
    }
    
    // 🔧 设备格式转换: "gpu:0" -> "cuda:0", "gpu" -> "cuda:0", "cpu" -> "cpu"
    // 由于 CUDA_VISIBLE_DEVICES 已经在 fork 时设置，Python 只能看到一张卡，所以始终使用 cuda:0
    std::string python_device = "cuda:0";
    if (device.find("cpu") != std::string::npos) {
        python_device = "cpu";
    }
    
    // 发送 init 命令
    // 🔧 使用 float16 以节省显存（已在 token2wav_service.py 中修复 dtype bug）
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), 
             "{\"cmd\":\"init\",\"model_dir\":\"%s\",\"device\":\"%s\",\"float16\":true,\"n_timesteps\":5}",
             ctx_omni->python_t2w_model_dir.c_str(), python_device.c_str());
    
    std::string response;
    if (!send_python_t2w_command(ctx_omni, cmd, response)) {
        LOG_ERR("Python T2W: init 命令发送失败\n");
        return false;
    }
    
    print_with_timestamp("Python T2W init 响应: %s\n", response.c_str());
    return response.find("\"status\":\"ok\"") != std::string::npos || 
           response.find("\"status\": \"ok\"") != std::string::npos;
}

// 设置参考音频
static bool set_python_t2w_ref_audio(struct omni_context * ctx_omni, const std::string& ref_audio_path) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "{\"cmd\":\"set_ref_audio\",\"ref_audio_path\":\"%s\"}", ref_audio_path.c_str());
    
    std::string response;
    if (!send_python_t2w_command(ctx_omni, cmd, response)) {
        LOG_ERR("Python T2W: set_ref_audio 命令发送失败\n");
        return false;
    }
    
    print_with_timestamp("Python T2W set_ref_audio 响应: %s\n", response.c_str());
    return response.find("\"status\":\"ok\"") != std::string::npos ||
           response.find("\"status\": \"ok\"") != std::string::npos;
}

// 处理 tokens 并生成 WAV
static bool process_python_t2w_tokens(struct omni_context * ctx_omni, 
                                const std::vector<int32_t>& tokens, 
                                bool last_chunk, 
                                const std::string& output_path,
                                double& inference_time_ms,
                                double& audio_duration) {
    // 构建 tokens JSON 数组
    std::string tokens_json = "[";
    for (size_t i = 0; i < tokens.size(); i++) {
        if (i > 0) tokens_json += ",";
        tokens_json += std::to_string(tokens[i]);
    }
    tokens_json += "]";
    
    char cmd[8192];
    snprintf(cmd, sizeof(cmd), 
             "{\"cmd\":\"process\",\"tokens\":%s,\"last_chunk\":%s,\"output_path\":\"%s\"}",
             tokens_json.c_str(), 
             last_chunk ? "true" : "false",
             output_path.c_str());
    
    std::string response;
    if (!send_python_t2w_command(ctx_omni, cmd, response)) {
        LOG_ERR("Python T2W: process 命令发送失败\n");
        return false;
    }
    
    // 解析响应中的时间信息
    // 简单解析，不使用 JSON 库
    size_t pos = response.find("\"inference_time_ms\":");
    if (pos != std::string::npos) {
        inference_time_ms = atof(response.c_str() + pos + 20);
    }
    pos = response.find("\"audio_duration\":");
    if (pos != std::string::npos) {
        audio_duration = atof(response.c_str() + pos + 17);
    }
    
    return response.find("\"status\":\"ok\"") != std::string::npos ||
           response.find("\"status\": \"ok\"") != std::string::npos;
}

// 重置 Python T2W 缓存
static bool reset_python_t2w_cache(struct omni_context * ctx_omni) {
    std::string response;
    if (!send_python_t2w_command(ctx_omni, "{\"cmd\":\"reset\"}", response)) {
        LOG_ERR("Python T2W: reset 命令发送失败\n");
        return false;
    }
    return response.find("\"status\":\"ok\"") != std::string::npos ||
           response.find("\"status\": \"ok\"") != std::string::npos;
}

// ======================= Token2Wav 线程函数 =======================

// Python Token2Wav thread function
void t2w_thread_func_python(struct omni_context * ctx_omni, common_params *params) {
    print_with_timestamp("T2W thread (Python) started\n");
    fflush(stdout);
    
    auto& queue = ctx_omni->t2w_thread_info->queue;
    auto& mtx = ctx_omni->t2w_thread_info->mtx;
    auto& cv = ctx_omni->t2w_thread_info->cv;
    
    // Token2Wav sliding window parameters
    constexpr int32_t CHUNK_SIZE = 25;      // Main chunk size (25 tokens = 1s audio)
    constexpr int32_t PRE_LOOKAHEAD = 3;    // Lookahead for overlap
    constexpr int32_t WINDOW_SIZE = CHUNK_SIZE + PRE_LOOKAHEAD;  // 28
    
    // Buffer to accumulate tokens (for sliding window)
    std::vector<int32_t> token_buffer = {4218, 4218, 4218};
    
    // 使用可配置的 base_output_dir
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    
    // Helper function to get round-specific output directory
    auto get_wav_output_dir = [&]() -> std::string {
        if (!ctx_omni->duplex_mode) {
            char round_dir[512];
            snprintf(round_dir, sizeof(round_dir), "%s/round_%03d/tts_wav", 
                     base_output_dir.c_str(), ctx_omni->simplex_round_idx);
            return std::string(round_dir);
        } else {
            return base_output_dir + "/tts_wav";
        }
    };
    
    int last_round_idx = ctx_omni->simplex_round_idx;
    std::string tts_wav_output_dir = get_wav_output_dir();
    int wav_idx = 0;
    bool has_pending_speech = false;
    bool output_ok = true;
    const int sample_rate = 24000;  // Python Token2Wav 输出采样率
    
    // 确保输出目录存在
    {
        cross_platform_mkdir_p(tts_wav_output_dir);
    }
    
    uint64_t buffered_generation = ctx_omni->audio_generation.load();
    while (ctx_omni->t2w_thread_running) {
        // 检测打断事件
        if (ctx_omni->t2w_barge_reset.exchange(false) ||
            (!ctx_omni->duplex_mode && ctx_omni->break_event.load())) {
            std::lock_guard<std::mutex> lock(mtx);
            if (!ctx_omni->duplex_mode && !ctx_omni->session_stop_event.load()) {
                ctx_omni->break_event = false;
            }
            token_buffer = {4218, 4218, 4218};
            has_pending_speech = false;
            output_ok = true;
            wav_idx = 0;
            
            if (!ctx_omni->duplex_mode) {
                ctx_omni->wav_turn_base += 1000;
            }
            
            if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                last_round_idx = ctx_omni->simplex_round_idx;
                tts_wav_output_dir = get_wav_output_dir();
                cross_platform_mkdir_p(tts_wav_output_dir);
            }
            
            // 重置 Python 缓存
            reset_python_t2w_cache(ctx_omni);
            buffered_generation = ctx_omni->audio_generation.load();
            continue;
        }
        
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] {
            return !queue.empty() || !ctx_omni->t2w_thread_running || ctx_omni->t2w_barge_reset.load() ||
                (!ctx_omni->duplex_mode && ctx_omni->break_event.load());
        });
        
        if (!ctx_omni->t2w_thread_running && queue.empty()) {
            break;
        }
        
        if (ctx_omni->t2w_barge_reset.load() ||
            (!ctx_omni->duplex_mode && ctx_omni->break_event.load())) {
            lock.unlock();
            continue;
        }
        
        std::unique_ptr<T2WOut> marker;
        const uint64_t audio_generation = ctx_omni->audio_generation.load();
        if (audio_generation != buffered_generation) {
            buffered_generation = audio_generation;
            token_buffer = {4218, 4218, 4218};
            if (has_pending_speech && ctx_omni->python_t2w_initialized) {
                lock.unlock();
                output_ok = reset_python_t2w_cache(ctx_omni);
                has_pending_speech = false;
                continue;
            }
            has_pending_speech = false;
            output_ok = true;
        }
        if (!queue.empty() && queue.front()->speech_ack) {
            marker.reset(queue.front());
            queue.pop();
            lock.unlock();
            if (!marker->reset_speech || marker->audio_generation != audio_generation ||
                !omni_claim_speech_rollover(ctx_omni, *marker->speech_ack, audio_generation)) {
                omni_complete_speech_marker(ctx_omni, marker->speech_ack, marker->audio_generation, false);
                continue;
            }
        }
        const auto complete_rollover = [&] {
            bool ok = output_ok && omni_audio_current(ctx_omni, audio_generation);
            if (ok) {
                ok = !ctx_omni->python_t2w_initialized || reset_python_t2w_cache(ctx_omni);
                token_buffer = {4218, 4218, 4218};
                has_pending_speech = false;
                output_ok = true;
            }
            omni_complete_speech_marker(ctx_omni, marker->speech_ack, audio_generation, ok);
        };
        if (marker && !has_pending_speech) {
            complete_rollover();
            continue;
        }

        std::vector<llama_token> new_tokens;
        bool is_final = bool(marker);
        bool is_chunk_end = false;
        int received_round_idx = -1;
        while (lock.owns_lock() && !queue.empty() && !queue.front()->speech_ack) {
            T2WOut *t2w_out = queue.front();
            queue.pop();
            if (t2w_out->audio_generation != audio_generation) {
                delete t2w_out;
                continue;
            }
            new_tokens.insert(new_tokens.end(), t2w_out->audio_tokens.begin(), t2w_out->audio_tokens.end());
            is_final = is_final || t2w_out->is_final;
            is_chunk_end = is_chunk_end || t2w_out->is_chunk_end;
            // 🔧 使用最新的 round_idx（最后一个有效的值）
            if (t2w_out->round_idx >= 0) {
                received_round_idx = t2w_out->round_idx;
            }
            delete t2w_out;
        }
        
        if (lock.owns_lock()) {
            lock.unlock();
        }
        
        if (new_tokens.empty() && !is_chunk_end && !is_final) {
            continue;
        }
        
        // 🔧 [通过 T2WOut 传递 round_idx] 使用传入的 round_idx 确定输出目录
        // 这比从 ctx_omni->simplex_round_idx 读取更可靠，避免竞态条件
        if (!ctx_omni->duplex_mode && received_round_idx >= 0 && received_round_idx != last_round_idx) {
            print_with_timestamp("T2W(Python): round_idx 变化 %d -> %d（来自T2WOut），更新输出目录\n",
                                last_round_idx, received_round_idx);
            last_round_idx = received_round_idx;
            tts_wav_output_dir = get_wav_output_dir();
            cross_platform_mkdir_p(tts_wav_output_dir);
            // 重置 wav 索引，因为是新的轮次
            wav_idx = 0;
        }
        
        // Add new tokens to buffer
        token_buffer.insert(token_buffer.end(), new_tokens.begin(), new_tokens.end());
        has_pending_speech |= !new_tokens.empty();
        
        // 检查 Python 服务是否初始化
        if (!ctx_omni->python_t2w_initialized) {
            if (marker) {
                omni_complete_speech_marker(ctx_omni, marker->speech_ack, audio_generation, false);
            }
            continue;
        }
        
        bool need_flush = false;
        size_t min_process_threshold = WINDOW_SIZE;
        
        if (!ctx_omni->duplex_mode) {
            need_flush = is_final || is_chunk_end;
        } else {
            need_flush = is_final;
        }

        // 🔧 [修复双工模式最后一个字没说完] 当 is_final=true 但 token_buffer 为空时
        // 也需要调用 reset_python_t2w_cache，否则 T2W 的流式缓存不会被重置
        // 这会导致下一个 turn 的音频和上一个 turn 的尾音混在一起
        if (is_final && token_buffer.empty()) {
            print_with_timestamp("T2W(Python): is_final=true but token_buffer empty, calling reset directly\n");
            if (marker) {
                output_ok &= omni_dispatch_audio(ctx_omni, nullptr, 0, sample_rate, true, audio_generation);
                complete_rollover();
            } else {
                reset_python_t2w_cache(ctx_omni);
                has_pending_speech = false;
                output_ok = true;
            }
            // 不需要处理 token_buffer，直接继续等待下一个消息
            continue;
        }
        
        // Process windows using sliding window
        while (token_buffer.size() >= min_process_threshold || (need_flush && !token_buffer.empty())) {
            if (!omni_audio_current(ctx_omni, audio_generation) || !ctx_omni->t2w_thread_running) {
                output_ok = false;
                break;
            }
            size_t process_size = std::min(token_buffer.size(), (size_t)WINDOW_SIZE);
            bool is_last_window = need_flush && (token_buffer.size() <= WINDOW_SIZE);
            
            std::vector<int32_t> window(token_buffer.begin(), token_buffer.begin() + process_size);
            
            // 生成 WAV 输出路径
            std::string wav_path = tts_wav_output_dir + "/wav_" + std::to_string(ctx_omni->wav_turn_base + wav_idx) + ".wav";
            
            double inference_time_ms = 0;
            double audio_duration = 0;
            
            if (process_python_t2w_tokens(ctx_omni, window, is_last_window, wav_path, inference_time_ms, audio_duration)) {
                if (audio_generation != ctx_omni->audio_generation.load() || ctx_omni->session_stop_event.load()) {
                    std::remove(wav_path.c_str());
                    output_ok = false;
                    break;
                }
                // Audio output callback (for WS protocol) — read the WAV and pass float32 samples
                bool has_audio_cb = false;
                {
                    std::lock_guard<std::mutex> cb_lock(ctx_omni->audio_output_cb_mtx);
                    has_audio_cb = static_cast<bool>(ctx_omni->audio_output_cb);
                }
                if (has_audio_cb && audio_duration > 0) {
                    std::vector<int16_t> pcm;
                    if (read_wav_pcm16_data(wav_path, pcm)) {
                        std::vector<float> float_samples(pcm.size());
                        for (size_t i = 0; i < pcm.size(); ++i) {
                            float_samples[i] = static_cast<float>(pcm[i]) / 32768.0f;
                        }
                        omni_invoke_audio_output_cb(ctx_omni, float_samples.data(), static_cast<int>(float_samples.size()),
                                            24000, is_last_window, audio_generation);
                    } else {
                        LOG_ERR("Python T2W: failed to read WAV data chunk from %s\n", wav_path.c_str());
                        output_ok = false;
                    }
                } else if (is_last_window && audio_duration <= 0) {
                    output_ok &= omni_dispatch_audio(ctx_omni, nullptr, 0, sample_rate, true, audio_generation);
                }

                if (audio_duration > 0) {
                    auto wav_complete_time = std::chrono::high_resolution_clock::now();
                    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        wav_complete_time - ctx_omni->stream_decode_start_time).count();
                    
                    if (wav_idx == 0) {
                        print_with_timestamp("🎉 首响时间 (First Audio Response): %lldms\n", (long long)elapsed_ms);
                    }
                    
                    float rtf = (float)(inference_time_ms / 1000.0) / audio_duration;
                    print_with_timestamp("T2W(Python): wav_%d.wav | %.2fs audio | %.1fms inference | RTF=%.2f | t=%lldms\n",
                                        ctx_omni->wav_turn_base + wav_idx, audio_duration, inference_time_ms, rtf, (long long)elapsed_ms);
                    wav_idx++;
                    
                    // 注意：不要在中途重置缓存！Python 原版在整个对话中保持缓存连续
                    // 只在对话/轮次结束时（is_final=true）才重置缓存
                    // 使用独立 GPU 后，显存不再是问题
                }
            } else {
                LOG_ERR("T2W(Python): process 失败\n");
                output_ok = false;
            }
            
            // Slide window
            if (!ctx_omni->duplex_mode) {
                if (token_buffer.size() > CHUNK_SIZE) {
                    token_buffer.erase(token_buffer.begin(), token_buffer.begin() + CHUNK_SIZE);
                } else {
                    token_buffer.clear();
                }
            } else {
                size_t slide_amount;
                if (is_last_window) {
                    slide_amount = token_buffer.size();
                } else if (token_buffer.size() > CHUNK_SIZE) {
                    slide_amount = CHUNK_SIZE;
                } else if (token_buffer.size() > PRE_LOOKAHEAD) {
                    slide_amount = token_buffer.size() - PRE_LOOKAHEAD;
                } else {
                    slide_amount = 0;
                }
                
                if (slide_amount > 0 && slide_amount <= token_buffer.size()) {
                    token_buffer.erase(token_buffer.begin(), token_buffer.begin() + slide_amount);
                } else if (slide_amount > token_buffer.size()) {
                    token_buffer.clear();
                }
            }
            
            if (is_last_window) {
                if (is_final) {
                    // 写入结束标记
                    std::string done_flag_path = tts_wav_output_dir + "/generation_done.flag";
                    FILE* flag_file = fopen(done_flag_path.c_str(), "w");
                    if (flag_file) {
                        int last_wav_idx = (wav_idx > 0) ? (ctx_omni->wav_turn_base + wav_idx - 1) : 0;
                        fprintf(flag_file, "%d\n", last_wav_idx);
                        fclose(flag_file);
                    }
                    
                    token_buffer = {4218, 4218, 4218};
                    
                    // The rollover marker owns the reset after the final callback.
                    if (!marker) {
                        reset_python_t2w_cache(ctx_omni);
                        has_pending_speech = false;
                        output_ok = true;
                    }
                    
                    if (!ctx_omni->duplex_mode) {
                        wav_idx = 0;
                        ctx_omni->wav_turn_base += 1000;
                    }
                    
                    if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                        last_round_idx = ctx_omni->simplex_round_idx;
                        tts_wav_output_dir = get_wav_output_dir();
                        cross_platform_mkdir_p(tts_wav_output_dir);
                    }
                }
                break;
            }
        }
        if (marker) {
            complete_rollover();
        }
    }
    
    print_with_timestamp("T2W(Python) 线程: 停止\n");
    fflush(stdout);
}
#endif // !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)

// C++ Token2Wav thread function (原实现，保留作为备选)
// ==============================================================================
// T2W Thread Function (C++ Token2Wav)
// ==============================================================================
// 
// 📌 关于轮次管理的说明（单工模式专用）：
// 
// 单工模式下，每轮对话的 WAV 输出保存在不同的 round_XXX 目录中。
// 统一使用 ctx_omni->simplex_round_idx 作为轮次索引的唯一来源。
// 
// 变量说明：
// 1. ctx_omni->simplex_round_idx（全局变量，唯一来源）
//    - 存储在 omni_context 结构体中的「当前轮次索引」
//    - 更新时机：
//      a) stream_decode 开始时，通过传入的 round_idx 参数同步
//      b) TTS 线程在每轮结束时递增（在发送 is_final=true 之前）
//    - 初始值为 0，每轮对话结束后 +1
// 
// 2. last_round_idx（T2W 线程本地变量）
//    - T2W 线程内部记录的「上一次使用的轮次索引」
//    - 用于检测 simplex_round_idx 是否发生变化
//    - 当 simplex_round_idx != last_round_idx 时，说明进入了新轮次，需要更新输出目录
// 
// 轮次同步流程：
//   Python调用 stream_decode(round_idx) -> 同步 simplex_round_idx
//                                              ↓
//   T2W线程检测到 simplex_round_idx != last_round_idx -> 更新 tts_wav_output_dir
// ==============================================================================
void t2w_thread_func_cpp(struct omni_context * ctx_omni, common_params *params, bool callback_audio_only) {
    print_with_timestamp("T2W thread (C++) started\n");
    fflush(stdout);
    
    auto * stage = ctx_omni->t2w_thread_info->stage.get();
    auto& queue = ctx_omni->t2w_thread_info->queue;
    auto& mtx = ctx_omni->t2w_thread_info->mtx;
    auto& cv = ctx_omni->t2w_thread_info->cv;
    
    // Token2Wav sliding window parameters
    constexpr size_t CHUNK_SIZE = omni::flow::Token2Mel::kChunkMain;
    constexpr size_t WINDOW_SIZE = omni::flow::Token2Mel::kDt;
    const int fast_start_windows = omni::flow::duplex_t2w_fast_start_windows(ctx_omni->t2w_first_window);
    int fast_start_remaining = fast_start_windows;
    
    // Buffer to accumulate tokens (for sliding window)
    // Python: buffer = [4218] * 3  # 预先放入3个前缀静音token
    std::vector<int32_t> token_buffer = {4218, 4218, 4218};
    
    // 🔧 [多实例支持] 使用可配置的 base_output_dir
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    
    // 🔧 [单工模式] Helper function to get round-specific output directory
    auto get_wav_output_dir = [&]() -> std::string {
        if (!ctx_omni->duplex_mode) {
            // 单工模式：使用 round_XXX 子目录
            char round_dir[512];
            snprintf(round_dir, sizeof(round_dir), "%s/round_%03d/tts_wav", 
                     base_output_dir.c_str(), ctx_omni->simplex_round_idx);
            return std::string(round_dir);
        } else {
            // 双工模式：直接使用 base_output_dir
            return base_output_dir + "/tts_wav";
        }
    };
    
    // 📌 last_round_idx：T2W 线程本地记录的「上一次使用的轮次」
    // 用于检测 simplex_round_idx 是否变化，如果变化则更新输出目录
    // 🔧 [修复第一轮无输出] 初始化为 -1，确保第一轮也会触发目录创建
    int last_round_idx = -1;
    
    // WAV output settings (与 tts_thread_func 保持一致)
    std::string tts_wav_output_dir = get_wav_output_dir();
    int wav_idx = 0;
    bool has_pending_speech = false;
    bool output_ok = true;
    uint64_t buffered_turn_id = 0;
    OmniSpeechTiming buffered_timing;
    const int sample_rate = omni::flow::Token2Wav::kSampleRate;
    bool write_wav_files = true;
    if (callback_audio_only && !omni_duplex_debug_dumps_enabled()) {
        // Android simplex and duplex deliver PCM through the callback. Keep file output
        // for callers using the WAV directory as their audio sink.
        std::lock_guard<std::mutex> cb_lock(ctx_omni->audio_output_cb_mtx);
        write_wav_files = !ctx_omni->audio_output_cb;
    }

    const auto reset_t2w = [&] {
        if (ctx_omni->token2wav_session) {
            std::unique_lock<std::mutex> lock(ctx_omni->vulkan_mtx, std::defer_lock);
            if (ctx_omni->token2wav_use_vulkan) {
                lock.lock();
            }
            return ctx_omni->token2wav_session->reset();
        }
        return true;
    };

    auto mark_generation_done = [&](int last_wav_idx, uint64_t generation) {
        if (!write_wav_files) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
            if (!omni_audio_current(ctx_omni, generation)) {
                return;
            }
        }
        const std::string path = tts_wav_output_dir + "/generation_done.flag";
        if (FILE * marker = fopen(path.c_str(), "w")) {
            fprintf(marker, "%d\n", last_wav_idx);
            fclose(marker);
            print_with_timestamp("Token2Wav: completed %s (last_wav=%d)\n", path.c_str(), last_wav_idx);
        }
    };
    
    uint64_t buffered_generation = ctx_omni->audio_generation.load();
    const auto reset_buffer = [&] {
        const bool ok = reset_t2w();
        token_buffer = {4218, 4218, 4218};
        has_pending_speech = false;
        buffered_turn_id = 0;
        buffered_timing = {};
        fast_start_remaining = fast_start_windows;
        output_ok = true;
        return ok;
    };
    while (ctx_omni->t2w_thread_running) {
        // 🔧 [P0-打断检测] 检测 t2w_barge_reset / break_event 并清空队列
        if (!stage && (ctx_omni->t2w_barge_reset.exchange(false, std::memory_order_acq_rel) ||
            (!ctx_omni->duplex_mode && ctx_omni->break_event.load()))) {
            reset_buffer();
            buffered_generation = ctx_omni->audio_generation.load();
            // 单工兼容：重置 break_event（双工模式下由 duplex_llm_thread 消费复位）
            if (!ctx_omni->duplex_mode && !ctx_omni->session_stop_event.load()) {
                ctx_omni->break_event = false;
            }
            wav_idx = 0;
            
            // 🔧 [修复竞态条件] 在 T2W 线程处理完打断后递增 wav_turn_base
            // 原因：确保当前轮次的所有 wav 文件使用旧的编号，然后再切换到新编号
            if (!ctx_omni->duplex_mode) {
                ctx_omni->wav_turn_base += 1000;
            }
            
            // 🔧 [单工模式] 打断后更新输出目录（TTS 线程已经递增了 simplex_round_idx）
            if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                last_round_idx = ctx_omni->simplex_round_idx;
                tts_wav_output_dir = get_wav_output_dir();
                print_with_timestamp("T2W线程: 打断后更新输出目录为 %s\n", tts_wav_output_dir.c_str());
            }
            if (ctx_omni->session_stop_event.load()) {
                break;
            }
            continue;
        }
        
        std::unique_lock<std::mutex> lock(mtx, std::defer_lock);
        std::optional<T2WSpeechQueue::Item> item;
        uint64_t audio_generation;
        if (stage) {
            item = stage->pop();
            if (!item || !ctx_omni->t2w_thread_running || ctx_omni->session_stop_event.load()) {
                if (item && item->payload && item->payload->speech_ack) {
                    omni_complete_speech_marker(ctx_omni, item->payload->speech_ack, item->generation, false);
                }
                break;
            }
            audio_generation = item->generation;
            if (!omni_audio_current(ctx_omni, audio_generation)) {
                if (item->payload && item->payload->speech_ack) {
                    omni_complete_speech_marker(ctx_omni, item->payload->speech_ack, audio_generation, false);
                }
                const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                if (!ctx_omni->session_stop_event.load(std::memory_order_acquire) &&
                    buffered_generation != live_gen) {
                    buffered_generation = live_gen;
                    wav_idx = 0;
                    reset_buffer();
                }
                continue;
            }
        } else {
            lock.lock();
            cv.wait(lock, [&] {
                return !queue.empty() || !ctx_omni->t2w_thread_running ||
                       ctx_omni->t2w_barge_reset.load() ||
                       (!ctx_omni->duplex_mode && ctx_omni->break_event.load()) ||
                       ctx_omni->session_stop_event.load();
            });
            if ((!ctx_omni->t2w_thread_running || ctx_omni->session_stop_event.load()) && queue.empty()) {
                break;
            }
            if (ctx_omni->t2w_barge_reset.load() || (!ctx_omni->duplex_mode && ctx_omni->break_event.load())) {
                continue;
            }
            audio_generation = ctx_omni->audio_generation.load();
        }
        const auto dequeue_time = std::chrono::steady_clock::now();

        std::unique_ptr<T2WOut> marker;
        if (item) {
            if (item->payload->speech_ack) {
                marker = std::move(item->payload);
            }
        } else if (!queue.empty() && queue.front()->speech_ack) {
            marker.reset(queue.front());
            queue.pop();
        }

        std::shared_ptr<OmniSpeechAck> eof;
        if (marker) {
            if (lock.owns_lock()) {
                lock.unlock();
            }
            if (marker->audio_generation != audio_generation || !omni_audio_current(ctx_omni, audio_generation)) {
                omni_complete_speech_marker(ctx_omni, marker->speech_ack, marker->audio_generation, false);
                continue;
            }
            if (marker->reset_speech &&
                !omni_claim_speech_rollover(ctx_omni, *marker->speech_ack, audio_generation)) {
                omni_complete_speech_marker(ctx_omni, marker->speech_ack, audio_generation, false);
                continue;
            }
            eof = std::move(marker->speech_ack);
        }

        const bool rollover = marker && marker->reset_speech;
        if (buffered_generation != audio_generation) {
            buffered_generation = audio_generation;
            wav_idx = 0;
            const bool ok = reset_buffer();
            if (eof) {
                omni_complete_speech_marker(ctx_omni, eof, audio_generation, ok);
                continue;
            }
        }
        const auto complete_marker = [&] {
            bool ok = output_ok && omni_audio_current(ctx_omni, audio_generation);
            if (rollover && ok) {
                ok = reset_buffer();
            }
            omni_complete_speech_marker(ctx_omni, eof, audio_generation, ok);
        };
        std::vector<llama_token> new_tokens;
        bool is_final = eof && has_pending_speech;
        bool is_chunk_end = false;
        uint64_t perf_turn_id = eof ? buffered_turn_id : 0;
        int received_round_idx = -1;

        auto oldest_enqueue_time = dequeue_time;
        bool have_enqueue_time = false;
        if (item && !eof) {
            auto & output = *item->payload;
            new_tokens = std::move(output.audio_tokens);
            is_final = item->is_final;
            is_chunk_end = output.is_chunk_end;
            perf_turn_id = output.perf_turn_id;
            buffered_timing = output.timing;
            received_round_idx = output.round_idx;
            oldest_enqueue_time = output.enqueue_time;
            have_enqueue_time = true;
        } else if (!eof) {
            while (!queue.empty() && !queue.front()->speech_ack) {
                std::unique_ptr<T2WOut> output(queue.front());
                queue.pop();
                if (output->audio_generation != audio_generation) {
                    continue;
                }
                perf_turn_id = output->perf_turn_id;
                oldest_enqueue_time = std::min(oldest_enqueue_time, output->enqueue_time);
                have_enqueue_time = true;
                new_tokens.insert(new_tokens.end(), output->audio_tokens.begin(), output->audio_tokens.end());
                is_final |= output->is_final;
                is_chunk_end |= output->is_chunk_end;
                if (output->round_idx >= 0) {
                    received_round_idx = output->round_idx;
                }
            }
        }

        if (lock.owns_lock()) {
            lock.unlock();
        }

        if (new_tokens.empty() && !is_chunk_end && !is_final) {
            if (eof) {
                complete_marker();
            }
            continue;
        }
        has_pending_speech |= !new_tokens.empty();

        
        // 📌 [轮次切换检测] 使用 T2WOut 传入的 round_idx 判断，而不是直接读取 ctx_omni->simplex_round_idx
        // 原因：TTS 线程在发送 is_final 之前会递增 simplex_round_idx，导致竞态条件
        // 现在 T2WOut.round_idx 保存的是递增前的值，确保 WAV 写入正确的目录
        const int effective_round_idx = ctx_omni->duplex_mode ? -1 :
            (received_round_idx >= 0 ? received_round_idx : ctx_omni->simplex_round_idx);

        if (!eof && !ctx_omni->duplex_mode && effective_round_idx != last_round_idx) {
            print_with_timestamp("T2W线程(C++): 轮次切换 (%d -> %d)，更新输出目录\n",
                                last_round_idx, effective_round_idx);
            
            // 更新本地记录的轮次
            last_round_idx = effective_round_idx;
            
            // 更新输出目录（基于 effective_round_idx）
            tts_wav_output_dir = base_output_dir + "/round_" + 
                                 (effective_round_idx < 100 ? (effective_round_idx < 10 ? "00" : "0") : "") + 
                                 std::to_string(effective_round_idx) + "/tts_wav";
            
            // 重置轮次相关状态
            wav_idx = 0;                                                    // WAV 文件编号从 0 开始
            ctx_omni->wav_turn_base = effective_round_idx * 1000;           // 更新全局 WAV 编号基数
            token_buffer = {4218, 4218, 4218};                              // 重置 token buffer（3个静音前缀）
            
            print_with_timestamp("T2W线程(C++): 新输出目录 %s\n", tts_wav_output_dir.c_str());
            
            // 确保目录存在
            cross_platform_mkdir_p(tts_wav_output_dir);
        }
        
        // Add new tokens to buffer
        token_buffer.insert(token_buffer.end(), new_tokens.begin(), new_tokens.end());
        const double queue_wait_ms = have_enqueue_time
            ? std::chrono::duration<double, std::milli>(dequeue_time - oldest_enqueue_time).count()
            : 0.0;
        
        if (perf_turn_id && !new_tokens.empty()) {
            buffered_turn_id = perf_turn_id;
        }

        // Check if token2wav is initialized
        if (!ctx_omni->token2wav_initialized || !ctx_omni->token2wav_session) {
#ifdef __ANDROID__
            ctx_omni->duplex_perf.update(perf_turn_id, [](OmniDuplexPerf::Turn & turn) {
                turn.audio_error = true;
            });
            if (is_final) {
                ctx_omni->duplex_perf.finish_audio(perf_turn_id);
            }
#endif
            if (eof) {
                omni_complete_speech_marker(ctx_omni, eof, audio_generation, false);
            }
            continue;
        }
        
        if (is_final && !has_pending_speech) {
            // An empty turn has only the silence prefix.
            mark_generation_done(-1, audio_generation);
            if (!ctx_omni->duplex_mode) {
                continue;
            }
        }

        const int wav_base = stage ? buffered_timing.wav_turn_base : ctx_omni->wav_turn_base;
        if (eof && is_final && token_buffer.empty()) {
            output_ok &= omni_dispatch_audio(ctx_omni, nullptr, 0, sample_rate, true, audio_generation);
            mark_generation_done(wav_idx > 0 ? wav_base + wav_idx - 1 : -1, audio_generation);
            if (!rollover) {
                const bool flushed = output_ok;
                output_ok = reset_buffer() && flushed;
            }
            complete_marker();
            continue;
        }
        while (!token_buffer.empty() && (!ctx_omni->duplex_mode || has_pending_speech)) {
            omni::flow::DuplexT2WWindow frame;
            if (ctx_omni->duplex_mode) {
                const size_t window_size = fast_start_remaining > 0 ? ctx_omni->t2w_first_window : WINDOW_SIZE;
                frame = omni::flow::duplex_t2w_window(token_buffer.size(), window_size, is_final);
            } else if (token_buffer.size() >= WINDOW_SIZE || is_final || is_chunk_end) {
                frame = {std::min(token_buffer.size(), WINDOW_SIZE), std::min(token_buffer.size(), CHUNK_SIZE),
                         is_final && token_buffer.size() <= WINDOW_SIZE};
            }
            if (frame.tokens == 0) {
                break;
            }
            const size_t process_size = frame.tokens;
            const bool is_last_window = frame.final;

            if (!omni_audio_current(ctx_omni, audio_generation) || !ctx_omni->t2w_thread_running) {
                output_ok = false;
                if (!ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                    const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                    if (buffered_generation != live_gen) {
                        buffered_generation = live_gen;
                        wav_idx = 0;
                        reset_buffer();
                    }
                }
                break;
            }

            std::vector<int32_t> window(token_buffer.begin(), token_buffer.begin() + process_size);
            
            std::unique_lock<std::mutex> vk_lk(ctx_omni->vulkan_mtx, std::defer_lock);
            if (ctx_omni->token2wav_use_vulkan) {
                vk_lk.lock();
            }
            if (!omni_audio_current(ctx_omni, audio_generation)) {
                if (vk_lk.owns_lock()) {
                    vk_lk.unlock();
                }
                output_ok = false;
                if (!ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                    const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                    if (buffered_generation != live_gen) {
                        buffered_generation = live_gen;
                        wav_idx = 0;
                        reset_buffer();
                    }
                }
                break;
            }
            const auto t2w_start = std::chrono::steady_clock::now();
            auto work = T2WSpeechQueue::measure_work(stage, T2WSpeechQueue::Stage::consumer);
            std::vector<float> chunk_wav;
            const bool feed_ok = ctx_omni->token2wav_session->feed_window(
                window.data(), static_cast<int64_t>(window.size()), is_last_window, chunk_wav, &vk_lk);
            work.finish();
            if (vk_lk.owns_lock()) {
                vk_lk.unlock();
            }
            const auto t2w_end = std::chrono::steady_clock::now();
            const double t2w_ms = std::chrono::duration<double, std::milli>(t2w_end - t2w_start).count();
#ifdef __ANDROID__
            ctx_omni->duplex_perf.record(perf_turn_id, [&](OmniDuplexPerf::Turn & turn) {
                turn.t2w_ms += t2w_ms;
                turn.audio_error |= !feed_ok;
                if (feed_ok) {
                    turn.audio_ms += 1000.0 * chunk_wav.size() / sample_rate;
                }
            });
#endif
            if (!omni_audio_current(ctx_omni, audio_generation)) {
                output_ok = false;
                if (!ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                    const uint64_t live_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
                    if (buffered_generation != live_gen) {
                        buffered_generation = live_gen;
                        wav_idx = 0;
                        reset_buffer();
                    }
                }
                break;
            }
            if (feed_ok) {
                // A successful final flush may only produce an end-of-turn marker.
                if ((!chunk_wav.empty() || is_last_window) &&
                    !omni_dispatch_audio(ctx_omni, chunk_wav.data(), static_cast<int>(chunk_wav.size()),
                                         sample_rate, is_last_window, audio_generation)) {
                    output_ok = false;
                    break;
                }
                if (!chunk_wav.empty()) {
                    if (write_wav_files && omni_audio_current(ctx_omni, audio_generation)) {
                        std::string wav_path = tts_wav_output_dir + "/wav_" + std::to_string(wav_base + wav_idx) + ".wav";

                        const int16_t num_channels = 1;
                        const int16_t bits_per_sample = 16;
                        const int16_t block_align = num_channels * (bits_per_sample / 8);
                        const int32_t byte_rate = sample_rate * block_align;

                        std::vector<int16_t> pcm(chunk_wav.size());
                        for (size_t i = 0; i < chunk_wav.size(); ++i) {
                            float x = chunk_wav[i];
                            if (!std::isfinite(x)) x = 0.0f;
                            x = std::max(-1.0f, std::min(1.0f, x));
                            pcm[i] = (int16_t)(x * 32767.0f);
                        }

                        uint32_t data_bytes = (uint32_t)(pcm.size() * sizeof(int16_t));
                        uint32_t riff_size = 36u + data_bytes;

                        FILE* f_wav = fopen(wav_path.c_str(), "wb");
                        if (f_wav) {
                            fwrite("RIFF", 1, 4, f_wav);
                            fwrite(&riff_size, 4, 1, f_wav);
                            fwrite("WAVE", 1, 4, f_wav);
                            fwrite("fmt ", 1, 4, f_wav);
                            uint32_t fmt_size = 16;
                            uint16_t audio_format = 1;
                            fwrite(&fmt_size, 4, 1, f_wav);
                            fwrite(&audio_format, 2, 1, f_wav);
                            fwrite(&num_channels, 2, 1, f_wav);
                            fwrite(&sample_rate, 4, 1, f_wav);
                            fwrite(&byte_rate, 4, 1, f_wav);
                            fwrite(&block_align, 2, 1, f_wav);
                            fwrite(&bits_per_sample, 2, 1, f_wav);
                            fwrite("data", 1, 4, f_wav);
                            fwrite(&data_bytes, 4, 1, f_wav);
                            fwrite(pcm.data(), 1, data_bytes, f_wav);
                            const bool wrote_wav = ferror(f_wav) == 0;
                            const bool closed_wav = fclose(f_wav) == 0;
                            output_ok &= wrote_wav && closed_wav;
                        } else {
                            output_ok = false;
                        }
                    }

                    float audio_duration = chunk_wav.size() / (float)sample_rate;
                    float rtf = (float)(t2w_ms / 1000.0) / audio_duration;

                    auto wav_complete_time = std::chrono::high_resolution_clock::now();
                    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        wav_complete_time - (stage ? buffered_timing.decode_start : ctx_omni->stream_decode_start_time)).count();

                    if (wav_idx == 0) {
                        print_with_timestamp("🎉 首响时间 (First Audio Response): %lldms\n", (long long)elapsed_ms);
                    }
                    print_with_timestamp("T2W线程: wav_%d.wav | %.2fs audio | %.1fms inference | RTF=%.2f | t=%lldms | queue_wait=%.1fms\n",
                                        wav_base + wav_idx, audio_duration, t2w_ms, rtf, (long long)elapsed_ms, queue_wait_ms);
                    wav_idx++;
                }
            } else {
                LOG_ERR("T2W线程: feed_window 失败\n");
                output_ok = false;
            }
            
            token_buffer.erase(token_buffer.begin(), token_buffer.begin() + frame.advance);
            if (!is_last_window && fast_start_remaining > 0) {
                --fast_start_remaining;
            }

            if (is_last_window) {
                // 🔧 [与 Python 对齐] 只有 is_final（轮次结束）时才重置
                // Python: if is_last_chunk: stream(..., last_chunk=True); buffer = []
                // 普通 chunk 结束时，剩余 tokens 保留在 buffer 中等待下一个 chunk
                if (is_final) {
                    const int last_wav_idx = wav_idx > 0 ? wav_base + wav_idx - 1 : -1;
                    mark_generation_done(last_wav_idx, audio_generation);

                    // Reset Token2WavSession on turn end (restores prompt_cache_base_ cleanly)
                    if (!rollover && !reset_t2w()) {
                        output_ok = false;
                    }
                    // 重新初始化buffer（3个静音token作为前缀）
                    token_buffer = {4218, 4218, 4218};
                    fast_start_remaining = fast_start_windows;
                    has_pending_speech = false;
                    buffered_turn_id = 0;
                    
                    // 🔧 [修复竞态条件] 在 T2W 线程处理完 is_final 后递增 wav_turn_base
                    // 原因：确保当前轮次的所有 wav 文件使用旧的编号，然后再切换到新编号
                    // 这样避免了 TTS 线程提前递增导致最后几个 wav 文件编号跳跃的问题
                    if (!ctx_omni->duplex_mode) {
                        wav_idx = 0;  // 🔧 [单工模式] 重置 wav_idx 用于下一轮
                        ctx_omni->wav_turn_base += 1000;
                    }
                    
                    // 🔧 [单工模式] 在 is_final 后检查是否需要更新目录
                    // simplex_round_idx 已经在 TTS 线程中递增
                    if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                        last_round_idx = ctx_omni->simplex_round_idx;
                        tts_wav_output_dir = get_wav_output_dir();
                        print_with_timestamp("T2W线程: 轮次结束后更新输出目录为 %s\n", tts_wav_output_dir.c_str());
                        // 确保目录存在
                        cross_platform_mkdir_p(tts_wav_output_dir);
                    }
                }
                // 注意：is_chunk_end 时不重置 buffer，剩余 tokens 保留给下一个 chunk
                break;
            }
        }
#ifdef __ANDROID__
        if (is_final && omni_audio_current(ctx_omni, audio_generation) &&
            (stage || (!ctx_omni->generation_interrupted() && !ctx_omni->t2w_barge_reset.load()))) {
            if (eof) {
                ctx_omni->duplex_perf.finish(perf_turn_id, "done", true);
            }
            ctx_omni->duplex_perf.finish_audio(perf_turn_id);
        }
#endif
        if (eof) {
            complete_marker();
        }
    }

    print_with_timestamp("T2W(C++) 线程: 停止\n");
    fflush(stdout);
}

// Token2Wav 线程入口函数（根据配置选择 Python 或 C++ 实现）
void t2w_thread_func(struct omni_context * ctx_omni, common_params *params) {
    llama_set_current_thread_name("omni-t2w");
    if (ctx_omni && ctx_omni->apply_cpumask_to_speech) {
        omni_apply_ctx_cpu_affinity(ctx_omni);
    }
#if !defined(__ANDROID__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
    if (ctx_omni->use_python_token2wav) {
        t2w_thread_func_python(ctx_omni, params);
        return;
    }
#endif
    t2w_thread_func_cpp(ctx_omni, params);
}

// ============================================================================
// Native duplex decouples audio (strict FIFO, audio-first) and vision (bounded
// 1-slot latest-frame-wins with drop-stale budget) on persistent workers, then
// prefills and decodes on the LLM worker.

static void duplex_vision_thread_func(omni_context * ctx_omni, common_params * params);
static void duplex_audio_encoder_thread_func(omni_context * ctx_omni, common_params * params);
static void duplex_llm_thread_func(omni_context * ctx_omni, common_params * params);
static bool duplex_init_emb_cache(omni_context * ctx_omni, common_params * params);

static bool omni_embeddings_finite(const float * data, size_t n) {
    if (n > 0 && data == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

static bool omni_vision_chunks_valid(const std::vector<std::vector<float>> & chunks, int hidden_size) {
    if (chunks.empty() || hidden_size <= 0) {
        return false;
    }
    for (const auto & chunk : chunks) {
        if (chunk.empty() || (chunk.size() % static_cast<size_t>(hidden_size)) != 0) {
            return false;
        }
        if (!omni_embeddings_finite(chunk.data(), chunk.size())) {
            return false;
        }
    }
    return true;
}

// 启动 duplex 线程；幂等。
static void duplex_start_threads(omni_context * ctx_omni, common_params * params) {
    if (!ctx_omni || !ctx_omni->duplex_mode) return;

    DuplexPipeline * dup;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->duplex_lifecycle_mtx);
        if (ctx_omni->session_stop_event.load()) return;
        if (ctx_omni->duplex == nullptr) {
            ctx_omni->duplex = new DuplexPipeline();
        }
        dup = ctx_omni->duplex;
        if (dup->running.load()) return;
        dup->vision_budget_ms = omni_resolve_duplex_vision_budget_ms(
            ctx_omni->duplex_vision_budget_ms,
            common_runtime_config::raw_env("OMNI_DUPLEX_VISION_BUDGET_MS"));
        dup->vision_stopped = false;
        dup->running = true;
        dup->llm_exited = false;
    }

    // Stage 3: 懒加载 special-token embedding。失败不是致命错误，fused 路径会自动回退。
    if (!dup->emb_cache.initialized) {
        duplex_init_emb_cache(ctx_omni, params);
    }

    if (!dup->vision_thread.joinable()) {
        dup->vision_thread = std::thread(duplex_vision_thread_func, ctx_omni, params);
        dup->audio_thread = std::thread(duplex_audio_encoder_thread_func, ctx_omni, params);
    }
    if (!dup->llm_thread.joinable()) {
        dup->llm_thread = std::thread(duplex_llm_thread_func, ctx_omni, params);
        print_with_timestamp("Duplex: llm_thread created (vision_budget_ms=%d)\n", dup->vision_budget_ms);
    }
}

static void duplex_stop_threads(omni_context * ctx_omni) {
    if (!ctx_omni || ctx_omni->duplex == nullptr) return;
    DuplexPipeline * dup = ctx_omni->duplex;

    duplex_signal_stop(*dup);
    if (dup->vision_thread.joinable()) dup->vision_thread.join();
    if (dup->audio_thread.joinable())  dup->audio_thread.join();
    if (dup->llm_thread.joinable())    dup->llm_thread.join();
    omni_log_htp_arbiter_stats(ctx_omni, "duplex_stop");

    {
        std::lock_guard<std::mutex> lock(ctx_omni->duplex_lifecycle_mtx);
        // Each encoder has drained its lane. Retire any packets still queued.
        dup->in_flight_prefill -= (int) dup->prefill_queue.size();
        delete dup;
        ctx_omni->duplex = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(ctx_omni->frame_timing_mtx);
        ctx_omni->frame_timing.clear();
    }
}

static void duplex_vision_thread_func(omni_context * ctx_omni, common_params * params) {
    llama_set_current_thread_name("omni-vpm");
    omni_apply_ctx_cpu_affinity(ctx_omni);
    using clock = DuplexVisionJob::clock;
    using ms = std::chrono::duration<double, std::milli>;
    DuplexPipeline * dup = ctx_omni->duplex;
    const int hidden_size = llama_model_n_embd(llama_get_model(ctx_omni->ctx_llama));
    const int budget_ms = dup->vision_budget_ms;

    while (true) {
        std::optional<DuplexVisionJob> job_opt;
        std::optional<DuplexVisionJob> retired_pending;
        {
            std::unique_lock<std::mutex> lock(dup->vision_mtx);
            auto can_pop_camera = [&]() -> bool {
                if (!dup->vision_pending.has_value()) {
                    return false;
                }
                if (budget_ms < 0 && dup->ready_vision.has_value() &&
                    omni_audio_current(ctx_omni, dup->ready_vision->generation)) {
                    return false;
                }
                return true;
            };
            auto can_pop_event = [&]() -> bool {
                return !dup->event_vision_queue.empty();
            };
            dup->vision_cv.wait(lock, [&] {
                if (dup->vision_stopped || !dup->running.load()) {
                    return true;
                }
                return can_pop_event() || can_pop_camera();
            });
            if (dup->vision_stopped || !dup->running.load()) {
                break;
            }
            const bool have_event = can_pop_event();
            const bool have_cam = can_pop_camera();
            if (!have_event && !have_cam) {
                continue;
            }
            const bool take_event =
                have_event &&
                (!have_cam || budget_ms >= 0 ||
                 dup->event_vision_queue.front().seq < dup->vision_pending->seq);
            if (take_event) {
                job_opt = std::move(dup->event_vision_queue.front());
                dup->event_vision_queue.pop_front();
                if (dup->vision_pending.has_value()) {
                    const auto now_check = clock::now();
                    const bool cam_stale_gen = !omni_audio_current(ctx_omni, dup->vision_pending->generation);
                    const bool cam_expired =
                        budget_ms > 0 &&
                        ms(now_check - dup->vision_pending->submitted_at).count() > static_cast<double>(budget_ms);
                    if (cam_stale_gen || cam_expired) {
                        duplex_mark_vision_seq_finished(*dup, dup->vision_pending->seq);
                        retired_pending = std::move(dup->vision_pending);
                        dup->vision_pending.reset();
                        if (cam_stale_gen) {
                            ++dup->vision_stats.cancelled_generation;
                        } else {
                            ++dup->vision_stats.expired_before_encode;
                        }
                    }
                }
            } else {
                job_opt = std::move(dup->vision_pending);
                dup->vision_pending.reset();
            }
            dup->in_flight_vision_seq = job_opt->seq;
        }
        retired_pending.reset();
        dup->vision_cv.notify_all();

        auto & job = *job_opt;
        const auto start = clock::now();
        if (!dup->running.load() || !omni_audio_current(ctx_omni, job.generation)) {
            {
                std::lock_guard<std::mutex> lock(dup->vision_mtx);
                if (dup->in_flight_vision_seq == job.seq) {
                    dup->in_flight_vision_seq = 0;
                }
                duplex_mark_vision_seq_finished(*dup, job.seq);
                ++dup->vision_stats.cancelled_generation;
            }
            dup->vision_cv.notify_all();
            continue;
        }

        // Pre-encode drop-stale guard: if this pending frame already waited beyond
        // vision_budget_ms before VPM could even begin, drop it before spending NPU/GPU compute.
        if (budget_ms > 0 && !job.required_for_event) {
            const double wait_ms = ms(start - job.submitted_at).count();
            if (wait_ms > static_cast<double>(budget_ms)) {
                {
                    std::lock_guard<std::mutex> lock(dup->vision_mtx);
                    if (dup->in_flight_vision_seq == job.seq) {
                        dup->in_flight_vision_seq = 0;
                    }
                    duplex_mark_vision_seq_finished(*dup, job.seq);
                    ++dup->vision_stats.expired_before_encode;
                }
                dup->vision_cv.notify_all();
                continue;
            }
        }

        std::vector<std::vector<float>> vision_embed;
        OmniVisionGridInfo vision_grid{};
        double vpm_ms_measured = 0.0;
        bool ok = false;
        try {
            if (ctx_omni->duplex_vision_hook_active.load(std::memory_order_acquire) &&
                ctx_omni->duplex_vision_encode_hook) {
                ok = ctx_omni->duplex_vision_encode_hook(
                    job.img_fname, job.raw_rgb.get(), job.max_slice_nums,
                    vision_embed, &vision_grid, &vpm_ms_measured);
            } else {
                auto * vision_ctx = ctx_omni->ctx_vision.load(std::memory_order_acquire);
                if (vision_ctx != nullptr) {
                    if (job.max_slice_nums >= 1) {
                        vision_set_max_slice_nums(vision_ctx, job.max_slice_nums);
                    }
                    const int n_threads = params ? params->cpuparams.n_threads : 1;
                    ok = job.raw_rgb
                        ? encode_image_with_vision_chunks(vision_ctx, n_threads, job.raw_rgb.get(),
                            vision_embed, &vision_grid, &vpm_ms_measured)
                        : omni_image_embed_make_chunks_with_filename(vision_ctx, n_threads, job.img_fname,
                            vision_embed, &vision_grid, &vpm_ms_measured);
                }
            }
        } catch (const std::exception & e) {
            LOG_ERR("Duplex vision encoder threw: %s\n", e.what());
            ok = false;
        } catch (...) {
            LOG_ERR("Duplex vision encoder threw unknown exception\n");
            ok = false;
        }

        const auto ready = clock::now();
        const double wall_encode_ms = ms(ready - start).count();
        const double effective_vpm_ms = vpm_ms_measured > 0.0 ? vpm_ms_measured : wall_encode_ms;

        // Pre-publication validation: reject empty, misaligned, or non-finite vision outputs.
        if (!ok || !omni_vision_chunks_valid(vision_embed, hidden_size)) {
            if (omni_audio_current(ctx_omni, job.generation) && dup->running.load()) {
                LOG_ERR("Duplex encoder: vision encode failed or non-finite for %s\n",
                        job.raw_rgb ? "live RGB frame" : job.img_fname.c_str());
            }
            {
                std::lock_guard<std::mutex> lock(dup->vision_mtx);
                if (dup->in_flight_vision_seq == job.seq) {
                    dup->in_flight_vision_seq = 0;
                }
                duplex_mark_vision_seq_finished(*dup, job.seq);
                ++dup->vision_stats.encode_errors;
            }
            dup->vision_cv.notify_all();
            continue;
        }

        std::optional<DuplexReadyVision> retired_ready;
        {
            std::lock_guard<std::mutex> lock(dup->vision_mtx);
            if (dup->in_flight_vision_seq == job.seq) {
                dup->in_flight_vision_seq = 0;
            }
            if (dup->vision_stopped || !dup->running.load() || !omni_audio_current(ctx_omni, job.generation)) {
                ++dup->vision_stats.cancelled_generation;
            } else {
                const bool superseded_by_fresh_pending =
                    budget_ms > 0 && !job.required_for_event &&
                    dup->vision_pending.has_value() &&
                    dup->vision_pending->seq > job.seq &&
                    omni_audio_current(ctx_omni, dup->vision_pending->generation) &&
                    ms(ready - job.submitted_at).count() > static_cast<double>(budget_ms) &&
                    ms(ready - dup->vision_pending->submitted_at).count() <= static_cast<double>(budget_ms);

                if (job.required_for_event) {
                    DuplexReadyVision ready_item;
                    ready_item.vision_embed = std::move(vision_embed);
                    ready_item.vision_grid = vision_grid;
                    ready_item.index = job.index;
                    ready_item.generation = job.generation;
                    ready_item.seq = job.seq;
                    ready_item.submitted_at = job.submitted_at;
                    ready_item.ready_at = ready;
                    ready_item.encode_ms = effective_vpm_ms;
                    ready_item.required_for_event = true;
                    auto it = dup->ready_event_visions.find(job.seq);
                    if (it != dup->ready_event_visions.end()) {
                        retired_ready = std::move(it->second);
                        it->second = std::move(ready_item);
                        ++dup->vision_stats.expired_ready;
                    } else {
                        dup->ready_event_visions.emplace(job.seq, std::move(ready_item));
                    }
                    ++dup->vision_stats.encoded;
                } else if (superseded_by_fresh_pending) {
                    ++dup->vision_stats.superseded_after_encode;
                } else if (!dup->ready_vision.has_value() || job.seq >= dup->ready_vision->seq) {
                    if (dup->ready_vision.has_value()) {
                        retired_ready = std::move(dup->ready_vision);
                        ++dup->vision_stats.expired_ready;
                    }
                    DuplexReadyVision ready_item;
                    ready_item.vision_embed = std::move(vision_embed);
                    ready_item.vision_grid = vision_grid;
                    ready_item.index = job.index;
                    ready_item.generation = job.generation;
                    ready_item.seq = job.seq;
                    ready_item.submitted_at = job.submitted_at;
                    ready_item.ready_at = ready;
                    ready_item.encode_ms = effective_vpm_ms;
                    ready_item.required_for_event = false;
                    dup->ready_vision = std::move(ready_item);
                    ++dup->vision_stats.encoded;
                }
            }
            duplex_mark_vision_seq_finished(*dup, job.seq);
        }
        dup->vision_cv.notify_all();
        // Destroy retired_ready and job_opt outside vision_mtx.
    }
}

static void duplex_audio_encoder_thread_func(omni_context * ctx_omni, common_params * params) {
    llama_set_current_thread_name("omni-apm");
    omni_apply_ctx_cpu_affinity(ctx_omni);
    using clock = DuplexAudioTask::clock;
    using ms = std::chrono::duration<double, std::milli>;
    DuplexPipeline * dup = ctx_omni->duplex;
    const int hidden_size = llama_model_n_embd(llama_get_model(ctx_omni->ctx_llama));
    const int budget_ms = dup->vision_budget_ms;
    const double ready_ttl_ms = budget_ms > 0
        ? std::max<double>(2500.0, 5.0 * static_cast<double>(budget_ms))
        : (budget_ms == 0 ? 2500.0 : 0.0);

    while (auto item = dup->audio_queue.pop()) {
        auto & task = *item->payload;
        if (task.has_audio_or_text) {
            dup->pending_audio_count.fetch_sub(1, std::memory_order_acq_rel);
        }
        const auto & req = task.request;
        auto & packet = *task.packet;
        const bool image_requested = task.vision_requested;
        const bool has_aud = !req.aud_fname.empty() || req.aud_wav != nullptr;
        const bool has_text = !req.user_text.empty();
        const bool silent_elided = !has_aud && !image_requested && !has_text;

        const auto audio_start = clock::now();
        double audio_ms = 0.0;
        if (dup->running.load() && omni_audio_current(ctx_omni, task.generation) && has_aud) {
            bool audio_ok = false;
            try {
                if (ctx_omni->duplex_audio_encode_hook) {
                    audio_ok = ctx_omni->duplex_audio_encode_hook(req.aud_fname, hidden_size, packet.audio_embed);
                } else {
                    auto * embeds = omni_encode_audio_file_locked(
                        ctx_omni, params ? params->cpuparams.n_threads : 1, req.aud_fname, req.aud_wav.get());
                    if (embeds && embeds->n_pos > 0 && embeds->embed != nullptr) {
                        packet.audio_embed.assign(
                            embeds->embed, embeds->embed + static_cast<size_t>(embeds->n_pos) * hidden_size);
                        audio_ok = true;
                    }
                    if (embeds) {
                        omni_embed_free(embeds);
                    }
                }
            } catch (const std::exception & e) {
                LOG_ERR("Duplex audio encoder threw: %s\n", e.what());
                audio_ok = false;
            } catch (...) {
                LOG_ERR("Duplex audio encoder threw unknown exception\n");
                audio_ok = false;
            }
            if (!audio_ok || packet.audio_embed.empty() ||
                (packet.audio_embed.size() % static_cast<size_t>(hidden_size)) != 0 ||
                !omni_embeddings_finite(packet.audio_embed.data(), packet.audio_embed.size())) {
                if (omni_audio_current(ctx_omni, task.generation) && dup->running.load()) {
                    LOG_WRN("Duplex encoder: audio encode returned empty or non-finite for %s\n",
                            req.aud_wav ? "<in-memory>" : req.aud_fname.c_str());
                }
                packet.audio_embed.clear();
            }
            audio_ms = ms(clock::now() - audio_start).count();
        }
        const auto audio_ready = clock::now();

        double vision_ms = 0.0;
        double vision_wait_ms = 0.0;
        uint64_t vision_dropped_stale = 0;

        // Audio-first vision attachment:
        // - Audio/event frames NEVER block on slow VPM (unless legacy budget_ms < 0).
        // - Explicit vision-only events (!has_aud && has_img && has_text) wait for their exact image.
        // - Pure vision-only frames (!has_aud && has_img && !has_text) wait up to budget_ms ONLY while
        //   no audio/text frame is queued behind them, waking immediately if audio arrives or barge-in fires.
        // - Silent AI-speech continuation ticks skip ready_vision so they stay 2-token fast ticks.
        if (dup->running.load() && omni_audio_current(ctx_omni, task.generation) && !silent_elided) {
            std::optional<DuplexReadyVision> attached_vision;
            std::optional<DuplexReadyVision> expired_vision;
            const auto vwait_start = clock::now();
            {
                std::unique_lock<std::mutex> vlock(dup->vision_mtx);
                const bool need_exact_sync =
                    (budget_ms < 0 && task.vision_seq > 0) ||
                    (task.vision_required_for_event && task.vision_seq > 0);
                const bool bounded_vision_only_wait =
                    !need_exact_sync && !has_aud && !has_text && task.vision_seq > 0 && budget_ms > 0;

                if (need_exact_sync) {
                    dup->vision_cv.wait(vlock, [&] {
                        return duplex_is_vision_seq_finished(*dup, task.vision_seq) ||
                               dup->vision_stopped || !dup->running.load() ||
                               !omni_audio_current(ctx_omni, task.generation);
                    });
                } else if (bounded_vision_only_wait) {
                    const auto deadline = task.submitted + std::chrono::milliseconds(budget_ms);
                    dup->vision_cv.wait_until(vlock, deadline, [&] {
                        return duplex_is_vision_seq_finished(*dup, task.vision_seq) ||
                               dup->pending_audio_count.load(std::memory_order_acquire) > 0 ||
                               dup->vision_stopped || !dup->running.load() ||
                               !omni_audio_current(ctx_omni, task.generation);
                    });
                }

                const auto now = clock::now();
                if (task.vision_required_for_event) {
                    auto it = dup->ready_event_visions.find(task.vision_seq);
                    if (it != dup->ready_event_visions.end()) {
                        const auto & rv = it->second;
                        if (rv.generation != task.generation || !omni_audio_current(ctx_omni, rv.generation)) {
                            expired_vision = std::move(it->second);
                            dup->ready_event_visions.erase(it);
                            ++dup->vision_stats.cancelled_generation;
                        } else {
                            attached_vision = std::move(it->second);
                            dup->ready_event_visions.erase(it);
                            ++dup->vision_stats.attached;
                        }
                    }
                } else if (dup->ready_vision.has_value()) {
                    const auto & rv = *dup->ready_vision;
                    if (rv.generation != task.generation || !omni_audio_current(ctx_omni, rv.generation)) {
                        expired_vision = std::move(dup->ready_vision);
                        dup->ready_vision.reset();
                        ++dup->vision_stats.cancelled_generation;
                    } else if (ready_ttl_ms > 0.0 && !rv.required_for_event &&
                               ms(now - rv.ready_at).count() > ready_ttl_ms) {
                        expired_vision = std::move(dup->ready_vision);
                        dup->ready_vision.reset();
                        ++dup->vision_stats.expired_ready;
                    } else if (budget_ms >= 0 || rv.seq == task.vision_seq) {
                        attached_vision = std::move(dup->ready_vision);
                        dup->ready_vision.reset();
                        ++dup->vision_stats.attached;
                    }
                }
                vision_dropped_stale =
                    dup->vision_stats.overwritten_stale +
                    dup->vision_stats.expired_before_encode +
                    dup->vision_stats.superseded_after_encode;
            }
            if (attached_vision.has_value() || expired_vision.has_value()) {
                dup->vision_cv.notify_all();
            }
            const auto vwait_end = clock::now();
            vision_wait_ms = ms(vwait_end - vwait_start).count();
            if (attached_vision.has_value()) {
                packet.vision_embed = std::move(attached_vision->vision_embed);
                packet.vision_grid = attached_vision->vision_grid;
                vision_ms = attached_vision->encode_ms;
#ifdef __ANDROID__
                packet.vpm_ms = vision_ms;
#endif
            }
            // Destroy expired_vision outside vision_mtx.
        }

        const auto ready = clock::now();
        const double wall_ms = ms(ready - task.submitted).count();
        (void) audio_ready;
        {
            std::lock_guard<std::mutex> lock(dup->llm_mtx);
            if (!dup->running.load() || !omni_audio_current(ctx_omni, task.generation)) {
                --dup->in_flight_prefill;
                dup->llm_cv.notify_all();
                dup->in_flight_cv.notify_all();
                continue;
            }
#ifdef __ANDROID__
            packet.apm_ms = audio_ms;
            packet.silent_elided = silent_elided;
            packet.encode_error = (task.vision_required_for_event && packet.vision_embed.empty()) ||
                                  (has_aud && packet.audio_embed.empty());
            ctx_omni->duplex_perf.record(0, [&](OmniDuplexPerf::Turn & total) {
                total.vpm_frames += !packet.vision_embed.empty();
                total.vpm_ms += packet.vpm_ms;
                total.silent_elided += packet.silent_elided;
            });
#endif
            {
                std::lock_guard<std::mutex> timing_lock(ctx_omni->frame_timing_mtx);
                while (ctx_omni->frame_timing.size() >= 64) {
                    ctx_omni->frame_timing.erase(ctx_omni->frame_timing.begin());
                }
                auto & timing = ctx_omni->frame_timing[req.index];
                timing.ms_encode_vpm = vision_ms;
                timing.ms_encode_apm = audio_ms;
                timing.ms_encode_wall = wall_ms;
            }
            dup->prefill_queue.push(std::move(task.packet));
        }
        dup->llm_cv.notify_all();
        print_with_timestamp(
            "[prof] encoder index=%d VPM=%.1fms APM=%.1fms wall=%.1fms vision_wait_ms=%.3f vision_dropped_stale=%llu\n",
            req.index, vision_ms, audio_ms, wall_ms, vision_wait_ms,
            static_cast<unsigned long long>(vision_dropped_stale));
    }
}

// ---------------------------------------------------------------------------
// llm thread 的辅助：把 prefill packet 按现有 duplex eval 序列写入 KV cache
// 这段代码"逻辑等价"老 llm_thread_func 里 duplex 分支的 L4578-L4668，
// 目的是阶段 1 保持推理行为完全一致，便于和老路径的输出对齐。
// 阶段 3 会整个替换为单次 llama_decode（fused embed）。
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Stage 3: 从 LLM gguf 读 token_embd.weight，把 duplex prefill 里用到的
// 固定 special-token 字符串 tokenize 后 dequantize 成 fp32 embedding，
// 供 fused prefill 路径一次性拼入 embed buffer。
//
// 内存占用：最多 10 来个 token × 4096 float × 4B ≈ 200KB。
// 失败（gguf 打不开 / tensor 类型不支持 dequantize）时返回 false，
// fused prefill 自动回退到多段 llama_decode 的老路径。
// ---------------------------------------------------------------------------
static bool duplex_seek_file_u64(FILE * f, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(f, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

static bool duplex_lookup_token_emb_row(
        DuplexTokenEmbCache & cache,
        FILE *& lazy_file,
        llama_token id,
        const float *& row_out) {
    row_out = nullptr;
    if (id < 0 || (int64_t) id >= cache.tok_embd_vocab || cache.hidden_size <= 0 ||
        cache.tok_embd_bytes_per_row == 0) {
        return false;
    }
    auto it = cache.tok_row_cache.find(id);
    if (it != cache.tok_row_cache.end()) {
        row_out = it->second.data();
        return true;
    }
    const auto * traits = ggml_get_type_traits(cache.tok_embd_type);
    if (!traits || !traits->to_float || cache.gguf_path.empty()) {
        return false;
    }
    if (lazy_file == nullptr) {
        lazy_file = fopen(cache.gguf_path.c_str(), "rb");
        if (lazy_file == nullptr) {
            LOG_WRN("duplex_emb_cache: failed to open '%s' for dynamic token row read\n",
                    cache.gguf_path.c_str());
            return false;
        }
    }
    const uint64_t row_off = cache.tok_embd_file_offset +
        (uint64_t) id * (uint64_t) cache.tok_embd_bytes_per_row;
    if (!duplex_seek_file_u64(lazy_file, row_off)) {
        return false;
    }
    std::vector<uint8_t> raw_row(cache.tok_embd_bytes_per_row);
    if (fread(raw_row.data(), 1, raw_row.size(), lazy_file) != raw_row.size()) {
        return false;
    }
    if (cache.tok_row_cache.size() >= 2048) {
        cache.tok_row_cache.clear();
    }
    std::vector<float> & dst = cache.tok_row_cache[id];
    dst.resize((size_t) cache.hidden_size);
    traits->to_float(raw_row.data(), dst.data(), cache.hidden_size);
    row_out = dst.data();
    return true;
}

static bool duplex_init_emb_cache(omni_context * ctx_omni, common_params * params) {
    if (!ctx_omni || !ctx_omni->duplex) return false;
    DuplexPipeline * dup = ctx_omni->duplex;
    if (dup->emb_cache.initialized) return true;

    const std::string gguf_path = params ? params->model.path : std::string();
    if (gguf_path.empty()) {
        LOG_WRN("duplex_emb_cache: params->model.path is empty\n");
        return false;
    }

    struct ggml_context * ctx_meta = NULL;
    struct gguf_init_params gp = { /*.no_alloc=*/ true, /*.ctx=*/ &ctx_meta };
    struct gguf_context * ctx_gguf = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!ctx_gguf) {
        LOG_WRN("duplex_emb_cache: failed to open llm gguf '%s'\n", gguf_path.c_str());
        return false;
    }

    int64_t emb_idx = gguf_find_tensor(ctx_gguf, "token_embd.weight");
    if (emb_idx < 0) {
        LOG_WRN("duplex_emb_cache: token_embd.weight not found\n");
        gguf_free(ctx_gguf); if (ctx_meta) ggml_free(ctx_meta); return false;
    }
    struct ggml_tensor * emb_t = ggml_get_tensor(ctx_meta, "token_embd.weight");
    if (!emb_t) {
        LOG_WRN("duplex_emb_cache: ggml_get_tensor failed\n");
        gguf_free(ctx_gguf); if (ctx_meta) ggml_free(ctx_meta); return false;
    }

    int64_t hidden = emb_t->ne[0];
    int64_t vocab  = emb_t->ne[1];
    const int llm_hidden = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    if ((int64_t)llm_hidden != hidden) {
        LOG_WRN("duplex_emb_cache: hidden mismatch (llm=%d, gguf=%lld)\n",
                llm_hidden, (long long)hidden);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return false;
    }
    const auto * traits = ggml_get_type_traits(emb_t->type);
    if (!traits || !traits->to_float || traits->blck_size <= 0 || hidden % traits->blck_size != 0) {
        LOG_WRN("duplex_emb_cache: unsupported token_embd.weight type=%d hidden=%lld\n",
                (int) emb_t->type, (long long) hidden);
        gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return false;
    }

    dup->emb_cache.hidden_size            = (int) hidden;
    dup->emb_cache.gguf_path              = gguf_path;
    dup->emb_cache.tok_embd_file_offset   = (uint64_t) gguf_get_data_offset(ctx_gguf) +
                                            (uint64_t) gguf_get_tensor_offset(ctx_gguf, emb_idx);
    dup->emb_cache.tok_embd_bytes_per_row = (size_t) (hidden / traits->blck_size) * traits->type_size;
    dup->emb_cache.tok_embd_vocab         = vocab;
    dup->emb_cache.tok_embd_type          = emb_t->type;

    const char * type_name_cached = ggml_type_name(emb_t->type);
    std::string type_name_str(type_name_cached ? type_name_cached : "?");

    gguf_free(ctx_gguf);
    if (ctx_meta) ggml_free(ctx_meta);

    // 需要缓存的固定字符串。为了和老 duplex_do_prefill_one 及 o5.5 slot protocol 严格对齐，
    // 每个字符串都用 llama_tokenize 拿到 token id 序列，逐 row dequantize 拼接。
    std::vector<std::string> fixed_texts = {
        "<unit><image>", "<image>", "</image>",
        "<slice>",       "</slice>",
        "\n",
        "<unit>",        // 纯音频 unit 的前缀
    };
    if (ctx_omni->duplex_slot_protocol) {
        fixed_texts.push_back("<user_video_slot>");
        fixed_texts.push_back("</user_video_slot>");
        fixed_texts.push_back("<user_audio_slot>");
        fixed_texts.push_back("</user_audio_slot>");
        fixed_texts.push_back("<input_event_slot>");
        fixed_texts.push_back("</input_event_slot>");
        fixed_texts.push_back("<standalone_event>");
        fixed_texts.push_back("</standalone_event>");
        fixed_texts.push_back("<tool_response>");
        fixed_texts.push_back("</tool_response>");
        fixed_texts.push_back("<ai_spoken_slot>");
        fixed_texts.push_back("</ai_spoken_slot>");
    }

    FILE * f_gguf = nullptr;
    int total_rows_loaded = 0;
    for (const auto & text : fixed_texts) {
        // 和 eval_string 里的 tokenize 参数保持一致（add_special=false, parse_special=true）。
        std::vector<llama_token> toks =
            common_tokenize(ctx_omni->ctx_llama, text, false, true);
        if (toks.empty()) {
            LOG_WRN("duplex_emb_cache: tokenize '%s' got 0 tokens\n", text.c_str());
            continue;
        }
        std::vector<float> buf;
        buf.reserve(toks.size() * (size_t)hidden);
        bool ok = true;
        for (auto id : toks) {
            const float * row_ptr = nullptr;
            if (!duplex_lookup_token_emb_row(dup->emb_cache, f_gguf, id, row_ptr) || row_ptr == nullptr) {
                ok = false;
                break;
            }
            buf.insert(buf.end(), row_ptr, row_ptr + hidden);
            total_rows_loaded++;
        }
        if (!ok) continue;
        dup->emb_cache.text_ntok[text] = (int)toks.size();
        dup->emb_cache.text_emb[text]  = std::move(buf);
    }
    if (f_gguf != nullptr) {
        fclose(f_gguf);
    }

    if (dup->emb_cache.text_emb.empty()) {
        LOG_WRN("duplex_emb_cache: no text embed cached, fused prefill disabled\n");
        return false;
    }

    dup->emb_cache.initialized = true;
    print_with_timestamp(
        "[Duplex Stage 3] emb_cache initialized: %zu texts, %d rows, hidden=%d, src=%s\n",
        dup->emb_cache.text_emb.size(), total_rows_loaded, (int)hidden,
        type_name_str.c_str());
    return true;
}

// 把 text 对应的 embedding buffer 追加到 fused 末尾（优先查 text_emb 缓存，未命中则按 token_embd 动态解量化）
static inline bool append_text_emb(omni_context * ctx_omni,
                                   DuplexPipeline * dup,
                                   const std::string & text,
                                   std::vector<float> & fused,
                                   int & fused_ntok) {
    auto it = dup->emb_cache.text_emb.find(text);
    if (it != dup->emb_cache.text_emb.end()) {
        fused.insert(fused.end(), it->second.begin(), it->second.end());
        fused_ntok += dup->emb_cache.text_ntok[text];
        return true;
    }
    if (!ctx_omni || !ctx_omni->ctx_llama || text.empty()) {
        return text.empty();
    }
    const std::vector<llama_token> toks =
        common_tokenize(ctx_omni->ctx_llama, text, false, true);
    if (toks.empty()) {
        return true;
    }
    const int hidden = dup->emb_cache.hidden_size;
    fused.reserve(fused.size() + toks.size() * (size_t) hidden);
    FILE * f_gguf = nullptr;
    bool ok = true;
    for (llama_token id : toks) {
        const float * row_ptr = nullptr;
        if (!duplex_lookup_token_emb_row(dup->emb_cache, f_gguf, id, row_ptr) || row_ptr == nullptr) {
            ok = false;
            break;
        }
        fused.insert(fused.end(), row_ptr, row_ptr + hidden);
        fused_ntok += 1;
    }
    if (f_gguf != nullptr) {
        fclose(f_gguf);
    }
    return ok;
}

static inline void append_raw_emb(std::vector<float> & fused,
                                  int & fused_ntok,
                                  const float * src, int n_tokens,
                                  int hidden_size) {
    fused.insert(fused.end(), src, src + (size_t)n_tokens * hidden_size);
    fused_ntok += n_tokens;
}

// ---------------------------------------------------------------------------
// Stage 3: fused prefill 路径。
// 把一个 chunk 的 "<unit><image>" + vision_embed + "</image>" + (slices)
// + audio_embed 拼成单块 buffer，一次 prefill_with_emb 写入 KV，
// 消除原来 5~7 次小 llama_decode 的 kernel launch 开销。
//
// 如果 emb_cache 未初始化，回退到原始多段路径（duplex_do_prefill_one）。
// ---------------------------------------------------------------------------
// Reserve a sampling step and the three possible end-of-unit tokens.
static constexpr int duplex_unit_close_tokens = 3;

static int duplex_kv_capacity(const omni_context * ctx_omni, const common_params * params) {
    const int capacity = (int) llama_n_ctx_seq(ctx_omni->ctx_llama);
    return params->n_ctx > 0 ? std::min(params->n_ctx, capacity) : capacity;
}

static int duplex_rollover_threshold(const omni_context * ctx_omni, const common_params * params) {
    const int capacity = duplex_kv_capacity(ctx_omni, params);
    const auto & cfg = ctx_omni->sliding_window_config;
    const int high_water = cfg.mode == "off" ? capacity : cfg.high_water_tokens;
    return std::min(high_water, std::max(ctx_omni->n_keep, capacity - 512));
}

static bool duplex_reserve_prefill(omni_context * ctx_omni, common_params * params, int64_t unit_tokens,
                                   OmniPrefillFailure & failure,
                                   std::unique_lock<std::mutex> * llama_lock = nullptr,
                                   std::optional<uint64_t> expected_generation = std::nullopt) {
    failure.requested_rows = unit_tokens;
    if (!omni_requires_snapshot_rollover(ctx_omni)) {
        return kv_cache_slide_window(
            ctx_omni, params, (int) unit_tokens, &failure, llama_lock, expected_generation);
    }

    const int capacity = duplex_kv_capacity(ctx_omni, params);
    const int threshold = duplex_rollover_threshold(ctx_omni, params);
    const int64_t needed = unit_tokens + 1 + duplex_unit_close_tokens;
    const int old_n_past = ctx_omni->n_past;
    if (needed + std::min(old_n_past, ctx_omni->system_snapshot_n_past) > capacity) {
        LOG_ERR("Duplex prefill: unit of %lld tokens exceeds available KV capacity\n", (long long) unit_tokens);
        return OmniPrefillFailure::fail(&failure, "kv_capacity");
    }
    if (old_n_past > ctx_omni->system_snapshot_n_past &&
        (old_n_past + unit_tokens > threshold || old_n_past + needed > capacity)) {
        print_with_timestamp("[SW] Duplex KV rollover before prefill: cache=%d unit=%lld high_water=%d\n",
                             old_n_past, (long long) unit_tokens, threshold);
        if (!omni_restore_system_state_snapshot(
                ctx_omni, /*reset_tts_and_t2w=*/ true, &failure, llama_lock, expected_generation)) {
            return false;
        }
        ctx_omni->sliding_event_count++;
        ctx_omni->total_dropped_tokens += old_n_past - ctx_omni->n_past;
    }
    return !ctx_omni->generation_interrupted() || OmniPrefillFailure::fail(&failure, "interrupted");
}

// nullopt means that no model state was touched and multi-step prefill can run.
static std::optional<bool> duplex_do_prefill_one_fused(omni_context * ctx_omni, common_params * params,
                                                      DuplexPrefillPacket * packet, int hidden_size,
                                                      OmniPrefillFailure & failure,
                                                      std::unique_lock<std::mutex> * llama_lock = nullptr,
                                                      std::optional<uint64_t> expected_generation = std::nullopt) {
    DuplexPipeline * dup = ctx_omni->duplex;
    if (!dup->emb_cache.initialized) return std::nullopt;
    if (dup->emb_cache.hidden_size != hidden_size) return std::nullopt;

    auto t_begin  = std::chrono::high_resolution_clock::now();
    int  n_past_0 = ctx_omni->n_past;

    const struct llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    const int n_pos_per_embd = omni_model_n_pos_per_embd(model);
    const bool use_slot_proto = ctx_omni->duplex_slot_protocol;

    int n_audio_tokens = (hidden_size > 0)
        ? (int)(packet->audio_embed.size() / hidden_size) : 0;
    bool has_audio  = (n_audio_tokens > 0);
    bool has_vision = !packet->vision_embed.empty();
    bool has_text   = !packet->user_text.empty();
    const std::string event_text = has_text
        ? omni_format_duplex_event_text(ctx_omni, packet->user_text)
        : std::string();
    bool has_effective_event_text = false;

    std::vector<float> fused;
    fused.reserve(128 * (size_t)hidden_size);
    int fused_ntok = 0;

    // Record segment structure while assembling fused embeddings so kv_cache_slide_window
    // runs BEFORE capturing ctx_omni->canvas_pos (avoiding stale pre-rollover coordinates).
    struct FusedPosSegment {
        bool is_image = false;
        int  n_toks   = 0;
        OmniCanvasImageGroupSpec img_spec;
    };
    std::vector<FusedPosSegment> pos_segments;
    auto record_pos_1d = [&](int n_toks) {
        if (n_pos_per_embd != 4 || n_toks <= 0) return;
        FusedPosSegment seg;
        seg.is_image = false;
        seg.n_toks   = n_toks;
        pos_segments.push_back(seg);
    };

    bool build_ok = true;
    // Leading <unit>
    const int ntok_before_unit = fused_ntok;
    if (has_vision && !use_slot_proto && n_pos_per_embd == 1) {
        // Legacy o4.5 non-slot 1D path: keep combined "<unit><image>"
        int n_chunks   = (int)packet->vision_embed.size();
        int ov_tokens  = (int)packet->vision_embed[0].size() / hidden_size;
        bool has_slices = (n_chunks > 1);

        build_ok &= append_text_emb(ctx_omni, dup, "<unit><image>", fused, fused_ntok);
        if (build_ok) {
            append_raw_emb(fused, fused_ntok,
                           packet->vision_embed[0].data(), ov_tokens, hidden_size);
        }
        build_ok &= append_text_emb(ctx_omni, dup, "</image>", fused, fused_ntok);
        if (build_ok && has_slices) {
            for (int i = 1; i < n_chunks && build_ok; i++) {
                const int sl_tokens = (int)packet->vision_embed[i].size() / hidden_size;
                build_ok &= append_text_emb(ctx_omni, dup, "<slice>", fused, fused_ntok);
                if (build_ok) {
                    append_raw_emb(fused, fused_ntok,
                                   packet->vision_embed[i].data(), sl_tokens, hidden_size);
                }
                build_ok &= append_text_emb(ctx_omni, dup, "</slice>", fused, fused_ntok);
            }
            build_ok &= append_text_emb(ctx_omni, dup, "\n", fused, fused_ntok);
        }
        if (has_audio && build_ok) {
            append_raw_emb(fused, fused_ntok,
                           packet->audio_embed.data(), n_audio_tokens, hidden_size);
        }
        if (!event_text.empty() && build_ok) {
            const int b_ev = fused_ntok;
            build_ok &= append_text_emb(ctx_omni, dup, event_text, fused, fused_ntok);
            if (build_ok && fused_ntok > b_ev) {
                has_effective_event_text = true;
            }
        }
    } else {
        // Unified MiniCPM-o 5.5 (slot protocol + Canvas M-RoPE), audio-only, event_text, & empty continuation path
        build_ok &= append_text_emb(ctx_omni, dup, "<unit>", fused, fused_ntok);
        record_pos_1d(fused_ntok - ntok_before_unit);

        if (has_vision && build_ok) {
            if (use_slot_proto) {
                const int b0 = fused_ntok;
                build_ok &= append_text_emb(ctx_omni, dup, "<user_video_slot>", fused, fused_ntok);
                record_pos_1d(fused_ntok - b0);
            }

            const int n_chunks   = (int)packet->vision_embed.size();
            const int ov_tokens  = (int)packet->vision_embed[0].size() / hidden_size;
            const bool has_slices = (n_chunks > 1);
            const int img_start_ntok = fused_ntok;

            build_ok &= append_text_emb(ctx_omni, dup, "<image>", fused, fused_ntok);
            if (build_ok) {
                append_raw_emb(fused, fused_ntok,
                               packet->vision_embed[0].data(), ov_tokens, hidden_size);
            }
            build_ok &= append_text_emb(ctx_omni, dup, "</image>", fused, fused_ntok);
            if (build_ok && has_slices) {
                for (int i = 1; i < n_chunks && build_ok; i++) {
                    const int sl_tokens = (int)packet->vision_embed[i].size() / hidden_size;
                    build_ok &= append_text_emb(ctx_omni, dup, "<slice>", fused, fused_ntok);
                    if (build_ok) {
                        append_raw_emb(fused, fused_ntok,
                                       packet->vision_embed[i].data(), sl_tokens, hidden_size);
                    }
                    build_ok &= append_text_emb(ctx_omni, dup, "</slice>", fused, fused_ntok);
                }
                build_ok &= append_text_emb(ctx_omni, dup, "\n", fused, fused_ntok);
            }

            if (build_ok && n_pos_per_embd == 4) {
                const int img_ntok = fused_ntok - img_start_ntok;
                OmniCanvasImageGroupSpec spec;
                spec.llm_th = packet->vision_grid.llm_th;
                spec.llm_tw = packet->vision_grid.llm_tw;
                if (spec.llm_th <= 0 || spec.llm_tw <= 0 || spec.llm_th * spec.llm_tw != ov_tokens) {
                    spec.llm_th = 1;
                    spec.llm_tw = ov_tokens;
                }
                if (has_slices) {
                    spec.slice_rows = packet->vision_grid.slice_rows;
                    spec.slice_cols = packet->vision_grid.slice_cols;
                    spec.slice_gh   = packet->vision_grid.slice_gh;
                    spec.slice_gw   = packet->vision_grid.slice_gw;
                    if (spec.slice_rows <= 0 || spec.slice_cols <= 0 ||
                        spec.slice_rows * spec.slice_cols != n_chunks - 1) {
                        spec.slice_rows = 1;
                        spec.slice_cols = n_chunks - 1;
                    }
                    if (spec.slice_gh <= 0 || spec.slice_gw <= 0) {
                        const int sl0_toks = (int)packet->vision_embed[1].size() / hidden_size;
                        spec.slice_gh = 1;
                        spec.slice_gw = sl0_toks;
                    }
                }
                spec.has_image_tags = true;
                spec.has_slice_tags = true;
                spec.has_trailing_newline = has_slices;

                OmniCanvasPosState probe_cursor{0, 0};
                std::vector<llama_pos> p_probe;
                const int expected_img_ntok = omni_fill_mrope_pos_image_group(p_probe, spec, 4, probe_cursor);
                if (expected_img_ntok == img_ntok) {
                    FusedPosSegment seg;
                    seg.is_image = true;
                    seg.n_toks   = img_ntok;
                    seg.img_spec = spec;
                    pos_segments.push_back(seg);
                } else {
                    // Fallback to multi-step if token count of tags differed from 1-token-per-tag assumption
                    build_ok = false;
                }
            }

            if (use_slot_proto && build_ok) {
                const int b1 = fused_ntok;
                build_ok &= append_text_emb(ctx_omni, dup, "</user_video_slot>", fused, fused_ntok);
                record_pos_1d(fused_ntok - b1);
            }
        }

        if (has_audio && build_ok) {
            if (use_slot_proto) {
                const int b0 = fused_ntok;
                build_ok &= append_text_emb(ctx_omni, dup, "<user_audio_slot>", fused, fused_ntok);
                record_pos_1d(fused_ntok - b0);
            }
            if (build_ok) {
                append_raw_emb(fused, fused_ntok,
                               packet->audio_embed.data(), n_audio_tokens, hidden_size);
                record_pos_1d(n_audio_tokens);
            }
            if (use_slot_proto && build_ok) {
                const int b1 = fused_ntok;
                build_ok &= append_text_emb(ctx_omni, dup, "</user_audio_slot>", fused, fused_ntok);
                record_pos_1d(fused_ntok - b1);
            }
        }

        if (!event_text.empty() && build_ok) {
            const int b0 = fused_ntok;
            build_ok &= append_text_emb(ctx_omni, dup, event_text, fused, fused_ntok);
            const int ev_ntok = fused_ntok - b0;
            record_pos_1d(ev_ntok);
            if (build_ok && ev_ntok > 0) {
                has_effective_event_text = true;
            }
        }

        if (use_slot_proto && build_ok) {
            const int b0 = fused_ntok;
            build_ok &= append_text_emb(ctx_omni, dup, "<ai_spoken_slot>", fused, fused_ntok);
            record_pos_1d(fused_ntok - b0);
        }
    }

    if (!build_ok) {
        LOG_WRN("duplex_fused: cache miss or tag mismatch, fallback to multi-step prefill\n");
        return std::nullopt;
    }

    // Perform rollover/sliding-window check BEFORE capturing canvas_pos or registering unit start
    failure.stage = "fused";
    if (!duplex_reserve_prefill(ctx_omni, params, fused_ntok, failure, llama_lock, expected_generation)) {
        return false;
    }
    n_past_0 = ctx_omni->n_past;

    if (ctx_omni->sliding_window_config.mode != "off") {
        sliding_window_register_unit_start(ctx_omni);
    }

    // Submit the full fused unit up to the context batch limit. MoE selects
    // its resident window or bulk prefill based on the resulting row count.
    const int prefill_sub_batch = omni_prefill_batch_rows(params->n_batch, (int) llama_n_batch(ctx_omni->ctx_llama));

    if (n_pos_per_embd == 4) {
        OmniCanvasPosState pos_cursor = ctx_omni->canvas_pos;
        if (ctx_omni->n_past == 0) {
            pos_cursor = {0, 0};
        }
        std::vector<llama_pos> seg_t, seg_h, seg_w, seg_z;
        seg_t.reserve((size_t) fused_ntok);
        seg_h.reserve((size_t) fused_ntok);
        seg_w.reserve((size_t) fused_ntok);
        seg_z.reserve((size_t) fused_ntok);

        for (const auto & seg : pos_segments) {
            std::vector<llama_pos> p;
            const int n_seg = seg.is_image
                ? omni_fill_mrope_pos_image_group(p, seg.img_spec, 4, pos_cursor)
                : (omni_fill_mrope_pos_1d(p, seg.n_toks, 4, pos_cursor), seg.n_toks);
            seg_t.insert(seg_t.end(), p.begin() + 0 * n_seg, p.begin() + 1 * n_seg);
            seg_h.insert(seg_h.end(), p.begin() + 1 * n_seg, p.begin() + 2 * n_seg);
            seg_w.insert(seg_w.end(), p.begin() + 2 * n_seg, p.begin() + 3 * n_seg);
            seg_z.insert(seg_z.end(), p.begin() + 3 * n_seg, p.begin() + 4 * n_seg);
        }

        std::vector<llama_pos> pos_4d;
        pos_4d.reserve((size_t) fused_ntok * 4);
        pos_4d.insert(pos_4d.end(), seg_t.begin(), seg_t.end());
        pos_4d.insert(pos_4d.end(), seg_h.begin(), seg_h.end());
        pos_4d.insert(pos_4d.end(), seg_w.begin(), seg_w.end());
        pos_4d.insert(pos_4d.end(), seg_z.begin(), seg_z.end());
        if (!prefill_with_emb_pos(ctx_omni, params, fused.data(), fused_ntok, pos_4d, prefill_sub_batch, &ctx_omni->n_past, &failure)) {
            LOG_ERR("duplex_fused: prefill_with_emb_pos failed\n");
            return false;
        }
        ctx_omni->canvas_pos = pos_cursor;
    } else {
        if (!prefill_with_emb(ctx_omni, params, fused.data(),
                              fused_ntok, prefill_sub_batch, &ctx_omni->n_past, &failure)) {
            LOG_ERR("duplex_fused: prefill_with_emb failed\n");
            return false;
        }
    }

    if (has_effective_event_text) {
        ctx_omni->force_listen_used  = ctx_omni->force_listen_count;
        ctx_omni->current_turn_ended = false;
    }

    if (ctx_omni->sliding_window_config.mode != "off") {
        std::string input_type = has_vision ? "omni" : (has_audio ? "audio" : "text");
        sliding_window_register_unit_end(ctx_omni, input_type, {}, false);
        if (!omni_requires_snapshot_rollover(ctx_omni)) {
            sliding_window_enforce(ctx_omni);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_begin).count();
#ifdef __ANDROID__
    packet->prefill_ms = ms;
    packet->prefill_tok = fused_ntok;
#endif
    {
        std::lock_guard<std::mutex> ft_lk(ctx_omni->frame_timing_mtx);
        ctx_omni->frame_timing[packet->index].ms_prefill_llm = ms;
    }
    print_with_timestamp(
        "[prof] llm prefill (fused) n_past=%d->%d tokens=%d ms=%.1f slot_proto=%d mrope=%d\n",
        n_past_0, ctx_omni->n_past,
        ctx_omni->n_past - n_past_0, ms, (int) use_slot_proto, n_pos_per_embd);
    return true;
}

static bool duplex_do_prefill_one(omni_context * ctx_omni, common_params * params,
                                  DuplexPrefillPacket * packet,
                                  int hidden_size, OmniPrefillFailure & failure,
                                  std::unique_lock<std::mutex> * llama_lock = nullptr,
                                  std::optional<uint64_t> expected_generation = std::nullopt) {
    failure.stage = "fallback";
    const auto t_begin = std::chrono::high_resolution_clock::now();
    const bool use_slot_proto = ctx_omni->duplex_slot_protocol;
    const int n_audio_tokens = (int) (packet->audio_embed.size() / hidden_size);
    const bool has_vision = !packet->vision_embed.empty();
    const std::string event_text = use_slot_proto
        ? omni_format_duplex_event_text(ctx_omni, packet->user_text)
        : packet->user_text;

    const auto tokenize = [&](const char * str) {
        return common_tokenize(ctx_omni->ctx_llama, str, false, true);
    };
    const auto unit = tokenize("<unit>");
    const auto event = tokenize(event_text.c_str());
    const auto spoken_slot = use_slot_proto ? tokenize("<ai_spoken_slot>") : llama_tokens{};
    const bool has_audio = n_audio_tokens > 0;
    const auto audio_start = has_audio && use_slot_proto ? tokenize("<user_audio_slot>") : llama_tokens{};
    const auto audio_end = has_audio && use_slot_proto ? tokenize("</user_audio_slot>") : llama_tokens{};

    int64_t unit_tokens = unit.size() + event.size() + spoken_slot.size()
                        + audio_start.size() + audio_end.size() + n_audio_tokens;
    if (has_vision) {
        unit_tokens += tokenize("<image>").size() + tokenize("</image>").size();
        if (use_slot_proto) {
            unit_tokens += tokenize("<user_video_slot>").size() + tokenize("</user_video_slot>").size();
        }
        if (packet->vision_embed.size() > 1) {
            unit_tokens += (packet->vision_embed.size() - 1) *
                (tokenize("<slice>").size() + tokenize("</slice>").size()) + tokenize("\n").size();
        }
        for (const auto & chunk : packet->vision_embed) {
            unit_tokens += chunk.size() / hidden_size;
        }
    }
    if (!duplex_reserve_prefill(ctx_omni, params, unit_tokens, failure, llama_lock, expected_generation)) {
        return false;
    }
    const int n_past_0 = ctx_omni->n_past;
    if (ctx_omni->sliding_window_config.mode != "off") {
        sliding_window_register_unit_start(ctx_omni);
    }

    const bool is_moe_runtime = !params->moe_experts.empty() || !ctx_omni->owns_model;
    int moe_win_sub_batch = 6;
    llama_moe_io_telemetry io_snap{};
    if (is_moe_runtime && llama_moe_get_io_telemetry(ctx_omni->ctx_llama, &io_snap) && io_snap.window_max_rows > 0) {
        moe_win_sub_batch = std::max(1, std::min<int>((int) io_snap.window_max_rows, 6));
    }
    const int audio_sub_batch = (is_moe_runtime && n_audio_tokens <= 36) ? moe_win_sub_batch : params->n_batch;
    const auto eval = [&](const llama_tokens & tokens) {
        return tokens.empty() || eval_tokens(ctx_omni, params, tokens, params->n_batch, &ctx_omni->n_past, false, &failure);
    };

    if (has_vision) {
        if (!omni_prefill_vision_chunks(ctx_omni, params, packet->vision_embed, packet->vision_grid,
                                        /*emit_unit_prefix=*/ true, use_slot_proto, &failure)) {
            return false;
        }
    } else if (!eval(unit)) {
        return false;
    }

    if (has_audio && (!eval(audio_start) ||
        !prefill_with_emb(ctx_omni, params, packet->audio_embed.data(), n_audio_tokens,
                          audio_sub_batch, &ctx_omni->n_past, &failure) ||
        !eval(audio_end))) {
        return false;
    }
    if (!eval(event) || !eval(spoken_slot)) {
        return false;
    }
#ifdef __ANDROID__
    packet->prefill_tok = ctx_omni->n_past - n_past_0;
#endif
    if (!event.empty()) {
        ctx_omni->force_listen_used = ctx_omni->force_listen_count;
        ctx_omni->current_turn_ended = false;
    }
    if (ctx_omni->sliding_window_config.mode != "off") {
        const std::string input_type = has_vision ? "omni" : (has_audio ? "audio" : "text");
        sliding_window_register_unit_end(ctx_omni, input_type, {}, false);
        if (!omni_requires_snapshot_rollover(ctx_omni)) {
            sliding_window_enforce(ctx_omni);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_begin).count();
#ifdef __ANDROID__
    packet->prefill_ms = ms;
#endif
    {
        std::lock_guard<std::mutex> ft_lk(ctx_omni->frame_timing_mtx);
        ctx_omni->frame_timing[packet->index].ms_prefill_llm = ms;
    }
    print_with_timestamp(
        "[prof] llm prefill n_past=%d->%d tokens=%d ms=%.1f slot_proto=%d\n",
        n_past_0, ctx_omni->n_past,
        ctx_omni->n_past - n_past_0, ms, (int) use_slot_proto);
    return true;
}

// ---------------------------------------------------------------------------
// llm thread 的辅助：执行一轮 duplex decode。
// 语义与老 stream_decode 的 duplex 分支（L9398-L9817 + 尾部 response unit 注册 + 
// round boundary）一致，但抽掉了 simplex 相关分支与冗余的 llama_mtx 加锁，
// 因为新路径下 ctx_llama 已由 llm 线程独占。
// 返回 false 表示内部异常或被 break 打断。
// ---------------------------------------------------------------------------
bool duplex_do_decode(omni_context * ctx_omni, common_params * params,
                             const std::string & debug_dir, int round_idx, bool generate_audio, uint64_t perf_turn_id, uint64_t audio_generation) {
    if (!omni_audio_current(ctx_omni, audio_generation)) {
        return false;
    }
    int32_t first_bundle_tokens = 7;
    int32_t configured_bundle_tokens;
    if (common_runtime_config::parse_i32_env(
            common_runtime_config::raw_env("OMNI_TTS_FIRST_BUNDLE_TOKENS"), configured_bundle_tokens)) {
        first_bundle_tokens = std::clamp(configured_bundle_tokens, 1, 7);
    }
    const bool emit_tts = generate_audio && ctx_omni->use_tts;
    const bool snapshot_rollover = omni_requires_snapshot_rollover(ctx_omni);
    const char * step0_env = common_runtime_config::raw_env("OMNI_DSPARK_STEP0_SPEC");
    const bool step0_spec = omni_duplex_step0_spec_safe(
        step0_env && std::strcmp(step0_env, "1") == 0, snapshot_rollover,
        ctx_omni->n_past, ctx_omni->n_keep, params->n_ctx);
    const int sample_limit = duplex_kv_capacity(ctx_omni, params) - duplex_unit_close_tokens;
    const int verify_limit = std::min(sample_limit, duplex_rollover_threshold(ctx_omni, params));
    const int target_batch = (int) llama_n_batch(ctx_omni->ctx_llama);
    const int target_ubatch = (int) llama_n_ubatch(ctx_omni->ctx_llama);
    const int rollback_rows = (int) llama_n_rs_seq(ctx_omni->ctx_llama);
    const int moe_rows = llama_moe_window_max_rows(ctx_omni->ctx_llama);
    // ---- 轮次同步（与老 stream_decode 对齐） ----
    if (round_idx >= 0) {
        if (ctx_omni->simplex_round_idx != round_idx) {
            print_with_timestamp("Duplex decode: sync round_idx %d -> %d\n",
                                 ctx_omni->simplex_round_idx, round_idx);
            ctx_omni->simplex_round_idx = round_idx;
            ctx_omni->wav_turn_base     = round_idx * 1000;
        }
    }

    ctx_omni->stream_decode_start_time = std::chrono::high_resolution_clock::now();
    auto t_dec_begin = ctx_omni->stream_decode_start_time;
    int  n_past_dec_0 = ctx_omni->n_past;

    int spec_drafted_total = 0;
    int spec_accepted_total = 0;
    const auto & spec_types = params->speculative.types;
    const bool use_dspark = std::find(spec_types.begin(), spec_types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
                           != spec_types.end();
    auto & b1 = ctx_omni->last_decode_b1;
    b1 = {};
#ifdef __ANDROID__
    int perf_decode_tok = 0;
    bool perf_final_queued = false;
    bool perf_eot = false;
    int verify_calls = 0;
    double draft_ms = 0, verify_ms = 0, tts_wait_ms = 0;
    const auto elapsed_ms = [](std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    const auto finish_perf = [&](const char * outcome) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_dec_begin).count();
        ctx_omni->duplex_perf.record(perf_turn_id, [&](OmniDuplexPerf::Turn & turn) {
            turn.decode_ms += ms;
            turn.decode_tok += perf_decode_tok;
            turn.draft_ms += draft_ms;
            turn.verify_ms += verify_ms;
            turn.add(b1);
            turn.verify_calls += verify_calls;
            turn.tts_wait_ms += tts_wait_ms;
            if (use_dspark) {
                turn.dspark_drafted += spec_drafted_total;
                turn.dspark_accepted += spec_accepted_total;
            }
        });
        if (outcome && !ctx_omni->generation_interrupted()) {
            ctx_omni->duplex_perf.finish(perf_turn_id, outcome, perf_final_queued);
        }
    };
#endif

    print_with_timestamp("Duplex decode: start, n_past=%d, n_keep=%d, n_ctx=%d\n",
                         ctx_omni->n_past, ctx_omni->n_keep, params->n_ctx);

    // duplex 下 llm_generation_done 不重置（与老路径对齐）
    ctx_omni->ended_with_listen = false;

    // The LLM worker consumes break_event at request boundaries. A new
    // interruption arriving during this decode must stay latched.
    // 清空上一轮 text 残留
    {
        std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
        ctx_omni->text_queue.clear();
        ctx_omni->text_done_flag  = false;
        ctx_omni->text_streaming  = true;
    }

    if (emit_tts) {
        ctx_omni->set_speech_done(false);
    }

    // decode 开始时的 cache 长度（prefill 已完成写入，这里取值才准确）
    ctx_omni->begin_decode_metrics();
    int decode_start_cache_len = ctx_omni->n_past;

    const auto fail_decode = [&] {
        {
            std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
            ctx_omni->text_queue.clear();
            ctx_omni->text_done_flag = true;
            ctx_omni->text_streaming = false;
        }
        ctx_omni->text_cv.notify_all();
#ifdef __ANDROID__
        finish_perf("error");
#endif
        return false;
    };

    const auto recover_verify_failure = [&] {
        stop_speek(ctx_omni);
        // stop_speek invalidated queued PCM and arranged for the speech workers
        // to reset independently. Restore the target prefix before the next frame.
        if (!omni_restore_system_state_snapshot(ctx_omni, /*reset_tts_and_t2w=*/ false)) {
            ctx_omni->system_snapshot_restore_failed = true;
        }
        if (ctx_omni->ctx_spec) {
            omni_suspend_draft(ctx_omni);
        }
    };

    const auto eval_unit_close = [&](llama_token prefix) {
        llama_tokens tokens;
        if (prefix >= 0) {
            tokens.push_back(prefix);
        }
        if (ctx_omni->duplex_slot_protocol && ctx_omni->slot_token_ai_spoken_end >= 0) {
            tokens.push_back(ctx_omni->slot_token_ai_spoken_end);
        }
        if (ctx_omni->special_token_unit_end >= 0) {
            tokens.push_back(ctx_omni->special_token_unit_end);
        }
        if (tokens.empty()) {
            return true;
        }
        const int batch_rows = omni_prefill_batch_rows(target_batch,
            moe_rows > 0 ? std::min(target_ubatch, moe_rows) : target_ubatch);
        if (!eval_tokens(ctx_omni, params, std::move(tokens), batch_rows, &ctx_omni->n_past)) {
            // The caller holds llama_mtx. Earlier close slices may already
            // have advanced KV, Canvas positions and speculative history.
            recover_verify_failure();
            return false;
        }
        return true;
    };

    const int max_tgt_len = params->n_predict < 0 ? params->n_ctx : params->n_predict;
    // ---- force_listen：会话开局强制 LISTEN N 次 ----
    if (max_tgt_len > 0 && ctx_omni->force_listen_used < ctx_omni->force_listen_count) {
        ctx_omni->force_listen_used++;
        {
            std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
            const llama_token listen = ctx_omni->special_token_listen;
            if (listen >= 0) {
                common_sampler_accept(ctx_omni->ctx_sampler, listen, true);
            }
            if (!eval_unit_close(listen)) {
                return fail_decode();
            }
#ifdef __ANDROID__
            perf_decode_tok += listen >= 0;
#endif
        }
        ctx_omni->slide_last_was_listen = true;
        ctx_omni->ended_with_listen     = true;
        ctx_omni->current_turn_ended    = ctx_omni->ls_binary_mode ? true : false;
        if (emit_tts) {
            ctx_omni->set_speech_done(true);
        }
        print_with_timestamp("Duplex decode: force_listen %d/%d, emit __IS_LISTEN__\n",
                             ctx_omni->force_listen_used, ctx_omni->force_listen_count);
        {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->publish_kv_length();
            ctx_omni->tool_call_parse_state = {};
            ctx_omni->live_duplex_spoken_text.clear();
            ctx_omni->live_duplex_is_speaking = false;
            ctx_omni->live_duplex_reset_on_next_speak = false;
            ctx_omni->text_queue.push_back("__IS_LISTEN__");
            ctx_omni->text_done_flag = true;
            ctx_omni->text_streaming = false;
            ctx_omni->text_cv.notify_all();
        }
#ifdef __ANDROID__
        finish_perf("listen");
#endif
        return true;
    }

    // ---- 采样主循环（搬自老 stream_decode duplex 分支） ----
    bool llm_finish                  = false;
    bool decode_ok                   = true;
    bool local_is_end_of_turn        = false;
    int  current_chunk_tokens        = 0;
    const int max_chunk_tokens       = ctx_omni->max_new_speak_tokens_per_chunk;
    bool chunk_limit_reached         = false;
    const struct llama_model * tgt_model = llama_get_model(ctx_omni->ctx_llama);
    const struct llama_vocab * tgt_vocab = llama_model_get_vocab(tgt_model);
    const int llm_n_embd                 = llama_model_n_embd(tgt_model);
    const int n_pos_per_embd             = omni_model_n_pos_per_embd(tgt_model);
    int  chunk_decode_step           = 0;
    bool has_pending_tok             = false;
    llama_token pending_tok          = 0;
    int32_t last_valid_logit_row     = -1;
    int  spec_verify_calls           = 0;

    auto token_to_piece_str = [&](llama_token id) -> std::string {
        if (tgt_vocab && llama_vocab_is_eog(tgt_vocab, id)) {
            return "</s>";
        }
        return common_token_to_piece(ctx_omni->ctx_llama, id);
    };

    const auto sample_anchor = [&] {
        auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
        if (has_pending_tok) {
            has_pending_tok = false;
            common_sampler_accept(ctx_omni->ctx_sampler, pending_tok, true);
            return pending_tok;
        }
        if (last_valid_logit_row < 0) {
            return sample_omni_token(ctx_omni->ctx_sampler, ctx_omni, chunk_decode_step);
        }
        if (float * logits = llama_get_logits_ith(ctx_omni->ctx_llama, last_valid_logit_row)) {
            omni_apply_duplex_step_logit_masks(ctx_omni, logits, chunk_decode_step);
        }
        const llama_token id = common_sampler_sample(ctx_omni->ctx_sampler, ctx_omni->ctx_llama, last_valid_logit_row);
        common_sampler_accept(ctx_omni->ctx_sampler, id, true);
        return id;
    };

    const auto interrupted = [&] {
        return ctx_omni->generation_interrupted() || !omni_audio_current(ctx_omni, audio_generation);
    };
    auto * speech_queue = emit_tts && ctx_omni->tts_thread_info ? ctx_omni->tts_thread_info->stage.get() : nullptr;
    struct Bundle {
        std::string response;
        std::vector<llama_token> ids;
        std::vector<float> hidden;
        std::string spoken_text;
        int n_past = 0;
    };
    const auto publish_bundle = [&](Bundle & bundle, bool llm_finish, bool local_is_end_of_turn) {
        auto & response = bundle.response;
        // 清理 response 中的特殊结束 token
        {
            static const std::vector<std::string> end_tokens = {
                "<|tts_eos|>", "</s>", "<|listen|>", "<|turn_eos|>",
                "<|chunk_eos|>", "<|chunk_tts_eos|>"
            };
            for (const auto & t : end_tokens) {
                size_t p = response.find(t);
                if (p != std::string::npos) response = response.substr(0, p);
            }
            static const std::vector<std::string> inline_tokens = {
                "<|speak|>", "<think>", "</think>"
            };
            for (const auto & tok : inline_tokens) {
                size_t pos = response.find(tok);
                while (pos != std::string::npos) {
                    response.erase(pos, tok.length());
                    pos = response.find(tok);
                }
            }
        }

        // 推送到 text_queue（SSE / pollResult）
        if (!response.empty()) {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->publish_kv_length();
            ctx_omni->text_queue.push_back(response);
            ctx_omni->text_cv.notify_all();
        }


#ifdef __ANDROID__
        perf_eot |= local_is_end_of_turn;
#endif
        // 推送到 TTS queue（仅在存在有效口语 token 或需收尾 flush 时推送）
        if (emit_tts && ctx_omni->tts_thread_info
            && (!bundle.ids.empty() || local_is_end_of_turn))
        {
            auto llm_out = std::make_unique<LLMOut>();
            llm_out->perf_turn_id    = perf_turn_id;
            llm_out->timing          = {ctx_omni->stream_decode_start_time, ctx_omni->wav_turn_base};
            llm_out->audio_generation = audio_generation;
            llm_out->text            = std::move(bundle.spoken_text);
            llm_out->n_past          = bundle.n_past;
            llm_out->llm_finish      = llm_finish;
            llm_out->debug_dir       = debug_dir;
            llm_out->token_ids       = std::move(bundle.ids);
            llm_out->hidden_states   = std::move(bundle.hidden);
            llm_out->n_embd          = llm_n_embd;
            llm_out->is_end_of_turn  = local_is_end_of_turn;
#ifdef __ANDROID__
            perf_final_queued |= local_is_end_of_turn && ctx_omni->t2w_thread_info &&
                                 !ctx_omni->use_python_token2wav;
            const auto tts_wait_start = std::chrono::steady_clock::now();
#endif

            auto & tts = *ctx_omni->tts_thread_info;
            if (tts.stage) {
                if (!omni_push_speech(*tts.stage, {audio_generation, local_is_end_of_turn, std::move(llm_out)})) {
                    return false;
                }
            } else {
                std::unique_lock<std::mutex> lock(tts.mtx);
                ctx_omni->tts_thread_info->cv.wait(lock, [&]{
                    return !ctx_omni->tts_thread_running || interrupted() ||
                        ctx_omni->tts_thread_info->queue.size() < (size_t)ctx_omni->tts_thread_info->MAX_QUEUE_SIZE;
                });
                if (!ctx_omni->tts_thread_running || interrupted()) {
                    return false;
                }
                tts.queue.push(llm_out.get());
                llm_out.release();
                lock.unlock();
                tts.cv.notify_all();
            }
#ifdef __ANDROID__
            tts_wait_ms += elapsed_ms(tts_wait_start);
#endif
        }

        return true;
    };

    for (int il = 0; ; ) {
        if (interrupted()) {
            {
                std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                ctx_omni->tool_call_parse_state = {};
                ctx_omni->live_duplex_spoken_text.clear();
                ctx_omni->live_duplex_is_speaking = false;
                ctx_omni->live_duplex_reset_on_next_speak = false;
            }
            llm_finish = true;
            break;
        }

        Bundle bundle;
        std::vector<Bundle> pending_bundles;
        std::vector<size_t> piece_lengths;
        int total_tokens_generated = 0;
        const auto remaining_tokens = [&] {
            return max_tgt_len - il - total_tokens_generated;
        };
        local_is_end_of_turn = false;
        int cur_step_size = il == 0 ? first_bundle_tokens : 7;
        bool unit_closed = false;

        const auto publish_pending = [&] {
            for (auto & pending : pending_bundles) {
                if (interrupted() || !publish_bundle(pending, false, false)) {
                    return false;
                }
            }
            pending_bundles.clear();
            return true;
        };

        const auto stage_full_bundles = [&](int token_past) {
            // Tool-call parsing can release multiple held pieces on one row.
            // Split the token IDs, hidden rows and text at the same boundary.
            while (bundle.ids.size() >= (size_t) cur_step_size) {
                if (bundle.ids.size() == (size_t) cur_step_size &&
                    (chunk_limit_reached || remaining_tokens() <= 0)) {
                    break;
                }
                if (bundle.ids.size() == (size_t) cur_step_size) {
                    bundle.n_past = token_past;
                    pending_bundles.push_back(std::move(bundle));
                    bundle = {};
                    piece_lengths.clear();
                    il += total_tokens_generated;
                    total_tokens_generated = 0;
                    cur_step_size = 7;
                    break;
                }
                Bundle next;
                const auto id_end = bundle.ids.begin() + cur_step_size;
                const auto hidden_end = bundle.hidden.begin() + (size_t) cur_step_size * llm_n_embd;
                const auto pieces_end = piece_lengths.begin() + cur_step_size;
                const size_t text_end = std::accumulate(piece_lengths.begin(), pieces_end, size_t{0});
                next.ids.assign(bundle.ids.begin(), id_end);
                next.hidden.assign(bundle.hidden.begin(), hidden_end);
                next.spoken_text = bundle.spoken_text.substr(0, text_end);
                next.response = std::move(bundle.response);
                next.n_past = token_past;
                bundle.ids.erase(bundle.ids.begin(), id_end);
                bundle.hidden.erase(bundle.hidden.begin(), hidden_end);
                bundle.spoken_text.erase(0, text_end);
                piece_lengths.erase(piece_lengths.begin(), pieces_end);
                bundle.response.clear();
                pending_bundles.push_back(std::move(next));
                il += total_tokens_generated;
                total_tokens_generated = 0;
                cur_step_size = 7;
            }
        };

        // Shared bit-exact per-token commit logic used by both B=1 and multi-token DSpark verify
        auto commit_decoded_token = [&](llama_token sampled_token,
                                        const char * tmp,
                                        const float * hidden_row, int token_past) -> bool {
            chunk_decode_step++;
            total_tokens_generated++;
#ifdef __ANDROID__
            perf_decode_tok += tmp != nullptr;
#endif

            const int spoken = omni_collect_spoken_token(
                ctx_omni, sampled_token, tmp, hidden_row, llm_n_embd,
                bundle.ids, bundle.hidden, bundle.spoken_text, &piece_lengths);
            current_chunk_tokens += spoken;
            if (max_chunk_tokens > 0 && current_chunk_tokens >= max_chunk_tokens) {
                chunk_limit_reached = true;
            }

            if (tmp == nullptr) {
                LOG_ERR("Duplex decode: token evaluation failed\n");
                decode_ok = false;
                return false;
            }

            OmniTokenType token_type = get_token_type(ctx_omni, sampled_token);

            if (token_type == OmniTokenType::TURN_EOS
                || token_type == OmniTokenType::TTS_EOS
                || token_type == OmniTokenType::EOS) {
                local_is_end_of_turn           = true;
                ctx_omni->current_turn_ended   = true;
                {
                    std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                    ctx_omni->live_duplex_reset_on_next_speak = true;
                }
            } else if (token_type == OmniTokenType::LISTEN) {
                if (!ctx_omni->slide_last_was_listen.load() && !ctx_omni->current_turn_ended.load()) {
                    local_is_end_of_turn = true;
                    print_with_timestamp("Duplex decode: LISTEN after SPEAK, flush TTS\n");
                }
            }

            if (omni_is_end_token(ctx_omni, sampled_token)) {
                llm_finish = true;

                if (token_type == OmniTokenType::TURN_EOS
                    || token_type == OmniTokenType::TTS_EOS
                    || token_type == OmniTokenType::EOS) {
                    ctx_omni->current_turn_ended = true;
                    std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                    ctx_omni->live_duplex_reset_on_next_speak = true;
                }

                if (token_type == OmniTokenType::LISTEN) {
                    ctx_omni->ended_with_listen     = true;
                    ctx_omni->slide_last_was_listen = true;
                    {
                        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                        ctx_omni->live_duplex_spoken_text.clear();
                        ctx_omni->live_duplex_is_speaking = false;
                        ctx_omni->live_duplex_reset_on_next_speak = false;
                    }
                } else {
                    ctx_omni->slide_last_was_listen = false;
                }
                return false;  // do not append end token to response
            }

            bundle.response += tmp;
            stage_full_bundles(token_past);
            return true;
        };

        while (bundle.ids.size() < (size_t) cur_step_size && total_tokens_generated < 96 && !llm_finish
               && remaining_tokens() > 0 && !interrupted() && !chunk_limit_reached)
        {
            if (!publish_pending()) {
                decode_ok = false;
                break;
            }
            auto decode_work = LLMSpeechQueue::measure_work(speech_queue, LLMSpeechQueue::Stage::producer);
            if (snapshot_rollover && ctx_omni->n_past >= sample_limit) {
                // Leave room to close the live unit. The next prefill can
                // reclaim KV without losing the frame that drives this reply.
                chunk_limit_reached = true;
                local_is_end_of_turn = true;
                ctx_omni->current_turn_ended = true;
                break;
            }

            // Both paths sample the same target anchor, including the step-0
            // binary decision. End anchors use the unit close without hidden rows.
            if (!omni_duplex_can_speculate(chunk_decode_step, ctx_omni->ctx_spec != nullptr,
                    ctx_omni->spec_suspended, step0_spec)) {
                std::unique_lock<std::mutex> llama_lock(ctx_omni->llama_mtx);
                const llama_token sampled_token = sample_anchor();
                const std::string piece = token_to_piece_str(sampled_token);
                float * hidden_states = nullptr;
                bool eval_ok;
                if (omni_is_end_token(ctx_omni, sampled_token)) {
                    if (!eval_unit_close(sampled_token)) {
                        return fail_decode();
                    }
                    eval_ok = unit_closed = true;
                } else {
#ifdef __ANDROID__
                    const auto b1_start = std::chrono::steady_clock::now();
#endif
                    eval_ok = eval_id_with_hidden(ctx_omni, params, sampled_token, &ctx_omni->n_past, hidden_states);
#ifdef __ANDROID__
                    const double b1_elapsed = elapsed_ms(b1_start);
#else
                    const double b1_elapsed = 0;
#endif
                    b1.record(OmniDuplexB1Stats::target_only_reason(chunk_decode_step,
                        ctx_omni->ctx_spec != nullptr, ctx_omni->spec_suspended), b1_elapsed);
                }
                last_valid_logit_row = -1;
                has_pending_tok = false;
                llama_lock.unlock();

                const bool keep_going = commit_decoded_token(
                    sampled_token, eval_ok ? piece.c_str() : nullptr, hidden_states, ctx_omni->n_past);
                free(hidden_states);
                if (!keep_going) {
                    break;
                }
                continue;
            }

            // Eligible steps with a live speculative context:
            // Multi-token DSpark / common_speculative draft + single-batch verify with multi-row hidden states
            {
                std::unique_lock<std::mutex> llama_lock(ctx_omni->llama_mtx);

                const int reply_rows = omni_duplex_reply_rows(max_chunk_tokens, current_chunk_tokens,
                    total_tokens_generated, remaining_tokens());
                // Shorten verification at the live unit boundary. Start KV
                // rollover only on the next unit when snapshot protection is on.
                const int kv_rows = snapshot_rollover
                    ? verify_limit - ctx_omni->n_past : target_batch;
                int n_draft_req = omni_duplex_draft_count(params->speculative.draft.n_max,
                    reply_rows, target_batch, target_ubatch, rollback_rows, moe_rows, kv_rows);
                if (!snapshot_rollover &&
                    !kv_cache_slide_window(ctx_omni, params, n_draft_req + 1, nullptr, &llama_lock, audio_generation)) {
                    decode_ok = false;
                    break;
                }

                auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/true);
                const llama_token anchor_tok = sample_anchor();
                if (omni_is_end_token(ctx_omni, anchor_tok)) {
                    const std::string piece = token_to_piece_str(anchor_tok);
                    if (!eval_unit_close(anchor_tok)) {
                        return fail_decode();
                    }
                    unit_closed = true;
                    htp_guard.release();
                    llama_lock.unlock();
                    commit_decoded_token(anchor_tok, piece.c_str(), nullptr, ctx_omni->n_past);
                    break;
                }

                OmniCanvasPosState start_pos_state = ctx_omni->canvas_pos;
                if (n_pos_per_embd == 1) {
                    start_pos_state.pos      = ctx_omni->n_past;
                    start_pos_state.text_pos = ctx_omni->n_past;
                } else if (ctx_omni->n_past == 0) {
                    start_pos_state = {0, 0};
                }
                const llama_pos base_pos = start_pos_state.pos;

                llama_tokens draft_tokens;
                bool empty_confidence = false;
                if (n_draft_req > 0 && params != nullptr && !ctx_omni->spec_suspended) {
                    const bool spec_deterministic =
                        params->sampling.temp <= 0.0f ||
                        params->sampling.seed != LLAMA_DEFAULT_SEED;
                    auto & dp = common_speculative_get_draft_params(ctx_omni->ctx_spec, 0);
                    dp = {};
                    dp.drafting      = true;
                    dp.n_max         = n_draft_req;
                    dp.n_past        = base_pos;
                    dp.id_last       = anchor_tok;
                    dp.prompt        = &ctx_omni->spec_prompt_tokens;
                    dp.result        = &draft_tokens;
                    dp.p_min         = params->speculative.draft.p_min;
                    if (use_dspark) {
                        dp.duplex_first_row_p_min_cal = true;
                        dp.eff_window_slots = llama_context_get_pressure_stats(ctx_omni->ctx_llama).moe_window_slots_cur;
                    }
                    dp.deterministic = spec_deterministic;

                    llama_moe_prefetch_anchor(ctx_omni->ctx_llama, &anchor_tok, 1);
#ifdef __ANDROID__
                    const auto draft_start = std::chrono::steady_clock::now();
#endif
                    common_speculative_draft(ctx_omni->ctx_spec);
                    empty_confidence = draft_tokens.empty() && dp.first_row_confidence_rejected;
#ifdef __ANDROID__
                    draft_ms += elapsed_ms(draft_start);
#endif
                    dp = {};

                    // Remove temporary draft denoising block KV rows [base_pos, -1) from ctx_dft
                    if (ctx_omni->ctx_dft != nullptr) {
                        llama_memory_t dft_mem = llama_get_memory(ctx_omni->ctx_dft);
                        if (!dft_mem || !llama_memory_seq_rm(dft_mem, 0, base_pos, -1)) {
                            omni_suspend_draft(ctx_omni);
                            draft_tokens.clear();
                            empty_confidence = false; // cleanup failure takes precedence
                        }
                    }

                    if ((int) draft_tokens.size() > n_draft_req) {
                        draft_tokens.resize((size_t) n_draft_req);
                    }
                    if (ctx_omni->duplex_slot_protocol) {
                        const auto terminal = std::find_if(draft_tokens.begin(), draft_tokens.end(),
                            [&](llama_token token) { return omni_is_end_token(ctx_omni, token); });
                        if (terminal != draft_tokens.end()) {
                            draft_tokens.erase(terminal + 1, draft_tokens.end());
                        }
                    }
                }

                // Clean fallback to 1-token target evaluation whenever draft returns empty
                if (draft_tokens.empty()) {
                    float * hidden_states = nullptr;
#ifdef __ANDROID__
                    const auto b1_start = std::chrono::steady_clock::now();
#endif
                    const bool eval_ok = eval_id_with_hidden(
                        ctx_omni, params, anchor_tok, &ctx_omni->n_past, hidden_states);
#ifdef __ANDROID__
                    const double b1_elapsed = elapsed_ms(b1_start);
#else
                    const double b1_elapsed = 0;
#endif
                    b1.record(n_draft_req == 0 ? OmniDuplexB1Stats::no_rows : OmniDuplexB1Stats::empty_draft,
                        b1_elapsed, empty_confidence);
                    last_valid_logit_row = -1;
                    has_pending_tok      = false;
                    const std::string piece = eval_ok ? token_to_piece_str(anchor_tok) : std::string();
                    htp_guard.release();
                    llama_lock.unlock();

                    const bool keep_going = commit_decoded_token(
                        anchor_tok, eval_ok ? piece.c_str() : nullptr, hidden_states, ctx_omni->n_past);
                    if (hidden_states != nullptr) {
                        free(hidden_states);
                        hidden_states = nullptr;
                    }
                    if (!keep_going) {
                        break;
                    }
                    continue;
                }

                // Verify k + 1 tokens [anchor_tok, draft_0 .. draft_{k-1}] in ONE target llama_decode batch
                const int k        = (int) draft_tokens.size();
                const int n_verify = k + 1;

                OmniCanvasPosState verify_start = ctx_omni->canvas_pos;
                if (n_pos_per_embd == 1) {
                    verify_start.pos      = ctx_omni->n_past;
                    verify_start.text_pos = ctx_omni->n_past;
                } else if (ctx_omni->n_past == 0) {
                    verify_start = {0, 0};
                }

                std::vector<llama_token> verify_tokens((size_t) n_verify);
                verify_tokens[0] = anchor_tok;
                for (int i = 0; i < k; ++i) {
                    verify_tokens[(size_t) i + 1] = draft_tokens[(size_t) i];
                }

                OmniCanvasPosState batch_pos_cursor = verify_start;
                std::vector<llama_pos> verify_pos;
                omni_fill_mrope_pos_1d(verify_pos, n_verify, n_pos_per_embd, batch_pos_cursor);

                llama_seq_id seq_zero = 0;
                std::vector<int32_t> n_seq_id((size_t) n_verify, 1);
                std::vector<llama_seq_id *> seq_id((size_t) n_verify, &seq_zero);
                std::vector<int8_t> logits_mask((size_t) n_verify, 1);

                llama_batch verify_batch = {
                    /* .n_tokens = */ (int32_t) n_verify,
                    /* .token    = */ verify_tokens.data(),
                    /* .embd     = */ nullptr,
                    /* .pos      = */ verify_pos.data(),
                    /* .n_seq_id = */ n_seq_id.data(),
                    /* .seq_id   = */ seq_id.data(),
                    /* .logits   = */ logits_mask.data(),
                };

                llama_set_embeddings(ctx_omni->ctx_llama, true);
#ifdef __ANDROID__
                const auto verify_timer_start = std::chrono::steady_clock::now();
#endif
                const int dec_rc = llama_decode(ctx_omni->ctx_llama, verify_batch);
#ifdef __ANDROID__
                ++verify_calls;
                verify_ms += elapsed_ms(verify_timer_start);
#endif
                llama_set_embeddings(ctx_omni->ctx_llama, false);

                if (dec_rc != 0) {
                    LOG_ERR("Duplex decode: speculative verify llama_decode failed (rc=%d, n_verify=%d)\n",
                            dec_rc, n_verify);
                    recover_verify_failure();
                    decode_ok = false;
                    break;
                }

                spec_verify_calls  += 1;
                spec_drafted_total += k;

                // Every verify token requested an output in batch order.
                // Fetch the contiguous hidden rows with a single output wait.
                const float * verify_hidden = llama_get_embeddings(ctx_omni->ctx_llama);
                const size_t hidden_stride = (size_t) llama_model_n_embd_out(tgt_model);

                int  n_committed     = 0;
                int  n_draft_acc     = 0;
                bool stopped_on_tok  = false;

                for (int i = 0; i < n_verify; ++i) {
                    const llama_token cur_tok = verify_tokens[(size_t) i];
                    const std::string piece   = token_to_piece_str(cur_tok);
                    const float * emb_row     = verify_hidden ? verify_hidden + i * hidden_stride : nullptr;

                    n_committed = i + 1;
                    if (i > 0) {
                        n_draft_acc = i;
                    }

                    const bool keep_going = commit_decoded_token(
                        cur_tok, piece.c_str(), emb_row, ctx_omni->n_past + i + 1);
                    if (!keep_going) {
                        stopped_on_tok       = true;
                        has_pending_tok      = false;
                        last_valid_logit_row = i;
                        break;
                    }
                    if (bundle.ids.size() >= (size_t) cur_step_size || remaining_tokens() <= 0 ||
                        total_tokens_generated >= 96 || chunk_limit_reached || interrupted()) {
                        has_pending_tok      = false;
                        last_valid_logit_row = i;
                        break;
                    }

                    // Apply duplex decode step >= 1 logit masks on row i and sample target's next token
                    float * row_logits = llama_get_logits_ith(ctx_omni->ctx_llama, i);
                    if (row_logits != nullptr) {
                        omni_apply_duplex_step_logit_masks(ctx_omni, row_logits, chunk_decode_step);
                    }
                    const llama_token target_next = common_sampler_sample(
                        ctx_omni->ctx_sampler, ctx_omni->ctx_llama, i);
                    if (i < k && target_next == verify_tokens[(size_t) i + 1]) {
                        common_sampler_accept(ctx_omni->ctx_sampler, target_next, true);
                        // Draft token i+1 accepted by target verifier -> continue to next row!
                        continue;
                    }

                    // First mismatch (i < k) OR all k drafts accepted with bonus token (i == k)
                    pending_tok          = target_next;
                    has_pending_tok      = true;
                    last_valid_logit_row = i;
                    break;
                }

                if (!omni_commit_verified_prefix(*ctx_omni, verify_batch, n_committed, verify_start)) {
                    recover_verify_failure();
                    decode_ok = false;
                    break;
                }
                if (!ctx_omni->spec_suspended) {
                    common_speculative_set_verified(ctx_omni->ctx_spec, 0, (uint16_t) k);
                    common_speculative_accept(ctx_omni->ctx_spec, 0, (uint16_t) n_draft_acc);
                }
                spec_accepted_total += n_draft_acc;

                if (stopped_on_tok) {
                    break;
                }
            }
        }

        if (!decode_ok || interrupted()) {
            decode_ok = false;
            break;
        }

        const bool force_chunk_end = chunk_limit_reached && !llm_finish;
        if (force_chunk_end) {
            llm_finish = true;
            current_chunk_tokens = 0;
        }
        if (remaining_tokens() <= 0 && !ctx_omni->ended_with_listen) {
            llm_finish = true;
            local_is_end_of_turn = true;
            ctx_omni->current_turn_ended = true;
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->live_duplex_reset_on_next_speak = true;
        }
        if (llm_finish && !unit_closed) {
            std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
            if (!eval_unit_close(force_chunk_end ? ctx_omni->special_token_chunk_eos : -1)) {
                return fail_decode();
            }
        }

        if (!publish_pending()) {
            decode_ok = false;
            break;
        }
        il += total_tokens_generated;

        if (ctx_omni->ended_with_listen) {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->publish_kv_length();
            ctx_omni->text_queue.push_back("__IS_LISTEN__");
            ctx_omni->text_cv.notify_all();
        }
        bundle.n_past = ctx_omni->n_past;
        decode_ok = publish_bundle(bundle, llm_finish, local_is_end_of_turn);
        if (!decode_ok || llm_finish) break;
    }

    // ---- 推送轮次结束标记 ----
    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        if (!decode_ok) {
            ctx_omni->text_queue.clear();
        } else if (!ctx_omni->ended_with_listen) {
            ctx_omni->publish_kv_length();
            ctx_omni->text_queue.push_back("__END_OF_TURN__");
        }
        ctx_omni->text_done_flag = true;
        ctx_omni->text_cv.notify_all();
        ctx_omni->text_streaming = false;
    }

    // ---- response unit 注册 ----
    if (decode_ok && ctx_omni->sliding_window_config.mode != "off") {
        int response_len = ctx_omni->n_past - decode_start_cache_len;
        if (response_len > 0) {
            UnitEntry entry;
            entry.unit_id   = ctx_omni->next_unit_id++;
            entry.length    = response_len;
            entry.type      = "response";
            entry.is_listen = ctx_omni->ended_with_listen.load();
            entry.turn_id   = ctx_omni->current_turn_id;
            ctx_omni->unit_history.push_back(entry);
            print_with_timestamp(
                "[SW] duplex register response unit: unit_id=%d len=%d is_listen=%d turn_id=%d\n",
                entry.unit_id, entry.length, (int)entry.is_listen, entry.turn_id);
        }
    }

    // ---- round boundary（duplex 下仅在 LISTEN 结束时记录） ----
    if (ctx_omni->ended_with_listen) {
        ctx_omni->round_start_positions.push_back(ctx_omni->n_past);
        print_with_timestamp("Duplex decode: round boundary at n_past=%d, total=%zu\n",
                             ctx_omni->n_past, ctx_omni->round_start_positions.size());
        ctx_omni->current_turn_id++;
    }

    auto t_dec_end = std::chrono::high_resolution_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_begin).count();
    print_with_timestamp(
        "[prof] llm decode n_past=%d->%d tokens=%d ms=%.1f listen=%d spec_verify=%d spec_acc=%d/%d\n",
        n_past_dec_0, ctx_omni->n_past, ctx_omni->n_past - n_past_dec_0,
        dec_ms, (int)ctx_omni->ended_with_listen.load(),
        spec_verify_calls, spec_accepted_total, spec_drafted_total);
    ctx_omni->publish_kv_length();
#ifdef __ANDROID__
    finish_perf(!decode_ok ? "error" : ctx_omni->ended_with_listen ? "listen" : (perf_eot ? "done" : nullptr));
#endif
    return decode_ok;
}

// ---------------------------------------------------------------------------
// llm thread 主循环
//
// 严格 1:1 配对语义：每次 pending_decode 出现时，最多消费 *一个* prefill packet
// 然后做 decode。这是 duplex 正确性的关键：
//   - 如果 drain 多个 packet 再 decode，KV 会被后续 chunk 的 prefill 污染；
//   - 如果 decode 先于对应 prefill 执行，KV 缺少本轮 chunk 的上下文。
//
// chunk 0（index=0，system prompt 初始化轮）由 stream_prefill 的老路径直接
// 在 ctx_llama 上 eval，不走 encoder/llm_thread，此时 in_flight=0，
// duplex_decode 进来时 llm_thread 直接 decode 不消费 packet。
//
// Each later decode waits for at most one assembled frame before running.
// Caller holds llm_mtx. Encoders retire obsolete frames still in their lanes.
static void duplex_discard_stale_prefill(omni_context * ctx, DuplexPipeline & dup) {
    int discarded = 0;
    while (!dup.prefill_queue.empty() && !omni_audio_current(ctx, dup.prefill_queue.front()->generation)) {
        dup.prefill_queue.pop();
        ++discarded;
    }
    if (discarded > 0) {
        dup.in_flight_prefill.fetch_sub(discarded);
        dup.in_flight_cv.notify_all();
    }
    while (!dup.legacy_frames.empty() && !omni_audio_current(ctx, dup.legacy_frames.front().generation)) {
        dup.legacy_frames.pop_front();
    }
}

static void duplex_llm_thread_func(omni_context * ctx_omni, common_params * params) {
    if (ctx_omni && ctx_omni->params && ctx_omni->params->cpuparams.mask_valid) {
        llama_set_current_thread_name("omni-duplex-llm");
        omni_apply_ctx_cpu_affinity(ctx_omni);
    } else {
        llama_configure_worker_thread("omni-duplex-llm", llama_worker_class::inference);
    }
    print_with_timestamp("Duplex: llm_thread started (strict 1:1 prefill/decode)\n");
    DuplexPipeline * dup = ctx_omni->duplex;
    const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));

    struct LlmExitGuard {
        DuplexPipeline * dup;
        ~LlmExitGuard() {
            if (!dup) return;
            {
                std::lock_guard<std::mutex> lk(dup->llm_mtx);
                dup->llm_exited.store(true, std::memory_order_release);
                if (dup->pending_decode != nullptr) {
                    dup->pending_decode->ok.store(false);
                    dup->pending_decode->done.store(true);
                    dup->pending_decode = nullptr;
                }
            }
            dup->decode_done_cv.notify_all();
            dup->in_flight_cv.notify_all();
            dup->llm_cv.notify_all();
        }
    } llm_exit_guard{dup};

    while (dup->running.load()) {
        DuplexDecodeReq * decode_req = nullptr;

        // ---- Phase 0: 等待 decode 请求 ----
        {
            std::unique_lock<std::mutex> lk(dup->llm_mtx);
            dup->llm_cv.wait(lk, [&]{
                return dup->pending_decode != nullptr
                    || !dup->running.load()
                    || ctx_omni->break_event.load()
                    || ctx_omni->session_stop_event.load(std::memory_order_acquire);
            });
            if (!dup->running.load() || ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                int n_dropped = 0;
                while (!dup->prefill_queue.empty()) {
                    dup->prefill_queue.pop();
                    n_dropped++;
                }
                if (n_dropped > 0) {
                    dup->in_flight_prefill.fetch_sub(n_dropped);
                    dup->in_flight_cv.notify_all();
                }
                if (dup->pending_decode) {
                    dup->pending_decode->ok.store(false);
                    dup->pending_decode->done.store(true);
                    dup->pending_decode = nullptr;
                    dup->decode_done_cv.notify_all();
                }
                break;
            }

            // break_event：丢弃当前在途 prefill 和 decode 请求，并在非退出态下按 generation 线性化复位 break_event
            if (ctx_omni->break_event.load(std::memory_order_acquire)) {
                const uint64_t handled_gen = ctx_omni->audio_generation.load(std::memory_order_acquire);
#ifdef __ANDROID__
                ctx_omni->duplex_perf.interrupt();
#endif
                duplex_discard_stale_prefill(ctx_omni, *dup);
                if (dup->pending_decode && !omni_audio_current(ctx_omni, dup->pending_decode->generation)) {
                    dup->pending_decode->ok.store(false);
                    dup->pending_decode->done.store(true);
                    dup->pending_decode = nullptr;
                    dup->decode_done_cv.notify_all();
                }
                {
                    std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
                    ctx_omni->tool_call_parse_state = {};
                }
                ctx_omni->current_turn_ended = true;
                ctx_omni->ended_with_listen = true;
                ctx_omni->slide_last_was_listen = true;
                lk.unlock();
                duplex_discard_stale_vision(ctx_omni, *dup);
                {
                    std::lock_guard<std::mutex> sl(ctx_omni->speek_mtx);
                    if (!ctx_omni->session_stop_event.load(std::memory_order_acquire) &&
                        ctx_omni->audio_generation.load(std::memory_order_acquire) == handled_gen) {
                        ctx_omni->break_event.store(false, std::memory_order_release);
                    }
                }
                dup->llm_cv.notify_all();
                if (ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                    break;
                }
                continue;
            }

            decode_req = dup->pending_decode;
            dup->pending_decode = nullptr;
        }
        dup->llm_cv.notify_all();  // 解锁 duplex_decode 里新来请求的 wait
        if (!decode_req) continue;

        uint64_t perf_turn_id = 0;
#ifdef __ANDROID__
        perf_turn_id = ctx_omni->duplex_perf.begin();
#endif

        // Wait for the oldest admitted frame to finish both encoders.
        OmniPrefillFailure failure;
        size_t vpm_rows = 0, apm_rows = 0;
        const bool snapshot_failed = ctx_omni->system_snapshot_restore_failed;
        if (snapshot_failed) {
            failure.reason = "system_snapshot_restore_failed";
        }
        bool prefill_ok = !snapshot_failed && omni_audio_current(ctx_omni, decode_req->generation);
        if (prefill_ok && decode_req->frame_id >= 0) {
            std::unique_ptr<DuplexPrefillPacket> packet;
            const auto wait_start = std::chrono::steady_clock::now();
            {
                std::unique_lock<std::mutex> lk(dup->llm_mtx);
                dup->llm_cv.wait(lk, [&]{
                    return !dup->prefill_queue.empty()
                        || dup->in_flight_prefill == 0
                        || !dup->running.load()
                        || ctx_omni->break_event.load()
                        || !omni_audio_current(ctx_omni, decode_req->generation)
                        || ctx_omni->session_stop_event.load(std::memory_order_acquire);
                });
                if (!dup->running.load() || ctx_omni->session_stop_event.load(std::memory_order_acquire)) {
                    decode_req->ok.store(false);
                    decode_req->done.store(true);
                    dup->decode_done_cv.notify_all();
                    break;
                }
                if (!ctx_omni->break_event.load() && omni_audio_current(ctx_omni, decode_req->generation) &&
                    !dup->prefill_queue.empty()) {
                    const auto & front = *dup->prefill_queue.front();
                    if (front.generation == decode_req->generation && front.index == decode_req->frame_id) {
                        packet = std::move(dup->prefill_queue.front());
                        dup->prefill_queue.pop();
                    }
                }
                if (!packet) {
                    prefill_ok = false;
                    if (!failure.reason) {
                        failure.reason = dup->prefill_queue.empty() ? "missing_packet" : "packet_tag_mismatch";
                    }
                }
            }
            LOG_INF("Omni prefill: llm_packet_wait_ms=%.3f\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait_start).count());

            if (packet) {
                apm_rows = packet->audio_embed.size() / hidden_size;
                for (const auto & chunk : packet->vision_embed) {
                    vpm_rows += chunk.size() / hidden_size;
                }
                // Fall back only when fused preparation declines the unit.
                {
                    std::unique_lock<std::mutex> llama_lock(ctx_omni->llama_mtx);
                    prefill_ok &= packet->generation == decode_req->generation &&
                                  omni_audio_current(ctx_omni, packet->generation);
                    if (prefill_ok) {
                        const auto fused = duplex_do_prefill_one_fused(
                            ctx_omni, params, packet.get(), hidden_size, failure, &llama_lock, packet->generation);
                        prefill_ok = fused.has_value() ? *fused
                            : duplex_do_prefill_one(
                                ctx_omni, params, packet.get(), hidden_size, failure, &llama_lock, packet->generation);
                        if (!prefill_ok && failure.decode_rc != 0 &&
                            omni_requires_snapshot_rollover(ctx_omni)) {
                            // A failed graph can advance the recurrent tail during
                            // memory apply. Partial seq_rm cannot rewind a whole
                            // prefill ubatch. Restore KV, GDN and both position cursors
                            // together before accepting another media unit.
                            {
                                auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
                                llama_synchronize(ctx_omni->ctx_llama);
                            }
                            omni_restore_system_state_snapshot(ctx_omni, /*reset_tts_and_t2w=*/ false);
                        }
                    }
                }
#ifdef __ANDROID__
                ctx_omni->duplex_perf.record(perf_turn_id, [&](OmniDuplexPerf::Turn & turn) {
                    turn.prefill_ms += packet->prefill_ms;
                    turn.prefill_tok += packet->prefill_tok;
                });
                ctx_omni->duplex_perf.update(perf_turn_id, [&](OmniDuplexPerf::Turn & turn) {
                    turn.vpm_ms += packet->vpm_ms;
                    turn.apm_ms += packet->apm_ms;
                    turn.silent_elided += packet->silent_elided;
                    turn.audio_error |= packet->encode_error;
                });
#endif
                {
                    std::lock_guard<std::mutex> lock(dup->llm_mtx);
                    --dup->in_flight_prefill;
                }
                dup->in_flight_cv.notify_all();
            }
        }

        if (!prefill_ok && !ctx_omni->generation_interrupted() &&
            omni_audio_current(ctx_omni, decode_req->generation)) {
            const auto * llama = ctx_omni->ctx_llama;
            char message[512];
            std::snprintf(message, sizeof(message),
                    "OMNI_PREFILL_FAIL stage=%s reason=%s decode_rc=%d frame_id=%lld generation=%llu "
                    "vpm_rows=%zu apm_rows=%zu requested_rows=%lld submitted_rows=%d "
                    "n_past=%d n_ctx=%u n_batch=%u n_ubatch=%u",
                    failure.stage, failure.reason ? failure.reason : "unknown", failure.decode_rc,
                    (long long) decode_req->frame_id, (unsigned long long) decode_req->generation,
                    vpm_rows, apm_rows, (long long) failure.requested_rows, failure.submitted_rows,
                    ctx_omni->n_past, llama_n_ctx(llama), llama_n_batch(llama), llama_n_ubatch(llama));
#ifdef __ANDROID__
            if (__android_log_print) {
                __android_log_print(ANDROID_LOG_ERROR, "OmniPerf", "%s", message);
            }
            ctx_omni->duplex_perf.finish(perf_turn_id, "error", false);
#else
            LOG_ERR("%s\n", message);
#endif
        }

        // ---- Phase 2: decode ----
        if (prefill_ok && !ctx_omni->break_event.load()) {
            bool ok = duplex_do_decode(ctx_omni, params,
                                       decode_req->debug_dir, decode_req->round_idx, decode_req->generate_audio,
                                       perf_turn_id, decode_req->generation);
            decode_req->ok.store(ok);
        } else {
            decode_req->ok.store(false);
            std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
            ctx_omni->text_queue.clear();
            ctx_omni->text_done_flag = true;
            ctx_omni->text_streaming = false;
            ctx_omni->text_cv.notify_all();
        }
#ifdef __ANDROID__
        if (ctx_omni->generation_interrupted()) {
            ctx_omni->duplex_perf.interrupt();
        }
#endif
        {
            std::lock_guard<std::mutex> lk(dup->llm_mtx);
            decode_req->done.store(true);
        }
        dup->decode_done_cv.notify_all();
    }
#ifdef __ANDROID__
    ctx_omni->duplex_perf.interrupt();
#endif
    print_with_timestamp("Duplex: llm_thread stopped\n");
}

// ---------------------------------------------------------------------------
// 对外入口：duplex_prefill / duplex_decode
// 由 stream_prefill / stream_decode 入口按 duplex_mode 路由调用
// ---------------------------------------------------------------------------
static bool duplex_prefill(omni_context * ctx_omni,
                           const std::string & aud_fname,
                           const std::string & img_fname,
                           int index, int max_slice_nums,
                           const std::string & user_text, const OmniDuplexFrameTag * tag,
                           std::shared_ptr<const vision_image_u8> raw_rgb,
                           std::shared_ptr<const audition_audio_u8> aud_wav) {
    if (!ctx_omni || !ctx_omni->duplex) {
        LOG_ERR("duplex_prefill: pipeline not initialized\n");
        return false;
    }
    DuplexPipeline * dup = ctx_omni->duplex;

    const bool image_requested = raw_rgb || !img_fname.empty();
    const bool has_img = image_requested && omni_vision_loaded(ctx_omni);
    const bool has_aud = !aud_fname.empty() || aud_wav != nullptr;
    const bool has_text = !user_text.empty();
    const bool vision_required_for_event = !has_aud && has_img && has_text;
    const bool has_audio_or_text = has_aud || has_text;

    auto task = std::make_unique<DuplexAudioTask>();
    task->request = {aud_fname, std::move(aud_wav), img_fname, raw_rgb, user_text, index, max_slice_nums};
    task->packet->index = index;
    task->packet->user_text = user_text;
    task->vision_requested = image_requested;
    task->vision_required_for_event = vision_required_for_event;
    task->has_audio_or_text = has_audio_or_text;

    std::lock_guard<std::mutex> submit(dup->encoder_submit_mtx);
    uint64_t frame_gen = 0;
    bool pushed_legacy = false;
    {
        std::unique_lock<std::mutex> lock(dup->llm_mtx);
        frame_gen = tag ? tag->generation : ctx_omni->audio_generation.load(std::memory_order_acquire);
        task->generation = frame_gen;
        task->packet->generation = frame_gen;
        dup->in_flight_cv.wait(lock, [&] {
            return dup->in_flight_prefill < DuplexPipeline::PREFILL_CAP ||
                   !dup->running.load() || !omni_audio_current(ctx_omni, frame_gen);
        });
        if (!dup->running.load() || !omni_audio_current(ctx_omni, frame_gen)) {
            return false;
        }
        if (!tag) {
            dup->legacy_frames.push_back({index, frame_gen});
            pushed_legacy = true;
        }
        ++dup->in_flight_prefill;
    }

    // Submit vision to decoupled lanes without blocking audio:
    // - Explicit image+text events go into strict-FIFO event_vision_queue (never overwritten).
    // - Regular camera frames go into the 1-slot latest-frame-wins vision_pending slot.
    uint64_t submitted_vision_seq = 0;
    if (has_img) {
        std::optional<DuplexVisionJob> displaced_job;
        {
            std::unique_lock<std::mutex> vlock(dup->vision_mtx);
            if (dup->vision_budget_ms < 0) {
                dup->vision_cv.wait(vlock, [&] {
                    return (!dup->vision_pending.has_value() && dup->event_vision_queue.empty()) ||
                           dup->vision_stopped || !dup->running.load() ||
                           !omni_audio_current(ctx_omni, frame_gen);
                });
            }
            if (!dup->vision_stopped && dup->running.load() && omni_audio_current(ctx_omni, frame_gen)) {
                auto submit_ts = DuplexVisionJob::clock::now();
                if (dup->last_vision_submitted_at != DuplexVisionJob::clock::time_point{} &&
                    submit_ts < dup->last_vision_submitted_at) {
                    submit_ts = dup->last_vision_submitted_at;
                    ++dup->vision_stats.monotonic_clamps;
                } else {
                    dup->last_vision_submitted_at = submit_ts;
                }
                DuplexVisionJob vjob;
                vjob.img_fname = img_fname;
                vjob.raw_rgb = std::move(raw_rgb);
                vjob.index = index;
                vjob.max_slice_nums = max_slice_nums;
                vjob.generation = frame_gen;
                vjob.seq = ++dup->next_vision_seq;
                vjob.submitted_at = submit_ts;
                vjob.required_for_event = vision_required_for_event;
                submitted_vision_seq = vjob.seq;
                if (vision_required_for_event) {
                    dup->event_vision_queue.push_back(std::move(vjob));
                } else {
                    if (dup->vision_pending.has_value()) {
                        duplex_mark_vision_seq_finished(*dup, dup->vision_pending->seq);
                        displaced_job = std::move(dup->vision_pending);
                        ++dup->vision_stats.overwritten_stale;
                    }
                    dup->vision_pending = std::move(vjob);
                }
                ++dup->vision_stats.submitted;
            }
        }
        dup->vision_cv.notify_all();
        // Destroy displaced_job outside vision_mtx.
    }
    task->vision_seq = submitted_vision_seq;

    if (has_audio_or_text) {
        dup->pending_audio_count.fetch_add(1, std::memory_order_acq_rel);
        // Pair notification with vision_mtx so a vision-only wait never misses an arriving audio frame.
        {
            std::lock_guard<std::mutex> vlock(dup->vision_mtx);
        }
        dup->vision_cv.notify_all();
    }

    // Keep the audio lane open across barge-in. A cancelled frame is retired when
    // reached by the audio worker, preserving in-flight balance.
    if (!dup->audio_queue.push({0, false, std::move(task)})) {
        if (has_audio_or_text) {
            dup->pending_audio_count.fetch_sub(1, std::memory_order_acq_rel);
        }
        if (submitted_vision_seq > 0) {
            std::optional<DuplexVisionJob> cancelled_job;
            std::optional<DuplexReadyVision> cancelled_ready;
            {
                std::lock_guard<std::mutex> vlock(dup->vision_mtx);
                if (vision_required_for_event) {
                    for (auto it = dup->event_vision_queue.begin(); it != dup->event_vision_queue.end(); ++it) {
                        if (it->seq == submitted_vision_seq) {
                            cancelled_job = std::move(*it);
                            dup->event_vision_queue.erase(it);
                            duplex_mark_vision_seq_finished(*dup, submitted_vision_seq);
                            break;
                        }
                    }
                    auto rit = dup->ready_event_visions.find(submitted_vision_seq);
                    if (rit != dup->ready_event_visions.end()) {
                        cancelled_ready = std::move(rit->second);
                        dup->ready_event_visions.erase(rit);
                    }
                } else if (dup->vision_pending.has_value() && dup->vision_pending->seq == submitted_vision_seq) {
                    duplex_mark_vision_seq_finished(*dup, submitted_vision_seq);
                    cancelled_job = std::move(dup->vision_pending);
                    dup->vision_pending.reset();
                }
            }
            dup->vision_cv.notify_all();
            // Destroy cancelled_job / cancelled_ready outside vision_mtx.
        }
        {
            std::lock_guard<std::mutex> lock(dup->llm_mtx);
            if (pushed_legacy && !dup->legacy_frames.empty() &&
                dup->legacy_frames.back().frame_id == index &&
                dup->legacy_frames.back().generation == frame_gen) {
                dup->legacy_frames.pop_back();
            }
            --dup->in_flight_prefill;
        }
        dup->llm_cv.notify_all();
        dup->in_flight_cv.notify_all();
        return false;
    }
    return omni_audio_current(ctx_omni, frame_gen);
}

static bool duplex_decode(omni_context * ctx_omni,
                          const std::string & debug_dir,
                          int round_idx, bool generate_audio, const OmniDuplexFrameTag * tag) {
    if (!ctx_omni || !ctx_omni->duplex) {
        LOG_ERR("duplex_decode: pipeline not initialized\n");
        return false;
    }
    DuplexPipeline * dup = ctx_omni->duplex;

    // 直接 push pending_decode，"等对应 prefill 到达"的责任由 llm_thread 承担。
    // 这样 duplex_decode 返回速度只受 LLM prefill+decode 影响，不再等 encoder。
    // encoder 可以继续提前编码后续 chunk 的 embed，把 VPM 时间隐藏在 LLM 工作流里。
    DuplexDecodeReq req;
    req.generate_audio = generate_audio;
    req.debug_dir = debug_dir;
    req.round_idx = round_idx;
    req.frame_id = tag ? tag->frame_id : -1;
    req.generation = tag ? tag->generation : ctx_omni->audio_generation.load();

    {
        std::unique_lock<std::mutex> lk(dup->llm_mtx);
        dup->decode_done_cv.wait(lk, [&]{
            return dup->pending_decode == nullptr
                || !dup->running.load()
                || dup->llm_exited.load(std::memory_order_acquire)
                || ctx_omni->session_stop_event.load(std::memory_order_acquire);
        });
        if (!dup->running.load() ||
            dup->llm_exited.load(std::memory_order_acquire) ||
            !omni_audio_current(ctx_omni, req.generation)) {
            return false;
        }
        duplex_discard_stale_prefill(ctx_omni, *dup);
        if (req.frame_id < 0 && !dup->legacy_frames.empty()) {
            const auto & admitted = dup->legacy_frames.front();
            if (admitted.generation != req.generation) {
                return false;
            }
            req.frame_id = admitted.frame_id;
            dup->legacy_frames.pop_front();
        }
        dup->pending_decode = &req;
    }
    dup->llm_cv.notify_all();

    // 等 llm_thread 完成本轮 decode（包含消费 1 个 prefill packet + decode 采样）
    // Wait until llm_thread marks req.done OR exits completely (never destroy stack req while llm_thread holds &req).
    {
        std::unique_lock<std::mutex> lk(dup->llm_mtx);
        dup->decode_done_cv.wait(lk, [&]{
            return req.done.load()
                || dup->llm_exited.load(std::memory_order_acquire)
                || (!dup->running.load() && dup->pending_decode == &req);
        });
        if (dup->pending_decode == &req) {
            dup->pending_decode = nullptr;
            dup->decode_done_cv.notify_all();
        }
    }
    return req.ok.load();
}

// ============================================================================
// ===== END DUPLEX PIPELINE ==================================================
// ============================================================================

void omni_start_speech_workers(omni_context * ctx_omni) {
    if (ctx_omni->duplex_mode && !ctx_omni->use_python_token2wav &&
        ctx_omni->tts_thread_info && ctx_omni->t2w_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        if (ctx_omni->session_stop_event.load() || ctx_omni->tts_thread.joinable()) {
            return;
        }
        const auto generation = ctx_omni->audio_generation.load();
        // Size LLM->TTS to absorb a full 1s duplex burst (4-5 chunks) without
        // stalling llm_thread while still bounding memory and keeping barge-in O(1).
        constexpr size_t kDuplexLlmSpeechQueueCapacity = 8;
        auto tts = std::make_shared<LLMSpeechQueue>(kDuplexLlmSpeechQueueCapacity, generation);
        auto t2w = std::make_unique<T2WSpeechQueue>(2, generation);
        ctx_omni->tts_thread_info->stage = std::move(tts);
        ctx_omni->t2w_thread_info->stage = std::move(t2w);
        ctx_omni->t2w_thread_running = true;
        ctx_omni->tts_thread_running = true;
        ctx_omni->t2w_thread = std::thread(t2w_thread_func, ctx_omni, ctx_omni->params);
        ctx_omni->tts_thread = std::thread(tts_thread_func_duplex, ctx_omni, ctx_omni->params);
        return;
    }
    if (ctx_omni->tts_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
        if (!ctx_omni->session_stop_event.load() && !ctx_omni->tts_thread.joinable()) {
            ctx_omni->tts_thread_running = true;
            auto worker = ctx_omni->duplex_mode ? tts_thread_func_duplex : tts_thread_func;
            ctx_omni->tts_thread = std::thread(worker, ctx_omni, ctx_omni->params);
        }
    }
    if (ctx_omni->t2w_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
        if (!ctx_omni->session_stop_event.load() && !ctx_omni->t2w_thread.joinable()) {
            ctx_omni->t2w_thread_running = true;
            ctx_omni->t2w_thread = std::thread(t2w_thread_func, ctx_omni, ctx_omni->params);
        }
    }
}

bool OmniDuplexPrefixKey::operator==(const OmniDuplexPrefixKey & other) const {
    return prefix == other.prefix && suffix == other.suffix &&
           media_type == other.media_type && vision_loaded == other.vision_loaded &&
           use_tts == other.use_tts && n_batch == other.n_batch &&
           n_audio_threads == other.n_audio_threads && ref_audio_path == other.ref_audio_path &&
           ref_audio_bytes == other.ref_audio_bytes;
}

static bool omni_can_publish_duplex_prefix_key(
        const omni_context * ctx_omni,
        size_t               max_snapshot_bytes,
        size_t *             out_state_bytes = nullptr) {
    if (!ctx_omni || ctx_omni->n_past <= 0) {
        return false;
    }
    const size_t llm_bytes = ctx_omni->system_state_snapshot.size();
    const size_t draft_bytes = ctx_omni->system_dft_state_snapshot.size();
    const size_t state_bytes = llm_bytes + draft_bytes +
        ctx_omni->system_snapshot_spec_tokens.size() * sizeof(llama_token);
    if (out_state_bytes) {
        *out_state_bytes = state_bytes;
    }
    return llm_bytes > 0 && state_bytes <= max_snapshot_bytes &&
        (!ctx_omni->ctx_spec || (!ctx_omni->spec_suspended && (!ctx_omni->ctx_dft || draft_bytes > 0)));
}

static std::optional<OmniDuplexPrefixKey> omni_make_duplex_prefix_key(
        const omni_context * ctx, const std::string & prefix, const std::string & suffix, const std::string & ref) {
    // MiniCPM-o 5.5 has a fixed duplex slot header. Model, APM and the TTS
    // voice preset are bound to the engine. Sampling and listen policy only
    // affect generation after user input.
    if (!ctx->retain_duplex_prefix || !ctx->duplex_mode || !ctx->duplex_slot_protocol || ctx->n_past != 0 ||
        !omni_requires_snapshot_rollover(ctx)) {
        return std::nullopt;
    }
    constexpr size_t max_reference_bytes = 2 * 1024 * 1024;
    constexpr size_t max_prompt_bytes = 64 * 1024;
    if (prefix.size() + suffix.size() + ref.size() > max_prompt_bytes) {
        return std::nullopt;
    }
    OmniDuplexPrefixKey key{prefix, suffix, ref, {}, ctx->media_type, omni_vision_loaded(ctx),
                            ctx->use_tts != 0, ctx->params->n_batch, ref.empty() ? 0 : ctx->params->cpuparams.n_threads};
    if (!ref.empty()) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(ref, error)) {
            return std::nullopt;
        }
        const auto size = std::filesystem::file_size(ref, error);
        if (error || size == 0 || size > max_reference_bytes) {
            return std::nullopt;
        }
        std::ifstream file(ref, std::ios::binary);
        key.ref_audio_bytes.resize(size);
        if (!file.read(reinterpret_cast<char *>(key.ref_audio_bytes.data()), size) ||
            file.peek() != std::char_traits<char>::eof()) {
            return std::nullopt;
        }
    }
    return key;
}

static bool valid_live_rgb(const vision_image_u8 * rgb, const std::string & img_fname) {
    if (!rgb) {
        return true;
    }
    const size_t size = vision_live_rgb24_size(rgb->nx, rgb->ny);
    return img_fname.empty() && size != 0 && rgb->buf.size() == size;
}

bool stream_prefill(struct omni_context * ctx_omni, std::string aud_fname, std::string img_fname, int index, int max_slice_nums, std::string text, const OmniDuplexFrameTag * frame,
                    std::shared_ptr<const vision_image_u8> raw_rgb, std::shared_ptr<const audition_audio_u8> aud_wav) {

    if (!ctx_omni || ctx_omni->session_stop_event.load()) {
        return false;
    }
    // In-memory audio is a user unit; system prompt initialization keys its reference audio by path.
    if (aud_wav && (!aud_fname.empty() || (index == 0 && !ctx_omni->system_prompt_initialized))) {
        LOG_ERR("stream_prefill: in-memory audio needs an initialized system prompt and no audio path\n");
        return false;
    }
    const bool has_aud = !aud_fname.empty() || aud_wav != nullptr;
    auto * vision = ctx_omni->ctx_vision.load(std::memory_order_acquire);
    const bool has_duplex_vision = omni_vision_loaded(ctx_omni);
    if (!valid_live_rgb(raw_rgb.get(), img_fname) || ((raw_rgb || !img_fname.empty()) && !has_duplex_vision)) {
        return false;
    }
    if (index != 0 && ctx_omni->system_snapshot_restore_failed) {
        LOG_ERR("stream_prefill: reinitialize the system prompt with index 0 after KV restore failure\n");
        return false;
    }

    // 🔧 [Duplex Pipeline Stage 1] 路由：
    //   duplex_mode && async && index > 0 && system prompt 已初始化 时，走新 duplex 路径。
    //   index == 0（system prompt 初始化、voice cloning ref_audio prefill、线程启动）
    //   仍沿用下方原逻辑；线程启动点会在原逻辑末尾调用 duplex_start_threads。
    if (ctx_omni->duplex_mode && ctx_omni->async && index > 0
        && ctx_omni->system_prompt_initialized && ctx_omni->duplex != nullptr) {
        return duplex_prefill(ctx_omni, aud_fname, img_fname, index, max_slice_nums, text, frame, std::move(raw_rgb),
                              std::move(aud_wav));
    }
    if (raw_rgb || (!img_fname.empty() && !vision)) return false;

    if (index == 0) {
        ctx_omni->system_snapshot_restore_failed = false;
    }
#ifdef __ANDROID__
    const int64_t prefill_start_us = ggml_time_us();
#endif

    // 只有在新一轮开始时 (index == 0) 才需要等待上一轮 TTS 完成
    // 同一轮内的后续 prefill (index >= 1) 不需要等待
    if (ctx_omni->use_tts && index == 0 && ctx_omni->warmup_done.load() && !ctx_omni->duplex_mode) {
        // 🔧 如果 break_event 已触发，跳过等待（上一轮已被打断）
        if (ctx_omni->break_event.load()) {
            print_with_timestamp("TTS: break_event active, skipping wait for previous round\n");
            ctx_omni->set_speech_done(true);
            ctx_omni->break_event.store(false);
        }
        print_with_timestamp("TTS: 等待上一轮语音生成完成\n");
        std::unique_lock<std::mutex> lock(ctx_omni->speek_mtx);
        // 添加超时等待，避免永久卡住
        const auto speech_wait_start = std::chrono::steady_clock::now();
        ctx_omni->speek_cv.wait_for(lock, std::chrono::seconds(5), [&] {
            return ctx_omni->speek_done || ctx_omni->generation_interrupted();
        });
        const auto speech_wait = std::chrono::steady_clock::now() - speech_wait_start;
        if (ctx_omni->session_stop_event.load()) {
            return false;
        }
        ctx_omni->speek_done = false;
        lock.unlock();
        
        LOG_INF("Omni speech previous turn: speech_barrier_wait_ms=%.3f\n",
                std::chrono::duration<double, std::milli>(speech_wait).count());
        // 🔧 [多轮对话修复] 清理 TTS 队列中的残留数据，避免混淆
        if (ctx_omni->tts_thread_info && !ctx_omni->duplex_mode) {
            std::lock_guard<std::mutex> tts_lock(ctx_omni->tts_thread_info->mtx);
            auto& tts_queue = ctx_omni->tts_thread_info->queue;
            while (!tts_queue.empty()) {
                LLMOut* old_out = tts_queue.front();
                tts_queue.pop();
                delete old_out;
            }
            print_with_timestamp("stream_prefill: cleared TTS queue for new turn\n");
        }
    } else if (ctx_omni->use_tts && index == 0 && !ctx_omni->duplex_mode) {
        // 否则 LLM 输出会被丢弃（因为 speek_done 初始值为 true）
        ctx_omni->set_speech_done(false);
        
        // 🔧 [多轮对话修复] 首次初始化时也要清理队列
        if (ctx_omni->tts_thread_info) {
            std::lock_guard<std::mutex> tts_lock(ctx_omni->tts_thread_info->mtx);
            auto& tts_queue = ctx_omni->tts_thread_info->queue;
            while (!tts_queue.empty()) {
                LLMOut* old_out = tts_queue.front();
                tts_queue.pop();
                delete old_out;
            }
        }
    } else if (ctx_omni->use_tts) {
    }
    
    std::string voice_clone_prompt = "";
    std::string assistant_prompt = "";
    
    if (ctx_omni->media_type == 1){ // audio
        // 如果 audio_voice_clone_prompt 以 "<|" 开头（特殊 token），不添加前缀
        // 这允许完全控制 prompt 格式（例如使用 system 而不是 user）
        if (ctx_omni->audio_voice_clone_prompt.substr(0, 2) == "<|") {
            voice_clone_prompt = ctx_omni->audio_voice_clone_prompt;
        } else {
            voice_clone_prompt = "<|im_start|>user\n" + ctx_omni->audio_voice_clone_prompt;
        }
        // 如果 audio_assistant_prompt 以 "<|" 开头（特殊 token），不添加前缀
        if (ctx_omni->audio_assistant_prompt.substr(0, 2) == "<|") {
            assistant_prompt = ctx_omni->audio_assistant_prompt;
        } else {
            assistant_prompt = "<|im_start|>user\n" + ctx_omni->audio_assistant_prompt;
        }
    }
    else if (ctx_omni->media_type == 2){ // omni
        if (ctx_omni->omni_voice_clone_prompt.substr(0, 2) == "<|") {
            voice_clone_prompt = ctx_omni->omni_voice_clone_prompt;
        } else {
            voice_clone_prompt = "<|im_start|>user\n" + ctx_omni->omni_voice_clone_prompt;
        }
        if (ctx_omni->omni_assistant_prompt.substr(0, 2) == "<|") {
            assistant_prompt = ctx_omni->omni_assistant_prompt;
        } else {
            assistant_prompt = "<|im_start|>user\n" + ctx_omni->omni_assistant_prompt;
        }
    }
    // 这是因为 omni_init 中可能会调用 stream_prefill(voice_audio, "", 0)，
    // 然后测试脚本又会调用 stream_prefill(audio_0, "", 0)
    // 如果不检查这个标志，系统 prompt 会被评估两次，导致格式混乱
    if (index == 0 && !ctx_omni->system_prompt_initialized) {
        const bool has_ref_audio_slot =
            voice_clone_prompt.find("<|audio_start|>") != std::string::npos &&
            assistant_prompt.find("<|audio_end|>") != std::string::npos;
        const std::string ref = (has_ref_audio_slot || (ctx_omni->duplex_mode && !aud_fname.empty()))
            ? (!aud_fname.empty() ? aud_fname : (!ctx_omni->ref_audio_path.empty()
                ? ctx_omni->ref_audio_path : "tools/omni/assets/default_ref_audio/default_ref_audio.wav"))
            : std::string();
        auto key = omni_make_duplex_prefix_key(ctx_omni, voice_clone_prompt, assistant_prompt, ref);
        if (key && !ctx_omni->duplex_prefix_key && ctx_omni->parked_duplex_prefix) {
            if (*key == ctx_omni->parked_duplex_prefix->key) {
                omni_unpark_duplex_prefix(ctx_omni);
            } else {
                ctx_omni->parked_duplex_prefix.reset();
            }
        }
        const bool matching_prefix = key && ctx_omni->duplex_prefix_key &&
            !ctx_omni->system_state_snapshot.empty() && *key == *ctx_omni->duplex_prefix_key;
        const auto & audio_prefix = ctx_omni->duplex_audio_prefix;
        const bool warm_restored = matching_prefix && omni_load_system_sequence(ctx_omni, /*warm_begin=*/ true) &&
            (ref.empty() || (audio_prefix && ctx_omni->ctx_audio &&
                             audition_restore_prefix_state(ctx_omni->ctx_audio, *audio_prefix)));
        ctx_omni->prefix_snapshot.reset(); // join any previous immutable writer before reopening its store
        if (!warm_restored && !matching_prefix) {
            ctx_omni->prefix_snapshot = OmniPrefixSnapshot::prepare(*ctx_omni, voice_clone_prompt, assistant_prompt, ref);
        }
        const bool disk_restored = ctx_omni->prefix_snapshot && [&] {
            auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
            const auto reuse = omni_init_env("OMNI_PREFIX_SNAPSHOT_REUSE_CAPTURE");
            return ctx_omni->prefix_snapshot->restore(*ctx_omni,
                !(reuse && *reuse == "0") && omni_requires_snapshot_rollover(ctx_omni));
        }();
        const bool restored = warm_restored || disk_restored;
        constexpr size_t max_snapshot_bytes = 128 * 1024 * 1024;
        if (disk_restored) {
            if (!ctx_omni->prefix_snapshot->restored_capture) {
                omni_save_system_state_snapshot(ctx_omni);
            }
            ctx_omni->duplex_audio_prefix.reset();
            if (key && omni_can_publish_duplex_prefix_key(ctx_omni, max_snapshot_bytes)) {
                ctx_omni->duplex_prefix_key = std::move(key);
            } else {
                ctx_omni->duplex_prefix_key.reset();
            }
        }
        if (restored) {
            ctx_omni->n_keep = ctx_omni->n_past;
            LOG_INF("omni: restored duplex prefix (llm_bytes=%zu draft_bytes=%zu apm_bytes=%zu n_past=%d)\n",
                    ctx_omni->system_state_snapshot.size(), ctx_omni->system_dft_state_snapshot.size(),
                    audio_prefix ? audio_prefix->kv.size() : 0, ctx_omni->n_past);
        } else {
            if (matching_prefix) {
                // A short/failed restore may have partially modified either context.
                LOG_WRN("omni: duplex prefix restore failed, evaluating it again\n");
                omni_speculative_reset(ctx_omni);
                ctx_omni->n_past = 0;
                ctx_omni->canvas_pos = {};
                audition_whisper_clear_kv_cache(ctx_omni->ctx_audio);
                audition_reset_streaming_mel_state(ctx_omni->ctx_audio);
            }
            if (ctx_omni->duplex_prefix_key) {
                auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
                llama_memory_clear(llama_get_memory(ctx_omni->ctx_llama), /*data=*/ true);
            }
            if (!key && ctx_omni->duplex_prefix_key && !ctx_omni->system_state_snapshot.empty()) {
                // Keep the warm duplex prefix for the next call on this engine.
                omni_park_duplex_prefix(ctx_omni);
            } else {
                omni_discard_system_state_snapshot(ctx_omni);
            }

            const auto eval = [&](const std::string & prompt) {
                return eval_string(ctx_omni, ctx_omni->params, prompt.c_str(),
                                   ctx_omni->params->n_batch, &ctx_omni->n_past, false);
            };
            if (!eval(voice_clone_prompt)) {
                return false;
            }
            if (!ref.empty()) {
                // Use the very bytes used to form the key, even if the file is replaced mid-call.
                audition_audio_u8 audio{};
                if (key) {
                    audio.buf.swap(key->ref_audio_bytes);
                }
                auto embeds = std::unique_ptr<omni_embed, decltype(&omni_embed_free)>(
                    omni_encode_audio_file_locked(ctx_omni, ctx_omni->params->cpuparams.n_threads, ref,
                                                  key ? &audio : nullptr), omni_embed_free);
                if (key) {
                    audio.buf.swap(key->ref_audio_bytes);
                }
                if (embeds && embeds->n_pos > 0) {
                    if (!prefill_with_emb(ctx_omni, ctx_omni->params, embeds->embed, embeds->n_pos,
                                         ctx_omni->params->n_batch, &ctx_omni->n_past)) {
                        return false;
                    }
                } else {
                    // Preserve the text-only fallback and retry the reference on the next call.
                    key.reset();
                    LOG_WRN("omni: system prompt reference audio unavailable\n");
                }
            }
            if (!eval(assistant_prompt)) {
                return false;
            }
            ctx_omni->n_keep = ctx_omni->n_past;
            if (ctx_omni->duplex_mode && !ctx_omni->duplex_slot_protocol &&
                !eval_prefix(ctx_omni, ctx_omni->params)) {
                return false;
            }
            if (ctx_omni->system_snapshot_restore_failed.load() || ctx_omni->session_stop_event.load()) {
                return false;
            }
            omni_save_system_state_snapshot(ctx_omni);
            if (ctx_omni->prefix_snapshot) ctx_omni->prefix_snapshot->save(*ctx_omni);
            size_t state_bytes = 0;
            if (key && omni_can_publish_duplex_prefix_key(ctx_omni, max_snapshot_bytes, &state_bytes)) {
                const size_t llm_bytes = ctx_omni->system_state_snapshot.size();
                const size_t draft_bytes = ctx_omni->system_dft_state_snapshot.size();
                std::shared_ptr<audition_prefix_state> audio;
                if (!ref.empty()) {
                    audio = std::make_shared<audition_prefix_state>();
                    if (!audition_capture_prefix_state(ctx_omni->ctx_audio, *audio, max_snapshot_bytes - state_bytes)) {
                        key.reset();
                    }
                }
                if (key) {
                    LOG_INF("omni: cached duplex prefix (state_bytes=%zu llm_bytes=%zu draft_bytes=%zu "
                            "apm_bytes=%zu ref_bytes=%zu n_past=%d)\n",
                            state_bytes + (audio ? audio->kv.size() : 0), llm_bytes, draft_bytes,
                            audio ? audio->kv.size() : 0, key->ref_audio_bytes.size(), ctx_omni->n_past);
                    ctx_omni->duplex_audio_prefix = std::move(audio);
                    ctx_omni->duplex_prefix_key = std::move(key);
                }
            }
        }

        if (ctx_omni->session_stop_event.load()) {
            return false;
        }
        ctx_omni->system_prompt_initialized = true;
        ctx_omni->publish_kv_length();
        sliding_window_register_system_prompt(ctx_omni);

#ifdef __ANDROID__
        if (ctx_omni->duplex_mode && !restored) {
            ctx_omni->duplex_perf.record(0, [&](OmniDuplexPerf::Turn & total) {
                total.prefill_tok += ctx_omni->n_past;
                total.prefill_ms += (ggml_time_us() - prefill_start_us) / 1000.0;
            });
        }
#endif

        print_with_timestamp("n_past = %d\n", ctx_omni->n_past);
        
        if (ctx_omni->async){
            print_with_timestamp("create llm & tts thread (duplex=%d)\n", (int)ctx_omni->duplex_mode);

            if (ctx_omni->duplex_mode) {
                // 🔧 [Duplex Pipeline Stage 1]
                // duplex 路径不启动老 llm_thread_func，改启动 encoder + llm 两条常驻线程。
                duplex_start_threads(ctx_omni, ctx_omni->params);
            } else {
                // simplex 路径保持原状
                if (!ctx_omni->llm_thread.joinable()) {
                    ctx_omni->llm_thread_info->start_worker();
                    ctx_omni->llm_thread = std::thread(llm_thread_func, ctx_omni, ctx_omni->params);
                    print_with_timestamp("create llm thread success\n");
                }
            }

            if (ctx_omni->use_tts) {
                omni_start_speech_workers(ctx_omni);
            }
        }

    }
    else {
        if (!ctx_omni->async) {
            if (!img_fname.empty()) {
                if (max_slice_nums >= 1) {
                    vision_set_max_slice_nums(vision, max_slice_nums);
                    LOG_INF("%s: [临时] max_slice_nums=%d for this prefill\n", __func__, max_slice_nums);
                }
                std::vector<std::vector<float>> vision_chunks;
                OmniVisionGridInfo vision_grid;
                double vpm_ms = 0;
                if (!omni_image_embed_make_chunks_with_filename(vision,
                        ctx_omni->params->cpuparams.n_threads, img_fname, vision_chunks, &vision_grid, &vpm_ms)) {
                    LOG_ERR("%s: failed to create vision embeddings for %s\n", __func__, img_fname.c_str());
                    return false;
                }
                LOG_INF("Omni serial prefill: vpm_encode_ms=%.3f\n", vpm_ms);

                const bool use_slot_proto = ctx_omni->duplex_mode && ctx_omni->duplex_slot_protocol;
                if (!omni_prefill_vision_chunks(
                        ctx_omni, ctx_omni->params,
                        vision_chunks, vision_grid,
                        /*emit_unit_prefix=*/ true,
                        /*emit_video_slot_tags=*/ use_slot_proto)) {
                    LOG_ERR("%s: failed to prefill vision chunks\n", __func__);
                    return false;
                }
                LOG_INF("%s: prefilled %d vision chunks\n", __func__, (int) vision_chunks.size());
                if (use_slot_proto && !has_aud) {
                    eval_string(ctx_omni, ctx_omni->params, "<ai_spoken_slot>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                }
            }
            if (has_aud) {
                print_with_timestamp("stream_prefill(index=%d): processing user audio: %s\n", index,
                                     aud_wav ? "<in-memory>" : aud_fname.c_str());
                auto * embeds = omni_encode_audio_file_locked(ctx_omni, ctx_omni->params->cpuparams.n_threads, aud_fname,
                                                              aud_wav.get());
                if (embeds != nullptr && embeds->n_pos > 0) {
                    if (ctx_omni->generation_interrupted()) {
                        omni_embed_free(embeds);
                        return false;
                    }
                    print_with_timestamp("stream_prefill(index=%d): user audio embedding: n_pos=%d\n", index, embeds->n_pos);
                    const bool use_slot_proto = ctx_omni->duplex_mode && ctx_omni->duplex_slot_protocol;
                    if (use_slot_proto) {
                        const char * audio_prefix = img_fname.empty()
                            ? "<unit><user_audio_slot>"
                            : "<user_audio_slot>";
                        eval_string(ctx_omni, ctx_omni->params, audio_prefix, ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                        prefill_with_emb(ctx_omni, ctx_omni->params, embeds->embed, embeds->n_pos, ctx_omni->params->n_batch, &ctx_omni->n_past);
                        eval_string(ctx_omni, ctx_omni->params, "</user_audio_slot><ai_spoken_slot>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                    } else {
                        eval_string(ctx_omni, ctx_omni->params, "<|audio_start|>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                        prefill_with_emb(ctx_omni, ctx_omni->params, embeds->embed, embeds->n_pos, ctx_omni->params->n_batch, &ctx_omni->n_past);
                        eval_string(ctx_omni, ctx_omni->params, "<|audio_end|>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                    }
                    omni_embed_free(embeds);
                } else {
                    LOG_WRN("%s: audio encoding failed, skipping audio for this frame\n", __func__);
                }
            }
        }
        else {
            // async 模式：将 embeds 加入队列，由 LLM 线程处理
            
            const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
            auto omni_embeds = std::make_unique<struct omni_embeds>();
            //video
            if (img_fname.length() > 0) {
                LOG_INF("%s: img_fname:%s\n", __func__, img_fname.c_str());
                if (max_slice_nums >= 1) {
                    vision_set_max_slice_nums(vision, max_slice_nums);
                    LOG_INF("%s: [临时] max_slice_nums=%d for this prefill\n", __func__, max_slice_nums);
                }
                if (!omni_image_embed_make_chunks_with_filename(vision,
                        ctx_omni->params->cpuparams.n_threads, img_fname, omni_embeds->vision_embed,
                        &omni_embeds->vision_grid)) {
                    LOG_ERR("%s: failed to create vision embeddings for %s\n", __func__, img_fname.c_str());
                    return false;
                }
                LOG_INF("%s: vision_embed has %d chunks\n", __func__, (int)omni_embeds->vision_embed.size());
            }
            //audio
            // 只有在音频路径非空时才处理音频
            if (has_aud) {
                LOG_INF("%s: aud_fname:%s\n", __func__, aud_wav ? "<in-memory>" : aud_fname.c_str());
                auto * audio_embeds = omni_encode_audio_file_locked(ctx_omni, ctx_omni->params->cpuparams.n_threads, aud_fname,
                                                                    aud_wav.get());
                // 🔧 [修复] 音频太短时会在 audition_audio_preprocess 中自动 pad 静音到 100ms
                // 这里做安全检查，如果仍然失败则跳过该帧音频（保持 audio_embed 为空）
                if (audio_embeds != nullptr && audio_embeds->n_pos > 0) {
                    //save to buffer
                    LOG_INF("%s: audio_embeds->n_pos: %d ,hidden_size: %d\n", __func__, audio_embeds->n_pos, hidden_size);
                    omni_embeds->audio_embed.resize(audio_embeds->n_pos * hidden_size);
                    std::memcpy(omni_embeds->audio_embed.data(), audio_embeds->embed, omni_embeds->audio_embed.size() * sizeof(float));
                    omni_embed_free(audio_embeds);
                } else {
                    LOG_WRN("%s: audio encoding failed, skipping audio for this frame: %s\n", __func__,
                            aud_wav ? "<in-memory>" : aud_fname.c_str());
                }
            }
            omni_embeds->index = index;
            // text 仅作为字面量带过去，由 LLM 线程在锁保护下做 eval_string。
            if (!text.empty()) {
                omni_embeds->user_text = text;
            }
            // 🔧 [整合] <|im_start|>user\n 已在 sys prompt 末尾添加，后续轮次在 stream_decode 结束时添加
            // 不再需要在这里设置 is_round_start 标记
            
            return ctx_omni->llm_thread_info->submit(std::move(omni_embeds));
        }
    }

    return !ctx_omni->system_snapshot_restore_failed.load();
}

bool stream_decode(struct omni_context * ctx_omni, std::string debug_dir, int round_idx, bool generate_audio, const OmniDuplexFrameTag * frame) {
    const uint64_t audio_generation = ctx_omni->audio_generation.load();
    const bool emit_tts = generate_audio && ctx_omni->use_tts;
    if (ctx_omni->session_stop_event.load() || ctx_omni->system_snapshot_restore_failed) {
        return false;
    }
    // 🔧 [Duplex Pipeline Stage 1] 路由：
    //   duplex_mode && async && system prompt 已初始化时，走新 duplex 路径。
    //   duplex_decode 内部会把请求 post 到 duplex_llm_thread 并同步等待完成，
    //   返回前 text_queue / tts_thread_info->queue 都已就绪，对调用方（HTTP SSE /
    //   test-duplex.cpp）行为与老 stream_decode 一致。
    if (ctx_omni->duplex_mode && ctx_omni->async
        && ctx_omni->system_prompt_initialized && ctx_omni->duplex != nullptr) {
        const OmniDuplexFrameTag legacy{-1, audio_generation};
        return duplex_decode(ctx_omni, debug_dir, round_idx, generate_audio, frame ? frame : &legacy);
    }

    // NOTE: 不再自动归档旧输出目录，因为这会导致同一 session 中每轮对话的输出被移走
    // 如果需要归档，可以在新 session 开始时（omni_init）手动调用
    // move_old_output_to_archive();
    
    // 🔧 [轮次同步] 如果调用方指定了 round_idx，立即同步 simplex_round_idx
    // 这解决了 TTS 线程异步递增 round_idx 导致的竞态条件问题
    // 场景：Python 端在 streaming_generate 结束后立即递增 current_round_number，
    //       但 C++ 的 TTS 线程可能还没处理完上一轮，导致 simplex_round_idx 滞后
    // 
    // 注意：新 session 时的 KV cache 清理在 update_session_config 中处理
    // 这里只处理同一 session 内的轮次同步
    if (round_idx >= 0 && !ctx_omni->duplex_mode) {
        if (ctx_omni->simplex_round_idx != round_idx) {
            print_with_timestamp("📍 [轮次同步] 调用方指定 round_idx=%d，当前 simplex_round_idx=%d，强制同步\n",
                                round_idx, ctx_omni->simplex_round_idx);
            ctx_omni->simplex_round_idx = round_idx;
            // 同时更新 wav_turn_base 以保持一致性
            ctx_omni->wav_turn_base = round_idx * 1000;
        }
    }
    
    // 🔧 [已禁用] 不再清空 llm_debug/chunk_* 目录
    // 原因：这个清空操作和 TTS 线程的写入操作存在竞态条件
    // 场景：
    //   1. 第一轮 stream_decode 完成，LLM 返回，但 TTS 线程还在处理 chunk_0-9
    //   2. 第二轮 stream_decode 开始（TTS 还没递增 simplex_round_idx）
    //   3. 第二轮 stream_decode 清空了 round_XXX/llm_debug/chunk_*
    //   4. 导致 TTS 已经写入的 chunk_0-9 被删除，只剩下后续的 chunk_10 等
    // 现在每个 round 有独立的目录（round_000, round_001...），不需要清空旧数据
    
    // Record start time (t=0) for WAV file naming
    ctx_omni->stream_decode_start_time = std::chrono::high_resolution_clock::now();
    
    // 🔧 [诊断] 打印 stream_decode 开始时的关键状态

    // 🔧 [unit 记账] decode_start_cache_len 不在这里取值！
    // 这里的 n_past 还是 prefill 之前的值；stream_decode 内部其实是
    //     prefill (audio/vision/omni) 写入 KV  →  decode 采样
    // 顺序，prefill 那段 KV 已经被 sliding_window_register_unit_start/_end
    // 算成 omni/audio unit 了，如果在这里就把 n_past 锁住，结束时 end - start 会
    // 把 prefill 那段重复算到 response unit 里（一段 KV 同时被两条 unit 记账，
    // 后果就是日志里反复出现的 "❌ CONSISTENCY ERROR! sum(units) >> cache" 以及
    // 滑窗 drop response unit 时多删 KV）。所以 decode_start_cache_len 必须等到
    // 下面的 "wait prefill done" 之后再取。
    int decode_start_cache_len = -1;

    // 🔧 [双工模式] 重置 ended_with_listen 标志
    // 每次 decode 开始时，假设会以非 listen 结束（需要清理 KV cache）
    // 如果 LLM 线程检测到 <|listen|>，会设置为 true
    
    // 🔧 [与 Python 对齐] 重置 llm_generation_done 标志
    // 每次新的 decode 开始时重置，TTS 线程会检查此标志来决定是否添加 text_eos_embed
    if (!ctx_omni->duplex_mode) ctx_omni->llm_generation_done.store(false);
    ctx_omni->ended_with_listen = false;
    
    // 🔧 [关键修复] 在 decode 开始时重置 break_event
    // 问题：break_event 只在 T2W 线程中被重置，但 T2W 可能还在等待数据
    //       导致新的 decode 检测到 break_event=true 后立即退出，不生成任何 token
    // 解决：在 decode 开始时立即重置 break_event，确保新一轮生成可以正常进行
    if (ctx_omni->duplex_mode && ctx_omni->break_event.load()) {
        ctx_omni->break_event.store(false);
        {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->live_duplex_spoken_text.clear();
            ctx_omni->live_duplex_is_speaking = false;
            ctx_omni->live_duplex_reset_on_next_speak = false;
        }
        print_with_timestamp("📍 stream_decode: reset break_event from true to false\n");
    }
    
    // 🔧 [修复多轮对话] 清空上一轮的文本队列，重置状态标志
    {
        std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
        ctx_omni->text_queue.clear();
        ctx_omni->text_done_flag = false;
        ctx_omni->text_streaming = true;
    }
    
    if (ctx_omni->async){
        if (emit_tts) {
            omni_start_speech_workers(ctx_omni);
        }
        if ((ctx_omni->llm_thread.joinable() && !ctx_omni->llm_thread_info->wait_for_prefill()) ||
            ctx_omni->session_stop_event.load() || ctx_omni->system_snapshot_restore_failed.load()) {
            return false;
        }
    }

    // 🔧 [unit 记账] 现在 prefill 已经写完 KV、unit_history 里也已经
    //   有对应的 omni/audio unit 了；这里取的 n_past 才是"decode 真正
    //   要写入的起始位置"。后面 register response unit 时用
    //   (n_past_now - decode_start_cache_len)，正好等于 decode 自身写入的长度
    //   （包括单工模式下面 eval 的 <|im_end|>...<|tts_bos|> assistant prompt，
    //    那段也算到 response unit 里一起删，不会重复记账，因为它没经过
    //    prefill 的 register_unit_start/_end）。
    ctx_omni->begin_decode_metrics();
    decode_start_cache_len = ctx_omni->n_past;

    // 只有启用 TTS 时才设置 speek_done 为 false
    if (emit_tts) {
        ctx_omni->set_speech_done(false);
    }
    
    // 🔧 [对齐 Python MiniCPM-o-4_5-latest] 根据模式设置不同的 assistant generation prompt
    // 
    // === 非双工模式 (Simplex) ===
    // Python default_tts_chat_template:
    //   {% if add_generation_prompt %}{{ '<|im_start|>assistant\n' + think_str + '<|tts_bos|>' }}{% endif %}
    // 其中 think_str = "<think>\n\n</think>\n\n"
    // 
    // 注意：stream_prefill 已经添加了 <|audio_start|>[audio]<|audio_end|>
    //       这里只需要添加关闭用户消息的 <|im_end|> 和 assistant generation prompt
    // 
    // 完整的 assistant generation prompt (非双工 TTS):
    //   <|im_end|>\n             (关闭用户消息，stream_prefill 已添加 <|audio_end|>)
    //   <|im_start|>assistant\n  (开始 assistant turn)
    //   <think>\n\n</think>\n\n  (think 标记，注意换行符)
    //   <|tts_bos|>              (TTS 开始标记)
    //
    // === 双工模式 (Duplex) ===
    // 双工模式使用 <unit> 标记，不使用标准 chat template
    // stream_prefill 添加 <unit>[audio_embed] (无 audio_start/end)
    // 模型自动输出 <|speak|> 或 <|listen|> 来控制对话流程
    
    if (ctx_omni->duplex_mode) {
        // 🔧 [双工模式] 不需要添加 assistant prompt
        // 双工模型会根据上下文自动决定说话还是继续监听
        // stream_prefill 已添加 <unit>[audio_embed]
        // 模型会输出 <|speak|>xxx<|chunk_eos|> 或 <|listen|><|chunk_eos|>
        print_with_timestamp("stream_decode: 双工模式，跳过 assistant prompt\n");

        // [Case 2 抢答] 会话开局前 N 次 stream_decode 强制 LISTEN，
        // 与 Python duplex_config.force_listen_count=3 对齐。
        // 防止 browser MediaStreamTrack 开启时的瞬态噪声 + 强 system prompt
        // 组合导致模型第一个 chunk 直接 SPEAK。
        // 这里直接发 __IS_LISTEN__ 到 text_queue 走 LISTEN 分支，不启动 LLM 采样。
        // 用户音频的 KV cache 已经在 stream_prefill 阶段写入，所以不会丢失上下文。
        if (ctx_omni->force_listen_used < ctx_omni->force_listen_count) {
            ctx_omni->force_listen_used++;
            {
                std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                if (ctx_omni->special_token_listen >= 0) {
                    common_sampler_accept(ctx_omni->ctx_sampler, ctx_omni->special_token_listen, true);
                    std::vector<llama_token> tokens = {ctx_omni->special_token_listen};
                    eval_tokens(ctx_omni, ctx_omni->params, tokens,
                                ctx_omni->params->n_batch, &ctx_omni->n_past);
                }
                if (ctx_omni->duplex_slot_protocol && ctx_omni->slot_token_ai_spoken_end >= 0) {
                    std::vector<llama_token> tokens = {ctx_omni->slot_token_ai_spoken_end};
                    eval_tokens(ctx_omni, ctx_omni->params, tokens,
                                ctx_omni->params->n_batch, &ctx_omni->n_past);
                }
                if (ctx_omni->special_token_unit_end >= 0) {
                    std::vector<llama_token> tokens = {ctx_omni->special_token_unit_end};
                    eval_tokens(ctx_omni, ctx_omni->params, tokens,
                                ctx_omni->params->n_batch, &ctx_omni->n_past);
                }
            }
            ctx_omni->slide_last_was_listen = true;
            ctx_omni->ended_with_listen = true;
            ctx_omni->current_turn_ended = ctx_omni->ls_binary_mode ? true : false;
            if (emit_tts) {
                ctx_omni->set_speech_done(true);
            }
            print_with_timestamp("LLM Duplex: force_listen %d/%d, skip generation and emit __IS_LISTEN__\n",
                                 ctx_omni->force_listen_used, ctx_omni->force_listen_count);
            {
                std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                ctx_omni->live_duplex_spoken_text.clear();
                ctx_omni->live_duplex_is_speaking = false;
                ctx_omni->live_duplex_reset_on_next_speak = false;
                if (ctx_omni->async) {
                    ctx_omni->publish_kv_length();
                    ctx_omni->text_queue.push_back("__IS_LISTEN__");
                    ctx_omni->text_done_flag = true;
                    ctx_omni->text_streaming = false;
                    ctx_omni->text_cv.notify_all();
                }
            }
            return true;
        }
    } else if (emit_tts) {
        // 🔧 [非双工 TTS 模式] 需要包含 <|tts_bos|>，告诉模型开始生成 TTS 文本
        // stream_prefill 已添加 <|audio_start|>[audio]<|audio_end|>，这里关闭用户消息并添加 assistant prompt
        // 格式: <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>
        std::string prompt = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>";
        print_with_timestamp("📍 [单工TTS] 添加 assistant prompt: \"%s\", n_past=%d\n", 
                            prompt.c_str(), ctx_omni->n_past);
        {
            std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
            eval_string(ctx_omni, ctx_omni->params, prompt.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
        }
        print_with_timestamp("📍 [单工TTS] assistant prompt 完成, n_past=%d\n", ctx_omni->n_past);
    } else {
        // 🔧 [非双工纯 LLM 模式] 使用空 thinking block，避免 Qwen3/MiniCPM-o
        // 在面向用户的回答里直接生成 <think>...</think>。
        // 格式: <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
        std::string prompt = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        {
            std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
            eval_string(ctx_omni, ctx_omni->params, prompt.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
        }
    }
    LOG_INF("<user>%s\n", ctx_omni->params->prompt.c_str());
    LOG_INF("<assistant>");
    const int max_tgt_len = ctx_omni->params->n_predict < 0 ? ctx_omni->params->n_ctx : ctx_omni->params->n_predict;
    print_with_timestamp("LLM decode: max_tgt_len = %d, n_predict = %d, n_ctx = %d\n", 
                         max_tgt_len, ctx_omni->params->n_predict, ctx_omni->params->n_ctx);
    // LLM chunk size: 每chunk推送给TTS的LLM tokens数量
    // 原始Python: generate_chunk_size=10
    // 注意：step_size影响TTS条件长度，可能影响音质
    // step_size=5: 首响更快(612ms)但可能影响音质
    // step_size=10: 首响稍慢(791ms)但音质更稳定
    int step_size = 10;  // 恢复原始值
    std::string response = "";
    
    // tts streaming memory
    std::string tts_txt = "";
    int chunk_idx = 0;
    std::vector<llama_token> audio_input_ids;
    // TODO write to specific buffers
    std::vector<float> tts_output;
    tts_output.resize(1/* batch_size */ * (ctx_omni->params->n_ctx /* seq_len */ * 2) * 256);
    bool llm_finish = false;
    // A sampled <|im_end|> is already in KV; the simplex turn close must not add another.
    bool reply_closed = false;
    bool llm_first_token_logged = false;
    
    // 🔧 [修复双工缺字问题] 记录当前 chunk 是否是 turn 的结束
    // 此变量随 LLMOut 一起传递给 TTS 线程，避免全局状态的时序问题
    bool local_is_end_of_turn = false;
    // 🔧 [P0-打断检测] 双工模式下记录当前 chunk 生成的 token 数
    int current_chunk_tokens = 0;
    int chunk_decode_step = 0;
    auto * speech_queue = emit_tts && ctx_omni->tts_thread_info ? ctx_omni->tts_thread_info->stage.get() : nullptr;
    for (int il = 0; il < max_tgt_len; ) {
        auto decode_work = LLMSpeechQueue::measure_work(speech_queue, LLMSpeechQueue::Stage::producer);
        // 🔧 [P0-打断检测] 外层循环也检测 break_event
        if (ctx_omni->generation_interrupted()) {
            if (ctx_omni->duplex_mode) {
                std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                ctx_omni->tool_call_parse_state = {};
                ctx_omni->live_duplex_spoken_text.clear();
                ctx_omni->live_duplex_is_speaking = false;
                ctx_omni->live_duplex_reset_on_next_speak = false;
            }
            llm_finish = true;
            break;
        }
        fflush(stdout);
        response = "";
        fflush(stdout);
        
        // 注意: speek_done=true 现在只表示"TTS 完成，可接受新 prefill"
        // 不再用于控制 LLM 退出。LLM 应该正常完成直到 EOS 或达到最大长度。
        fflush(stdout);
        
        int jl = 0;  // 计数有效的 TTS token 数量
        int total_tokens_generated = 0;  // 计数总共生成的 token 数量（包括被过滤的）
        // 收集当前chunk的token IDs和hidden states用于TTS条件生成
        // 🔧 [优化] 只收集有效的 TTS token，确保每次给 TTS 的都是 step_size 个有效 token
        std::vector<llama_token> chunk_token_ids;
        std::string tts_spoken_text;
        std::vector<float> chunk_hidden_states;
        int llm_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
        
        // 🔧 [修复双工缺字问题] 每个 chunk 开始时重置 is_end_of_turn 状态
        // 只有当检测到 TURN_EOS/TTS_EOS/EOS 时才会在下面设置为 true
        local_is_end_of_turn = false;
        
        // 🔧 [单双工适配] chunk 限制只在双工模式下生效
        // - 双工模式: 每个 chunk 最多 max_new_speak_tokens_per_chunk 个 tokens，便于及时响应打断
        // - 单工模式: 无限制，LLM 生成直到 EOS
        int max_chunk_tokens = ctx_omni->duplex_mode ? ctx_omni->max_new_speak_tokens_per_chunk : 0;
        bool chunk_limit_reached = (max_chunk_tokens > 0 && current_chunk_tokens >= max_chunk_tokens);
        const int cur_step_size = ctx_omni->duplex_mode ? ((il == 0) ? 4 : 7) : step_size;
        {
            fflush(stdout);
            // 🔧 [重要] 循环直到收集到 cur_step_size 个有效 token，而不是生成 cur_step_size 个 token
            // 🔧 [P0-打断检测] 检测 break_event，支持双工模式下的打断
            // 🔧 [P2-chunk限制] 检测 max_new_speak_tokens_per_chunk，便于及时响应打断
            while (jl < cur_step_size && total_tokens_generated < 96 && !llm_finish && !ctx_omni->generation_interrupted() && !chunk_limit_reached &&
                   (ctx_omni->duplex_mode || total_tokens_generated < max_tgt_len - il)) {
                // streaming llm
                const char * tmp = nullptr;
                float * hidden_states = nullptr;

                llama_token sampled_token = 0;
                {
                    std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                    // 使用新函数获取token文本、hidden state和token ID
                    tmp = llama_loop_with_hidden_and_token(ctx_omni, ctx_omni->params, ctx_omni->ctx_sampler, ctx_omni->n_past, hidden_states, sampled_token, chunk_decode_step);
                }

                chunk_decode_step++;
                total_tokens_generated++;

                const int spoken = omni_collect_spoken_token(
                    ctx_omni, sampled_token, tmp, hidden_states, llm_n_embd,
                    chunk_token_ids, chunk_hidden_states, tts_spoken_text);
                jl += spoken;
                current_chunk_tokens += spoken;
                if (max_chunk_tokens > 0 && current_chunk_tokens >= max_chunk_tokens) {
                    chunk_limit_reached = true;
                }

                if (!llm_first_token_logged) {
                    llm_first_token_logged = true;
                }
                if (tmp == nullptr) {
                    LOG_ERR("llama_loop returned nullptr!");
                    break;
                }
                
                // 🔧 [调试日志] 记录每个生成的 token 到文件
                
                // 🔧 [使用 token ID 检测] 使用缓存的 token ID 进行检测，比字符串比较更高效
                OmniTokenType token_type = get_token_type(ctx_omni, sampled_token);
                if (token_type != OmniTokenType::NORMAL) {
                }

                if (ctx_omni->duplex_mode) {
                    if (token_type == OmniTokenType::TURN_EOS || 
                        token_type == OmniTokenType::TTS_EOS ||
                        token_type == OmniTokenType::EOS) {
                        local_is_end_of_turn = true;
                        ctx_omni->current_turn_ended = true;
                        {
                            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                            ctx_omni->live_duplex_reset_on_next_speak = true;
                        }
                    } else if (token_type == OmniTokenType::LISTEN) {
                        // 🔧 [修复尾音问题] LISTEN 表示切回听状态：
                        // - 如果之前在 SPEAK（slide_last_was_listen=false），说明本轮发言刚结束，
                        //   TTS buffer 里可能有不足 chunk_size(25) 的残留 token，必须 flush 出去，
                        //   否则残留 token 会被带入下一轮，造成尾音串接到下轮开头。
                        // - 如果之前已经在 listen（slide_last_was_listen=true，比如会话开局
                        //   用户还没说话、或模型连续生成 listen），则没有 speak 内容要 flush，
                        //   不应触发 is_end_of_turn（否则 TTS 会错误地添加 text_eos_embed 并生成杂音）。
                        // 注意：slide_last_was_listen 由 LISTEN 分支末尾更新（见下方 9386 行附近），
                        // 此处读到的是"上一个 chunk 结束时的状态"，正好用于判断。
                        if (!ctx_omni->slide_last_was_listen.load() && !ctx_omni->current_turn_ended.load()) {
                            local_is_end_of_turn = true;
                            print_with_timestamp("LLM Duplex: LISTEN detected after SPEAK, set is_end_of_turn=true to flush TTS buffer\n");
                        } else {
                            print_with_timestamp("LLM Duplex: LISTEN during listen/ended state, skip flush\n");
                        }
                    }
                }
                
                if (omni_is_end_token(ctx_omni, sampled_token)){
                    llm_finish = true;
                    reply_closed = !ctx_omni->duplex_mode &&
                        common_token_to_piece(ctx_omni->ctx_llama, sampled_token, true) == "<|im_end|>";
                    
                    // 🔧 [与 Python 对齐] 设置 llm_generation_done 标志
                    // TTS 线程会检查这个标志来决定是否添加 text_eos_embed
                    if (!ctx_omni->duplex_mode) ctx_omni->llm_generation_done.store(true);
                    print_with_timestamp("LLM: detected end token, set llm_generation_done=true\n");
                    
                    // 🔧 [P1-双工模式] 设置 current_turn_ended 状态
                    // Python: end_of_turn = last_id in turn_terminator_token_ids (只有 turn_eos)
                    // 只有 TURN_EOS 和 TTS_EOS 才标记轮次真正结束
                    // CHUNK_EOS/CHUNK_TTS_EOS 只是 chunk 结束，轮次未结束
                    // LISTEN 只是暂时切换到听状态，用户说完后模型还要继续回复
                    // 这样 TTS KV cache 才能在多轮 speak-listen-speak 中保持连续
                    if (token_type == OmniTokenType::TURN_EOS || 
                        token_type == OmniTokenType::TTS_EOS ||
                        token_type == OmniTokenType::EOS) {
                        ctx_omni->current_turn_ended = true;
                    } else if (token_type == OmniTokenType::LISTEN) {
                        // LISTEN: 不设置 current_turn_ended，保持 TTS 状态连续
                    }
                    
                    // 🔧 [P1-双工模式] <|listen|> token 特殊处理：
                    // - 在双工模式下，<|listen|> 表示模型主动切换到听状态
                    // - 需要通过 text_queue 通知 SSE 客户端
                    // - 设置 ended_with_listen 标志，让 stream_decode 末尾不清理 KV cache
                    if (token_type == OmniTokenType::LISTEN && ctx_omni->duplex_mode) {
                        ctx_omni->ended_with_listen = true;
                        ctx_omni->slide_last_was_listen = true;
                        {
                            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                            ctx_omni->live_duplex_spoken_text.clear();
                            ctx_omni->live_duplex_is_speaking = false;
                            ctx_omni->live_duplex_reset_on_next_speak = false;
                            if (ctx_omni->async) {
                                ctx_omni->publish_kv_length();
                                ctx_omni->text_queue.push_back("__IS_LISTEN__");
                                ctx_omni->text_cv.notify_all();
                            }
                        }
                    } else if (ctx_omni->duplex_mode) {
                        ctx_omni->slide_last_was_listen = false;
                    }
                    
                    // Don't add end tokens to response
                    break;
                }

                // Copy tmp to a local string immediately to avoid issues with static string
                std::string tmp_str(tmp);
                response += tmp_str;
                fflush(stdout);
            }
            fflush(stdout);
            fflush(stdout);
        }
        fflush(stdout);
        
        // 🔧 [P2-chunk限制] 如果达到 chunk 限制，结束当前 decode
        // 这与 Python 双工 server 行为一致：每次 generate 只返回一个 chunk
        // 客户端需要再次调用 stream_decode 获取下一个 chunk
        if (ctx_omni->system_snapshot_restore_failed.load()) break;
        if (chunk_limit_reached && !llm_finish) {
            
            // 🔧 [P0-修复] 与 Python 对齐：达到 chunk 限制时，强制添加 <|chunk_eos|> token
            // Python: self.decoder.feed(self.decoder.embed_token(self.chunk_eos_token_id))
            if (ctx_omni->special_token_chunk_eos >= 0) {
                std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                // Feed chunk_eos token to model (update KV cache)
                std::vector<llama_token> chunk_eos_tokens = {ctx_omni->special_token_chunk_eos};
                eval_tokens(ctx_omni, ctx_omni->params, chunk_eos_tokens, 
                           ctx_omni->params->n_batch, &ctx_omni->n_past);
            }
            // 这样 SSE 流会结束，客户端可以再次调用 decode
            llm_finish = true;
            // 注意：不重置 current_chunk_tokens，下次 decode 会从 0 开始
            current_chunk_tokens = 0;
        }
        
        // MiniCPM-o 5.5 duplex slot protocol: feed </ai_spoken_slot> before </unit> when chunk finishes
        if (ctx_omni->duplex_mode && llm_finish && ctx_omni->duplex_slot_protocol && ctx_omni->slot_token_ai_spoken_end >= 0) {
            std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
            std::vector<llama_token> slot_end_tokens = {ctx_omni->slot_token_ai_spoken_end};
            eval_tokens(ctx_omni, ctx_omni->params, slot_end_tokens,
                       ctx_omni->params->n_batch, &ctx_omni->n_past);
        }

        // add </unit> token after each chunk
        if (ctx_omni->duplex_mode && llm_finish && ctx_omni->special_token_unit_end >= 0) {
            std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
            // Feed </unit> token to model (update KV cache)
            std::vector<llama_token> unit_end_tokens = {ctx_omni->special_token_unit_end};
            eval_tokens(ctx_omni, ctx_omni->params, unit_end_tokens, 
                       ctx_omni->params->n_batch, &ctx_omni->n_past);
        }
        fflush(stdout);
        if (!response.empty()) {
            fflush(stdout);
        } else {
            fflush(stdout);
        }
        fflush(stdout);
        if (il == 0){
        }
        // 🔧 使用总生成的 token 数量更新 il（用于和 max_tgt_len 比较）
        il += total_tokens_generated;
        if (!ctx_omni->duplex_mode && il >= max_tgt_len && !ctx_omni->generation_interrupted()) {
            // A capped simplex response is complete even when the model did not emit EOS.
            llm_finish = true;
            ctx_omni->llm_generation_done.store(true);
        }
        
        // 🔧 [统一处理] 移除响应中的所有特殊结束 token
        // 注意: <|speak|> 不是结束 token，而是开始说话的标记，应该被移除但不截断后面内容
        {
            static const std::vector<std::string> end_token_strings = {
                "<|tts_eos|>",
                "</s>",
                "<|listen|>",
                "<|turn_eos|>",
                "<|chunk_eos|>",
                "<|chunk_tts_eos|>"
                // 注意：移除了 <|speak|>，它不是结束 token
            };
            
            // 对于结束 token，截断其后的内容
            for (const auto& delimiter : end_token_strings) {
                size_t end = response.find(delimiter);
                if (end != std::string::npos) {
                    response = response.substr(0, end);
                }
            }
            
            // 🔧 [特殊处理] 开始/控制标记直接移除（不截断后面内容）
            static const std::vector<std::string> inline_token_strings = {
                "<|speak|>",
                "<think>",
                "</think>",
            };
            for (const auto & token : inline_token_strings) {
                size_t pos = response.find(token);
                while (pos != std::string::npos) {
                    response.erase(pos, token.length());
                    pos = response.find(token);
                }
            }
        }
        fflush(stdout);
        // push text fragment to text_queue (both sync and async modes)
        if (!response.empty()) {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->publish_kv_length();
            ctx_omni->text_queue.push_back(response);
            ctx_omni->text_cv.notify_all();
        }
        if (ctx_omni->async){
            fflush(stdout);

            if (emit_tts && ctx_omni->tts_thread_info && (!chunk_token_ids.empty() || local_is_end_of_turn)) {
                decode_work.finish();
                auto llm_out = std::make_unique<LLMOut>();
                llm_out->timing = {ctx_omni->stream_decode_start_time, ctx_omni->wav_turn_base};
                llm_out->audio_generation = audio_generation;
                llm_out->n_past = ctx_omni->n_past;
                llm_out->llm_finish = llm_finish;
                llm_out->debug_dir = debug_dir;
                // 填充token IDs和hidden states用于TTS条件生成
                llm_out->n_embd = llm_n_embd;
                // 🔧 [修复双工缺字问题] 传递 is_end_of_turn 状态
                // 此状态随数据一起传递，确保 TTS 处理的是与当前 chunk 对应的状态
                llm_out->is_end_of_turn = local_is_end_of_turn;
                
                // 🔧 [诊断日志] 打印 LLM 推送给 TTS 的数据
                {
                    std::string token_ids_str = "";
                    for (size_t i = 0; i < chunk_token_ids.size() && i < 20; i++) {
                        token_ids_str += std::to_string(chunk_token_ids[i]);
                        if (i < chunk_token_ids.size() - 1 && i < 19) token_ids_str += " ";
                    }
                    if (chunk_token_ids.size() > 20) token_ids_str += "...";
                    
                    print_with_timestamp("LLM->TTS: text='%s', n_tokens=%zu, hidden_size=%zu, n_embd=%d, token_ids=[%s]\n",
                                        response.c_str(),
                                        chunk_token_ids.size(),
                                        chunk_hidden_states.size(),
                                        llm_n_embd,
                                        token_ids_str.c_str());
                }
                
                llm_out->text = std::move(tts_spoken_text);
                llm_out->token_ids = std::move(chunk_token_ids);
                llm_out->hidden_states = std::move(chunk_hidden_states);
                auto & tts = *ctx_omni->tts_thread_info;
                if (tts.stage) {
                    if (!omni_push_speech(*tts.stage, {audio_generation, local_is_end_of_turn, std::move(llm_out)})) {
                        break;
                    }
                } else {
                    std::unique_lock<std::mutex> lock(tts.mtx);
                    tts.cv.wait(lock, [&] {
                        return !ctx_omni->tts_thread_running || ctx_omni->generation_interrupted() ||
                               tts.queue.size() < (size_t)tts.MAX_QUEUE_SIZE;
                    });
                    if (!ctx_omni->tts_thread_running || ctx_omni->generation_interrupted()) {
                        break;
                    }
                    if (!ctx_omni->speek_done || ctx_omni->duplex_mode) {
                        tts.queue.push(llm_out.get());
                        llm_out.release();
                        lock.unlock();
                        tts.cv.notify_all();
                    }
                }
                fflush(stdout);
            }
            fflush(stdout);
        }else{
            fflush(stdout);
        }
        fflush(stdout);
        if (llm_finish) break;
    }
    fflush(stdout);
    // 🔧 [P1-SSE响应] 推送轮次结束标记
    // mark text done
    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        // 推送 end_of_turn 标记，让客户端知道当前轮次结束
        if (ctx_omni->system_snapshot_restore_failed.load()) {
            ctx_omni->text_queue.clear();
        } else if (!ctx_omni->duplex_mode || !ctx_omni->ended_with_listen) {
            ctx_omni->publish_kv_length();
            ctx_omni->text_queue.push_back("__END_OF_TURN__");
        }

        ctx_omni->text_done_flag = true;
        ctx_omni->text_cv.notify_all();
        ctx_omni->text_streaming = false;
    }
    // Safety checks before cleanup
    if (ctx_omni == nullptr) {
        LOG_ERR("stream_decode: ctx_omni is nullptr in cleanup!");
        return false;
    }
    if (ctx_omni->ctx_llama == nullptr) {
        LOG_ERR("stream_decode: ctx_omni->ctx_llama is nullptr in cleanup!");
        return false;
    }
    if (ctx_omni->params == nullptr) {
        LOG_ERR("stream_decode: ctx_omni->params is nullptr in cleanup!");
        return false;
    }
    
    if (ctx_omni->system_snapshot_restore_failed.load() || ctx_omni->session_stop_event.load()) {
        return false;
    }
    // ==================== 轮次边界记录与滑窗检查 ====================
    // 🔧 [单工多轮对话] 在 decode 结束时：
    // 1. 先检查并执行滑窗（基于之前的轮次边界）
    // 2. 再记录当前轮次的结束边界（作为下一轮的开始位置）
    if (!ctx_omni->duplex_mode) {
        {
            std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
            ctx_omni->tool_call_parse_state = {};
        }
        std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
        // 🔧 [滑窗检查] 检查是否需要执行滑窗，确保下一轮有足够空间
        // 当 n_past > n_ctx - reserved_space 时执行滑窗
        const int reserved_space = 1024;  // 预留空间
        const int n_ctx = ctx_omni->params->n_ctx;
        
        if (ctx_omni->n_past > n_ctx - reserved_space) {
            print_with_timestamp("⚠️ Decode 结束滑窗检查: n_past=%d > n_ctx-reserved=%d，需要滑窗\n",
                                 ctx_omni->n_past, n_ctx - reserved_space);
            
            // 调用滑窗函数，传入 reserved_space 作为需要腾出的空间
            if (!kv_cache_slide_window(ctx_omni, ctx_omni->params, reserved_space)) {
                return false;
            }
        } else {
            print_with_timestamp("📍 Decode 结束: n_past=%d, 剩余空间=%d, 无需滑窗\n",
                                 ctx_omni->n_past, n_ctx - ctx_omni->n_past);
        }
        
        // 🔧 [轮次边界] 记录当前轮次的结束位置（也是下一轮的开始位置）
        // 一个完整轮次 = 用户提问（可能多个 audio prefill）+ 模型回答
        // 这样按轮次删除时，可以删除完整的"问答对"
        ctx_omni->round_start_positions.push_back(ctx_omni->n_past);
        print_with_timestamp("📍 轮次 %zu 结束，记录边界于 n_past=%d\n",
                             ctx_omni->round_start_positions.size(), ctx_omni->n_past);
        // 🔧 [turn 级滑窗] 本 turn 已完结，之后注册的 UnitEntry 归入下一个 turn
        ctx_omni->current_turn_id++;
        
        // 🔧 [整合] 为下一轮准备 <|im_end|>\n<|im_start|>user\n
        // 第一轮的 <|im_start|>user\n 在 sys prompt 末尾
        // 后续轮次需要在 decode 结束时添加，结束当前 assistant 回复并开始新一轮 user 输入
        // If the model closed the reply with <|im_end|>, that token is already in KV.
        const char * next_user = reply_closed ? "\n<|im_start|>user\n" : "<|im_end|>\n<|im_start|>user\n";
        eval_string(ctx_omni, ctx_omni->params, next_user, ctx_omni->params->n_batch, &ctx_omni->n_past, false);
        print_with_timestamp("📍 为下一轮准备: eval %s, n_past=%d\n",
                             reply_closed ? "\\n<|im_start|>user\\n" : "<|im_end|>\\n<|im_start|>user\\n", ctx_omni->n_past);
    }
    
    // ==================== response unit 注册 ====================
    // 把这一轮 decode 期间通过采样写入 KV 的所有 token 打包成一个
    // type = "response" 的 UnitEntry，挂到 unit_history 里。
    //
    // 为什么必须做这件事：
    //   1. unit-based 滑窗（sliding_window_enforce + sliding_window_drop_next_unit）
    //      只会按 unit_history 里的条目去 drop。如果 response 段从来没被注册，
    //      它就永远停留在 KV 里，谁也删不掉，长会话下迟早把上下文撑爆。
    //   2. 一致性检查 expected = preserve + sum(units.length) 也要求每一段
    //      占用 KV 的 token 都有对应记账，否则会反复打印
    //      "❌ CONSISTENCY ERROR! preserve=X + sum(units)=Y != cache=Z"。
    //
    // 注意点：
    //   - type 必须不是 "system"，这样 sliding_window_drop_next_unit 才愿意删它
    //     （那里是 `if (entry.type == "system") continue;`）。
    //   - 真正释放 KV 的链路是
    //       sliding_window_drop_next_unit
    //         -> sliding_window_drop_unit
    //         -> sliding_window_drop_tokens_from_cache
    //     而 sliding_window_drop_tokens_from_cache 已经在前面修过：
    //     llama_memory_seq_rm 之后会跟一次 llama_memory_seq_add(..., -length)，
    //     把后段 position 向前平移，所以删 response unit 也是安全的、
    //     不会再触发 "inconsistent sequence positions"。
    //   - length 用 (n_past - decode_start_cache_len)，这是 decode 期间
    //     KV 实际增长的字节数，和 prefill 路径上 register_unit_end 的算法
    //     （current_cache_len - pending_unit_start_cache_len）保持一致。
    //   - 必须只在 sliding_window_config.mode != "off" 时执行，跟 prefill 路径上
    //     的 sliding_window_register_unit_start/_end 保持一致。
    //     原因：mode == "off" 时谁都不会消费 unit_history，如果在这里继续 push，
    //     会得到一个只增不减的 vector（轻度内存泄漏），而且一旦中途切回 basic，
    //     里面残留的 response 条目会让一致性检查直接对不上。
    if (ctx_omni->sliding_window_config.mode != "off") {
        int decode_end_cache_len = ctx_omni->n_past;

        // decode_start_cache_len 默认值是 -1，正常路径上会在 "wait prefill done"
        // 之后被赋成"prefill 完成时的 n_past"。如果中途异常退出导致没赋值，
        // 就跳过本次记账，避免把整段 cache 当 response 误记。
        if (decode_start_cache_len < 0) {
            print_with_timestamp(
                "[SW] register response unit: skipped, decode_start_cache_len 未初始化"
                " (可能 prefill 没正常完成)，跳过记账\n");
        } else {
            int response_len = decode_end_cache_len - decode_start_cache_len;
            if (response_len > 0) {
                UnitEntry entry;
                entry.unit_id = ctx_omni->next_unit_id++;
                entry.length  = response_len;
                entry.type    = "response";
                entry.is_listen = ctx_omni->ended_with_listen.load();
                // response 段和同轮的 prefill unit 共享 turn_id，
                // 这样按 turn 丢时会把“用户输入 + 模型回复”作为一个整体一次性丢掉。
                entry.turn_id = ctx_omni->current_turn_id;
                // generated_tokens 暂不在这里收集：decode 的 token 流已经通过
                // text_queue / TTS 通道处理掉了，这里只关心 KV 长度的记账。
                ctx_omni->unit_history.push_back(entry);

                print_with_timestamp(
                    "[SW] register response unit: unit_id=%d type=response len=%d "
                    "is_listen=%d turn_id=%d | cache=%d preserve=%d total_units=%zu\n",
                    entry.unit_id, entry.length, (int)entry.is_listen, entry.turn_id,
                    decode_end_cache_len, ctx_omni->system_preserve_length,
                    ctx_omni->unit_history.size());
            } else {
                print_with_timestamp(
                    "[SW] register response unit: skipped, response_len=%d "
                    "(start=%d, end=%d) — decode 没有写入新 token，无需记账\n",
                    response_len, decode_start_cache_len, decode_end_cache_len);
            }
        }
    }

    // 双工模式：只在 LISTEN 结束时记录 round 边界（一个完整的"说+听"轮次结束）
    // 这样 round 覆盖完整的 [unit+SPEAK...unit+LISTEN] 序列，
    // 滑窗按 round 截断时不会把连续 SPEAK 或 unit 从中间切开
    if (ctx_omni->duplex_mode) {
        if (ctx_omni->ended_with_listen) {
            ctx_omni->round_start_positions.push_back(ctx_omni->n_past);
            print_with_timestamp("📍 round boundary at n_past=%d, total rounds=%zu\n",
                                 ctx_omni->n_past, ctx_omni->round_start_positions.size());
            // 🔧 [turn 级滑窗] 双工下以 ended_with_listen 作为一个完整 turn 的结束
            //   （一个 turn 覆盖 [unit+SPEAK...unit+LISTEN] 的完整闭环）
            ctx_omni->current_turn_id++;
        }
    } else {
        // clean_kvcache(ctx_omni);
        // eval_prefix(ctx_omni, ctx_omni->params);
    }
    
    ctx_omni->publish_kv_length();
    return true;
}

// ============================================================================
// ===== DUPLEX SESSION (high-level) ==========================================
// ----------------------------------------------------------------------------
// 把 stream_prefill / stream_decode 的"两步式 + producer 节奏不同步"调度封装成
// 一个简单接口：调用方只管 push_frame / wait_next_frame。
//
// 内部双 worker 模型：
//   - prefill_worker: 从 pending 队列拿 frame，调 stream_prefill(idx>=1)；
//                     stream_prefill submits a frame to the encoder lanes
//   - decode_worker:  拿到 prefill 已提交的 frame_id，调 stream_decode；
//                     stream_decode 阻塞等 duplex_llm_thread 完成本帧 prefill+decode
// 两 worker 之间通过 decode_pending 队列保持顺序，与 duplex_llm_thread_func 内的
// 1:1 配对配合，确保 KV cache 严格按 push 顺序写入。
// ============================================================================

static void duplex_session_prefill_worker_func(omni_context * ctx_omni) {
    llama_set_current_thread_name("omni-prefill");
    omni_apply_ctx_cpu_affinity(ctx_omni);
    DuplexSession * sess = ctx_omni->duplex_session;
    while (true) {
        OmniDuplexPendingFrame pf;
        {
            std::unique_lock<std::mutex> lk(sess->pending_mtx);
            sess->pending_cv.wait(lk, [&]{
                return !sess->pending_frames.empty() || !sess->running.load();
            });
            if (!sess->running.load() && sess->pending_frames.empty()) break;
            pf = std::move(sess->pending_frames.front());
            sess->pending_frames.pop();
        }
        // pending 出队 → 通知 push_frame 阻塞侧（如有）队列有空位
        sess->pending_cv.notify_all();

        // Submit the frame to both encoder lanes.
        const bool stop_requested = ctx_omni->session_stop_event.load(std::memory_order_acquire);
        const OmniDuplexFrameTag tag{static_cast<int>(pf.frame_id), pf.generation};
        bool ok = !stop_requested &&
                  stream_prefill(ctx_omni, pf.frame.aud_fname, pf.frame.img_fname,
                                 tag.frame_id, pf.frame.max_slice_nums, pf.frame.text, &tag,
                                 std::move(pf.frame.raw_rgb), std::move(pf.frame.aud_wav));

        OmniDuplexInflightFrame inf;
        inf.frame_id       = pf.frame_id;
        inf.generation     = pf.generation;
        inf.user_seq       = pf.frame.user_seq;
        inf.t_push         = pf.t_push;
        inf.t_prefilled    = std::chrono::high_resolution_clock::now();
        inf.prefill_failed = !ok;
        {
            std::unique_lock<std::mutex> lk(sess->decode_mtx);
            sess->decode_pending.push(std::move(inf));
        }
        sess->decode_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(sess->decode_mtx);
        sess->prefill_exited = true;
    }
    sess->decode_cv.notify_all();
}

static void duplex_session_decode_worker_func(omni_context * ctx_omni) {
    llama_set_current_thread_name("omni-decode");
    omni_apply_ctx_cpu_affinity(ctx_omni);
    DuplexSession * sess = ctx_omni->duplex_session;
    while (true) {
        OmniDuplexInflightFrame inf;
        {
            std::unique_lock<std::mutex> lk(sess->decode_mtx);
            sess->decode_cv.wait(lk, [&]{
                return !sess->decode_pending.empty() || sess->prefill_exited;
            });
            if (sess->decode_pending.empty()) break;
            inf = std::move(sess->decode_pending.front());
            sess->decode_pending.pop();
        }

        OmniDuplexFrameResult r;
        r.user_seq = inf.user_seq;
        r.frame_id = inf.frame_id;

        if (inf.prefill_failed ||
            ctx_omni->session_stop_event.load(std::memory_order_acquire) ||
            !omni_audio_current(ctx_omni, inf.generation)) {
            r.ok = false;
        } else {
            // 等本帧 LLM 完成
            auto t_dec_start = std::chrono::high_resolution_clock::now();
            const OmniDuplexFrameTag tag{static_cast<int>(inf.frame_id), inf.generation};
            bool ok = stream_decode(ctx_omni, sess->debug_dir, tag.frame_id, true, &tag);
            auto t_dec_end   = std::chrono::high_resolution_clock::now();

            r.ok       = ok;
            r.is_speak = !ctx_omni->ended_with_listen.load();

            // 收集本帧文本（剔除控制 token）
            {
                std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
                while (!ctx_omni->text_queue.empty()) {
                    std::string piece = ctx_omni->text_queue.front();
                    ctx_omni->text_queue.pop_front();
                    if (piece == "__IS_LISTEN__" || piece == "__END_OF_TURN__") continue;
                    r.text += piece;
                }
            }

            r.n_past_after = ctx_omni->n_past;
            {
                std::lock_guard<std::mutex> ft_lk(ctx_omni->frame_timing_mtx);
                auto ft_it = ctx_omni->frame_timing.find((int) inf.frame_id);
                if (ft_it != ctx_omni->frame_timing.end()) {
                    r.ms_encode  = ft_it->second.ms_encode_wall;
                    r.ms_prefill = ft_it->second.ms_prefill_llm;
                    ctx_omni->frame_timing.erase(ft_it);
                }
            }
            r.ms_decode = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_start).count();
            r.ms_total  = std::chrono::duration<double, std::milli>(t_dec_end - inf.t_push).count();
        }
        r.ms_prefill_submit = std::chrono::duration<double, std::milli>(inf.t_prefilled - inf.t_push).count();

        {
            std::unique_lock<std::mutex> lk(sess->done_mtx);
            sess->done_results.push(std::move(r));
        }
        sess->done_cv.notify_all();
        sess->in_flight.fetch_sub(1);
    }
}

bool omni_duplex_session_begin(struct omni_context * ctx_omni,
                               const std::string & voice_audio,
                               const std::string & debug_dir) {
    if (!ctx_omni) {
        LOG_ERR("omni_duplex_session_begin: ctx_omni is null\n");
        return false;
    }
    if (ctx_omni->duplex_session != nullptr) {
        LOG_WRN("omni_duplex_session_begin: session already exists, refuse to begin twice\n");
        return false;
    }
    if (!ctx_omni->duplex_mode || !ctx_omni->async) {
        LOG_ERR("omni_duplex_session_begin: requires duplex_mode=true && async=true\n");
        return false;
    }

    {
        std::lock_guard<std::mutex> tlock(ctx_omni->text_mtx);
        ctx_omni->live_duplex_spoken_text.clear();
        ctx_omni->live_duplex_is_speaking = false;
        ctx_omni->live_duplex_reset_on_next_speak = false;
    }
    {
        std::lock_guard<std::mutex> ftlock(ctx_omni->frame_timing_mtx);
        ctx_omni->frame_timing.clear();
    }

    // 1. 走 index=0 的 stream_prefill：初始化 system prompt + voice clone +
    //    启动 duplex pipeline (VPM / APM / LLM) + tts/t2w 线程。
    if (!stream_prefill(ctx_omni, voice_audio, /*img*/"", /*index*/0)) {
        LOG_ERR("omni_duplex_session_begin: stream_prefill(voice_audio, idx=0) failed\n");
        return false;
    }

    // 2. 创建 session 并启动 worker 线程
    auto * sess = new DuplexSession();
    sess->running.store(true);
    sess->debug_dir = debug_dir.empty() ? std::string("./") : debug_dir;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->duplex_lifecycle_mtx);
        if (ctx_omni->session_stop_event.load()) {
            delete sess;
            return false;
        }
        ctx_omni->duplex_session = sess;
    }

    sess->prefill_worker = std::thread(duplex_session_prefill_worker_func, ctx_omni);
    sess->decode_worker  = std::thread(duplex_session_decode_worker_func,  ctx_omni);

    print_with_timestamp("omni_duplex_session_begin: session ready (workers started)\n");
    return true;
}

int64_t omni_duplex_push_frame(struct omni_context * ctx_omni,
                               const OmniDuplexFrame & frame) {
    if (!ctx_omni || !ctx_omni->duplex_session) return -1;
    if ((frame.raw_rgb || !frame.img_fname.empty()) && !omni_vision_loaded(ctx_omni)) return -1;
    if (!valid_live_rgb(frame.raw_rgb.get(), frame.img_fname)) return -1;
    if (frame.aud_wav && !frame.aud_fname.empty()) return -1;
    DuplexSession * sess = ctx_omni->duplex_session;
    if (!sess->running.load()) return -1;

    OmniDuplexPendingFrame pf;
    pf.generation = ctx_omni->audio_generation.load();
    pf.frame    = frame;
    pf.t_push   = std::chrono::high_resolution_clock::now();
    int64_t frame_id;

    {
        std::unique_lock<std::mutex> lk(sess->pending_mtx);
        sess->pending_cv.wait(lk, [&]{
            return sess->pending_frames.size() < DuplexSession::PENDING_MAX || !sess->running.load() ||
                   !omni_audio_current(ctx_omni, pf.generation);
        });
        if (!sess->running.load() || !omni_audio_current(ctx_omni, pf.generation)) return -1;
        frame_id = sess->frame_id_counter.fetch_add(1) + 1; // Index zero is the system prompt.
        pf.frame_id = frame_id;
        sess->pending_frames.push(std::move(pf));
        sess->in_flight.fetch_add(1);
    }
    sess->pending_cv.notify_all();
    return frame_id;
}

bool omni_duplex_wait_next_frame(struct omni_context * ctx_omni,
                                 OmniDuplexFrameResult * out,
                                 int timeout_ms) {
    if (!ctx_omni || !ctx_omni->duplex_session || !out) return false;
    DuplexSession * sess = ctx_omni->duplex_session;

    std::unique_lock<std::mutex> lk(sess->done_mtx);
    if (timeout_ms < 0) {
        sess->done_cv.wait(lk, [&]{
            return !sess->done_results.empty() || !sess->running.load() || ctx_omni->session_stop_event.load();
        });
    } else if (timeout_ms == 0) {
        if (sess->done_results.empty()) return false;
    } else {
        bool got = sess->done_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]{
            return !sess->done_results.empty() || !sess->running.load() || ctx_omni->session_stop_event.load();
        });
        if (!got) return false;
    }
    if (sess->done_results.empty()) return false;
    *out = std::move(sess->done_results.front());
    sess->done_results.pop();
    return true;
}

std::string omni_duplex_peek_live_text(struct omni_context * ctx_omni,
                                       bool * out_is_speaking) {
    if (ctx_omni == nullptr) {
        if (out_is_speaking != nullptr) {
            *out_is_speaking = false;
        }
        return std::string();
    }
    std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
    const bool active_speaking =
        ctx_omni->live_duplex_is_speaking &&
        !ctx_omni->break_event.load(std::memory_order_acquire) &&
        !ctx_omni->session_stop_event.load(std::memory_order_acquire);
    if (out_is_speaking != nullptr) {
        *out_is_speaking = active_speaking;
    }
    return active_speaking ? ctx_omni->live_duplex_spoken_text : std::string();
}

bool omni_duplex_drain_tts_audio(struct omni_context * ctx_omni,
                                 int max_wait_ms,
                                 int idle_ms) {
    if (!ctx_omni) return false;
    if (!ctx_omni->async || !ctx_omni->use_tts) return true;

    const int tick_ms = 100;
    const int idle_ticks_required = std::max(1, idle_ms / tick_ms);
    const int max_ticks            = std::max(idle_ticks_required, max_wait_ms / tick_ms);

    int idle_ticks = 0;
    for (int i = 0; i < max_ticks; ++i) {
        if (ctx_omni->break_event.load()) return false;
        if (omni_tts_queues_empty(ctx_omni)) {
            if (++idle_ticks >= idle_ticks_required) return true;
        } else {
            idle_ticks = 0;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(tick_ms));
    }
    return false;
}

bool omni_duplex_finish_tts_audio(struct omni_context * ctx_omni, int max_wait_ms) {
    if (!ctx_omni || !ctx_omni->duplex_mode || ctx_omni->duplex_session) {
        return false;
    }
    if (!ctx_omni->async || !ctx_omni->use_tts) {
        return true;
    }
    if (ctx_omni->use_python_token2wav || !ctx_omni->tts_thread_info ||
        !ctx_omni->t2w_thread_info || !ctx_omni->token2wav_initialized ||
        !ctx_omni->token2wav_session) {
        return false;
    }

    return omni_wait_for_speech_marker(ctx_omni, false, max_wait_ms);
}

void omni_duplex_session_end(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->duplex_session) return;
    DuplexSession * sess = ctx_omni->duplex_session;

    {
        std::scoped_lock lock(sess->pending_mtx, sess->decode_mtx, sess->done_mtx);
        sess->running = false;
    }
    sess->pending_cv.notify_all();
    sess->decode_cv.notify_all();
    sess->done_cv.notify_all();
    if (sess->prefill_worker.joinable()) sess->prefill_worker.join();
    if (sess->decode_worker.joinable())  sess->decode_worker.join();

    {
        std::lock_guard<std::mutex> lock(ctx_omni->duplex_lifecycle_mtx);
        delete sess;
        ctx_omni->duplex_session = nullptr;
    }
    print_with_timestamp("omni_duplex_session_end: session destroyed\n");
}

uint64_t omni_advance_audio_generation(omni_context * ctx) {
    uint64_t generation;
    {
        std::lock_guard<std::mutex> lock(ctx->speek_mtx);
        if (ctx->tts_thread_info && ctx->tts_thread_info->stage) {
            ctx->tts_thread_info->stage->bump_generation();
            ctx->t2w_thread_info->stage->bump_generation();
        }
        generation = ctx->audio_generation.fetch_add(1) + 1;
    }
    ctx->speek_cv.notify_all();
    std::lock_guard<std::mutex> lifecycle_lock(ctx->duplex_lifecycle_mtx);
    if (auto * dup = ctx->duplex) {
        duplex_discard_stale_vision(ctx, *dup);
        std::lock_guard<std::mutex> lock(dup->llm_mtx);
        duplex_discard_stale_prefill(ctx, *dup);
        dup->llm_cv.notify_all();
        dup->in_flight_cv.notify_all();
    }
    return generation;
}

bool stop_speek(struct omni_context * ctx_omni){
    if (ctx_omni == nullptr) {
        return false;
    }
    bool native = false;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        native = ctx_omni->tts_thread_info && ctx_omni->tts_thread_info->stage;
        if (native) {
            ctx_omni->tts_thread_info->stage->bump_generation();
            ctx_omni->t2w_thread_info->stage->bump_generation();
        }
        ctx_omni->audio_generation.fetch_add(1);
        ctx_omni->break_event = true;
        ctx_omni->speek_done = true;
    }
    ctx_omni->speek_cv.notify_all();
    ctx_omni->current_turn_ended = true;
    ctx_omni->ended_with_listen = true;
    ctx_omni->slide_last_was_listen = true;
    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        ctx_omni->tool_call_parse_state = {};
        ctx_omni->live_duplex_spoken_text.clear();
        ctx_omni->live_duplex_is_speaking = false;
        ctx_omni->live_duplex_reset_on_next_speak = false;
    }
    if (!native && ctx_omni->tts_thread_info) {
        std::unique_lock<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
        ctx_omni->tts_barge_reset = true;
        while(!ctx_omni->tts_thread_info->queue.empty()){
            LLMOut *llm_out = ctx_omni->tts_thread_info->queue.front();
            if (llm_out) {
                delete llm_out;
                llm_out = nullptr;
            }
            ctx_omni->tts_thread_info->queue.pop();
        }
        ctx_omni->tts_thread_info->cv.notify_all();
    }
    if (!native && ctx_omni->t2w_thread_info) {
        std::unique_lock<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
        ctx_omni->t2w_barge_reset = true;
        while (!ctx_omni->t2w_thread_info->queue.empty()) {
            T2WOut * t2w_out = ctx_omni->t2w_thread_info->queue.front();
            ctx_omni->t2w_thread_info->queue.pop();
            delete t2w_out;
        }
        ctx_omni->t2w_thread_info->cv.notify_all();
    }
    std::lock_guard<std::mutex> lock(ctx_omni->duplex_lifecycle_mtx);
    if (auto * sess = ctx_omni->duplex_session) {
        {
            std::lock_guard<std::mutex> wait_lock(sess->pending_mtx);
            sess->pending_cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> decode_lock(sess->decode_mtx);
            sess->decode_cv.notify_all();
        }
    }
    if (auto * dup = ctx_omni->duplex) {
        duplex_discard_stale_vision(ctx_omni, *dup);
        // Pair publication with the wait mutex even when the queue was empty.
        std::lock_guard<std::mutex> wait_lock(dup->llm_mtx);
        duplex_discard_stale_prefill(ctx_omni, *dup);
        dup->llm_cv.notify_all();
        dup->decode_done_cv.notify_all();
        dup->in_flight_cv.notify_all();
    }
    return true;
}

void omni_request_stop(struct omni_context * ctx_omni) {
    if (!ctx_omni) return;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->speek_mtx);
        ctx_omni->session_stop_event = true;
    }
    stop_speek(ctx_omni);
    omni_stop_threads(ctx_omni);
    std::lock_guard<std::mutex> lock(ctx_omni->duplex_lifecycle_mtx);
    if (auto * sess = ctx_omni->duplex_session) {
        std::scoped_lock wait_lock(sess->pending_mtx, sess->decode_mtx, sess->done_mtx);
        sess->pending_cv.notify_all();
        sess->decode_cv.notify_all();
        sess->done_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> text_lock(ctx_omni->text_mtx);
        ctx_omni->text_done_flag = true;
    }
    ctx_omni->text_cv.notify_all();
}

bool clean_kvcache(struct omni_context * ctx_omni) {
    if (ctx_omni == nullptr) {
        return false;
    }
    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        ctx_omni->tool_call_parse_state = {};
        ctx_omni->live_duplex_spoken_text.clear();
        ctx_omni->live_duplex_is_speaking = false;
        ctx_omni->live_duplex_reset_on_next_speak = false;
    }

    if (ctx_omni->clean_kvcache) {
        std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
        if (omni_requires_snapshot_rollover(ctx_omni)) {
            print_with_timestamp("🧹 clean_kvcache: hybrid/M-RoPE model detected -> clearing memory & restoring system snapshot (n_past=%d -> %d)\n",
                                 ctx_omni->n_past, ctx_omni->system_snapshot_n_past);
            return omni_restore_system_state_snapshot(ctx_omni, /*reset_tts_and_t2w=*/ true);
        }

        print_with_timestamp("🧹 clean_kvcache: 清理 KV cache, 删除范围=[%d, %d), n_keep=%d\n",
                             ctx_omni->n_keep, ctx_omni->n_past, ctx_omni->n_keep);

        // 获取 memory 对象并清理 KV cache
        auto htp_guard = omni_make_htp_llm_guard(ctx_omni, /*enable_bubble_yield=*/false);
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
        if (!mem || !llama_memory_seq_rm(mem, 0, ctx_omni->n_keep, ctx_omni->n_past)) {
            LOG_ERR("omni: failed to trim KV to the system prefix\n");
            return false;
        }

        // 重置 n_past 到 n_keep
        int old_n_past = ctx_omni->n_past;
        omni_speculative_shift_kv(ctx_omni, ctx_omni->n_keep, -1, old_n_past, 0);
        ctx_omni->n_past = ctx_omni->n_keep;
        ctx_omni->canvas_pos = { ctx_omni->n_keep, ctx_omni->n_keep };
        print_with_timestamp("🧹 clean_kvcache: n_past 从 %d 重置到 %d\n", old_n_past, ctx_omni->n_past);

        // 🔧 [#39 滑动窗口] 重置滑窗状态
        sliding_window_reset(ctx_omni);
        // 但保留 system_preserve_length，因为 n_keep 部分仍然保留
        ctx_omni->system_preserve_length = ctx_omni->n_keep;
        if (ctx_omni->ctx_audio) {
            audition_reset_streaming_mel_state(ctx_omni->ctx_audio);
        }
        print_with_timestamp("🧹 clean_kvcache: 滑窗状态已重置, system_preserve_length=%d\n", ctx_omni->system_preserve_length);
    } else {
        print_with_timestamp("🧹 clean_kvcache: clean_kvcache=false, 跳过清理\n");
    }

    return true;
}
