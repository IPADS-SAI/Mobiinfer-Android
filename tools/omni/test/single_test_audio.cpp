/**
 * 单工 (Singleplex) 纯音频批量测试
 *
 * 测试数据格式: <prefix>0000.wav, <prefix>0001.wav, ...
 * 只处理音频，不做图像检测。典型数据集：
 *   tools/omni/assets/test_case/audio_test_case/audio_test_case_XXXX.wav
 *
 * 流程：所有 audio chunk 同步 prefill 完成后，统一 decode 一次生成完整回复。
 *
 * 用法:
 *   llama-omni-single-test-audio -m <llm_model_path> --test <prefix> <n> [options]
 *
 * 示例:
 *   llama-omni-single-test-audio \
 *       -m /path/to/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf \
 *       --test tools/omni/assets/test_case/audio_test_case/audio_test_case_ 2
 */

#include "omni-impl.h"
#include "omni.h"

#include "arg.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <iostream>
#include <chrono>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
#include <signal.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <signal.h>
#endif

static volatile bool g_is_interrupted = false;

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__)) || defined(_WIN32)
static void sigint_handler(int signo) {
    if (signo == SIGINT) {
        if (g_is_interrupted) {
            _exit(1);
        }
        g_is_interrupted = true;
    }
}
#endif

// ==================== 模型路径解析 ====================

struct OmniModelPaths {
    std::string llm;
    std::string audio;
    std::string tts;
    std::string projector;
    std::string base_dir;
};

static std::string get_parent_dir(const std::string & path) {
    size_t last_slash = path.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        return last_slash == 0 ? "/" : path.substr(0, last_slash);
    }
    return ".";
}

static std::string get_basename(const std::string & path) {
    if (path.empty()) {
        return "";
    }
    size_t end = path.size();
    while (end > 1 && (path[end - 1] == '/' || path[end - 1] == '\\')) {
        --end;
    }
    size_t last_slash = path.find_last_of("/\\", end - 1);
    if (last_slash != std::string::npos) {
        return path.substr(last_slash + 1, end - last_slash - 1);
    }
    return path.substr(0, end);
}

static bool file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f) {
        fclose(f);
        return true;
    }
    return false;
}

static std::vector<std::string> candidate_base_dirs(const std::string & llm_path) {
    std::vector<std::string> dirs;
    std::string dir0 = get_parent_dir(llm_path);
    dirs.push_back(dir0);
    if (get_basename(dir0) == "models") {
        std::string dir1 = get_parent_dir(dir0);
        if (dir1 != dir0) {
            dirs.push_back(dir1);
            if (get_basename(dir1) == "hexagon-les") {
                std::string dir2 = get_parent_dir(dir1);
                if (dir2 != dir1) {
                    dirs.push_back(dir2);
                }
            }
        }
    } else if (get_basename(dir0) == "hexagon-les") {
        std::string dir1 = get_parent_dir(dir0);
        if (dir1 != dir0) {
            dirs.push_back(dir1);
        }
    }
    return dirs;
}

static std::string first_existing_in_dirs(
        const std::vector<std::string> & base_dirs,
        const std::vector<std::string> & rel_candidates,
        std::string * matched_base_dir = nullptr) {
    for (const auto & base : base_dirs) {
        for (const auto & rel : rel_candidates) {
            std::string full = base + rel;
            if (file_exists(full)) {
                if (matched_base_dir && matched_base_dir->empty()) {
                    *matched_base_dir = base;
                }
                return full;
            }
        }
    }
    if (base_dirs.empty() || rel_candidates.empty()) {
        return std::string();
    }
    return base_dirs.front() + rel_candidates.back();
}

static OmniModelPaths resolve_model_paths(const std::string & llm_path) {
    OmniModelPaths paths;
    paths.llm = llm_path;
    const std::vector<std::string> base_dirs = candidate_base_dirs(llm_path);
    std::string matched_base;

    // Auto-discover MiniCPM-o 5.5 first, falling back to generic and MiniCPM-o 4.5 filenames
    paths.audio = first_existing_in_dirs(base_dirs, {
        "/audio/MiniCPM-o-5-audio-F16.gguf",
        "/audio/minicpmo-apm.gguf",
        "/audio/MiniCPM-o-4_5-audio-F16.gguf",
    }, &matched_base);
    paths.tts = first_existing_in_dirs(base_dirs, {
        "/tts/MiniCPM-o-5-tts-F16.gguf",
        "/tts/MiniCPM-o-4_5-tts-F16.gguf",
    }, &matched_base);
    paths.projector = first_existing_in_dirs(base_dirs, {
        "/tts/projector.gguf",
        "/tts/MiniCPM-o-5-projector-F16.gguf",
        "/tts/MiniCPM-o-4_5-projector-F16.gguf",
    }, &matched_base);
    paths.base_dir = matched_base.empty() ? base_dirs.front() : matched_base;
    return paths;
}

static bool resolve_cli_devices(const std::string & spec, std::vector<ggml_backend_dev_t> & out_devices) {
    out_devices.clear();
    if (spec.empty()) {
        fprintf(stderr, "Error: --device requires a non-empty device name\n");
        return false;
    }
    if (spec == "none") {
        out_devices.push_back(nullptr);
        return true;
    }
    size_t start = 0;
    while (start <= spec.size()) {
        const size_t comma = spec.find(',', start);
        const std::string name = (comma == std::string::npos)
            ? spec.substr(start)
            : spec.substr(start, comma - start);
        if (name.empty()) {
            fprintf(stderr, "Error: empty device name in --device '%s'\n", spec.c_str());
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            fprintf(stderr, "Error: invalid or unavailable offload device: '%s'\n", name.c_str());
            return false;
        }
        out_devices.push_back(dev);
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    out_devices.push_back(nullptr);
    return true;
}

static void print_model_paths(const OmniModelPaths & paths) {
    printf("=== Model Paths ===\n");
    printf("  Base dir:   %s\n", paths.base_dir.c_str());
    printf("  LLM:        %s %s\n", paths.llm.c_str(),       file_exists(paths.llm)       ? "[OK]" : "[NOT FOUND]");
    printf("  Audio:      %s %s\n", paths.audio.c_str(),     file_exists(paths.audio)     ? "[OK]" : "[NOT FOUND]");
    printf("  TTS:        %s %s\n", paths.tts.c_str(),       file_exists(paths.tts)       ? "[OK]" : "[NOT FOUND]");
    printf("  Projector:  %s %s\n", paths.projector.c_str(), file_exists(paths.projector) ? "[OK]" : "[NOT FOUND]");
    printf("===================\n");
}

// ==================== 批量测试主流程 ====================

// 纯音频单工批量测试：所有 audio chunk 同步 prefill，最后统一 decode 一次
static bool run_audio_test(struct omni_context * ctx_omni,
                           const std::string & data_path_prefix,
                           int cnt, bool transcribe) {
    ctx_omni->system_prompt_initialized = false;
    bool orig_async = ctx_omni->async;
    ctx_omni->async = false;  // 同步模式 prefill，确保所有数据被处理

    // index=0 仅用于系统 prompt + ref_audio 初始化，不会处理用户音频。
    // 用户音频必须从 index>=1 开始喂，否则第一个 chunk 会被丢掉（见 omni.cpp stream_prefill）。
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        if (!stream_prefill(ctx_omni, {}, {}, 0)) {
            ctx_omni->async = orig_async;
            return false;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        std::cout << "prefill init (system prompt) : "
                  << std::chrono::duration<double>(t1 - t0).count() << " s" << std::endl;
    }

    for (int il = 0; il < cnt; ++il) {
        char idx_str[16];
        snprintf(idx_str, sizeof(idx_str), "%04d", il);
        std::string aud_fname = data_path_prefix + idx_str + ".wav";

        if (!file_exists(aud_fname)) {
            fprintf(stderr, "Error: audio chunk not found: %s\n", aud_fname.c_str());
            ctx_omni->async = orig_async;
            return false;
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        if (!stream_prefill(ctx_omni, aud_fname, {}, il + 1)) {
            ctx_omni->async = orig_async;
            return false;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        std::cout << "prefill " << il << " (audio) : "
                  << std::chrono::duration<double>(t1 - t0).count() << " s" << std::endl;
    }

    ctx_omni->async = orig_async;
    return stream_decode(ctx_omni, "./", -1, !transcribe);
}

static void show_usage(const char * prog_name) {
    printf(
        "MiniCPM-o Singleplex Audio-only Test\n\n"
        "Usage: %s -m <llm_model_path> --test <prefix> <n> [options]\n\n"
        "Required:\n"
        "  -m <path>              LLM GGUF 模型路径\n"
        "  --test <prefix> <n>    测试数据前缀和 chunk 数量 (文件: <prefix>0000.wav 等)\n\n"
        "Options:\n"
        "  --audio <path>         覆盖 audio 模型路径\n"
        "  --tts <path>           覆盖 TTS 模型路径\n"
        "  --projector <path>     覆盖 projector 模型路径\n"
        "  --ref-audio <path>     参考音频路径 (voice clone)\n"
        "  -c, --ctx-size <n>     上下文大小 (默认 4096)\n"
        "  -ngl <n>               GPU 层数 (默认 99)\n"
        "  -n, --predict <n>      Limit generated text tokens\n"
        "  -t, --threads <n>      CPU 线程数\n"
        "  -b, --batch-size <n>   逻辑 batch 大小\n"
        "  -ub, --ubatch-size <n> 物理 micro-batch 大小\n"
        "  -dev, --device <d>     卸载设备列表 (如 HTP0, HTP0,HTP1, none)\n"
        "  --list-devices         列出可用后端设备并退出\n"
        "  --moe-experts <dir>    Hexagon LES / 外部 MoE experts 目录或 manifest\n"
        "  --moe-slot-bank <n>    MoE 常驻专家槽位数 (指定 --moe-experts 时默认 256)\n"
        "  --no-tts               禁用 TTS\n"
        "  --asr                  Transcribe the audio as plain text\n"
        "  --asr-prompt <text>    Override the transcription system prompt\n"
        "  -h, --help             显示帮助\n\n"
        "Example:\n"
        "  %s -m /path/to/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf \\\n"
        "     --test tools/omni/assets/test_case/audio_test_case/audio_test_case_ 2\n",
        prog_name, prog_name
    );
}

int main(int argc, char ** argv) {
    ggml_time_init();

    std::string llm_path;
    std::string audio_path_override;
    std::string tts_path_override;
    std::string projector_path_override;
    std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    int n_ctx = 4096;
    int n_gpu_layers = 99;
    int n_predict = -1;
    int n_threads = -1;
    int n_batch = 0;
    int n_ubatch = 0;
    std::string moe_experts_dir;
    int moe_slot_bank = 0;
    bool moe_slot_bank_set = false;
    std::string device_arg;
    bool use_tts = true;
    bool transcribe = false;
    std::string asr_prompt =
        "Transcribe the user's audio verbatim in the original language. "
        "Return only the transcription, without translation or explanation.";
    std::string test_audio_prefix;
    int test_count = 0;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            show_usage(argv[0]);
            return 0;
        } else if (arg == "-m" && i + 1 < argc) {
            llm_path = argv[++i];
        } else if (arg == "--audio" && i + 1 < argc) {
            audio_path_override = argv[++i];
        } else if (arg == "--tts" && i + 1 < argc) {
            tts_path_override = argv[++i];
        } else if (arg == "--projector" && i + 1 < argc) {
            projector_path_override = argv[++i];
        } else if (arg == "--ref-audio" && i + 1 < argc) {
            ref_audio_path = argv[++i];
        } else if ((arg == "-c" || arg == "--ctx-size") && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        } else if ((arg == "-n" || arg == "--predict") && i + 1 < argc) {
            char * end = nullptr;
            const long limit = std::strtol(argv[++i], &end, 10);
            if (*end != '\0' || limit <= 0 || limit > INT32_MAX) {
                fprintf(stderr, "Error: --predict must be a positive 32-bit integer\n");
                return 1;
            }
            n_predict = static_cast<int>(limit);
        } else if (arg == "-ngl" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            n_threads = std::atoi(argv[++i]);
        } else if ((arg == "-b" || arg == "--batch-size") && i + 1 < argc) {
            n_batch = std::atoi(argv[++i]);
        } else if ((arg == "-ub" || arg == "--ubatch-size") && i + 1 < argc) {
            n_ubatch = std::atoi(argv[++i]);
        } else if (arg == "--moe-experts" && i + 1 < argc) {
            moe_experts_dir = argv[++i];
        } else if (arg == "--moe-slot-bank" && i + 1 < argc) {
            moe_slot_bank = std::atoi(argv[++i]);
            if (moe_slot_bank <= 0) {
                fprintf(stderr, "Error: --moe-slot-bank must be positive, got %d\n", moe_slot_bank);
                return 1;
            }
            moe_slot_bank_set = true;
        } else if ((arg == "--device" || arg == "-dev") && i + 1 < argc) {
            device_arg = argv[++i];
        } else if (arg == "--list-devices") {
            ggml_backend_load_all();
            printf("Available devices:\n");
            for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(di);
                if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    size_t free_mem = 0, total_mem = 0;
                    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
                    printf("  %s: %s (%zu MiB, %zu MiB free)\n",
                           ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                           total_mem / 1024 / 1024, free_mem / 1024 / 1024);
                }
            }
            return 0;
        } else if (arg == "--no-tts") {
            use_tts = false;
        } else if (arg == "--asr") {
            transcribe = true;
        } else if (arg == "--asr-prompt" && i + 1 < argc) {
            transcribe = true;
            asr_prompt = argv[++i];
            if (asr_prompt.empty()) {
                fprintf(stderr, "Error: --asr-prompt must be nonempty\n");
                return 1;
            }
        } else if (arg == "--test" && i + 2 < argc) {
            test_audio_prefix = argv[++i];
            test_count = std::atoi(argv[++i]);
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            show_usage(argv[0]);
            return 1;
        }
    }

    if (llm_path.empty()) {
        fprintf(stderr, "Error: -m <llm_model_path> is required\n\n");
        show_usage(argv[0]);
        return 1;
    }
    if (test_audio_prefix.empty() || test_count <= 0) {
        fprintf(stderr, "Error: --test <prefix> <n> is required\n\n");
        show_usage(argv[0]);
        return 1;
    }

    OmniModelPaths paths = resolve_model_paths(llm_path);
    if (!audio_path_override.empty())     paths.audio     = audio_path_override;
    if (!tts_path_override.empty())       paths.tts       = tts_path_override;
    if (!projector_path_override.empty()) paths.projector = projector_path_override;
    print_model_paths(paths);

    if (!file_exists(paths.llm)) {
        fprintf(stderr, "Error: LLM model not found: %s\n", paths.llm.c_str());
        return 1;
    }
    if (!file_exists(paths.audio)) {
        fprintf(stderr, "Error: Audio model not found: %s\n", paths.audio.c_str());
        return 1;
    }
    if (use_tts && !file_exists(paths.tts)) {
        fprintf(stderr, "Warning: TTS model not found: %s, disabling TTS\n", paths.tts.c_str());
        use_tts = false;
    }

    // Register dynamic ggml backends (libggml-hexagon.so / HTP0, libggml-cpu.so, etc.) in standalone NDK/Host builds
    ggml_backend_load_all();

    common_params params;
    params.model.path      = paths.llm;
    params.apm_model       = paths.audio;
    params.tts_model       = paths.tts;
    params.projector_model = paths.projector;
    params.n_ctx           = n_ctx;
    params.n_predict       = n_predict;
    params.n_gpu_layers    = n_gpu_layers;
    if (n_threads > 0) {
        params.cpuparams.n_threads       = n_threads;
        params.cpuparams_batch.n_threads = n_threads;
    }
    if (n_batch > 0) {
        params.n_batch = n_batch;
    }
    if (n_ubatch > 0) {
        params.n_ubatch = n_ubatch;
    }
    if (!device_arg.empty()) {
        if (!resolve_cli_devices(device_arg, params.devices)) {
            return 1;
        }
    }
    if (!moe_experts_dir.empty()) {
        params.moe_experts   = moe_experts_dir;
        params.moe_slot_bank = moe_slot_bank_set ? moe_slot_bank : 256;
        params.cache_ram_mib = 0;
    } else if (moe_slot_bank_set) {
        params.moe_slot_bank = moe_slot_bank;
    }

    std::string tts_bin_dir = !projector_path_override.empty()
        ? get_parent_dir(paths.projector)
        : get_parent_dir(paths.tts);

    common_init();

    printf("=== Initializing Omni Context (audio only) ===\n");
    printf("  TTS enabled:  %s\n", use_tts ? "yes" : "no");
    printf("  Context size: %d\n", n_ctx);
    printf("  GPU layers:   %d\n", n_gpu_layers);
    if (!device_arg.empty()) {
        printf("  Offload dev:  %s\n", device_arg.c_str());
    }
    if (!params.moe_experts.empty()) {
        printf("  MoE experts:  %s (slot_bank=%d, cache_ram_mib=%d)\n",
               params.moe_experts.c_str(), params.moe_slot_bank, params.cache_ram_mib);
    }
    printf("  TTS bin dir:  %s\n", tts_bin_dir.c_str());
    printf("  Ref audio:    %s\n", ref_audio_path.c_str());

    // media_type=1 表示纯音频输入（与双工共享的多模态通道里只开 audio）
    auto ctx_omni = omni_init(&params, /*media_type=*/1, use_tts, tts_bin_dir, -1, "gpu:0");
    if (ctx_omni == nullptr) {
        fprintf(stderr, "Error: Failed to initialize omni context\n");
        return 1;
    }
    ctx_omni->async = true;
    ctx_omni->ref_audio_path = ref_audio_path;
    if (transcribe) {
        ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\n" + asr_prompt;
        ctx_omni->audio_assistant_prompt = "<|im_end|>\n<|im_start|>user\n";
    }

    printf("=== Running audio-only singleplex test ===\n");
    printf("  Audio prefix: %s\n", test_audio_prefix.c_str());
    printf("  Count:        %d\n", test_count);
    const bool decoded = run_audio_test(ctx_omni, test_audio_prefix, test_count, transcribe);
    if (decoded && transcribe) {
        std::string transcription;
        {
            std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
            for (const auto & fragment : ctx_omni->text_queue) {
                if (fragment != "__END_OF_TURN__") {
                    transcription += fragment;
                }
            }
        }
        printf("Transcription: %s\n", transcription.c_str());
    }

    bool audio_finished = true;
    if (decoded && !transcribe && ctx_omni->async && ctx_omni->use_tts) {
        audio_finished = false;
        std::string done_flag = std::string(ctx_omni->base_output_dir) + "/round_000/tts_wav/generation_done.flag";
        fprintf(stderr, "Waiting for audio generation to complete...\n");
        for (int i = 0; i < 1200; ++i) {  // 最多等 120 秒
            FILE * f = fopen(done_flag.c_str(), "r");
            if (f) {
                fclose(f);
                audio_finished = true;
                fprintf(stderr, "Audio generation completed.\n");
                break;
            }
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
            usleep(100000);  // 100ms
#elif defined(_WIN32)
            Sleep(100);
#endif
        }
        if (!audio_finished) {
            fprintf(stderr, "Error: timed out waiting for audio generation\n");
        }
    }

    if (ctx_omni->async) {
        omni_stop_threads(ctx_omni);
        if (ctx_omni->llm_thread.joinable()) { ctx_omni->llm_thread.join(); printf("llm thread end\n"); }
        if (ctx_omni->use_tts && ctx_omni->tts_thread.joinable()) { ctx_omni->tts_thread.join(); printf("tts thread end\n"); }
        if (ctx_omni->use_tts && ctx_omni->t2w_thread.joinable()) { ctx_omni->t2w_thread.join(); printf("t2w thread end\n"); }
    }

    llama_perf_context_print(ctx_omni->ctx_llama);
    omni_free(ctx_omni);
    return decoded && audio_finished ? 0 : 1;
}
