/**
 * 双工 (Duplex) Omni 模式测试
 *
 * 这份测试脚本的职责仅有：
 *   1. 解析命令行 / 模型路径，调 omni_init
 *   2. 调用 omni_duplex_session_begin / push_frame / wait_next_frame / session_end
 *   3. 打印每帧结果与汇总统计
 *
 * 所有线程调度（VPM/APM 编码、LLM prefill/decode 流水线、TTS/T2W 落盘）
 * 都封装在 omni 内部。同一组 API 可被 server / cli 复用。
 */

#include "omni-impl.h"
#include "omni.h"

#include "arg.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <thread>

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
#include <signal.h>
#include <unistd.h>
#include <sys/stat.h>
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

// ==================== 模型路径解析（复用 cli 逻辑） ====================

struct TestModelPaths {
    std::string llm;
    std::string vision;
    std::string audio;
    std::string tts;
    std::string projector;
    std::string vision_coreml;  // CoreML/ANE mlmodelc 路径，可选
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

static TestModelPaths resolve_model_paths(const std::string & llm_path) {
    TestModelPaths paths;
    paths.llm = llm_path;
    const std::vector<std::string> base_dirs = candidate_base_dirs(llm_path);
    std::string matched_base;

    // Auto-discover MiniCPM-o 5.5 first, falling back to generic and MiniCPM-o 4.5 filenames
    paths.vision = first_existing_in_dirs(base_dirs, {
        "/vision/MiniCPM-o-5-vision-F16.gguf",
        "/vision/mmproj-model-f16.gguf",
        "/vision/MiniCPM-o-4_5-vision-F16.gguf",
    }, &matched_base);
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
    paths.vision_coreml = paths.base_dir + "/vision/coreml_minicpmo45_vit_all_f16.mlmodelc";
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

// ==================== 双工测试核心 ====================

static bool duplex_test_case(struct omni_context * ctx_omni,
                             const std::string & data_path_prefix,
                             int cnt,
                             int stream_interval_ms) {
    printf("\n=== Duplex test: %d chunks, interval=%dms ===\n", cnt, stream_interval_ms);

    // 准备 N 个 chunk 的 (audio, image) 文件路径
    std::vector<OmniDuplexFrame> frames(cnt);
    for (int il = 0; il < cnt; ++il) {
        char idx[16]; snprintf(idx, sizeof(idx), "%04d", il);
        frames[il].aud_fname = data_path_prefix + idx + ".wav";
        std::string img = data_path_prefix + idx + ".jpg";
        if (file_exists(img)) frames[il].img_fname = img;
        frames[il].user_seq = il + 1;
        if (!file_exists(frames[il].aud_fname)) {
            fprintf(stderr, "[错误] 音频不存在: %s\n", frames[il].aud_fname.c_str());
            return false;
        }
    }

    if (!omni_duplex_session_begin(ctx_omni, /*voice_audio=*/"", /*debug_dir=*/"./")) {
        fprintf(stderr, "[错误] omni_duplex_session_begin failed\n");
        return false;
    }

    auto total_t0 = std::chrono::high_resolution_clock::now();

    // push 节奏 = stream_interval_ms。push 本身非阻塞（除非内部队列满），
    // 因此即便 LLM 处理慢于 push 间隔，pipeline 仍能把后续帧排队等候。
    std::thread producer([&]() {
        auto t_start = std::chrono::high_resolution_clock::now();
        for (int il = 0; il < cnt && !g_is_interrupted; ++il) {
            if (stream_interval_ms > 0) {
                std::this_thread::sleep_until(
                    t_start + std::chrono::milliseconds((int64_t)il * stream_interval_ms));
            }
            if (omni_duplex_push_frame(ctx_omni, frames[il]) < 0) {
                fprintf(stderr, "[push] frame %d 提交失败\n", il + 1);
                break;
            }
        }
    });

    int speak = 0, listen = 0, completed = 0;
    double sum_decode = 0, sum_e2e = 0, sum_encode = 0, sum_prefill = 0;
    double speak_sum_decode = 0, speak_sum_e2e = 0, speak_sum_encode = 0, speak_sum_prefill = 0;

    for (int il = 0; il < cnt && !g_is_interrupted; ++il) {
        OmniDuplexFrameResult r;
        if (!omni_duplex_wait_next_frame(ctx_omni, &r, /*timeout_ms=*/30000) || !r.ok) {
            fprintf(stderr, "[错误] frame %d 处理失败/超时\n", il + 1);
            break;
        }
        (r.is_speak ? speak : listen)++;
        sum_decode  += r.ms_decode;
        sum_e2e     += r.ms_total;
        sum_encode  += r.ms_encode;
        sum_prefill += r.ms_prefill;
        if (r.is_speak) {
            speak_sum_decode  += r.ms_decode;
            speak_sum_e2e     += r.ms_total;
            speak_sum_encode  += r.ms_encode;
            speak_sum_prefill += r.ms_prefill;
        }
        completed++;

        // Per-chunk timing breakdown
        printf("--- Chunk %lld/%d --- frame_id=%lld | n_past=%d | %s\n",
               (long long)r.user_seq, cnt, (long long)r.frame_id, r.n_past_after,
               r.is_speak ? ("<|speak|> \"" + (r.text.size() > 60 ? r.text.substr(0,60)+"..." : r.text) + "\"").c_str()
                          : "<|listen|>");
        printf("    [timing] encode=%.1fms | prefill=%.1fms | decode=%.1fms | e2e=%.1fms\n",
               r.ms_encode, r.ms_prefill, r.ms_decode, r.ms_total);
    }

    if (producer.joinable()) producer.join();
    omni_duplex_session_end(ctx_omni);

    double total_s = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - total_t0).count();
    printf("\n=== Overall Summary: %d/%d chunks, %.3fs ===\n", completed, cnt, total_s);
    printf("    All chunks (n=%d): avg encode %.1fms | prefill %.1fms | decode %.1fms | e2e %.1fms\n",
           completed,
           completed ? sum_encode  / completed : 0,
           completed ? sum_prefill / completed : 0,
           completed ? sum_decode  / completed : 0,
           completed ? sum_e2e     / completed : 0);
    printf("    Speak chunks (n=%d): avg encode %.1fms | prefill %.1fms | decode %.1fms | e2e %.1fms\n",
           speak,
           speak ? speak_sum_encode  / speak : 0,
           speak ? speak_sum_prefill / speak : 0,
           speak ? speak_sum_decode  / speak : 0,
           speak ? speak_sum_e2e     / speak : 0);
    printf("    Listen chunks (n=%d)\n", listen);
    printf("    speak %d | listen %d\n", speak, listen);
    return completed == cnt;
}

// ==================== 帮助信息 ====================

static void show_usage(const char * prog_name) {
    printf(
        "MiniCPM-o Duplex Mode Test\n\n"
        "Usage: %s -m <llm_model_path> [options]\n\n"
        "Required:\n"
        "  -m <path>           LLM 模型路径\n\n"
        "Options:\n"
        "  --vision <path>     覆盖 vision 模型路径\n"
        "  --audio <path>      覆盖 audio 模型路径\n"
        "  --tts <path>        覆盖 TTS 模型路径\n"
        "  --projector <path>  覆盖 projector 模型路径\n"
        "  --ref-audio <path>  参考音频路径 (默认: tools/omni/assets/default_ref_audio/default_ref_audio.wav)\n"
        "  -c, --ctx-size <n>  上下文大小 (默认: 4096)\n"
        "  -ngl <n>            GPU 层数 (默认: 99)\n"
        "  -t, --threads <n>   CPU 线程数\n"
        "  -b, --batch-size <n>   逻辑 batch 大小\n"
        "  -ub, --ubatch-size <n> 物理 micro-batch 大小\n"
        "  -dev, --device <d>  卸载设备列表 (如 HTP0, HTP0,HTP1, none)\n"
        "  --list-devices      列出可用后端设备并退出\n"
        "  --moe-experts <dir> Hexagon LES / 外部 MoE experts 目录或 manifest\n"
        "  --moe-slot-bank <n> MoE 常驻专家槽位数 (指定 --moe-experts 时默认 256)\n"
        "  --no-tts            禁用 TTS\n"
        "  --omni              启用 omni 模式 (audio+vision, media_type=2)\n"
        "  --vision-backend <m>  Vision compute backend: 'metal'(默认) 或 'coreml'(ANE)\n"
        "  --vision-coreml <p>   CoreML/ANE 模型路径 (.mlmodelc)；--vision-backend=coreml 时\n"
        "                        若未指定则默认 <llm 同级目录>/vision/coreml_minicpmo45_vit_all_f16.mlmodelc\n"
        "  --test <prefix> <n> 指定测试数据前缀和 chunk 数量\n"
        "  --stream-interval <ms>  push frame 的最小间隔 (默认 0=背靠背压测；\n"
        "                          设为 1000 模拟真实 MiniCPM-o 流式输入)\n"
        "  -o <dir>            输出目录 (默认: ./tools/omni/output)\n"
        "  -h, --help          显示帮助\n\n"
        "Example:\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf \\\n"
        "     --omni --test tools/omni/assets/test_case/omni_test_case/omni_test_case_ 9\n",
        prog_name, prog_name
    );
}

// ==================== Main ====================

int main(int argc, char ** argv) {
    ggml_time_init();

    std::string llm_path;
    std::string vision_path_override;
    std::string audio_path_override;
    std::string tts_path_override;
    std::string projector_path_override;
    std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    std::string output_dir = "./tools/omni/output";
    std::string vision_backend = "metal";  // 'metal' or 'coreml'
    std::string vision_coreml_model_path;  // 可选；若为空且 backend=coreml 则用默认推断路径
    int n_ctx = 4096;
    int n_gpu_layers = 99;
    int n_threads = -1;
    int n_batch = 0;
    int n_ubatch = 0;
    std::string moe_experts_dir;
    int moe_slot_bank = 0;
    bool moe_slot_bank_set = false;
    std::string device_arg;
    int media_type = 1;     // 1=audio only, 2=omni (audio+vision)
    bool use_tts = true;
    bool run_test = false;
    int  stream_interval_ms = 0;  // 0 = 背靠背（压测）；真实流式建议 1000
    std::string test_prefix;
    int test_count = 0;
    std::string token2wav_device = "gpu";
    if (const char * v = std::getenv("OMNI_T2W_DEVICE")) {
        if (*v) token2wav_device = v;
    }

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            show_usage(argv[0]);
            return 0;
        }
        else if (arg == "-m" && i + 1 < argc) { llm_path = argv[++i]; }
        else if (arg == "--vision" && i + 1 < argc) { vision_path_override = argv[++i]; }
        else if (arg == "--audio" && i + 1 < argc) { audio_path_override = argv[++i]; }
        else if (arg == "--tts" && i + 1 < argc) { tts_path_override = argv[++i]; }
        else if (arg == "--projector" && i + 1 < argc) { projector_path_override = argv[++i]; }
        else if (arg == "--ref-audio" && i + 1 < argc) { ref_audio_path = argv[++i]; }
        else if ((arg == "-c" || arg == "--ctx-size") && i + 1 < argc) { n_ctx = std::atoi(argv[++i]); }
        else if (arg == "-ngl" && i + 1 < argc) { n_gpu_layers = std::atoi(argv[++i]); }
        else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) { n_threads = std::atoi(argv[++i]); }
        else if ((arg == "-b" || arg == "--batch-size") && i + 1 < argc) { n_batch = std::atoi(argv[++i]); }
        else if ((arg == "-ub" || arg == "--ubatch-size") && i + 1 < argc) { n_ubatch = std::atoi(argv[++i]); }
        else if (arg == "--moe-experts" && i + 1 < argc) { moe_experts_dir = argv[++i]; }
        else if (arg == "--moe-slot-bank" && i + 1 < argc) {
            moe_slot_bank = std::atoi(argv[++i]);
            if (moe_slot_bank <= 0) {
                fprintf(stderr, "Error: --moe-slot-bank must be positive, got %d\n", moe_slot_bank);
                return 1;
            }
            moe_slot_bank_set = true;
        }
        else if ((arg == "--device" || arg == "-dev") && i + 1 < argc) { device_arg = argv[++i]; }
        else if (arg == "--list-devices") {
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
        }
        else if (arg == "--no-tts") { use_tts = false; }
        else if (arg == "--omni") { media_type = 2; }
        else if (arg == "--vision-backend" && i + 1 < argc) {
            vision_backend = argv[++i];
            if (vision_backend != "metal" && vision_backend != "coreml") {
                fprintf(stderr, "Error: --vision-backend must be 'metal' or 'coreml', got '%s'\n", vision_backend.c_str());
                return 1;
            }
        }
        else if (arg == "--vision-coreml" && i + 1 < argc) {
            vision_coreml_model_path = argv[++i];
            // 显式指定路径时自动开 coreml 后端
            vision_backend = "coreml";
        }
        else if (arg == "-o" && i + 1 < argc) { output_dir = argv[++i]; }
        else if (arg == "--test" && i + 2 < argc) {
            run_test = true;
            test_prefix = argv[++i];
            test_count = std::atoi(argv[++i]);
        }
        else if (arg == "--stream-interval" && i + 1 < argc) {
            stream_interval_ms = std::atoi(argv[++i]);
        }
        else {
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

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__)) || defined(_WIN32)
    struct sigaction sigint_action;
    sigint_action.sa_handler = sigint_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
#endif

    // 解析模型路径
    TestModelPaths paths = resolve_model_paths(llm_path);
    if (!vision_path_override.empty()) paths.vision = vision_path_override;
    if (!audio_path_override.empty()) paths.audio = audio_path_override;
    if (!tts_path_override.empty()) paths.tts = tts_path_override;
    if (!projector_path_override.empty()) paths.projector = projector_path_override;
    // CoreML 路径：用户显式指定 > resolve_model_paths 默认推断
    if (!vision_coreml_model_path.empty()) paths.vision_coreml = vision_coreml_model_path;

    printf("=== Duplex Test ===\n");
    printf("  LLM:    %s\n", paths.llm.c_str());
    printf("  Vision: %s (backend=%s)\n", paths.vision.c_str(), vision_backend.c_str());
    printf("  Audio:  %s\n", paths.audio.c_str());
    printf("  TTS:    %s (use_tts=%d)\n", paths.tts.c_str(), use_tts ? 1 : 0);
    if (vision_backend == "coreml") {
        struct stat st;
        bool ok = (stat(paths.vision_coreml.c_str(), &st) == 0);
        printf("  CoreML: %s %s\n", paths.vision_coreml.c_str(), ok ? "[OK]" : "[NOT FOUND]");
    }

    if (!file_exists(paths.llm))   { fprintf(stderr, "Error: LLM not found\n");   return 1; }
    if (!file_exists(paths.audio)) { fprintf(stderr, "Error: Audio not found\n"); return 1; }
    if (use_tts && !file_exists(paths.tts)) {
        fprintf(stderr, "Warning: TTS not found, disabling TTS\n");
        use_tts = false;
    }

    // Register dynamic ggml backends (libggml-hexagon.so / HTP0, libggml-cpu.so, etc.) in standalone NDK/Host builds
    ggml_backend_load_all();

    // 设置参数
    common_params params;
    params.model.path = paths.llm;
    params.vpm_model = paths.vision;
    params.apm_model = paths.audio;
    params.tts_model = paths.tts;
    params.projector_model = paths.projector;
    params.n_ctx = n_ctx;
    params.n_gpu_layers = n_gpu_layers;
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
        printf("  Device: %s\n", device_arg.c_str());
    }
    if (!moe_experts_dir.empty()) {
        params.moe_experts   = moe_experts_dir;
        params.moe_slot_bank = moe_slot_bank_set ? moe_slot_bank : 256;
        params.cache_ram_mib = 0;
        printf("  MoE:    %s (slot_bank=%d, cache_ram_mib=%d)\n",
               params.moe_experts.c_str(), params.moe_slot_bank, params.cache_ram_mib);
    } else if (moe_slot_bank_set) {
        params.moe_slot_bank = moe_slot_bank;
    }
    if (vision_backend == "coreml") {
        params.vision_coreml_model_path = paths.vision_coreml;
    }

    // 🔧 [bit-exact A/B] 固定 LLM / TTS 采样种子，配合 token2wav 中已有的 mt19937(42)
    // 让两次独立进程产生完全相同的输出（A/B 对比可用 md5 验证）
    {
        const char * seed_env = std::getenv("OMNI_SAMPLER_SEED");
        uint32_t     seed     = seed_env ? (uint32_t) std::strtoul(seed_env, nullptr, 10) : 42u;
        params.sampling.seed  = seed;
        printf("  Sampler seed: %u (env OMNI_SAMPLER_SEED to override)\n", seed);
    }

    std::string tts_bin_dir = !projector_path_override.empty()
        ? get_parent_dir(paths.projector)
        : get_parent_dir(paths.tts);

    common_init();

    auto ctx_omni = omni_init(&params, media_type, use_tts, tts_bin_dir,
                              /*tts_gpu_layers=*/-1, /*token2wav_device=*/token2wav_device,
                              /*duplex_mode=*/true,
                              /*existing_model=*/nullptr, /*existing_ctx=*/nullptr,
                              /*base_output_dir=*/output_dir);
    if (ctx_omni == nullptr) {
        fprintf(stderr, "Error: Failed to initialize omni context\n");
        return 1;
    }
    ctx_omni->async = true;
    ctx_omni->ref_audio_path = ref_audio_path;

    const std::string default_prefix = "tools/omni/assets/test_case/audio_test_case/audio_test_case_";
    const bool input_finished = duplex_test_case(ctx_omni,
                     run_test ? test_prefix : default_prefix,
                     run_test ? test_count  : 2,
                     stream_interval_ms);

    const bool audio_finished = input_finished && (ctx_omni->use_python_token2wav
        ? omni_duplex_drain_tts_audio(ctx_omni)
        : omni_duplex_finish_tts_audio(ctx_omni));
    if (input_finished && !audio_finished) {
        fprintf(stderr, "Error: duplex audio did not finish\n");
    }
    llama_perf_context_print(ctx_omni->ctx_llama);
    omni_free(ctx_omni);

    printf("\n=== Duplex test finished ===\n");
    return audio_finished ? 0 : 1;
}
