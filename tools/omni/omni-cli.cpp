#include "omni-impl.h"
#include "omni.h"
#include "sidecar-paths.h"
#include "vision.h"

#include "arg.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "console.h"
#include "chat.h"

#include <iostream>
#include <chrono>
#include <thread>
#include <vector>
#include <limits.h>
#include <cinttypes>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
#include <signal.h>
#include <unistd.h>
#elif defined (_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <signal.h>
#endif

// volatile, because of signal being an interrupt
static volatile bool g_is_generating = false;
static volatile bool g_is_interrupted = false;

/**
 * Please note that this is NOT a production-ready stuff.
 * It is a playground for trying multimodal support in llama.cpp.
 * For contributors: please keep this code simple and easy to understand.
 */

static void show_usage(const char * prog_name) {
    printf(
        "MiniCPM-o Omni CLI - Multimodal inference tool\n\n"
        "Usage: %s -m <llm_model_path> [options]\n\n"
        "Required:\n"
        "  -m <path>           Path to LLM GGUF model (e.g., model.gguf or models/minicpm-o55-les-hexagon.gguf)\n"
        "                      Other model paths will be auto-detected from directory structure (o5.5 -> o4.5 fallback):\n"
        "                        {dir}/vision/MiniCPM-o-5-vision-F16.gguf\n"
        "                        {dir}/audio/MiniCPM-o-5-audio-F16.gguf\n"
        "                        {dir}/tts/MiniCPM-o-5-tts-F16.gguf\n"
        "                        {dir}/tts/projector.gguf\n\n"
        "Options:\n"
        "  --vision <path>     Override vision model path\n"
        "  --audio <path>      Override audio model path\n"
        "  --tts <path>        Override TTS model path\n"
        "  --projector <path>  Override projector model path\n"
        "  --ref-audio <path>  Reference audio for voice cloning (default: tools/omni/assets/default_ref_audio/default_ref_audio.wav)\n"
        "  -c, --ctx-size <n>  Context size (default: 4096)\n"
        "  -ngl <n>            Number of GPU layers (default: 99)\n"
        "  -t, --threads <n>   Number of CPU threads\n"
        "  -b, --batch-size <n>   Logical batch size\n"
        "  -ub, --ubatch-size <n> Physical micro-batch size\n"
        "  -dev, --device <d>  Comma-separated offload devices (e.g., HTP0, HTP0,HTP1, none)\n"
        "  --list-devices      Print available backend offload devices and exit\n"
        "  --moe-experts <dir> Path to Hexagon LES / external MoE experts directory or manifest\n"
        "  --moe-slot-bank <n> Resident MoE expert slot bank size (default: 256 when --moe-experts is set)\n"
        "  --no-tts            Disable TTS output\n"
        "  --omni              Enable omni mode (audio + vision, media_type=2)\n"
        "  --vision-backend <mode>  Vision compute backend: 'metal' (default) or 'coreml' (ANE)\n"
        "  --vision-coreml <path>   Path to CoreML model (.mlmodelc), required when backend=coreml\n"
        "  --t2w-coreml <path>  Enable token2wav CoreML backend (DiT on CoreML, encoder on GPU)\n"
        "                        Use 'auto' to auto-discover CoreML model in model dir\n"
        "  --vision-batch-encode  Enable batched encoding of same-size vision slices\n"
        "                          (off by default; helps large / high-res / high-refresh images)\n"
        "  --test <prefix> <n> Run test case with data prefix and count\n"
        "  --bench-vision <img> Benchmark serial vs batched vision encoding\n"
        "  -h, --help          Show this help message\n\n"
        "Example:\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf --no-tts\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf --omni --test tools/omni/assets/test_case/omni_test_case/omni_test_case_ 9\n",
        prog_name, prog_name, prog_name, prog_name
    );
}

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void sigint_handler(int signo) {
    if (signo == SIGINT) {
        if (g_is_generating) {
            g_is_generating = false;
        } else {
            console::cleanup();
            if (g_is_interrupted) {
                _exit(1);
            }
            g_is_interrupted = true;
        }
    }
}
#endif

// 从 LLM 模型路径推断其他模型路径
// 目录结构:
// MiniCPM-o-4_5-gguf/
// ├── MiniCPM-o-4_5-{量化}.gguf          (LLM)
// ├── audio/
// │   └── MiniCPM-o-4_5-audio-F16.gguf
// ├── tts/
// │   ├── MiniCPM-o-4_5-projector-F16.gguf
// │   └── MiniCPM-o-4_5-tts-F16.gguf
// └── vision/
//     └── MiniCPM-o-4_5-vision-F16.gguf
struct OmniModelPaths {
    std::string llm;           // LLM 模型路径
    std::string vision;        // 视觉模型路径
    std::string audio;         // 音频模型路径
    std::string tts;           // TTS 模型路径
    std::string projector;     // Projector 模型路径
    std::string vision_coreml; // CoreML 视觉模型路径 (.mlmodelc)
    std::string base_dir;      // 模型根目录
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
            if (omni_sidecars::available(full)) {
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
    paths.vision = first_existing_in_dirs(base_dirs, {
        "/vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf",
        "/vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
        "/vision/MiniCPM-o-5-vision-F16.gguf",
        "/vision/mmproj-model-f16.gguf",
        "/vision/MiniCPM-o-4_5-vision-F16.gguf",
    }, &matched_base);
    paths.audio = first_existing_in_dirs(base_dirs, {
        "/audio/MiniCPM-o-5-audio-Q8_0.gguf",
        "/audio/MiniCPM-o-5-audio-F16.gguf",
        "/audio/minicpmo-apm.gguf",
        "/audio/MiniCPM-o-4_5-audio-F16.gguf",
    }, &matched_base);
    paths.tts = first_existing_in_dirs(base_dirs, {
        "/tts/MiniCPM-o-5-tts-Q8_0.gguf",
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

static void print_model_paths(const OmniModelPaths & paths) {
    printf("=== Model Paths ===\n");
    printf("  Base dir:   %s\n", paths.base_dir.c_str());
    printf("  LLM:        %s %s\n", paths.llm.c_str(), file_exists(paths.llm) ? "[OK]" : "[NOT FOUND]");
    printf("  Vision:     %s %s\n", paths.vision.c_str(), file_exists(paths.vision) ? "[OK]" : "[NOT FOUND]");
    printf("  Audio:      %s %s\n", paths.audio.c_str(), file_exists(paths.audio) ? "[OK]" : "[NOT FOUND]");
    printf("  TTS:        %s %s\n", paths.tts.c_str(), file_exists(paths.tts) ? "[OK]" : "[NOT FOUND]");
    printf("  Projector:  %s %s\n", paths.projector.c_str(), file_exists(paths.projector) ? "[OK]" : "[NOT FOUND]");
    printf("===================\n");
}

void test_case(struct omni_context *ctx_omni, common_params& params, std::string data_path_prefix, int cnt){
    // 🔧 单工模式：先 prefill 所有输入，然后 decode 一次生成完整回复
    // 使用同步模式 prefill，避免 async 模式下的竞态条件
    ctx_omni->system_prompt_initialized = false;
    bool orig_async = ctx_omni->async;
    ctx_omni->async = false;  // 使用同步模式 prefill，确保所有数据被处理
    
    for (int il = 0; il < cnt; ++il) {
        char idx_str[16];
        snprintf(idx_str, sizeof(idx_str), "%04d", il);  // 格式化为4位数字，如 0000, 0001
        std::string aud_fname = data_path_prefix + idx_str + ".wav";

        // omni 模式：自动检测同名 .jpg 图片
        std::string img_fname;
        std::string img_candidate = data_path_prefix + idx_str + ".jpg";
        if (file_exists(img_candidate)) {
            img_fname = img_candidate;
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        // index 从 0 开始，第一次 prefill (index=0) 初始化系统 prompt
        // 后续 prefill 在同步模式下直接添加到 KV cache
        stream_prefill(ctx_omni, aud_fname, img_fname, il);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed_seconds = t1 - t0;
        double dt = elapsed_seconds.count();
        if (img_fname.empty()) {
            std::cout << "prefill " << il << " (audio) : " << dt << " s" << std::endl;
        } else {
            std::cout << "prefill " << il << " (audio+vision) : " << dt << " s" << std::endl;
        }
    }
    
    // 所有数据同步 prefill 完成后，恢复 async 模式并调用 decode
    // 注意：同步 prefill 不会启动线程，需要用 async=true 的方式调用 decode
    // stream_decode 内部会检查 async 并启动 TTS/T2W 线程
    ctx_omni->async = orig_async;
    stream_decode(ctx_omni, "./");
}

int main(int argc, char ** argv) {
    ggml_time_init();

    // 命令行参数
    std::string llm_path;
    std::string vision_path_override;
    std::string audio_path_override;
    std::string tts_path_override;
    std::string projector_path_override;
    std::string vision_backend = "metal";  // vision backend: "metal" (default) or "coreml"
    std::string vision_coreml_model_path;  // CoreML model path (required when vision_backend=coreml)
    std::string token2wav_coreml_model_path; // CoreML model path for token2wav DiT (empty = GPU only)
    std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    std::string bench_vision_image;
    int n_ctx = 4096;
    int n_gpu_layers = 99;  // GPU 层数，默认 99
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
    bool vision_batch_encode = false;  // 多 slice 批量编码优化（默认关闭）
    std::string test_audio_prefix;
    int test_count = 0;
    
    // 解析命令行参数
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            show_usage(argv[0]);
            return 0;
        }
        else if (arg == "-m" && i + 1 < argc) {
            llm_path = argv[++i];
        }
        else if (arg == "--vision" && i + 1 < argc) {
            vision_path_override = argv[++i];
        }
        else if (arg == "--audio" && i + 1 < argc) {
            audio_path_override = argv[++i];
        }
        else if (arg == "--tts" && i + 1 < argc) {
            tts_path_override = argv[++i];
        }
        else if (arg == "--projector" && i + 1 < argc) {
            projector_path_override = argv[++i];
        }
        else if (arg == "--ref-audio" && i + 1 < argc) {
            ref_audio_path = argv[++i];
        }
        else if ((arg == "-c" || arg == "--ctx-size") && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        }
        else if (arg == "-ngl" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        }
        else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            n_threads = std::atoi(argv[++i]);
        }
        else if ((arg == "-b" || arg == "--batch-size") && i + 1 < argc) {
            n_batch = std::atoi(argv[++i]);
        }
        else if ((arg == "-ub" || arg == "--ubatch-size") && i + 1 < argc) {
            n_ubatch = std::atoi(argv[++i]);
        }
        else if (arg == "--moe-experts" && i + 1 < argc) {
            moe_experts_dir = argv[++i];
        }
        else if (arg == "--moe-slot-bank" && i + 1 < argc) {
            moe_slot_bank = std::atoi(argv[++i]);
            if (moe_slot_bank <= 0) {
                fprintf(stderr, "Error: --moe-slot-bank must be positive, got %d\n", moe_slot_bank);
                return 1;
            }
            moe_slot_bank_set = true;
        }
        else if ((arg == "--device" || arg == "-dev") && i + 1 < argc) {
            device_arg = argv[++i];
        }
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
        else if (arg == "--no-tts") {
            use_tts = false;
        }
        else if (arg == "--omni") {
            media_type = 2;
        }
        else if (arg == "--vision-backend" && i + 1 < argc) {
            vision_backend = argv[++i];
            if (vision_backend != "metal" && vision_backend != "coreml") {
                fprintf(stderr, "Error: --vision-backend must be 'metal' or 'coreml', got '%s'\n", vision_backend.c_str());
                return 1;
            }
        }
        else if (arg == "--vision-coreml" && i + 1 < argc) {
            vision_coreml_model_path = argv[++i];
        }
        else if (arg == "--t2w-coreml" && i + 1 < argc) {
            token2wav_coreml_model_path = argv[++i];
        }
        else if (arg == "--vision-batch-encode") {
            vision_batch_encode = true;
        }
        else if (arg == "--test" && i + 2 < argc) {
            run_test = true;
            test_audio_prefix = argv[++i];
            test_count = std::atoi(argv[++i]);
        }
        else if (arg == "--bench-vision" && i + 1 < argc) {
            bench_vision_image = argv[++i];
        }
        else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            show_usage(argv[0]);
            return 1;
        }
    }
    
    // Register dynamic ggml backends (libggml-hexagon.so / HTP0, libggml-cpu.so, etc.) in standalone NDK/Host builds
    ggml_backend_load_all();

    // vision-only benchmark: only needs vision model, skip full init
    if (!bench_vision_image.empty()) {
        if (llm_path.empty()) {
            fprintf(stderr, "Error: -m <llm_model_path> is required (for auto-detecting vision model path)\n");
            return 1;
        }
        OmniModelPaths paths = resolve_model_paths(llm_path);
        if (!vision_path_override.empty()) paths.vision = vision_path_override;
        printf("Vision model: %s\n", paths.vision.c_str());
        printf("Benchmark image: %s\n", bench_vision_image.c_str());

        vision_context_params vparams;
        vparams.use_gpu = true;
        vparams.verbosity = GGML_LOG_LEVEL_INFO;
        vparams.coreml_model_path = nullptr;
        struct vision_ctx * ctx_v = vision_init(paths.vision.c_str(), vparams);
        if (!ctx_v) {
            fprintf(stderr, "Error: failed to init vision model\n");
            return 1;
        }
        omni_bench_vision(ctx_v, 4, bench_vision_image.c_str());
        vision_free(ctx_v);
        return 0;
    }

    // 检查必需参数
    if (llm_path.empty()) {
        fprintf(stderr, "Error: -m <llm_model_path> is required\n\n");
        show_usage(argv[0]);
        return 1;
    }
    
    // 解析模型路径
    OmniModelPaths paths = resolve_model_paths(llm_path);
    
    // 应用覆盖路径
    if (!vision_path_override.empty()) paths.vision = vision_path_override;
    if (!audio_path_override.empty()) paths.audio = audio_path_override;
    if (!tts_path_override.empty()) paths.tts = tts_path_override;
    if (!projector_path_override.empty()) paths.projector = projector_path_override;
    
    // 打印模型路径
    print_model_paths(paths);
    
    // 检查必需文件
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
    
    // 设置参数
    common_params params;
    params.model.path = paths.llm;
    params.vpm_model = paths.vision;
    params.apm_model = paths.audio;
    params.tts_model = paths.tts;
    // 只有显式选择 coreml 后端时才设置 CoreML 模型路径
    if (vision_backend == "coreml") {
        if (vision_coreml_model_path.empty()) {
            vision_coreml_model_path = paths.vision_coreml;
        }
        params.vision_coreml_model_path = vision_coreml_model_path;
    }
    params.token2wav_coreml_model_path = token2wav_coreml_model_path;
    params.vpm_batch_encode = vision_batch_encode;
    params.n_ctx = n_ctx;
    params.n_gpu_layers = n_gpu_layers;
    params.projector_model = paths.projector;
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

    printf("=== Initializing Omni Context ===\n");
    printf("  Media type: %d (%s)\n", media_type, media_type == 2 ? "omni: audio+vision" : "audio only");
    printf("  TTS enabled: %s\n", use_tts ? "yes" : "no");
    printf("  Context size: %d\n", n_ctx);
    printf("  GPU layers: %d\n", n_gpu_layers);
    if (!device_arg.empty()) {
        printf("  Offload device: %s\n", device_arg.c_str());
    }
    if (!params.moe_experts.empty()) {
        printf("  MoE experts: %s (slot_bank=%d, cache_ram_mib=%d)\n",
               params.moe_experts.c_str(), params.moe_slot_bank, params.cache_ram_mib);
    }
    printf("  Vision backend: %s\n", vision_backend.c_str());
    printf("  Vision batch encode: %s\n", vision_batch_encode ? "enabled" : "disabled");
    if (vision_backend == "coreml") {
        printf("  Vision CoreML: %s\n", vision_coreml_model_path.c_str());
    }
    printf("  TTS bin dir: %s\n", tts_bin_dir.c_str());
    printf("  Ref audio: %s\n", ref_audio_path.c_str());
    if (!params.token2wav_coreml_model_path.empty()) {
        printf("  T2W CoreML: %s\n", params.token2wav_coreml_model_path.c_str());
    }
    
    // 🔧 Token2Wav 使用 GPU（Metal），已用 ggml_add+ggml_repeat 替代不支持的 ggml_add1
    auto ctx_omni = omni_init(&params, media_type, use_tts, tts_bin_dir, -1, "gpu:0");
    if (ctx_omni == nullptr) {
        fprintf(stderr, "Error: Failed to initialize omni context\n");
        return 1;
    }
    ctx_omni->async = true;
    ctx_omni->ref_audio_path = ref_audio_path;  // 设置参考音频路径

    if (run_test) {
        printf("=== Running test case ===\n");
        printf("  Audio prefix: %s\n", test_audio_prefix.c_str());
        printf("  Count: %d\n", test_count);
        test_case(ctx_omni, params, test_audio_prefix, test_count);
    } else {
        // 默认测试用例
        test_case(ctx_omni, params, std::string("tools/omni/assets/test_case/audio_test_case/audio_test_case_"), 2);
    }

    // 等待 T2W 完成所有音频生成后再停止线程
    if(ctx_omni->async && ctx_omni->use_tts) {
        std::string done_flag = std::string(ctx_omni->base_output_dir) + "/round_000/tts_wav/generation_done.flag";
        fprintf(stderr, "Waiting for audio generation to complete...\n");
        for (int i = 0; i < 1200; ++i) {  // 最多等 120 秒
            FILE * f = fopen(done_flag.c_str(), "r");
            if (f) { fclose(f); fprintf(stderr, "Audio generation completed.\n"); break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    if(ctx_omni->async) {
        omni_stop_threads(ctx_omni);
        if(ctx_omni->llm_thread.joinable()) { ctx_omni->llm_thread.join(); printf("llm thread end\n"); }
        if(ctx_omni->use_tts && ctx_omni->tts_thread.joinable()) { ctx_omni->tts_thread.join(); printf("tts thread end\n"); }
        if(ctx_omni->use_tts && ctx_omni->t2w_thread.joinable()) { ctx_omni->t2w_thread.join(); printf("t2w thread end\n"); }
    }

    llama_perf_context_print(ctx_omni->ctx_llama);

    omni_free(ctx_omni);
    return 0;
}
