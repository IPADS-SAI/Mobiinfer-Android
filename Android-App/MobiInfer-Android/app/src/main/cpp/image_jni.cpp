// JNI bridge for text-to-image generation via the sdcpp-hexagon fork of
// stable-diffusion.cpp (MOSS-Image on Qualcomm Hexagon / HTP).
//
// This lives in its own shared library (libimagegen.so) and is deliberately
// independent of the llama.cpp-omni chain: sdcpp-hexagon vendors its own
// (patched) ggml with the ggml-hexagon backend which would collide with the
// llama ggml at link time. Kotlin loads "imagegen" separately from "mobiinfer".
//
// Exposes a minimal API to Kotlin (class com.mobiinfer.demo.ImageEngine):
//   - nativeInit(diffusion, llm, llmVision, vae, tokenizer, t5xxl, taesd,
//     nThreads, backend, hexagonArch, flashAttn) -> bool
//   - nativeGenerate(prompt, negative, w, h, steps, cfg, seed, outPng) -> seed
//     (the seed actually used, or -1 on failure)
//   - nativeGenerateEx(...): adds guidance, sampler, img2img, inpaint mask and
//     reference images -> seed (or -1 on failure)
//   - nativeLastError() -> String
//   - nativeModelVersion() -> String
//   - nativeFree()

#include <jni.h>
#include <android/log.h>

#include <cstdarg>
#include <ctime>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "android_env_guard.h"
#include "imagegen.h"

#define TAG "image_jni"

// Persistent trail: the DSP driver floods logcat while sd runs, so the
// interesting lines are appended to filesDir/pipeline.log (see
// com.mobiinfer.demo.CriticalLog) and are readable after a process death.
static void crit(const char *fmt, ...) {
    char msg[1024] = {0};
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", msg);
    const char *path = "/data/user/0/com.mobiinfer.demo/files/pipeline.log";
    FILE *f = fopen(path, "a");
    if (f) {
        // Timestamp in ms since boot: the phase boundaries (weights / encode /
        // denoise / decode) are only visible as these lines, so without a clock
        // the log can say what happened but not how long it took.
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        fprintf(f, "[image_jni] %lld %s\n",
                static_cast<long long>(ts.tv_sec) * 1000LL + ts.tv_nsec / 1000000LL, msg);
        fclose(f);
    }
}
#define LOG_I(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOG_E(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static imagegen_ctx * g_ctx = nullptr;
static std::string    g_last_error;

// Progress/preview bridge. The callbacks fire on the thread that runs
// imagegen_generate(); they take the listener under a lock, call into it and
// never keep a JNI reference across calls.
static JavaVM *   g_vm                = nullptr;
static jobject    g_progress_listener = nullptr;  // global ref
static std::mutex g_listener_mutex;

static JNIEnv * attach_env() {
    if (g_vm == nullptr) {
        return nullptr;
    }
    JNIEnv * env = nullptr;
    if (g_vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_OK) {
        return env;
    }
    return g_vm->AttachCurrentThread(&env, nullptr) == JNI_OK ? env : nullptr;
}

// Forwards one diagnostic line from the wrapper into pipeline.log.
static void trace_trampoline(const char * line, void *) {
    crit("%s", line);
}

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM * vm, void *) {
    g_vm = vm;
    imagegen_set_trace_callback(trace_trampoline, nullptr);
    return JNI_VERSION_1_6;
}

static void deliver_preview(int pass, int step, int width, int height, const unsigned char * rgb) {
    std::lock_guard<std::mutex> lock(g_listener_mutex);
    if (g_progress_listener == nullptr) {
        return;
    }
    JNIEnv * env = attach_env();
    if (env == nullptr) {
        return;
    }
    const jsize n      = static_cast<jsize>(width) * height * 3;
    jbyteArray pixels  = env->NewByteArray(n);
    if (pixels != nullptr) {
        env->SetByteArrayRegion(pixels, 0, n, reinterpret_cast<const jbyte *>(rgb));
        jclass cls    = env->GetObjectClass(g_progress_listener);
        // onPreview(samplePass: Int, step: Int, width: Int, height: Int, rgb: ByteArray)
        jmethodID mid = env->GetMethodID(cls, "onPreview", "(IIII[B)V");
        if (mid != nullptr) {
            env->CallVoidMethod(g_progress_listener, mid, pass, step, width, height, pixels);
        }
        env->DeleteLocalRef(pixels);
        env->DeleteLocalRef(cls);
    }
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}

static bool deliver_step(int pass, int stage, int step, int steps, double elapsed_ms) {
    std::lock_guard<std::mutex> lock(g_listener_mutex);
    if (g_progress_listener == nullptr) {
        return true;
    }
    JNIEnv * env = attach_env();
    if (env == nullptr) {
        return true;
    }
    bool keep_going = true;
    jclass cls      = env->GetObjectClass(g_progress_listener);
    // onStep(samplePass: Int, stage: Int, step: Int, steps: Int, elapsedMs: Double): Boolean
    jmethodID mid = env->GetMethodID(cls, "onStep", "(IIIID)Z");
    if (mid != nullptr) {
        keep_going = env->CallBooleanMethod(g_progress_listener, mid, pass, stage, step, steps, elapsed_ms) == JNI_TRUE;
    }
    env->DeleteLocalRef(cls);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        keep_going = true;
    }
    return keep_going;
}

static void preview_trampoline(int pass, int step, int width, int height,
                               const unsigned char * rgb, void *) {
    deliver_preview(pass, step, width, height, rgb);
}

static bool step_trampoline(int pass, int stage, int step, int steps, double elapsed_ms, void *) {
    return deliver_step(pass, stage, step, steps, elapsed_ms);
}

static std::string jstringToStdString(JNIEnv * env, jstring jStr) {
    if (!jStr) return {};
    const char * chars = env->GetStringUTFChars(jStr, nullptr);
    std::string result(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(jStr, chars);
    return result;
}

// MemAvailable in bytes, 0 when it cannot be read.
static long long memAvailableBytes() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    long long kb = 0;
    while (fgets(line, sizeof(line), f) != nullptr) {
        if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb > 0 ? kb * 1024LL : 0;
}

extern "C" {

// setenv for the Hexagon runtime (must run before the HTP backend reads env).
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeSetenv(
        JNIEnv * env, jclass /*clazz*/, jstring key, jstring value) {
    const std::string k = jstringToStdString(env, key);
    const std::string v = jstringToStdString(env, value);
    if (!k.empty()) {
        setenv(k.c_str(), v.c_str(), 1);
        LOG_I("setenv %s=%s", k.c_str(), v.c_str());
    }
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeInit(
        JNIEnv * env, jobject /*thiz*/,
        jstring diffusionModelPath, jstring llmPath, jstring llmVisionPath, jstring vaePath,
        jstring tokenizerPath, jstring t5xxlPath, jstring taesdPath, jint nThreads, jstring backend,
        jstring hexagonArch, jint flashAttn) {
    if (g_ctx != nullptr) {
        imagegen_free(g_ctx);
        g_ctx = nullptr;
    }

    const std::string model = jstringToStdString(env, diffusionModelPath);
    const std::string llm   = jstringToStdString(env, llmPath);
    const std::string vision = jstringToStdString(env, llmVisionPath);
    const std::string vae   = jstringToStdString(env, vaePath);
    const std::string tok   = jstringToStdString(env, tokenizerPath);
    const std::string t5    = jstringToStdString(env, t5xxlPath);
    const std::string tae   = jstringToStdString(env, taesdPath);
    const std::string be    = jstringToStdString(env, backend);
    const std::string arch  = jstringToStdString(env, hexagonArch);

    if (model.empty()) {
        g_last_error = "diffusion model path is empty";
        LOG_E("%s", g_last_error.c_str());
        return JNI_FALSE;
    }

    imagegen_params params{};
    params.diffusion_model_path = model.c_str();
    params.llm_path             = llm.empty() ? nullptr : llm.c_str();
    params.llm_vision_path      = vision.empty() ? nullptr : vision.c_str();
    params.vae_path             = vae.empty() ? nullptr : vae.c_str();
    params.taesd_path           = tae.empty() ? nullptr : tae.c_str();
    params.tokenizer            = tok.empty() ? nullptr : tok.c_str();
    params.t5xxl_path           = t5.empty() ? nullptr : t5.c_str();
    params.n_threads            = nThreads;
    params.backend              = be.empty() ? nullptr : be.c_str();
    params.hexagon_arch         = arch.empty() ? nullptr : arch.c_str();
    params.flash_attn           = flashAttn;
    params.enable_mmap          = true;
    // The encoder is released once the prompt is encoded and reloaded for the
    // next prompt: on this device the diffusion model cannot fit beside it on
    // the DSP.
    params.release_te_after_encode = true;
    // Weight loading reports through the same listener the draw uses, so the
    // progress bar starts at 0 instead of appearing at "loading done".
    params.on_load_step         = step_trampoline;
    params.on_load_step_user_data = nullptr;

    LOG_I("imagegen init: dit=%s te=%s vision=%s t5=%s vae=%s tae=%s tok=%s threads=%d backend=%s arch=%s flash=%d",
          model.c_str(), llm.c_str(), vision.c_str(), t5.c_str(), vae.c_str(), tae.c_str(), tok.c_str(), nThreads,
          be.c_str(), arch.empty() ? "auto" : arch.c_str(), flashAttn);

    try {
        g_ctx = imagegen_init(&params);
    } catch (const std::exception & e) {
        g_last_error = e.what();
        LOG_E("imagegen initialization failed: %s", g_last_error.c_str());
        return JNI_FALSE;
    } catch (...) {
        g_last_error = "unknown imagegen initialization error";
        LOG_E("%s", g_last_error.c_str());
        return JNI_FALSE;
    }
    if (g_ctx == nullptr) {
        g_last_error = "new_sd_ctx failed";
        LOG_E("imagegen_init returned null");
        return JNI_FALSE;
    }

    LOG_I("imagegen model version: %s", imagegen_model_version(g_ctx));
    return JNI_TRUE;
}

static bool copyByteArray(JNIEnv * env, jbyteArray arr, std::vector<uint8_t> & out) {
    if (arr == nullptr) return false;
    const jsize n = env->GetArrayLength(arr);
    out.resize(static_cast<size_t>(n));
    if (n > 0) {
        env->GetByteArrayRegion(arr, 0, n, reinterpret_cast<jbyte *>(out.data()));
    }
    return true;
}

struct JniLoras {
    std::vector<std::string> paths;
    std::vector<imagegen_lora> entries;
};

static bool readLoras(JNIEnv * env, jobjectArray pathArray, jfloatArray weightArray,
                      JniLoras & out, std::string & error) {
    out.paths.clear();
    out.entries.clear();
    if (pathArray == nullptr) return true;
    const jsize count = env->GetArrayLength(pathArray);
    if (count <= 0) return true;
    if (weightArray == nullptr || env->GetArrayLength(weightArray) < count) {
        error = "LoRA weights missing";
        return false;
    }
    std::vector<jfloat> weights(static_cast<size_t>(count), 0.0f);
    env->GetFloatArrayRegion(weightArray, 0, count, weights.data());
    out.paths.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; i++) {
        auto str = reinterpret_cast<jstring>(env->GetObjectArrayElement(pathArray, i));
        std::string path = jstringToStdString(env, str);
        if (str != nullptr) env->DeleteLocalRef(str);
        if (path.empty()) {
            error = "LoRA path is empty";
            return false;
        }
        out.paths.push_back(std::move(path));
    }
    out.entries.resize(static_cast<size_t>(count));
    for (jsize i = 0; i < count; i++) {
        imagegen_lora & lora = out.entries[static_cast<size_t>(i)];
        lora.path = out.paths[static_cast<size_t>(i)].c_str();
        lora.weight = weights[static_cast<size_t>(i)];
        lora.is_high_noise = false;
    }
    return true;
}

static int64_t run_generate(
        JNIEnv * env,
        jstring prompt, jstring negative,
        jint width, jint height, jint steps, jfloat cfg,
        jlong seed, jfloat guidance,
        jstring sampleMethod, jstring refArgs,
        jfloat denoiseStrength,
        jbyteArray initRgb, jint initWidth, jint initHeight,
        jbyteArray maskBytes, jint maskWidth, jint maskHeight,
        jobjectArray refsRgb, jintArray refsWidths, jintArray refsHeights,
        jint vaeTileSize, jfloat vaeTileOverlap,
        jobjectArray loraPaths, jfloatArray loraWeights,
        jstring outPngPath) {
    if (g_ctx == nullptr) {
        g_last_error = "context not initialized";
        return -1;
    }

    const std::string p   = jstringToStdString(env, prompt);
    const std::string n   = jstringToStdString(env, negative);
    const std::string out = jstringToStdString(env, outPngPath);
    const std::string method = jstringToStdString(env, sampleMethod);
    const std::string refArgsStr = jstringToStdString(env, refArgs);
    if (out.empty()) {
        g_last_error = "output path is empty";
        return -1;
    }

    // Whatever the model wrote ends up here: keep it bounded and one line so
    // the log stays readable (the scene description can be long).
    const std::string brief = p.size() > 120 ? p.substr(0, 120) + "..." : p;

    JniLoras loras;
    if (!readLoras(env, loraPaths, loraWeights, loras, g_last_error)) {
        LOG_E("%s", g_last_error.c_str());
        return -1;
    }

    imagegen_gen_params gp{};
    gp.loras           = loras.entries.empty() ? nullptr : loras.entries.data();
    gp.lora_count      = static_cast<int>(loras.entries.size());
    gp.prompt          = p.c_str();
    gp.negative_prompt = n.empty() ? nullptr : n.c_str();
    gp.width           = width;
    gp.height          = height;
    gp.steps           = steps;
    gp.cfg_scale       = cfg;  // <0 -> model default
    gp.seed            = seed;  // <0 -> imagegen picks and reports one
    gp.guidance        = guidance;
    gp.sample_method   = method.empty() ? nullptr : method.c_str();
    gp.denoise_strength = denoiseStrength;
    gp.vae_tile_size   = vaeTileSize;
    gp.vae_tile_overlap = vaeTileOverlap;
    // Decode the whole image in one forward pass instead of tiling it.
    //
    // Tiling bounds peak memory, but it pays a fixed setup cost per tile and
    // that cost does not fall when the tiles are made larger: un-tiling cut the
    // decode by roughly a third at 448x576 and a sixth at 768x768, with no seam
    // artifacts. The trade is memory - the working set grows with the pixel
    // count - so tiling comes back when the device does not have the headroom.
    //
    // IMAGEGEN_VAE_TILING forces one or the other when it is set.
    {
        const char * on = mobiinfer::android_env_get("IMAGEGEN_VAE_TILING");
        if (on != nullptr) {
            gp.vae_tiling = on[0] == '1';
        } else {
            // The untiled decode was measured at 1024x1024 peaking around 6.4 GB
            // with 11.4 GB available; require a comparable margin for the size
            // actually requested and fall back to tiling when it is not there.
            // Tiling is the safe direction - slower, not broken.
            const double pixels   = static_cast<double>(width) * height;
            const double need     = 6.4e9 * (pixels / (1024.0 * 1024.0));
            const double required = need * 1.8;
            const long long avail = memAvailableBytes();
            gp.vae_tiling = avail > 0 && static_cast<double>(avail) < required;
            LOG_I("vae tiling: %s (need ~%.1f MB, available %lld MB)",
                  gp.vae_tiling ? "on (low memory)" : "off",
                  required / 1048576.0, avail / 1048576LL);
        }
    }

    std::vector<uint8_t> initBuf;
    std::vector<uint8_t> maskBuf;
    std::vector<std::vector<uint8_t>> refBufs;
    std::vector<const unsigned char *> refPtrs;
    std::vector<jint> refWidths;
    std::vector<jint> refHeights;

    if (initRgb != nullptr) {
        copyByteArray(env, initRgb, initBuf);
        const size_t expected = static_cast<size_t>(initWidth) * initHeight * 3;
        if (initWidth <= 0 || initHeight <= 0 || initBuf.size() != expected) {
            g_last_error = "init image size mismatch";
            LOG_E("%s", g_last_error.c_str());
            return -1;
        }
        gp.init_image_rgb    = initBuf.data();
        gp.init_width        = initWidth;
        gp.init_height       = initHeight;
    }
    if (maskBytes != nullptr) {
        copyByteArray(env, maskBytes, maskBuf);
        const size_t expected = static_cast<size_t>(maskWidth) * maskHeight;
        if (maskWidth <= 0 || maskHeight <= 0 || maskBuf.size() != expected) {
            g_last_error = "mask size mismatch";
            LOG_E("%s", g_last_error.c_str());
            return -1;
        }
        gp.mask_image  = maskBuf.data();
        gp.mask_width  = maskWidth;
        gp.mask_height = maskHeight;
    }
    if (refsRgb != nullptr) {
        const jsize count = env->GetArrayLength(refsRgb);
        if (count > 0) {
            if (refsWidths == nullptr || refsHeights == nullptr ||
                env->GetArrayLength(refsWidths) < count || env->GetArrayLength(refsHeights) < count) {
                g_last_error = "reference image dimensions missing";
                LOG_E("%s", g_last_error.c_str());
                return -1;
            }
            refWidths.resize(static_cast<size_t>(count));
            refHeights.resize(static_cast<size_t>(count));
            env->GetIntArrayRegion(refsWidths, 0, count, refWidths.data());
            env->GetIntArrayRegion(refsHeights, 0, count, refHeights.data());
            refBufs.resize(static_cast<size_t>(count));
            refPtrs.resize(static_cast<size_t>(count));
            for (jsize i = 0; i < count; i++) {
                auto arr = reinterpret_cast<jbyteArray>(env->GetObjectArrayElement(refsRgb, i));
                copyByteArray(env, arr, refBufs[i]);
                if (arr != nullptr) env->DeleteLocalRef(arr);
                const size_t expected = static_cast<size_t>(refWidths[i]) * refHeights[i] * 3;
                if (refWidths[i] <= 0 || refHeights[i] <= 0 || refBufs[i].size() != expected) {
                    g_last_error = "reference image size mismatch";
                    LOG_E("%s", g_last_error.c_str());
                    return -1;
                }
                refPtrs[i] = refBufs[i].data();
            }
            gp.reference_images_rgb = refPtrs.data();
            gp.reference_widths     = refWidths.data();
            gp.reference_heights    = refHeights.data();
            gp.reference_count      = count;
        }
    }
    if (!refArgsStr.empty()) {
        gp.reference_args = refArgsStr.c_str();
    }

    gp.on_preview           = preview_trampoline;
    gp.on_preview_user_data = nullptr;
    gp.on_step              = step_trampoline;
    gp.on_step_user_data    = nullptr;

    crit("generate start %dx%d steps=%d cfg=%.1f guidance=%.1f seed=%lld init=%s mask=%s refs=%d loras=%d prompt=\"%.60s\"",
         width, height, steps, cfg, guidance, (long long) seed,
         initRgb != nullptr ? "yes" : "no", maskBytes != nullptr ? "yes" : "no",
         gp.reference_count, gp.lora_count, brief.c_str());
    LOG_I("imagegen generate: %dx%d steps=%d cfg=%.1f seed=%lld prompt=\"%s\" -> %s",
          width, height, steps, cfg, (long long) seed, brief.c_str(), out.c_str());

    const char * err = nullptr;
    int64_t used_seed = -1;
    const bool ok = imagegen_generate(g_ctx, &gp, out.c_str(), nullptr, nullptr, &err, &used_seed);
    if (!ok) {
        g_last_error = err ? err : "generation failed";
        LOG_E("imagegen_generate failed: %s", g_last_error.c_str());
        return -1;
    }
    crit("generate done seed=%lld", (long long) used_seed);
    LOG_I("imagegen generate done: seed=%lld", (long long) used_seed);
    return static_cast<jlong>(used_seed);
}

// Returns the seed the image was generated with (>= 0) or -1 on failure; the
// reason is available through nativeLastError().
JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeGenerate(
        JNIEnv * env, jobject /*thiz*/,
        jstring prompt, jstring negative,
        jint width, jint height, jint steps, jfloat cfg,
        jlong seed, jstring outPngPath) {
    return run_generate(
            env, prompt, negative, width, height, steps, cfg, seed,
            0.0f, nullptr, nullptr, 0.0f,
            nullptr, 0, 0, nullptr, 0, 0,
            nullptr, nullptr, nullptr, 0, 0.0f,
            nullptr, nullptr, outPngPath);
}

JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeGenerateEx(
        JNIEnv * env, jobject /*thiz*/,
        jstring prompt, jstring negative,
        jint width, jint height, jint steps, jfloat cfg,
        jlong seed, jfloat guidance, jstring sampleMethod, jstring refArgs,
        jfloat denoiseStrength,
        jbyteArray initRgb, jint initWidth, jint initHeight,
        jbyteArray maskBytes, jint maskWidth, jint maskHeight,
        jobjectArray refsRgb, jintArray refsWidths, jintArray refsHeights,
        jint vaeTileSize, jfloat vaeTileOverlap,
        jobjectArray loraPaths, jfloatArray loraWeights,
        jstring outPngPath) {
    return run_generate(
            env, prompt, negative, width, height, steps, cfg, seed,
            guidance, sampleMethod, refArgs, denoiseStrength,
            initRgb, initWidth, initHeight, maskBytes, maskWidth, maskHeight,
            refsRgb, refsWidths, refsHeights, vaeTileSize, vaeTileOverlap,
            loraPaths, loraWeights, outPngPath);
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeSupportsVideo(JNIEnv * /*env*/, jobject /*thiz*/) {
    return (g_ctx != nullptr && imagegen_supports_video(g_ctx)) ? JNI_TRUE : JNI_FALSE;
}

// Generates a video clip and writes packed RGB24 frames to outRawPath.
// Returns [seed, width, height, frameCount, fps], or null on failure.
JNIEXPORT jlongArray JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeGenerateVideo(
        JNIEnv * env, jobject /*thiz*/,
        jstring prompt, jstring negative,
        jint width, jint height, jint frames, jint fps, jint steps,
        jfloat cfg, jfloat flowShift, jlong seed,
        jstring sampleMethod, jboolean vaeTiling,
        jobjectArray loraPaths, jfloatArray loraWeights,
        jstring outRawPath) {
    if (g_ctx == nullptr) {
        g_last_error = "context not initialized";
        return nullptr;
    }
    const std::string p = jstringToStdString(env, prompt);
    const std::string n = jstringToStdString(env, negative);
    const std::string method = jstringToStdString(env, sampleMethod);
    const std::string out = jstringToStdString(env, outRawPath);
    if (out.empty()) {
        g_last_error = "output path is empty";
        return nullptr;
    }
    JniLoras loras;
    if (!readLoras(env, loraPaths, loraWeights, loras, g_last_error)) {
        LOG_E("%s", g_last_error.c_str());
        return nullptr;
    }

    imagegen_video_params vp{};
    vp.loras = loras.entries.empty() ? nullptr : loras.entries.data();
    vp.lora_count = static_cast<int>(loras.entries.size());
    vp.prompt = p.c_str();
    vp.negative_prompt = n.empty() ? nullptr : n.c_str();
    vp.width = width;
    vp.height = height;
    vp.frames = frames;
    vp.fps = fps;
    vp.steps = steps;
    vp.cfg_scale = cfg;
    vp.flow_shift = flowShift;
    vp.seed = seed;
    vp.sample_method = method.empty() ? nullptr : method.c_str();
    vp.vae_tiling = vaeTiling == JNI_TRUE;
    vp.on_step = step_trampoline;
    vp.on_step_user_data = nullptr;
    vp.on_preview = preview_trampoline;
    vp.on_preview_user_data = nullptr;

    crit("video generate start %dx%d frames=%d fps=%d steps=%d cfg=%.1f flow=%.1f seed=%lld loras=%d prompt=\"%.60s\"",
         width, height, frames, fps, steps, cfg, flowShift, (long long) seed, vp.lora_count, p.substr(0, 120).c_str());

    imagegen_video_result vr{};
    const char * err = nullptr;
    int64_t used_seed = -1;
    const bool ok = imagegen_generate_video(g_ctx, &vp, &vr, &err, &used_seed);
    if (!ok) {
        g_last_error = err ? err : "video generation failed";
        LOG_E("imagegen_generate_video failed: %s", g_last_error.c_str());
        return nullptr;
    }

    // Sanity check on raw frame channel ordering/brightness: if B is ~0 here
    // the problem is upstream (VAE/model output), not MediaCodec.
    if (vr.rgb != nullptr && vr.width > 0 && vr.height > 0 &&
        vr.rgb_size >= static_cast<size_t>(vr.width) * static_cast<size_t>(vr.height) * 3) {
        const size_t pixels = static_cast<size_t>(vr.width) * static_cast<size_t>(vr.height);
        const size_t step = pixels > 0 ? (pixels / 65536 + 1) : 1;
        double sr = 0, sg = 0, sb = 0;
        int minr = 255, maxr = 0, ming = 255, maxg = 0, minb = 255, maxb = 0;
        size_t samples = 0;
        for (size_t p = 0; p < pixels; p += step) {
            const unsigned char * px = vr.rgb + p * 3;
            sr += px[0]; sg += px[1]; sb += px[2];
            if (px[0] < minr) minr = px[0];
            if (px[0] > maxr) maxr = px[0];
            if (px[1] < ming) ming = px[1];
            if (px[1] > maxg) maxg = px[1];
            if (px[2] < minb) minb = px[2];
            if (px[2] > maxb) maxb = px[2];
            samples++;
        }
        if (samples == 0) samples = 1;
        crit("video frame0 RGB mean=%.1f/%.1f/%.1f R=%d-%d G=%d-%d B=%d-%d",
             sr / samples, sg / samples, sb / samples, minr, maxr, ming, maxg, minb, maxb);
    }

    FILE * f = fopen(out.c_str(), "wb");
    if (f == nullptr) {
        g_last_error = "cannot open output raw video file";
        imagegen_free_video_result(&vr);
        return nullptr;
    }
    const size_t expected = vr.rgb_size;
    const size_t written = fwrite(vr.rgb, 1, expected, f);
    fclose(f);
    const int out_w = vr.width, out_h = vr.height, out_frames = vr.frame_count, out_fps = vr.fps;
    imagegen_free_video_result(&vr);
    if (written != expected) {
        g_last_error = "short write of raw video frames";
        return nullptr;
    }

    crit("video generate done seed=%lld %dx%d frames=%d fps=%d bytes=%zu",
         (long long) used_seed, out_w, out_h, out_frames, out_fps, written);
    jlongArray meta = env->NewLongArray(5);
    if (meta != nullptr) {
        jlong values[5] = {used_seed, out_w, out_h, out_frames, out_fps};
        env->SetLongArrayRegion(meta, 0, 5, values);
    }
    return meta;
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeLastError(JNIEnv * env, jobject /*thiz*/) {
    return env->NewStringUTF(g_last_error.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeModelVersion(JNIEnv * env, jobject /*thiz*/) {
    const char * v = g_ctx != nullptr ? imagegen_model_version(g_ctx) : "Unknown";
    return env->NewStringUTF(v ? v : "Unknown");
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeSetProgressListener(
        JNIEnv * env, jobject /*thiz*/, jobject listener) {
    std::lock_guard<std::mutex> lock(g_listener_mutex);
    if (g_progress_listener != nullptr) {
        env->DeleteGlobalRef(g_progress_listener);
        g_progress_listener = nullptr;
    }
    if (listener != nullptr) {
        g_progress_listener = env->NewGlobalRef(listener);
    }
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeFree(JNIEnv * /*env*/, jobject /*thiz*/) {
    if (g_ctx != nullptr) {
        imagegen_free(g_ctx);
        g_ctx = nullptr;
        LOG_I("imagegen freed");
    }
}

} // extern "C"
