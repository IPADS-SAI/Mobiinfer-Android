// JNI bridge for text-to-image generation via upstream stable-diffusion.cpp
// plus patches/sdcpp (MOSS-Image on Qualcomm Hexagon / HTP).
//
// This lives in its own shared library (libimagegen.so) and is deliberately
// independent of the llama.cpp-omni chain: stable-diffusion.cpp uses its own
// (patched) ggml with the ggml-hexagon backend which would collide with the
// llama ggml at link time. Kotlin loads "imagegen" separately from "mobiinfer".
//
// Exposes a minimal API to Kotlin (class com.mobiinfer.demo.ImageEngine):
//   - nativeInit(diffusion, llm, vae, tokenizer, nThreads, backend, hexagonArch) -> bool
//   - nativeGenerate(prompt, negative, w, h, steps, cfg, seed, outPng) -> seed
//     (the seed actually used, or -1 on failure)
//   - nativeLastError() -> String
//   - nativeModelVersion() -> String
//   - nativeFree()

#include <jni.h>
#include <android/log.h>

#include <cctype>
#include <cstdarg>
#include <ctime>
#include <limits>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <string>

#include "android_env_guard.h"
#include "imagegen.h"
#include "sd_moe_provider.h"

#include <dlfcn.h>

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

using mobi_sd_moe_create_fn = int32_t (*)(
    const char * manifest_path,
    uint32_t backend_kind,
    uint32_t max_slots,
    uint64_t budget_bytes,
    uint32_t n_threads,
    void ** out_session,
    char * err_buf,
    size_t err_buf_len);
using mobi_sd_moe_get_provider_fn = const sd_moe_provider_v1 * (*)(void);
using mobi_sd_moe_reported_bytes_fn = uint64_t (*)(void *);
using mobi_sd_moe_destroy_fn = void (*)(void *);

static imagegen_ctx * g_ctx = nullptr;

// Serializes lazy libmobiinfer.so loading, session installation, destruction,
// and reported-bytes queries so destroy cannot race a concurrent query or leak
// dlopen references across re-inits.
static std::mutex                   g_moe_mutex;
static void *                       g_mobi_handle             = nullptr;
static mobi_sd_moe_create_fn        g_cached_create_fn        = nullptr;
static mobi_sd_moe_get_provider_fn  g_cached_get_provider_fn  = nullptr;
static mobi_sd_moe_reported_bytes_fn g_cached_reported_bytes_fn = nullptr;
static mobi_sd_moe_destroy_fn       g_cached_destroy_fn       = nullptr;
static void *                       g_moe_session             = nullptr;
static mobi_sd_moe_destroy_fn       g_moe_destroy_fn          = nullptr;
static mobi_sd_moe_reported_bytes_fn g_moe_reported_bytes_fn  = nullptr;

static bool ensure_mobi_moe_symbols_locked(std::string & err_out) {
    if (g_mobi_handle != nullptr &&
        g_cached_create_fn != nullptr &&
        g_cached_get_provider_fn != nullptr &&
        g_cached_reported_bytes_fn != nullptr &&
        g_cached_destroy_fn != nullptr) {
        return true;
    }

    dlerror(); // clear any stale error before dlopen
    void * handle = dlopen("libmobiinfer.so", RTLD_NOLOAD | RTLD_LAZY);
    if (!handle) {
        handle = dlopen("libmobiinfer.so", RTLD_LAZY);
    }
    if (!handle) {
        const char * dlerr = dlerror();
        err_out = std::string("dlopen libmobiinfer.so failed: ") + (dlerr ? dlerr : "unknown");
        return false;
    }

    auto create_fn = reinterpret_cast<mobi_sd_moe_create_fn>(
        dlsym(handle, "mobi_sd_moe_create_session_v1"));
    auto get_prov_fn = reinterpret_cast<mobi_sd_moe_get_provider_fn>(
        dlsym(handle, "mobi_sd_moe_get_provider_v1"));
    auto rep_bytes_fn = reinterpret_cast<mobi_sd_moe_reported_bytes_fn>(
        dlsym(handle, "mobi_sd_moe_reported_bytes_v1"));
    auto destroy_fn = reinterpret_cast<mobi_sd_moe_destroy_fn>(
        dlsym(handle, "mobi_sd_moe_destroy_session_v1"));
    if (!create_fn || !get_prov_fn || !rep_bytes_fn || !destroy_fn) {
        dlclose(handle);
        err_out = "libmobiinfer.so missing mobi_sd_moe_*_v1 exports";
        return false;
    }

    g_mobi_handle              = handle;
    g_cached_create_fn         = create_fn;
    g_cached_get_provider_fn   = get_prov_fn;
    g_cached_reported_bytes_fn = rep_bytes_fn;
    g_cached_destroy_fn        = destroy_fn;
    return true;
}

static bool release_context_and_moe() {
    bool released = false;
    // Destroy the SD context before tearing down the MoE session so any
    // outstanding bindings drain against a live provider.
    if (g_ctx != nullptr) {
        imagegen_free(g_ctx);
        g_ctx = nullptr;
        released = true;
    }
    std::lock_guard<std::mutex> lock(g_moe_mutex);
    if (g_moe_session != nullptr) {
        void * sess = g_moe_session;
        mobi_sd_moe_destroy_fn destroy_fn = g_moe_destroy_fn;
        g_moe_session = nullptr;
        g_moe_destroy_fn = nullptr;
        g_moe_reported_bytes_fn = nullptr;
        released = true;
        if (destroy_fn != nullptr) {
            try {
                destroy_fn(sess);
            } catch (...) {
                LOG_E("exception destroying MoE session");
            }
        }
    } else {
        g_moe_destroy_fn = nullptr;
        g_moe_reported_bytes_fn = nullptr;
    }
    return released;
}

static bool parse_moe_backend_kind(const std::string & name, uint32_t & out_kind) {
    std::string normalized;
    normalized.reserve(name.size());
    for (unsigned char ch : name) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        normalized.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (normalized.empty() || normalized == "cpu") {
        out_kind = 0u;
        return true;
    }
    if (normalized == "auto") {
        out_kind = 1u;
        return true;
    }
    if (normalized == "htp" || normalized == "htp0") {
        out_kind = 2u;
        return true;
    }
    return false;
}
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
        jstring diffusionModelPath, jstring llmPath, jstring vaePath,
        jstring tokenizerPath, jint nThreads, jstring backend, jstring hexagonArch) {
    release_context_and_moe();

    const std::string model = jstringToStdString(env, diffusionModelPath);
    const std::string llm   = jstringToStdString(env, llmPath);
    const std::string vae   = jstringToStdString(env, vaePath);
    const std::string tok   = jstringToStdString(env, tokenizerPath);
    const std::string be    = jstringToStdString(env, backend);
    const std::string arch  = jstringToStdString(env, hexagonArch);
    const std::string mbuf  = mobiinfer::android_prop_get("debug.mobiinfer.sd_hexagon_mbuf");

    if (model.empty()) {
        g_last_error = "diffusion model path is empty";
        LOG_E("%s", g_last_error.c_str());
        return JNI_FALSE;
    }

    imagegen_params params{};
    params.diffusion_model_path = model.c_str();
    params.llm_path             = llm.empty() ? nullptr : llm.c_str();
    params.vae_path             = vae.empty() ? nullptr : vae.c_str();
    params.tokenizer            = tok.empty() ? nullptr : tok.c_str();
    params.n_threads            = nThreads;
    params.backend              = be.empty() ? nullptr : be.c_str();
    params.hexagon_arch         = arch.empty() ? nullptr : arch.c_str();
    params.hexagon_mbuf         = mbuf.empty() ? nullptr : mbuf.c_str();
    params.enable_mmap          = true;
    // The encoder is released once the prompt is encoded and reloaded for the
    // next prompt: on this device the diffusion model cannot fit beside it on
    // the DSP.
    params.release_te_after_encode = true;
    // Weight loading reports through the same listener the draw uses, so the
    // progress bar starts at 0 instead of appearing at "loading done".
    params.on_load_step         = step_trampoline;
    params.on_load_step_user_data = nullptr;

    LOG_I("imagegen init: dit=%s te=%s vae=%s tok=%s threads=%d backend=%s arch=%s mbuf=%s",
          model.c_str(), llm.c_str(), vae.c_str(), tok.c_str(), nThreads, be.c_str(),
          arch.empty() ? "auto" : arch.c_str(),
          mbuf.empty() ? "default" : mbuf.c_str());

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

// Extended initializer supporting optional connectors (LLaDA-Image) and
// external MoE provider resolved lazily from libmobiinfer.so when moeMode != 0.
// Leaves nativeInit() unchanged for existing MOSS callers.
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeInitEx(
        JNIEnv * env, jobject thiz,
        jstring diffusionModelPath, jstring llmPath, jstring vaePath,
        jstring tokenizerPath, jstring connectorsPath,
        jstring moeManifestPath, jint moeMode, jstring moeBackend, jlong moeBudgetMb,
        jint nThreads, jstring backend, jstring hexagonArch) {
    try {
        const std::string conn     = jstringToStdString(env, connectorsPath);
        const std::string manifest = jstringToStdString(env, moeManifestPath);
        const std::string mbe      = jstringToStdString(env, moeBackend);

        if (moeMode < SD_MOE_MODE_OFF || moeMode > SD_MOE_MODE_REQUIRED) {
            g_last_error = "invalid moeMode: " + std::to_string(moeMode) +
                           " (expected 0=OFF, 1=AUTO, 2=REQUIRED)";
            LOG_E("%s", g_last_error.c_str());
            return JNI_FALSE;
        }
        const uint32_t mode = static_cast<uint32_t>(moeMode);

        uint32_t backend_kind = 0u;
        if (!parse_moe_backend_kind(mbe, backend_kind)) {
            g_last_error = "invalid moeBackend: " + mbe +
                           " (expected '', 'cpu', 'auto', or 'htp')";
            LOG_E("%s", g_last_error.c_str());
            return JNI_FALSE;
        }

        if (mode == SD_MOE_MODE_REQUIRED && manifest.empty()) {
            g_last_error = "MoE mode REQUIRED requires a non-empty manifest path";
            LOG_E("%s", g_last_error.c_str());
            return JNI_FALSE;
        }

        if (moeBudgetMb < 0 ||
            static_cast<uint64_t>(moeBudgetMb) >
                (std::numeric_limits<uint64_t>::max() / (1024ull * 1024ull))) {
            g_last_error = "invalid moeBudgetMb: " + std::to_string(moeBudgetMb);
            LOG_E("%s", g_last_error.c_str());
            return JNI_FALSE;
        }

        if (conn.empty() && (mode == SD_MOE_MODE_OFF || manifest.empty())) {
            return Java_com_mobiinfer_demo_ImageEngine_nativeInit(
                    env, thiz, diffusionModelPath, llmPath, vaePath,
                    tokenizerPath, nThreads, backend, hexagonArch);
        }
        release_context_and_moe();

        const std::string model = jstringToStdString(env, diffusionModelPath);
        const std::string llm   = jstringToStdString(env, llmPath);
        const std::string vae   = jstringToStdString(env, vaePath);
        const std::string tok   = jstringToStdString(env, tokenizerPath);
        const std::string be    = jstringToStdString(env, backend);
        const std::string arch  = jstringToStdString(env, hexagonArch);
        const std::string mbuf  = mobiinfer::android_prop_get("debug.mobiinfer.sd_hexagon_mbuf");
        if (model.empty()) {
            g_last_error = "diffusion model path is empty";
            return JNI_FALSE;
        }

        imagegen_params params{};
        params.diffusion_model_path    = model.c_str();
        params.llm_path                = llm.empty() ? nullptr : llm.c_str();
        params.vae_path                = vae.empty() ? nullptr : vae.c_str();
        params.tokenizer               = tok.empty() ? nullptr : tok.c_str();
        params.n_threads               = nThreads;
        params.backend                 = be.empty() ? nullptr : be.c_str();
        params.hexagon_arch            = arch.empty() ? nullptr : arch.c_str();
        params.hexagon_mbuf            = mbuf.empty() ? nullptr : mbuf.c_str();
        params.enable_mmap             = true;
        params.release_te_after_encode = true;
        params.on_load_step            = step_trampoline;
        params.on_load_step_user_data  = nullptr;

        imagegen_moe_params moe{};
        moe.embeddings_connectors_path = conn.empty() ? nullptr : conn.c_str();
        moe.moe_mode                   = 0u;

        if (mode != SD_MOE_MODE_OFF && !manifest.empty()) {
            mobi_sd_moe_create_fn create_fn = nullptr;
            mobi_sd_moe_get_provider_fn get_prov_fn = nullptr;
            mobi_sd_moe_reported_bytes_fn rep_bytes_fn = nullptr;
            mobi_sd_moe_destroy_fn destroy_fn = nullptr;
            {
                std::lock_guard<std::mutex> lock(g_moe_mutex);
                std::string sym_err;
                if (!ensure_mobi_moe_symbols_locked(sym_err)) {
                    g_last_error = sym_err;
                    LOG_E("%s", g_last_error.c_str());
                    return JNI_FALSE;
                }
                create_fn    = g_cached_create_fn;
                get_prov_fn  = g_cached_get_provider_fn;
                rep_bytes_fn = g_cached_reported_bytes_fn;
                destroy_fn   = g_cached_destroy_fn;
            }
            char err_buf[256] = { 0 };
            const uint64_t budget_bytes = static_cast<uint64_t>(moeBudgetMb) * 1024ull * 1024ull;
            void * sess = nullptr;
            const int32_t rc = create_fn(
                manifest.c_str(), backend_kind, /*max_slots=*/16u,
                budget_bytes, /*n_threads=*/1u, &sess, err_buf, sizeof(err_buf));
            if (rc != SD_MOE_OK || !sess) {
                g_last_error = err_buf[0] ? std::string(err_buf) : "mobi_sd_moe_create_session_v1 failed";
                LOG_E("MoE session create failed (rc=%d): %s", rc, g_last_error.c_str());
                return JNI_FALSE;
            }
            {
                std::lock_guard<std::mutex> lock(g_moe_mutex);
                g_moe_session           = sess;
                g_moe_destroy_fn        = destroy_fn;
                g_moe_reported_bytes_fn = rep_bytes_fn;
            }
            moe.moe_mode     = mode;
            moe.moe_provider = get_prov_fn();
            moe.moe_session  = sess;
        }

        LOG_I("imagegen initEx: dit=%s te=%s vae=%s tok=%s conn=%s threads=%d backend=%s arch=%s mbuf=%s",
              model.c_str(), llm.c_str(), vae.c_str(), tok.c_str(), conn.c_str(),
              nThreads, be.c_str(),
              arch.empty() ? "auto" : arch.c_str(),
              mbuf.empty() ? "default" : mbuf.c_str());

        g_ctx = imagegen_init_with_moe(&params, &moe);
        if (g_ctx == nullptr) {
            release_context_and_moe();
            g_last_error = "imagegen_init_with_moe failed";
            return JNI_FALSE;
        }
        return JNI_TRUE;
    } catch (const std::exception & e) {
        release_context_and_moe();
        g_last_error = e.what();
        LOG_E("imagegen extended initialization failed: %s", g_last_error.c_str());
        return JNI_FALSE;
    } catch (...) {
        release_context_and_moe();
        g_last_error = "unknown imagegen extended initialization error";
        LOG_E("%s", g_last_error.c_str());
        return JNI_FALSE;
    }
}

JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeMoeReportedBytes(JNIEnv * /*env*/, jobject /*thiz*/) {
    try {
        std::lock_guard<std::mutex> lock(g_moe_mutex);
        if (g_moe_session != nullptr && g_moe_reported_bytes_fn != nullptr) {
            return static_cast<jlong>(g_moe_reported_bytes_fn(g_moe_session));
        }
    } catch (...) {
        LOG_E("exception querying MoE reported bytes");
    }
    return 0L;
}

// Returns the seed the image was generated with (>= 0) or -1 on failure; the
// reason is available through nativeLastError().
JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeGenerate(
        JNIEnv * env, jobject /*thiz*/,
        jstring prompt, jstring negative,
        jint width, jint height, jint steps, jfloat cfg,
        jlong seed, jstring outPngPath) {
    if (g_ctx == nullptr) {
        g_last_error = "context not initialized";
        return -1;
    }

    const std::string p   = jstringToStdString(env, prompt);
    const std::string n   = jstringToStdString(env, negative);
    const std::string out = jstringToStdString(env, outPngPath);
    if (out.empty()) {
        g_last_error = "output path is empty";
        return -1;
    }

    // Whatever the model wrote ends up here: keep it bounded and one line so
    // the log stays readable (the scene description can be long).
    const std::string brief = p.size() > 120 ? p.substr(0, 120) + "..." : p;

    imagegen_gen_params gp{};
    gp.prompt          = p.c_str();
    gp.negative_prompt = n.empty() ? nullptr : n.c_str();
    gp.width           = width;
    gp.height          = height;
    gp.steps           = steps;
    gp.cfg_scale       = cfg;  // <0 -> model default
    gp.seed            = seed;  // <0 -> imagegen picks and reports one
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
    gp.on_preview           = preview_trampoline;
    gp.on_preview_user_data = nullptr;
    gp.on_step              = step_trampoline;
    gp.on_step_user_data    = nullptr;

    crit("generate start %dx%d steps=%d cfg=%.1f seed=%lld prompt=\"%.60s\"", width, height, steps, cfg, (long long) seed, brief.c_str());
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
    if (release_context_and_moe()) {
        LOG_I("imagegen freed");
    }
}

} // extern "C"
