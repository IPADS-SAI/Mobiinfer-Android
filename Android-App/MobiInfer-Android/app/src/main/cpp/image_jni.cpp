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

#include <atomic>
#include <cctype>
#include <cstdarg>
#include <ctime>
#include <limits>
#include <mutex>
#include <optional>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <string>

#include "android_env_guard.h"
#include "image_policy.h"
#include "imagegen.h"
#include "sd_moe_provider.h"

#include <dlfcn.h>
#include <unistd.h>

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

static imagegen_ctx *       g_ctx = nullptr;
// ggml_hexagon_init() in vendored libstable-diffusion.so caches MBUF/OPPOLL/
// PROFILE once on the first successful new_sd_ctx(). Serialize and latch those
// values on first init only so subsequent reloads/draws never mutate env.
static std::mutex           g_env_scope_mutex;
static std::atomic<bool>    g_backend_env_latched{false};
static std::atomic<int64_t> g_latched_mbuf_dyn_bytes{0};
static std::atomic<bool>    g_cut_stride_latched{false};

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

static int64_t totalPhysicalRamBytes() {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<int64_t>(pages) * static_cast<int64_t>(page_size);
    }
    return 0;
}

static std::string read_mbuf_prop_override() {
    std::string prop = mobiinfer::android_prop_get("debug.mobiinfer.sd_hexagon_mbuf");
    if (prop.empty()) {
        prop = mobiinfer::android_prop_get("debug.mobiinfer.img_mbuf");
    }
    return prop;
}

// Applies scoped HOSTBUF/OPPOLL/PROFILE env overrides for libimagegen.so's
// one-time ggml_hexagon_init() via RAII ScopedEnvGuard (MBUF itself is passed
// directly via imagegen_init_with_mbuf -> sd_set_hexagon_mbuf without touching env).
static imagegen_policy::ImagegenHexagonEnvPolicy apply_scoped_imagegen_backend_env(
        mobiinfer::ScopedEnvGuard & guard,
        const std::string & hexagon_arch,
        const std::string & prop_mbuf) {
    const std::string prop_oppoll = mobiinfer::android_prop_get("debug.mobiinfer.img_oppoll");
    const auto policy = imagegen_policy::resolve_imagegen_hexagon_env(
            totalPhysicalRamBytes(), hexagon_arch, prop_mbuf, prop_oppoll);

    // HOSTBUF=1 is required by sdcpp's mixed-backend scheduler during its
    // one-time ggml_hexagon_init(). Keep it scoped via ScopedEnvGuard under
    // g_env_scope_mutex so process env is restored immediately after init and
    // LlamaEngine is never raced or polluted.
    guard.set("GGML_HEXAGON_HOSTBUF", "1");
    guard.set("GGML_HEXAGON_OPPOLL", policy.oppoll);

    const std::string img_profile = mobiinfer::android_prop_get("debug.mobiinfer.img_profile");
    if (img_profile == "1") {
        guard.set("GGML_HEXAGON_PROFILE", "1");
        guard.set("GGML_HEXAGON_BATCHSTATS", "1");
    } else {
        // Explicitly override to "0" so LlamaEngine's GGML_HEXAGON_PROFILE=1
        // cannot leak into imagegen's one-time backend init.
        guard.set("GGML_HEXAGON_PROFILE", "0");
        guard.unset("GGML_HEXAGON_BATCHSTATS");
    }

    crit("imagegen scoped env: arch=%s ram=%lldMB MBUF=%s(%s) HOSTBUF=1 OPPOLL=%s(%s) PROFILE=%s",
         hexagon_arch.empty() ? "auto" : hexagon_arch.c_str(),
         static_cast<long long>(totalPhysicalRamBytes() / imagegen_policy::kMiB),
         policy.mbuf.empty() ? "arch-default" : policy.mbuf.c_str(),
         policy.mbuf_overridden ? "override" : "auto",
         policy.oppoll.c_str(), policy.oppoll_overridden ? "override" : "auto",
         img_profile == "1" ? "1" : "0");
    return policy;
}

static bool is_scoped_imagegen_hexagon_env_key(const std::string & key) {
    return key == "GGML_HEXAGON_HOSTBUF" ||
           key == "GGML_HEXAGON_MBUF" ||
           key == "GGML_HEXAGON_ARCH" ||
           key == "GGML_HEXAGON_OPPOLL" ||
           key == "GGML_HEXAGON_PROFILE" ||
           key == "GGML_HEXAGON_BATCHSTATS";
}

extern "C" {

// Serialized, idempotent setenv for imagegen-specific runtime flags.
// Shared GGML_HEXAGON_* backend init variables (HOSTBUF/MBUF/ARCH/OPPOLL/
// PROFILE/BATCHSTATS) are scoped via ScopedEnvGuard or explicit APIs during
// nativeInit/nativeInitEx and must not be mutated globally at runtime.
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeSetenv(
        JNIEnv * env, jclass /*clazz*/, jstring key, jstring value) {
    const std::string k = jstringToStdString(env, key);
    const std::string v = jstringToStdString(env, value);
    if (k.empty()) {
        return;
    }
    if (is_scoped_imagegen_hexagon_env_key(k)) {
        LOG_I("ignoring process-global nativeSetenv for scoped key %s", k.c_str());
        return;
    }
    std::lock_guard<std::mutex> lock(g_env_scope_mutex);
    const char * cur = mobiinfer::android_env_get(k.c_str());
    if (cur != nullptr && std::strcmp(cur, v.c_str()) == 0) {
        return;
    }
    mobiinfer::android_set_or_unset_env(k.c_str(), !v.empty(), v.c_str());
    LOG_I("setenv %s=%s", k.c_str(), v.c_str());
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
    const std::string prop_mbuf = read_mbuf_prop_override();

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
    params.enable_mmap          = true;
    // The encoder is released once the prompt is encoded and reloaded for the
    // next prompt: on this device the diffusion model cannot fit beside it on
    // the DSP.
    params.release_te_after_encode = true;
    // Weight loading reports through the same listener the draw uses, so the
    // progress bar starts at 0 instead of appearing at "loading done".
    params.on_load_step         = step_trampoline;
    params.on_load_step_user_data = nullptr;

    const bool need_first_backend_env = !g_backend_env_latched.load(std::memory_order_acquire);
    std::unique_lock<std::mutex> env_lock(g_env_scope_mutex, std::defer_lock);
    std::optional<mobiinfer::ScopedEnvGuard> init_env_guard;
    std::string effective_mbuf = prop_mbuf;
    int64_t candidate_mbuf_dyn_bytes = 0;
    if (need_first_backend_env) {
        env_lock.lock();
        if (!g_backend_env_latched.load(std::memory_order_acquire)) {
            init_env_guard.emplace();
            const auto policy = apply_scoped_imagegen_backend_env(*init_env_guard, arch, prop_mbuf);
            effective_mbuf = policy.mbuf;
            candidate_mbuf_dyn_bytes = policy.mbuf_dyn_bytes;
        } else {
            env_lock.unlock();
        }
    }

    LOG_I("imagegen init: dit=%s te=%s vae=%s tok=%s threads=%d backend=%s arch=%s mbuf=%s",
          model.c_str(), llm.c_str(), vae.c_str(), tok.c_str(), nThreads, be.c_str(),
          arch.empty() ? "auto" : arch.c_str(),
          effective_mbuf.empty() ? "default" : effective_mbuf.c_str());

    try {
        g_ctx = imagegen_init_with_mbuf(&params, nullptr, effective_mbuf.c_str());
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

    if (init_env_guard.has_value()) {
        g_latched_mbuf_dyn_bytes.store(candidate_mbuf_dyn_bytes, std::memory_order_release);
        g_backend_env_latched.store(true, std::memory_order_release);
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
        const std::string prop_mbuf = read_mbuf_prop_override();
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

        const bool need_first_backend_env = !g_backend_env_latched.load(std::memory_order_acquire);
        std::unique_lock<std::mutex> env_lock(g_env_scope_mutex, std::defer_lock);
        std::optional<mobiinfer::ScopedEnvGuard> init_env_guard;
        std::string effective_mbuf = prop_mbuf;
        int64_t candidate_mbuf_dyn_bytes = 0;
        if (need_first_backend_env) {
            env_lock.lock();
            if (!g_backend_env_latched.load(std::memory_order_acquire)) {
                init_env_guard.emplace();
                const auto policy = apply_scoped_imagegen_backend_env(*init_env_guard, arch, prop_mbuf);
                effective_mbuf = policy.mbuf;
                candidate_mbuf_dyn_bytes = policy.mbuf_dyn_bytes;
            } else {
                env_lock.unlock();
            }
        }

        LOG_I("imagegen initEx: dit=%s te=%s vae=%s tok=%s conn=%s threads=%d backend=%s arch=%s mbuf=%s",
              model.c_str(), llm.c_str(), vae.c_str(), tok.c_str(), conn.c_str(),
              nThreads, be.c_str(),
              arch.empty() ? "auto" : arch.c_str(),
              effective_mbuf.empty() ? "default" : effective_mbuf.c_str());

        g_ctx = imagegen_init_with_mbuf(&params, &moe, effective_mbuf.c_str());
        if (g_ctx == nullptr) {
            release_context_and_moe();
            g_last_error = "imagegen_init_with_moe failed";
            return JNI_FALSE;
        }
        if (init_env_guard.has_value()) {
            g_latched_mbuf_dyn_bytes.store(candidate_mbuf_dyn_bytes, std::memory_order_release);
            g_backend_env_latched.store(true, std::memory_order_release);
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
    // Adaptive VAE tiling based on realistic conv2dhmx compute memory + tiered
    // tile geometry (untiled -> 576px/0.25 -> 384px/0.25 -> 256px/0.25), while
    // keeping explicit Android prop / env overrides for diagnostics & safety.
    {
        const std::string prop_tiling = mobiinfer::android_prop_get("debug.mobiinfer.img_vae_tiling");
        const std::string env_tiling  = mobiinfer::android_env_get_string("IMAGEGEN_VAE_TILING");
        int tile_size_override = mobiinfer::android_prop_get_int("debug.mobiinfer.img_vae_tile_size", 0, true);
        if (tile_size_override <= 0) {
            tile_size_override = mobiinfer::android_env_get_int_bounded("IMAGEGEN_VAE_TILE_SIZE", 0, 64, 4096);
        }
        std::string overlap_raw = mobiinfer::android_prop_get("debug.mobiinfer.img_vae_tile_overlap");
        if (overlap_raw.empty()) {
            overlap_raw = mobiinfer::android_env_get_string("IMAGEGEN_VAE_TILE_OVERLAP");
        }
        const float overlap_override = mobiinfer::android_prop_parse_float(overlap_raw, 0.0f);
        const long long avail = memAvailableBytes();
        const int64_t latched_dyn_bytes = g_latched_mbuf_dyn_bytes.load(std::memory_order_acquire);

        const auto vae_dec = imagegen_policy::resolve_vae_tiling_policy(
                width, height, avail, latched_dyn_bytes,
                prop_tiling, env_tiling, tile_size_override, overlap_override);
        gp.vae_tiling       = vae_dec.enabled;
        gp.vae_tile_size    = vae_dec.tile_size;
        gp.vae_tile_overlap = vae_dec.tile_overlap;

        crit("vae tiling: %s tile_size=%d overlap=%.2f reason=%s avail=%lldMB dyn=%lldMB",
             gp.vae_tiling ? "on" : "off", gp.vae_tile_size, gp.vae_tile_overlap,
             vae_dec.reason, avail / 1048576LL,
             static_cast<long long>(latched_dyn_bytes / imagegen_policy::kMiB));
        LOG_I("vae tiling: %s tile_size=%d overlap=%.2f reason=%s (available %lld MB)",
              gp.vae_tiling ? "on" : "off", gp.vae_tile_size, gp.vae_tile_overlap,
              vae_dec.reason, avail / 1048576LL);
    }
    gp.on_preview           = preview_trampoline;
    gp.on_preview_user_data = nullptr;
    gp.on_step              = step_trampoline;
    gp.on_step_user_data    = nullptr;

    crit("generate start %dx%d steps=%d cfg=%.1f seed=%lld prompt=\"%.60s\"", width, height, steps, cfg, (long long) seed, brief.c_str());
    LOG_I("imagegen generate: %dx%d steps=%d cfg=%.1f seed=%lld prompt=\"%s\" -> %s",
          width, height, steps, cfg, (long long) seed, brief.c_str(), out.c_str());

    // SD_CUT_STRIDE is read once lazily inside MOSSImage::forward() on the first
    // draw. Scope it only on the first generation when explicitly configured via
    // debug.mobiinfer.img_cut_stride; never mutate GGML_HEXAGON_* here.
    std::unique_lock<std::mutex> cut_lock(g_env_scope_mutex, std::defer_lock);
    std::optional<mobiinfer::ScopedEnvGuard> cut_env_guard;
    if (!g_cut_stride_latched.load(std::memory_order_acquire)) {
        const std::string img_cut = mobiinfer::android_prop_get("debug.mobiinfer.img_cut_stride");
        if (!img_cut.empty()) {
            cut_lock.lock();
            if (!g_cut_stride_latched.load(std::memory_order_acquire)) {
                cut_env_guard.emplace();
                cut_env_guard->set("SD_CUT_STRIDE", img_cut);
                crit("imagegen scoped SD_CUT_STRIDE=%s", img_cut.c_str());
            } else {
                cut_lock.unlock();
            }
        }
    }

    const char * err = nullptr;
    int64_t used_seed = -1;
    const bool ok = imagegen_generate(g_ctx, &gp, out.c_str(), nullptr, nullptr, &err, &used_seed);
    if (ok) {
        g_cut_stride_latched.store(true, std::memory_order_release);
    }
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
