// JNI bridge for text-to-image generation via upstream stable-diffusion.cpp
// plus patches/sdcpp (MOSS-Image on Qualcomm Hexagon / HTP).
//
// This lives in its own shared library (libimagegen.so) and is deliberately
// independent of the llama.cpp-omni chain: stable-diffusion.cpp uses its own
// (patched) ggml with the ggml-hexagon backend which would collide with the
// llama ggml at link time. Kotlin loads "imagegen" separately from "mobiinfer".
//
// Exposes a minimal API to Kotlin (class com.mobiinfer.demo.ImageEngine):
//   - nativeCheckCpuSupport() -> String? (null if supported, diagnostic reason if unsupported)
//   - nativeConfigureRuntime(filesDir, adspLibDir)
//   - nativeInit(diffusion, llm, vae, tokenizer, nThreads, backend, hexagonArch) -> bool
//   - nativeInitEx(..., connectors, moeManifest, moeMode, moeBackend, moeBudgetMb, ...) -> bool
//   - nativeGenerate(prompt, negative, w, h, steps, cfg, seed, outPng) -> seed
//     (the seed actually used, or -1 on failure)
//   - nativeLastError() -> String
//   - nativeModelVersion() -> String
//   - nativeFree()

#include <jni.h>
#include <android/log.h>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <string>

#include "android_env_guard.h"
#include "image_policy.h"
#include "imagegen.h"
#include "jni_guard.h"
#include "jni_utf8.h"
#include "sd_moe_provider.h"

#include <dlfcn.h>
#include <unistd.h>

#define TAG "image_jni"

#define LOG_I(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOG_W(...) __android_log_print(ANDROID_LOG_WARN, TAG, __VA_ARGS__)
#define LOG_E(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

using jni_guard::ScopedJniUtfChars;

static std::string jstringToStdString(JNIEnv * env, jstring jStr) {
    return jni_guard::jstring_to_std_string(env, jStr);
}

static jstring newJStringFromUtf8(JNIEnv * env, const std::string & s) {
    return jni_utf8::new_jstring(env, s);
}

} // namespace

// Persistent trail: the DSP driver floods logcat while sd runs, so the
// interesting lines are appended to <filesDir>/pipeline.log (configured by
// ImageEngine.nativeConfigureRuntime) and are readable after a process death.
static std::mutex  g_log_path_mutex;
static std::string g_pipeline_log_path;

static void crit(const char * fmt, ...) {
    char msg[1024] = {0};
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    __android_log_print(ANDROID_LOG_INFO, TAG, "%s", msg);

    std::string log_path;
    {
        std::lock_guard<std::mutex> lock(g_log_path_mutex);
        log_path = g_pipeline_log_path;
    }
    if (log_path.empty()) {
        return;
    }
    FILE * f = fopen(log_path.c_str(), "a");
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

// Serializes all lifecycle operations on g_ctx (init, generate, version, free).
static std::mutex           g_ctx_mutex;
static imagegen_ctx *       g_ctx = nullptr;

static std::mutex           g_error_mutex;
static std::string          g_last_error;

static void set_last_error(const std::string & err) {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    g_last_error = err;
}

static std::string get_last_error() {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    return g_last_error;
}

// ggml_hexagon_init() in vendored libstable-diffusion.so latches MBUF/VMEM/
// OPPOLL/PROFILE once on the first successful new_sd_ctx(). Track the latched
// MBUF dynamic cap and VMEM limit for adaptive VAE tiling; all init-time
// options flow through imagegen_runtime_config_v1 with zero process-env
// mutations.
static std::mutex           g_env_scope_mutex;
static std::atomic<bool>    g_backend_env_latched{false};
static std::atomic<int64_t> g_latched_mbuf_dyn_bytes{0};
static std::atomic<int64_t> g_latched_vmem_bytes{0};
static std::atomic<bool>    g_cut_stride_latched{false};

// Serializes lazy libmobiinfer.so loading, session installation, destruction,
// and reported-bytes queries so destroy cannot race a concurrent query or leak
// dlopen references across re-inits.
static std::mutex                    g_moe_mutex;
static void *                        g_mobi_handle              = nullptr;
static mobi_sd_moe_create_fn         g_cached_create_fn         = nullptr;
static mobi_sd_moe_get_provider_fn   g_cached_get_provider_fn   = nullptr;
static mobi_sd_moe_reported_bytes_fn g_cached_reported_bytes_fn = nullptr;
static mobi_sd_moe_destroy_fn        g_cached_destroy_fn        = nullptr;
static void *                        g_moe_session              = nullptr;
static mobi_sd_moe_destroy_fn        g_moe_destroy_fn           = nullptr;
static mobi_sd_moe_reported_bytes_fn g_moe_reported_bytes_fn    = nullptr;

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

// Requires g_ctx_mutex to be held by caller.
static bool release_context_and_moe_locked() {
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
    if (rgb == nullptr || width <= 0 || height <= 0) {
        return;
    }
    const int64_t pixels_count = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    if (pixels_count <= 0 || pixels_count > static_cast<int64_t>(std::numeric_limits<jsize>::max()) / 3) {
        LOG_W("deliver_preview: ignoring invalid dimensions %dx%d", width, height);
        return;
    }
    std::lock_guard<std::mutex> lock(g_listener_mutex);
    if (g_progress_listener == nullptr) {
        return;
    }
    JNIEnv * env = attach_env();
    if (env == nullptr) {
        return;
    }
    const jsize n     = static_cast<jsize>(pixels_count * 3);
    jbyteArray pixels = env->NewByteArray(n);
    if (pixels != nullptr) {
        env->SetByteArrayRegion(pixels, 0, n, reinterpret_cast<const jbyte *>(rgb));
        jclass cls = env->GetObjectClass(g_progress_listener);
        if (cls != nullptr) {
            // onPreview(samplePass: Int, step: Int, width: Int, height: Int, rgb: ByteArray)
            jmethodID mid = env->GetMethodID(cls, "onPreview", "(IIII[B)V");
            if (mid != nullptr) {
                env->CallVoidMethod(g_progress_listener, mid, pass, step, width, height, pixels);
            }
            env->DeleteLocalRef(cls);
        }
        env->DeleteLocalRef(pixels);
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
    if (cls != nullptr) {
        // onStep(samplePass: Int, stage: Int, step: Int, steps: Int, elapsedMs: Double): Boolean
        jmethodID mid = env->GetMethodID(cls, "onStep", "(IIIID)Z");
        if (mid != nullptr) {
            keep_going = env->CallBooleanMethod(g_progress_listener, mid, pass, stage, step, steps, elapsed_ms) == JNI_TRUE;
        }
        env->DeleteLocalRef(cls);
    }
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

struct AndroidImagegenRuntimeSelection {
    imagegen_policy::ImagegenHexagonEnvPolicy policy;
    int32_t oppoll      = 0;
    int32_t profile     = 0;
    int32_t batch_stats = 0;
};

static int32_t parse_oppoll_override(const std::string & raw) {
    const int tri = imagegen_policy::parse_tribool_override(raw);
    if (tri >= 0) {
        return tri;
    }
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(raw.c_str(), &end, 10);
    if (errno == 0 && end != raw.c_str() && *end == '\0' && v >= 0 && v <= 10000000L) {
        return static_cast<int32_t>(v);
    }
    LOG_W("ignoring invalid debug.mobiinfer.img_oppoll='%s', keeping 0", raw.c_str());
    return 0;
}

static int32_t parse_profile_override(const std::string & raw) {
    if (raw.empty()) {
        return 0;
    }
    char * end = nullptr;
    errno = 0;
    const long v = std::strtol(raw.c_str(), &end, 10);
    if (errno == 0 && end != raw.c_str() && *end == '\0' && v >= 0 && v <= 3L) {
        return static_cast<int32_t>(v);
    }
    LOG_W("ignoring invalid debug.mobiinfer.img_profile='%s', keeping 0", raw.c_str());
    return 0;
}

// Resolves all Android imagegen Hexagon runtime options purely in memory for
// imagegen_runtime_config_v1 / imagegen_init_v2() — zero setenv/unsetenv calls.
static AndroidImagegenRuntimeSelection resolve_android_imagegen_runtime(
        const std::string & hexagon_arch,
        const std::string & prop_mbuf) {
    AndroidImagegenRuntimeSelection sel;
    const std::string prop_oppoll = mobiinfer::android_prop_get("debug.mobiinfer.img_oppoll");
    sel.policy = imagegen_policy::resolve_imagegen_hexagon_env(
            totalPhysicalRamBytes(), hexagon_arch, prop_mbuf, prop_oppoll);
    sel.oppoll = parse_oppoll_override(sel.policy.oppoll);

    const std::string img_profile = mobiinfer::android_prop_get("debug.mobiinfer.img_profile");
    sel.profile     = parse_profile_override(img_profile);
    sel.batch_stats = (sel.profile > 0) ? 1 : 0;
    return sel;
}

static imagegen_runtime_config_v1 build_android_runtime_config(
        const AndroidImagegenRuntimeSelection & sel) {
    imagegen_runtime_config_v1 cfg;
    imagegen_runtime_config_v1_init(&cfg);
    cfg.hexagon_mbuf          = sel.policy.mbuf.empty() ? nullptr : sel.policy.mbuf.c_str();
    cfg.hexagon_hostbuf       = 1;
    cfg.hexagon_conv2d        = 1;
    cfg.hexagon_parallel_load = 1;
    // Headroom on the device budget: sdcpp's generic default is 512 MB, which
    // on a 4 GiB DSP is larger than a whole DiT segment and causes per-step
    // re-upload. 64 MB keeps all Q4 DiT segments resident while preserving
    // scratch headroom; failed allocations still surface cleanly as errors.
    cfg.capacity_margin_mb    = 64;
    // Preferred TE cut stride (automatically clamped to 12 on < 3584 MiB
    // Hexagon budgets inside sdcpp's LLM text encoder).
    cfg.te_cut_stride         = 24;
    // Enables [seg] wstart/sched diagnostics without mutating process env.
    cfg.profile_segments      = 1;
    cfg.hexagon_oppoll        = sel.oppoll;
    cfg.hexagon_profile       = sel.profile;
    cfg.hexagon_batch_stats   = sel.batch_stats;
    return cfg;
}

// Shared implementation for nativeInit and nativeInitEx. Requires g_ctx_mutex held.
static jboolean init_imagegen_locked(
        const std::string & model,
        const std::string & llm,
        const std::string & vae,
        const std::string & tok,
        const std::string & conn,
        const std::string & manifest,
        uint32_t moe_mode,
        const std::string & moe_backend_str,
        uint32_t moe_backend_kind,
        int64_t moe_budget_mb,
        jint nThreads,
        const std::string & be,
        const std::string & arch,
        bool is_ext_init) {
    release_context_and_moe_locked();

    char cpu_err[256] = {0};
    if (!imagegen_check_cpu_support(cpu_err, sizeof(cpu_err))) {
        const std::string err = cpu_err[0] != '\0'
            ? std::string(cpu_err)
            : "ImageGen CPU backend requires unsupported ARM64 CPU features";
        set_last_error(err);
        crit("imagegen init blocked: %s", err.c_str());
        LOG_E("%s", err.c_str());
        return JNI_FALSE;
    }

    if (model.empty()) {
        set_last_error("diffusion model path is empty");
        LOG_E("diffusion model path is empty");
        return JNI_FALSE;
    }

    const std::string prop_mbuf = read_mbuf_prop_override();

    imagegen_params params{};
    params.diffusion_model_path    = model.c_str();
    params.llm_path                = llm.empty() ? nullptr : llm.c_str();
    params.vae_path                = vae.empty() ? nullptr : vae.c_str();
    params.tokenizer               = tok.empty() ? nullptr : tok.c_str();
    params.n_threads               = nThreads;
    params.backend                 = be.empty() ? nullptr : be.c_str();
    params.hexagon_arch            = arch.empty() ? nullptr : arch.c_str();
    params.enable_mmap             = true;
    // The encoder is released once the prompt is encoded and reloaded for the
    // next prompt: on memory-tight devices the diffusion model cannot fit
    // beside it on the DSP.
    params.release_te_after_encode = true;
    params.on_load_step            = step_trampoline;
    params.on_load_step_user_data  = nullptr;

    imagegen_moe_params moe{};
    const imagegen_moe_params * moe_ptr = nullptr;
    if (is_ext_init) {
        moe.embeddings_connectors_path = conn.empty() ? nullptr : conn.c_str();
        moe.moe_mode                   = 0u;
        if (moe_mode != SD_MOE_MODE_OFF && !manifest.empty()) {
            mobi_sd_moe_create_fn create_fn = nullptr;
            mobi_sd_moe_get_provider_fn get_prov_fn = nullptr;
            mobi_sd_moe_reported_bytes_fn rep_bytes_fn = nullptr;
            mobi_sd_moe_destroy_fn destroy_fn = nullptr;
            {
                std::lock_guard<std::mutex> lock(g_moe_mutex);
                std::string sym_err;
                if (!ensure_mobi_moe_symbols_locked(sym_err)) {
                    set_last_error(sym_err);
                    LOG_E("%s", sym_err.c_str());
                    return JNI_FALSE;
                }
                create_fn    = g_cached_create_fn;
                get_prov_fn  = g_cached_get_provider_fn;
                rep_bytes_fn = g_cached_reported_bytes_fn;
                destroy_fn   = g_cached_destroy_fn;
            }
            char err_buf[256] = {0};
            const uint64_t budget_bytes = static_cast<uint64_t>(moe_budget_mb) * 1024ull * 1024ull;
            void * sess = nullptr;
            const int32_t rc = create_fn(
                manifest.c_str(), moe_backend_kind, /*max_slots=*/16u,
                budget_bytes, /*n_threads=*/1u, &sess, err_buf, sizeof(err_buf));
            if (rc != SD_MOE_OK || !sess) {
                const std::string err_msg = err_buf[0]
                    ? std::string(err_buf)
                    : "mobi_sd_moe_create_session_v1 failed";
                set_last_error(err_msg);
                LOG_E("MoE session create failed (rc=%d): %s", rc, err_msg.c_str());
                return JNI_FALSE;
            }
            {
                std::lock_guard<std::mutex> lock(g_moe_mutex);
                g_moe_session           = sess;
                g_moe_destroy_fn        = destroy_fn;
                g_moe_reported_bytes_fn = rep_bytes_fn;
            }
            moe.moe_mode     = moe_mode;
            moe.moe_provider = get_prov_fn();
            moe.moe_session  = sess;
        }
        moe_ptr = &moe;
    }

    const AndroidImagegenRuntimeSelection rt_sel = resolve_android_imagegen_runtime(arch, prop_mbuf);
    const std::string & effective_mbuf = rt_sel.policy.mbuf;
    const imagegen_runtime_config_v1 rt_cfg = build_android_runtime_config(rt_sel);

    const bool first_backend_init = !g_backend_env_latched.load(std::memory_order_acquire);
    if (first_backend_init) {
        crit("imagegen runtime config: arch=%s ram=%lldMB MBUF=%s(%s) oppoll=%d(%s) profile=%d batch_stats=%d",
             arch.empty() ? "auto" : arch.c_str(),
             static_cast<long long>(totalPhysicalRamBytes() / imagegen_policy::kMiB),
             effective_mbuf.empty() ? "arch-default" : effective_mbuf.c_str(),
             rt_sel.policy.mbuf_overridden ? "override" : "auto",
             rt_sel.oppoll, rt_sel.policy.oppoll_overridden ? "override" : "auto",
             rt_sel.profile, rt_sel.batch_stats);
    }

    if (is_ext_init) {
        LOG_I("imagegen initEx: dit=%s te=%s vae=%s tok=%s conn=%s moeMode=%u moeBackend=%s moeBudgetMb=%lld threads=%d backend=%s arch=%s mbuf=%s",
              model.c_str(), llm.c_str(), vae.c_str(), tok.c_str(), conn.c_str(),
              moe_mode, moe_backend_str.c_str(), static_cast<long long>(moe_budget_mb),
              nThreads, be.c_str(),
              arch.empty() ? "auto" : arch.c_str(),
              effective_mbuf.empty() ? "default" : effective_mbuf.c_str());
    } else {
        LOG_I("imagegen init: dit=%s te=%s vae=%s tok=%s threads=%d backend=%s arch=%s mbuf=%s",
              model.c_str(), llm.c_str(), vae.c_str(), tok.c_str(), nThreads, be.c_str(),
              arch.empty() ? "auto" : arch.c_str(),
              effective_mbuf.empty() ? "default" : effective_mbuf.c_str());
    }

    g_ctx = imagegen_init_v2(&params, moe_ptr, &rt_cfg);
    if (g_ctx == nullptr) {
        release_context_and_moe_locked();
        set_last_error(is_ext_init ? "imagegen_init_v2 (ext) failed" : "new_sd_ctx failed");
        LOG_E("imagegen_init_v2 returned null");
        return JNI_FALSE;
    }

    if (first_backend_init) {
        const std::string env_sd_vmem = mobiinfer::android_env_get_string("SD_HEXAGON_VMEM");
        const int64_t latched_vmem = imagegen_policy::resolve_effective_vmem_bytes(arch, env_sd_vmem);
        int64_t latched_dyn = rt_sel.policy.mbuf_dyn_bytes;
        if (latched_vmem > 0 && latched_dyn > latched_vmem) {
            latched_dyn = latched_vmem;
        }
        g_latched_mbuf_dyn_bytes.store(latched_dyn, std::memory_order_release);
        g_latched_vmem_bytes.store(latched_vmem, std::memory_order_release);
        g_backend_env_latched.store(true, std::memory_order_release);
    }
    LOG_I("imagegen model version: %s (vae=%s)", imagegen_model_version(g_ctx), imagegen_vae_kind(g_ctx));
    return JNI_TRUE;
}

extern "C" {

// Authoritative kernel AT_HWCAP check executed immediately after dlopen("imagegen")
// (libimagegen.so itself is compiled as baseline armv8-a). Returns null when the
// CPU supports all ISA extensions compiled into ggml-cpu, or a diagnostic string
// explaining which required features are absent.
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeCheckCpuSupport(JNIEnv * env, jobject /*thiz*/) {
    return jni_guard::jni_catch_all_or_throw(
        env,
        [&]() -> jstring {
            char err_buf[256] = {0};
            if (imagegen_check_cpu_support(err_buf, sizeof(err_buf))) {
                return nullptr;
            }
            const std::string msg = err_buf[0] != '\0'
                ? std::string(err_buf)
                : "ImageGen CPU backend requires unsupported ARM64 CPU features";
            return newJStringFromUtf8(env, msg);
        },
        static_cast<jstring>(nullptr),
        [](const char *) {});
}

// Configure runtime paths once after loading libimagegen.so:
//   - filesDir: app private files directory for pipeline.log (no hardcoded package path)
//   - adspLibDir: app nativeLibraryDir merged idempotently into ADSP_LIBRARY_PATH
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeConfigureRuntime(
        JNIEnv * env, jobject /*thiz*/, jstring filesDir, jstring adspLibDir) {
    try {
        const std::string files_dir = jstringToStdString(env, filesDir);
        const std::string adsp_dir  = jstringToStdString(env, adspLibDir);

        if (!files_dir.empty()) {
            std::string path = files_dir;
            if (path.back() != '/') {
                path.push_back('/');
            }
            path += "pipeline.log";
            std::lock_guard<std::mutex> lock(g_log_path_mutex);
            g_pipeline_log_path = std::move(path);
        }

        const std::string merged_adsp = mobiinfer::android_ensure_adsp_library_path(adsp_dir.c_str());
        LOG_I("imagegen runtime configured: ADSP_LIBRARY_PATH=%s", merged_adsp.c_str());
    } catch (const std::exception & e) {
        LOG_E("nativeConfigureRuntime failed: %s", e.what());
    } catch (...) {
        LOG_E("nativeConfigureRuntime failed: unknown exception");
    }
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeInit(
        JNIEnv * env, jobject /*thiz*/,
        jstring diffusionModelPath, jstring llmPath, jstring vaePath,
        jstring tokenizerPath, jint nThreads, jstring backend, jstring hexagonArch) {
    try {
        const std::string model = jstringToStdString(env, diffusionModelPath);
        const std::string llm   = jstringToStdString(env, llmPath);
        const std::string vae   = jstringToStdString(env, vaePath);
        const std::string tok   = jstringToStdString(env, tokenizerPath);
        const std::string be    = jstringToStdString(env, backend);
        const std::string arch  = jstringToStdString(env, hexagonArch);

        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        return init_imagegen_locked(
            model, llm, vae, tok, "", "", 0u, "", 0u, 0,
            nThreads, be, arch, /*is_ext_init=*/false);
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        release_context_and_moe_locked();
        set_last_error(e.what());
        LOG_E("imagegen initialization failed: %s", e.what());
        return JNI_FALSE;
    } catch (...) {
        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        release_context_and_moe_locked();
        set_last_error("unknown imagegen initialization error");
        LOG_E("unknown imagegen initialization error");
        return JNI_FALSE;
    }
}

// Extended initializer supporting optional connectors (LLaDA-Image) and
// external MoE provider resolved lazily from libmobiinfer.so when moeMode != 0.
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeInitEx(
        JNIEnv * env, jobject /*thiz*/,
        jstring diffusionModelPath, jstring llmPath, jstring vaePath,
        jstring tokenizerPath, jstring connectorsPath,
        jstring moeManifestPath, jint moeMode, jstring moeBackend, jlong moeBudgetMb,
        jint nThreads, jstring backend, jstring hexagonArch) {
    try {
        const std::string conn     = jstringToStdString(env, connectorsPath);
        const std::string manifest = jstringToStdString(env, moeManifestPath);
        const std::string mbe      = jstringToStdString(env, moeBackend);

        if (moeMode < SD_MOE_MODE_OFF || moeMode > SD_MOE_MODE_REQUIRED) {
            const std::string err = "invalid moeMode: " + std::to_string(moeMode) +
                                    " (expected 0=OFF, 1=AUTO, 2=REQUIRED)";
            set_last_error(err);
            LOG_E("%s", err.c_str());
            return JNI_FALSE;
        }
        const uint32_t mode = static_cast<uint32_t>(moeMode);

        uint32_t backend_kind = 0u;
        if (!parse_moe_backend_kind(mbe, backend_kind)) {
            const std::string err = "invalid moeBackend: " + mbe +
                                    " (expected '', 'cpu', 'auto', or 'htp')";
            set_last_error(err);
            LOG_E("%s", err.c_str());
            return JNI_FALSE;
        }

        if (mode == SD_MOE_MODE_REQUIRED && manifest.empty()) {
            set_last_error("MoE mode REQUIRED requires a non-empty manifest path");
            LOG_E("MoE mode REQUIRED requires a non-empty manifest path");
            return JNI_FALSE;
        }

        if (moeBudgetMb < 0 ||
            static_cast<uint64_t>(moeBudgetMb) >
                (std::numeric_limits<uint64_t>::max() / (1024ull * 1024ull))) {
            const std::string err = "invalid moeBudgetMb: " + std::to_string(moeBudgetMb);
            set_last_error(err);
            LOG_E("%s", err.c_str());
            return JNI_FALSE;
        }

        const std::string model = jstringToStdString(env, diffusionModelPath);
        const std::string llm   = jstringToStdString(env, llmPath);
        const std::string vae   = jstringToStdString(env, vaePath);
        const std::string tok   = jstringToStdString(env, tokenizerPath);
        const std::string be    = jstringToStdString(env, backend);
        const std::string arch  = jstringToStdString(env, hexagonArch);

        const bool use_ext = !conn.empty() || (mode != SD_MOE_MODE_OFF && !manifest.empty());
        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        return init_imagegen_locked(
            model, llm, vae, tok, conn, manifest, mode, mbe, backend_kind, moeBudgetMb,
            nThreads, be, arch, use_ext);
    } catch (const std::exception & e) {
        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        release_context_and_moe_locked();
        set_last_error(e.what());
        LOG_E("imagegen extended initialization failed: %s", e.what());
        return JNI_FALSE;
    } catch (...) {
        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        release_context_and_moe_locked();
        set_last_error("unknown imagegen extended initialization error");
        LOG_E("unknown imagegen extended initialization error");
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
    try {
        if (width > 4096 || height > 4096) {
            const std::string err = "image dimensions exceed maximum 4096x4096";
            set_last_error(err);
            LOG_E("%s (%dx%d)", err.c_str(), width, height);
            return -1;
        }
        if (steps > 512) {
            const std::string err = "steps exceeds maximum 512";
            set_last_error(err);
            LOG_E("%s (%d)", err.c_str(), steps);
            return -1;
        }
        if (!std::isfinite(cfg) || cfg > 100.0f) {
            const std::string err = "invalid cfg scale";
            set_last_error(err);
            LOG_E("%s (%.2f)", err.c_str(), cfg);
            return -1;
        }

        const std::string p   = jstringToStdString(env, prompt);
        const std::string n   = jstringToStdString(env, negative);
        const std::string out = jstringToStdString(env, outPngPath);
        if (out.empty()) {
            set_last_error("output path is empty");
            return -1;
        }

        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        if (g_ctx == nullptr) {
            set_last_error("context not initialized");
            return -1;
        }

        // Whatever the model wrote ends up here: keep it bounded and one line so
        // the log stays readable (the scene description can be long).
        std::string brief = p;
        if (brief.size() > 120) {
            jni_utf8::truncate_utf8(brief, 120);
            brief += "...";
        }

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
            if (!prop_tiling.empty() && imagegen_policy::parse_tribool_override(prop_tiling) < 0) {
                LOG_W("ignoring invalid debug.mobiinfer.img_vae_tiling='%s'", prop_tiling.c_str());
            }
            if (!env_tiling.empty() && imagegen_policy::parse_tribool_override(env_tiling) < 0) {
                LOG_W("ignoring invalid IMAGEGEN_VAE_TILING='%s'", env_tiling.c_str());
            }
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
            const int64_t latched_dyn_bytes  = g_latched_mbuf_dyn_bytes.load(std::memory_order_acquire);
            const int64_t latched_vmem_bytes = g_latched_vmem_bytes.load(std::memory_order_acquire);
            // Query VAE kind per generation from the live g_ctx (never process-latched)
            // so switching between MOSS-Image (flux2) and Krea 2 (wan) in one process
            // always selects the matching VAE memory profile.
            const char * raw_vae_kind = imagegen_vae_kind(g_ctx);
            const std::string vae_kind_str = (raw_vae_kind != nullptr && *raw_vae_kind != '\0')
                                                 ? std::string(raw_vae_kind)
                                                 : std::string("unknown");
            const imagegen_policy::VaeFamily vae_family = imagegen_policy::parse_vae_family(vae_kind_str);

            const auto vae_dec = imagegen_policy::resolve_vae_tiling_policy(
                    width, height, avail, latched_dyn_bytes, latched_vmem_bytes, vae_family,
                    prop_tiling, env_tiling, tile_size_override, overlap_override);
            gp.vae_tiling       = vae_dec.enabled;
            gp.vae_tile_size    = vae_dec.tile_size;
            gp.vae_tile_overlap = vae_dec.tile_overlap;

            crit("vae tiling: %s tile_size=%d overlap=%.2f reason=%s vae=%s(%s) avail=%lldMB dyn=%lldMB vmem=%lldMB",
                 gp.vae_tiling ? "on" : "off", gp.vae_tile_size, gp.vae_tile_overlap,
                 vae_dec.reason, vae_kind_str.c_str(), imagegen_policy::vae_family_name(vae_family),
                 avail / 1048576LL,
                 static_cast<long long>(latched_dyn_bytes / imagegen_policy::kMiB),
                 static_cast<long long>(latched_vmem_bytes / imagegen_policy::kMiB));
            LOG_I("vae tiling: %s tile_size=%d overlap=%.2f reason=%s vae=%s(%s) (available %lld MB, dyn %lld MB, vmem %lld MB)",
                  gp.vae_tiling ? "on" : "off", gp.vae_tile_size, gp.vae_tile_overlap,
                  vae_dec.reason, vae_kind_str.c_str(), imagegen_policy::vae_family_name(vae_family),
                  avail / 1048576LL,
                  static_cast<long long>(latched_dyn_bytes / imagegen_policy::kMiB),
                  static_cast<long long>(latched_vmem_bytes / imagegen_policy::kMiB));
        }
        gp.on_preview           = preview_trampoline;
        gp.on_preview_user_data = nullptr;
        gp.on_step              = step_trampoline;
        gp.on_step_user_data    = nullptr;

        crit("generate start %dx%d steps=%d cfg=%.1f seed=%lld prompt=\"%.60s\"",
             width, height, steps, cfg, (long long) seed, brief.c_str());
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
            const std::string err_msg = err ? err : "generation failed";
            set_last_error(err_msg);
            LOG_E("imagegen_generate failed: %s", err_msg.c_str());
            return -1;
        }
        crit("generate done seed=%lld", (long long) used_seed);
        LOG_I("imagegen generate done: seed=%lld", (long long) used_seed);
        return static_cast<jlong>(used_seed);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        LOG_E("imagegen_generate threw: %s", e.what());
        return -1;
    } catch (...) {
        set_last_error("unknown imagegen generation error");
        LOG_E("unknown imagegen generation error");
        return -1;
    }
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeLastError(JNIEnv * env, jobject /*thiz*/) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() { return newJStringFromUtf8(env, get_last_error()); },
        [&]() { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOG_E("nativeLastError threw: %s", msg); });
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeModelVersion(JNIEnv * env, jobject /*thiz*/) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() {
            std::string version = "Unknown";
            {
                std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
                if (g_ctx != nullptr) {
                    const char * v = imagegen_model_version(g_ctx);
                    if (v != nullptr && *v != '\0') {
                        version = v;
                    }
                }
            }
            return newJStringFromUtf8(env, version);
        },
        [&]() { return jni_utf8::new_jstring(env, "Unknown"); },
        [](const char * msg) { LOG_E("nativeModelVersion threw: %s", msg); });
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeSetProgressListener(
        JNIEnv * env, jobject /*thiz*/, jobject listener) {
    jni_guard::jni_catch_all_void(
        [&]() {
            if (!env) {
                return;
            }
            std::lock_guard<std::mutex> lock(g_listener_mutex);
            if (g_progress_listener != nullptr) {
                env->DeleteGlobalRef(g_progress_listener);
                g_progress_listener = nullptr;
            }
            if (listener != nullptr) {
                g_progress_listener = env->NewGlobalRef(listener);
            }
        },
        [](const char * msg) { LOG_E("nativeSetProgressListener threw: %s", msg); });
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeFree(JNIEnv * /*env*/, jobject /*thiz*/) {
    jni_guard::jni_catch_all_void(
        [&]() {
            std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
            if (release_context_and_moe_locked()) {
                LOG_I("imagegen freed");
            }
        },
        [](const char * msg) { LOG_E("nativeFree threw: %s", msg); });
}

} // extern "C"
