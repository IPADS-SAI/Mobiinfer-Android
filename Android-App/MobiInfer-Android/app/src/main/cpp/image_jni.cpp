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
#include <vector>

#include "android_env_guard.h"
#include "android_prop_registry.h"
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

// ggml_hexagon_init() in vendored libstable-diffusion.so latches MBUF/OPPOLL/
// PROFILE once on the first successful new_sd_ctx(). Track the latched MBUF
// dynamic cap for adaptive VAE tiling; all init-time options flow through
// imagegen_runtime_config_v1 with zero process-env mutations.
static std::mutex           g_env_scope_mutex;
static std::atomic<bool>    g_backend_env_latched{false};
static std::atomic<int64_t> g_latched_mbuf_dyn_bytes{0};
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
    return mobiinfer::read_android_imagegen_init_props().mbuf;
}

struct AndroidImagegenRuntimeSelection {
    imagegen_policy::ImagegenHexagonEnvPolicy policy;
    int32_t oppoll      = 0;
    int32_t profile     = 0;
    int32_t batch_stats = 0;
    int32_t w8a8        = -1;
    int32_t hmx_i8only  = -1;
};

static int32_t parse_oppoll_override(const std::string & raw) {
    const int tri = imagegen_policy::parse_tribool_override(raw);
    if (tri >= 0) {
        return tri;
    }
    const int parsed = mobiinfer::android_prop_parse_int(raw, -1, /*allow_zero=*/true);
    if (parsed >= 0 && parsed <= 10000000) {
        return static_cast<int32_t>(parsed);
    }
    LOG_W("ignoring invalid %s='%s', keeping 0", mobiinfer::prop_keys::kImgOppoll, raw.c_str());
    return 0;
}

static int32_t parse_profile_override(const std::string & raw) {
    if (raw.empty()) {
        return 0;
    }
    const int parsed = mobiinfer::android_prop_parse_int(raw, -1, /*allow_zero=*/true);
    if (parsed >= 0 && parsed <= 3) {
        return static_cast<int32_t>(parsed);
    }
    LOG_W("ignoring invalid %s='%s', keeping 0", mobiinfer::prop_keys::kImgProfile, raw.c_str());
    return 0;
}

// Resolves all Android imagegen Hexagon runtime options purely in memory for
// imagegen_runtime_config_v1 / imagegen_init_v2() — zero setenv/unsetenv calls.
static AndroidImagegenRuntimeSelection resolve_android_imagegen_runtime(
        const std::string & hexagon_arch,
        const std::string & prop_mbuf) {
    AndroidImagegenRuntimeSelection sel;
    const auto init_props = mobiinfer::read_android_imagegen_init_props();
    sel.policy = imagegen_policy::resolve_imagegen_hexagon_env(
            totalPhysicalRamBytes(), hexagon_arch, prop_mbuf, init_props.oppoll_raw);
    sel.oppoll = parse_oppoll_override(sel.policy.oppoll);

    sel.profile     = parse_profile_override(init_props.profile_raw);
    sel.batch_stats = (sel.profile > 0) ? 1 : 0;
    if (!hexagon_arch.empty() && hexagon_arch[0] == 'v') {
        char * end = nullptr;
        const long arch_num = std::strtol(hexagon_arch.c_str() + 1, &end, 10);
        if (end != hexagon_arch.c_str() + 1 && *end == '\0' && arch_num > 0 && arch_num <= 73) {
            sel.w8a8       = 1;
            sel.hmx_i8only = 1;
        }
    }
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
    cfg.hexagon_w8a8          = sel.w8a8;
    cfg.hexagon_hmx_i8only    = sel.hmx_i8only;
    return cfg;
}

// Shared implementation for nativeInit and nativeInitEx. Requires g_ctx_mutex held.
static jboolean init_imagegen_locked(
        const std::string & model,
        const std::string & llm,
        const std::string & llm_vision,
        const std::string & t5,
        const std::string & tae,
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
        int flashAttn,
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
    params.llm_vision_path         = llm_vision.empty() ? nullptr : llm_vision.c_str();
    params.t5xxl_path              = t5.empty() ? nullptr : t5.c_str();
    params.taesd_path              = tae.empty() ? nullptr : tae.c_str();
    params.vae_path                = vae.empty() ? nullptr : vae.c_str();
    params.tokenizer               = tok.empty() ? nullptr : tok.c_str();
    params.n_threads               = nThreads;
    params.backend                 = be.empty() ? nullptr : be.c_str();
    params.hexagon_arch            = arch.empty() ? nullptr : arch.c_str();
    params.flash_attn              = flashAttn;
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
        crit("imagegen runtime config: arch=%s ram=%lldMB MBUF=%s(%s) oppoll=%d(%s) profile=%d batch_stats=%d w8a8=%d i8only=%d",
             arch.empty() ? "auto" : arch.c_str(),
             static_cast<long long>(totalPhysicalRamBytes() / imagegen_policy::kMiB),
             effective_mbuf.empty() ? "arch-default" : effective_mbuf.c_str(),
             rt_sel.policy.mbuf_overridden ? "override" : "auto",
             rt_sel.oppoll, rt_sel.policy.oppoll_overridden ? "override" : "auto",
             rt_sel.profile, rt_sel.batch_stats, rt_sel.w8a8, rt_sel.hmx_i8only);
    }

    if (is_ext_init) {
        LOG_I("imagegen initEx: dit=%s te=%s vision=%s t5=%s tae=%s vae=%s tok=%s conn=%s moeMode=%u moeBackend=%s moeBudgetMb=%lld threads=%d backend=%s arch=%s flash=%d mbuf=%s",
              model.c_str(), llm.c_str(), llm_vision.c_str(), t5.c_str(), tae.c_str(), vae.c_str(), tok.c_str(), conn.c_str(),
              moe_mode, moe_backend_str.c_str(), static_cast<long long>(moe_budget_mb),
              nThreads, be.c_str(),
              arch.empty() ? "auto" : arch.c_str(), flashAttn,
              effective_mbuf.empty() ? "default" : effective_mbuf.c_str());
    } else {
        LOG_I("imagegen init: dit=%s te=%s vision=%s t5=%s tae=%s vae=%s tok=%s threads=%d backend=%s arch=%s flash=%d mbuf=%s",
              model.c_str(), llm.c_str(), llm_vision.c_str(), t5.c_str(), tae.c_str(), vae.c_str(), tok.c_str(), nThreads, be.c_str(),
              arch.empty() ? "auto" : arch.c_str(), flashAttn,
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
        g_latched_mbuf_dyn_bytes.store(rt_sel.policy.mbuf_dyn_bytes, std::memory_order_release);
        g_backend_env_latched.store(true, std::memory_order_release);
    }
    LOG_I("imagegen model version: %s", imagegen_model_version(g_ctx));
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
        jstring diffusionModelPath, jstring llmPath, jstring llmVisionPath, jstring vaePath,
        jstring tokenizerPath, jstring t5xxlPath, jstring taesdPath, jint nThreads, jstring backend,
        jstring hexagonArch, jint flashAttn) {
    try {
        const std::string model  = jstringToStdString(env, diffusionModelPath);
        const std::string llm    = jstringToStdString(env, llmPath);
        const std::string vision = jstringToStdString(env, llmVisionPath);
        const std::string vae    = jstringToStdString(env, vaePath);
        const std::string tok    = jstringToStdString(env, tokenizerPath);
        const std::string t5     = jstringToStdString(env, t5xxlPath);
        const std::string tae    = jstringToStdString(env, taesdPath);
        const std::string be     = jstringToStdString(env, backend);
        const std::string arch   = jstringToStdString(env, hexagonArch);

        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        return init_imagegen_locked(
            model, llm, vision, t5, tae, vae, tok, "", "", 0u, "", 0u, 0,
            nThreads, be, arch, flashAttn, /*is_ext_init=*/false);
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
        jstring diffusionModelPath, jstring llmPath, jstring llmVisionPath, jstring vaePath,
        jstring tokenizerPath, jstring t5xxlPath, jstring taesdPath, jstring connectorsPath,
        jstring moeManifestPath, jint moeMode, jstring moeBackend, jlong moeBudgetMb,
        jint nThreads, jstring backend, jstring hexagonArch, jint flashAttn) {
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

        const std::string model  = jstringToStdString(env, diffusionModelPath);
        const std::string llm    = jstringToStdString(env, llmPath);
        const std::string vision = jstringToStdString(env, llmVisionPath);
        const std::string vae    = jstringToStdString(env, vaePath);
        const std::string tok    = jstringToStdString(env, tokenizerPath);
        const std::string t5     = jstringToStdString(env, t5xxlPath);
        const std::string tae    = jstringToStdString(env, taesdPath);
        const std::string be     = jstringToStdString(env, backend);
        const std::string arch   = jstringToStdString(env, hexagonArch);

        const bool use_ext = !conn.empty() || (mode != SD_MOE_MODE_OFF && !manifest.empty());
        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        return init_imagegen_locked(
            model, llm, vision, t5, tae, vae, tok, conn, manifest, mode, mbe, backend_kind, moeBudgetMb,
            nThreads, be, arch, flashAttn, use_ext);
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
static bool copyByteArray(JNIEnv * env, jbyteArray arr, std::vector<uint8_t> & out) {
    if (arr == nullptr) return false;
    const jsize n = env->GetArrayLength(arr);
    out.resize(static_cast<size_t>(n));
    if (n > 0) {
        env->GetByteArrayRegion(arr, 0, n, reinterpret_cast<jbyte *>(out.data()));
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
        jstring outPngPath) {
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
        const std::string method = jstringToStdString(env, sampleMethod);
        const std::string refArgsStr = jstringToStdString(env, refArgs);
        if (out.empty()) {
            set_last_error("output path is empty");
            return -1;
        }

        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        if (g_ctx == nullptr) {
            set_last_error("context not initialized");
            return -1;
        }

        std::string brief = p;
        if (brief.size() > 120) {
            jni_utf8::truncate_utf8(brief, 120);
            brief += "...";
        }

        imagegen_gen_params gp{};
        gp.prompt            = p.c_str();
        gp.negative_prompt   = n.empty() ? nullptr : n.c_str();
        gp.width             = width;
        gp.height            = height;
        gp.steps             = steps;
        gp.cfg_scale         = cfg;
        gp.seed              = seed;
        gp.guidance          = guidance;
        gp.sample_method     = method.empty() ? nullptr : method.c_str();
        gp.denoise_strength  = denoiseStrength;
        {
            const auto vae_props = mobiinfer::read_android_imagegen_vae_props();
            const std::string & prop_tiling = vae_props.tiling_raw;
            const std::string env_tiling  = mobiinfer::android_env_get_string("IMAGEGEN_VAE_TILING");
            if (!prop_tiling.empty() && imagegen_policy::parse_tribool_override(prop_tiling) < 0) {
                LOG_W("ignoring invalid %s='%s'", mobiinfer::prop_keys::kImgVaeTiling, prop_tiling.c_str());
            }
            if (!env_tiling.empty() && imagegen_policy::parse_tribool_override(env_tiling) < 0) {
                LOG_W("ignoring invalid IMAGEGEN_VAE_TILING='%s'", env_tiling.c_str());
            }
            int tile_size_override = vae_props.tile_size;
            if (tile_size_override <= 0) {
                tile_size_override = mobiinfer::android_env_get_int_bounded("IMAGEGEN_VAE_TILE_SIZE", 0, 64, 4096);
            }
            std::string overlap_raw = vae_props.tile_overlap_raw;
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
        if (vaeTileSize > 0) {
            gp.vae_tile_size = vaeTileSize;
            gp.vae_tiling    = true;
        }
        if (vaeTileOverlap > 0.0f && vaeTileOverlap <= 0.5f) {
            gp.vae_tile_overlap = vaeTileOverlap;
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
                set_last_error("init image size mismatch");
                LOG_E("init image size mismatch");
                return -1;
            }
            gp.init_image_rgb = initBuf.data();
            gp.init_width     = initWidth;
            gp.init_height    = initHeight;
        }
        if (maskBytes != nullptr) {
            copyByteArray(env, maskBytes, maskBuf);
            const size_t expected = static_cast<size_t>(maskWidth) * maskHeight;
            if (maskWidth <= 0 || maskHeight <= 0 || maskBuf.size() != expected) {
                set_last_error("mask size mismatch");
                LOG_E("mask size mismatch");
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
                    set_last_error("reference image dimensions missing");
                    LOG_E("reference image dimensions missing");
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
                        set_last_error("reference image size mismatch");
                        LOG_E("reference image size mismatch");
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

        crit("generate start %dx%d steps=%d cfg=%.1f guidance=%.1f seed=%lld init=%s mask=%s refs=%d prompt=\"%.60s\"",
             width, height, steps, cfg, guidance, (long long) seed,
             initRgb != nullptr ? "yes" : "no", maskBytes != nullptr ? "yes" : "no",
             gp.reference_count, brief.c_str());
        LOG_I("imagegen generate: %dx%d steps=%d cfg=%.1f seed=%lld prompt=\"%s\" -> %s",
              width, height, steps, cfg, (long long) seed, brief.c_str(), out.c_str());

        std::unique_lock<std::mutex> cut_lock(g_env_scope_mutex, std::defer_lock);
        std::optional<mobiinfer::ScopedEnvGuard> cut_env_guard;
        if (!g_cut_stride_latched.load(std::memory_order_acquire)) {
            const std::string img_cut = mobiinfer::read_android_imagegen_cut_stride_prop();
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
            outPngPath);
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
        jstring outPngPath) {
    return run_generate(
            env, prompt, negative, width, height, steps, cfg, seed,
            guidance, sampleMethod, refArgs, denoiseStrength,
            initRgb, initWidth, initHeight, maskBytes, maskWidth, maskHeight,
            refsRgb, refsWidths, refsHeights, vaeTileSize, vaeTileOverlap,
            outPngPath);
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_ImageEngine_nativeSupportsVideo(JNIEnv * /*env*/, jobject /*thiz*/) {
    try {
        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        return (g_ctx != nullptr && imagegen_supports_video(g_ctx)) ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        LOG_E("nativeSupportsVideo threw");
        return JNI_FALSE;
    }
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
        jstring outRawPath) {
    try {
        if (width > 4096 || height > 4096) {
            set_last_error("video dimensions exceed maximum 4096x4096");
            return nullptr;
        }
        if (frames <= 0 || frames > 2048) {
            set_last_error("invalid video frame count");
            return nullptr;
        }
        if (steps > 512) {
            set_last_error("steps exceeds maximum 512");
            return nullptr;
        }
        if (!std::isfinite(cfg) || cfg > 100.0f) {
            set_last_error("invalid cfg scale");
            return nullptr;
        }
        const std::string p = jstringToStdString(env, prompt);
        const std::string n = jstringToStdString(env, negative);
        const std::string method = jstringToStdString(env, sampleMethod);
        const std::string out = jstringToStdString(env, outRawPath);
        if (out.empty()) {
            set_last_error("output path is empty");
            return nullptr;
        }

        std::lock_guard<std::mutex> ctx_lock(g_ctx_mutex);
        if (g_ctx == nullptr) {
            set_last_error("context not initialized");
            return nullptr;
        }

        imagegen_video_params vp{};
        vp.prompt          = p.c_str();
        vp.negative_prompt = n.empty() ? nullptr : n.c_str();
        vp.width           = width;
        vp.height          = height;
        vp.frames          = frames;
        vp.fps             = fps;
        vp.steps           = steps;
        vp.cfg_scale       = cfg;
        vp.flow_shift      = flowShift;
        vp.seed            = seed;
        vp.sample_method   = method.empty() ? nullptr : method.c_str();
        vp.vae_tiling      = vaeTiling == JNI_TRUE;
        vp.on_step         = step_trampoline;
        vp.on_step_user_data = nullptr;
        vp.on_preview      = preview_trampoline;
        vp.on_preview_user_data = nullptr;

        crit("video generate start %dx%d frames=%d fps=%d steps=%d cfg=%.1f flow=%.1f seed=%lld prompt=\"%.60s\"",
             width, height, frames, fps, steps, cfg, flowShift, (long long) seed, p.substr(0, 120).c_str());

        imagegen_video_result vr{};
        const char * err = nullptr;
        int64_t used_seed = -1;
        const bool ok = imagegen_generate_video(g_ctx, &vp, &vr, &err, &used_seed);
        if (!ok) {
            set_last_error(err ? err : "video generation failed");
            LOG_E("imagegen_generate_video failed: %s", get_last_error().c_str());
            return nullptr;
        }

        if (vr.rgb != nullptr && vr.width > 0 && vr.height > 0 &&
            vr.rgb_size >= static_cast<size_t>(vr.width) * static_cast<size_t>(vr.height) * 3) {
            const size_t pixels = static_cast<size_t>(vr.width) * static_cast<size_t>(vr.height);
            const size_t step = pixels > 0 ? (pixels / 65536 + 1) : 1;
            double sr = 0, sg = 0, sb = 0;
            int minr = 255, maxr = 0, ming = 255, maxg = 0, minb = 255, maxb = 0;
            size_t samples = 0;
            for (size_t idx = 0; idx < pixels; idx += step) {
                const unsigned char * px = vr.rgb + idx * 3;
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
            set_last_error("cannot open output raw video file");
            imagegen_free_video_result(&vr);
            return nullptr;
        }
        const size_t expected = vr.rgb_size;
        const size_t written = fwrite(vr.rgb, 1, expected, f);
        fclose(f);
        const int out_w = vr.width, out_h = vr.height, out_frames = vr.frame_count, out_fps = vr.fps;
        imagegen_free_video_result(&vr);
        if (written != expected) {
            set_last_error("short write of raw video frames");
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
    } catch (const std::exception & e) {
        set_last_error(e.what());
        LOG_E("nativeGenerateVideo threw: %s", e.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown video generation error");
        LOG_E("unknown video generation error");
        return nullptr;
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
