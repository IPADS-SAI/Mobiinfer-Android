#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <jni.h>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <android/log.h>

#include "android_backend_policy.h"
#include "android_env_guard.h"
#include "android_openmp.h"
#include "android_prop_bridge.h"
#include "ggml-hexagon/ggml-hexagon-rpcmem-quarantine.h"
#include "hexagon_arch.h"
#include "jni_dense_helpers.h"
#include "jni_dense_session.h"
#include "jni_device_probe.h"
#include "jni_guard.h"
#include "jni_kv_snapshot.h"
#include "jni_utf8.h"
#include "llama.h"
#include "llama_shared_bridge.h"
#include "local_api_status.h"
#include "local_api_telemetry.h"
#include "log.h"
#include "logging.h"
#include "moe_config.h"
#include "moe_memory.h"
#include "moe_pressure_bridge.h"
#include "moe_runtime.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"

namespace {

using jni_guard::ScopedJniByteArrayElements;
using jni_guard::ScopedJniIntArrayElements;
using jni_guard::ScopedJniLocalRef;
using jni_guard::ScopedJniUtfChars;
using mobiinfer::DenseSession;
using mobiinfer::RuntimeBackend;
using mobiinfer::runtime_backend_code;

} // namespace

// Number of Hexagon (HTP) sessions to open, decided once at init(). Two
// sessions (layers split across HTP0 + HTP1) is the dual-NSP layout the 4.7
// tiled-expert MoE path was built for. Detected via FastRPC when possible;
// otherwise derived from the Hexagon HTP architecture (v79 dual-CDSP gets 2;
// >= v81 and legacy/unknown architectures stay at 1). Overridable with
// MOBIINFER_HTP_SESSIONS or, at lower priority, debug.mobiinfer.htp_sessions.
static int g_htp_sessions = 2;
static std::atomic<int> g_probed_fastrpc_arch{0};

static int detect_htp_sessions(std::string & soc_out) {
    soc_out = mobiinfer::android_prop_get("ro.soc.model");

    if (const int override_n = mobiinfer::android_env_get_int_bounded("MOBIINFER_HTP_SESSIONS", 0, 1, 2);
            override_n >= 1 && override_n <= 2) {
        return override_n;
    }

    int probed_arch = 0;
    const int fastrpc_sessions = mobiinfer::probe_fastrpc_nsp_domains(probed_arch);
    if (probed_arch > 0) {
        g_probed_fastrpc_arch.store(probed_arch, std::memory_order_release);
    }
    // The debug property changes only the count. Keep the probed DSP
    // architecture for backend selection even when the count is overridden.
    if (const int sessions = mobiinfer::read_android_htp_sessions_prop(); sessions > 0) {
        LOGi("HTP sessions overridden by %s=%d", mobiinfer::prop_keys::kHtpSessions, sessions);
        return sessions;
    }
    if (fastrpc_sessions > 0) {
        return fastrpc_sessions;
    }

    const int arch = mobiinfer::detect_hexagon_htp_arch_version(probed_arch, soc_out);
    return mobiinfer::default_htp_sessions_for_arch(arch);
}

static std::mutex  g_last_error_mutex;
static std::string g_last_error;
static std::string g_last_log_error;
static std::string g_last_backend_log_error;
static std::string g_soc_model;

static void clear_last_error() {
    std::lock_guard<std::mutex> lock(g_last_error_mutex);
    g_last_error.clear();
    g_last_log_error.clear();
    g_last_backend_log_error.clear();
}

static void set_last_error(const std::string & msg) {
    std::lock_guard<std::mutex> lock(g_last_error_mutex);
    g_last_error = msg;
}

static std::string format_last_error() {
    std::string primary;
    std::string backend_err;
    std::string log_err;
    std::string soc;
    {
        std::lock_guard<std::mutex> lock(g_last_error_mutex);
        primary     = g_last_error;
        backend_err = g_last_backend_log_error;
        log_err     = g_last_log_error;
        soc         = g_soc_model;
    }
    return mobiinfer::format_jni_last_error(
        primary, backend_err, log_err, soc, mobiinfer::query_hexagon_arch(), g_htp_sessions);
}

// Exposed to moe_runtime.cpp via moe_pressure_bridge.h so the MoE runtime
// picks the same HTP session count and DSP architecture as the JNI layer.
namespace mobiinfer {
int htp_session_count() {
    return g_htp_sessions;
}

int hexagon_htp_arch() {
    const int backend_arch = query_hexagon_arch();
    const int probed = backend_arch > 0
        ? backend_arch
        : g_probed_fastrpc_arch.load(std::memory_order_acquire);
    std::string soc;
    {
        std::lock_guard<std::mutex> lock(g_last_error_mutex);
        soc = g_soc_model;
    }
    if (soc.empty()) {
        soc = mobiinfer::android_prop_get("ro.soc.model");
    }
    return mobiinfer::detect_hexagon_htp_arch_version(probed, soc);
}
} // namespace mobiinfer

static std::atomic<bool> g_dma_pace_prop_override{false};

// Hexagon v73/v75 expose only ~3.34 GB of virtual address space per HTP
// session, while v79+ has a larger window. Both tight_htp_vmem() and
// low_vmem_required() key off this shared threshold.
static constexpr int kTightVmemArchThreshold = 79;

static bool tight_htp_vmem() {
    if (const int override_v = mobiinfer::android_env_leading_nonzero("MOBIINFER_TIGHT_VMEM"); override_v >= 0) {
        return override_v != 0;
    }
    const int arch = mobiinfer::query_hexagon_arch();
    if (arch <= 0) {
        LOGw("Hexagon arch unavailable; assuming a tight HTP mapping window");
        return true;
    }
    return arch < kTightVmemArchThreshold;
}

namespace mobiinfer {
bool low_vmem_required() {
    if (const int override_v = mobiinfer::android_env_leading_nonzero("MOBIINFER_LOW_VMEM"); override_v >= 0) {
        return override_v != 0;
    }

    const int arch = query_hexagon_arch();
    LOGi("Hexagon arch v%d%s", arch,
         arch > 0 && arch < kTightVmemArchThreshold ? " (low-vmem layout required)" : "");
    if (arch <= 0) {
        LOGw("Hexagon arch query returned v%d; using the conservative low-vmem layout", arch);
        return true;
    }
    return arch < kTightVmemArchThreshold;
}
} // namespace mobiinfer

static std::atomic<float>          g_sampling_temperature{mobiinfer::kSamplingTempDefault};
static std::mutex                  g_residual_proj_mtx;
static std::string                 g_residual_proj_path;
static float                       g_residual_proj_scale = 0.0f;

static bool                        g_moe = false;
static std::mutex                  g_moe_runtime_mtx;
static std::condition_variable     g_omni_borrow_cv;
static bool                        g_omni_borrowed_moe = false;
static bool                        g_omni_deferred_unload = false;
static std::atomic<bool>           g_omni_borrowed_atomic{false};
static std::unique_ptr<MoeRuntime> g_moe_runtime;
static std::string                 g_experts_path;
static std::atomic<bool>           g_elastic_resize_enabled{false};

static bool model_paths_match_for_borrow(const std::string & loaded_path,
                                         const std::string & expected_path) {
    if (loaded_path.empty() || expected_path.empty()) {
        return false;
    }
    if (loaded_path == expected_path) {
        return true;
    }
    std::error_code ec1;
    std::error_code ec2;
    if (std::filesystem::equivalent(loaded_path, expected_path, ec1) && !ec1) {
        return true;
    }
    const auto canon_loaded   = std::filesystem::weakly_canonical(loaded_path, ec1);
    const auto canon_expected = std::filesystem::weakly_canonical(expected_path, ec2);
    return !ec1 && !ec2 && canon_loaded == canon_expected;
}

static DenseSession & dense_session();

namespace mobiinfer {

bool try_acquire_shared_llm_for_omni(
        const std::string & expected_model_path,
        BorrowedLlmHandles & out,
        int32_t sidecar_headroom_mb) {
    out = {};
    if (expected_model_path.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
    if (!g_moe_runtime || g_omni_borrowed_moe || g_omni_deferred_unload) {
        return false;
    }
    if (!model_paths_match_for_borrow(g_moe_runtime->modelPath(), expected_model_path)) {
        LOGi("try_acquire_shared_llm_for_omni: path mismatch (loaded='%s', expected='%s')",
             g_moe_runtime->modelPath().c_str(), expected_model_path.c_str());
        return false;
    }
    if (!g_moe_runtime->acquireBorrowedLlm(out, sidecar_headroom_mb)) {
        return false;
    }
    g_omni_borrowed_moe = true;
    g_omni_borrowed_atomic.store(true, std::memory_order_release);
    return true;
}

void release_shared_llm_from_omni() {
    std::unique_ptr<MoeRuntime> deferred_destroy;
    {
        std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
        if (!g_omni_borrowed_moe) {
            return;
        }
        if (g_moe_runtime) {
            if (g_omni_deferred_unload) {
                deferred_destroy = std::move(g_moe_runtime);
            } else {
                g_moe_runtime->releaseBorrowedLlm();
            }
        }
        g_omni_deferred_unload = false;
        if (!deferred_destroy) {
            g_omni_borrowed_moe = false;
            g_omni_borrowed_atomic.store(false, std::memory_order_release);
            g_omni_borrow_cv.notify_all();
            return;
        }
    }
    // Tear down deferred MoeRuntime outside g_moe_runtime_mtx while keeping
    // g_omni_borrowed_atomic == true so shutdown() / load() cannot race ~MoeRuntime().
    deferred_destroy.reset();
    mobiinfer::pressure_controller().set_kv_paged(false);
    dense_session().set_is_moe(false);
    dense_session().set_minicpmv_version(0);
    {
        std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
        g_moe = false;
        g_experts_path.clear();
        g_omni_borrowed_moe = false;
        g_omni_borrowed_atomic.store(false, std::memory_order_release);
        g_omni_borrow_cv.notify_all();
    }
}

bool is_shared_llm_borrowed_by_omni() {
    return g_omni_borrowed_atomic.load(std::memory_order_acquire);
}

} // namespace mobiinfer

static std::mutex       g_backend_mu;
static int              g_registered_backends = 0;
static RuntimeBackend   g_active_backend = RuntimeBackend::CPU;
static std::string      g_backend_description = "CPU";

using kmp_set_blocktime_fn = void (*)(int);
using kmp_get_blocktime_fn = int (*)();
static kmp_set_blocktime_fn g_kmp_set_blocktime = nullptr;
static kmp_get_blocktime_fn g_kmp_get_blocktime = nullptr;
static int                  g_kmp_blocktime_default_ms = 0;
static bool                 g_kmp_blocktime_explicit_override = false;

static RuntimeBackend get_active_backend() {
    std::lock_guard<std::mutex> lk(g_backend_mu);
    return g_active_backend;
}

static void set_active_backend(RuntimeBackend backend, const std::string & desc) {
    std::lock_guard<std::mutex> lk(g_backend_mu);
    g_active_backend = backend;
    g_backend_description = desc;
}

static RuntimeBackend refresh_runtime_backend(int allowed = g_registered_backends) {
    std::lock_guard<std::mutex> lk(g_backend_mu);
    std::string desc;
    g_active_backend = mobiinfer::resolve_runtime_backend(allowed, desc);
    g_backend_description = desc;
    return g_active_backend;
}

static float get_sampling_temperature() {
    return g_sampling_temperature.load(std::memory_order_acquire);
}

static mobiinfer::ScopedOpenmpBlocktime make_cpu_openmp_blocktime_guard() {
    const bool active = (get_active_backend() == RuntimeBackend::CPU) &&
                        mobiinfer::android_openmp_can_spin(g_kmp_blocktime_explicit_override,
                                mobiinfer::android_env_get("OMP_WAIT_POLICY"));
    return mobiinfer::ScopedOpenmpBlocktime(
        active,
        mobiinfer::kAndroidCpuActiveKmpBlocktimeMs,
        g_kmp_blocktime_default_ms,
        g_kmp_set_blocktime,
        g_kmp_get_blocktime);
}

static DenseSession & dense_session() {
    static DenseSession session([]() {
        mobiinfer::DenseSessionCallbacks cb{};
        cb.clear_last_error                = &clear_last_error;
        cb.set_last_error                  = &set_last_error;
        cb.tight_htp_vmem                  = &tight_htp_vmem;
        cb.get_active_backend              = &get_active_backend;
        cb.set_active_backend              = &set_active_backend;
        cb.htp_session_count               = &mobiinfer::htp_session_count;
        cb.get_sampling_temperature        = &get_sampling_temperature;
        cb.make_cpu_openmp_blocktime_guard = &make_cpu_openmp_blocktime_guard;
        return cb;
    }());
    return session;
}

static std::atomic<bool> g_htp_load_rejected{false};

static void llama_jni_log_callback(enum ggml_log_level level, const char * text, void * user) {
    mobiinfer::htp_probe_log_raw_if_prefixed(text);
    if (level == GGML_LOG_LEVEL_ERROR && text && *text) {
        if (std::strstr(text, "ggml-hex:") && std::strstr(text, "failed to open session") &&
            std::strstr(text, "0x80000406")) {
            g_htp_load_rejected.store(true);
        }
        std::string line(text);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
            line.pop_back();
        }
        if (!line.empty()) {
            jni_utf8::truncate_utf8(line, 256);
            const bool is_backend_root =
                line.find("ggml_vulkan:") != std::string::npos ||
                line.find("ggml-hex:") != std::string::npos;
            std::lock_guard<std::mutex> lock(g_last_error_mutex);
            if (is_backend_root && g_last_backend_log_error.empty()) {
                g_last_backend_log_error = line;
            }
            g_last_log_error = std::move(line);
        }
    }
    if (user) {
        common_log_default_callback(level, text, nullptr);
    } else {
        minicpm_android_log_callback(level, text, nullptr);
    }
}

static void notify_prefill_progress(
        JNIEnv *env,
        jobject thiz,
        int32_t processed,
        int32_t total,
        int32_t cache,
        int64_t time_ms) {
    if (!env || !thiz || total <= 0) {
        return;
    }
    static std::atomic<jmethodID> cached_mid{nullptr};
    static std::atomic<bool> lookup_warned{false};
    jmethodID mid = cached_mid.load(std::memory_order_acquire);
    if (!mid) {
        jclass cls = env->GetObjectClass(thiz);
        if (cls) {
            mid = env->GetMethodID(cls, "onPrefillProgressFromNative", "(IIIJ)V");
            env->DeleteLocalRef(cls);
            if (mid) {
                cached_mid.store(mid, std::memory_order_release);
            } else {
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                }
                if (!lookup_warned.exchange(true, std::memory_order_relaxed)) {
                    LOGw("notify_prefill_progress: failed to resolve LlamaEngine.onPrefillProgressFromNative(IIIJ)V");
                }
            }
        }
    }
    if (!mid) {
        return;
    }
    env->CallVoidMethod(thiz, mid, (jint) processed, (jint) total, (jint) cache, (jlong) time_ms);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}

static void throw_illegal_state(JNIEnv * env, const std::string & message) {
    if (!env || env->ExceptionCheck()) {
        return;
    }
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls) {
        env->ThrowNew(cls, message.c_str());
        env->DeleteLocalRef(cls);
    }
}

// A deferred Omni release is safe for shutdown but cannot authorize an immediate reload.
static bool unload_native_state() {
    {
        std::lock_guard<std::mutex> lock(g_residual_proj_mtx);
        g_residual_proj_path.clear();
        g_residual_proj_scale = 0.0f;
    }
    std::unique_ptr<MoeRuntime> runtime_to_destroy;
    {
        std::unique_lock<std::mutex> lock(g_moe_runtime_mtx);
        if (g_omni_borrowed_moe) {
            LOGw("unload_native_state: waiting for active Omni LLM lease to release");
            const bool released = g_omni_borrow_cv.wait_for(
                lock, std::chrono::milliseconds(2500), [] { return !g_omni_borrowed_moe; });
            if (!released) {
                LOGw("unload_native_state: Omni lease still active after 2500ms; deferring MoeRuntime teardown until Omni releases");
                g_omni_deferred_unload = true;
                return false;
            }
        }
        g_omni_deferred_unload = false;
        runtime_to_destroy = std::move(g_moe_runtime);
    }
    if (runtime_to_destroy) {
        runtime_to_destroy.reset();
        mobiinfer::pressure_controller().set_kv_paged(false);
        g_moe = false;
        dense_session().set_is_moe(false);
        dense_session().set_minicpmv_version(0);
        g_experts_path.clear();
        return true;
    }
    dense_session().unload();
    g_moe = false;
    g_experts_path.clear();
    return true;
}

static int apply_system_prompt(JNIEnv * env, jstring jsystem_prompt, bool keep_state) {
    clear_last_error();
    ScopedJniUtfChars text(env, jsystem_prompt);
    if (!text) {
        return 1;
    }
    const std::string prompt_str = text.str();
    text.release();
    if (g_moe_runtime) {
        try {
            g_moe_runtime->setSystemPrompt(prompt_str);
            return 0;
        } catch (const std::exception & e) {
            LOGe("%s: MoE setSystemPrompt failed: %s", __func__, e.what());
            return 2;
        }
    }
    return dense_session().apply_system_prompt(prompt_str, keep_state);
}

// ===========================================================================
// JNI Exports (all 58 Java_com_mobiinfer_demo_* symbols preserved verbatim)
// ===========================================================================

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_resetPerformanceStatsNative(
        JNIEnv *, jobject) {
    jni_guard::jni_catch_all_void(
        []() {
            if (g_moe_runtime) {
                g_moe_runtime->resetPerformanceStats();
            }
            dense_session().reset_performance_stats();
        },
        [](const char * msg) { LOGe("resetPerformanceStatsNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jdoubleArray JNICALL
Java_com_mobiinfer_demo_LlamaEngine_readPerformanceStatsNative(
        JNIEnv *env, jobject) {
    return jni_guard::jni_catch_all(
        [&]() -> jdoubleArray {
            double values[5] = {0.0, 0.0, 0.0, 0.0, -1.0};
            if (g_moe_runtime) {
                const auto perf = g_moe_runtime->performanceStats();
                for (int i = 0; i < 5; ++i) values[i] = perf[i];
            } else {
                dense_session().read_performance_stats(values);
            }
            if (!env) return nullptr;
            jdoubleArray result = env->NewDoubleArray(5);
            if (result) {
                env->SetDoubleArrayRegion(result, 0, 5, values);
            }
            return result;
        },
        static_cast<jdoubleArray>(nullptr),
        [](const char * msg) { LOGe("readPerformanceStatsNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_LlamaEngine_consumeHtpLoadRejection(JNIEnv *, jobject) {
    return jni_guard::jni_catch_all(
        []() -> jboolean {
            return g_htp_load_rejected.exchange(false) ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOGe("consumeHtpLoadRejection threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_init(JNIEnv *env, jobject /*unused*/, jstring nativeLibDir, jboolean allowHtp, jstring probePath) {
    g_htp_load_rejected.store(false);
    llama_log_set(llama_jni_log_callback, nullptr);
    mtmd_helper_log_set(llama_jni_log_callback, nullptr);

    try {
        ScopedJniUtfChars native_path(env, nativeLibDir);
        if (!native_path) return;
        const std::string backend_path = native_path.str();
        native_path.release();
        std::string probe_path_str;
        if (probePath != nullptr) {
            ScopedJniUtfChars probe_chars(env, probePath);
            if (!probe_chars) {
                if (env->ExceptionCheck()) return;
            } else if (probe_chars.c_str()[0] != '\0') {
                probe_path_str = probe_chars.str();
            }
        }
        const int allowed = mobiinfer::android_restrict_backends(
                mobiinfer::kProbeVulkan | (allowHtp == JNI_TRUE ? mobiinfer::kProbeHtp : 0));
        if (allowed < 0) throw std::runtime_error("Could not restrict backend registration");
        g_registered_backends = allowed;
        const bool allow_htp = (allowed & mobiinfer::kProbeHtp) != 0;
        const char * probe_path = probe_path_str.empty() ? nullptr : probe_path_str.c_str();
        const auto * path_to_backend = backend_path.c_str();
        LOGi("Loading backends from %s", path_to_backend);
        const std::string merged_adsp = mobiinfer::android_ensure_adsp_library_path(path_to_backend);
        LOGi("ADSP_LIBRARY_PATH=%s", merged_adsp.c_str());
        mobiinfer::ScopedHtpProbeFile htp_probe_guard(allow_htp ? probe_path : nullptr);

        std::string soc_model;
        if (allow_htp) {
            mobiinfer::htp_probe_log_detect_sessions_begin();
            g_htp_sessions = detect_htp_sessions(soc_model);
            mobiinfer::htp_probe_log_detect_sessions_done(g_htp_sessions);
        } else {
            soc_model = mobiinfer::android_prop_get("ro.soc.model");
            g_probed_fastrpc_arch.store(0, std::memory_order_release);
            g_htp_sessions = 0;
            LOGi("HTP disabled (chipset policy or crash-guard fallback); using Vulkan GPU / CPU");
        }
        {
            std::lock_guard<std::mutex> lock(g_last_error_mutex);
            g_soc_model = soc_model;
        }
        mobiinfer::android_set_or_unset_env("GGML_HEXAGON_DEVICES", true, g_htp_sessions > 1 ? "2" : "1");
        const int detected_arch = mobiinfer::detect_hexagon_htp_arch_version(
                g_probed_fastrpc_arch.load(std::memory_order_acquire), soc_model);
        LOGi("HTP sessions: %d (arch=v%d, ro.soc.model=%s)", g_htp_sessions, detected_arch, soc_model.c_str());

        const std::string kmp_affinity = mobiinfer::android_apply_kmp_affinity_init_value(
                mobiinfer::read_android_kmp_affinity_prop());
        LOGi("OpenMP affinity: KMP_AFFINITY=%s", kmp_affinity.c_str());
        const auto kmp_pol = mobiinfer::android_apply_kmp_blocktime_init_value(
                mobiinfer::read_android_kmp_blocktime_prop());
        g_kmp_blocktime_default_ms = kmp_pol.blocktime_ms;
        g_kmp_blocktime_explicit_override = kmp_pol.explicit_override;
        g_kmp_set_blocktime = reinterpret_cast<kmp_set_blocktime_fn>(
                dlsym(RTLD_DEFAULT, "kmp_set_blocktime"));
        g_kmp_get_blocktime = reinterpret_cast<kmp_get_blocktime_fn>(
                dlsym(RTLD_DEFAULT, "kmp_get_blocktime"));
        if (g_kmp_set_blocktime) {
            g_kmp_set_blocktime(kmp_pol.blocktime_ms);
        }
        LOGi("OpenMP wait: KMP_BLOCKTIME=%s passive=%d override=%d",
             kmp_pol.blocktime_env.c_str(),
             kmp_pol.set_passive_wait_policy ? 1 : 0,
             kmp_pol.explicit_override ? 1 : 0);

        const auto init_bridge = mobiinfer::apply_jni_init_env_and_props(
                mobiinfer::pressure_controller().get_files_dir(),
                mobiinfer::read_total_physical_ram_bytes(),
            static_cast<int64_t>(mobiinfer::kRamTier12GbBytes));
        g_dma_pace_prop_override.store(init_bridge.dma_pace_pinned, std::memory_order_release);
        if (init_bridge.htp_profile) {
            common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
            static int profiling_log;
            llama_log_set(llama_jni_log_callback, &profiling_log);
            LOGi("HTP profiling enabled; detailed records use runtime.log");
        }
        const char * adsp_lib_path = mobiinfer::android_env_get("ADSP_LIBRARY_PATH");
        LOGi("ADSP_LIBRARY_PATH=%s", adsp_lib_path ? adsp_lib_path : "(null)");
        ggml_backend_load_all_from_path(path_to_backend);

        if (ggml_backend_reg_count() == 0) {
            LOGw("%s: No backends loaded from path, trying ggml_backend_load_all()", __func__);
            ggml_backend_load_all();
        }

        LOGi("%s: Backend count: %zu", __func__, ggml_backend_reg_count());

        const int q4_backend_gdn = mobiinfer::query_hexagon_gdn_select();
        if (q4_backend_gdn >= 0) {
            LOGi("Qwen4 GDN select: backend parsed=%d expected=%d%s",
                 q4_backend_gdn, init_bridge.q4_gdn_effective,
                 q4_backend_gdn == init_bridge.q4_gdn_effective ? " (match)" : " (MISMATCH)");
        } else {
            LOGw("Qwen4 GDN select: backend query unavailable (%d)", q4_backend_gdn);
        }

        llama_backend_init();
        const size_t dev_count = ggml_backend_dev_count();
        for (size_t i = 0; i < dev_count; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!dev) continue;
            size_t free_mem = 0, total_mem = 0;
            ggml_backend_dev_memory(dev, &free_mem, &total_mem);
            LOGi("ggml device[%zu]: name=%s desc=%s type=%d free=%.0fMiB total=%.0fMiB",
                 i, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                 (int) ggml_backend_dev_type(dev),
                 free_mem / (1024.0 * 1024.0), total_mem / (1024.0 * 1024.0));
        }
        const RuntimeBackend resolved = refresh_runtime_backend();
        htp_probe_guard.finish(runtime_backend_code(resolved));
        LOGi("Active runtime backend: %s (%s)",
             runtime_backend_code(resolved), g_backend_description.c_str());
        LOGi("Backend initiated; Log handler set.");
    } catch (const std::exception & e) {
        LOGe("Backend initialization failed: %s", e.what());
        jni_guard::safe_throw_runtime_exception(env, e.what());
    } catch (...) {
        LOGe("Backend initialization failed: unknown exception");
        jni_guard::safe_throw_runtime_exception(env, "Unknown backend initialization error");
    }
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeGetActiveBackend(JNIEnv *env, jobject) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() {
            if (!dense_session().has_model() && !g_moe_runtime) {
                refresh_runtime_backend();
            }
            std::lock_guard<std::mutex> lk(g_backend_mu);
            return jni_utf8::new_jstring(env, runtime_backend_code(g_active_backend));
        },
        [&]() { return jni_utf8::new_jstring(env, "CPU"); },
        [](const char * msg) { LOGe("nativeGetActiveBackend threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeGetBackendDescription(JNIEnv *env, jobject) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() {
            if (!dense_session().has_model() && !g_moe_runtime) {
                refresh_runtime_backend();
            }
            std::lock_guard<std::mutex> lk(g_backend_mu);
            return jni_utf8::new_jstring(env, g_backend_description);
        },
        [&]() { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOGe("nativeGetBackendDescription threw: %s", msg); });
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeIsLowVmem(JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jboolean {
            if (!dense_session().has_model() && !g_moe_runtime) {
                refresh_runtime_backend();
            }
            if (get_active_backend() != RuntimeBackend::NPU_HEXAGON) {
                return JNI_FALSE;
            }
            return mobiinfer::low_vmem_required() ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOGe("nativeIsLowVmem threw: %s", msg); });
}

// Release the borrowed JNI characters before any listener startup or shutdown.
// A conversion failure must not implicitly select no-auth mode.
static std::optional<mobiinfer::LocalApiKeyVerifier> local_api_key_verifier(JNIEnv * env, jstring key) {
    if (key == nullptr) return mobiinfer::LocalApiKeyVerifier{};
    ScopedJniUtfChars chars(env, key);
    if (!chars) return std::nullopt;
    return mobiinfer::LocalApiKeyVerifier(chars.c_str());
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_startLocalApiNative(JNIEnv * env, jobject, jint port, jstring key) {
    return jni_guard::jni_catch_all(
        [&]() -> jint {
            if (!g_moe_runtime) return -1;
            const auto verifier = local_api_key_verifier(env, key);
            if (!verifier) return 0;
            return g_moe_runtime->startLocalApi(static_cast<int>(port), *verifier);
        },
        static_cast<jint>(0),
        [](const char * msg) { LOGe("Cannot start local API: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_startLocalApiWithHostNative(
        JNIEnv * env, jobject, jstring host, jint port, jstring key) {
    return jni_guard::jni_catch_all(
        [&]() -> jint {
            if (!g_moe_runtime) return -1;
            std::string bind_host = MoeRuntime::kLocalApiLoopbackHost;
            if (host != nullptr) {
                ScopedJniUtfChars host_chars(env, host);
                if (!host_chars) return 0;
                bind_host = host_chars.str();
            }
            if (!MoeRuntime::isValidLocalApiBindHost(bind_host)) {
                LOGw("Rejecting unsupported local API bind host: '%s'", bind_host.c_str());
                return -3;
            }
            const auto verifier = local_api_key_verifier(env, key);
            if (!verifier) return 0;
            return g_moe_runtime->startLocalApi(static_cast<int>(port), *verifier, bind_host);
        },
        static_cast<jint>(0),
        [port](const char * msg) {
            LOGe("Cannot start local API on port %d: %s", static_cast<int>(port), msg);
        });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_rebindLocalApiNative(
        JNIEnv * env, jobject, jstring host, jint port, jstring key) {
    return jni_guard::jni_catch_all(
        [&]() -> jint {
            if (!g_moe_runtime) return -1;
            std::string bind_host = MoeRuntime::kLocalApiLoopbackHost;
            if (host != nullptr) {
                ScopedJniUtfChars host_chars(env, host);
                if (!host_chars) return 0;
                bind_host = host_chars.str();
            }
            if (!MoeRuntime::isValidLocalApiBindHost(bind_host)) {
                LOGw("Rejecting unsupported local API bind host: '%s'", bind_host.c_str());
                return -3;
            }
            const auto verifier = local_api_key_verifier(env, key);
            if (!verifier) return 0;
            return g_moe_runtime->rebindLocalApi(bind_host, static_cast<int>(port), *verifier);
        },
        static_cast<jint>(0),
        [port](const char * msg) {
            LOGe("Cannot rebind local API on port %d: %s", static_cast<int>(port), msg);
        });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_localApiPortNative(JNIEnv *, jobject) {
    return jni_guard::jni_catch_all(
        []() -> jint { return g_moe_runtime ? g_moe_runtime->localApiPort() : 0; },
        static_cast<jint>(0),
        [](const char * msg) { LOGe("localApiPortNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_localApiBindHostNative(JNIEnv * env, jobject) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() {
            const std::string host = g_moe_runtime ? g_moe_runtime->localApiBindHost() : "";
            return jni_utf8::new_jstring(env, host);
        },
        [&]() { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOGe("localApiBindHostNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_localApiInternalTokenNative(JNIEnv * env, jobject) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() {
            const std::string token = g_moe_runtime ? g_moe_runtime->localApiInternalToken() : "";
            return jni_utf8::new_jstring(env, token);
        },
        [&]() { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOGe("localApiInternalTokenNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_stopLocalApiNative(JNIEnv *, jobject) {
    jni_guard::jni_catch_all_void(
        []() {
            if (g_moe_runtime) g_moe_runtime->stopLocalApi();
        },
        [](const char * msg) { LOGe("stopLocalApiNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_getLocalApiTelemetryJsonNative(JNIEnv * env, jobject) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() {
            const int64_t mem_avail_mb = mobiinfer::read_proc_mem_available_mb();
            std::string json;
            {
                std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
                if (g_moe_runtime) {
                    json = g_moe_runtime->localApiTelemetryJson(mem_avail_mb);
                } else {
                    mobiinfer::LocalApiTelemetryContext empty_ctx;
                    empty_ctx.mem_available_mb = mem_avail_mb;
                    mobiinfer::LocalApiTelemetry empty_tel;
                    json = empty_tel.to_json(empty_ctx);
                }
            }
            return jni_utf8::new_jstring(env, json);
        },
        [&]() { return jni_utf8::new_jstring(env, "{}"); },
        [](const char * msg) { LOGe("getLocalApiTelemetryJsonNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_resetLocalApiTelemetryNative(JNIEnv *, jobject) {
    jni_guard::jni_catch_all_void(
        []() {
            std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
            if (g_moe_runtime) {
                g_moe_runtime->resetLocalApiTelemetry();
            }
        },
        [](const char * msg) { LOGe("resetLocalApiTelemetryNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_lastErrorNative(JNIEnv *env, jobject /*unused*/) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() { return jni_utf8::new_jstring(env, format_last_error()); },
        [&]() { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOGe("lastErrorNative threw: %s", msg); });
}

static ggml_hexagon_rpcmem_quarantine_snapshot query_hexagon_rpcmem_quarantine(
        bool settle_quiescent_fatal) {
    const void * anchor = nullptr;
    if (const ggml_backend_reg_t reg = ggml_backend_reg_by_name("HTP")) {
        anchor = ggml_backend_reg_get_proc_address(reg, "ggml_hexagon_get_dma_pace_mode");
        if (!anchor) {
            anchor = reinterpret_cast<const void *>(reg);
        }
    }
    return ggml_hexagon_query_rpcmem_quarantine_dl(anchor, settle_quiescent_fatal);
}

static std::string format_hexagon_quarantine_reload_error(
        const ggml_hexagon_rpcmem_quarantine_snapshot & snap) {
    char buf[256];
    if (snap.bytes > 0) {
        const double mib = static_cast<double>(snap.bytes) / (1024.0 * 1024.0);
        std::snprintf(
                buf, sizeof(buf),
                "Hexagon DSP permanently quarantined %.1f MiB (%llu blocks) of shared memory after a fatal DSP error; "
                "restart the app before reloading a model.",
                mib, static_cast<unsigned long long>(snap.count));
    } else {
        std::snprintf(
                buf, sizeof(buf),
                "Hexagon DSP entered an unrecoverable shared-memory quarantine state after a fatal DSP error; "
                "restart the app before reloading a model.");
    }
    return std::string(buf);
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_load(JNIEnv *env, jobject, jstring jmodel_path,
                                         jstring jexperts_path, jint memory_budget_mb, jint context_size,
                                         jint requested_backend) {
try {
    g_htp_load_rejected.store(false);
    clear_last_error();
    const auto pre_unload_quarantine = query_hexagon_rpcmem_quarantine(/*settle_quiescent_fatal=*/true);
    if (ggml_hexagon_rpcmem_quarantine_should_block_reload(pre_unload_quarantine)) {
        const std::string msg = format_hexagon_quarantine_reload_error(pre_unload_quarantine);
        LOGe("%s: %s", __func__, msg.c_str());
        set_last_error(msg);
        return 5;
    }
    const int candidates = mobiinfer::android_model_backends(g_registered_backends, requested_backend);
    if (candidates < 0) {
        set_last_error("Invalid model backend");
        return 3;
    }
    auto & dense = dense_session();
    if (g_moe_runtime || dense.has_loaded_state()) {
        LOGw("%s: cleaning up stale native state before loading new model", __func__);
        if (!unload_native_state() || mobiinfer::is_shared_llm_borrowed_by_omni()) {
            set_last_error("Resident LLM is currently in use by Omni voice session");
            return 1;
        }
        const auto post_unload_quarantine = query_hexagon_rpcmem_quarantine(/*settle_quiescent_fatal=*/true);
        if (ggml_hexagon_rpcmem_quarantine_should_block_reload(post_unload_quarantine)) {
            const std::string msg = format_hexagon_quarantine_reload_error(post_unload_quarantine);
            LOGe("%s: %s", __func__, msg.c_str());
            set_last_error(msg);
            return 5;
        }
    }
    RuntimeBackend active_backend = refresh_runtime_backend(candidates);
    const bool tight_vmem = (active_backend == RuntimeBackend::NPU_HEXAGON) && tight_htp_vmem();
    g_experts_path.clear();
    bool kotlin_dense_sf_opt_in = false;
    if (jexperts_path != nullptr) {
        ScopedJniUtfChars path(env, jexperts_path);
        if (!path) {
            set_last_error("Invalid MoE experts path");
            return 1;
        }
        try {
            g_experts_path = path.str();
        } catch (const std::exception & e) {
            set_last_error(std::string("Cannot copy MoE experts path: ") + e.what());
            return 1;
        }
        path.release();
        if (g_experts_path.empty()) {
            kotlin_dense_sf_opt_in = true;
        }
    }
    g_moe = !g_experts_path.empty();
    dense.set_is_moe(g_moe);
    const bool dense_server_first = !g_moe && mobiinfer::resolve_dense_server_first_enabled(
        kotlin_dense_sf_opt_in,
        mobiinfer::read_android_dense_server_first_prop());

    int requested_ctx = context_size > 0
        ? static_cast<int>(context_size)
        : (g_moe ? kDefaultContextSize : DenseSession::kDefaultContextSize);
    if (!g_moe && tight_vmem && requested_ctx > DenseSession::kTightVmemContextSize) {
        LOGw("%s: clamping dense n_ctx=%d -> %d on tight-VMEM Hexagon device",
             __func__, requested_ctx, DenseSession::kTightVmemContextSize);
        requested_ctx = DenseSession::kTightVmemContextSize;
    }
    dense.set_requested_context_size(requested_ctx);
    const int batch_size = g_moe ? 8 : (tight_vmem ? DenseSession::kTightVmemBatchSize : DenseSession::kDefaultBatchSize);
    dense.set_batch_size(batch_size);
    LOGi("Runtime backend=%s (%s) tight_vmem=%d arch=v%d n_batch=%d n_ctx=%d moe_bundle=%d dense_sf=%d",
         runtime_backend_code(active_backend), g_backend_description.c_str(),
         tight_vmem ? 1 : 0, mobiinfer::query_hexagon_arch(), batch_size,
         requested_ctx, g_moe ? 1 : 0, dense_server_first ? 1 : 0);
    dense.set_minicpmv_version(0);

    if (g_moe && active_backend != RuntimeBackend::NPU_HEXAGON) {
        const std::string msg = std::string("HTP tiled expert bundle cannot run on backend ") +
            runtime_backend_code(active_backend) + "; switch to standard un-tiled GGUF";
        LOGe("%s", msg.c_str());
        set_last_error(msg);
        return 3;
    }

    if (g_moe) {
        LOGi("MoE expert bundle: %s; using MoE runtime", g_experts_path.c_str());
    } else {
        mobiinfer::android_set_or_unset_env("LLAMA_MOE_HTP_PACKED_DIR", false, nullptr);
    }

    ScopedJniUtfChars model_path_utf(env, jmodel_path);
    if (!model_path_utf) {
        set_last_error("Invalid model path");
        return 1;
    }
    const std::string model_path = model_path_utf.str();
    model_path_utf.release();
    LOGi("%s: Loading model from: \n%s\n", __func__, model_path.c_str());

    FILE * f = fopen(model_path.c_str(), "rb");
    if (!f) {
        LOGe("%s: Cannot open model file! Permission denied or file not found: %s", __func__, model_path.c_str());
        set_last_error(std::string("Cannot open model file: ") + model_path);
        return 1;
    }
    fseeko(f, 0, SEEK_END);
    const int64_t file_size = static_cast<int64_t>(ftello(f));
    fclose(f);
    LOGi("%s: Model file size: %lld bytes (%.2f GB)",
         __func__, (long long) file_size, file_size / (1024.0 * 1024.0 * 1024.0));

    mobiinfer::BackendLoadPlan plan{};
    const int plan_rc = dense.build_backend_load_plan(
        model_path, !g_moe && !dense_server_first, file_size, g_moe, active_backend, plan);
    if (plan_rc != 0) {
        return plan_rc;
    }
    active_backend = plan.active_backend;

    if (g_moe || dense_server_first) {
        try {
            DenseRuntimeOptions dense_opts{};
            if (dense_server_first) {
                dense_opts.backend_code = mobiinfer::normalize_dense_backend_code(
                    runtime_backend_code(active_backend));
                dense_opts.n_gpu_layers = plan.model_params.n_gpu_layers;
                dense_opts.no_host      = plan.model_params.no_host;
                dense_opts.pure_mmap    = (plan.model_params.load_mode == LLAMA_LOAD_MODE_MMAP);
                dense_opts.tight_vmem   = tight_vmem;
                LOGi("Dense Server-First opt-in active: routing dense model through embedded server_context (backend=%s, ngl=%d)",
                     dense_opts.backend_code.c_str(), dense_opts.n_gpu_layers);
            }
            auto runtime = std::make_unique<MoeRuntime>(
                model_path.c_str(), g_experts_path, memory_budget_mb, dense.requested_context_size(),
                dense.image_min_tokens(), dense.image_max_tokens(),
                g_moe && g_elastic_resize_enabled.load(std::memory_order_acquire),
                std::move(dense_opts));
            runtime->setSamplingTemperature(get_sampling_temperature());
            {
                std::string rp_path;
                float rp_scale = 0.0f;
                {
                    std::lock_guard<std::mutex> lock(g_residual_proj_mtx);
                    rp_path = g_residual_proj_path;
                    rp_scale = g_residual_proj_scale;
                }
                if (rp_scale > 0.0f && !rp_path.empty()) {
                    runtime->setResidualProjection(rp_path, rp_scale);
                }
            }
            mobiinfer::attach_session_kv_snapshots(*runtime);
            {
                std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
                g_moe_runtime = std::move(runtime);
            }
        } catch (const std::exception & e) {
            LOGe("MoE runtime: configuration failed: %s", e.what());
            set_last_error(std::string("MoE configuration failed: ") + e.what());
            return 4;
        } catch (...) {
            LOGe("MoE runtime: configuration failed: unknown native error");
            set_last_error("MoE configuration failed: unknown native error");
            return 4;
        }
        return 0;
    }

    return dense.load_direct_model(model_path, plan);
} catch (const std::exception & e) {
    set_last_error(e.what());
    LOGe("%s: unhandled exception: %s", __func__, e.what());
    return 1;
} catch (...) {
    set_last_error("Unknown native error during model load");
    LOGe("%s: unhandled unknown exception", __func__);
    return 1;
}
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_loadMmproj(JNIEnv *env, jobject,
                                               jstring jmmproj_path,
                                               jint jimage_max_slice_nums) {
try {
    clear_last_error();
    ScopedJniUtfChars path(env, jmmproj_path);
    if (!path) {
        set_last_error("Invalid mmproj path");
        return 1;
    }
    const std::string mmproj_path = path.str();
    path.release();
    if (g_moe_runtime) {
        try {
            dense_session().set_image_max_slice_nums(static_cast<int>(jimage_max_slice_nums));
            g_moe_runtime->setVisionPath(mmproj_path.c_str());
            g_moe_runtime->setImageMaxSliceNums(static_cast<int>(jimage_max_slice_nums));
        } catch (const std::exception & e) {
            LOGe("MoE vision configuration failed: %s", e.what());
            set_last_error(std::string("MoE vision configuration failed: ") + e.what());
            return 1;
        } catch (...) {
            LOGe("MoE vision configuration failed: unknown native error");
            set_last_error("MoE vision configuration failed: unknown native error");
            return 1;
        }
        return 0;
    }
    return dense_session().load_mmproj(mmproj_path, static_cast<int>(jimage_max_slice_nums));
} catch (const std::exception & e) {
    set_last_error(e.what());
    LOGe("%s: unhandled exception: %s", __func__, e.what());
    return 1;
} catch (...) {
    set_last_error("Unknown native error during mmproj load");
    LOGe("%s: unhandled unknown exception", __func__);
    return 1;
}
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_getMinicpmvVersionNative(JNIEnv * /*env*/, jobject) {
    return jni_guard::jni_catch_all(
        []() -> jint { return static_cast<jint>(dense_session().minicpmv_version()); },
        static_cast<jint>(0),
        [](const char * msg) { LOGe("getMinicpmvVersionNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setMinicpmvVersionNative(JNIEnv * /*env*/, jobject, jint jversion) {
    jni_guard::jni_catch_all_void(
        [jversion]() { dense_session().set_minicpmv_version(static_cast<int>(jversion)); },
        [](const char * msg) { LOGe("setMinicpmvVersionNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setImageMaxSliceNumsNative(JNIEnv * /*env*/, jobject, jint jn) {
    jni_guard::jni_catch_all_void(
        [jn]() {
            const int n = static_cast<int>(jn);
            dense_session().set_image_max_slice_nums(n);
            std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
            if (g_moe_runtime) {
                g_moe_runtime->setImageMaxSliceNums(n);
            }
        },
        [](const char * msg) { LOGe("setImageMaxSliceNumsNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setEnableThinkingNative(JNIEnv * /*env*/, jobject, jboolean jenable) {
    jni_guard::jni_catch_all_void(
        [jenable]() {
            const bool enable = (jenable != JNI_FALSE);
            dense_session().set_enable_thinking(enable);
            if (g_moe_runtime) g_moe_runtime->setThinking(enable);
            LOGi("setEnableThinkingNative: enable_thinking=%d", enable ? 1 : 0);
        },
        [](const char * msg) { LOGe("setEnableThinkingNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setSamplingTemperatureNative(JNIEnv * /*env*/, jobject, jfloat jtemp) {
    jni_guard::jni_catch_all_void(
        [jtemp]() {
            const float sanitized = mobiinfer::sanitize_ui_sampling_temperature(static_cast<float>(jtemp));
            g_sampling_temperature.store(sanitized, std::memory_order_release);
            LOGi("setSamplingTemperatureNative: sampling_temperature=%.1f", static_cast<double>(sanitized));
        },
        [](const char * msg) { LOGe("setSamplingTemperatureNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setResidualProjectionNative(JNIEnv * env, jobject, jstring jpath, jfloat jscale) {
    return jni_guard::jni_catch_all(
        [&]() -> jint {
            const float scale = static_cast<float>(jscale);
            if (!std::isfinite(scale) || scale < 0.0f) {
                LOGw("setResidualProjectionNative: rejecting invalid residual projection scale");
                return -1;
            }
            std::string path;
            if (jpath != nullptr) {
                ScopedJniUtfChars utf(env, jpath);
                if (!utf) {
                    return -1;
                }
                path = utf.str();
            }
            if (scale > 0.0f && path.empty()) {
                LOGw("setResidualProjectionNative: rejecting non-zero scale with empty path");
                return -1;
            }

            std::string prev_path;
            float prev_scale = 0.0f;
            {
                std::lock_guard<std::mutex> lock(g_residual_proj_mtx);
                prev_path = g_residual_proj_path;
                prev_scale = g_residual_proj_scale;
                g_residual_proj_scale = scale;
                if (scale > 0.0f || !path.empty()) {
                    g_residual_proj_path = path;
                }
            }

            bool ok = true;
            if (g_moe_runtime) {
                ok = g_moe_runtime->setResidualProjection(path, scale);
            } else {
                ok = dense_session().apply_residual_projection(path, scale);
            }

            if (!ok) {
                std::lock_guard<std::mutex> lock(g_residual_proj_mtx);
                g_residual_proj_path = prev_path;
                g_residual_proj_scale = prev_scale;
                LOGw("setResidualProjectionNative: failed to apply residual projection (scale=%.2f)", static_cast<double>(scale));
                return -1;
            }

            LOGi("setResidualProjectionNative: scale=%.2f has_path=%d", static_cast<double>(scale), !path.empty() ? 1 : 0);
            return 0;
        },
        static_cast<jint>(-1),
        [](const char * msg) { LOGe("setResidualProjectionNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setImageTokenLimitsNative(JNIEnv * /*env*/, jobject, jint min_tokens, jint max_tokens) {
    jni_guard::jni_catch_all_void(
        [min_tokens, max_tokens]() {
            const auto [eff_min, eff_max] = dense_session().set_image_token_limits(
                static_cast<int>(min_tokens), static_cast<int>(max_tokens));
            if (g_moe_runtime) {
                g_moe_runtime->setImageTokenLimits(eff_min, eff_max);
            }
        },
        [](const char * msg) { LOGe("setImageTokenLimitsNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setElasticResizeEnabledNative(JNIEnv * /*env*/, jobject, jboolean enabled) {
    jni_guard::jni_catch_all_void(
        [enabled]() {
            g_elastic_resize_enabled.store(enabled != JNI_FALSE, std::memory_order_release);
            LOGi("setElasticResizeEnabledNative: elastic_resize=%d", enabled != JNI_FALSE ? 1 : 0);
        },
        [](const char * msg) { LOGe("setElasticResizeEnabledNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_prepare(JNIEnv * /*env*/, jobject /*unused*/) {
try {
    g_htp_load_rejected.store(false);
    clear_last_error();
    if (g_moe_runtime) {
        try {
            if (!g_moe_runtime->start()) {
                const std::string detail = g_moe_runtime->lastError();
                set_last_error(detail.empty() ? "MoE runtime startup failed" : detail);
                return 1;
            }
            if (g_moe_runtime->backendCode() == "cpu") {
                if (get_active_backend() != RuntimeBackend::CPU) {
                    set_active_backend(RuntimeBackend::CPU, "CPU (ARM KleidiAI)");
                    LOGi("Updated active backend to CPU after embedded server fallback");
                }
            }
            LOGi("MoE window stats after prepare: %s",
                 g_moe_runtime->moeWindowStatsJson().c_str());
            return 0;
        } catch (const std::exception & e) {
            LOGe("MoE runtime: startup failed: %s", e.what());
            set_last_error(std::string("MoE startup exception: ") + e.what());
            return 1;
        } catch (...) {
            LOGe("MoE runtime: startup failed: unknown native exception");
            set_last_error("MoE startup exception: unknown native error");
            return 1;
        }
    }
    return dense_session().prepare();
} catch (const std::exception & e) {
    set_last_error(e.what());
    LOGe("%s: unhandled exception: %s", __func__, e.what());
    return 1;
} catch (...) {
    set_last_error("Unknown native error during prepare");
    LOGe("%s: unhandled unknown exception", __func__);
    return 1;
}
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_systemInfo(JNIEnv *env, jobject /*unused*/) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() { return jni_utf8::new_jstring(env, llama_print_system_info()); },
        [&]() { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOGe("systemInfo threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_processSystemPrompt(JNIEnv *env, jobject /*unused*/, jstring jsystem_prompt) {
    return jni_guard::jni_catch_all(
        [&]() -> jint { return apply_system_prompt(env, jsystem_prompt, /*keep_state=*/false); },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("processSystemPrompt threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_processSystemPromptKeepStateNative(JNIEnv *env, jobject /*unused*/, jstring jsystem_prompt) {
    return jni_guard::jni_catch_all(
        [&]() -> jint { return apply_system_prompt(env, jsystem_prompt, /*keep_state=*/true); },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("processSystemPromptKeepStateNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setToolSchemasNative(JNIEnv *env, jobject /*unused*/, jstring jtool_schemas) {
    jni_guard::jni_catch_all_void(
        [&]() {
            if (jtool_schemas == nullptr) {
                dense_session().set_tool_schemas("");
                return;
            }
            ScopedJniUtfChars json(env, jtool_schemas);
            if (!json) {
                dense_session().set_tool_schemas("");
                return;
            }
            const std::string text = json.str();
            json.release();
            dense_session().set_tool_schemas(text);
        },
        [](const char * msg) { LOGe("setToolSchemasNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_chatTemplateNative(JNIEnv *env, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        [&]() -> jstring {
            const char * tmpl = dense_session().chat_template();
            if (tmpl != nullptr && tmpl[0] != '\0') {
                return jni_utf8::new_jstring(env, tmpl);
            }
            std::string moe_tmpl;
            {
                std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
                if (g_moe_runtime) {
                    moe_tmpl = g_moe_runtime->chatTemplate();
                }
            }
            if (moe_tmpl.empty()) {
                return nullptr;
            }
            return jni_utf8::new_jstring(env, moe_tmpl);
        },
        static_cast<jstring>(nullptr),
        [](const char * msg) { LOGe("chatTemplateNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_prefillImage(
        JNIEnv *env,
        jobject /*unused*/,
        jbyteArray jimage_data,
        jint jimage_size) {
    return jni_guard::jni_catch_all_or_throw(
        env,
        [&]() -> jint {
            clear_last_error();
            if (!env || !jimage_data) {
                LOGe("prefillImage: null env or image byte array");
                return 2;
            }
            ScopedJniByteArrayElements image_bytes(env, jimage_data, JNI_ABORT);
            if (!image_bytes) {
                LOGe("prefillImage: Failed to get image data from Java");
                return 2;
            }
            if (!jni_guard::is_valid_jni_slice(image_bytes.length(), static_cast<int32_t>(jimage_size), /*min_size=*/1)) {
                LOGe("prefillImage: invalid image size %d for array length %d",
                     static_cast<int>(jimage_size), static_cast<int>(image_bytes.length()));
                return 2;
            }

            if (g_moe_runtime) {
                g_moe_runtime->addImage(
                    reinterpret_cast<const uint8_t *>(image_bytes.data()),
                    static_cast<size_t>(jimage_size));
                return 0;
            }
            return dense_session().prefill_image_encoded(
                reinterpret_cast<const uint8_t *>(image_bytes.data()),
                static_cast<size_t>(jimage_size));
        },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("prefillImage threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_prefillImageRgb(
        JNIEnv *env,
        jobject /*unused*/,
        jbyteArray jrgb_data,
        jint jwidth,
        jint jheight) {
    return jni_guard::jni_catch_all_or_throw(
        env,
        [&]() -> jint {
            if (!env || !jrgb_data || jwidth <= 0 || jheight <= 0) {
                LOGe("prefillImageRgb: invalid arguments (w=%d h=%d)",
                     static_cast<int>(jwidth), static_cast<int>(jheight));
                return 2;
            }
            ScopedJniByteArrayElements rgb_bytes(env, jrgb_data, JNI_ABORT);
            if (!rgb_bytes) {
                LOGe("prefillImageRgb: Failed to get RGB data from Java");
                return 2;
            }
            constexpr uint64_t kMaxRgbPixels = 256ULL * 1024ULL * 1024ULL;
            const uint64_t pixels = static_cast<uint64_t>(jwidth) * static_cast<uint64_t>(jheight);
            const uint64_t expected_bytes = pixels * 3ULL;
            if (pixels == 0 || pixels > kMaxRgbPixels ||
                rgb_bytes.length() < 0 ||
                static_cast<uint64_t>(rgb_bytes.length()) < expected_bytes) {
                LOGe("prefillImageRgb: buffer size %d too small for %dx%d RGB (%llu bytes)",
                     static_cast<int>(rgb_bytes.length()),
                     static_cast<int>(jwidth), static_cast<int>(jheight),
                     static_cast<unsigned long long>(expected_bytes));
                return 2;
            }

            if (g_moe_runtime) {
                LOGe("prefillImageRgb: unsupported under embedded MoE runtime (requires encoded bytes)");
                return 1;
            }
            return dense_session().prefill_image_rgb(
                reinterpret_cast<const uint8_t *>(rgb_bytes.data()),
                static_cast<int>(jwidth),
                static_cast<int>(jheight));
        },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("prefillImageRgb threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_fullReset(JNIEnv *env, jobject) {
    jni_guard::jni_catch_all_void_or_throw(
        env,
        [&]() {
            if (g_moe_runtime) {
                g_moe_runtime->reset();
                return;
            }
            std::string err;
            if (!dense_session().full_reset(err)) {
                throw_illegal_state(env, err);
            }
        },
        [](const char * msg) { LOGe("fullReset threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeCancelGeneration(JNIEnv *, jobject) {
    jni_guard::jni_catch_all_void(
        []() {
            if (g_moe_runtime) { g_moe_runtime->cancel(); return; }
            dense_session().cancel_generation();
        },
        [](const char * msg) { LOGe("nativeCancelGeneration threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_processUserPrompt(
        JNIEnv *env,
        jobject thiz,
        jstring juser_prompt,
        jint n_predict) {
try {
    clear_last_error();
    if (g_moe_runtime) {
        ScopedJniUtfChars text(env, juser_prompt);
        if (!text) {
            g_moe_runtime->resetPerformanceStats();
            return 1;
        }
        const std::string prompt = text.str();
        text.release();
        g_moe_runtime->setSamplingTemperature(get_sampling_temperature());
        try {
            g_moe_runtime->submit(prompt, n_predict);
        } catch (const std::exception & e) {
            jni_guard::safe_throw_runtime_exception(env, e.what());
            return 1;
        }
        return 0;
    }

    ScopedJniUtfChars user_prompt_utf(env, juser_prompt);
    if (!user_prompt_utf) {
        return 1;
    }
    const std::string prompt = user_prompt_utf.str();
    user_prompt_utf.release();

    std::string illegal_state_err;
    const int rc = dense_session().process_user_prompt(
        prompt,
        static_cast<int>(n_predict),
        [env, thiz](int32_t processed, int32_t total, int32_t cache, int64_t elapsed_ms) {
            notify_prefill_progress(env, thiz, processed, total, cache, elapsed_ms);
        },
        illegal_state_err);
    if (!illegal_state_err.empty()) {
        throw_illegal_state(env, illegal_state_err);
    }
    return rc;
} catch (const std::exception & e) {
    LOGe("%s: unhandled exception: %s", __func__, e.what());
    jni_guard::safe_throw_runtime_exception(env, e.what());
    return 1;
} catch (...) {
    LOGe("%s: unhandled unknown exception", __func__);
    jni_guard::safe_throw_runtime_exception(env, "Unknown native error processing prompt");
    return 1;
}
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_recordImageToolTurnNative(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jprompt,
        jstring jfile_name) {
    jni_guard::jni_catch_all_void(
        [&]() {
            if (g_moe_runtime) {
                return;
            }
            ScopedJniUtfChars prompt(env, jprompt);
            if (jprompt && !prompt) {
                return;
            }
            ScopedJniUtfChars file(env, jfile_name);
            if (jfile_name && !file) {
                return;
            }
            const std::string prompt_text = prompt.str();
            const std::string file_text = file.str();
            prompt.release();
            file.release();
            dense_session().record_image_tool_turn(prompt_text, file_text);
        },
        [](const char * msg) { LOGe("recordImageToolTurnNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_restoreHistory(
        JNIEnv *env,
        jobject /*unused*/,
        jobjectArray jroles,
        jobjectArray jtexts,
        jintArray jimage_counts,
        jobjectArray jimages) {
    return jni_guard::jni_catch_all_or_throw(
        env,
        [&]() -> jint {
            if (!env || !jroles || !jtexts) {
                return 1;
            }
            const jsize turns_n  = env->GetArrayLength(jroles);
            const jsize texts_n  = env->GetArrayLength(jtexts);
            const jsize counts_n = jimage_counts ? env->GetArrayLength(jimage_counts) : 0;
            if (env->ExceptionCheck()) {
                return 1;
            }
            if (!jni_guard::validate_restore_history_lengths(
                    static_cast<int32_t>(turns_n),
                    static_cast<int32_t>(texts_n),
                    jimage_counts != nullptr,
                    static_cast<int32_t>(counts_n))) {
                LOGe("restoreHistory: array length mismatch roles=%d texts=%d counts=%d",
                     static_cast<int>(turns_n), static_cast<int>(texts_n), static_cast<int>(counts_n));
                return 1;
            }

            const jsize images_n = jimages ? env->GetArrayLength(jimages) : 0;
            if (env->ExceptionCheck() || images_n < 0) {
                return 1;
            }

            ScopedJniIntArrayElements counts(env, jimage_counts, JNI_ABORT);
            if (jimage_counts != nullptr && !counts) {
                return 1;
            }

            std::vector<RestoreTurn> turns;
            turns.reserve(static_cast<size_t>(turns_n));
            jsize image_cursor = 0;
            for (jsize i = 0; i < turns_n; ++i) {
                RestoreTurn turn;
                ScopedJniLocalRef<JNIEnv, jstring> jr(
                    env, static_cast<jstring>(env->GetObjectArrayElement(jroles, i)));
                if (env->ExceptionCheck()) {
                    return 1;
                }
                ScopedJniLocalRef<JNIEnv, jstring> jt(
                    env, static_cast<jstring>(env->GetObjectArrayElement(jtexts, i)));
                if (env->ExceptionCheck()) {
                    return 1;
                }
                if (jr) {
                    ScopedJniUtfChars s(env, jr.get());
                    if (!s) return 1;
                    turn.role = s.str();
                }
                if (jt) {
                    ScopedJniUtfChars s(env, jt.get());
                    if (!s) return 1;
                    turn.text = s.str();
                }
                const int n_for_turn = counts ? static_cast<int>(counts.data()[i]) : 0;
                if (n_for_turn < 0) {
                    LOGe("restoreHistory: negative image count %d at turn %d",
                         n_for_turn, static_cast<int>(i));
                    return 1;
                }
                for (int j = 0; j < n_for_turn && image_cursor < images_n; ++j, ++image_cursor) {
                    ScopedJniLocalRef<JNIEnv, jbyteArray> jb(
                        env, static_cast<jbyteArray>(env->GetObjectArrayElement(jimages, image_cursor)));
                    if (env->ExceptionCheck()) {
                        return 1;
                    }
                    if (!jb) continue;
                    ScopedJniByteArrayElements img_bytes(env, jb.get(), JNI_ABORT);
                    if (env->ExceptionCheck()) {
                        return 1;
                    }
                    if (img_bytes && img_bytes.length() > 0) {
                        turn.images.emplace_back(
                            reinterpret_cast<const uint8_t *>(img_bytes.data()),
                            reinterpret_cast<const uint8_t *>(img_bytes.data()) + img_bytes.length());
                    }
                }
                turns.push_back(std::move(turn));
            }
            counts.release();

            dense_session().begin_tool_history(turns);

            if (g_moe_runtime) {
                g_moe_runtime->restore(turns);
            } else {
                const int restore_rc = dense_session().restore_history(turns);
                if (restore_rc != 0) {
                    jni_guard::safe_throw_runtime_exception(
                        env, "Failed to restore conversation for this model");
                    return 3;
                }
            }
            LOGi("restoreHistory: restored %d turns", static_cast<int>(turns.size()));
            return 0;
        },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("restoreHistory threw: %s", msg); });
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_LlamaEngine_wasContextTruncatedNative(JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jboolean {
            return (g_moe_runtime ? g_moe_runtime->contextTruncated() : dense_session().was_context_truncated())
                ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOGe("wasContextTruncatedNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_generateNextToken(JNIEnv *env, jobject thiz) {
    return jni_guard::jni_catch_all_or_throw(
        env,
        [&]() -> jstring {
            if (g_moe_runtime) {
                bool done = false;
                const auto chunk = g_moe_runtime->next(done, [&](const PrefillProgress & prog) {
                    notify_prefill_progress(env, thiz, prog.processed, prog.total, prog.cache, prog.time_ms);
                });
                return done ? nullptr : jni_utf8::new_jstring(env, chunk);
            }
            const auto step = dense_session().generate_next_token();
            return step.done ? nullptr : jni_utf8::new_jstring(env, step.text);
        },
        static_cast<jstring>(nullptr),
        [](const char * msg) { LOGe("generateNextToken threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeSetElasticCoResident(
        JNIEnv * /*env*/, jobject /*unused*/, jboolean co_resident) {
    jni_guard::jni_catch_all_void(
        [co_resident]() {
            mobiinfer::pressure_controller().set_co_resident(co_resident != JNI_FALSE);
        },
        [](const char * msg) { LOGe("nativeSetElasticCoResident threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativePressureNotify(
        JNIEnv * /*env*/, jobject /*unused*/, jlong requested_at_ms) {
    jni_guard::jni_catch_all_void(
        [requested_at_ms]() {
            mobiinfer::pressure_controller().notify_async(static_cast<int64_t>(requested_at_ms));
        },
        [](const char * msg) { LOGe("nativePressureNotify threw: %s", msg); });
}

extern "C"
JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativePressureHandledAtMs(
        JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jlong {
            return static_cast<jlong>(mobiinfer::pressure_controller().handled_at_ms());
        },
        static_cast<jlong>(0),
        [](const char * msg) { LOGe("nativePressureHandledAtMs threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativePressureCancel(
        JNIEnv * /*env*/, jobject /*unused*/) {
    jni_guard::jni_catch_all_void(
        []() { mobiinfer::pressure_controller().cancel(); },
        [](const char * msg) { LOGe("nativePressureCancel threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeSetCacheDir(
        JNIEnv * env, jobject /*unused*/, jstring cache_dir) {
    jni_guard::jni_catch_all_void(
        [&]() {
            if (!cache_dir) return;
            ScopedJniUtfChars dir(env, cache_dir);
            if (dir && dir.c_str()[0] != '\0') {
                auto & ctrl = mobiinfer::pressure_controller();
                const std::string cache_path = dir.str();
                ctrl.set_cache_dir(cache_path);
                LOGi("kv-offload: app cache dir registered: %s", dir.c_str());
            }
        },
        [](const char * msg) { LOGe("nativeSetCacheDir threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngineKt_nativeSetFilesDir(
        JNIEnv * env, jclass /*unused*/, jstring files_dir) {
    jni_guard::jni_catch_all_void(
        [&]() {
            if (!files_dir) return;
            ScopedJniUtfChars dir(env, files_dir);
            if (dir && dir.c_str()[0] != '\0') {
                mobiinfer::pressure_controller().set_files_dir(dir.str());
                LOGi("app files dir registered from Context.filesDir: %s", dir.c_str());
            }
        },
        [](const char * msg) { LOGe("nativeSetFilesDir threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeConfigureKvSnapshots(
        JNIEnv * env, jobject /*unused*/, jstring jsnapshot_dir, jboolean enabled, jlong max_bytes) {
    jni_guard::jni_catch_all_void(
        [&]() {
            std::string dir_str;
            if (jsnapshot_dir != nullptr) {
                ScopedJniUtfChars dir(env, jsnapshot_dir);
                if (dir && dir.c_str()[0] != '\0') {
                    dir_str = dir.str();
                }
            }
            const auto res = mobiinfer::configure_session_kv_snapshots(
                dir_str,
                enabled != JNI_FALSE,
                static_cast<int64_t>(max_bytes),
                g_moe_runtime_mtx,
                g_moe_runtime);
            LOGi("[kv-snapshot] configured: enabled=%d max_mib=%llu reopened=%d propagated=%d min_tokens=%u store_open=%d",
                 res.enabled ? 1 : 0,
                 (unsigned long long) (res.max_bytes / (1024ULL * 1024ULL)),
                 res.reopened ? 1 : 0,
                 res.propagated ? 1 : 0,
                 res.min_tokens,
                 res.store_open ? 1 : 0);
        },
        [](const char * msg) { LOGe("nativeConfigureKvSnapshots threw: %s", msg); });
}

extern "C"
JNIEXPORT jlongArray JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeGetKvSnapshotStats(JNIEnv * env, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        [&]() -> jlongArray {
            const auto stats = mobiinfer::get_session_kv_snapshot_stats();
            jlong values[4] = {
                static_cast<jlong>(stats[0]),
                static_cast<jlong>(stats[1]),
                static_cast<jlong>(stats[2]),
                static_cast<jlong>(stats[3]),
            };
            if (!env) return nullptr;
            jlongArray arr = env->NewLongArray(4);
            if (arr != nullptr) {
                env->SetLongArrayRegion(arr, 0, 4, values);
            }
            return arr;
        },
        static_cast<jlongArray>(nullptr),
        [](const char * msg) { LOGe("nativeGetKvSnapshotStats threw: %s", msg); });
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeClearKvSnapshots(JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jboolean {
            size_t sys_removed = 0;
            const bool cleared = mobiinfer::clear_session_kv_snapshots(
                g_moe_runtime_mtx, g_moe_runtime, &sys_removed);
            if (!cleared) {
                return JNI_FALSE;
            }
            LOGi("[kv-snapshot] cleared session snapshots + %zu sysprompt kvsnap file(s)", sys_removed);
            return JNI_TRUE;
        },
        JNI_FALSE,
        [](const char * msg) { LOGe("nativeClearKvSnapshots threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeReadLastRequestDiagnostics(JNIEnv *env, jobject) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            {
                std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
                if (g_moe_runtime) {
                    const std::string payload = g_moe_runtime->lastRequestDiagnosticsJson();
                    return jni_utf8::new_jstring(env, payload);
                }
            }
            const std::string payload = dense_session().read_last_request_diagnostics(
                mobiinfer::is_session_kv_snapshots_enabled(),
                mobiinfer::session_kv_snapshot_min_tokens());
            return jni_utf8::new_jstring(env, payload);
        },
        [&]() { return jni_utf8::new_jstring(env, "{}"); },
        [](const char * msg) { LOGw("nativeReadLastRequestDiagnostics threw: %s", msg); });
}

extern "C"
JNIEXPORT jlongArray JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativePressureStep(
        JNIEnv * env, jobject /*unused*/, jint low_mb, jint high_mb, jint need_mb,
        jint cooldown_ms, jlong requested_at_ms) {
    return jni_guard::jni_catch_all(
        [&]() -> jlongArray {
            jlong values[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            auto & pressure = mobiinfer::pressure_controller();
            if (g_moe_runtime) {
                const bool elastic_on = pressure.is_elastic();
                const bool kv_paged_on = pressure.is_kv_paged();
                if (elastic_on || kv_paged_on) {
                    const auto outcome = g_moe_runtime->pressureStep(
                            low_mb, high_mb, need_mb, cooldown_ms, static_cast<int64_t>(requested_at_ms));
                    values[0] = (outcome.executed && (elastic_on || outcome.delta_bytes != 0)) ? 1 : 0;
                    values[1] = outcome.busy ? 1 : 0;
                    values[2] = outcome.delta_bytes;
                    values[3] = static_cast<jlong>(outcome.stats.window_bytes);
                    values[4] = static_cast<jlong>(outcome.stats.pool_bytes);
                    values[5] = static_cast<jlong>(outcome.stats.full_bytes);
                    values[6] = static_cast<jlong>(outcome.stats.generation);
                    values[7] = static_cast<jlong>(outcome.stats.kv_trimmed_bytes);
                    values[8] = static_cast<jlong>(outcome.stats.kv_offloaded_bytes);
                    values[9] = static_cast<jlong>(outcome.stats.pressure_tier);
                    values[10] = static_cast<jlong>(outcome.stats.kv_offload_mode);
                    values[11] = static_cast<jlong>(outcome.stats.last_kv_offloaded_bytes);
                    LOGi("moe-pressure: low=%d high=%d need=%d cooldown=%d busy=%d executed=%d tier=%d kv_mode=%d "
                         "delta=%lld kv_trim=%llu kv_offload=%llu moe_slots=%d/%d window=%zu pool=%zu full=%zu generation=%llu",
                         low_mb, high_mb, need_mb, cooldown_ms, outcome.busy ? 1 : 0, outcome.executed ? 1 : 0,
                         outcome.stats.pressure_tier, outcome.stats.kv_offload_mode,
                         (long long) outcome.delta_bytes,
                         (unsigned long long) outcome.stats.kv_trimmed_bytes,
                         (unsigned long long) outcome.stats.kv_offloaded_bytes,
                         outcome.stats.moe_slots_cur, outcome.stats.moe_slots_max,
                         outcome.stats.window_bytes, outcome.stats.pool_bytes, outcome.stats.full_bytes,
                         (unsigned long long) outcome.stats.generation);
                }
            } else if (dense_session().has_context()) {
                const bool is_bg_idle =
                        low_mb == mobiinfer::kPressureBgIdleKvOffloadSentinel &&
                        high_mb == mobiinfer::kPressureBgIdleKvOffloadSentinel;
                if (!is_bg_idle) {
                    const size_t kv_freed = dense_session().pressure_trim(static_cast<int64_t>(requested_at_ms));
                    values[0] = kv_freed > 0 ? 1 : 0;
                    values[2] = static_cast<jlong>(kv_freed);
                    values[7] = static_cast<jlong>(kv_freed);
                    values[8] = 0;
                    values[9] = kv_freed > 0 ? LLAMA_PRESSURE_TIER_KV_TRIM : LLAMA_PRESSURE_TIER_NONE;
                }
            }
            if (!env) return nullptr;
            jlongArray out = env->NewLongArray(12);
            if (!out) return nullptr;
            env->SetLongArrayRegion(out, 0, 12, values);
            return out;
        },
        static_cast<jlongArray>(nullptr),
        [](const char * msg) { LOGe("nativePressureStep threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeMoeStats(JNIEnv * env, jobject /*unused*/) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            const bool kv_paged_active = mobiinfer::pressure_controller().is_kv_paged();
            std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
            if (!g_moe_runtime) {
                const int effective_ctx = dense_session().effective_context_size();
                const nlohmann::json j = {
                    { "ready",           false },
                    { "reason",          "no_moe_runtime" },
                    { "kv_paged_active", kv_paged_active },
                    { "context_size",    effective_ctx },
                };
                return jni_utf8::new_jstring(env, j.dump());
            }
            nlohmann::json j = mobiinfer::moe_window_stats_to_json(g_moe_runtime->moeWindowStats());
            j["kv_paged_active"] = kv_paged_active;
            return jni_utf8::new_jstring(env, j.dump());
        },
        [&]() { return jni_utf8::new_jstring(env, "{}"); },
        [](const char * msg) { LOGe("nativeMoeStats threw: %s", msg); });
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_LlamaEngine_unload(JNIEnv *, jobject, jboolean for_retry) {
    return jni_guard::jni_catch_all(
        [for_retry]() -> jboolean {
            if (!unload_native_state()) return JNI_FALSE;
            if (for_retry != JNI_TRUE) return JNI_TRUE;
            // An HTP fault can become permanent during teardown. Do not announce a
            // retry, even on CPU, if only restarting the process can recover it.
            const auto snap = query_hexagon_rpcmem_quarantine(/*settle_quiescent_fatal=*/true);
            if (ggml_hexagon_rpcmem_quarantine_should_block_reload(snap)) {
                LOGe("%s", format_hexagon_quarantine_reload_error(snap).c_str());
                return JNI_FALSE;
            }
            return JNI_TRUE;
        },
        JNI_FALSE,
        [](const char * msg) { LOGe("unload threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setDmaPaceModeNative(JNIEnv * /*env*/, jobject /*unused*/, jint mode) {
    jni_guard::jni_catch_all_void(
        [mode]() {
            if (g_dma_pace_prop_override.load(std::memory_order_acquire)) {
                LOGi("HTP adaptive DMA pacing: ignoring lifecycle mode=%d (pinned by %s)",
                     static_cast<int>(mode), mobiinfer::prop_keys::kDmaPaceMode);
                return;
            }
            mobiinfer::set_hexagon_dma_pace_mode(static_cast<int>(mode));
            LOGi("HTP adaptive DMA pacing: lifecycle mode -> %d", mobiinfer::get_hexagon_dma_pace_mode());
        },
        [](const char * msg) { LOGe("setDmaPaceModeNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_getDmaPaceModeNative(JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jint { return static_cast<jint>(mobiinfer::get_hexagon_dma_pace_mode()); },
        static_cast<jint>(0),
        [](const char * msg) { LOGe("getDmaPaceModeNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_shutdown(JNIEnv *, jobject /*unused*/) {
    jni_guard::jni_catch_all_void(
        []() {
            if (mobiinfer::is_shared_llm_borrowed_by_omni()) {
                LOGw("shutdown: skipping llama_backend_free while Omni lease is still active");
                return;
            }
            llama_backend_free();
        },
        [](const char * msg) { LOGe("shutdown threw: %s", msg); });
}

extern "C"
JNIEXPORT jlongArray JNICALL
Java_com_mobiinfer_demo_HexagonQuarantineGate_nativeQueryHexagonRpcmemQuarantine(
        JNIEnv * env, jclass /*clazz*/, jboolean settle_quiescent_fatal) {
    return jni_guard::jni_catch_all(
        [&]() -> jlongArray {
            const auto snap = query_hexagon_rpcmem_quarantine(settle_quiescent_fatal != JNI_FALSE);
            const uint64_t max_jlong = static_cast<uint64_t>(std::numeric_limits<jlong>::max());
            const jlong values[3] = {
                static_cast<jlong>(snap.bytes > max_jlong ? max_jlong : snap.bytes),
                static_cast<jlong>(snap.count > max_jlong ? max_jlong : snap.count),
                snap.unrecoverable ? static_cast<jlong>(1) : static_cast<jlong>(0),
            };
            if (!env) {
                return nullptr;
            }
            jlongArray out = env->NewLongArray(3);
            if (!out) {
                return nullptr;
            }
            env->SetLongArrayRegion(out, 0, 3, values);
            return out;
        },
        static_cast<jlongArray>(nullptr),
        [](const char * msg) { LOGe("nativeQueryHexagonRpcmemQuarantine threw: %s", msg); });
}
