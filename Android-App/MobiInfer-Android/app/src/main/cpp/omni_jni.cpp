// JNI bridge for VoxCPM2 TTS via llama.cpp-omni voxcpm2_runtime.
//
// Exposes a minimal API to Kotlin:
//   - init(baseLmPath, acousticPath)                    -> bool
//   - generate(text, cfg, tsteps, refWavPath, outPath)  -> bool
//   - free()

#include <jni.h>
#include <android/log.h>
#include <dlfcn.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>

#include "android_env_guard.h"
#include "android_openmp.h"
#include "android_prop_registry.h"
#include "jni_guard.h"
#include "omni_jni_session.h"
#include "voxcpm2_runtime.h"

#define TAG "omni_jni"
#define LOG_I(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOG_E(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

// Cleared before Kotlin publishes Generating, so cancellation also covers request setup.
static std::atomic<bool> tts_cancel_requested{false};

struct OmniOpenmpSymbols {
    mobiinfer::ScopedOpenmpBlocktime::SetFn set_bt = nullptr;
    mobiinfer::ScopedOpenmpBlocktime::GetFn get_bt = nullptr;
};

static OmniOpenmpSymbols resolve_openmp_symbols() {
    static std::once_flag once;
    static OmniOpenmpSymbols syms;
    std::call_once(once, []() {
        syms.set_bt = reinterpret_cast<mobiinfer::ScopedOpenmpBlocktime::SetFn>(
            dlsym(RTLD_DEFAULT, "kmp_set_blocktime"));
        syms.get_bt = reinterpret_cast<mobiinfer::ScopedOpenmpBlocktime::GetFn>(
            dlsym(RTLD_DEFAULT, "kmp_get_blocktime"));
    });
    return syms;
}

// Initialize KMP_BLOCKTIME=0 once per process (without locking
// OMP_WAIT_POLICY=PASSIVE unless explicitly overridden to "0") before
// VoxCPM2/libomp initializes, matching LlamaEngine_init so TTS-first cold
// start does not leave libomp's default at 20 ms for idle or HTP/MoE threads.
static void ensure_omni_kmp_blocktime_initialized() {
    static std::once_flag once;
    std::call_once(once, []() {
        if (!mobiinfer::android_env_is_set("KMP_BLOCKTIME")) {
            const auto kmp_pol = mobiinfer::android_apply_kmp_blocktime_init_value(
                mobiinfer::read_android_kmp_blocktime_prop());
            const auto syms = resolve_openmp_symbols();
            if (syms.set_bt) {
                syms.set_bt(kmp_pol.blocktime_ms);
            }
        }
    });
}

// Function-local immortal singleton avoids static destruction order races with
// ggml/llama backend registries during Android process teardown; explicit
// teardown runs synchronously via nativeOmniFree().
static mobiinfer::OmniSessionController<VoxCPM2Runtime> & omni_controller() {
    static auto * controller = []() {
        const auto syms = resolve_openmp_symbols();
        mobiinfer::OmniOpenmpHooks hooks;
        hooks.set_blocktime           = syms.set_bt;
        hooks.get_blocktime           = syms.get_bt;
        hooks.read_kmp_blocktime_prop = &mobiinfer::read_android_kmp_blocktime_prop;
        hooks.env_get                 = &mobiinfer::android_env_get;
        hooks.ensure_process_kmp_init = &ensure_omni_kmp_blocktime_initialized;
        return new mobiinfer::OmniSessionController<VoxCPM2Runtime>(
            []() { return std::make_unique<VoxCPM2Runtime>(); },
            std::move(hooks));
    }();
    return *controller;
}

static std::string jstringToStdString(JNIEnv * env, jstring jStr) {
    return jni_guard::jstring_to_std_string(env, jStr);
}

} // namespace

namespace mobiinfer {

// Native cancellation hook exposed for C++ callers and the TTS activity.
void omni_request_cancel() noexcept {
    tts_cancel_requested.store(true, std::memory_order_release);
    omni_controller().request_cancel();
}

} // namespace mobiinfer

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_TtsEngine_nativeInitOmni(
    JNIEnv * env, jobject /* thiz */,
    jstring baseLmPath, jstring acousticPath) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            const auto baseLm   = jstringToStdString(env, baseLmPath);
            const auto acoustic = jstringToStdString(env, acousticPath);

            LOG_I("nativeInitOmni: baseLm=%s acoustic=%s", baseLm.c_str(), acoustic.c_str());

            std::string err;
            if (!omni_controller().init(baseLm, acoustic, &err)) {
                LOG_E("nativeInitOmni: init failed: %s", err.c_str());
                return JNI_FALSE;
            }

            LOG_I("nativeInitOmni: success");
            return JNI_TRUE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativeInitOmni threw: %s", msg); });
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_TtsEngine_nativeTtsGenerate(
    JNIEnv * env, jobject /* thiz */,
    jstring text, jfloat cfgValue, jint timesteps,
    jstring refWavPath, jstring outputPath) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            mobiinfer::OmniGenerateRequest req;
            req.text                = jstringToStdString(env, text);
            req.cfg_value           = cfgValue;
            req.inference_timesteps = timesteps;
            req.max_steps           = 200;
            req.ref_wav_path        = jstringToStdString(env, refWavPath);
            req.output_path         = jstringToStdString(env, outputPath);

            const auto outcome = omni_controller().generate(req, &tts_cancel_requested);
            if (!outcome.ok) {
                if (outcome.cancelled) {
                    LOG_I("nativeTtsGenerate: cancelled: %s", outcome.error.c_str());
                } else {
                    LOG_E("nativeTtsGenerate: failed: %s", outcome.error.c_str());
                }
                return JNI_FALSE;
            }

            LOG_I("nativeTtsGenerate: success, %zu samples @ %d Hz -> %s",
                  outcome.num_samples, outcome.sample_rate, req.output_path.c_str());
            return JNI_TRUE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativeTtsGenerate threw: %s", msg); });
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_TtsEngine_nativeTtsPrepareGeneration(JNIEnv *, jobject) {
    tts_cancel_requested.store(false, std::memory_order_release);
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_TtsEngine_nativeTtsCancel(JNIEnv *, jobject) {
    mobiinfer::omni_request_cancel();
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_TtsEngine_nativeOmniFree(
    JNIEnv * /* env */, jobject /* thiz */) {
    jni_guard::jni_catch_all_void(
        [&]() {
            LOG_I("nativeOmniFree");
            omni_controller().free_runtime();
        },
        [](const char * msg) { LOG_E("nativeOmniFree threw: %s", msg); });
}

} // extern "C"
