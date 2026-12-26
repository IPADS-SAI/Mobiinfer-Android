#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <jni.h>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include <android/log.h>

#include "android_env_guard.h"
#include "android_openmp.h"
#include "android_prop_bridge.h"
#include "hexagon_arch.h"
#include "jni_dense_helpers.h"
#include "jni_device_probe.h"
#include "logging.h"
#include "chat.h"
#include "nlohmann/json.hpp"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "moe_config.h"
#include "moe_runtime.h"
#include "local_api_telemetry.h"
#include "moe_kvsnap.h"
#include "moe_pressure_bridge.h"
#include "src/llama-kv-snapshot-store.h"
#include "moe_memory.h"
#include "jni_guard.h"
#include "jni_utf8.h"

namespace {

using jni_guard::ScopedJniByteArrayElements;
using jni_guard::ScopedJniIntArrayElements;
using jni_guard::ScopedJniLocalRef;
using jni_guard::ScopedJniUtfChars;
using mobiinfer::RuntimeBackend;
using mobiinfer::runtime_backend_code;

} // namespace

// Number of Hexagon (HTP) sessions to open, decided once at init(). Two
// sessions (layers split across HTP0 + HTP1) is the dual-NSP layout the 4.7
// tiled-expert MoE path was built for. Detected via FastRPC when possible;
// otherwise derived from the Hexagon HTP architecture (v79 dual-CDSP gets 2;
// >= v81 and legacy/unknown architectures stay at 1). Overridable with
// MOBIINFER_HTP_SESSIONS.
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
    if (fastrpc_sessions > 0) {
        return fastrpc_sessions;
    }

    // Conservative default when FastRPC domain enumeration is unavailable:
    // resolve HTP architecture (probed DSP arch first, SoC token fallback) and
    // enable two sessions only on dual-CDSP v79; >= v81 and legacy/unknown stay at one.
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

static void unload_native_state();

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
// session, while v79+ has a larger window. The default layout reserves
// n_batch(2048) * vocab(151936) * 4 bytes (~1.19 GiB) for logits alone; on a
// v75 that cannot coexist with Qwen3-VL's ~2.6 GiB of weights, the KV cache
// and the vision projector. fastrpc_mmap then fails for `result_output` and
// the process aborts. Detect those parts and shrink the layout automatically
// instead of hard-failing. Override with MOBIINFER_TIGHT_VMEM=0/1 for A/B.
//
// Both the general layout shrink (tight_htp_vmem) and the reduced MoE layout
// (mobiinfer_low_vmem_required) must key off this SAME threshold. Keeping two
// literals here previously left v75-v78 classified as tight yet still loading
// the full MoE layout (vision on HTP + DSpark + 256-slot bank); that overflows
// the 32-bit window and aborts with fastrpc_mmap err 0x1 on the expert buffer.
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

// True when the device's HTP needs the legacy reduced MoE layout to fit in
// the per-session mapping window. Overridable with MOBIINFER_LOW_VMEM=0/1.
// Shares kTightVmemArchThreshold with tight_htp_vmem() (see note above).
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

// Inference parameters mirror the iOS demo defaults (MTMDParams.swift / mtmd-ios.cpp):
//   nThreads=4, nCtx=4096 (8192 for MiniCPM-V-4.6 to fit video frames),
//   nBatch=2048, temperature=0.7, top_k=0, top_p=1.0, penalty_repeat=1.0,
//   nPredict=100. Keeping Android in lockstep avoids per-platform
//   divergence in generation quality and prefill latency.
constexpr int   N_THREADS               = 4;

constexpr int   DEFAULT_CONTEXT_SIZE    = 4096;
// MiniCPM-V-4.6 video understanding feeds up to 64 frames * ~64 visual
// tokens each into the KV cache; 4096 is not enough.  iOS demo
// (MBHomeViewController+LoadModel.swift) bumps n_ctx to 8192 only on
// V-4.6 load so older / non-vision models keep the cheaper 4096 budget.
constexpr int   V46_CONTEXT_SIZE        = 8192;
constexpr int   OVERFLOW_HEADROOM       = 4;
constexpr int   BATCH_SIZE              = 2048;
// Tight-HTP-vmem layout used on Hexagon v73/v75 (see tight_htp_vmem()):
// n_batch=256 shrinks the logits buffer from ~1.19 GiB to ~148 MiB and
// n_ctx=2048 shrinks the KV cache from ~576 MiB to ~288 MiB. Together with
// a CPU vision projector, the whole Qwen3-VL graph then fits one HTP session.
// n_ctx must stay >= 2 * n_batch + the image-token budget: at n_ctx=1024 an
// image prefill reaching position 981 cannot allocate the next 256-token
// chunk ("failed to find a memory slot", M-RoPE X=Y abort). One extra 1024
// tokens of KV costs ~144 MiB, leaving ~142 MiB of the 3190 MiB HTP window.
constexpr int   TIGHT_VMEM_BATCH_SIZE       = 256;
constexpr int   TIGHT_VMEM_CONTEXT_SIZE     = 2048;
// Qwen3-VL defaults to a 4096-token / 4M-pixel image budget. Cap it at the
// model's documented minimum of 1024 tokens on tight-VMEM parts; this is
// applied via mtmd_context_params.image_max_tokens, which rewrites
// image_max_pixels = tokens * patch_area (clip-model.h).
constexpr int   TIGHT_VMEM_IMAGE_MAX_TOKENS = 1024;
// Live in-app sampling temperature (0.0 = deterministic greedy, 0.6 = balanced
// default). Stored atomically so UI slider changes never race with llamaDispatcher
// owning g_moe_runtime or g_sampler; applied automatically on the next turn.
static std::atomic<float>                 g_sampling_temperature{mobiinfer::kSamplingTempDefault};
static float                              g_sampler_applied_temp = -1.0f;
static mobiinfer::RuntimeSamplingOverride g_dense_sampling_override{};
static std::mutex                         g_residual_proj_mtx;
static std::string                        g_residual_proj_path;
static float                              g_residual_proj_scale = 0.0f;

static llama_model                      * g_model;
static llama_context                    * g_context;
static bool                               g_moe = false;
static std::mutex                         g_moe_runtime_mtx;
static std::unique_ptr<MoeRuntime>        g_moe_runtime;
static std::atomic<bool>                  g_cancel_generation{false};
static std::atomic<bool>                  g_native_reload_required{false};
static std::string                        g_experts_path;
static int                                g_batch_size = BATCH_SIZE;
static llama_batch                        g_batch;
static common_chat_templates_ptr          g_chat_templates;
// Tool schemas (OpenAI-compatible JSON array) that the next system prompt
// should expose to a tool-aware chat template. Filled from Kotlin before the
// system prompt is processed; "pending" is consumed by that call so a later
// prompt without tools does not inherit them.
static std::string                        g_tool_schemas_pending_json;
static std::string                        g_tool_schemas_json;
// History replayed after a tool-aware system prompt (model (re)load or a
// conversation switch). Tool-aware templates are applied to the whole
// conversation at once, so a generate_image turn can be rendered as a real
// assistant tool_calls message followed by a tool result - the template has
// seen that shape during training, while a simulated "<tool_call>" text is
// something it can only imitate.
static std::vector<common_chat_msg>       g_tool_history;
static std::string                        g_system_prompt_text;
static common_sampler                   * g_sampler;
static mtmd_context                     * g_ctx_vision;
// Dense JNI prompt evaluation is a transaction.  Formatting publishes the
// user message before KV evaluation, so cancellation restores both sides.
static bool                               g_dense_turn_active = false;
static bool                               g_dense_turn_kv_written = false;
static bool                               g_dense_turn_context_shifted = false;
static size_t                             g_dense_turn_chat_msgs_before = 0;
static llama_pos                          g_dense_turn_prefix_position = 0;
static bool                               g_dense_turn_image_prefilled_before = false;
// MiniCPM-V family version of the loaded mmproj. 0 = not minicpmv / no mmproj.
// 5  = V-4.0
// 6  = o-4.0
// 100045 = o-4.5
// 46/460/461 = V-4.6 (instruct/thinking)
static int                                g_minicpmv_version = 0;

static std::mutex       g_backend_mu;
static bool             g_allow_htp = true;
static RuntimeBackend   g_active_backend = RuntimeBackend::CPU;
static std::string      g_backend_description = "CPU";

using kmp_set_blocktime_fn = void (*)(int);
using kmp_get_blocktime_fn = int (*)();
static kmp_set_blocktime_fn g_kmp_set_blocktime = nullptr;
static kmp_get_blocktime_fn g_kmp_get_blocktime = nullptr;
static int                  g_kmp_blocktime_default_ms = 0;
static bool                 g_kmp_blocktime_explicit_override = false;

static mobiinfer::ScopedOpenmpBlocktime make_cpu_openmp_blocktime_guard() {
    const bool active = (g_active_backend == RuntimeBackend::CPU) &&
                        mobiinfer::android_openmp_can_spin(g_kmp_blocktime_explicit_override,
                                mobiinfer::android_env_get("OMP_WAIT_POLICY"));
    return mobiinfer::ScopedOpenmpBlocktime(
        active,
        mobiinfer::kAndroidCpuActiveKmpBlocktimeMs,
        g_kmp_blocktime_default_ms,
        g_kmp_set_blocktime,
        g_kmp_get_blocktime);
}

static void reset_dense_diagnostics();

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_resetPerformanceStatsNative(
        JNIEnv *, jobject) {
    jni_guard::jni_catch_all_void(
        []() {
            if (g_moe_runtime) {
                g_moe_runtime->resetPerformanceStats();
            }
            if (g_context) {
                llama_perf_context_reset(g_context);
            }
            reset_dense_diagnostics();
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
            } else if (g_context) {
                const auto perf = llama_perf_context(g_context);
                values[0] = perf.t_p_eval_ms;
                values[1] = perf.n_p_eval;
                values[2] = perf.t_eval_ms;
                values[3] = perf.n_eval;
                const double pf_tps = (perf.t_p_eval_ms > 0.0 && perf.n_p_eval > 0)
                    ? perf.n_p_eval * 1000.0 / perf.t_p_eval_ms : 0.0;
                const double dec_tps = (perf.t_eval_ms > 0.0 && perf.n_eval > 0)
                    ? perf.n_eval * 1000.0 / perf.t_eval_ms : 0.0;
                LOGi("perf [%s]: prefill=%.1f t/s (%d tok / %.1f ms) | decode=%.2f t/s (%d tok / %.1f ms)",
                     runtime_backend_code(g_active_backend),
                     pf_tps, perf.n_p_eval, perf.t_p_eval_ms,
                     dec_tps, perf.n_eval, perf.t_eval_ms);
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

// Most recent slice cap requested by the upper layer.  Persists across
// loadMmproj calls so a user-chosen value survives e.g. an unload/reload
// of the model.  Initial fallback = 9 (MiniCPM-V's built-in upper bound)
// so anything that calls into native before Kotlin has had a chance to
// thread the user-preference value through gets the "high quality"
// default rather than the legacy "no slicing" one.  In practice every
// real call site uses LlamaEngine.loadMmproj(path, n) which passes the
// persisted preference, so this only matters for the very first
// setImageMaxSliceNumsNative call before mmproj is loaded.
static int                                g_image_max_slice_nums = 9;
static int                                g_image_min_tokens = -1;
static int                                g_image_max_tokens = -1;
static std::atomic<bool>                  g_elastic_resize_enabled{false};

// Process-wide LRU disk session KV snapshot store shared cleanly with MoeRuntime / server_context.
static std::mutex                               g_session_kv_snap_mtx;
static std::string                              g_session_kv_snap_dir;
static uint64_t                                 g_session_kv_snap_max_bytes   = k_llama_kv_snapshot_default_max_bytes;
static constexpr size_t                         k_session_kv_snap_max_entries = k_llama_kv_snapshot_default_max_entries;
static constexpr uint32_t                       k_session_kv_snap_min_tokens  = k_llama_kv_snapshot_default_min_tokens;
static std::shared_ptr<std::atomic<bool>>       g_session_kv_snap_enabled     = std::make_shared<std::atomic<bool>>(true);
static std::shared_ptr<llama_kv_snapshot_store> g_session_kv_snap_store;

// Per-turn diagnostic state for Direct-JNI dense path (non-MoeRuntime).
static mobiinfer::DenseTurnDiagnostics g_dense_diag{};

static void reset_dense_diagnostics() {
    g_dense_diag.reset();
}

// Effective n_ctx used to create g_context.  Set by prepare(); reads by
// the few stay-under-context guards scattered through this file.  Kept
// as a global rather than a llama_n_ctx() call so we don't depend on
// llama-side defaults when llama_context_default_params changes.
static int                                g_n_ctx = DEFAULT_CONTEXT_SIZE;
static int                                g_requested_context_size = DEFAULT_CONTEXT_SIZE;

static ggml_backend_dev_t g_cpu_only_devices[1] = { nullptr };
static std::string g_loaded_model_path;
static std::string g_loaded_mmproj_path;

static RuntimeBackend refresh_runtime_backend() {
    std::lock_guard<std::mutex> lk(g_backend_mu);
    std::string desc;
    g_active_backend = mobiinfer::resolve_runtime_backend(g_allow_htp, desc);
    g_backend_description = desc;
    return g_active_backend;
}

// MiniCPM5 / V-4.6 thinking toggle. Default off so the first reply is
// not a long <think> dump.
static bool                               g_enable_thinking = false;

static void apply_minicpm5_thinking_suffix(std::string & prompt) {
    mobiinfer::apply_minicpm5_thinking_suffix(prompt, g_enable_thinking);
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
    g_allow_htp = allowHtp == JNI_TRUE;
    g_htp_load_rejected.store(false);
    llama_log_set(llama_jni_log_callback, nullptr);
    mtmd_helper_log_set(llama_jni_log_callback, nullptr);

    try {
        ScopedJniUtfChars native_path(env, nativeLibDir);
        if (!native_path) return; // Null input or pending JVM OutOfMemoryError.
        const std::string backend_path = native_path.str();
        native_path.release();
        std::string probe_path_str;
        if (probePath != nullptr) {
            ScopedJniUtfChars probe_chars(env, probePath);
            if (!probe_chars) {
                if (env->ExceptionCheck()) return; // Pending JVM OutOfMemoryError.
            } else if (probe_chars.c_str()[0] != '\0') {
                probe_path_str = probe_chars.str();
            }
        }
        const char * probe_path = probe_path_str.empty() ? nullptr : probe_path_str.c_str();
        const auto *path_to_backend = backend_path.c_str();
        LOGi("Loading backends from %s", path_to_backend);
        const std::string merged_adsp = mobiinfer::android_ensure_adsp_library_path(path_to_backend);
        LOGi("ADSP_LIBRARY_PATH=%s", merged_adsp.c_str());
        // Prevent ggml_backend_registry / ggml_backend_load_all_from_path from
        // touching libcdsprpc.so at all when HTP is disabled (chipset policy or
        // crash-guard fallback after an interrupted probe).
        mobiinfer::android_set_or_unset_env("GGML_DISABLE_HEXAGON", !g_allow_htp, "1");
        // Create the unbuffered probe marker before any call that can load or
        // invoke libcdsprpc.so (detect_htp_sessions, backend registration, and
        // HTP0 session probing).
        mobiinfer::ScopedHtpProbeFile htp_probe_guard(g_allow_htp ? probe_path : nullptr);
        // Register the HTP sessions before the backend's one-time registry
        // initialization. Two sessions on dual-CDSP v79; one on single-CDSP
        // >= v81 and legacy/unknown architectures. Dense models still
        // explicitly select only HTP0.
        std::string soc_model;
        if (g_allow_htp) {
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
        // On heterogeneous big.LITTLE Android SoCs (e.g. SM8250, SM8850, SM8850P),
        // libomp can abort in __kmp_aux_affinity_initialize on the first CPU graph
        // even during Hexagon inference. Disable topology discovery by default on
        // all Android devices before the first kmp call, unless explicitly
        // overridden via kmp_affinity property or a pre-existing env value.
        const std::string kmp_affinity = mobiinfer::android_apply_kmp_affinity_init_value(
                mobiinfer::read_android_kmp_affinity_prop());
        LOGi("OpenMP affinity: KMP_AFFINITY=%s", kmp_affinity.c_str());
        // Default to sleeping workers for co-resident backends. Dense CPU
        // inference opts into a short spin inside its compute scope. Keep
        // explicit wait policies intact, including a requested zero.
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
                kRamTier12GbBytes);
        g_dma_pace_prop_override.store(init_bridge.dma_pace_pinned, std::memory_order_release);
        if (init_bridge.htp_profile) {
            // Keep detailed DSP records in common_log's runtime.log instead of
            // flooding logcat. Profiling runs are separate from speed runs.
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

        // Prove the property was written before backend registration: read the
        // value ggml_hexagon_init() cached.  A mismatch is diagnostic only.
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
            if (!g_model && !g_moe_runtime) {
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
            if (!g_model && !g_moe_runtime) {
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
            if (!g_model && !g_moe_runtime) {
                refresh_runtime_backend();
            }
            RuntimeBackend backend = RuntimeBackend::CPU;
            {
                std::lock_guard<std::mutex> lk(g_backend_mu);
                backend = g_active_backend;
            }
            if (backend != RuntimeBackend::NPU_HEXAGON) {
                return JNI_FALSE;
            }
            return mobiinfer::low_vmem_required() ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOGe("nativeIsLowVmem threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_startLocalApiNative(JNIEnv * env, jobject, jint port, jstring key) {
    return jni_guard::jni_catch_all(
        [&]() -> jint {
            if (!g_moe_runtime) return -1;
            std::string api_key;
            if (key != nullptr) {
                ScopedJniUtfChars chars(env, key);
                if (!chars) return 0;
                api_key = chars.str();
            }
            return g_moe_runtime->startLocalApi(static_cast<int>(port), api_key);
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
            std::string api_key;
            if (key != nullptr) {
                ScopedJniUtfChars key_chars(env, key);
                if (!key_chars) return 0;
                api_key = key_chars.str();
            }
            return g_moe_runtime->startLocalApi(static_cast<int>(port), api_key, bind_host);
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
            std::string api_key;
            if (key != nullptr) {
                ScopedJniUtfChars key_chars(env, key);
                if (!key_chars) return 0;
                api_key = key_chars.str();
            }
            return g_moe_runtime->rebindLocalApi(bind_host, static_cast<int>(port), api_key);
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
            // Read /proc/meminfo outside g_moe_runtime_mtx so the mutex is held only
            // for the sub-5us atomic/ring-buffer snapshot copy.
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

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_load(JNIEnv *env, jobject, jstring jmodel_path,
                                                jstring jexperts_path, jint memory_budget_mb, jint context_size) {
try {
    g_htp_load_rejected.store(false);
    clear_last_error();
    if (g_moe_runtime || g_model || g_context || g_ctx_vision) {
        LOGw("%s: cleaning up stale native state before loading new model", __func__);
        unload_native_state();
    }
    RuntimeBackend active_backend = refresh_runtime_backend();
    llama_model_params model_params = llama_model_default_params();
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
    const bool dense_server_first = !g_moe && mobiinfer::resolve_dense_server_first_enabled(
        kotlin_dense_sf_opt_in,
        mobiinfer::read_android_dense_server_first_prop());
    g_requested_context_size = context_size > 0
        ? context_size
        : (g_moe ? kDefaultContextSize : DEFAULT_CONTEXT_SIZE);
    if (!g_moe && tight_vmem && g_requested_context_size > TIGHT_VMEM_CONTEXT_SIZE) {
        // Keep the dense KV cache small enough for the single 32-bit HTP mapping window.
        // MoE bundles enforce their own architecture-aware low-VMEM caps inside MoeRuntime
        // (moe_clamp_context_size: 32K hybrid GDN, 16K/8K all-attention).
        LOGw("%s: clamping dense n_ctx=%d -> %d on tight-VMEM Hexagon device",
             __func__, g_requested_context_size, TIGHT_VMEM_CONTEXT_SIZE);
        g_requested_context_size = TIGHT_VMEM_CONTEXT_SIZE;
    }

    g_batch_size = g_moe ? 8 : (tight_vmem ? TIGHT_VMEM_BATCH_SIZE : BATCH_SIZE);
    LOGi("Runtime backend=%s (%s) tight_vmem=%d arch=v%d n_batch=%d n_ctx=%d moe_bundle=%d dense_sf=%d",
         runtime_backend_code(active_backend), g_backend_description.c_str(),
         tight_vmem ? 1 : 0, mobiinfer::query_hexagon_arch(), g_batch_size,
         g_requested_context_size, g_moe ? 1 : 0, dense_server_first ? 1 : 0);
    g_minicpmv_version = 0;

    if (g_moe && active_backend != RuntimeBackend::NPU_HEXAGON) {
        const std::string msg = std::string("HTP tiled expert bundle cannot run on backend ") +
            runtime_backend_code(active_backend) + "; switch to standard un-tiled GGUF";
        LOGe("%s", msg.c_str());
        set_last_error(msg);
        return 3;
    }

    if (g_moe) {
        // MoeRuntime owns and RAII-guards all LLAMA_MOE_* env vars (including
        // LLAMA_MOE_HTP_PACKED_DIR and LLAMA_MOE_IO_POOL) so unload / model
        // switch leaves zero sticky MoE state in the process environment.
        LOGi("MoE expert bundle: %s; using MoE runtime", g_experts_path.c_str());
    } else {
        mobiinfer::android_set_or_unset_env("LLAMA_MOE_HTP_PACKED_DIR", false, nullptr);
    }

    ScopedJniUtfChars model_path_utf(env, jmodel_path);
    if (!model_path_utf) {
        set_last_error("Invalid model path");
        return 1;
    }
    const char * model_path = model_path_utf.c_str();
    LOGi("%s: Loading model from: \n%s\n", __func__, model_path);

    FILE *f = fopen(model_path, "rb");
    if (!f) {
        LOGe("%s: Cannot open model file! Permission denied or file not found: %s", __func__, model_path);
        set_last_error(std::string("Cannot open model file: ") + model_path);
        return 1;
    }
    fseeko(f, 0, SEEK_END);
    const int64_t file_size = (int64_t) ftello(f);
    fclose(f);
    LOGi("%s: Model file size: %lld bytes (%.2f GB)",
         __func__, (long long) file_size, file_size / (1024.0 * 1024.0 * 1024.0));

    ggml_backend_dev_t devices[3] = { nullptr, nullptr, nullptr };
    const float tensor_split[] = {1.0f, 1.0f};
    const uint64_t phys_ram = static_cast<uint64_t>(std::max<int64_t>(0, mobiinfer::read_total_physical_ram_bytes()));
    const bool large_file_mmap = phys_ram > 0 && file_size > 0 &&
        (uint64_t) file_size >= (phys_ram * 50ULL) / 100ULL;

    auto configure_cpu_params = [&](llama_model_params & p, bool pure_mmap) {
        p.n_gpu_layers = 0;
        p.devices = g_cpu_only_devices;
        p.use_mmap = true;
        if (pure_mmap) {
            // Large standard MoE GGUFs (12-23 GiB) must stay clean file-backed mmap
            // with weight repacking disabled; otherwise CPU_REPACK allocates a full
            // anonymous copy on the heap and triggers Android lmkd OOM kills.
            p.load_mode = LLAMA_LOAD_MODE_MMAP;
            p.use_extra_bufts = false;
            p.no_host = true;
        }
    };

    if (active_backend == RuntimeBackend::NPU_HEXAGON) {
        // v73 shares a narrow IOVA window between weights, KV and scratch.
        const int arch = mobiinfer::query_hexagon_arch();
        const bool limit_dense_offload = !g_moe && arch > 0 && arch <= 73;
        model_params.n_gpu_layers = limit_dense_offload ? 16 : 99;
        if (limit_dense_offload) {
            model_params.no_host = true;
        }
        bool dual_htp = g_moe && g_htp_sessions > 1;
        devices[0] = ggml_backend_dev_by_name("HTP0");
        devices[1] = dual_htp ? ggml_backend_dev_by_name("HTP1") : nullptr;
        if (!devices[0]) {
            LOGe("Hexagon backend did not expose HTP0");
            set_last_error("Hexagon backend did not expose HTP0");
            return 3;
        }
        if (dual_htp && !devices[1]) {
            LOGw("Requested dual HTP sessions but HTP1 is unavailable; falling back to single HTP0");
            dual_htp = false;
        }
        model_params.devices = devices;
        if (dual_htp) {
            // Two physical CDSP cores available: layer-split the MoE model.
            model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
            model_params.tensor_split = tensor_split;
        }
    } else if (active_backend == RuntimeBackend::GPU_VULKAN) {
        ggml_backend_dev_t vk0 = mobiinfer::find_vulkan_gpu_device();
        size_t free_mem = 0, total_mem = 0;
        if (vk0) {
            ggml_backend_dev_memory(vk0, &free_mem, &total_mem);
        }
        const uint64_t effective_budget = (phys_ram > 0 && free_mem > 0)
            ? std::min<uint64_t>((uint64_t) free_mem, phys_ram)
            : (phys_ram > 0 ? phys_ram : (uint64_t) free_mem);
        const bool exceeds_gpu_budget = effective_budget > 0 && file_size > 0 &&
            (uint64_t) file_size >= (effective_budget * 50ULL) / 100ULL;

        if (!vk0 || exceeds_gpu_budget) {
            // On mobile unified-memory GPUs, large 12-23 GiB MoE models cannot
            // safely pin Vulkan device buffers alongside mmap'd experts (causes
            // KGSL DMA-BUF exhaustion and per-layer GPU<->CPU sync overhead).
            // Run directly on CPU with pure zero-copy file-backed mmap instead.
            configure_cpu_params(model_params, large_file_mmap || exceeds_gpu_budget);
            {
                std::lock_guard<std::mutex> lk(g_backend_mu);
                g_active_backend = RuntimeBackend::CPU;
                g_backend_description = (large_file_mmap || exceeds_gpu_budget)
                    ? "CPU (ARM KleidiAI, mmap)"
                    : "CPU (ARM KleidiAI)";
            }
            active_backend = RuntimeBackend::CPU;
            LOGi("Large-model CPU mmap dispatch: file=%.2fGiB vk_free=%.2fGiB phys_ram=%.2fGiB -> pure_mmap=%d (bypassing Vulkan unified-memory limit)",
                 file_size / (1024.0 * 1024.0 * 1024.0),
                 free_mem / (1024.0 * 1024.0 * 1024.0),
                 phys_ram / (1024.0 * 1024.0 * 1024.0),
                 (large_file_mmap || exceeds_gpu_budget) ? 1 : 0);
        } else {
            devices[0] = vk0;
            model_params.devices = devices;
            model_params.n_gpu_layers = 99;
            model_params.use_mmap = true;
            LOGi("Vulkan GPU full-offload mode: dev=%s file=%.2fGiB vk_free=%.2fGiB phys_ram=%.2fGiB ngl=%d",
                 ggml_backend_dev_description(vk0),
                 file_size / (1024.0 * 1024.0 * 1024.0),
                 free_mem / (1024.0 * 1024.0 * 1024.0),
                 phys_ram / (1024.0 * 1024.0 * 1024.0),
                 model_params.n_gpu_layers);
        }
    } else {
        // Pure CPU fallback (ARMv8.6 KleidiAI / NEON).
        // Pass an explicit empty device list so llama.cpp excludes registered
        // HTP/Vulkan accelerators rather than auto-initializing them.
        configure_cpu_params(model_params, large_file_mmap);
        LOGi("CPU fallback load: n_gpu_layers=0 use_mmap=1 pure_mmap=%d devices=CPU_ONLY",
             large_file_mmap ? 1 : 0);
    }

    if (g_moe || dense_server_first) {
        try {
            DenseRuntimeOptions dense_opts{};
            if (dense_server_first) {
                dense_opts.backend_code = mobiinfer::normalize_dense_backend_code(
                    runtime_backend_code(active_backend));
                dense_opts.n_gpu_layers = model_params.n_gpu_layers;
                dense_opts.no_host      = model_params.no_host;
                dense_opts.pure_mmap    = (model_params.load_mode == LLAMA_LOAD_MODE_MMAP);
                dense_opts.tight_vmem   = tight_vmem;
                LOGi("Dense Server-First opt-in active: routing dense model through embedded server_context (backend=%s, ngl=%d)",
                     dense_opts.backend_code.c_str(), dense_opts.n_gpu_layers);
            }
            auto runtime = std::make_unique<MoeRuntime>(
                model_path, g_experts_path, memory_budget_mb, g_requested_context_size,
                g_image_min_tokens, g_image_max_tokens,
                g_moe && g_elastic_resize_enabled.load(std::memory_order_acquire),
                std::move(dense_opts));
            runtime->setSamplingTemperature(
                g_sampling_temperature.load(std::memory_order_acquire));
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
            std::shared_ptr<llama_kv_snapshot_store> snap_store;
            std::shared_ptr<std::atomic<bool>>       snap_flag;
            {
                std::lock_guard<std::mutex> lock(g_session_kv_snap_mtx);
                if (!g_session_kv_snap_store && !g_session_kv_snap_dir.empty()) {
                    llama_kv_snapshot_store_config cfg{};
                    cfg.snapshot_dir = g_session_kv_snap_dir;
                    cfg.max_bytes    = g_session_kv_snap_max_bytes;
                    cfg.max_entries  = k_session_kv_snap_max_entries;
                    g_session_kv_snap_store = std::make_shared<llama_kv_snapshot_store>(cfg);
                }
                snap_store = (g_session_kv_snap_store && g_session_kv_snap_store->is_open())
                    ? g_session_kv_snap_store
                    : nullptr;
                snap_flag  = g_session_kv_snap_enabled;
            }
            runtime->setSessionKvSnapshotStore(
                std::move(snap_store), std::move(snap_flag), k_session_kv_snap_min_tokens);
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
        return 0; // The CLI core loads target, draft and vision together in prepare().
    }

    auto *model = llama_model_load_from_file(model_path, model_params);
    if (!model && active_backend == RuntimeBackend::GPU_VULKAN) {
        LOGw("Vulkan GPU model load failed; retrying on CPU fallback");
        llama_model_params cpu_params = llama_model_default_params();
        configure_cpu_params(cpu_params, large_file_mmap);
        model = llama_model_load_from_file(model_path, cpu_params);
        if (model) {
            std::lock_guard<std::mutex> lk(g_backend_mu);
            g_active_backend = RuntimeBackend::CPU;
            g_backend_description = large_file_mmap ? "CPU (ARM KleidiAI, mmap)" : "CPU (ARM KleidiAI)";
        }
    }
    std::string loaded_path = model_path_utf.str();
    model_path_utf.release();
    if (!model) {
        LOGe("%s: llama_model_load_from_file returned null! Check logcat for llama.cpp internal errors.", __func__);
        set_last_error("llama_model_load_from_file returned null");
        return 2;
    }
    g_model = model;
    g_loaded_model_path = std::move(loaded_path);
    g_loaded_mmproj_path.clear();
    LOGi("%s: Model loaded successfully on %s!", __func__, runtime_backend_code(g_active_backend));
    return 0;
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
    if (g_moe_runtime) {
        ScopedJniUtfChars path(env, jmmproj_path);
        if (!path) {
            set_last_error("Invalid mmproj path");
            return 1;
        }
        try {
            g_moe_runtime->setVisionPath(path.c_str());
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
    if (!g_model) {
        LOGe("%s: Base model must be loaded first!", __func__);
        set_last_error("Base model must be loaded first");
        return 1;
    }

    ScopedJniUtfChars mmproj_path_utf(env, jmmproj_path);
    if (!mmproj_path_utf) {
        set_last_error("Invalid mmproj path");
        return 1;
    }
    const char * mmproj_path = mmproj_path_utf.c_str();
    LOGd("%s: Loading mmproj from: \n%s\n", __func__, mmproj_path);

    mtmd_context_params mparams = mtmd_context_params_default();
    char architecture[64] = {};
    llama_model_meta_val_str(g_model, "general.architecture", architecture, sizeof(architecture));
    const RuntimeBackend active_backend = g_active_backend;
    const bool tight_vmem = (active_backend == RuntimeBackend::NPU_HEXAGON) && tight_htp_vmem();
    mobiinfer::ScopedEnvGuard mtmd_env_guard;
    if (active_backend == RuntimeBackend::NPU_HEXAGON) {
        const bool htp0_available = (ggml_backend_dev_by_name("HTP0") != nullptr);
        mparams.use_gpu = mobiinfer::is_htp_dense_vlm_arch(architecture) && !tight_vmem && htp0_available;
        mtmd_env_guard.set_or_unset("MTMD_BACKEND_DEVICE", mparams.use_gpu, "HTP0");
    } else if (active_backend == RuntimeBackend::GPU_VULKAN) {
        ggml_backend_dev_t vk0 = mobiinfer::find_vulkan_gpu_device();
        mparams.use_gpu = (vk0 != nullptr);
        mtmd_env_guard.set_or_unset("MTMD_BACKEND_DEVICE", vk0 != nullptr,
                                    vk0 ? ggml_backend_dev_name(vk0) : nullptr);
    } else {
        mparams.use_gpu = false;
        mtmd_env_guard.unset("MTMD_BACKEND_DEVICE");
    }
    LOGi("Vision backend request: architecture=%s tight_vmem=%d active=%s use_gpu=%d",
         architecture, tight_vmem ? 1 : 0, runtime_backend_code(active_backend),
         mparams.use_gpu ? 1 : 0);
    mparams.print_timings = false;

    g_image_max_slice_nums       = (jint) jimage_max_slice_nums;
    mparams.image_max_slice_nums = g_image_max_slice_nums;

    mparams.n_threads = N_THREADS;
    if (g_image_max_tokens > 0) mparams.image_max_tokens = g_image_max_tokens;
    if (g_image_min_tokens > 0) {
        mparams.image_min_tokens = (g_image_max_tokens > 0)
            ? std::min(g_image_min_tokens, g_image_max_tokens)
            : g_image_min_tokens;
    }
    if (tight_vmem) {
        // Keep the image-token budget inside the reduced context. Without
        // this, a 3072x4096 photo expands to ~4M pixels / 9 slices and the
        // prefill runs past n_ctx, aborting with an M-RoPE position error.
        // Applied as a hard ceiling so lower user presets (e.g. 256/512) are
        // preserved while higher/unbounded requests stay capped.
        const int capped_max = (mparams.image_max_tokens > 0)
            ? std::min(mparams.image_max_tokens, TIGHT_VMEM_IMAGE_MAX_TOKENS)
            : TIGHT_VMEM_IMAGE_MAX_TOKENS;
        mparams.image_max_tokens = capped_max;
        if (mparams.image_min_tokens > capped_max) {
            mparams.image_min_tokens = -1;
        }
        LOGi("Tight-VMEM vision: image_max_tokens capped to %d",
             mparams.image_max_tokens);
    }

    g_ctx_vision = mtmd_init_from_file(mmproj_path, g_model, mparams);
    if (!g_ctx_vision && mparams.use_gpu &&
        (active_backend == RuntimeBackend::GPU_VULKAN ||
         active_backend == RuntimeBackend::NPU_HEXAGON)) {
        LOGw("%s: %s vision init failed; retrying mmproj on CPU",
             __func__, runtime_backend_code(active_backend));
        mparams.use_gpu = false;
        mtmd_env_guard.unset("MTMD_BACKEND_DEVICE");
        g_ctx_vision = mtmd_init_from_file(mmproj_path, g_model, mparams);
    }
    mtmd_env_guard.restore();
    std::string loaded_mmproj = mmproj_path_utf.str();
    mmproj_path_utf.release();

    if (!g_ctx_vision) {
        LOGe("%s: Failed to load mmproj model!", __func__);
        set_last_error("mtmd_init_from_file failed");
        return 2;
    }
    g_loaded_mmproj_path = std::move(loaded_mmproj);

    // mtmd_get_minicpmv_version() was a fork-only API that lived in the
    // demo-private mtmd-ios.h.  Upstream master mtmd does not expose the
    // mmproj's MiniCPM-V family version.  The Kotlin layer now sets
    // g_minicpmv_version explicitly via setMinicpmvVersionNative() based
    // on the selected ModelInfo id (4.6 -> 46).  See iOS opt-r1's
    // MBHomeViewController+LoadModel.swift for the symmetric move.

    LOGi("%s: mmproj model loaded successfully! Vision: %s, slice-cap: %d (applied)",
         __func__,
         mtmd_support_vision(g_ctx_vision) ? "yes" : "no",
         g_image_max_slice_nums);
    return 0;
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

// Returns the MiniCPM-V family version of the currently loaded mmproj
// (0 if no mmproj is loaded).  Backed by [setMinicpmvVersionNative]: the
// Kotlin layer infers the version from the selected ModelInfo id (4.6 ->
// 46) and pushes it down after loadMmproj.  Replaces the legacy
// mtmd_get_minicpmv_version() introspection that the fork mtmd-ios.h used
// to expose but upstream master mtmd removed.
extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_getMinicpmvVersionNative(JNIEnv * /*env*/, jobject) {
    return jni_guard::jni_catch_all(
        []() -> jint { return (jint) g_minicpmv_version; },
        static_cast<jint>(0),
        [](const char * msg) { LOGe("getMinicpmvVersionNative threw: %s", msg); });
}

// Kotlin-driven setter for the mmproj version (see comment on
// getMinicpmvVersionNative).  Affects prepare()'s n_ctx selection and
// the assistant-turn prefix logic; should be called immediately after
// loadMmproj() succeeds.  Passing 0 disables both branches.
extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setMinicpmvVersionNative(JNIEnv * /*env*/,
                                                                      jobject,
                                                                      jint jversion) {
    jni_guard::jni_catch_all_void(
        [jversion]() {
            g_minicpmv_version = (int) jversion;
            LOGi("setMinicpmvVersionNative: minicpmv_version set to %d", g_minicpmv_version);
        },
        [](const char * msg) { LOGe("setMinicpmvVersionNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setImageMaxSliceNumsNative(JNIEnv * /*env*/,
                                                                        jobject,
                                                                        jint jn) {
    jni_guard::jni_catch_all_void(
        [jn]() {
            g_image_max_slice_nums = (int) jn;
            if (g_ctx_vision) {
                mtmd_set_image_max_slice_nums(g_ctx_vision, g_image_max_slice_nums);
                LOGi("setImageMaxSliceNumsNative: image_max_slice_nums set to %d (applied)", g_image_max_slice_nums);
            } else {
                LOGi("setImageMaxSliceNumsNative: image_max_slice_nums set to %d (stored)", g_image_max_slice_nums);
            }
        },
        [](const char * msg) { LOGe("setImageMaxSliceNumsNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setEnableThinkingNative(JNIEnv * /*env*/,
                                                                     jobject,
                                                                     jboolean jenable) {
    jni_guard::jni_catch_all_void(
        [jenable]() {
            g_enable_thinking = (bool) jenable;
            if (g_moe_runtime) g_moe_runtime->setThinking(g_enable_thinking);
            LOGi("setEnableThinkingNative: enable_thinking=%d", (int) g_enable_thinking);
        },
        [](const char * msg) { LOGe("setEnableThinkingNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setSamplingTemperatureNative(JNIEnv * /*env*/,
                                                                 jobject,
                                                                 jfloat jtemp) {
    jni_guard::jni_catch_all_void(
        [jtemp]() {
            const float sanitized = mobiinfer::sanitize_ui_sampling_temperature((float) jtemp);
            g_sampling_temperature.store(sanitized, std::memory_order_release);
            LOGi("setSamplingTemperatureNative: sampling_temperature=%.1f", (double) sanitized);
        },
        [](const char * msg) { LOGe("setSamplingTemperatureNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setResidualProjectionNative(JNIEnv * env,
                                                                jobject,
                                                                jstring jpath,
                                                                jfloat jscale) {
    return jni_guard::jni_catch_all(
        [&]() -> jint {
            const float scale = (float) jscale;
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
            } else if (g_model) {
                if (scale == 0.0f) {
                    ok = (llama_model_set_residual_proj_scale(g_model, 0.0f) == 0);
                } else {
                    ok = (llama_model_load_residual_proj(g_model, path.c_str(), scale) == 0);
                }
            }

            if (!ok) {
                std::lock_guard<std::mutex> lock(g_residual_proj_mtx);
                g_residual_proj_path = prev_path;
                g_residual_proj_scale = prev_scale;
                LOGw("setResidualProjectionNative: failed to apply residual projection (scale=%.2f)", (double) scale);
                return -1;
            }

            LOGi("setResidualProjectionNative: scale=%.2f has_path=%d", (double) scale, !path.empty() ? 1 : 0);
            return 0;
        },
        static_cast<jint>(-1),
        [](const char * msg) { LOGe("setResidualProjectionNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setImageTokenLimitsNative(JNIEnv * /*env*/,
                                                              jobject,
                                                              jint min_tokens,
                                                              jint max_tokens) {
    jni_guard::jni_catch_all_void(
        [min_tokens, max_tokens]() {
            g_image_min_tokens = (int) min_tokens;
            g_image_max_tokens = (int) max_tokens;
            int eff_min = g_image_min_tokens;
            int eff_max = g_image_max_tokens;
            const bool tight_vmem = (g_active_backend == RuntimeBackend::NPU_HEXAGON) && tight_htp_vmem();
            if (tight_vmem) {
                eff_max = (eff_max > 0)
                    ? std::min(eff_max, TIGHT_VMEM_IMAGE_MAX_TOKENS)
                    : TIGHT_VMEM_IMAGE_MAX_TOKENS;
                if (eff_min > eff_max) {
                    eff_min = eff_max;
                }
            }
            if (g_moe_runtime) {
                g_moe_runtime->setImageTokenLimits(eff_min, eff_max);
            } else if (g_ctx_vision) {
                mtmd_set_image_token_limits(g_ctx_vision, eff_min, eff_max);
            }
            LOGi("setImageTokenLimitsNative: image_tokens=%d..%d (effective=%d..%d, tight_vmem=%d)",
                 g_image_min_tokens, g_image_max_tokens, eff_min, eff_max,
                 tight_vmem ? 1 : 0);
        },
        [](const char * msg) { LOGe("setImageTokenLimitsNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setElasticResizeEnabledNative(JNIEnv * /*env*/,
                                                                  jobject,
                                                                  jboolean enabled) {
    jni_guard::jni_catch_all_void(
        [enabled]() {
            g_elastic_resize_enabled.store(enabled != JNI_FALSE, std::memory_order_release);
            LOGi("setElasticResizeEnabledNative: elastic_resize=%d", enabled != JNI_FALSE ? 1 : 0);
        },
        [](const char * msg) { LOGe("setElasticResizeEnabledNative threw: %s", msg); });
}

static llama_context *init_context(llama_model *model, const int n_ctx = DEFAULT_CONTEXT_SIZE) {
    if (!model) {
        LOGe("%s: model cannot be null", __func__);
        return nullptr;
    }

    LOGi("%s: Using %d threads (aligned with iOS demo MTMDParams)", __func__, N_THREADS);

    llama_context_params ctx_params = llama_context_default_params();
    const int trained_context_size = llama_model_n_ctx_train(model);
    const bool low_vmem = (g_active_backend == RuntimeBackend::NPU_HEXAGON) && tight_htp_vmem();
    int effective_n_ctx = n_ctx;
    if (trained_context_size > 0 && effective_n_ctx > trained_context_size) {
        LOGw("%s: requested n_ctx=%d exceeds model n_ctx_train=%d; clamping to %d",
             __func__, effective_n_ctx, trained_context_size, trained_context_size);
        effective_n_ctx = trained_context_size;
    }
    if (low_vmem && effective_n_ctx > TIGHT_VMEM_CONTEXT_SIZE) {
        LOGw("%s: clamping dense n_ctx=%d -> %d on low-VMEM Hexagon device",
             __func__, effective_n_ctx, TIGHT_VMEM_CONTEXT_SIZE);
        effective_n_ctx = TIGHT_VMEM_CONTEXT_SIZE;
    }
    ctx_params.n_ctx = effective_n_ctx;
    ctx_params.n_batch = g_batch_size;
    ctx_params.n_ubatch = (g_active_backend == RuntimeBackend::NPU_HEXAGON)
        ? g_batch_size
        : std::min(g_batch_size, 256);
    if (g_active_backend != RuntimeBackend::NPU_HEXAGON) {
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    bool use_q8_kv = [&]() {
        const std::string kv_prop = mobiinfer::read_android_kv_type_prop();
        if (!kv_prop.empty()) {
            return kv_prop == "q8_0" || kv_prop == "Q8_0" || kv_prop == "q8";
        }
        return moe_should_use_q8_kv(effective_n_ctx, low_vmem);
    }();
    if (effective_n_ctx > 32768 && !low_vmem && !use_q8_kv) {
        LOGw("%s: forcing Q8_0 KV cache for ultra-long context (%d)", __func__, effective_n_ctx);
        use_q8_kv = true;
    }
    if (use_q8_kv) {
        ctx_params.type_k = GGML_TYPE_Q8_0;
        ctx_params.type_v = GGML_TYPE_Q8_0;
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    mobiinfer::RuntimeKvPagedConfig kv_paged_cfg{};
    g_dense_sampling_override = {};
    if (!g_loaded_model_path.empty()) {
        const size_t slash = g_loaded_model_path.find_last_of('/');
        const std::string model_dir = (slash == std::string::npos)
            ? std::string(".")
            : g_loaded_model_path.substr(0, slash);
        std::string parse_err;
        kv_paged_cfg = mobiinfer::load_runtime_kv_paged_config(model_dir, &parse_err);
        if (!parse_err.empty()) {
            LOGw("%s: ignoring malformed runtime.json in %s: %s",
                 __func__, model_dir.c_str(), parse_err.c_str());
        } else {
            g_dense_sampling_override = mobiinfer::load_runtime_sampling_override(model_dir);
        }
    }
    const KvPagedPolicy kv_paged = mobiinfer::resolve_runtime_kv_paged_policy(
            effective_n_ctx, kv_paged_cfg, low_vmem);
    ctx_params.kv_paged            = kv_paged.enabled;
    ctx_params.kv_paged_explicit   = true;
    ctx_params.kv_page_size        = kv_paged.page_size;
    ctx_params.kv_paged_init_pages = kv_paged.init_pages;
    LOGi("%s: n_ctx=%d n_batch=%d n_ubatch=%d kv_type=%s kv_paged=%d(%u/%u)",
         __func__, effective_n_ctx, ctx_params.n_batch, ctx_params.n_ubatch,
         ggml_type_name(ctx_params.type_k),
         kv_paged.enabled ? 1 : 0, kv_paged.page_size, kv_paged.init_pages);
    ctx_params.n_threads = N_THREADS;
    ctx_params.n_threads_batch = N_THREADS;
    ctx_params.no_perf = false;
    auto *context = llama_init_from_model(g_model, ctx_params);
    auto & pressure = mobiinfer::pressure_controller();
    if (context == nullptr) {
        LOGe("%s: llama_new_context_with_model() returned null)", __func__);
        pressure.set_kv_paged(false);
        pressure.set_kv_streaming_pinned(false);
    } else {
        pressure.apply_kv_offload_dir(context);
        const bool streaming_upfront = kv_paged.enabled && !low_vmem &&
            effective_n_ctx > kUltraLongStreamingCtxThreshold;
        if (streaming_upfront) {
            const size_t saved = llama_context_kv_flash_offload(context, /*idle_full_evict=*/false);
            LOGi("%s: upfront streaming KV offload for n_ctx=%d: saved=%.2f MiB (%zu bytes)",
                 __func__, effective_n_ctx, saved / (1024.0 * 1024.0), saved);
        }
        pressure.set_kv_paged(kv_paged.enabled);
        pressure.set_kv_streaming_pinned(streaming_upfront);
        {
            mobiinfer::AndroidEffectiveConfigSummary summary{};
            summary.runtime_mode  = "dense";
            summary.backend       = runtime_backend_code(g_active_backend);
            summary.budget_mb     = 0;
            summary.context_size  = effective_n_ctx;
            summary.kv_type_k     = ggml_type_name(ctx_params.type_k);
            summary.kv_type_v     = ggml_type_name(ctx_params.type_v);
            summary.kv_paged      = kv_paged.enabled;
            summary.kv_page_size  = kv_paged.page_size;
            summary.kv_init_pages = kv_paged.init_pages;
            summary.kv_streaming  = streaming_upfront;
            summary.thinking      = g_enable_thinking;
            summary.elastic       = false;
            summary.chunk_paging  = false;
            summary.cache_slots   = 0;
            summary.prefetch      = 0;
            summary.ubatch        = ctx_params.n_ubatch;
            summary.draft_n_max   = 0;
            summary.guarded_envs  = 0;
            LOGi("%s", mobiinfer::format_android_effective_config(summary).c_str());
        }
    }
    return context;
}

static common_sampler *new_sampler(float temp) {
    const auto eff = mobiinfer::resolve_effective_sampling(temp, g_dense_sampling_override);
    common_params_sampling sparams;
    sparams.temp = eff.temp;
    sparams.top_k = eff.top_k;
    sparams.top_p = eff.top_p;
    sparams.penalty_repeat = eff.penalty_repeat;
    sparams.seed = eff.seed;
    sparams.user_sampling_config |=
        COMMON_PARAMS_SAMPLING_CONFIG_TEMP |
        COMMON_PARAMS_SAMPLING_CONFIG_TOP_K |
        COMMON_PARAMS_SAMPLING_CONFIG_TOP_P |
        COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT;
    return common_sampler_init(g_model, sparams);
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
                std::lock_guard<std::mutex> lk(g_backend_mu);
                if (g_active_backend != RuntimeBackend::CPU) {
                    g_active_backend = RuntimeBackend::CPU;
                    g_backend_description = "CPU (ARM KleidiAI)";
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
    // MiniCPM-V-4.6 video understanding (up to 64 frames per turn) needs
    // a larger KV budget than the 4096 default; everything else stays at
    // 4096 to keep memory pressure low on older / non-vision models.
    // Matches the iOS demo's MTMDParams.nCtx = 8192 on V46MultiModel.
    const bool is_v46 = (g_minicpmv_version == 46) ||
                        (g_minicpmv_version == 460) ||
                        (g_minicpmv_version == 461);
    const int  n_ctx  = g_requested_context_size > 0
                      ? g_requested_context_size
                      : (g_moe ? 2048 : (is_v46 ? V46_CONTEXT_SIZE : DEFAULT_CONTEXT_SIZE));
    LOGi("%s: minicpmv_version=%d -> n_ctx=%d", __func__, g_minicpmv_version, n_ctx);

    auto *context = init_context(g_model, n_ctx);
    if (!context && g_active_backend == RuntimeBackend::GPU_VULKAN && !g_loaded_model_path.empty()) {
        LOGw("%s: Vulkan context prepare failed (n_ctx=%d); reloading model on CPU fallback", __func__, n_ctx);
        if (g_ctx_vision) {
            mtmd_free(g_ctx_vision);
            g_ctx_vision = nullptr;
        }
        if (g_model) {
            llama_model_free(g_model);
            g_model = nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(g_backend_mu);
            g_active_backend = RuntimeBackend::CPU;
            g_backend_description = "CPU (ARM KleidiAI)";
        }
        llama_model_params cpu_params = llama_model_default_params();
        cpu_params.n_gpu_layers = 0;
        cpu_params.devices = g_cpu_only_devices;
        cpu_params.use_mmap = true;
        g_model = llama_model_load_from_file(g_loaded_model_path.c_str(), cpu_params);
        if (g_model) {
            if (!g_loaded_mmproj_path.empty()) {
                mobiinfer::ScopedEnvGuard cpu_mtmd_guard;
                mtmd_context_params mparams = mtmd_context_params_default();
                mparams.use_gpu = false;
                cpu_mtmd_guard.unset("MTMD_BACKEND_DEVICE");
                mparams.print_timings = false;
                mparams.image_max_slice_nums = g_image_max_slice_nums;
                mparams.n_threads = N_THREADS;
                if (g_image_max_tokens > 0) mparams.image_max_tokens = g_image_max_tokens;
                if (g_image_min_tokens > 0) {
                    mparams.image_min_tokens = (g_image_max_tokens > 0)
                        ? std::min(g_image_min_tokens, g_image_max_tokens)
                        : g_image_min_tokens;
                }
                g_ctx_vision = mtmd_init_from_file(g_loaded_mmproj_path.c_str(), g_model, mparams);
                cpu_mtmd_guard.restore();
                if (!g_ctx_vision) {
                    LOGe("%s: CPU fallback failed to reload mmproj", __func__);
                    set_last_error("CPU fallback failed to reload mmproj");
                    return 1;
                }
            }
            context = init_context(g_model, n_ctx);
        }
    }
    if (!context) {
        set_last_error("llama_init_from_model returned null");
        return 1;
    }
    g_context = context;
    g_n_ctx = (int) llama_n_ctx(context);
    g_batch = llama_batch_init(g_batch_size, 0, 1);
    g_chat_templates = common_chat_templates_init(g_model, "");
    const float initial_temp = g_sampling_temperature.load(std::memory_order_acquire);
    g_sampler = new_sampler(initial_temp);
    g_sampler_applied_temp = initial_temp;
    return 0;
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

constexpr const char *ROLE_SYSTEM       = "system";
constexpr const char *ROLE_USER         = "user";
constexpr const char *ROLE_ASSISTANT    = "assistant";

static std::vector<common_chat_msg> chat_msgs;
static llama_pos system_prompt_position;
static llama_pos current_position;
static llama_pos generation_start_position;
static bool g_context_truncated = false;
static bool g_image_prefilled = false;
static bool g_vision_mode = false;

static void reset_long_term_states(const bool clear_kv_cache = true) {
    chat_msgs.clear();
    system_prompt_position = 0;
    current_position = 0;
    g_context_truncated = false;
    g_image_prefilled = false;
    g_vision_mode = false;
    g_dense_turn_active = false;
    g_dense_turn_kv_written = false;
    g_dense_turn_context_shifted = false;
    g_native_reload_required.store(false, std::memory_order_release);

    if (clear_kv_cache && g_context)
        llama_memory_clear(llama_get_memory(g_context), false);
}

static const char * assistant_turn_prefix() {
    return mobiinfer::assistant_turn_prefix(g_minicpmv_version, g_enable_thinking);
}

static bool shift_context(int required) {
    llama_memory_t memory = llama_get_memory(g_context);
    // Multi-position RoPE cannot shift. Check before removing any history.
    if (!memory || !llama_memory_can_shift(memory) || current_position - system_prompt_position < required) {
        LOGw("%s: cannot free %d context positions", __func__, required);
        return false;
    }
    int n_discard = (current_position - system_prompt_position) / 2;
    // The system block (which carries the tools when a template renders them)
    // must survive as long as possible: only drop conversation history.
    n_discard = std::max(n_discard, required);
    if (!llama_memory_seq_rm(memory, 0, system_prompt_position, system_prompt_position + n_discard)) {
        return false;
    }
    llama_memory_seq_add(memory, 0, system_prompt_position + n_discard, current_position, -n_discard);
    current_position -= n_discard;
    LOGi("%s: Context shifting done! Current position: %d", __func__, current_position);
    return true;
}

using mobiinfer::safe_chat_format_single;
using mobiinfer::safe_chat_templates_apply;

static std::string chat_add_and_format(const std::string &role, const std::string &content,
                                       bool exclude_from_template = false) {
    common_chat_msg new_msg;
    new_msg.role = role;
    new_msg.content = content;

    // Tool schemas are rendered only by common_chat_templates_apply(), so a
    // tool-aware system turn is formatted through the full apply path. The
    // formatter derives the whole prompt from the message list, so the new
    // message must be part of it.
    common_chat_templates_inputs inputs;
    inputs.add_generation_prompt = role == ROLE_USER;
    inputs.use_jinja = true;
    // Same toggle as assistant_turn_prefix()/the thinking suffix: the
    // template must agree with the assistant prefix we decode against.
    inputs.enable_thinking = g_enable_thinking;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    for (const auto & msg : chat_msgs) {
        inputs.messages.push_back(msg);
    }
    if (!exclude_from_template) {
        inputs.messages.push_back(new_msg);
    }

    std::string formatted;
    const bool tools = role == ROLE_SYSTEM && !g_tool_schemas_pending_json.empty();
    if (tools) {
        try {
            const auto parsed = nlohmann::ordered_json::parse(g_tool_schemas_pending_json);
            inputs.tools = common_chat_tools_parse_oaicompat(parsed);
        } catch (const std::exception & e) {
            LOGe("%s: bad tool schema JSON: %s", __func__, e.what());
        }
    }
    if (role == ROLE_SYSTEM) {
        // Tool-aware turn: render the system message together with the whole
        // replayed history in one apply() call. Per-message formatting cannot
        // express tool_calls / tool results, so it is only used without tools.
        if (!inputs.tools.empty()) {
            std::vector<common_chat_msg> messages;
            messages.push_back(new_msg);
            messages.insert(messages.end(), g_tool_history.begin(), g_tool_history.end());
            inputs.messages = std::move(messages);
            inputs.add_generation_prompt = false;
        }
        const auto applied = safe_chat_templates_apply(g_chat_templates.get(), inputs);
        formatted = applied.prompt;
        LOGi("%s: system turn rendered with %zu tool(s), %zu history message(s); starts with: %.400s",
             __func__, inputs.tools.size(), inputs.messages.size(), formatted.c_str());
        if (!inputs.tools.empty() && formatted.find("\"generate_image\"") == std::string::npos) {
            LOGe("%s: tool schema was passed but the system block has no generate_image "
                 "definition - this model's template does not render tools; the text "
                 "instructions are the only guidance", __func__);
        }
    } else if (role == ROLE_USER) {
        if (g_tool_schemas_json.empty()) {
            // Plain path: no tool definition can be rendered, so fall back to
            // the same shape the non-tool branch uses.
            formatted = g_ctx_vision
                ? std::string("<|im_start|>user\n") + content + "<|im_end|>\n" + assistant_turn_prefix()
                : content;
            common_chat_msg new_msg;
            new_msg.role = ROLE_USER;
            new_msg.content = content;
            chat_msgs.push_back(new_msg);
            LOGi("%s: user turn formatted WITHOUT tools (schema empty)", __func__);
            return formatted;
        }
        // Live turn under a tool-aware prompt: the same renderer as above,
        // otherwise the model would see tool_calls history on reload but a
        // hand-written "<tool_call>" text during the session.
        std::vector<common_chat_msg> messages;
        common_chat_msg system;
        system.role = ROLE_SYSTEM;
        system.content = g_system_prompt_text;
        messages.push_back(std::move(system));
        messages.insert(messages.end(), g_tool_history.begin(), g_tool_history.end());
        messages.push_back(new_msg);
        inputs.messages = std::move(messages);
        inputs.add_generation_prompt = true;
        try {
            const auto parsed_tools = nlohmann::ordered_json::parse(g_tool_schemas_json);
            inputs.tools = common_chat_tools_parse_oaicompat(parsed_tools);
        } catch (const std::exception & e) {
            LOGe("%s: bad tool schema JSON: %s", __func__, e.what());
        }
        formatted = safe_chat_templates_apply(g_chat_templates.get(), inputs).prompt;
        LOGi("%s: user turn rendered with %zu tool(s) and %zu history message(s)",
             __func__, inputs.tools.size(), inputs.messages.size());
    } else {
        formatted = safe_chat_format_single(
                g_chat_templates.get(), chat_msgs, new_msg, role == ROLE_USER, true);
    }
    chat_msgs.push_back(new_msg);
    LOGi("%s: Formatted and added %s message: \n%s\n", __func__, role.c_str(), formatted.c_str());
    return formatted;
}

static llama_pos stop_generation_position;
static std::string cached_token_chars;
static std::ostringstream assistant_ss;

static void reset_short_term_states() {
    stop_generation_position = 0;
    cached_token_chars.clear();
    assistant_ss.str("");
}

static void begin_dense_turn_transaction() {
    g_dense_turn_active = true;
    g_dense_turn_kv_written = false;
    g_dense_turn_context_shifted = false;
    g_dense_turn_chat_msgs_before = chat_msgs.size();
    g_dense_turn_prefix_position = current_position;
    g_dense_turn_image_prefilled_before = g_image_prefilled;
    g_native_reload_required.store(false, std::memory_order_release);
}

static bool rollback_dense_turn_transaction() {
    if (!g_dense_turn_active) {
        return true;
    }
    if (g_dense_turn_context_shifted) {
        LOGe("%s: cancellation followed context compaction; model reload required", __func__);
        g_native_reload_required.store(true, std::memory_order_release);
        return false;
    }
    if (g_dense_turn_kv_written) {
        llama_memory_t memory = g_context ? llama_get_memory(g_context) : nullptr;
        if (!memory || !llama_memory_seq_rm(memory, 0, g_dense_turn_prefix_position, -1)) {
            LOGe("%s: KV rollback rejected at prefix %d; model reload required",
                 __func__, (int) g_dense_turn_prefix_position);
            g_native_reload_required.store(true, std::memory_order_release);
            return false;
        }
        current_position = g_dense_turn_prefix_position;
    }
    if (chat_msgs.size() > g_dense_turn_chat_msgs_before) {
        chat_msgs.resize(g_dense_turn_chat_msgs_before);
    }
    cached_token_chars.clear();
    assistant_ss.str("");
    assistant_ss.clear();
    g_image_prefilled = g_dense_turn_image_prefilled_before;
    generation_start_position = current_position;
    stop_generation_position = current_position;
    g_dense_turn_active = false;
    g_dense_turn_kv_written = false;
    g_dense_turn_context_shifted = false;
    return true;
}

static std::string dense_visible_answer(const std::string & raw) {
    const size_t open = raw.find("<think>");
    if (open == std::string::npos) {
        return raw;
    }
    const size_t close = raw.find("</think>", open + 7);
    if (close == std::string::npos) {
        return {};
    }
    std::string answer = raw.substr(0, open) + raw.substr(close + 8);
    while (!answer.empty() && (answer.front() == '\n' || answer.front() == '\r')) {
        answer.erase(answer.begin());
    }
    return answer;
}

static void commit_dense_partial_assistant_turn() {
    if (!g_dense_turn_active) {
        return;
    }
    if (g_dense_turn_context_shifted) {
        LOGe("%s: partial answer followed context compaction; model reload required", __func__);
        g_native_reload_required.store(true, std::memory_order_release);
        return;
    }
    const std::string assistant_content = dense_visible_answer(assistant_ss.str());
    if (assistant_content.empty()) {
        rollback_dense_turn_transaction();
        return;
    }
    chat_add_and_format(ROLE_ASSISTANT, assistant_content);
    cached_token_chars.clear();
    assistant_ss.str("");
    assistant_ss.clear();
    g_dense_turn_active = false;
    g_dense_turn_kv_written = false;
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

static int decode_tokens_in_batches(
        llama_context *context,
        llama_batch &batch,
        const llama_tokens &tokens,
        llama_pos start_pos,
        const bool compute_last_logit = false,
        const std::function<void(int32_t, int32_t, int64_t)> & on_progress = {},
        const bool check_cancel = false) {
    const int total_tokens = (int) tokens.size();
    // Reserve the whole prompt before decoding any batch. After compaction
    // both the batch positions and the caller's cursor must use the new base.
    const int required = start_pos + total_tokens - (g_n_ctx - OVERFLOW_HEADROOM);
    if (required > 0) {
        if (!shift_context(required)) {
            return 1;
        }
        start_pos = current_position;
        if (g_dense_turn_active) {
            g_dense_turn_prefix_position = start_pos;
            g_dense_turn_context_shifted = true;
        }
    }
    const int step_size = (on_progress && total_tokens > 512)
        ? std::min(g_batch_size, 512)
        : g_batch_size;
    const auto t_start = std::chrono::steady_clock::now();
    if (on_progress && total_tokens > 0) {
        on_progress(0, total_tokens, 0);
    }
    LOGd("%s: Decode %d tokens starting at position %d", __func__, total_tokens, start_pos);
    for (int i = 0; i < total_tokens; i += step_size) {
        if (check_cancel && g_cancel_generation.load(std::memory_order_acquire)) {
            return 3;
        }
        const int cur_batch_size = std::min(total_tokens - i, step_size);
        common_batch_clear(batch);
        LOGv("%s: Preparing a batch size of %d starting at: %d", __func__, cur_batch_size, i);

        for (int j = 0; j < cur_batch_size; j++) {
            const llama_token token_id = tokens[i + j];
            const llama_pos position = start_pos + i + j;
            const bool want_logit = compute_last_logit && (i + j == total_tokens - 1);
            common_batch_add(batch, token_id, position, {0}, want_logit);
        }

        const int decode_result = llama_decode(context, batch);
        if (decode_result) {
            LOGe("%s: llama_decode failed w/ %d", __func__, decode_result);
            return 1;
        }
        g_dense_turn_kv_written = true;
        if (on_progress) {
            const int64_t elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_start).count();
            on_progress(i + cur_batch_size, total_tokens, elapsed_ms);
            if (check_cancel && g_cancel_generation.load(std::memory_order_acquire)) {
                LOGi("%s: cancellation observed after progress callback at %d/%d",
                     __func__, i + cur_batch_size, total_tokens);
                return 3;
            }
        }
    }
    return 0;
}

static int apply_system_prompt(JNIEnv *env, jstring jsystem_prompt, bool keep_state) {
    clear_last_error();
    if (g_moe_runtime) {
        ScopedJniUtfChars text(env, jsystem_prompt);
        if (!text) {
            return 1;
        }
        std::string prompt_str = text.str();
        text.release();
        try {
            g_moe_runtime->setSystemPrompt(prompt_str);
            return 0;
        } catch (const std::exception & e) {
            LOGe("%s: MoE setSystemPrompt failed: %s", __func__, e.what());
            return 2;
        }
    }
    if (!g_context || !g_chat_templates) {
        LOGe("%s: engine not ready (context=%p templates=%p); refusing system prompt",
             __func__, (void *) g_context, (void *) g_chat_templates.get());
        return 3;
    }
    const auto omp_bt_guard = make_cpu_openmp_blocktime_guard();
    ScopedJniUtfChars system_prompt_utf(env, jsystem_prompt);
    if (!system_prompt_utf) {
        return 1;
    }
    if (!keep_state) {
        reset_short_term_states();
    }

    const char * system_prompt = system_prompt_utf.c_str();
    LOGd("%s: System prompt received: \n%s", __func__, system_prompt);
    std::string formatted_system_prompt = system_prompt_utf.str();

    const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_chat_template) {
        // chat_msgs must hold exactly this system turn: the formatter derives
        // the prompt from the message list, and a stale (or empty) list would
        // drop the system prompt entirely.
        chat_msgs.clear();
        // The text carries the instructions for both paths:
        //  - plain template: it is the system message;
        //  - tool-aware template: it is rendered as message content, and the
        //    machine-readable schema is added by the template on top.
        // Trimming it for tool-aware models left them with the protocol but
        // without the "call the tool for pictures" instruction (and duplicated
        // it when the text was prepended again), which is exactly why a model
        // answered with a picture description instead of calling anything.
        const std::string text = formatted_system_prompt;
        g_system_prompt_text = text;
        // Render FIRST, swap after: chat_add_and_format() decides whether the
        // template renders tools (and whether to splice g_tool_history into
        // the prefill) by looking at g_tool_schemas_pending_json. Swapping
        // before the call emptied it, so the system turn was rendered without
        // any tool definition and the replayed tool history was dropped - the
        // model then could not call the tool at all after a reload.
        formatted_system_prompt = chat_add_and_format(ROLE_SYSTEM, text);
        g_tool_schemas_json.swap(g_tool_schemas_pending_json);
    }
    system_prompt_utf.release();

    if (g_ctx_vision) {
        mtmd_input_text input_text;
        input_text.text = formatted_system_prompt.c_str();
        input_text.add_special = current_position == 0;
        input_text.parse_special = true;

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        int32_t res = mtmd_tokenize(g_ctx_vision, chunks, &input_text, nullptr, 0);
        if (res != 0) {
            LOGe("%s: mtmd_tokenize failed with code %d", __func__, res);
            mtmd_input_chunks_free(chunks);
            return 2;
        }

        llama_pos new_n_past;
        if (mtmd_helper_eval_chunks(g_ctx_vision, g_context, chunks,
                                    current_position, 0, g_batch_size,
                                    true, &new_n_past)) {
            LOGe("%s: mtmd_helper_eval_chunks failed!", __func__);
            mtmd_input_chunks_free(chunks);
            return 2;
        }

        current_position = new_n_past;
        generation_start_position = current_position;
        mtmd_input_chunks_free(chunks);
    } else {
        const auto system_tokens = common_tokenize(g_context, formatted_system_prompt,
                                                   current_position == 0, true);
        for (auto id: system_tokens) {
            LOGv("token: `%s`\t -> `%d`", common_token_to_piece(g_context, id).c_str(), id);
        }

        const int max_batch_size = g_n_ctx - OVERFLOW_HEADROOM;
        if ((int) system_tokens.size() > max_batch_size) {
            LOGe("%s: System prompt too long for context! %d tokens, max: %d",
                 __func__, (int) system_tokens.size(), max_batch_size);
            return 1;
        }

        if (decode_tokens_in_batches(g_context, g_batch, system_tokens, current_position, true)) {
            LOGe("%s: llama_decode() failed!", __func__);
            return 2;
        }

        current_position += (int) system_tokens.size();
    }

    system_prompt_position = current_position;

    // Tool-aware prompts render the generation header as part of the prompt
    // text; decode it now, so the model continues an assistant turn instead
    // of continuing "\n". Without tools the per-message path has already
    // appended the assistant prefix.
    if (!g_tool_schemas_json.empty()) {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.enable_thinking = g_enable_thinking;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.add_generation_prompt = true;
        common_chat_msg system;
        system.role = ROLE_SYSTEM;
        system.content = g_system_prompt_text;
        inputs.messages.push_back(std::move(system));
        try {
            inputs.tools = common_chat_tools_parse_oaicompat(
                nlohmann::ordered_json::parse(g_tool_schemas_json));
        } catch (const std::exception & e) {
            LOGe("%s: bad tool schema JSON: %s", __func__, e.what());
        }
        if (!inputs.tools.empty()) {
            const auto applied = safe_chat_templates_apply(g_chat_templates.get(), inputs);
            if (applied.prompt.find(formatted_system_prompt) == 0) {
                const std::string tail = applied.prompt.substr(formatted_system_prompt.size());
                if (!tail.empty()) {
                    if (g_ctx_vision) {
                        mtmd_input_text gen_text;
                        gen_text.text          = tail.c_str();
                        gen_text.add_special   = false;
                        gen_text.parse_special = true;
                        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
                        if (mtmd_tokenize(g_ctx_vision, chunks, &gen_text, nullptr, 0) != 0) {
                            mtmd_input_chunks_free(chunks);
                            LOGe("%s: mtmd_tokenize failed for the generation prompt", __func__);
                            return 2;
                        }
                        llama_pos new_n_past;
                        if (mtmd_helper_eval_chunks(g_ctx_vision, g_context, chunks,
                                                    current_position, 0, g_batch_size,
                                                    false, &new_n_past)) {
                            mtmd_input_chunks_free(chunks);
                            LOGe("%s: failed to decode the generation prompt", __func__);
                            return 2;
                        }
                        current_position = new_n_past;
                        mtmd_input_chunks_free(chunks);
                    } else {
                        const auto tokens = common_tokenize(g_context, tail, false, true);
                        if (decode_tokens_in_batches(g_context, g_batch, tokens, current_position, false)) {
                            LOGe("%s: failed to decode the generation prompt", __func__);
                            return 2;
                        }
                        current_position += (int) tokens.size();
                    }
                    LOGi("%s: generation prompt decoded at position %d: %.80s",
                         __func__, current_position, tail.c_str());
                }
            } else {
                LOGw("%s: tool-aware apply() differs from the formatted system turn; "
                     "keeping the per-message variant", __func__);
            }
        }
    }
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_processSystemPrompt(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jsystem_prompt
) {
    return jni_guard::jni_catch_all(
        [&]() -> jint { return apply_system_prompt(env, jsystem_prompt, /*keep_state=*/false); },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("processSystemPrompt threw: %s", msg); });
}

// Mid-conversation variant used when the generate_image tool is switched on
// or off: it must not throw away the tokens already in the KV cache.
extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_processSystemPromptKeepStateNative(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jsystem_prompt
) {
    return jni_guard::jni_catch_all(
        [&]() -> jint { return apply_system_prompt(env, jsystem_prompt, /*keep_state=*/true); },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("processSystemPromptKeepStateNative threw: %s", msg); });
}

// Declares the tools the next system prompt should expose, as an
// OpenAI-compatible JSON array of {"type":"function","function":{...}}
// objects ("[]" clears them). Only tool-aware templates render this.
extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setToolSchemasNative(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jtool_schemas
) {
    jni_guard::jni_catch_all_void(
        [&]() {
            g_tool_schemas_pending_json.clear();
            if (jtool_schemas == nullptr) {
                return;
            }
            ScopedJniUtfChars json(env, jtool_schemas);
            if (!json) {
                return;
            }
            const std::string text = json.str();
            json.release();
            if (text != "[]" && !text.empty()) {
                g_tool_schemas_pending_json = text;
            }
            LOGi("setToolSchemasNative: %zu chars of tool schemas queued for the next system prompt",
                 g_tool_schemas_pending_json.size());
        },
        [](const char * msg) { LOGe("setToolSchemasNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_chatTemplateNative(
        JNIEnv *env,
        jobject /*unused*/
) {
    return jni_guard::jni_catch_all(
        [&]() -> jstring {
            if (!g_model) {
                return nullptr;
            }
            const char *tmpl = llama_model_chat_template(g_model, /*name=*/nullptr);
            if (tmpl == nullptr) {
                return nullptr;
            }
            return jni_utf8::new_jstring(env, tmpl);
        },
        static_cast<jstring>(nullptr),
        [](const char * msg) { LOGe("chatTemplateNative threw: %s", msg); });
}

static jint prefill_image_bitmap(mtmd_bitmap * bitmap, const char * caller) {
    if (!bitmap) {
        LOGe("%s: null bitmap", caller);
        return 3;
    }

    mtmd_input_text text;
    // 4.7's image embeddings belong inside the user turn, before its text.
    // Keep the turn open until processUserPrompt appends the question.
    const std::string image_prompt =
        std::string(g_moe && !g_image_prefilled ? "<|im_start|>user\n" : "") + mtmd_default_marker();
    text.text = image_prompt.c_str();
    text.add_special = current_position == 0;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps_cptr[] = { bitmap };
    int32_t res = mtmd_tokenize(g_ctx_vision, chunks, &text,
                                bitmaps_cptr, 1);

    mtmd_bitmap_free(bitmap);

    if (res != 0) {
        LOGe("%s: mtmd_tokenize failed with code %d", caller, res);
        mtmd_input_chunks_free(chunks);
        return 4;
    }

    // Tight-VMEM parts (Hexagon v73/v75) only get n_ctx=2048.  The text path
    // guards against overrunning it with shift_context() inside
    // decode_tokens_in_batches(), but the vision path calls
    // mtmd_helper_eval_chunks() directly: a second image in the same
    // conversation reuses M-RoPE positions that are already occupied in the
    // KV cache and llama_decode() fails with "failed to find a memory slot
    // for batch of size 256" (the turn is then silently dropped by the UI).
    // Reclaim the conversation KV, keeping the system prompt, so every
    // vision turn starts from a clean position range.
    const bool tight_vmem = tight_htp_vmem();
    auto reclaim_vision_context = [&]() {
        LOGi("%s: reclaiming vision KV: position %d -> %d (n_ctx=%d)",
             caller, (int) current_position, (int) system_prompt_position, g_n_ctx);
        llama_memory_seq_rm(llama_get_memory(g_context), 0,
                            system_prompt_position, -1);
        current_position = system_prompt_position;
    };
    if (tight_vmem && current_position > system_prompt_position + 1) {
        reclaim_vision_context();
    }

    llama_pos new_n_past;
    bool eval_failed = mtmd_helper_eval_chunks(g_ctx_vision, g_context, chunks,
                                               current_position, 0, g_batch_size,
                                               false, &new_n_past);
    if (eval_failed && tight_vmem) {
        // Fallback for any position conflict the pre-check could not predict.
        LOGw("%s: image eval failed; retrying once after a full KV reclaim", caller);
        reclaim_vision_context();
        eval_failed = mtmd_helper_eval_chunks(g_ctx_vision, g_context, chunks,
                                              current_position, 0, g_batch_size,
                                              false, &new_n_past);
    }
    if (eval_failed) {
        LOGe("%s: mtmd_helper_eval_chunks failed!", caller);
        mtmd_input_chunks_free(chunks);
        return 5;
    }

    current_position = new_n_past;
    mtmd_input_chunks_free(chunks);
    g_image_prefilled = true;
    g_vision_mode = true;

    LOGi("%s: Image prefilled, current_position: %d", caller, current_position);
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_prefillImage(
        JNIEnv *env,
        jobject /*unused*/,
        jbyteArray jimage_data,
        jint jimage_size
) {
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
            if (!g_ctx_vision) {
                LOGe("prefillImage: mmproj not loaded!");
                return 1;
            }
            if (!g_context) {
                LOGe("prefillImage: context not initialised!");
                return 1;
            }
            const auto omp_bt_guard = make_cpu_openmp_blocktime_guard();

            auto *bitmap = mtmd_helper_bitmap_init_from_buf(
                g_ctx_vision,
                reinterpret_cast<const unsigned char *>(image_bytes.data()),
                static_cast<size_t>(jimage_size)
            );
            image_bytes.release();

            if (!bitmap) {
                LOGe("prefillImage: Failed to create bitmap from image buffer");
                return 3;
            }

            return prefill_image_bitmap(bitmap, "prefillImage");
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
        jint jheight
) {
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
            if (!g_ctx_vision) {
                LOGe("prefillImageRgb: mmproj not loaded!");
                return 1;
            }
            if (!g_context) {
                LOGe("prefillImageRgb: context not initialised!");
                return 1;
            }

            auto * bitmap = mtmd_bitmap_init(
                static_cast<uint32_t>(jwidth),
                static_cast<uint32_t>(jheight),
                reinterpret_cast<const unsigned char *>(rgb_bytes.data()));
            rgb_bytes.release();

            if (!bitmap) {
                LOGe("prefillImageRgb: mtmd_bitmap_init failed for %dx%d",
                     static_cast<int>(jwidth), static_cast<int>(jheight));
                return 3;
            }

            return prefill_image_bitmap(bitmap, "prefillImageRgb");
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
            g_cancel_generation.store(false, std::memory_order_release);
            g_native_reload_required.store(false, std::memory_order_release);
            if (g_moe_runtime) {
                g_moe_runtime->reset();
                return;
            }
            if (!g_model || !g_context) {
                if (env && !env->ExceptionCheck()) {
                    jclass cls = env->FindClass("java/lang/IllegalStateException");
                    if (cls) {
                        env->ThrowNew(cls, "Model is not loaded; reload before resetting the conversation");
                        env->DeleteLocalRef(cls);
                    }
                }
                return;
            }
            reset_long_term_states();
            reset_short_term_states();
            reset_dense_diagnostics();

            common_sampler_free(g_sampler);
            g_sampler = nullptr;
            g_chat_templates.reset();
            // The tool schema is NOT conversation state: it describes the model's
            // capabilities and stays valid across a reset. Clearing it here silently
            // disabled the image tool for every request after "new conversation",
            // because applyChatSystemPrompt() only runs when a model is loaded and
            // nothing re-registered the schema afterwards.
            g_tool_history.clear();
            llama_batch_free(g_batch);
            g_batch = {};
            llama_free(g_context);
            g_context = nullptr;

            auto *context = init_context(g_model, g_n_ctx);
            if (!context) {
                LOGe("fullReset: Failed to reinitialize context!");
                if (env && !env->ExceptionCheck()) {
                    jclass cls = env->FindClass("java/lang/IllegalStateException");
                    if (cls) {
                        env->ThrowNew(cls, "Failed to recreate model context; reload the model");
                        env->DeleteLocalRef(cls);
                    }
                }
                return;
            }
            g_context = context;
            g_batch = llama_batch_init(g_batch_size, 0, 1);
            g_chat_templates = common_chat_templates_init(g_model, "");
            const float reset_temp = g_sampling_temperature.load(std::memory_order_acquire);
            g_sampler = new_sampler(reset_temp);
            g_sampler_applied_temp = reset_temp;

            LOGi("fullReset: Full reset complete - context recreated, KV cache fresh, sampler reinitialized");
        },
        [](const char * msg) { LOGe("fullReset threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeCancelGeneration(JNIEnv *, jobject) {
    jni_guard::jni_catch_all_void(
        []() {
            // Cancellation is a signal only.  KV/history cleanup runs on the
            // llama dispatcher in generateNextToken(), while prompt batches
            // also observe the flag immediately after each progress callback.
            g_cancel_generation.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
            if (g_moe_runtime) {
                g_moe_runtime->requestCancel();
            }
        },
        [](const char * msg) { LOGe("nativeCancelGeneration threw: %s", msg); });
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeConversationNeedsReload(JNIEnv *, jobject) {
    return g_native_reload_required.load(std::memory_order_acquire) ? JNI_TRUE : JNI_FALSE;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_processUserPrompt(
        JNIEnv *env,
        jobject thiz,
        jstring juser_prompt,
        jint n_predict
) {
try {
    clear_last_error();
    g_native_reload_required.store(false, std::memory_order_release);
    g_context_truncated = false;
    reset_dense_diagnostics();
    if (g_moe_runtime) {
        ScopedJniUtfChars text(env, juser_prompt);
        if (!text) {
            g_moe_runtime->resetPerformanceStats();
            return 1;
        }
        const std::string prompt = text.str();
        text.release();
        g_moe_runtime->setSamplingTemperature(
            g_sampling_temperature.load(std::memory_order_acquire));
        try { g_moe_runtime->submit(prompt, n_predict); }
        catch (const std::exception & e) {
            env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
            return 1;
        }
        return 0;
    }
    if (!g_model || !g_context || !g_chat_templates || !g_sampler) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "Model is not ready; reload before sending a prompt");
        return 1;
    }
    const auto omp_bt_guard = make_cpu_openmp_blocktime_guard();
    const float desired_temp = g_sampling_temperature.load(std::memory_order_acquire);
    if (desired_temp != g_sampler_applied_temp) {
        common_sampler * updated = new_sampler(desired_temp);
        if (updated) {
            common_sampler_free(g_sampler);
            g_sampler = updated;
            g_sampler_applied_temp = desired_temp;
            LOGi("%s: live-updated dense sampler temperature to %.1f", __func__, (double) desired_temp);
        }
    }
    ScopedJniUtfChars user_prompt_utf(env, juser_prompt);
    if (!user_prompt_utf) {
        return 1;
    }
    reset_short_term_states();

    const char * const user_prompt = user_prompt_utf.c_str();
    LOGd("%s: User prompt received: \n%s", __func__, user_prompt);

    std::string content_for_format = user_prompt_utf.str();
    user_prompt_utf.release();
    if (content_for_format.empty()) {
        content_for_format = " ";
    }
    begin_dense_turn_transaction();

    std::string formatted_user_prompt;
    // With a tool schema the turn MUST go through the template: the hand-written
    // ChatML below carries neither the tool definitions nor the replayed tool
    // history, so the model was asked to draw with no tool in front of it -
    // that is why a vision model never called generate_image.
    const bool tool_turn = !g_tool_schemas_json.empty() || !g_tool_schemas_pending_json.empty();
    if (g_ctx_vision && tool_turn) {
        formatted_user_prompt = chat_add_and_format(ROLE_USER, content_for_format.c_str());
        LOGi("%s: vision user turn rendered through the tool template (%zu chars)",
             __func__, formatted_user_prompt.size());
        g_image_prefilled = false;
    } else if (g_ctx_vision) {
        // No default system prompt: aligned with iOS opt-r1's MBMtmd.mm.
        // An English-only "You are a helpful assistant." was observed to
        // bias MiniCPM-V into answering Chinese queries in English. The
        // reference Python pipeline (`AutoModel.chat(...)` /
        // `apply_chat_template`) does not inject one either when the
        // caller passes only a user message. If a system message is
        // required it must be added through processSystemPrompt()
        // *before* the first processUserPrompt() call.
        if (!(g_moe && g_image_prefilled)) formatted_user_prompt += "<|im_start|>user\n";
        formatted_user_prompt += content_for_format + "<|im_end|>\n";
        formatted_user_prompt += assistant_turn_prefix();

        common_chat_msg new_msg;
        new_msg.role = ROLE_USER;
        new_msg.content = content_for_format;
        chat_msgs.push_back(new_msg);

        LOGi("%s: Formatted user prompt (mtmd, image=%s, minicpmv=%d): \n%s\n",
             __func__,
             g_image_prefilled ? "yes" : "no",
             g_minicpmv_version,
             formatted_user_prompt.c_str());

        g_image_prefilled = false;
    } else {
        const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
        if (has_chat_template) {
            formatted_user_prompt = chat_add_and_format(ROLE_USER, content_for_format.c_str());
        } else {
            formatted_user_prompt = content_for_format;
        }
        apply_minicpm5_thinking_suffix(formatted_user_prompt);
    }

    if (formatted_user_prompt.size() >= 8 &&
        formatted_user_prompt.compare(formatted_user_prompt.size() - 8, 8, "<think>\n") == 0) {
        cached_token_chars = "<think>\n";
    }

    const int64_t dense_req_start_us = ggml_time_us();
    const int32_t dense_pos_before   = std::max<int32_t>(0, (int32_t) current_position);
    g_dense_diag.request_start_us    = dense_req_start_us;
    g_dense_diag.first_tok_seen      = false;
    g_dense_diag.ctx_shifted         = false;
    g_dense_diag.ttft_ms             = 0.0;

    if (g_ctx_vision) {
        mtmd_input_text text;
        text.text          = formatted_user_prompt.c_str();
        text.add_special   = current_position == 0;
        text.parse_special = true;

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        int32_t res = mtmd_tokenize(g_ctx_vision, chunks, &text, nullptr, 0);
        if (res != 0) {
            LOGe("%s: mtmd_tokenize failed with code %d", __func__, res);
            mtmd_input_chunks_free(chunks);
            return rollback_dense_turn_transaction() ? 2 : 4;
        }

        llama_pos new_n_past;
        if (mtmd_helper_eval_chunks(g_ctx_vision, g_context, chunks,
                                    current_position, 0, g_batch_size,
                                    true, &new_n_past)) {
            LOGe("%s: mtmd_helper_eval_chunks failed!", __func__);
            mtmd_input_chunks_free(chunks);
            return rollback_dense_turn_transaction() ? 2 : 4;
        }

        g_dense_turn_kv_written = true;
        current_position = new_n_past;
        generation_start_position = current_position;
        mtmd_input_chunks_free(chunks);
    } else {
        auto user_tokens = common_tokenize(g_context, formatted_user_prompt, current_position == 0, true);
        for (auto id: user_tokens) {
            LOGv("token: `%s`\t -> `%d`", common_token_to_piece(g_context, id).c_str(), id);
        }

        const int user_prompt_size = (int) user_tokens.size();
        const int max_batch_size = g_n_ctx - OVERFLOW_HEADROOM;
        if (user_prompt_size > max_batch_size) {
            const int skipped_tokens = user_prompt_size - max_batch_size;
            user_tokens.resize(max_batch_size);
            LOGw("%s: User prompt too long! Skipped %d tokens!", __func__, skipped_tokens);
        }

        const int base_pos = (int) current_position;
        const int decode_rc = decode_tokens_in_batches(
                g_context, g_batch, user_tokens, current_position, true,
                [&](int32_t evaluated, int32_t total, int64_t elapsed_ms) {
                    notify_prefill_progress(env, thiz, base_pos + evaluated, base_pos + total, base_pos, elapsed_ms);
                }, true);
        if (decode_rc != 0) {
            if (decode_rc == 3) {
                LOGi("%s: prompt cancelled during prefill", __func__);
                return rollback_dense_turn_transaction() ? 3 : 4;
            }
            LOGe("%s: llama_decode() failed!", __func__);
            return rollback_dense_turn_transaction() ? 2 : 4;
        }

        current_position += (int) user_tokens.size();
        generation_start_position = current_position;
    }

    g_dense_diag.cached_tokens = dense_pos_before;
    g_dense_diag.eval_tokens   = std::max<int32_t>(0, (int32_t) current_position - dense_pos_before);
    g_dense_diag.prompt_tokens = std::max<int32_t>(0, (int32_t) current_position);
    g_dense_diag.prefill_ms    = std::max(0.0, (ggml_time_us() - dense_req_start_us) / 1000.0);
    g_dense_diag.has_turn      = true;

    stop_generation_position = current_position + n_predict;
    return 0;
} catch (const std::exception & e) {
    LOGe("%s: unhandled exception: %s", __func__, e.what());
    if (g_dense_turn_active && !rollback_dense_turn_transaction()) {
        g_native_reload_required.store(true, std::memory_order_release);
    }
    jni_guard::safe_throw_runtime_exception(env, e.what());
    return 1;
} catch (...) {
    LOGe("%s: unhandled unknown exception", __func__);
    if (g_dense_turn_active && !rollback_dense_turn_transaction()) {
        g_native_reload_required.store(true, std::memory_order_release);
    }
    jni_guard::safe_throw_runtime_exception(env, "Unknown native error processing prompt");
    return 1;
}
}


// ---------------------------------------------------------------------------
// Generic (non-MoE / mtmd) conversation restore.
//
// The MoE runtime keeps an in-memory message list and can swap it wholesale.
// The generic path instead has to replay the saved turns into the KV cache,
// re-encoding images through mtmd, so follow-up turns keep both text and image
// context (otherwise a reopened image chat answers as if the image was never
// there).
// ---------------------------------------------------------------------------

static int generic_restore_prefill_image(const std::vector<uint8_t> & image) {
    if (!g_ctx_vision || image.empty()) {
        return 0;
    }
    const auto omp_bt_guard = make_cpu_openmp_blocktime_guard();

    auto * bitmap = mtmd_helper_bitmap_init_from_buf(
        g_ctx_vision, image.data(), image.size());
    if (!bitmap) {
        return 3;
    }

    mtmd_input_text text;
    // Open the user turn once, before its first image; keep it open for text.
    const std::string image_prompt =
        std::string(!g_image_prefilled ? "<|im_start|>user\n" : "") + mtmd_default_marker();
    text.text          = image_prompt.c_str();
    text.add_special   = current_position == 0;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps_cptr[] = { bitmap };
    int32_t res = mtmd_tokenize(g_ctx_vision, chunks, &text, bitmaps_cptr, 1);
    mtmd_bitmap_free(bitmap);
    if (res != 0) {
        mtmd_input_chunks_free(chunks);
        return 4;
    }

    llama_pos new_n_past;
    if (mtmd_helper_eval_chunks(g_ctx_vision, g_context, chunks,
                                current_position, 0, g_batch_size, false, &new_n_past)) {
        mtmd_input_chunks_free(chunks);
        return 5;
    }
    current_position = new_n_past;
    mtmd_input_chunks_free(chunks);
    g_image_prefilled = true;
    g_vision_mode = true;
    return 0;
}

static int generic_restore_eval_text(const std::string & formatted) {
    if (formatted.empty()) {
        return 0;
    }
    const auto omp_bt_guard = make_cpu_openmp_blocktime_guard();
    if (g_ctx_vision) {
        mtmd_input_text text;
        text.text          = formatted.c_str();
        text.add_special   = current_position == 0;
        text.parse_special = true;

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        int32_t res = mtmd_tokenize(g_ctx_vision, chunks, &text, nullptr, 0);
        if (res != 0) {
            mtmd_input_chunks_free(chunks);
            return 2;
        }
        llama_pos new_n_past;
        if (mtmd_helper_eval_chunks(g_ctx_vision, g_context, chunks,
                                    current_position, 0, g_batch_size, false, &new_n_past)) {
            mtmd_input_chunks_free(chunks);
            return 2;
        }
        current_position = new_n_past;
        mtmd_input_chunks_free(chunks);
    } else {
        auto tokens = common_tokenize(g_context, formatted, current_position == 0, true);
        const int max_batch_size = g_n_ctx - OVERFLOW_HEADROOM;
        if ((int) tokens.size() > max_batch_size) {
            tokens.resize(max_batch_size);
        }
        if (decode_tokens_in_batches(g_context, g_batch, tokens, current_position, false)) {
            return 2;
        }
        current_position += (int) tokens.size();
    }
    return 0;
}

static void tool_history_append_image_turn(const std::string & prompt, const std::string & file_name) {
    mobiinfer::append_image_tool_turn(g_tool_history, prompt, file_name);
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_recordImageToolTurnNative(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jprompt,
        jstring jfile_name
) {
    jni_guard::jni_catch_all_void(
        [&]() {
            if (g_moe_runtime || !g_chat_templates) {
                return;
            }
            ScopedJniUtfChars prompt(env, jprompt);
            if (jprompt && !prompt) {
                return; // Pending JVM OutOfMemoryError.
            }
            ScopedJniUtfChars file(env, jfile_name);
            if (jfile_name && !file) {
                return; // Pending JVM OutOfMemoryError.
            }
            const std::string prompt_text = prompt.str();
            const std::string file_text = file.str();
            prompt.release();
            file.release();

            tool_history_append_image_turn(prompt_text, file_text);
            LOGi("recordImageToolTurnNative: recorded image turn, history now %zu messages", g_tool_history.size());
        },
        [](const char * msg) { LOGe("recordImageToolTurnNative threw: %s", msg); });
}

static bool tool_history_begin(const std::vector<RestoreTurn> & turns) {
    mobiinfer::build_tool_history_from_restore_turns(turns, g_tool_history);
    return true;
}

static int generic_restore(const std::vector<RestoreTurn> & turns) {
    if (!g_context) {
        LOGe("%s: context not initialised", __func__);
        return 2;
    }
    if (!g_ctx_vision && !g_chat_templates) {
        LOGe("%s: chat templates not initialised", __func__);
        return 2;
    }
    reset_long_term_states();

    for (const auto & turn : turns) {
        if (turn.role == ROLE_USER) {
            for (const auto & image : turn.images) {
                const int ir = generic_restore_prefill_image(image);
                if (ir != 0) {
                    LOGe("%s: image prefill failed (%d)", __func__, ir);
                    return ir;
                }
            }

            const std::string content = turn.text.empty() ? " " : turn.text;
            std::string formatted;
            if (g_ctx_vision) {
                if (!g_image_prefilled) {
                    formatted += "<|im_start|>user\n";
                }
                formatted += content + "<|im_end|>\n";
                formatted += assistant_turn_prefix();

                common_chat_msg msg;
                msg.role = ROLE_USER;
                msg.content = content;
                chat_msgs.push_back(msg);
                g_image_prefilled = false;
            } else {
                const bool has_tmpl = common_chat_templates_was_explicit(g_chat_templates.get());
                formatted = has_tmpl ? chat_add_and_format(ROLE_USER, content.c_str(), true) : content;
                apply_minicpm5_thinking_suffix(formatted);
            }
            if (generic_restore_eval_text(formatted) != 0) {
                return 2;
            }
        } else if (turn.role == ROLE_ASSISTANT) {
            if (turn.text.empty()) {
                continue;
            }
            std::string formatted;
            if (g_ctx_vision) {
                // The assistant header was already emitted by the user turn; the
                // reply must be closed with <|im_end|> so the turn boundary is
                // complete (the live path decodes the EOG token too).
                formatted = turn.text + "<|im_end|>\n";
                common_chat_msg msg;
                msg.role = ROLE_ASSISTANT;
                msg.content = turn.text;
                chat_msgs.push_back(msg);
            } else {
                const bool has_tmpl = common_chat_templates_was_explicit(g_chat_templates.get());
                formatted = has_tmpl ? chat_add_and_format(ROLE_ASSISTANT, turn.text.c_str(), true) : turn.text;
            }
            if (generic_restore_eval_text(formatted) != 0) {
                return 2;
            }
        } else if (turn.role == ROLE_SYSTEM) {
            std::string formatted = turn.text;
            if (common_chat_templates_was_explicit(g_chat_templates.get())) {
                formatted = chat_add_and_format(ROLE_SYSTEM, turn.text.c_str());
            }
            if (generic_restore_eval_text(formatted) != 0) {
                return 2;
            }
            system_prompt_position = current_position;
        }
    }

    reset_short_term_states();
    g_image_prefilled = false;
    generation_start_position = current_position;
    stop_generation_position = current_position;
    LOGi("%s: replayed %d turns into the generic context, position %d",
         __func__, (int) turns.size(), current_position);
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_restoreHistory(
        JNIEnv *env,
        jobject /*unused*/,
        jobjectArray jroles,
        jobjectArray jtexts,
        jintArray jimage_counts,
        jobjectArray jimages
) {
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
                    if (!s) {
                        return 1;
                    }
                    turn.role = s.str();
                }
                if (jt) {
                    ScopedJniUtfChars s(env, jt.get());
                    if (!s) {
                        return 1;
                    }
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

            // Record the turns in template shape first: the next system prompt
            // prepends them when the model's template renders tools.
            tool_history_begin(turns);

            if (g_moe_runtime) {
                g_moe_runtime->restore(turns);
            } else {
                const int restore_rc = generic_restore(turns);
                if (restore_rc != 0) {
                    jni_guard::safe_throw_runtime_exception(
                        env, "Failed to restore conversation for this model");
                    return 3;
                }
            }
            LOGi("restoreHistory: restored %d turns", (int) turns.size());
            return 0;
        },
        static_cast<jint>(2),
        [](const char * msg) { LOGe("restoreHistory threw: %s", msg); });
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_LlamaEngine_wasContextTruncatedNative(
        JNIEnv * /*env*/,
        jobject /*unused*/
) {
    return jni_guard::jni_catch_all(
        []() -> jboolean {
            return (g_moe_runtime ? g_moe_runtime->contextTruncated() : g_context_truncated) ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOGe("wasContextTruncatedNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_LlamaEngine_generateNextToken(
        JNIEnv *env,
        jobject thiz
) {
    return jni_guard::jni_catch_all_or_throw(
        env,
        [&]() -> jstring {
            if (g_cancel_generation.exchange(false, std::memory_order_acq_rel)) {
                if (g_moe_runtime) {
                    g_moe_runtime->cancel();
                } else if (g_dense_turn_active) {
                    if (!assistant_ss.str().empty()) {
                        commit_dense_partial_assistant_turn();
                    } else {
                        rollback_dense_turn_transaction();
                    }
                    if (g_sampler) {
                        common_sampler_reset(g_sampler);
                    }
                }
                return nullptr;
            }
            if (g_moe_runtime) {
                bool done = false;
                const auto chunk = g_moe_runtime->next(done, [&](const PrefillProgress & prog) {
                    notify_prefill_progress(env, thiz, prog.processed, prog.total, prog.cache, prog.time_ms);
                });
                return done ? nullptr : jni_utf8::new_jstring(env, chunk);
            }
            if (!g_context || !g_model || !g_sampler || !g_batch.token) {
                LOGe("generateNextToken: engine not ready (context=%p model=%p sampler=%p); stopping",
                     (void *) g_context, (void *) g_model, (void *) g_sampler);
                return nullptr;
            }
            const auto omp_bt_guard = make_cpu_openmp_blocktime_guard();
            if (current_position >= stop_generation_position) {
                return nullptr;
            }
            const int required = current_position + 1 - (g_n_ctx - OVERFLOW_HEADROOM);
            if (required > 0) {
                const llama_pos before = current_position;
                if (!shift_context(required)) {
                    g_context_truncated = true;
                    return nullptr;
                }
                g_dense_diag.ctx_shifted = true;
                stop_generation_position -= before - current_position;
            }

            const auto new_token_id = common_sampler_sample(g_sampler, g_context, -1);
            if (!g_dense_diag.first_tok_seen && g_dense_diag.request_start_us > 0) {
                g_dense_diag.first_tok_seen = true;
                g_dense_diag.ttft_ms = std::max(0.0, (ggml_time_us() - g_dense_diag.request_start_us) / 1000.0);
            }
            common_sampler_accept(g_sampler, new_token_id, true);

            const bool is_eog = llama_vocab_is_eog(llama_model_get_vocab(g_model), new_token_id);

            common_batch_clear(g_batch);
            common_batch_add(g_batch, new_token_id, current_position, {0}, true);
            if (llama_decode(g_context, g_batch) != 0) {
                LOGe("generateNextToken: llama_decode() failed for generated token");
                return nullptr;
            }

            current_position++;

            if (is_eog) {
                LOGd("id: %d,\tIS EOG!\nSTOP.", new_token_id);
                std::string assistant_content = assistant_ss.str();
                auto think_end = assistant_content.find("</think>");
                if (think_end != std::string::npos) {
                    assistant_content = assistant_content.substr(think_end + 8);
                    while (!assistant_content.empty() && assistant_content[0] == '\n') {
                        assistant_content.erase(0, 1);
                    }
                }
                chat_add_and_format(ROLE_ASSISTANT, assistant_content);
                g_dense_turn_active = false;
                g_dense_turn_kv_written = false;
                g_dense_turn_context_shifted = false;
                return nullptr;
            }

            auto new_token_chars = common_token_to_piece(g_context, new_token_id);
            cached_token_chars += new_token_chars;

            jstring result = nullptr;
            if (jni_utf8::is_valid_utf8(cached_token_chars) ||
                !jni_utf8::has_incomplete_utf8_tail(cached_token_chars)) {
                result = jni_utf8::new_jstring(env, cached_token_chars);
                LOGv("id: %d,\tcached: `%s`,\tnew: `%s`", new_token_id, cached_token_chars.c_str(), new_token_chars.c_str());

                assistant_ss << cached_token_chars;
                cached_token_chars.clear();
            } else {
                LOGv("id: %d,\tappend to cache", new_token_id);
                result = jni_utf8::new_jstring(env, "");
            }
            return result;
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
            mobiinfer::pressure_controller().notify_async((int64_t) requested_at_ms);
        },
        [](const char * msg) { LOGe("nativePressureNotify threw: %s", msg); });
}

extern "C"
JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativePressureHandledAtMs(
        JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jlong {
            return (jlong) mobiinfer::pressure_controller().handled_at_ms();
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
            const bool enable_bool = (enabled != JNI_FALSE);
            g_session_kv_snap_enabled->store(enable_bool, std::memory_order_release);

            std::string dir_str;
            if (jsnapshot_dir != nullptr) {
                ScopedJniUtfChars dir(env, jsnapshot_dir);
                if (dir && dir.c_str()[0] != '\0') {
                    dir_str = dir.str();
                }
            }
            const uint64_t clamped_max_bytes = (max_bytes > 0)
                ? (uint64_t) max_bytes
                : k_llama_kv_snapshot_default_max_bytes;

            bool reopened = false;
            std::shared_ptr<llama_kv_snapshot_store> active_store;
            {
                std::lock_guard<std::mutex> lock(g_session_kv_snap_mtx);
                const bool dir_changed = !dir_str.empty() && dir_str != g_session_kv_snap_dir;
                const bool cap_changed = (clamped_max_bytes != g_session_kv_snap_max_bytes);
                if (!dir_str.empty()) {
                    g_session_kv_snap_dir = dir_str;
                }
                g_session_kv_snap_max_bytes = clamped_max_bytes;
                if (!g_session_kv_snap_dir.empty() && (!g_session_kv_snap_store || dir_changed || cap_changed)) {
                    llama_kv_snapshot_store_config cfg{};
                    cfg.snapshot_dir = g_session_kv_snap_dir;
                    cfg.max_bytes    = g_session_kv_snap_max_bytes;
                    cfg.max_entries  = k_session_kv_snap_max_entries;
                    g_session_kv_snap_store = std::make_shared<llama_kv_snapshot_store>(cfg);
                    reopened = true;
                }
                active_store = (g_session_kv_snap_store && g_session_kv_snap_store->is_open())
                    ? g_session_kv_snap_store
                    : nullptr;
            }
            bool propagated = false;
            if (reopened) {
                std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
                if (g_moe_runtime) {
                    g_moe_runtime->setSessionKvSnapshotStore(
                        active_store, g_session_kv_snap_enabled, k_session_kv_snap_min_tokens);
                    propagated = true;
                }
            }
            LOGi("[kv-snapshot] configured: enabled=%d max_mib=%llu reopened=%d propagated=%d min_tokens=%u store_open=%d",
                 enable_bool ? 1 : 0,
                 (unsigned long long) (clamped_max_bytes / (1024ULL * 1024ULL)),
                 reopened ? 1 : 0,
                 propagated ? 1 : 0,
                 k_session_kv_snap_min_tokens,
                 active_store ? 1 : 0);
        },
        [](const char * msg) { LOGe("nativeConfigureKvSnapshots threw: %s", msg); });
}

extern "C"
JNIEXPORT jlongArray JNICALL
Java_com_mobiinfer_demo_LlamaEngine_nativeGetKvSnapshotStats(
        JNIEnv * env, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        [&]() -> jlongArray {
            jlong values[4] = {
                0,
                (jlong) k_llama_kv_snapshot_default_max_bytes,
                0,
                (jlong) k_session_kv_snap_max_entries
            };
            std::shared_ptr<llama_kv_snapshot_store> store;
            {
                std::lock_guard<std::mutex> lock(g_session_kv_snap_mtx);
                values[1] = (jlong) g_session_kv_snap_max_bytes;
                if (!g_session_kv_snap_store && !g_session_kv_snap_dir.empty()) {
                    llama_kv_snapshot_store_config cfg{};
                    cfg.snapshot_dir = g_session_kv_snap_dir;
                    cfg.max_bytes    = g_session_kv_snap_max_bytes;
                    cfg.max_entries  = k_session_kv_snap_max_entries;
                    g_session_kv_snap_store = std::make_shared<llama_kv_snapshot_store>(cfg);
                }
                store = g_session_kv_snap_store;
            }
            if (store && store->is_open()) {
                const auto st = store->stats();
                values[0] = (jlong) st.total_bytes;
                values[1] = (jlong) st.max_bytes;
                values[2] = (jlong) st.entry_count;
                values[3] = (jlong) st.max_entries;
            }
            // Include system-prompt `.kvsnap` store bytes/entries so UI "KV Snapshots"
            // reflects ALL persisted snapshot storage rather than hiding up to 256 MiB.
            const std::string sys_dir = mobiinfer::pressure_controller().resolve_sysprompt_kvsnap_dir();
            if (!sys_dir.empty()) {
                std::error_code ec;
                if (std::filesystem::is_directory(sys_dir, ec)) {
                    const mobiinfer::KvSnapStore sys_store(sys_dir);
                    const auto sys_st = sys_store.stats();
                    values[0] += (jlong) sys_st.total_bytes;
                    values[2] += (jlong) sys_st.entry_count;
                }
            }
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
Java_com_mobiinfer_demo_LlamaEngine_nativeClearKvSnapshots(
        JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jboolean {
            std::shared_ptr<llama_kv_snapshot_store> store;
            {
                std::lock_guard<std::mutex> lock(g_session_kv_snap_mtx);
                if (!g_session_kv_snap_store && !g_session_kv_snap_dir.empty()) {
                    llama_kv_snapshot_store_config cfg{};
                    cfg.snapshot_dir = g_session_kv_snap_dir;
                    cfg.max_bytes    = g_session_kv_snap_max_bytes;
                    cfg.max_entries  = k_session_kv_snap_max_entries;
                    g_session_kv_snap_store = std::make_shared<llama_kv_snapshot_store>(cfg);
                }
                store = g_session_kv_snap_store;
            }
            bool cleared_any = false;
            if (store && store->is_open()) {
                store->clear_all();
                cleared_any = true;
            }
            size_t sys_removed = 0;
            const std::string sys_dir = mobiinfer::pressure_controller().resolve_sysprompt_kvsnap_dir();
            if (!sys_dir.empty()) {
                std::error_code ec;
                if (std::filesystem::is_directory(sys_dir, ec)) {
                    mobiinfer::KvSnapStore sys_store(sys_dir);
                    sys_removed = sys_store.clear_all();
                    cleared_any = true;
                }
            }
            {
                std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
                if (g_moe_runtime) {
                    g_moe_runtime->invalidateKvSnapPreload();
                }
            }
            if (!cleared_any) {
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
Java_com_mobiinfer_demo_LlamaEngine_nativeReadLastRequestDiagnostics(
        JNIEnv *env, jobject) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            {
                std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
                if (g_moe_runtime) {
                    const std::string payload = g_moe_runtime->lastRequestDiagnosticsJson();
                    return jni_utf8::new_jstring(env, payload);
                }
            }
            const bool snap_enabled =
                g_session_kv_snap_enabled && g_session_kv_snap_enabled->load(std::memory_order_acquire);
            const std::string payload = mobiinfer::format_dense_diagnostics_json(
                g_context,
                g_dense_diag,
                g_context_truncated,
                static_cast<int32_t>(current_position),
                static_cast<int32_t>(g_n_ctx),
                snap_enabled,
                k_session_kv_snap_min_tokens);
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
            // Elements [0..6] preserve exact backward-compatible ABI contract;
            // [7..9] append KV-First pressure ladder observability:
            //   [7] = kv_trimmed_bytes, [8] = kv_offloaded_bytes, [9] = pressure_tier (0..3)
            // [10..11] append per-step KV offload/eviction disambiguation:
            //   [10] = kv_offload_mode (0=NONE, 1=STREAMING, 2=IDLE_EVICT)
            //   [11] = last_kv_offloaded_bytes (per-step newly offloaded/evicted bytes)
            jlong values[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            auto & pressure = mobiinfer::pressure_controller();
            if (g_moe_runtime) {
                const bool elastic_on = pressure.is_elastic();
                const bool kv_paged_on = pressure.is_kv_paged();
                if (elastic_on || kv_paged_on) {
                    const auto outcome = g_moe_runtime->pressureStep(
                            low_mb, high_mb, need_mb, cooldown_ms, (int64_t) requested_at_ms);
                    // Only report executed=1 when elastic resize is active or paged KV
                    // trim/offload/restore actually changed resident bytes so idle
                    // non-elastic watchers avoid spurious work.
                    values[0] = (outcome.executed && (elastic_on || outcome.delta_bytes != 0)) ? 1 : 0;
                    values[1] = outcome.busy ? 1 : 0;
                    values[2] = outcome.delta_bytes;
                    values[3] = (jlong) outcome.stats.window_bytes;
                    values[4] = (jlong) outcome.stats.pool_bytes;
                    values[5] = (jlong) outcome.stats.full_bytes;
                    values[6] = (jlong) outcome.stats.generation;
                    values[7] = (jlong) outcome.stats.kv_trimmed_bytes;
                    values[8] = (jlong) outcome.stats.kv_offloaded_bytes;
                    values[9] = (jlong) outcome.stats.pressure_tier;
                    values[10] = (jlong) outcome.stats.kv_offload_mode;
                    values[11] = (jlong) outcome.stats.last_kv_offloaded_bytes;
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
            } else if (g_context) {
                // Dense model idle pressure trim (executed on llamaDispatcher when !inferenceActive).
                // Do NOT fall through the -1/-1 background idle KV offload sentinel into trim on dense models.
                const bool is_bg_idle =
                        low_mb == mobiinfer::kPressureBgIdleKvOffloadSentinel &&
                        high_mb == mobiinfer::kPressureBgIdleKvOffloadSentinel;
                if (!is_bg_idle) {
                    const size_t kv_freed = llama_memory_trim(llama_get_memory(g_context));
                    values[0] = kv_freed > 0 ? 1 : 0;
                    values[2] = (jlong) kv_freed;
                    values[7] = (jlong) kv_freed;
                    values[8] = 0;
                    values[9] = kv_freed > 0 ? LLAMA_PRESSURE_TIER_KV_TRIM : LLAMA_PRESSURE_TIER_NONE;
                    if (requested_at_ms > 0) {
                        pressure.record_handled_ms((int64_t) requested_at_ms);
                    }
                    if (kv_freed > 0) {
                        LOGi("dense-pressure: trimmed paged KV cache, reclaimed %.2f MiB (%zu bytes)",
                             (double) kv_freed / (1024.0 * 1024.0), kv_freed);
                    }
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
            if (!g_moe_runtime) {
                const int effective_ctx = g_context ? (int) llama_n_ctx(g_context) : 0;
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

static void unload_native_state() {
    g_cancel_generation.store(false, std::memory_order_release);
    g_native_reload_required.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(g_residual_proj_mtx);
        g_residual_proj_path.clear();
        g_residual_proj_scale = 0.0f;
    }
    std::unique_ptr<MoeRuntime> runtime_to_destroy;
    {
        std::lock_guard<std::mutex> lock(g_moe_runtime_mtx);
        runtime_to_destroy = std::move(g_moe_runtime);
    }
    if (runtime_to_destroy) {
        runtime_to_destroy.reset();
        mobiinfer::pressure_controller().set_kv_paged(false);
        g_moe = false;
        g_minicpmv_version = 0;
        g_experts_path.clear();
        return;
    }
    reset_long_term_states();
    reset_short_term_states();
    reset_dense_diagnostics();

    if (g_ctx_vision) {
        mtmd_free(g_ctx_vision);
        g_ctx_vision = nullptr;
    }

    common_sampler_free(g_sampler);
    g_chat_templates.reset();
    g_tool_schemas_json.clear();
    g_tool_schemas_pending_json.clear();
    g_tool_history.clear();
    llama_batch_free(g_batch);
    g_batch = {};
    llama_free(g_context);
    llama_model_free(g_model);
    g_context = nullptr;
    g_model = nullptr;
    g_sampler = nullptr;
    g_sampler_applied_temp = -1.0f;
    g_dense_sampling_override = {};
    mobiinfer::pressure_controller().set_kv_paged(false);
    g_minicpmv_version = 0;
    g_moe = false;
    g_experts_path.clear();
    g_loaded_model_path.clear();
    g_loaded_mmproj_path.clear();
    mobiinfer::android_set_or_unset_env("MTMD_BACKEND_DEVICE", false, nullptr);
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_unload(JNIEnv * /*env*/, jobject /*unused*/) {
    jni_guard::jni_catch_all_void(
        []() { unload_native_state(); },
        [](const char * msg) { LOGe("unload threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_setDmaPaceModeNative(JNIEnv * /*env*/, jobject /*unused*/, jint mode) {
    jni_guard::jni_catch_all_void(
        [mode]() {
            if (g_dma_pace_prop_override.load(std::memory_order_acquire)) {
                LOGi("HTP adaptive DMA pacing: ignoring lifecycle mode=%d (pinned by %s)",
                     (int) mode, mobiinfer::prop_keys::kDmaPaceMode);
                return;
            }
            mobiinfer::set_hexagon_dma_pace_mode((int) mode);
            LOGi("HTP adaptive DMA pacing: lifecycle mode -> %d", mobiinfer::get_hexagon_dma_pace_mode());
        },
        [](const char * msg) { LOGe("setDmaPaceModeNative threw: %s", msg); });
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_mobiinfer_demo_LlamaEngine_getDmaPaceModeNative(JNIEnv * /*env*/, jobject /*unused*/) {
    return jni_guard::jni_catch_all(
        []() -> jint { return (jint) mobiinfer::get_hexagon_dma_pace_mode(); },
        static_cast<jint>(0),
        [](const char * msg) { LOGe("getDmaPaceModeNative threw: %s", msg); });
}

extern "C"
JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_LlamaEngine_shutdown(JNIEnv *, jobject /*unused*/) {
    jni_guard::jni_catch_all_void(
        []() { llama_backend_free(); },
        [](const char * msg) { LOGe("shutdown threw: %s", msg); });
}
