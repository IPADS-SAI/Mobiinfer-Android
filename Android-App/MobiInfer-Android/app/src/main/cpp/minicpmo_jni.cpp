// JNI bridge for MiniCPM-o 5.5 Omni (vision + audio + LLM + TTS + Token2Wav)
// wrapping tools/omni/omni.h for com.mobiinfer.demo.OmniEngine.
//
// Invariants:
// - Keeps VoxCPM2 omni_jni.cpp and LlamaEngine llama_jni.cpp completely separate.
// - Routes all environment/property access through android_env_guard.h and
//   android_prop_registry.h (never mutates process env directly).
// - Wraps every JNI entry point in jni_guard::jni_catch_all*.
// - Uses jni_utf8::new_jstring() (UTF-16 NewString) so 4-byte UTF-8 never aborts CheckJNI.
// - Runs 3-way heterogeneous offload: 35B LLM + ViT on Hexagon HTP0 (borrowing resident
//   LlamaEngine MoeRuntime when loaded), APM Whisper + Token2Wav DiT/encoder on Adreno
//   Vulkan0 (with automatic CPU fallback), and TTS + CausalHiFT vocoder on 4 ARM CPU threads.

#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>

#include "android_env_guard.h"
#include "android_openmp.h"
#include "android_prop_bridge.h"
#include "android_prop_registry.h"
#include "audition.h"
#include "omni-pcm-wav.h"
#include "common.h"
#include "common-runtime-config.h"
#include "ggml-backend.h"
#include "ggml-hexagon/ggml-hexagon-rpcmem-quarantine.h"
#include "hexagon_arch.h"
#include "jni_device_probe.h"
#include "jni_guard.h"
#include "jni_utf8.h"
#include "llama_shared_bridge.h"
#include "minicpmo_handle_registry.h"
#include "moe_config.h"
#include "moe_pressure_bridge.h"
#include "moe_probe.h"
#include "omni.h"
#include "src/llama-ext.h"
#define OMNI_LLM_POLICY_ONLY
#include "omni-impl.h"
#undef OMNI_LLM_POLICY_ONLY
#include "ram_tier.h"
#include "token2wav/token2wav.h"
#include "vision.h"

#define TAG "minicpmo_jni"
#define LOG_I(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOG_W(...) __android_log_print(ANDROID_LOG_WARN, TAG, __VA_ARGS__)
#define LOG_E(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

// RAII helper to attach a native worker thread (e.g. T2W thread) to JavaVM.
class ScopedJniThreadAttach {
public:
    explicit ScopedJniThreadAttach(JavaVM * jvm) noexcept : jvm_(jvm) {
        if (jvm_ == nullptr) {
            return;
        }
        const jint res = jvm_->GetEnv(reinterpret_cast<void **>(&env_), JNI_VERSION_1_6);
        if (res == JNI_OK) {
            attached_ = false;
        } else if (res == JNI_EDETACHED) {
            if (jvm_->AttachCurrentThread(&env_, nullptr) == JNI_OK) {
                attached_ = true;
            } else {
                env_ = nullptr;
            }
        } else {
            env_ = nullptr;
        }
    }

    ~ScopedJniThreadAttach() {
        if (attached_ && jvm_ != nullptr) {
            jvm_->DetachCurrentThread();
        }
    }

    ScopedJniThreadAttach(const ScopedJniThreadAttach &) = delete;
    ScopedJniThreadAttach & operator=(const ScopedJniThreadAttach &) = delete;

    JNIEnv * env() const noexcept { return env_; }

private:
    JavaVM * jvm_      = nullptr;
    JNIEnv * env_      = nullptr;
    bool     attached_ = false;
};

constexpr int32_t kVideoBorrowHeadroomMb = 2600;
constexpr int32_t kDsparkHeadroomMb = 320;

struct MiniCpmOHandle {
    // Declared first so env_guard outlives ctx/params and restores process env last.
    mobiinfer::ScopedEnvGuard      env_guard;
    std::mutex                     mtx;
    // Shared lock allows concurrent duplex pushUnit / pollResult / bargeIn /
    // peekLiveText / enableVision / perfStats; unique lock serializes lifecycle
    // transitions (duplexBegin / duplexEnd / reset / simplex ops / free).
    std::shared_mutex              ctx_rw_mtx;
    std::unique_ptr<common_params> params;
    struct omni_context *          ctx = nullptr;
    bool                           borrowed_from_llama_engine = false;
    bool                           standalone_htp = false;
    bool                           enforce_low_ram_video_ceiling = false;
    bool                           fits_low_ram_video_ceiling = false;
    std::string                    work_dir;
    std::vector<std::string>       temp_files;

    // Dedicated lock + 64-slot ring buffer for nativeDuplexPushUnit (matching native
    // DuplexPipeline queue capacity) so pushUnit never contends/deadlocks with
    // nativeDuplexPollResult, overwrites in-flight media, or bounds-leaks disk files.
    std::mutex                     duplex_stage_mtx;
    uint32_t                       duplex_ring_idx = 0;
    std::vector<jfloat>            duplex_audio_scratch; // guarded by duplex_stage_mtx
    std::atomic<int32_t>           duplex_in_flight{0};
    // Incomplete UTF-8 bytes at the end of the last polled duplex frame, prepended to the
    // next frame so a codepoint split across frames is not dropped or rejected by the JSON dump.
    std::mutex                     duplex_text_carry_mtx;
    std::string                    duplex_text_carry;

    // Leaf lock protecting non-blocking stop/cancel signaling against nativeFree
    // (lock order: h->mtx -> h->ctx_rw_mtx -> h->stop_signal_mtx [leaf]).
    std::mutex                     stop_signal_mtx;
    struct omni_context *          stop_ctx = nullptr;

    // Dedicated non-blocking lock protecting live spoken-text peek against teardown
    // (lock order: h->mtx -> h->ctx_rw_mtx -> h->peek_mtx -> ctx->text_mtx [leaf]).
    std::mutex                     peek_mtx;
    struct omni_context *          peek_ctx = nullptr;

    // Callback dispatch fields (read lock-free from T2W worker thread;
    // engine_global_ref is released only AFTER omni_free joins all workers).
    JavaVM *              jvm               = nullptr;
    jobject               engine_global_ref = nullptr;
    jmethodID             on_audio_chunk_id = nullptr;
    std::atomic<bool>     deliver_audio_cb{false};
    std::atomic<bool>     stop_requested{false};
    std::atomic<bool>     transcribe_cancelled{false};
    std::atomic<int64_t>  last_audio_samples{0};

    std::atomic<int>      unit_counter{0};
    int                   round_counter = 0;

    ~MiniCpmOHandle() {
        if (borrowed_from_llama_engine) {
            mobiinfer::release_shared_llm_from_omni();
            borrowed_from_llama_engine = false;
        }
        if (!work_dir.empty()) {
            std::error_code error;
            std::filesystem::remove_all(work_dir, error);
            if (error) {
                LOG_W("Could not remove Omni session files (%d)", error.value());
            }
        }
    }
};

static std::string parentDirOf(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return {};
    }
    return path.substr(0, pos);
}

static bool omni_hexagon_reload_blocked() {
    const auto reg = ggml_backend_reg_by_name("HTP");
    const void * anchor = reg ? ggml_backend_reg_get_proc_address(reg, "ggml_hexagon_get_dma_pace_mode") : nullptr;
    const auto snapshot = ggml_hexagon_query_rpcmem_quarantine_dl(
        anchor ? anchor : static_cast<const void *>(reg), /*settle_quiescent_fatal=*/true);
    return ggml_hexagon_rpcmem_quarantine_should_block_reload(snapshot);
}

static int64_t readProcMemAvailableMb() {
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    int64_t val_kb = 0;
    std::string unit;
    while (meminfo >> key >> val_kb) {
        std::getline(meminfo, unit);
        if (key == "MemAvailable:" && val_kb >= 0) {
            return val_kb / 1024;
        }
    }
    return -1;
}

static void appendUniqueDir(std::vector<std::string> & dirs, const std::string & dir) {
    if (dir.empty()) {
        return;
    }
    std::string norm = dir;
    while (norm.size() > 1 && (norm.back() == '/' || norm.back() == '\\')) {
        norm.pop_back();
    }
    if (!norm.empty() && std::find(dirs.begin(), dirs.end(), norm) == dirs.end()) {
        dirs.push_back(std::move(norm));
    }
}

static void appendResolvedParentDirs(std::vector<std::string> & dirs, const std::string & file_or_dir, bool is_file) {
    if (file_or_dir.empty()) {
        return;
    }
    appendUniqueDir(dirs, is_file ? parentDirOf(file_or_dir) : file_or_dir);

    std::error_code ec;
    const auto canon = std::filesystem::canonical(file_or_dir, ec);
    if (!ec && !canon.empty()) {
        appendUniqueDir(dirs, is_file ? canon.parent_path().string() : canon.string());
    }

    // Also resolve symlink hops directly via read_symlink so restricted intermediate
    // parent directories on Android (e.g. mode 0771) never block target parent discovery.
    std::filesystem::path cur(file_or_dir);
    for (int hop = 0; hop < 8; ++hop) {
        std::error_code sym_ec;
        if (!std::filesystem::is_symlink(cur, sym_ec) || sym_ec) {
            break;
        }
        const auto target = std::filesystem::read_symlink(cur, sym_ec);
        if (sym_ec || target.empty()) {
            break;
        }
        cur = target.is_absolute() ? target : (cur.parent_path() / target).lexically_normal();
        appendUniqueDir(dirs, is_file ? cur.parent_path().string() : cur.string());
    }
}

static bool isReadableRegularFile(const std::string & path) {
    if (path.empty() || ::access(path.c_str(), R_OK) != 0) {
        return false;
    }
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

static bool isWritableDirectory(const std::string & path) {
    if (path.empty() || ::access(path.c_str(), W_OK | X_OK) != 0) {
        return false;
    }
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string resolveCanonicalFilePath(const std::string & path) {
    if (path.empty()) {
        return {};
    }
    std::error_code ec;
    const auto canon = std::filesystem::canonical(path, ec);
    if (!ec && !canon.empty()) {
        return canon.string();
    }
    // Mirror appendResolvedParentDirs: follow symlink hops directly so restricted
    // Android parent directories (e.g. mode 0771) never block target resolution.
    std::filesystem::path cur(path);
    bool followed = false;
    for (int hop = 0; hop < 8; ++hop) {
        std::error_code sym_ec;
        if (!std::filesystem::is_symlink(cur, sym_ec) || sym_ec) {
            break;
        }
        const auto target = std::filesystem::read_symlink(cur, sym_ec);
        if (sym_ec || target.empty()) {
            break;
        }
        cur = target.is_absolute() ? target : (cur.parent_path() / target).lexically_normal();
        followed = true;
    }
    return followed ? cur.string() : std::string();
}

static std::string discoverOmniDraftGguf(
        const std::string & llm_path, const std::string & model_dir, bool isolate_search) {
    std::vector<std::string> search_dirs;
    if (isolate_search) {
        // The cache view can symlink the dense file. Keep draft discovery in the view.
        appendUniqueDir(search_dirs, parentDirOf(llm_path));
    } else {
        appendResolvedParentDirs(search_dirs, llm_path, /*is_file=*/true);
    }
    if (!model_dir.empty()) {
        appendResolvedParentDirs(search_dirs, model_dir + "/models", /*is_file=*/false);
        appendResolvedParentDirs(search_dirs, model_dir, /*is_file=*/false);
    }

    for (const std::string & dir : search_dirs) {
        std::vector<std::string> candidates;
        std::error_code ec;
        std::filesystem::directory_iterator it(dir, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            const std::string fname = it->path().filename().string();
            if (!mobiinfer::is_draft_gguf_filename(fname) ||
                mobiinfer::classify_draft_spec_kind("", "", fname) != mobiinfer::DraftSpecKind::DSPARK) {
                continue;
            }
            const std::string full = dir + "/" + fname;
            if (isReadableRegularFile(full)) {
                candidates.push_back(fname);
            }
        }
        const std::string best = mobiinfer::select_preferred_draft(candidates);
        if (!best.empty()) {
            return dir + "/" + best;
        }
        // Fallback probe when directory listing is blocked (e.g. execute-only 0711 parent dir)
        // while direct file read permission is granted.
        static constexpr const char * kKnownOmniDraftNames[] = {
            "dspark-MiniCPM-o-5_5-IQ4_NL.gguf",
            "dspark-MiniCPM-o-5_5-Q4_0.gguf",
        };
        for (const char * known : kKnownOmniDraftNames) {
            const std::string cand = dir + "/" + known;
            if (isReadableRegularFile(cand)) {
                return cand;
            }
        }
    }
    return {};
}

static bool ensureDirectoryExists(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    struct stat st {};
    if (stat(path.c_str(), &st) == 0) {
        return S_ISDIR(st.st_mode);
    }
    if (mkdir(path.c_str(), 0700) == 0) {
        return true;
    }
    return errno == EEXIST;
}

static bool writeBinaryFile(const std::string & path, const jbyte * data, int32_t len) {
    if (path.empty() || data == nullptr || len <= 0) {
        return false;
    }
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        LOG_E("writeBinaryFile: failed to open %s", path.c_str());
        return false;
    }
    const size_t written = std::fwrite(data, 1, static_cast<size_t>(len), f);
    std::fclose(f);
    if (written != static_cast<size_t>(len)) {
        ::unlink(path.c_str());
        return false;
    }
    return true;
}

static const char * detectImageExtension(const jbyte * data, int32_t len) noexcept {
    if (data != nullptr && len >= 4) {
        const auto b0 = static_cast<uint8_t>(data[0]);
        const auto b1 = static_cast<uint8_t>(data[1]);
        const auto b2 = static_cast<uint8_t>(data[2]);
        const auto b3 = static_cast<uint8_t>(data[3]);
        if (b0 == 0x89 && b1 == 0x50 && b2 == 0x4E && b3 == 0x47) {
            return ".png";
        }
    }
    return ".jpg";
}

static void cleanupTempFiles(std::vector<std::string> & paths) {
    for (const auto & p : paths) {
        if (!p.empty()) {
            ::unlink(p.c_str());
        }
    }
    paths.clear();
}

static std::string makeErrorDecodeJson() {
    nlohmann::json j = {
        {"ok", false},
        {"text", ""},
        {"is_listen", false},
        {"end_of_turn", true},
        {"audio_samples", 0},
    };
    return j.dump();
}

static std::string makeEmptyDuplexPollJson(int32_t in_flight = 0) {
    nlohmann::json j = {
        {"has_frame", false},
        {"ok", false},
        {"user_seq", 0},
        {"frame_id", -1},
        {"is_speak", false},
        {"text", ""},
        {"n_past", 0},
        {"ms_encode", 0.0},
        {"ms_prefill", 0.0},
        {"ms_decode", 0.0},
        {"ms_total", 0.0},
        {"in_flight", std::max<int32_t>(0, in_flight)},
    };
    return j.dump();
}

// Registry pinning live MiniCpmOHandle instances with shared_ptr so concurrent
// JNI entry points (pushUnit, pollResult, bargeIn, requestStop, perfStats) can
// never UAF a handle being torn down by nativeFree.
static mobiinfer::MiniCpmOHandleRegistry<MiniCpmOHandle> g_handle_registry;

static std::shared_ptr<MiniCpmOHandle> acquireHandle(jlong handle) noexcept {
    return g_handle_registry.acquire(static_cast<int64_t>(handle));
}

static void bindAudioCallback(MiniCpmOHandle * raw_handle) {
    if (raw_handle == nullptr || raw_handle->ctx == nullptr) {
        return;
    }
    struct omni_context * cb_ctx = raw_handle->ctx;
    omni_set_audio_output_cb(
        cb_ctx,
        [raw_handle, cb_ctx](const float * samples, int n_samples, int sample_rate, bool is_final, uint64_t generation) {
            if (n_samples < 0 || (n_samples == 0 && !is_final) || (n_samples > 0 && samples == nullptr)) {
                return;
            }
            if (raw_handle->stop_requested.load(std::memory_order_acquire) ||
                !raw_handle->deliver_audio_cb.load(std::memory_order_acquire) ||
                generation != cb_ctx->audio_generation.load(std::memory_order_acquire)) {
                return;
            }
            raw_handle->last_audio_samples.fetch_add(n_samples, std::memory_order_relaxed);
            if (raw_handle->jvm == nullptr ||
                raw_handle->engine_global_ref == nullptr ||
                raw_handle->on_audio_chunk_id == nullptr) {
                return;
            }
            ScopedJniThreadAttach attach(raw_handle->jvm);
            JNIEnv * cb_env = attach.env();
            if (cb_env == nullptr) {
                return;
            }
            jfloatArray jarr = cb_env->NewFloatArray(static_cast<jsize>(n_samples));
            if (jarr == nullptr) {
                if (cb_env->ExceptionCheck()) {
                    cb_env->ExceptionClear();
                }
                return;
            }
            if (n_samples > 0) {
                cb_env->SetFloatArrayRegion(jarr, 0, static_cast<jsize>(n_samples), samples);
            }
            cb_env->CallVoidMethod(
                raw_handle->engine_global_ref,
                raw_handle->on_audio_chunk_id,
                jarr,
                static_cast<jint>(sample_rate),
                is_final ? JNI_TRUE : JNI_FALSE,
                static_cast<jlong>(generation));
            if (cb_env->ExceptionCheck()) {
                cb_env->ExceptionClear();
            }
            cb_env->DeleteLocalRef(jarr);
        });
}

// Drains and joins both simplex (llm_thread) and full-duplex (DuplexPipeline
// encoder + LLM) worker threads plus TTS/Token2Wav workers via omni_prepare_for_reuse,
// clears KV/GDN/TTS/audio/Token2Wav state, unlinks staged media files, and re-binds
// the JNI audio callback so the context is ready for a fresh stream_prefill(index=0).
static void resetSessionForReuse(MiniCpmOHandle * h) {
    if (h == nullptr || h->ctx == nullptr) {
        return;
    }
    h->deliver_audio_cb.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> plock(h->peek_mtx);
        h->peek_ctx = nullptr;
    }
    h->duplex_in_flight.store(0, std::memory_order_release);
    {
        std::lock_guard<std::mutex> carry_lock(h->duplex_text_carry_mtx);
        h->duplex_text_carry.clear();
    }
    omni_reset_session_for_reuse(h->ctx);
    h->ctx->duplex_perf.reset();
    bindAudioCallback(h);

    if (h->stop_requested.load(std::memory_order_acquire)) {
        h->ctx->session_stop_event.store(true);
    }

    h->unit_counter.store(0, std::memory_order_relaxed);
    h->round_counter = 0;
    h->last_audio_samples.store(0, std::memory_order_relaxed);
    cleanupTempFiles(h->temp_files);
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeInit(
    JNIEnv * env, jobject thiz,
    jstring modelDir, jstring llmPath, jstring visionPath,
    jstring audioPath, jstring ttsPath, jstring expertsDir,
    jboolean useTts, jboolean duplexMode, jint nCtx, jint nThreads, jstring cacheDir,
    jboolean isolateDraftSearch, jstring promptCache) {
    return jni_guard::jni_catch_all(
        [&]() -> jlong {
            const std::string model_dir    = jni_guard::jstring_to_std_string(env, modelDir);
            const std::string llm_path     = jni_guard::jstring_to_std_string(env, llmPath);
            const std::string vision_path  = jni_guard::jstring_to_std_string(env, visionPath);
            const std::string audio_path   = jni_guard::jstring_to_std_string(env, audioPath);
            const std::string tts_path     = jni_guard::jstring_to_std_string(env, ttsPath);
            const std::string experts_dir  = jni_guard::jstring_to_std_string(env, expertsDir);
            const std::string cache_dir    = jni_guard::jstring_to_std_string(env, cacheDir);
            const std::string prompt_cache = jni_guard::jstring_to_std_string(env, promptCache);
            const bool enable_tts          = (useTts == JNI_TRUE) && !tts_path.empty();
            const bool is_duplex           = (duplexMode == JNI_TRUE);

            if (llm_path.empty()) {
                LOG_E("nativeInit: llmPath is empty");
                return 0L;
            }
            if (audio_path.empty()) {
                LOG_E("nativeInit: audioPath is empty");
                return 0L;
            }

            // Initialize KMP_BLOCKTIME via android_env_guard/android_openmp helpers.
            if (!mobiinfer::android_env_is_set("KMP_BLOCKTIME")) {
                const auto kmp_pol = mobiinfer::android_apply_kmp_blocktime_init_value(
                    mobiinfer::read_android_kmp_blocktime_prop());
                if (auto set_bt = reinterpret_cast<mobiinfer::ScopedOpenmpBlocktime::SetFn>(
                        dlsym(RTLD_DEFAULT, "kmp_set_blocktime"))) {
                    set_bt(kmp_pol.blocktime_ms);
                }
            }

            auto handle = std::make_shared<MiniCpmOHandle>();
            mobiinfer::android_apply_prop_override(
                handle->env_guard, "debug.mobiinfer.omni_dspark_conf_threshold", "OMNI_DSPARK_CONF_THRESHOLD");
            mobiinfer::android_apply_prop_override(
                handle->env_guard, "debug.mobiinfer.omni_tts_first_bundle_tokens", "OMNI_TTS_FIRST_BUNDLE_TOKENS");

            // Backend registration caches this setting, including on lazy standalone loads.
            if (!mobiinfer::android_env_is_set("GGML_HEXAGON_OPPOLL") &&
                !handle->env_guard.set("GGML_HEXAGON_OPPOLL", "1")) {
                LOG_E("nativeInit: failed to set GGML_HEXAGON_OPPOLL");
                return 0L;
            }
            handle->params = std::make_unique<common_params>();
            common_init();

            common_params & p = *handle->params;
            p.model.path    = llm_path;
            p.vpm_model     = vision_path;
            p.apm_model     = audio_path;
            p.tts_model     = enable_tts ? tts_path : "";
            p.n_ctx         = (nCtx > 0) ? static_cast<int32_t>(nCtx) : 8192;
            p.n_gpu_layers  = 99;
            constexpr bool audio_use_gpu = true;
            const int32_t resolved_threads = (nThreads > 0) ? static_cast<int32_t>(nThreads) : 4;
            const uint32_t cpu_poll        = mobiinfer::read_android_cpu_poll_clamped();
            p.cpuparams.n_threads          = resolved_threads;
            p.cpuparams_batch.n_threads    = resolved_threads;
            p.cpuparams.poll               = cpu_poll;
            p.cpuparams_batch.poll         = cpu_poll;
#ifdef __ANDROID__
            mobiinfer::apply_non_prime_cpumask(p.cpuparams);
            mobiinfer::apply_non_prime_cpumask(p.cpuparams_batch);
#endif

            constexpr int32_t kVideoSoftShrinkMb = 1500;
            constexpr int32_t kVideoSoftGrowHighMb = 1850;
            constexpr int32_t kVideoEmergencyFloorMb = 800;
            int32_t draft_max = 4;
            const bool is_video = !vision_path.empty();
            const std::string resolved_draft_path = discoverOmniDraftGguf(llm_path, model_dir, isolateDraftSearch == JNI_TRUE);

            // Zero-reload fastpath: borrow LlamaEngine's already-resident 35B MoE model + context
            // when loaded on the same GGUF path, skipping all LLAMA_MOE_* env mutations because
            // the resident MoeRuntime already owns HTP0 LES.
            mobiinfer::BorrowedLlmHandles borrowed{};
            const int32_t base_headroom_mb = is_video ? kVideoBorrowHeadroomMb : 1450;
            const int32_t headroom_mb = base_headroom_mb +
                (resolved_draft_path.empty() ? 0 : kDsparkHeadroomMb);
            const int64_t before_borrow_mb = is_video ? readProcMemAvailableMb() : -1;
            const bool has_borrowed = isolateDraftSearch != JNI_TRUE && mobiinfer::try_acquire_shared_llm_for_omni(
                llm_path, borrowed, headroom_mb);
            if (has_borrowed) {
                handle->borrowed_from_llama_engine = true;
                p.n_ctx    = borrowed.n_ctx;
                p.n_batch  = borrowed.n_batch;
                p.n_ubatch = borrowed.n_ubatch;
                // Propagate external MoE expert path so persistent prefix snapshots
                // compute the exact same model_fingerprint as standalone mode and
                // detect external expert weight swaps (omni_init skips target load
                // when borrowed == true).
                if (!borrowed.moe_experts.empty()) {
                    p.moe_experts = borrowed.moe_experts;
                } else if (!experts_dir.empty()) {
                    p.moe_experts = experts_dir;
                }
                if (borrowed.model != nullptr) {
                    const int32_t n_dev = llama_model_n_devices(borrowed.model);
                    p.devices.clear();
                    p.devices.reserve(static_cast<size_t>(std::max<int32_t>(0, n_dev)) + 1u);
                    for (int32_t i = 0; i < n_dev; ++i) {
                        if (ggml_backend_dev_t dev = llama_model_get_device(borrowed.model, i)) {
                            p.devices.push_back(dev);
                        }
                    }
                    p.devices.push_back(nullptr);
                }
                LOG_I("nativeInit: borrowed resident LLM from LlamaEngine (n_ctx=%d n_batch=%d n_ubatch=%d devices=%zu headroom_mb=%d)",
                      p.n_ctx, p.n_batch, p.n_ubatch,
                      p.devices.empty() ? 0u : p.devices.size() - 1u, headroom_mb);
            }

            // Read live /proc/meminfo MemAvailable after pre-borrow reclamation so both standalone
            // LES sizing and auto-DSpark speculative draft admission share a consistent RAM view.
            const int64_t avail_mb = readProcMemAvailableMb();
            if (is_video && has_borrowed) {
                LOG_I("nativeInit: video borrow MemAvailable before=%lld MiB after=%lld MiB target=%d MiB",
                      static_cast<long long>(before_borrow_mb), static_cast<long long>(avail_mb), headroom_mb);
                if (avail_mb < base_headroom_mb) {
                    LOG_E("nativeInit: video borrow requires %d MiB of available memory",
                          base_headroom_mb);
                    return 0L;
                }
            }
            bool enable_dspark = !resolved_draft_path.empty() &&
                (has_borrowed
                    ? ((!is_video && avail_mb < 0) || avail_mb >= base_headroom_mb + kDsparkHeadroomMb)
                    : (avail_mb < 0 || avail_mb >= 5200));
            if (!resolved_draft_path.empty() && has_borrowed && !enable_dspark) {
                LOG_I("nativeInit: skipping DSpark in borrowed mode (avail_mb=%lld < %d required for sidecars + second DSpark)",
                      static_cast<long long>(avail_mb), base_headroom_mb + kDsparkHeadroomMb);
            }

            uint64_t draft_bytes = 0;
            if (!has_borrowed && enable_dspark) {
                std::error_code error;
                const auto size = std::filesystem::file_size(resolved_draft_path, error);
                if (!error) {
                    draft_bytes = size;
                }
            }

            const int64_t phys_ram = mobiinfer::read_total_physical_ram_bytes();
            if (!has_borrowed &&
                omni_duplex_graph_cache_size(is_duplex, avail_mb, phys_ram) > 8) {
                handle->env_guard.set_if_unset("LLAMA_GRAPH_CACHE_SIZE", "16");
            }

            bool standalone_paging = false;
            handle->standalone_htp = !has_borrowed && !experts_dir.empty();
            if (handle->standalone_htp) {
                // Export GGML_HEXAGON_OPPOLL before backend registration, which caches it once.
                if (!mobiinfer::android_env_is_set("GGML_HEXAGON_OPPOLL") &&
                    !handle->env_guard.set("GGML_HEXAGON_OPPOLL", "1")) {
                    LOG_E("nativeInit: failed to set GGML_HEXAGON_OPPOLL");
                    return 0L;
                }
                if (ggml_backend_reg_count() == 0) {
                    ggml_backend_load_all();
                }
                if (omni_hexagon_reload_blocked()) {
                    LOG_E("nativeInit: Hexagon shared-memory quarantine blocks Omni admission");
                    return 0L;
                }
                ggml_backend_dev_t htp0 = ggml_backend_dev_by_name("HTP0");
                if (htp0 == nullptr) {
                    LOG_E("nativeInit: Hexagon LES experts requested (%s) but HTP0 is unavailable",
                          experts_dir.c_str());
                    return 0L;
                }
                // Paged LES has one mapping owner. Keep the target, experts,
                // and draft on HTP0 even when the backend exposes HTP1.
                p.devices           = {htp0, nullptr};
                p.moe_experts       = experts_dir;
                p.moe_slot_bank     = 256;
                p.cache_ram_mib     = 0;
                p.n_ctx_checkpoints = 0;

                std::string kv_pref = mobiinfer::read_android_kv_type_prop();
                if (kv_pref.empty()) {
                    kv_pref = mobiinfer::read_app_kv_cache_pref(cache_dir);
                }
                if (mobiinfer::android_env_is_one("MOBI_OMNI_KV_TQ4")) {
                    kv_pref = "tq4_0";
                }
                const MoeKvTypeResolution resolved_kv = moe_resolve_kv_type_pair_pref(
                    kv_pref,
                    MoeKvType::Q8_0,
                    p.n_ctx,
                    /*low_vmem=*/false,
                    /*is_vulkan=*/false,
                    /*allow_ultralong_f16_upgrade=*/false,
                    [&]() { return mobiinfer::probe_gguf_supports_tq4_kv(llm_path); });
                if (resolved_kv.invalid_k || resolved_kv.invalid_v) {
                    LOG_W("nativeInit: unsupported Hexagon KV preference '%s'; using %s/%s",
                          kv_pref.c_str(),
                          moe_kv_type_canonical_name(resolved_kv.type_k),
                          moe_kv_type_canonical_name(resolved_kv.type_v));
                }
                if (resolved_kv.tq_fallback) {
                    LOG_W("nativeInit: TurboQuant KV cache requires head_dim %% 128 == 0; falling back to %s/%s",
                          moe_kv_type_canonical_name(resolved_kv.type_k),
                          moe_kv_type_canonical_name(resolved_kv.type_v));
                }
                p.cache_type_k = mobiinfer::moe_kv_type_to_ggml(resolved_kv.type_k);
                p.cache_type_v = mobiinfer::moe_kv_type_to_ggml(resolved_kv.type_v);
                if (p.cache_type_v != GGML_TYPE_F16 || moe_kv_requires_flash_attn(resolved_kv.type_v)) {
                    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                }
                // Compare equal-length K+V cache payloads, including quantization scales.
                constexpr int64_t kKvComparisonElements = 128;
                const size_t kv_bytes =
                    ggml_row_size(p.cache_type_k, kKvComparisonElements) +
                    ggml_row_size(p.cache_type_v, kKvComparisonElements);
                const size_t f16_bytes = 2 * ggml_row_size(GGML_TYPE_F16, kKvComparisonElements);
                LOG_I("nativeInit: standalone Hexagon KV preference K=%s V=%s flash_attn=%s n_ctx=%d (%zu bytes saved per 128 K+V elements vs F16)",
                      ggml_type_name(p.cache_type_k), ggml_type_name(p.cache_type_v),
                      llama_flash_attn_type_name(p.flash_attn_type), p.n_ctx,
                      f16_bytes > kv_bytes ? (f16_bytes - kv_bytes) : 0u);

                auto set_moe_env = [&](const char * name, const auto & value) {
                    if (!handle->env_guard.set(name, value)) {
                        LOG_E("nativeInit: failed to set %s", name);
                        return false;
                    }
                    return true;
                };
                if (!set_moe_env("GGML_HEXAGON_MOE_HMX_PIPELINE", "1") ||
                    !set_moe_env("LLAMA_MOE_HTP_PACKED_DIR", experts_dir) ||
                    !set_moe_env("LLAMA_MOE_IO_POOL", "1") ||
                    !set_moe_env("LLAMA_MOE_IO_THREADS", "8") ||
                    !set_moe_env("LLAMA_MOE_DYNAMIC_WINDOW", "1") ||
                    !set_moe_env("LLAMA_MOE_OWNERSHIP_GROUP", "1") ||
                    !set_moe_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1") ||
                    !set_moe_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "8") ||
                    !set_moe_env("LLAMA_MOE_LOOKAHEAD_HORIZON", "2") ||
                    !set_moe_env("LLAMA_MOE_PREFETCH_QUEUE", "4") ||
                    !set_moe_env("LLAMA_MOE_EXPERT_READY", "1") ||
                    !set_moe_env("LLAMA_MOE_PREFETCH_REFRESH", "1") ||
                    (!mobiinfer::android_env_is_set("LLAMA_MOE_DECODE_SPLIT_OVERLAP") &&
                     !set_moe_env("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "1")) ||
                    !set_moe_env("LLAMA_MOE_IO_SUBEXPERT_SPLIT", "2") ||
                    !set_moe_env("LLAMA_MOE_IO_CHUNK_STEAL", "2") ||
                    !set_moe_env("LLAMA_MOE_PREFILL_SORT_READS", "1") ||
                    (!mobiinfer::android_env_is_set("LLAMA_MOE_PREFILL_PREFETCH") &&
                     !set_moe_env("LLAMA_MOE_PREFILL_PREFETCH", "1")) ||
                    !set_moe_env("MB_MEDIA_EMBD_BATCH", "1")) {
                    return 0L;
                }
                if (!mobiinfer::android_env_is_set("LLAMA_MOE_PF_PROBATION") &&
                    !set_moe_env("LLAMA_MOE_PF_PROBATION", "1")) {
                    return 0L;
                }
                if (is_duplex && !mobiinfer::android_env_is_set("LLAMA_MOE_PREFILL_WARM_ROWS") &&
                    !set_moe_env("LLAMA_MOE_PREFILL_WARM_ROWS", "64")) {
                    return 0L;
                }
                // Align standalone Omni with chat MoeRuntime: synchronously pre-fill empty
                // decode window slots at load (static -> persisted hot-expert history ->
                // sequential, PIN=0 evictable) and persist per-layer hot-expert history.
                if (!mobiinfer::android_env_is_nonempty("LLAMA_MOE_PREWARM_PIN") &&
                    !set_moe_env("LLAMA_MOE_PREWARM_PIN", "0")) {
                    return 0L;
                }
                mobiinfer::android_apply_prop_override(
                    handle->env_guard, mobiinfer::prop_keys::kPrewarmPin, "LLAMA_MOE_PREWARM_PIN");
                if (!mobiinfer::android_env_is_nonempty("LLAMA_MOE_PREWARM_FILL_EMPTY") &&
                    !set_moe_env("LLAMA_MOE_PREWARM_FILL_EMPTY", "1")) {
                    return 0L;
                }
                mobiinfer::android_apply_prop_override(
                    handle->env_guard, mobiinfer::prop_keys::kPrewarmFillEmpty, "LLAMA_MOE_PREWARM_FILL_EMPTY");
                if (!mobiinfer::android_env_is_set("LLAMA_MOE_HOT_CACHE_PATH")) {
                    const std::string hot_cache_path = omni_resolve_hot_cache_path(
                        llm_path, model_dir, cache_dir, experts_dir,
                        resolveCanonicalFilePath(llm_path), isWritableDirectory);
                    if (!hot_cache_path.empty() && !set_moe_env("LLAMA_MOE_HOT_CACHE_PATH", hot_cache_path)) {
                        return 0L;
                    }
                }
                mobiinfer::android_apply_prop_override(
                    handle->env_guard, mobiinfer::prop_keys::kHotCachePath, "LLAMA_MOE_HOT_CACHE_PATH");
                const std::string eff_hc = mobiinfer::android_env_get_string("LLAMA_MOE_HOT_CACHE_PATH");
                const bool hc_enabled = !eff_hc.empty() &&
                    eff_hc != "0" &&
                    strcasecmp(eff_hc.c_str(), "false") != 0 &&
                    strcasecmp(eff_hc.c_str(), "off") != 0 &&
                    strcasecmp(eff_hc.c_str(), "no") != 0 &&
                    strcasecmp(eff_hc.c_str(), "none") != 0;
                LOG_I("nativeInit: MoE prewarm fill_empty=%s hot_cache=%s",
                      mobiinfer::android_env_get_string("LLAMA_MOE_PREWARM_FILL_EMPTY").c_str(),
                      hc_enabled ? "on" : "off");

                // The monolithic rpcmem fallback is unsafe on SM8975. Check the
                // platform independently of the DMA64 probe, which can be disabled.
                const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(htp0);
                using has_dma64_fn = bool (*)(ggml_backend_reg_t);
                auto has_dma64 = reg
                    ? reinterpret_cast<has_dma64_fn>(
                          ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_has_dma64"))
                    : nullptr;
                if (has_dma64 == nullptr && reg != nullptr) {
                    has_dma64 = reinterpret_cast<has_dma64_fn>(
                        dlsym(RTLD_DEFAULT, "ggml_backend_hexagon_has_dma64"));
                }
                const bool dma64 = (has_dma64 != nullptr) && (reg != nullptr) && has_dma64(reg);
                const auto soc_arch = mobiinfer::hexagon_htp_arch_from_soc(
                    mobiinfer::android_prop_get("ro.soc.model"));
                if (!dma64 && (soc_arch == mobiinfer::HexagonHtpArch::V85 ||
                               soc_arch == mobiinfer::HexagonHtpArch::UNKNOWN)) {
                    LOG_E("nativeInit: Hexagon LES requires DMA64 on v85 or an unknown SoC");
                    return 0L;
                }
                // Standalone Omni pins p.devices = {htp0, nullptr} (single HTP0
                // session even when the Hexagon registry enumerates HTP1).
                // Allow Stage-2 on both fixed-window and paged DMA64 (W >= 32),
                // honoring OMNI_DSP_SLOT_MAP_STAGE2=0 as an unconditional kill switch.
                const bool omni_stage2_allowed =
                    !mobiinfer::android_env_is_set("OMNI_DSP_SLOT_MAP_STAGE2") ||
                    mobiinfer::android_env_is_one("OMNI_DSP_SLOT_MAP_STAGE2");
                handle->enforce_low_ram_video_ceiling = omni_requires_low_ram_video_ceiling(phys_ram);
                constexpr int64_t mib = 1024 * 1024;
                MoeMemoryProbe probe{};
                int quant_group_layers = 0;
                nlohmann::json unused_entries;
                mobiinfer::probe_experts_bundle(experts_dir, probe, quant_group_layers, unused_entries);
                // Include padding and keep the measured MiniCPM-o packed size as
                // a floor when bundle metadata cannot describe the allocation.
                const int64_t slot_bytes = probe.n_expert > 0
                    ? probe.total_expert_bytes / probe.n_expert : 0;
                const int64_t expert_slot_mib = std::max<int64_t>(44, (slot_bytes + slot_bytes / 10 + mib - 1) / mib);
                const int64_t dense_bytes = mobiinfer::probe_gguf_resident_dense_bytes(llm_path, true);
                int64_t vision_bytes = 0;
                if (is_video) {
                    std::error_code error;
                    const auto size = std::filesystem::file_size(vision_path, error);
                    if (!error && size > 0 && size <= static_cast<uintmax_t>(INT64_MAX) &&
                        std::ifstream(vision_path, std::ios::binary)) {
                        vision_bytes = static_cast<int64_t>(size);
                    } else {
                        LOG_W("nativeInit: vision projector size unavailable or unreadable; using conservative video reserve");
                    }
                }
                const int64_t reserve_mib = omni_paged_moe_reserve_mib(dense_bytes, vision_bytes, p.n_ctx, is_video);
                const int64_t draft_mib = draft_bytes > 0
                    ? std::max<int64_t>(kDsparkHeadroomMb, draft_bytes / mib + 128) : 0;
                const int64_t phys_ram_log_mb = phys_ram >= 0 ? phys_ram / mib : -1;

                if (!dma64) {
                    if (!set_moe_env("LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "1") ||
                        !set_moe_env("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", omni_stage2_allowed ? "1" : "0")) {
                        return 0L;
                    }
                    const auto profile = omni_fixed_window_moe_profile(
                        avail_mb, reserve_mib, draft_mib, expert_slot_mib, phys_ram, is_video);
                    if (profile.window == 0) {
                        LOG_E("nativeInit: insufficient memory for fixed-window Hexagon LES (avail_mb=%lld reserve_mib=%lld slot_mib=%lld is_video=%d)",
                              static_cast<long long>(avail_mb), static_cast<long long>(reserve_mib),
                              static_cast<long long>(expert_slot_mib), is_video ? 1 : 0);
                        return 0L;
                    }
                    handle->fits_low_ram_video_ceiling = profile.window == 16 && profile.draft_max == 0;
                    draft_max = profile.draft_max;
                    enable_dspark = draft_max > 0;
                    handle->env_guard.unset("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
                    const std::string default_layer_windows = omni_fixed_window_layer_windows(
                        profile.window, draft_max, probe.n_active_layers, probe.n_expert, probe.n_expert_used);
                    const bool apply_layer_windows =
                        !default_layer_windows.empty() &&
                        !mobiinfer::android_env_is_set("LLAMA_MOE_LAYER_WINDOWS");
                    if (!set_moe_env("LLAMA_MOE_CHUNK_PAGING", "0") ||
                        !set_moe_env("LLAMA_MOE_DECODE_WINDOW", std::to_string(profile.window)) ||
                        (apply_layer_windows && !set_moe_env("LLAMA_MOE_LAYER_WINDOWS", default_layer_windows)) ||
                        !set_moe_env("LLAMA_MOE_WINDOW_MAX_ROWS", std::to_string(std::max(1, draft_max + 1))) ||
                        !set_moe_env("LLAMA_MOE_PREFETCH_MAX_ROWS", std::to_string(std::max(1, draft_max + 1)))) {
                        return 0L;
                    }
                    LOG_I("nativeInit: using fixed-window Hexagon LES (phys_ram_mb=%lld avail_mb=%lld reserve_mib=%lld slot_mib=%lld draft_mib=%lld is_video=%d W=%d DSpark K=%d layer_windows=%s)",
                          static_cast<long long>(phys_ram_log_mb),
                          static_cast<long long>(avail_mb), static_cast<long long>(reserve_mib),
                          static_cast<long long>(expert_slot_mib), static_cast<long long>(draft_mib),
                          is_video ? 1 : 0, profile.window, draft_max,
                          apply_layer_windows ? "nonuniform" : "default");
                } else {
                    standalone_paging = true;

                    const auto profile = omni_paged_moe_profile(
                        avail_mb, reserve_mib, draft_mib, expert_slot_mib, phys_ram, is_video, dense_bytes);
                    if (profile.window == 0) {
                        LOG_E("nativeInit: insufficient live memory for paged LES (available=%lld MiB, reserved=%lld MiB, slot=%lld MiB)",
                              static_cast<long long>(avail_mb), static_cast<long long>(reserve_mib),
                              static_cast<long long>(expert_slot_mib));
                        return 0L;
                    }
                    handle->fits_low_ram_video_ceiling = profile.window == 16 && profile.draft_max == 0;
                    draft_max = profile.draft_max;
                    enable_dspark = draft_max > 0;

                    constexpr const char * shared_pool = "LLAMA_MOE_SHARED_PF_DEC_POOL";
                    const bool watermarks_ok = is_video
                        ? set_moe_env("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", std::to_string(kVideoSoftShrinkMb)) &&
                          set_moe_env("LLAMA_MOE_CHUNK_GROW_HIGH_MB", std::to_string(kVideoSoftGrowHighMb)) &&
                          set_moe_env("LLAMA_MOE_CHUNK_GROW_FLOOR_MB", std::to_string(kVideoSoftShrinkMb))
                        : (mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_SHRINK_LOW_MB") ||
                           set_moe_env("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", "1400")) &&
                          (mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_GROW_HIGH_MB") ||
                           set_moe_env("LLAMA_MOE_CHUNK_GROW_HIGH_MB", "1750"));
                    if (!watermarks_ok || !set_moe_env("LLAMA_MOE_CHUNK_PAGING", "1") ||
                        (!mobiinfer::android_env_is_nonempty(shared_pool) && !set_moe_env(shared_pool, "1")) ||
                        (!mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_EVICT_WEIGHTS") &&
                         !set_moe_env("LLAMA_MOE_CHUNK_EVICT_WEIGHTS", mobiinfer::kQwen35ChunkEvictWeights)) ||
                        !set_moe_env("LLAMA_MOE_CHUNK_PREALLOC", profile.window > 16 ? "1" : "0") ||
                        !set_moe_env("LLAMA_MOE_DECODE_WINDOW", std::to_string(profile.window)) ||
                        !set_moe_env("LLAMA_MOE_WINDOW_MAX_ROWS", std::to_string(std::max(1, draft_max + 1))) ||
                        !set_moe_env("LLAMA_MOE_PREFETCH_MAX_ROWS", std::to_string(std::max(1, draft_max + 1))) ||
                        !set_moe_env("LLAMA_MOE_CHUNK_SLOTS", std::to_string(profile.chunk_slots)) ||
                        !set_moe_env("LLAMA_MOE_K8_BACKINGS", std::to_string(profile.backings)) ||
                        !set_moe_env("LLAMA_MOE_CHUNK_BUDGET_MB", std::to_string(profile.budget_mib))) {
                        return 0L;
                    }
                    handle->env_guard.unset("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");

                    const auto set_moe_default = [&](const char * name, const auto & value) {
                        return mobiinfer::android_env_is_set(name) || set_moe_env(name, value);
                    };
                    const auto pool_value = mobiinfer::android_env_get_string(shared_pool);
                    // Match the MoE runtime's case-insensitive false values.
                    const bool shared_pool_enabled = pool_value != "0" &&
                        strcasecmp(pool_value.c_str(), "false") != 0 &&
                        strcasecmp(pool_value.c_str(), "off") != 0 &&
                        strcasecmp(pool_value.c_str(), "no") != 0;
                    const auto prefill = omni_prefill_batch_profile(profile, shared_pool_enabled);
                    p.n_batch = prefill.n_batch;
                    p.n_ubatch = prefill.n_ubatch;
                    constexpr const char * prefill_banks = "LLAMA_MOE_PREFILL_BANKS";
                    const auto banks = mobiinfer::android_env_get_string(prefill_banks);
                    int32_t configured_banks = prefill.prefill_banks;
                    common_runtime_config::parse_i32_env(banks.c_str(), configured_banks);
                    const int active_banks = std::clamp<int>(configured_banks, 1, prefill.prefill_banks);
                    const int delta_maps = shared_pool_enabled
                        ? omni_prefill_delta_maps(profile, p.moe_slot_bank, active_banks) : 0;
                    constexpr const char * map_reserve = "LLAMA_MOE_CHUNK_MAP_RESERVE";
                    int32_t configured_reserve = 8; // MoE pager default
                    const auto reserve_value = mobiinfer::android_env_get_string(map_reserve);
                    common_runtime_config::parse_i32_env(reserve_value.c_str(), configured_reserve);
                    // Raise MAX_MAPS and its reserve together so Decode cannot
                    // consume the entries set aside for temporary prefill chunks.
                    if (!set_moe_env(prefill_banks, std::to_string(active_banks)) ||
                        !set_moe_env("LLAMA_MOE_PREFILL_DELTA_INTERLEAVED", active_banks == 2 ? "1" : "0") ||
                        !set_moe_env("LLAMA_MOE_CHUNK_MAX_MAPS", std::to_string(profile.max_maps + delta_maps)) ||
                        (delta_maps > 0 && !set_moe_env(map_reserve,
                            std::to_string(std::clamp<int>(configured_reserve, 0, 128 - delta_maps) + delta_maps)))) {
                        return 0L;
                    }
                    const bool stage2_paged = omni_stage2_allowed && profile.window >= 32;
                    if (!set_moe_env("LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "0") ||
                        !set_moe_env("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", stage2_paged ? "1" : "0") ||
                        (stage2_paged &&
                         (!set_moe_default("LLAMA_MOE_DSP_STAGE2_STREAK", "2") ||
                          !set_moe_default("LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE", "0")))) {
                        return 0L;
                    }
                    if (is_duplex && prefill.prefill_banks >= 2 && avail_mb >= 7000 &&
                        !set_moe_default("LLAMA_MOE_PF_DELTA_RETAIN", "1")) {
                        return 0L;
                    }
                    if (profile.window > 16 &&
                        (!set_moe_default("LLAMA_MOE_PROGRESSIVE_BOOT", "1") ||
                         !set_moe_default("LLAMA_MOE_BOOT_WINDOW", std::to_string(omni_progressive_boot_window(profile.window, is_video))) ||
                         !set_moe_default("LLAMA_MOE_BOOT_STEP_CHUNKS", "8"))) {
                        return 0L;
                    }
                    LOG_I("nativeInit: paged LES available=%lld MiB reserve=%lld MiB W=%d(+8) CS=%d K8=%d budget=%d MiB DSpark K=%d prefill_banks=%d delta_maps=%d stage2=%d",
                          static_cast<long long>(avail_mb), static_cast<long long>(reserve_mib),
                          profile.window, profile.chunk_slots, profile.backings, profile.budget_mib, draft_max,
                          active_banks, delta_maps, stage2_paged ? 1 : 0);
                    LOG_I("nativeInit: paged Hexagon LES configured (slot_bank=%d phys_ram_mb=%lld avail_mb=%lld)",
                          p.moe_slot_bank,
                          static_cast<long long>(phys_ram / (1024LL * 1024LL)),
                          static_cast<long long>(avail_mb));
                }
            }

            if (enable_dspark) {
                handle->env_guard.set_if_unset("LLAMA_DSPARK_MEDIA_FEATURES", "1");
                handle->env_guard.set_if_unset("LLAMA_DSPARK_TARGET_POSITIONS", "1");

                if (p.devices.empty() && ggml_backend_reg_count() == 0) {
                    ggml_backend_load_all();
                }
                ggml_backend_dev_t htp0 = ggml_backend_dev_by_name("HTP0");
                ggml_backend_dev_t htp1 = ggml_backend_dev_by_name("HTP1");
                std::vector<ggml_backend_dev_t> draft_devices = omni_resolve_dspark_draft_devices(
                    has_borrowed,
                    p.devices,
                    htp0,
                    htp1,
                    draft_bytes,
                    [](ggml_backend_dev_t dev) {
                        return dev && std::strncmp(ggml_backend_dev_name(dev), "HTP", 3) == 0;
                    });

                if (p.n_ubatch > 0 && p.n_ubatch < draft_max + 1) {
                    p.n_ubatch = draft_max + 1;
                    p.n_batch  = std::max<int32_t>(p.n_batch, p.n_ubatch);
                }

                p.speculative.types                       = {COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK};
                p.speculative.draft.mparams.path          = resolved_draft_path;
                p.speculative.draft.n_gpu_layers          = 99;
                p.speculative.draft.devices               = std::move(draft_devices);
                p.speculative.draft.cache_type_k          = GGML_TYPE_Q8_0;
                p.speculative.draft.cache_type_v          = GGML_TYPE_Q8_0;
                p.speculative.draft.cache_type_k_explicit = true;
                p.speculative.draft.cache_type_v_explicit = true;
                p.speculative.draft.n_max                 = draft_max;
                p.speculative.draft.n_max_explicit        = true;
                p.speculative.draft.p_min                 = 0.5f;
                p.speculative.draft.cpuparams             = p.cpuparams;
                p.speculative.draft.cpuparams_batch       = p.cpuparams_batch;
                LOG_I("nativeInit: enabled DSpark speculative draft=%s n_max=%d KV=q8_0",
                      resolved_draft_path.c_str(), draft_max);
            }

            const int media_type = vision_path.empty() ? 1 : 2;
            std::string tts_bin_dir;
            if (!tts_path.empty()) {
                tts_bin_dir = parentDirOf(tts_path);
            } else if (!model_dir.empty()) {
                tts_bin_dir = model_dir + "/tts";
            }

            const std::string base_dir = !cache_dir.empty() ? cache_dir :
                (!model_dir.empty() ? model_dir : parentDirOf(llm_path));
            // Persist across process restarts, outside the disposable session directory.
            // An explicit env value (including empty/disabled) takes precedence.
            if (!mobiinfer::android_env_is_set("OMNI_PREFIX_SNAPSHOT_DIR") &&
                mobiinfer::android_prop_get(mobiinfer::prop_keys::kOmniPrefixSnapshot) == "1") {
                const std::string snapshot_dir = base_dir + "/omni-prefix-snapshot";
                if (base_dir.empty() || !handle->env_guard.set("OMNI_PREFIX_SNAPSHOT_DIR", snapshot_dir)) {
                    LOG_E("nativeInit: could not enable prefix snapshots; using normal prefill");
                } else {
                    LOG_I("nativeInit: prefix snapshot directory=%s", snapshot_dir.c_str());
                }
            }
            std::string work_pattern = (base_dir.empty() ? "." : base_dir) + "/omni-session.XXXXXX";
            if (!mkdtemp(work_pattern.data())) {
                LOG_E("nativeInit: could not create Omni session directory");
                return 0L;
            }
            handle->work_dir = std::move(work_pattern);
            const std::string output_dir = handle->work_dir + "/output";
            if (!ensureDirectoryExists(output_dir)) {
                LOG_E("nativeInit: could not create Omni output directory");
                return 0L;
            }

            LOG_I("nativeInit: llm=%s vision=%s audio=%s tts=%s experts=%s useTts=%d duplex=%d borrowed=%d nCtx=%d nThreads=%d",
                  llm_path.c_str(), vision_path.c_str(), audio_path.c_str(), tts_path.c_str(),
                  experts_dir.c_str(), enable_tts ? 1 : 0, is_duplex ? 1 : 0, has_borrowed ? 1 : 0,
                  p.n_ctx, p.cpuparams.n_threads);

            // Device A/B knobs for TTS-LLaMA placement (default off). An explicit
            // env value wins; the handle's env guard restores them on teardown.
            for (const auto & [prop, env_name] : {
                     std::pair<const char *, const char *>{mobiinfer::prop_keys::kOmniTtsGpuLayers, "OMNI_TTS_N_GPU_LAYERS"},
                     std::pair<const char *, const char *>{mobiinfer::prop_keys::kOmniVideoSpeechBudget, "OMNI_DUPLEX_VIDEO_SPEECH_BUDGET"}}) {
                const std::string value = mobiinfer::android_prop_get(prop);
                if (value.empty() || mobiinfer::android_env_is_set(env_name)) {
                    continue;
                }
                if (handle->env_guard.set(env_name, value)) {
                    LOG_I("nativeInit: %s=%s (from %s)", env_name, value.c_str(), prop);
                } else {
                    LOG_W("nativeInit: could not apply %s", prop);
                }
            }

            // 3-way heterogeneous offload:
            // - 35B LLM + ViT on Hexagon HTP0
            // - APM Whisper + Token2Wav DiT/encoder on Adreno Vulkan0 (auto-falls back to CPU)
            // - TTS LLM and CausalHiFT vocoder default to CPU. omni_init applies
            //   the OMNI_TTS_N_THREADS and OMNI_TTS_N_GPU_LAYERS overrides for the backbone.
            struct omni_context * ctx = omni_init(
                handle->params.get(),
                media_type,
                enable_tts,
                tts_bin_dir,
                /*tts_gpu_layers=*/0,
                /*token2wav_device=*/"vulkan",
                is_duplex,
                /*existing_model=*/has_borrowed ? borrowed.model : nullptr,
                /*existing_ctx=*/has_borrowed ? borrowed.ctx : nullptr,
                output_dir,
                audio_use_gpu,
                prompt_cache);

            if (ctx == nullptr) {
                LOG_E("nativeInit: omni_init returned null");
                return 0L;
            }

            // RAII scope guard owning ctx + engine_global_ref until published to Kotlin.
            // Declared after `handle` so unwind destroys ctx (joining all worker threads)
            // and deletes engine_global_ref BEFORE ~MiniCpmOHandle() releases the borrowed
            // LLM lease, removes work_dir, and restores env_guard.
            struct InitPublishGuard {
                JNIEnv *              jni_env   = nullptr;
                MiniCpmOHandle *      owner     = nullptr;
                struct omni_context * omni_ctx  = nullptr;
                bool                  committed = false;

                ~InitPublishGuard() {
                    if (committed) {
                        return;
                    }
                    if (owner != nullptr) {
                        std::lock_guard<std::mutex> slock(owner->stop_signal_mtx);
                        if (owner->stop_ctx == omni_ctx) {
                            owner->stop_ctx = nullptr;
                        }
                    }
                    if (omni_ctx != nullptr) {
                        omni_clear_audio_output_cb(omni_ctx);
                        omni_free(omni_ctx);
                        if (owner != nullptr && owner->ctx == omni_ctx) {
                            owner->ctx = nullptr;
                        }
                    }
                    if (owner != nullptr && owner->engine_global_ref != nullptr && jni_env != nullptr) {
                        jni_env->DeleteGlobalRef(owner->engine_global_ref);
                        owner->engine_global_ref = nullptr;
                    }
                }
            } publish_guard{env, handle.get(), ctx, false};

            if (standalone_paging && llama_moe_chunk_paging_mapped_bytes(ctx->ctx_llama) == 0) {
                LOG_E("nativeInit: Hexagon LES initialized without chunk paging");
                return 0L;
            }

            if (is_video) {
                int64_t ready_avail_mb = readProcMemAvailableMb();
                if (ready_avail_mb >= 0 && ready_avail_mb < kVideoSoftShrinkMb) {
                    llama_moe_reclaim_growth(ctx->ctx_llama, kVideoSoftGrowHighMb);
                    ready_avail_mb = readProcMemAvailableMb();
                    if (ready_avail_mb >= 0 && ready_avail_mb < kVideoSoftShrinkMb) {
                        LOG_W("nativeInit: video MemAvailable after reclaim=%lld MiB, below soft target of %d MiB",
                              static_cast<long long>(ready_avail_mb), kVideoSoftShrinkMb);
                    }
                }
                if (ready_avail_mb >= 0 && ready_avail_mb < kVideoEmergencyFloorMb) {
                    LOG_E("nativeInit: video MemAvailable after init=%lld MiB, below emergency floor of %d MiB",
                          static_cast<long long>(ready_avail_mb), kVideoEmergencyFloorMb);
                    return 0L;
                }
            }

            if (is_video && !omni_vision_loaded(ctx)) {
                LOG_E("nativeInit: required vision encoder initialization failed");
                return 0L;
            }

            if (enable_tts && (!ctx->ctx_tts_llama || !ctx->token2wav_initialized || !ctx->token2wav_session)) {
                LOG_E("nativeInit: required native TTS or Token2Wav initialization failed");
                return 0L;
            }

            // Enable async pipeline so stream_prefill supports audio+vision+text and duplex mode.
            ctx->async = true;
            handle->ctx = ctx;
            {
                std::lock_guard<std::mutex> slock(handle->stop_signal_mtx);
                handle->stop_ctx = ctx;
            }

            // Resolve JVM callback handle for streaming 24 kHz PCM chunks back to Kotlin.
            if (env->GetJavaVM(&handle->jvm) == JNI_OK && thiz != nullptr) {
                jclass local_cls = env->GetObjectClass(thiz);
                if (local_cls != nullptr) {
                    jmethodID mid = env->GetMethodID(local_cls, "onAudioChunkFromNative", "([FIZJ)V");
                    env->DeleteLocalRef(local_cls);
                    if (mid != nullptr) {
                        handle->on_audio_chunk_id = mid;
                        jobject global_ref = env->NewGlobalRef(thiz);
                        if (global_ref != nullptr) {
                            handle->engine_global_ref = global_ref;
                        } else if (env->ExceptionCheck()) {
                            env->ExceptionClear();
                            LOG_W("nativeInit: NewGlobalRef(thiz) failed for OmniEngine");
                        }
                    } else if (env->ExceptionCheck()) {
                        env->ExceptionClear();
                        LOG_W("nativeInit: onAudioChunkFromNative([FIZJ)V not found on OmniEngine");
                    }
                } else if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                }
            }

            MiniCpmOHandle * raw_handle = handle.get();
            bindAudioCallback(raw_handle);

            const jlong id = static_cast<jlong>(g_handle_registry.publish(std::move(handle)));
            publish_guard.committed = true;
            LOG_I("nativeInit: success handle=%p", static_cast<void *>(raw_handle));
            return id;
        },
        static_cast<jlong>(0L),
        [](const char * msg) { LOG_E("nativeInit threw: %s", msg); });
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeEnableVision(
    JNIEnv * env, jobject /* thiz */, jlong handlePtr, jstring visionPath) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            auto h = acquireHandle(handlePtr);
            if (!h) return JNI_FALSE;
            std::lock_guard<std::mutex> lock(h->mtx);
            std::shared_lock<std::shared_mutex> ctx_rlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire) || !h->ctx) return JNI_FALSE;
            if (omni_vision_loaded(h->ctx)) return JNI_TRUE;
            if (omni_hexagon_reload_blocked()) {
                LOG_E("nativeEnableVision: Hexagon shared-memory quarantine blocks vision attachment");
                return JNI_FALSE;
            }
            const bool borrowed_low_ram_paging = h->borrowed_from_llama_engine &&
                llama_moe_chunk_resident_chunks(h->ctx->ctx_llama) >= 0 &&
                omni_requires_low_ram_video_ceiling(mobiinfer::read_total_physical_ram_bytes());
            if ((h->enforce_low_ram_video_ceiling && !h->fits_low_ram_video_ceiling) || borrowed_low_ram_paging) {
                LOG_W("nativeEnableVision: the active voice session does not guarantee the low-RAM video ceiling (W=16, K=0)");
                return JNI_FALSE;
            }
            // The target and draft are already resident. The native upgrade checks
            // the selected vision encoder against the live context and budgets its allocation.
            const std::string path = jni_guard::jstring_to_std_string(env, visionPath);
            return omni_enable_vision(h->ctx, path, h->enforce_low_ram_video_ceiling) ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativeEnableVision threw: %s", msg); });
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeInitSystemPrompt(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jstring systemPrompt, jstring refAudioPath) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                LOG_E("nativeInitSystemPrompt: null or retired handle");
                return JNI_FALSE;
            }
            std::lock_guard<std::mutex> lock(h->mtx);
            std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire) || h->ctx == nullptr) {
                LOG_E("nativeInitSystemPrompt: missing or stopped omni_context");
                return JNI_FALSE;
            }

            const std::string sys_prompt = jni_guard::jstring_to_std_string(env, systemPrompt);
            const std::string ref_audio  = jni_guard::jstring_to_std_string(env, refAudioPath);

            if (h->ctx->system_prompt_initialized) {
                resetSessionForReuse(h.get());
            }
            if (h->stop_requested.load(std::memory_order_acquire)) {
                h->ctx->session_stop_event.store(true);
                return JNI_FALSE;
            }
            h->transcribe_cancelled.store(false, std::memory_order_release);
            h->ctx->break_event.store(false);

            if (!sys_prompt.empty()) {
                std::string prefix;
                std::string suffix;
                if (!ref_audio.empty()) {
                    prefix = "<|im_start|>system\n" + sys_prompt + "\n<|audio_start|>";
                    suffix = h->ctx->duplex_mode
                        ? (h->ctx->duplex_slot_protocol ? "<|audio_end|><|im_end|>" : "<|audio_end|><|im_end|>\n")
                        : "<|audio_end|><|im_end|>\n<|im_start|>user\n";
                    h->ctx->ref_audio_path = ref_audio;
                } else {
                    prefix = "<|im_start|>system\n" + sys_prompt;
                    suffix = h->ctx->duplex_mode
                        ? (h->ctx->duplex_slot_protocol ? "<|im_end|>" : "<|im_end|>\n")
                        : "<|im_end|>\n<|im_start|>user\n";
                }
                h->ctx->audio_voice_clone_prompt = prefix;
                h->ctx->audio_assistant_prompt   = suffix;
                h->ctx->omni_voice_clone_prompt  = prefix;
                h->ctx->omni_assistant_prompt    = suffix;
            } else if (!ref_audio.empty()) {
                h->ctx->ref_audio_path = ref_audio;
            }

            h->ctx->system_prompt_initialized = false;
            const bool ok = stream_prefill(h->ctx, ref_audio, "", /*index=*/0);
            LOG_I("nativeInitSystemPrompt: ok=%d n_past=%d", ok ? 1 : 0, h->ctx->n_past);
            return ok ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativeInitSystemPrompt threw: %s", msg); });
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativePrefillUnit(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jfloatArray audioPcm16k, jbyteArray imageBytes,
    jstring text, jint unitIndex, jboolean isEnd) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                LOG_E("nativePrefillUnit: null or retired handle");
                return JNI_FALSE;
            }
            std::lock_guard<std::mutex> lock(h->mtx);
            std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire) || h->ctx == nullptr) {
                LOG_E("nativePrefillUnit: missing or stopped omni_context");
                return JNI_FALSE;
            }

            if (imageBytes != nullptr && !omni_vision_loaded(h->ctx)) return JNI_FALSE;

            if (!h->ctx->system_prompt_initialized) {
                if (!stream_prefill(h->ctx, h->ctx->ref_audio_path, "", /*index=*/0)) {
                    LOG_E("nativePrefillUnit: lazy system prompt init failed");
                    return JNI_FALSE;
                }
            }

            const std::string text_str = jni_guard::jstring_to_std_string(env, text);
            const int seq = h->unit_counter.fetch_add(1) + 1;
            const int effective_idx = (unitIndex > 0) ? static_cast<int>(unitIndex) : seq;

            // The encoder decodes these WAV bytes from memory; no temporary file is written.
            std::shared_ptr<const audition_audio_u8> wav;
            if (audioPcm16k != nullptr) {
                jni_guard::ScopedJniFloatArrayElements pcm(env, audioPcm16k);
                if (pcm) {
                    auto staged = std::make_shared<audition_audio_u8>();
                    if (!omni_pcm16k_to_wav(pcm.data(), pcm.length(), staged->buf)) {
                        LOG_E("nativePrefillUnit: failed to stage PCM audio");
                        return JNI_FALSE;
                    }
                    wav = std::move(staged);
                }
            }

            std::string img_path;
            if (imageBytes != nullptr) {
                jni_guard::ScopedJniByteArrayElements img(env, imageBytes);
                if (img && img.length() > 0) {
                    ensureDirectoryExists(h->work_dir);
                    const char * ext = detectImageExtension(img.data(), img.length());
                    img_path = h->work_dir + "/unit_" + std::to_string(seq) + ext;
                    if (!writeBinaryFile(img_path, img.data(), img.length())) {
                        LOG_E("nativePrefillUnit: failed to stage image bytes");
                        return JNI_FALSE;
                    }
                    h->temp_files.push_back(img_path);
                }
            }

            if (!wav && img_path.empty() && text_str.empty()) {
                LOG_W("nativePrefillUnit: empty unit (no audio, image, or text)");
                return JNI_FALSE;
            }

            const bool ok = stream_prefill(
                h->ctx,
                /*aud_fname=*/"",
                img_path,
                effective_idx,
                /*max_slice_nums=*/-1,
                text_str,
                /*frame=*/nullptr,
                /*raw_rgb=*/nullptr,
                std::move(wav));

            if (ok && isEnd == JNI_TRUE && !h->ctx->duplex_mode && h->ctx->llm_thread_info != nullptr) {
                h->ctx->llm_thread_info->wait_for_prefill();
            }

            return ok ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativePrefillUnit threw: %s", msg); });
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDecodeUnit(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jint maxTokens, jboolean deliverAudioCallback, jboolean speak) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                LOG_E("nativeDecodeUnit: null or retired handle");
                return jni_utf8::new_jstring(env, makeErrorDecodeJson());
            }
            std::lock_guard<std::mutex> lock(h->mtx);
            std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire) || h->ctx == nullptr || h->params == nullptr) {
                LOG_E("nativeDecodeUnit: missing or stopped omni_context");
                return jni_utf8::new_jstring(env, makeErrorDecodeJson());
            }

            h->last_audio_samples.store(0, std::memory_order_relaxed);
            h->deliver_audio_cb.store(deliverAudioCallback == JNI_TRUE, std::memory_order_release);

            const int32_t prev_n_predict = h->params->n_predict;
            const int prev_max_chunk = h->ctx->max_new_speak_tokens_per_chunk;
            if (maxTokens > 0) {
                h->params->n_predict = static_cast<int32_t>(maxTokens);
                if (h->ctx->duplex_mode) {
                    h->ctx->max_new_speak_tokens_per_chunk = static_cast<int>(maxTokens);
                }
            }

            const int round_idx = h->round_counter++;
            const bool ok = stream_decode(h->ctx, h->work_dir, round_idx, speak == JNI_TRUE);

            h->params->n_predict = prev_n_predict;
            h->ctx->max_new_speak_tokens_per_chunk = prev_max_chunk;

            std::string text;
            bool is_listen   = h->ctx->ended_with_listen.load();
            bool end_of_turn = h->ctx->current_turn_ended;
            {
                std::lock_guard<std::mutex> tlock(h->ctx->text_mtx);
                while (!h->ctx->text_queue.empty()) {
                    std::string piece = std::move(h->ctx->text_queue.front());
                    h->ctx->text_queue.pop_front();
                    if (piece == "__IS_LISTEN__") {
                        is_listen = true;
                    } else if (piece == "__END_OF_TURN__") {
                        end_of_turn = true;
                    } else {
                        text += piece;
                    }
                }
            }

            // Keep staged unit media files alive across decode turns so async full-duplex
            // encoder_thread never sees unit N+1 unlinked while unit N finishes decoding;
            // temp_files are unlinked in nativeReset / nativeInitSystemPrompt / nativeFree.
            nlohmann::json result = {
                {"ok", ok},
                {"text", text},
                {"is_listen", is_listen},
                {"end_of_turn", end_of_turn},
                {"audio_samples", h->last_audio_samples.load(std::memory_order_relaxed)},
            };
            // A token-capped reply can end inside a codepoint; replace it instead of throwing.
            return jni_utf8::new_jstring(env, result.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        },
        [&]() -> jstring { return jni_utf8::new_jstring(env, makeErrorDecodeJson()); },
        [](const char * msg) { LOG_E("nativeDecodeUnit threw: %s", msg); });
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeRequestStop(
    JNIEnv * /*env*/, jobject /*thiz*/, jlong handlePtr) {
    jni_guard::jni_catch_all_void(
        [&]() {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                return;
            }
            // An in-flight decode can hold the operation mutex. Mark the queues
            // stopped and wake their consumers under the leaf stop_signal_mtx
            // without waiting for that operation or racing nativeFree.
            h->stop_requested.store(true, std::memory_order_release);
            h->deliver_audio_cb.store(false, std::memory_order_release);
            std::lock_guard<std::mutex> slock(h->stop_signal_mtx);
            if (h->stop_ctx != nullptr) {
                omni_request_stop(h->stop_ctx);
            }
        },
        [](const char * msg) { LOG_E("nativeRequestStop threw: %s", msg); });
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDuplexBegin(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jstring systemPrompt, jstring refAudioPath,
    jint forceListenCount, jfloat lsThreshold) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                LOG_E("nativeDuplexBegin: null or retired handle");
                return JNI_FALSE;
            }
            std::lock_guard<std::mutex> lock(h->mtx);
            std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire) || h->ctx == nullptr || h->params == nullptr) {
                LOG_E("nativeDuplexBegin: missing or stopped omni_context");
                return JNI_FALSE;
            }
            if (!h->ctx->duplex_mode || !h->ctx->async) {
                LOG_E("nativeDuplexBegin: omni_context was not initialized with duplexMode=true");
                return JNI_FALSE;
            }

            const auto begin_time = std::chrono::steady_clock::now();
            const std::string sys_prompt = jni_guard::jstring_to_std_string(env, systemPrompt);
            const std::string ref_audio  = jni_guard::jstring_to_std_string(env, refAudioPath);

            if (h->ctx->duplex_session != nullptr || h->ctx->system_prompt_initialized || h->ctx->n_past != 0) {
                resetSessionForReuse(h.get());
            }
            if (h->stop_requested.load(std::memory_order_acquire)) {
                h->ctx->session_stop_event.store(true);
                return JNI_FALSE;
            }

            h->ctx->force_listen_count = std::max(0, static_cast<int>(forceListenCount));
            h->ctx->force_listen_used  = 0;
            h->ctx->ls_speak_threshold = (lsThreshold > 0.0f) ? static_cast<float>(lsThreshold) : 0.3f;

            const int32_t eff_n_ctx = std::max<int32_t>(2048, h->params->n_ctx);
            h->ctx->sliding_window_config.mode              = "basic";
            h->ctx->sliding_window_config.high_water_tokens = std::max(1024, static_cast<int>(eff_n_ctx) - 768);
            h->ctx->sliding_window_config.low_water_tokens  = std::max(768, static_cast<int>(eff_n_ctx) - 1408);

            const std::string effective_sys_prompt = !sys_prompt.empty()
                ? sys_prompt
                : (h->ctx->duplex_slot_protocol
                    ? "Streaming Omni Conversation."
                    : "Streaming Duplex Conversation! You are a helpful assistant.");
            if (!ref_audio.empty()) {
                const std::string prefix = "<|im_start|>system\n" + effective_sys_prompt + "\n<|audio_start|>";
                const std::string suffix = h->ctx->duplex_slot_protocol
                    ? "<|audio_end|><|im_end|>"
                    : "<|audio_end|><|im_end|>\n";
                h->ctx->ref_audio_path           = ref_audio;
                h->ctx->audio_voice_clone_prompt = prefix;
                h->ctx->audio_assistant_prompt   = suffix;
                h->ctx->omni_voice_clone_prompt  = prefix;
                h->ctx->omni_assistant_prompt    = suffix;
            } else {
                const std::string prefix = "<|im_start|>system\n" + effective_sys_prompt;
                const std::string suffix = h->ctx->duplex_slot_protocol
                    ? "<|im_end|>"
                    : "<|im_end|>\n";
                h->ctx->ref_audio_path.clear();
                h->ctx->audio_voice_clone_prompt = prefix;
                h->ctx->audio_assistant_prompt   = suffix;
                h->ctx->omni_voice_clone_prompt  = prefix;
                h->ctx->omni_assistant_prompt    = suffix;
            }

            if (h->ctx->duplex_slot_protocol && h->ctx->ctx_audio != nullptr) {
                audition_set_streaming_mel_floor(h->ctx->ctx_audio, true);
            }

            {
                std::lock_guard<std::mutex> stage_lock(h->duplex_stage_mtx);
                h->duplex_ring_idx = 0;
            }
            h->duplex_in_flight.store(0, std::memory_order_release);
            {
                std::lock_guard<std::mutex> carry_lock(h->duplex_text_carry_mtx);
                h->duplex_text_carry.clear();
            }
            h->last_audio_samples.store(0, std::memory_order_relaxed);
            h->transcribe_cancelled.store(false, std::memory_order_release);
            h->ctx->break_event.store(false);
            h->ctx->system_prompt_initialized = false;
            h->deliver_audio_cb.store(true, std::memory_order_release);

            ensureDirectoryExists(h->work_dir);
            h->ctx->retain_duplex_prefix = true;
            const bool ok = omni_duplex_session_begin(h->ctx, ref_audio, h->work_dir);
            if (!ok) {
                h->deliver_audio_cb.store(false, std::memory_order_release);
            } else {
                std::lock_guard<std::mutex> plock(h->peek_mtx);
                h->peek_ctx = h->ctx;
            }
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin_time).count();
            LOG_I("nativeDuplexBegin: ok=%d n_past=%d n_ctx=%d high_water=%d low_water=%d force_listen=%d ls_thresh=%.2f elapsed_ms=%.1f",
                  ok ? 1 : 0, h->ctx->n_past, eff_n_ctx,
                  h->ctx->sliding_window_config.high_water_tokens,
                  h->ctx->sliding_window_config.low_water_tokens,
                  h->ctx->force_listen_count, h->ctx->ls_speak_threshold, elapsed_ms);
            return ok ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativeDuplexBegin threw: %s", msg); });
}

static jlong duplex_push_unit(
    JNIEnv * env, jlong handlePtr, jfloatArray audioPcm16k, jint audioSampleCount, jbyteArray imageBytes,
    jstring eventText, jint maxSliceNums, jlong userSeq,
    bool raw_rgb, jint width, jint height) {
    return jni_guard::jni_catch_all(
        [&]() -> jlong {
            auto h = acquireHandle(handlePtr);
            if (!h || h->stop_requested.load(std::memory_order_acquire)) {
                return 0L;
            }
            std::shared_lock<std::shared_mutex> ctx_rlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire)) {
                return 0L;
            }
            struct omni_context * ctx = h->ctx;
            if (ctx == nullptr || ctx->duplex_session == nullptr) {
                return 0L;
            }

            if (imageBytes != nullptr && !omni_vision_loaded(ctx)) return 0L;

            if (audioPcm16k == nullptr ? audioSampleCount != 0 :
                    audioSampleCount <= 0 || audioSampleCount > env->GetArrayLength(audioPcm16k)) {
                return 0L;
            }

            std::string event_text = jni_guard::jstring_to_std_string(env, eventText);

            // Live real-time backpressure: never let live call latency drift behind real time,
            // except when delivering an asynchronous tool result event_text.
            const int32_t cur_in_flight = h->duplex_in_flight.load(std::memory_order_acquire);
            if (event_text.empty() && cur_in_flight >= 3) {
                LOG_W("nativeDuplexPushUnit: dropping frame seq=%lld (in_flight=%d >= 3)",
                      static_cast<long long>(userSeq), cur_in_flight);
                return 0L;
            }
            const bool drop_image_for_backpressure = event_text.empty() && (cur_in_flight >= 2);
            if (drop_image_for_backpressure && imageBytes != nullptr) {
                LOG_I("nativeDuplexPushUnit: dropping image on seq=%lld (in_flight=%d >= 2)",
                      static_cast<long long>(userSeq), cur_in_flight);
            }

            // Stage into 64-slot ring buffer (matching native DuplexPipeline queue capacity)
            // without locking h->mtx so pushUnit never deadlocks or serializes against
            // nativeDuplexPollResult or overwrites in-flight media. Silent continuation ticks
            // (audioPcm16k == null, imageBytes == null, eventText == "") skip disk staging
            // completely and drive a 2-token <unit><ai_spoken_slot> step with zero Vulkan0 APM contention.
            // Audio is handed to the encoder as in-memory WAV bytes; only images are staged on disk.
            std::shared_ptr<const audition_audio_u8> wav;
            std::string img_path;
            const bool want_image =
                imageBytes != nullptr && !drop_image_for_backpressure;
            std::shared_ptr<vision_image_u8> raw_image;
            if (want_image && raw_rgb) {
                const jsize length = env->GetArrayLength(imageBytes);
                const size_t expected = vision_live_rgb24_size(width, height);
                if (expected == 0 || static_cast<size_t>(length) != expected) return 0L;

                raw_image = std::make_shared<vision_image_u8>();
                raw_image->nx = width;
                raw_image->ny = height;
                raw_image->buf.resize(expected);
                env->GetByteArrayRegion(imageBytes, 0, length, reinterpret_cast<jbyte *>(raw_image->buf.data()));
                if (env->ExceptionCheck()) return 0L;
            }
            const bool stage_image = want_image && !raw_rgb;
            if (audioPcm16k != nullptr || stage_image) {
                constexpr uint32_t kDuplexStageRingMask = 63u;
                std::lock_guard<std::mutex> stage_lock(h->duplex_stage_mtx);
                const uint32_t slot = (h->duplex_ring_idx++) & kDuplexStageRingMask;
                ensureDirectoryExists(h->work_dir);

                if (audioPcm16k != nullptr) {
                    // Copy the valid prefix once into reusable native storage. The JVM array
                    // stays unpinned while the WAV bytes are built.
                    auto & pcm = h->duplex_audio_scratch;
                    const auto count = static_cast<size_t>(audioSampleCount);
                    if (pcm.size() < count) {
                        pcm.resize(count);
                    }
                    env->GetFloatArrayRegion(audioPcm16k, 0, audioSampleCount, pcm.data());
                    if (env->ExceptionCheck()) {
                        return 0L;
                    }
                    auto staged = std::make_shared<audition_audio_u8>();
                    if (!omni_pcm16k_to_wav(pcm.data(), audioSampleCount, staged->buf)) {
                        LOG_E("nativeDuplexPushUnit: failed to stage PCM audio");
                        return 0L;
                    }
                    wav = std::move(staged);
                }

                if (stage_image) {
                    jni_guard::ScopedJniByteArrayElements img(env, imageBytes);
                    if (img && img.length() > 0) {
                        const std::string base = h->work_dir + "/duplex_unit_" + std::to_string(slot);
                        ::unlink((base + ".jpg").c_str());
                        ::unlink((base + ".png").c_str());
                        const char * ext = detectImageExtension(img.data(), img.length());
                        img_path = base + ext;
                        if (!writeBinaryFile(img_path, img.data(), img.length())) {
                            LOG_E("nativeDuplexPushUnit: failed to stage image bytes");
                            img_path.clear();
                        }
                    }
                }
            }

            const bool is_continuation_tick =
                (audioPcm16k == nullptr) && (imageBytes == nullptr) && event_text.empty();
            if (!is_continuation_tick && !wav && img_path.empty() && !raw_image && event_text.empty()) {
                return 0L;
            }

            OmniDuplexFrame frame;
            frame.aud_wav        = std::move(wav);
            frame.img_fname      = std::move(img_path);
            frame.text           = std::move(event_text);
            frame.raw_rgb        = std::move(raw_image);
            frame.max_slice_nums = (maxSliceNums > 0) ? static_cast<int>(maxSliceNums) : 1;
            frame.user_seq       = static_cast<int64_t>(userSeq);

            h->duplex_in_flight.fetch_add(1, std::memory_order_acq_rel);
            const int64_t frame_id = omni_duplex_push_frame(ctx, frame);
            if (frame_id < 1) {
                h->duplex_in_flight.fetch_sub(1, std::memory_order_acq_rel);
                if (!frame.img_fname.empty()) {
                    ::unlink(frame.img_fname.c_str());
                }
                return 0L;
            }
            return static_cast<jlong>(frame_id);
        },
        static_cast<jlong>(0L),
        [](const char * msg) { LOG_E("nativeDuplexPushUnit threw: %s", msg); });
}

JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDuplexPushUnit(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jfloatArray audioPcm16k, jint audioSampleCount, jbyteArray imageBytes,
    jstring eventText, jint maxSliceNums, jlong userSeq) {
    return duplex_push_unit(env, handlePtr, audioPcm16k, audioSampleCount, imageBytes,
                            eventText, maxSliceNums, userSeq, false, 0, 0);
}

JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDuplexPushRawRgb(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jfloatArray audioPcm16k, jint audioSampleCount, jbyteArray rgb, jint width, jint height,
    jstring eventText, jint maxSliceNums, jlong userSeq) {
    if (rgb == nullptr) return 0L;
    return duplex_push_unit(env, handlePtr, audioPcm16k, audioSampleCount, rgb,
                            eventText, maxSliceNums, userSeq, true, width, height);
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDuplexPollResult(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jint timeoutMs) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            auto h = acquireHandle(handlePtr);
            if (!h || h->stop_requested.load(std::memory_order_acquire)) {
                return jni_utf8::new_jstring(env, makeEmptyDuplexPollJson());
            }
            std::shared_lock<std::shared_mutex> ctx_rlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire)) {
                return jni_utf8::new_jstring(env, makeEmptyDuplexPollJson());
            }
            struct omni_context * ctx = h->ctx;
            if (ctx == nullptr || ctx->duplex_session == nullptr) {
                return jni_utf8::new_jstring(env, makeEmptyDuplexPollJson());
            }

            OmniDuplexFrameResult r{};
            const bool got = omni_duplex_wait_next_frame(ctx, &r, static_cast<int>(timeoutMs));
            if (got) {
                int32_t prev = h->duplex_in_flight.load(std::memory_order_acquire);
                while (prev > 0 && !h->duplex_in_flight.compare_exchange_weak(
                           prev, prev - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                }
            }
            const int32_t in_flight = std::max<int32_t>(
                0, h->duplex_in_flight.load(std::memory_order_acquire));
            std::string frame_text;
            if (got) {
                // Hold a split codepoint back only while the model keeps speaking.
                std::lock_guard<std::mutex> carry_lock(h->duplex_text_carry_mtx);
                frame_text = jni_utf8::join_utf8_stream_chunk(h->duplex_text_carry, r.text, r.ok && r.is_speak);
            }

            nlohmann::json j = {
                {"has_frame", got},
                {"ok", got ? r.ok : false},
                {"user_seq", got ? r.user_seq : 0},
                {"frame_id", got ? r.frame_id : -1},
                {"is_speak", got ? r.is_speak : false},
                {"text", frame_text},
                {"n_past", got ? r.n_past_after : 0},
                {"ms_encode", got ? r.ms_encode : 0.0},
                {"ms_prefill", got ? r.ms_prefill : 0.0},
                {"ms_decode", got ? r.ms_decode : 0.0},
                {"ms_total", got ? r.ms_total : 0.0},
                {"in_flight", in_flight},
            };
            return jni_utf8::new_jstring(env, j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        },
        [&]() -> jstring { return jni_utf8::new_jstring(env, makeEmptyDuplexPollJson()); },
        [](const char * msg) { LOG_E("nativeDuplexPollResult threw: %s", msg); });
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDuplexPeekLiveText(
    JNIEnv * env, jobject /* thiz */, jlong handlePtr) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            auto h = acquireHandle(handlePtr);
            if (!h || h->stop_requested.load(std::memory_order_acquire)) {
                return jni_utf8::new_jstring(env, "");
            }
            std::shared_lock<std::shared_mutex> ctx_rlock(h->ctx_rw_mtx);
            std::string live_text;
            {
                std::lock_guard<std::mutex> plock(h->peek_mtx);
                if (h->peek_ctx != nullptr && !h->stop_requested.load(std::memory_order_acquire)) {
                    bool is_speaking = false;
                    live_text = omni_duplex_peek_live_text(h->peek_ctx, &is_speaking);
                    if (!is_speaking) {
                        live_text.clear();
                    }
                }
            }
            return jni_utf8::new_jstring(env, live_text);
        },
        [&]() -> jstring { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOG_E("nativeDuplexPeekLiveText threw: %s", msg); });
}

JNIEXPORT jlong JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDuplexBargeIn(
    JNIEnv * /* env */, jobject /* thiz */, jlong handlePtr) {
    return jni_guard::jni_catch_all(
        [&]() -> jlong {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                return -1;
            }
            std::shared_lock<std::shared_mutex> ctx_rlock(h->ctx_rw_mtx);
            if (h->ctx == nullptr || h->stop_requested.load(std::memory_order_acquire)) {
                return -1;
            }
            stop_speek(h->ctx);
            {
                std::lock_guard<std::mutex> carry_lock(h->duplex_text_carry_mtx);
                h->duplex_text_carry.clear();
            }
            return static_cast<jlong>(h->ctx->audio_generation.load(std::memory_order_acquire));
        },
        static_cast<jlong>(-1),
        [](const char * msg) { LOG_E("nativeDuplexBargeIn threw: %s", msg); });
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeDuplexEnd(
    JNIEnv * /* env */, jobject /* thiz */, jlong handlePtr) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                return JNI_FALSE;
            }
            h->deliver_audio_cb.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> plock(h->peek_mtx);
                h->peek_ctx = nullptr;
            }
            {
                std::lock_guard<std::mutex> slock(h->stop_signal_mtx);
                if (h->stop_ctx != nullptr) {
                    omni_request_stop(h->stop_ctx);
                }
            }
            std::lock_guard<std::mutex> lock(h->mtx);
            std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
            {
                std::lock_guard<std::mutex> plock(h->peek_mtx);
                h->peek_ctx = nullptr;
            }
            if (h->ctx == nullptr) {
                return JNI_FALSE;
            }
            omni_prepare_for_reuse(h->ctx);
            h->duplex_in_flight.store(0, std::memory_order_release);
            {
                std::lock_guard<std::mutex> carry_lock(h->duplex_text_carry_mtx);
                h->duplex_text_carry.clear();
            }
            return JNI_TRUE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativeDuplexEnd threw: %s", msg); });
}

JNIEXPORT jboolean JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeReset(
    JNIEnv * /* env */, jobject /* thiz */, jlong handlePtr) {
    return jni_guard::jni_catch_all(
        [&]() -> jboolean {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                return JNI_FALSE;
            }
            std::lock_guard<std::mutex> lock(h->mtx);
            std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire) || h->ctx == nullptr) {
                return JNI_FALSE;
            }

            const bool was_initialized = h->ctx->system_prompt_initialized;
            h->transcribe_cancelled.store(false, std::memory_order_release);
            resetSessionForReuse(h.get());
            const bool ok = was_initialized
                ? stream_prefill(h->ctx, h->ctx->ref_audio_path, "", /*index=*/0)
                : true;

            LOG_I("nativeReset: ok=%d n_past=%d", ok ? 1 : 0, h->ctx->n_past);
            return ok ? JNI_TRUE : JNI_FALSE;
        },
        JNI_FALSE,
        [](const char * msg) { LOG_E("nativeReset threw: %s", msg); });
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeCancelTranscribe(
    JNIEnv * /* env */, jobject /* thiz */, jlong handlePtr) {
    jni_guard::jni_catch_all_void(
        [&]() {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                return;
            }
            // Interrupt an in-flight nativeTranscribeWav decode/prefill on the next
            // token boundary without setting stop_requested or session_stop_event,
            // so TranscribeGuard can reset the context cleanly for warm reuse.
            h->transcribe_cancelled.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> slock(h->stop_signal_mtx);
            if (h->stop_ctx != nullptr) {
                h->stop_ctx->break_event.store(true, std::memory_order_release);
            }
        },
        [](const char * msg) { LOG_E("nativeCancelTranscribe threw: %s", msg); });
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeTranscribeWav(
    JNIEnv * env, jobject /* thiz */,
    jlong handlePtr, jstring wavPath, jstring systemPrompt, jint maxTokens) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            auto h = acquireHandle(handlePtr);
            if (!h) {
                LOG_E("nativeTranscribeWav: null or retired handle");
                return jni_utf8::new_jstring(env, "");
            }
            std::lock_guard<std::mutex> lock(h->mtx);
            std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
            if (h->stop_requested.load(std::memory_order_acquire) ||
                h->transcribe_cancelled.load(std::memory_order_acquire) ||
                h->ctx == nullptr || h->params == nullptr) {
                LOG_W("nativeTranscribeWav: missing, stopped, or cancelled omni_context");
                return jni_utf8::new_jstring(env, "");
            }

            const std::string wav_str = jni_guard::jstring_to_std_string(env, wavPath);
            const std::string prompt_str = jni_guard::jstring_to_std_string(env, systemPrompt);
            if (!isReadableRegularFile(wav_str)) {
                LOG_W("nativeTranscribeWav: unreadable wav=%s", wav_str.c_str());
                return jni_utf8::new_jstring(env, "");
            }

            struct TranscribeGuard {
                MiniCpmOHandle * h;
                bool             prev_duplex;
                bool             prev_async;
                int              prev_use_tts;
                bool             prev_retain_prefix;
                int32_t          prev_n_predict;
                bool             prev_deliver;
                std::string      prev_ref_audio;
                std::string      prev_audio_vc;
                std::string      prev_audio_as;
                std::string      prev_omni_vc;
                std::string      prev_omni_as;

                ~TranscribeGuard() {
                    if (h == nullptr || h->ctx == nullptr || h->params == nullptr) {
                        return;
                    }
                    h->ctx->duplex_mode              = prev_duplex;
                    h->ctx->async                    = prev_async;
                    h->ctx->use_tts                  = prev_use_tts;
                    h->ctx->retain_duplex_prefix     = prev_retain_prefix;
                    h->params->n_predict             = prev_n_predict;
                    h->ctx->ref_audio_path           = prev_ref_audio;
                    h->ctx->audio_voice_clone_prompt = prev_audio_vc;
                    h->ctx->audio_assistant_prompt   = prev_audio_as;
                    h->ctx->omni_voice_clone_prompt  = prev_omni_vc;
                    h->ctx->omni_assistant_prompt    = prev_omni_as;
                    if (h->ctx->ctx_audio != nullptr) {
                        audition_set_streaming_mel_floor(
                            h->ctx->ctx_audio, prev_duplex && h->ctx->duplex_slot_protocol);
                    }
                    resetSessionForReuse(h);
                    h->deliver_audio_cb.store(prev_deliver, std::memory_order_release);
                }
            } guard{
                h.get(),
                h->ctx->duplex_mode,
                h->ctx->async,
                h->ctx->use_tts,
                h->ctx->retain_duplex_prefix,
                h->params->n_predict,
                h->deliver_audio_cb.load(std::memory_order_acquire),
                h->ctx->ref_audio_path,
                h->ctx->audio_voice_clone_prompt,
                h->ctx->audio_assistant_prompt,
                h->ctx->omni_voice_clone_prompt,
                h->ctx->omni_assistant_prompt,
            };

            resetSessionForReuse(h.get());
            if (h->stop_requested.load(std::memory_order_acquire) ||
                h->transcribe_cancelled.load(std::memory_order_acquire)) {
                return jni_utf8::new_jstring(env, "");
            }

            h->ctx->duplex_mode          = false;
            h->ctx->async                = false;
            h->ctx->use_tts              = false;
            h->ctx->retain_duplex_prefix = false;
            h->ctx->spec_suspended       = true;
            h->params->n_predict         = std::max<int32_t>(16, std::min<int32_t>(static_cast<int32_t>(maxTokens), 160));
            h->deliver_audio_cb.store(false, std::memory_order_release);
            if (h->ctx->ctx_audio != nullptr) {
                audition_set_streaming_mel_floor(h->ctx->ctx_audio, false);
            }

            const std::string effective_prompt = prompt_str.empty()
                ? "Transcribe the audio verbatim in its original language. Output only the transcript."
                : prompt_str;
            const std::string prefix = "<|im_start|>system\n" + effective_prompt;
            const std::string suffix = "<|im_end|>\n<|im_start|>user\n";
            h->ctx->ref_audio_path.clear();
            h->ctx->audio_voice_clone_prompt = prefix;
            h->ctx->audio_assistant_prompt   = suffix;
            h->ctx->omni_voice_clone_prompt  = prefix;
            h->ctx->omni_assistant_prompt    = suffix;
            h->ctx->system_prompt_initialized = false;

            if (!stream_prefill(h->ctx, "", "", /*index=*/0)) {
                LOG_W("nativeTranscribeWav: system prompt prefill failed");
                return jni_utf8::new_jstring(env, "");
            }
            if (h->stop_requested.load(std::memory_order_acquire) ||
                h->transcribe_cancelled.load(std::memory_order_acquire) ||
                h->ctx->break_event.load()) {
                return jni_utf8::new_jstring(env, "");
            }
            const int n_past_after_sys = h->ctx->n_past;
            if (!stream_prefill(h->ctx, wav_str, "", /*index=*/1, /*max_slice_nums=*/-1, "")) {
                LOG_W("nativeTranscribeWav: audio prefill failed for %s", wav_str.c_str());
                return jni_utf8::new_jstring(env, "");
            }
            if (h->stop_requested.load(std::memory_order_acquire) ||
                h->transcribe_cancelled.load(std::memory_order_acquire) ||
                h->ctx->break_event.load()) {
                return jni_utf8::new_jstring(env, "");
            }
            if (h->ctx->n_past <= n_past_after_sys) {
                LOG_W("nativeTranscribeWav: audio encoding yielded no tokens for %s", wav_str.c_str());
                return jni_utf8::new_jstring(env, "");
            }

            const int round_idx = h->round_counter++;
            if (!stream_decode(h->ctx, h->work_dir, round_idx, /*generate_audio=*/false)) {
                LOG_W("nativeTranscribeWav: decode failed for %s", wav_str.c_str());
                return jni_utf8::new_jstring(env, "");
            }
            if (h->stop_requested.load(std::memory_order_acquire) ||
                h->transcribe_cancelled.load(std::memory_order_acquire) ||
                h->ctx->break_event.load()) {
                LOG_I("nativeTranscribeWav: interrupted wav=%s", wav_str.c_str());
                return jni_utf8::new_jstring(env, "");
            }

            std::string text;
            {
                std::lock_guard<std::mutex> tlock(h->ctx->text_mtx);
                while (!h->ctx->text_queue.empty()) {
                    std::string piece = std::move(h->ctx->text_queue.front());
                    h->ctx->text_queue.pop_front();
                    if (piece != "__END_OF_TURN__" && piece != "__IS_LISTEN__") {
                        text += piece;
                    }
                }
            }
            LOG_I("nativeTranscribeWav: wav=%s chars=%zu", wav_str.c_str(), text.size());
            return jni_utf8::new_jstring(env, text);
        },
        [&]() -> jstring { return jni_utf8::new_jstring(env, ""); },
        [](const char * msg) { LOG_E("nativeTranscribeWav threw: %s", msg); });
}

JNIEXPORT jstring JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeGetSessionPerfStats(
    JNIEnv * env, jobject /* thiz */, jlong handlePtr) {
    return jni_guard::jni_catch_all_with_fallback(
        [&]() -> jstring {
            std::string stats = "{}";
            if (auto h = acquireHandle(handlePtr)) {
                std::shared_lock<std::shared_mutex> ctx_rlock(h->ctx_rw_mtx);
                if (h->ctx != nullptr) {
                    stats = omni_get_session_perf_stats(h->ctx);
                }
            }
            return jni_utf8::new_jstring(env, stats);
        },
        [&]() -> jstring { return jni_utf8::new_jstring(env, "{}"); },
        [](const char * msg) { LOG_E("nativeGetSessionPerfStats threw: %s", msg); });
}

JNIEXPORT void JNICALL
Java_com_mobiinfer_demo_OmniEngine_nativeFree(
    JNIEnv * env, jobject /* thiz */, jlong handlePtr) {
    jni_guard::jni_catch_all_void(
        [&]() {
            auto h = g_handle_registry.retire(static_cast<int64_t>(handlePtr));
            if (!h) {
                return;
            }
            LOG_I("nativeFree: handle=%p", static_cast<void *>(h.get()));

            // Disable callbacks and wake any blocked duplex/decode workers under leaf locks
            // BEFORE taking exclusive ownership of h->mtx and h->ctx_rw_mtx.
            h->stop_requested.store(true, std::memory_order_release);
            h->deliver_audio_cb.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> plock(h->peek_mtx);
                h->peek_ctx = nullptr;
            }
            {
                std::lock_guard<std::mutex> slock(h->stop_signal_mtx);
                if (h->stop_ctx != nullptr) {
                    omni_request_stop(h->stop_ctx);
                }
            }

            struct omni_context * ctx = nullptr;
            {
                std::lock_guard<std::mutex> lock(h->mtx);
                std::unique_lock<std::shared_mutex> ctx_wlock(h->ctx_rw_mtx);
                {
                    std::lock_guard<std::mutex> plock(h->peek_mtx);
                    h->peek_ctx = nullptr;
                }
                {
                    std::lock_guard<std::mutex> slock(h->stop_signal_mtx);
                    h->stop_ctx = nullptr;
                }
                ctx = h->ctx;
                h->ctx = nullptr;
            }

            if (ctx != nullptr) {
                // omni_free cancels and joins all duplex, LLM, TTS and T2W workers.
                omni_clear_audio_output_cb(ctx);
                omni_free(ctx);
            }

            if (h->borrowed_from_llama_engine) {
                mobiinfer::release_shared_llm_from_omni();
                h->borrowed_from_llama_engine = false;
            }

            if (env != nullptr && h->engine_global_ref != nullptr) {
                env->DeleteGlobalRef(h->engine_global_ref);
                h->engine_global_ref = nullptr;
            }
            cleanupTempFiles(h->temp_files);
            h->env_guard.restore();
            // Handle memory is released automatically once all in-flight shared_ptr holders exit.
        },
        [](const char * msg) { LOG_E("nativeFree threw: %s", msg); });
}

} // extern "C"
