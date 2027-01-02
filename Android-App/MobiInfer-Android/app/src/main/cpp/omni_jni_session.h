#pragma once

#include "android_env_guard.h"
#include "android_openmp.h"
#include "voxcpm2_runtime.h"
#include "voxcpm2_wav.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace mobiinfer {

struct OmniOpenmpHooks {
    using SetFn      = ScopedOpenmpBlocktime::SetFn;
    using GetFn      = ScopedOpenmpBlocktime::GetFn;
    using PropReadFn = std::function<std::string()>;

    SetFn                 set_blocktime = nullptr;
    GetFn                 get_blocktime = nullptr;
    PropReadFn            read_kmp_blocktime_prop;
    EnvLookupFn           env_get;
    std::function<void()> ensure_process_kmp_init;
};

struct OmniGenerateRequest {
    std::string text;
    float       cfg_value           = 2.0f;
    int         inference_timesteps = 10;
    int         max_steps           = 200;
    std::string ref_wav_path;
    std::string output_path;
};

struct OmniGenerateOutcome {
    bool        ok          = false;
    bool        cancelled   = false;
    size_t      num_samples = 0;
    int         sample_rate = 0;
    std::string error;
};

// Thread-safe lifecycle, streaming cancellation, OpenMP spin-policy scoping, and
// validated WAV I/O controller for the Android VoxCPM2 TTS JNI bridge.
//
// Locking invariants (strict hierarchy: exec_mu_ -> state_mu_):
//   - `state_mu_` is short-lived and NEVER held across runtime init/generate/free
//     or while acquiring `exec_mu_`. It protects `active_token_`, `epoch_`,
//     `next_call_id_`, and `cancel_watermark_`.
//   - `exec_mu_` is the sole owner of `runtime_` (single unique owner, released
//     exactly once). All calls into `RuntimeT`, OpenMP blocktime scoping, and
//     runtime teardown execute serialized under `exec_mu_`.
//   - `request_cancel()` only touches `state_mu_` and an atomic flag on the
//     active token, so cancellation never blocks behind an in-flight synthesis.
template <typename RuntimeT>
class OmniSessionController {
public:
    using RuntimeFactory = std::function<std::unique_ptr<RuntimeT>()>;

    explicit OmniSessionController(
        RuntimeFactory factory = []() { return std::make_unique<RuntimeT>(); },
        OmniOpenmpHooks openmp_hooks = {},
        size_t max_wav_bytes = voxcpm2::kMaxWavBytes)
        : factory_(std::move(factory))
        , openmp_hooks_(std::move(openmp_hooks))
        , max_wav_bytes_(max_wav_bytes) {}

    ~OmniSessionController() noexcept {
        free_runtime();
    }

    OmniSessionController(const OmniSessionController &) = delete;
    OmniSessionController & operator=(const OmniSessionController &) = delete;

    // Signal cancellation to any in-flight or queued generation without blocking
    // on `exec_mu_`. Future generate() calls entered after request_cancel() are
    // not poisoned by the earlier cancel.
    void request_cancel() noexcept {
        std::lock_guard<std::mutex> state_lk(state_mu_);
        cancel_watermark_ = next_call_id_;
        if (active_token_) {
            active_token_->cancel_requested.store(true, std::memory_order_release);
        }
    }

    bool has_runtime() const noexcept {
        std::lock_guard<std::mutex> state_lk(state_mu_);
        return active_token_ != nullptr && !active_token_->retired.load(std::memory_order_acquire);
    }

    uint64_t current_epoch() const noexcept {
        std::lock_guard<std::mutex> state_lk(state_mu_);
        return epoch_;
    }

    bool init(const std::string & base_lm_path,
              const std::string & acoustic_path,
              std::string * err_out = nullptr) {
        auto fail = [&](const std::string & msg) -> bool {
            if (err_out) {
                *err_out = msg;
            }
            return false;
        };

        if (base_lm_path.empty() || acoustic_path.empty()) {
            return fail("base_lm_path and acoustic_path must be non-empty");
        }
        if (!factory_) {
            return fail("runtime factory is not configured");
        }

        uint64_t my_epoch = 0;
        {
            std::lock_guard<std::mutex> state_lk(state_mu_);
            my_epoch = ++epoch_;
            cancel_watermark_ = next_call_id_;
            if (active_token_) {
                active_token_->retired.store(true, std::memory_order_release);
                active_token_->cancel_requested.store(true, std::memory_order_release);
            }
        }

        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        {
            std::lock_guard<std::mutex> state_lk(state_mu_);
            if (epoch_ != my_epoch) {
                return fail("init superseded by newer init or free request");
            }
            active_token_.reset();
        }

        // Release prior runtime memory before loading new model weights so
        // reloads do not double peak mobile RAM usage.
        destroy_runtime_locked();

        if (openmp_hooks_.ensure_process_kmp_init) {
            try {
                openmp_hooks_.ensure_process_kmp_init();
            } catch (const std::exception & e) {
                return fail(std::string("OpenMP init threw: ") + (e.what() ? e.what() : "std::exception"));
            } catch (...) {
                return fail("OpenMP init threw unknown exception");
            }
        }

        std::unique_ptr<RuntimeT> candidate;
        bool init_ok = false;
        std::string runtime_err;
        try {
            candidate = factory_();
            if (!candidate) {
                return fail("runtime factory returned null");
            }
            init_ok = candidate->init(base_lm_path, acoustic_path, /*n_gpu_layers=*/-1, /*use_gpu_backend=*/false);
            if (!init_ok) {
                runtime_err = candidate->last_error();
            }
        } catch (const std::exception & e) {
            runtime_err = e.what() ? e.what() : "std::exception";
            init_ok = false;
        } catch (...) {
            runtime_err = "unknown C++ exception during runtime init";
            init_ok = false;
        }

        if (!init_ok) {
            safe_free_instance(candidate);
            return fail(runtime_err.empty() ? "VoxCPM2Runtime::init failed" : runtime_err);
        }

        bool published = false;
        auto new_token = std::make_shared<CancelToken>(my_epoch);
        {
            std::lock_guard<std::mutex> state_lk(state_mu_);
            if (epoch_ == my_epoch) {
                runtime_ = std::move(candidate);
                active_token_ = std::move(new_token);
                published = true;
            }
        }
        if (!published) {
            // Superseded by free_runtime() or a newer init() while loading:
            // never publish a stale/zombie runtime; free outside state_mu_.
            safe_free_instance(candidate);
            return fail("init cancelled by concurrent free or re-init");
        }

        if (err_out) {
            err_out->clear();
        }
        return true;
    }

    OmniGenerateOutcome generate(const OmniGenerateRequest & req,
                                 const std::atomic<bool> * cancel_requested = nullptr) {
        OmniGenerateOutcome out;
        auto fail = [&](const std::string & msg, bool cancelled = false) -> OmniGenerateOutcome {
            out.ok          = false;
            out.cancelled   = cancelled;
            out.num_samples = 0;
            out.sample_rate = 0;
            out.error       = msg;
            return out;
        };

        auto cancelled_by_caller = [cancel_requested]() noexcept {
            return cancel_requested && cancel_requested->load(std::memory_order_acquire);
        };
        if (cancelled_by_caller()) {
            return fail("synthesis cancelled before start", /*cancelled=*/true);
        }

        // Pre-validate request parameters before acquiring any runtime lock or
        // touching OpenMP spin policy.
        if (req.text.empty()) {
            return fail("input text is empty");
        }
        if (req.output_path.empty()) {
            return fail("output WAV path is empty");
        }
        if (!std::isfinite(req.cfg_value) || req.cfg_value < 0.0f) {
            return fail("cfg_value must be finite and non-negative");
        }

        VoxCPM2GenerateParams params;
        params.cfg_value           = req.cfg_value;
        params.inference_timesteps = req.inference_timesteps;
        params.max_steps           = req.max_steps;

        std::string params_err;
        if (!voxcpm2_validate_generate_params(params, &params_err)) {
            return fail(params_err.empty() ? "invalid generation parameters" : params_err);
        }

        // Parse and validate optional reference WAV before contending on exec_mu_.
        std::vector<float> ref_pcm;
        int ref_sample_rate = 0;
        const bool is_clone = !req.ref_wav_path.empty();
        if (is_clone) {
            auto parsed = voxcpm2::parse_wav_pcm16_file_f32(req.ref_wav_path, max_wav_bytes_);
            if (!parsed.ok()) {
                return fail(parsed.error.empty() ? "failed to parse reference WAV" : parsed.error);
            }
            if (!voxcpm2_reference_audio_duration_within_limit(parsed.pcm.size(), parsed.sample_rate)) {
                return fail("reference WAV duration exceeds maximum supported limit");
            }
            ref_pcm         = std::move(parsed.pcm);
            ref_sample_rate = parsed.sample_rate;
            params.reference_sample_rate = ref_sample_rate;
        }

        // Snapshot active token and allocate a monotonic call ID under state_mu_.
        std::shared_ptr<CancelToken> token;
        uint64_t my_call_id = 0;
        {
            std::lock_guard<std::mutex> state_lk(state_mu_);
            if (!active_token_ || active_token_->retired.load(std::memory_order_acquire)) {
                return fail("runtime not initialized");
            }
            token      = active_token_;
            my_call_id = ++next_call_id_;
        }

        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        {
            std::lock_guard<std::mutex> state_lk(state_mu_);
            if (active_token_ != token || token->retired.load(std::memory_order_acquire) || !runtime_) {
                return fail("runtime retired before synthesis started", /*cancelled=*/true);
            }
            if (my_call_id <= cancel_watermark_ || cancelled_by_caller()) {
                return fail("synthesis cancelled before start", /*cancelled=*/true);
            }
            // Safe to reset per-generation cancel flag: we hold both exec_mu_
            // and state_mu_, no other generation is active, and my_call_id > cancel_watermark_.
            token->cancel_requested.store(false, std::memory_order_release);
        }

        if (is_clone) {
            size_t resampled_samples = 0;
            if (!voxcpm2_resampled_sample_count(
                    ref_pcm.size(), ref_sample_rate, runtime_->reference_sample_rate(), resampled_samples)) {
                return fail("reference WAV exceeds maximum resampled sample count");
            }
        }

        const size_t max_output_samples =
            max_wav_bytes_ >= 44u ? ((max_wav_bytes_ - 44u) / sizeof(int16_t)) : 0u;
        if (max_output_samples == 0u) {
            return fail("configured WAV byte cap is too small");
        }

        auto is_cancelled = [&token, &cancelled_by_caller]() noexcept -> bool {
            return cancelled_by_caller() || token->cancel_requested.load(std::memory_order_acquire) ||
                   token->retired.load(std::memory_order_acquire);
        };

        std::vector<float> waveform;
        bool was_cancelled        = false;
        bool has_non_finite       = false;
        bool exceeded_max_samples = false;
        bool gen_ok               = false;
        std::string gen_err;

        // Scope OpenMP spin-wait strictly around VoxCPM2 CPU compute (never around
        // validation or disk I/O), serialized under exec_mu_.
        {
            const std::string kmp_prop =
                openmp_hooks_.read_kmp_blocktime_prop ? openmp_hooks_.read_kmp_blocktime_prop() : std::string();
            const auto kmp_pol = android_resolve_kmp_blocktime_init_policy(kmp_prop);
            const char * wait_policy =
                openmp_hooks_.env_get ? openmp_hooks_.env_get("OMP_WAIT_POLICY")
                                      : android_env_get("OMP_WAIT_POLICY");
            const ScopedOpenmpBlocktime omp_bt_guard(
                android_openmp_can_spin(kmp_pol.explicit_override, wait_policy),
                kAndroidTtsActiveKmpBlocktimeMs,
                kmp_pol.blocktime_ms,
                openmp_hooks_.set_blocktime,
                openmp_hooks_.get_blocktime);

            auto on_chunk = [&](const std::vector<float> & chunk, bool /*is_final*/) -> bool {
                if (is_cancelled()) {
                    was_cancelled = true;
                    return false;
                }
                for (float sample : chunk) {
                    if (!std::isfinite(sample)) {
                        has_non_finite = true;
                        return false;
                    }
                }
                if (chunk.size() > max_output_samples - waveform.size()) {
                    exceeded_max_samples = true;
                    return false;
                }
                waveform.insert(waveform.end(), chunk.begin(), chunk.end());
                if (is_cancelled()) {
                    was_cancelled = true;
                    return false;
                }
                return true;
            };

            try {
                if (is_clone) {
                    gen_ok = runtime_->generate_with_clone_streaming(req.text, ref_pcm, on_chunk, params);
                } else {
                    gen_ok = runtime_->generate_streaming(req.text, on_chunk, params);
                }
                if (!gen_ok) {
                    gen_err = runtime_->last_error();
                }
            } catch (const std::exception & e) {
                gen_ok  = false;
                gen_err = e.what() ? e.what() : "std::exception";
            } catch (...) {
                gen_ok  = false;
                gen_err = "unknown C++ exception during synthesis";
            }
        } // ScopedOpenmpBlocktime restores idle blocktime here before any file I/O.

        auto safe_reset_state = [&]() noexcept {
            try {
                if (runtime_) {
                    runtime_->reset_state();
                }
            } catch (...) {
            }
        };

        if (has_non_finite) {
            safe_reset_state();
            return fail("generation produced non-finite audio sample");
        }
        if (exceeded_max_samples) {
            safe_reset_state();
            return fail("generation exceeded maximum output WAV size");
        }
        if (was_cancelled || is_cancelled()) {
            safe_reset_state();
            return fail("generation cancelled", /*cancelled=*/true);
        }
        if (!gen_ok || waveform.empty()) {
            safe_reset_state();
            return fail(gen_err.empty() ? "generation produced empty waveform" : gen_err);
        }

        const int sr = runtime_->sample_rate();
        std::string wav_err;
        if (!voxcpm2::write_wav_pcm16_file(req.output_path, waveform, sr, &wav_err, max_wav_bytes_)) {
            return fail(wav_err.empty() ? "failed to write output WAV" : wav_err);
        }

        out.ok          = true;
        out.cancelled   = false;
        out.num_samples = waveform.size();
        out.sample_rate = sr;
        out.error.clear();
        return out;
    }

    void free_runtime() noexcept {
        uint64_t free_epoch = 0;
        {
            std::lock_guard<std::mutex> state_lk(state_mu_);
            free_epoch        = ++epoch_;
            cancel_watermark_ = next_call_id_;
            if (active_token_) {
                active_token_->retired.store(true, std::memory_order_release);
                active_token_->cancel_requested.store(true, std::memory_order_release);
            }
        }

        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        {
            std::lock_guard<std::mutex> state_lk(state_mu_);
            // If a newer init() already ran and published a newer epoch while
            // we waited on exec_mu_, do not clobber the newer runtime.
            if (active_token_ && active_token_->epoch > free_epoch) {
                return;
            }
            active_token_.reset();
        }
        destroy_runtime_locked();
    }

private:
    struct CancelToken {
        std::atomic<bool> cancel_requested{false};
        std::atomic<bool> retired{false};
        uint64_t          epoch = 0;

        explicit CancelToken(uint64_t ep) noexcept : epoch(ep) {}
    };

    static void safe_free_instance(std::unique_ptr<RuntimeT> & rt) noexcept {
        if (!rt) {
            return;
        }
        std::unique_ptr<RuntimeT> doomed = std::move(rt);
        try {
            doomed->free();
        } catch (...) {
        }
        try {
            doomed.reset();
        } catch (...) {
        }
    }

    void destroy_runtime_locked() noexcept {
        safe_free_instance(runtime_);
    }

    RuntimeFactory               factory_;
    OmniOpenmpHooks              openmp_hooks_;
    size_t                       max_wav_bytes_ = voxcpm2::kMaxWavBytes;

    mutable std::mutex           state_mu_;
    std::shared_ptr<CancelToken> active_token_;
    uint64_t                     epoch_            = 0;
    uint64_t                     next_call_id_     = 0;
    uint64_t                     cancel_watermark_ = 0;

    mutable std::mutex           exec_mu_;
    std::unique_ptr<RuntimeT>    runtime_;
};

} // namespace mobiinfer
