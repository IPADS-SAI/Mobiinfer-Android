#pragma once

// Internal direct-JNI (dense / mtmd) session state and operations extracted
// from llama_jni.cpp into cohesive lifecycle and chat/vision/restore TUs.
// Pure C++17 (zero <jni.h> dependency); all JNI marshaling and ABI exports
// remain in llama_jni.cpp.

#include "android_openmp.h"
#include "chat.h"
#include "common.h"
#include "jni_dense_helpers.h"
#include "jni_device_probe.h"
#include "jni_moe_plan.h"
#include "jni_qwen_text.h"
#include "llama-moe-portable/provider.hpp"
#include "llama.h"
#include "moe_config.h"
#include "moe_runtime.h"
#include "mtmd.h"
#include "sampling.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace mobiinfer {

struct DenseSessionCallbacks {
    void (*clear_last_error)()                                     = nullptr;
    void (*set_last_error)(const std::string & msg)                = nullptr;
    bool (*tight_htp_vmem)()                                       = nullptr;
    RuntimeBackend (*get_active_backend)()                         = nullptr;
    void (*set_active_backend)(RuntimeBackend, const std::string &) = nullptr;
    int (*htp_session_count)()                                     = nullptr;
    float (*get_sampling_temperature)()                            = nullptr;
    ScopedOpenmpBlocktime (*make_cpu_openmp_blocktime_guard)()     = nullptr;
};

struct BackendLoadPlan {
    llama_model_params model_params     = llama_model_default_params();
    ggml_backend_dev_t devices[3]       = { nullptr, nullptr, nullptr };
    float              tensor_split[2]  = { 1.0f, 1.0f };
    RuntimeBackend     active_backend   = RuntimeBackend::CPU;
    bool               large_file_mmap  = false;
    StandardMoePlan    standard_moe{};
    llama_model_tensor_buft_override host_weights[3]{};
};

struct DenseTokenStep {
    bool        done = true;
    std::string text;
};

using DensePrefillProgressFn = std::function<void(int32_t processed, int32_t total, int32_t cache, int64_t time_ms)>;

class DenseSession {
public:
    // Inference parameters aligned with the iOS demo defaults.
    static constexpr int kNumThreads             = 4;
    static constexpr int kDefaultContextSize     = 4096;
    static constexpr int kV46ContextSize         = 8192;
    static constexpr int kOverflowHeadroom       = 4;
    static constexpr int kDefaultBatchSize       = 2048;
    static constexpr int kTightVmemBatchSize     = 256;
    static constexpr int kTightVmemContextSize   = 2048;
    static constexpr int kTightVmemImageMaxTokens = 1024;

    explicit DenseSession(DenseSessionCallbacks callbacks);

    // Non-copyable process-wide session state.
    DenseSession(const DenseSession &) = delete;
    DenseSession & operator=(const DenseSession &) = delete;

    // Lifecycle & model loading (jni_dense_lifecycle.cpp).
    bool has_loaded_state() const;
    bool has_model() const { return model_ != nullptr; }
    bool has_context() const { return context_ != nullptr; }
    int  effective_context_size() const;
    bool was_context_truncated() const { return context_truncated_; }

    int  minicpmv_version() const { return minicpmv_version_; }
    void set_minicpmv_version(int version);

    int  image_min_tokens() const { return image_min_tokens_; }
    int  image_max_tokens() const { return image_max_tokens_; }
    void                 set_image_max_slice_nums(int n);
    std::pair<int, int>  set_image_token_limits(int min_tokens, int max_tokens);

    bool enable_thinking() const { return enable_thinking_; }
    void set_enable_thinking(bool enable);

    int  requested_context_size() const { return requested_context_size_; }
    void set_requested_context_size(int n_ctx) { requested_context_size_ = n_ctx; }

    int  batch_size() const { return batch_size_; }
    void set_batch_size(int batch_size) { batch_size_ = batch_size; }

    void set_is_moe(bool is_moe) { is_moe_ = is_moe; }
    bool is_moe() const { return is_moe_; }

    // Configure llama_model_params for Hexagon / Vulkan / CPU backend selection.
    // Returns 0 on success or non-zero JNI load error code (e.g. 3 if HTP0 missing).
    int build_backend_load_plan(
            const std::string & model_path,
            bool direct_load,
            int64_t file_size,
            bool is_moe,
            RuntimeBackend active_backend,
            BackendLoadPlan & plan);

    // Load a direct-JNI dense GGUF model using `plan` (with Vulkan -> CPU fallback).
    int load_direct_model(const std::string & model_path, BackendLoadPlan & plan);

    // Load dense vision projector (mmproj) with GPU -> CPU fallback.
    int load_mmproj(const std::string & mmproj_path, int image_max_slice_nums);

    // Prepare dense context, batch, chat templates, and sampler (with Vulkan -> CPU fallback).
    int prepare();

    // Reset dense conversation state & recreate context/sampler.
    // Returns false and populates `out_error` when an IllegalStateException should be thrown.
    bool full_reset(std::string & out_error);

    void cancel_generation();
    void unload();

    // Apply residual projection adapter directly to loaded dense model.
    bool apply_residual_projection(const std::string & path, float scale);

    // Performance, diagnostics & pressure trim.
    void        reset_performance_stats();
    void        read_performance_stats(double out_values[5]) const;
    std::string read_last_request_diagnostics(bool snap_enabled, uint32_t snap_min_tokens) const;
    size_t      pressure_trim(int64_t requested_at_ms);
    size_t      pressure_trim(int64_t requested_at_ms, portable_moe::TrimLevel level);
    portable_moe::TrimStats last_expert_trim_stats() const noexcept { return last_expert_trim_stats_; }

    // Tool schemas & chat template introspection.
    void        set_tool_schemas(const std::string & schemas_json);
    const char * chat_template() const;
    void        record_image_tool_turn(const std::string & prompt, const std::string & file_name);
    void        begin_tool_history(const std::vector<RestoreTurn> & turns);

    // Chat, vision prefill, prompt execution, decode, and restore (jni_dense_chat.cpp).
    int            apply_system_prompt(const std::string & prompt, bool keep_state);
    int            prefill_image_encoded(const uint8_t * data, size_t size);
    int            prefill_image_rgb(const uint8_t * data, int width, int height);
    int            process_user_prompt(
            const std::string & prompt,
            int n_predict,
            const DensePrefillProgressFn & on_progress,
            std::string & out_illegal_state_err);
    DenseTokenStep generate_next_token();
    int            restore_history(const std::vector<RestoreTurn> & turns);

private:
    llama_context  * init_context(llama_model * model, int n_ctx = kDefaultContextSize);
    common_sampler * new_sampler(float temp);
    void             configure_cpu_params(llama_model_params & p, bool pure_mmap);

    void         reset_dense_diagnostics();
    void         reset_long_term_states(bool clear_kv_cache = true);
    void         reset_short_term_states();
    const char * assistant_turn_prefix() const;
    bool         use_qwen_text_template() const;
    bool         shift_context(int required);
    std::string  chat_add_and_format(
            const std::string & role,
            const std::string & content,
            bool exclude_from_template = false);
    void         record_assistant_reply();
    const std::string & close_vision_reply();
    int          decode_tokens_in_batches(
            const llama_tokens & tokens,
            llama_pos start_pos,
            bool compute_last_logit = false,
            const std::function<void(int32_t, int32_t, int64_t)> & on_progress = {});
    int          prefill_image_bitmap(mtmd_bitmap * bitmap, const char * caller);
    int          generic_restore_prefill_image(const std::vector<uint8_t> & image);
    int          generic_restore_eval_text(const std::string & formatted);
    int          generic_restore(const std::vector<RestoreTurn> & turns);

    DenseSessionCallbacks callbacks_;

    std::unique_ptr<portable_moe::Provider> experts_;
    portable_moe::TrimStats    last_expert_trim_stats_{};
    bool                       hybrid_moe_           = false;
    llama_model              * model_                = nullptr;
    llama_context            * context_              = nullptr;
    mtmd_context             * ctx_vision_           = nullptr;
    // The marker ctx_vision_ was created with; image prompts must insert the same one.
    const char               * media_marker_         = mtmd_default_marker();
    common_sampler           * sampler_              = nullptr;
    llama_batch                batch_                = {};
    common_chat_templates_ptr  chat_templates_;

    bool                       is_moe_               = false;
    int                        batch_size_           = kDefaultBatchSize;
    int                        n_ctx_                = kDefaultContextSize;
    int                        requested_context_size_ = kDefaultContextSize;
    int                        minicpmv_version_     = 0;
    int                        image_max_slice_nums_ = 9;
    int                        image_min_tokens_     = -1;
    int                        image_max_tokens_     = -1;
    bool                       enable_thinking_      = false;
    float                      sampler_applied_temp_ = -1.0f;
    RuntimeSamplingOverride    dense_sampling_override_{};

    ggml_backend_dev_t         cpu_only_devices_[1]  = { nullptr };
    std::string                loaded_model_path_;
    std::string                loaded_mmproj_path_;

    std::string                tool_schemas_pending_json_;
    std::string                tool_schemas_json_;
    std::vector<common_chat_msg> tool_history_;
    std::string                system_prompt_text_;

    std::vector<common_chat_msg> chat_msgs_;
    QwenTextTail              qwen_text_tail_ = QwenTextTail::fresh;
    llama_pos                  system_prompt_position_    = 0;
    llama_pos                  current_position_          = 0;
    llama_pos                  generation_start_position_ = 0;
    llama_pos                  stop_generation_position_  = 0;
    bool                       context_truncated_         = false;
    bool                       image_prefilled_           = false;
    bool                       vision_mode_               = false;
    std::string                cached_token_chars_;
    std::ostringstream         assistant_ss_;
    // Hand-built vision ChatML: a reply left open in KV (token limit or
    // cancellation), and the text the next turn must decode first to end it.
    bool                       vision_reply_open_         = false;
    std::string                vision_turn_close_;

    DenseTurnDiagnostics       dense_diag_{};
};

} // namespace mobiinfer
