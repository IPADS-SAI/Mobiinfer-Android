#pragma once

#include "omni.h"

#include <optional>

struct LLMOut {
    OmniSpeechTiming timing;
    uint64_t perf_turn_id = 0;
    uint64_t audio_generation = 0;
    std::shared_ptr<OmniSpeechAck> speech_ack;
    bool reset_speech = false;
    std::string text;
    int n_past = 0;
    bool llm_finish = false;
    std::string debug_dir;
    // 添加token IDs和hidden states用于TTS条件生成
    std::vector<llama_token> token_ids;  // LLM生成的token IDs
    std::vector<float> hidden_states;   // LLM的hidden states (n_tokens * n_embd)
    int n_embd = 0;  // hidden states的维度

    // 🔧 [修复双工缺字问题] 该 chunk 是否是 turn 的最后一个 chunk
    // 此状态随数据一起传递，避免全局状态 current_turn_ended 的时序问题
    // 只有当 LLM 检测到 TURN_EOS/TTS_EOS/EOS 时才设置为 true
    bool is_end_of_turn = false;
};

#if defined(__linux__)
#include <sched.h>
#endif

struct TTSThreadInfo {
    const int MAX_QUEUE_SIZE;
    std::queue<LLMOut*> queue;
    // A synchronous marker waiter can outlive a worker join during reuse.
    std::shared_ptr<OmniStageQueue<LLMOut>> stage;
    std::mutex mtx;
    std::condition_variable cv;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
    int n_past = 0;

    TTSThreadInfo(int maxQueueSize) : MAX_QUEUE_SIZE(maxQueueSize) {}

    ~TTSThreadInfo() {
        while (!queue.empty()) {
            delete queue.front();
            queue.pop();
        }
    }
};

struct OmniDuplexVisionStats {
    uint64_t submitted = 0;
    uint64_t encoded = 0;
    uint64_t attached = 0;
    uint64_t overwritten_stale = 0;
    uint64_t expired_before_encode = 0;
    uint64_t superseded_after_encode = 0;
    uint64_t expired_ready = 0;
    uint64_t cancelled_generation = 0;
    uint64_t encode_errors = 0;
    uint64_t monotonic_clamps = 0;
};

// Internal speech worker, duplex vision policy & affinity entry points shared by lifecycle tests.
void omni_start_speech_workers(omni_context * ctx);
// Android uses callback-only audio delivery. Pass the platform policy explicitly
// so host tests can run the same production T2W worker without Android libraries.
#ifdef __ANDROID__
constexpr bool omni_t2w_default_callback_only = true;
#else
constexpr bool omni_t2w_default_callback_only = false;
#endif
void t2w_thread_func_cpp(omni_context * ctx, common_params * params,
                         bool callback_audio_only = omni_t2w_default_callback_only);
bool omni_wait_for_speech_marker(omni_context * ctx, bool reset_speech, int max_wait_ms,
                                 std::optional<uint64_t> expected_generation = std::nullopt);
bool omni_reset_speech_for_rollover(omni_context * ctx, std::unique_lock<std::mutex> * llama_lock = nullptr,
                                    int max_wait_ms = 10000,
                                    std::optional<uint64_t> expected_generation = std::nullopt);
bool omni_apply_cpumask_to_current_thread(const bool * cpumask, bool mask_valid);
int  omni_resolve_duplex_vision_budget_ms(int configured_budget_ms, const char * env_override);
bool omni_duplex_get_vision_stats(const omni_context * ctx, OmniDuplexVisionStats * out);
void omni_duplex_set_encoder_hooks(omni_context * ctx,
                                   omni_duplex_vision_encode_hook_t vision_hook,
                                   omni_duplex_audio_encode_hook_t audio_hook);

// Return true only when the requested cpumask has enough cores to host the
// active CPU speech stages without oversubscribing narrow non-prime clusters
// (e.g., 4 TTS + 4 vocoder OpenMP threads contending on 6 non-prime cores).
inline bool omni_should_apply_cpumask_to_speech(
        const bool * cpumask, bool mask_valid,
        bool duplex_mode, bool cpu_tts, bool cpu_vocoder,
        int tts_threads, int vocoder_threads) {
    if (!mask_valid || cpumask == nullptr) {
        return false;
    }
    int enabled_cpus = 0;
    for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
        if (cpumask[i]) {
            ++enabled_cpus;
        }
    }
    if (enabled_cpus <= 0) {
        return false;
    }
    const int safe_tts = std::max(0, tts_threads);
    const int safe_voc = std::max(0, vocoder_threads);
    if (duplex_mode && cpu_tts && cpu_vocoder) {
        return enabled_cpus >= std::max(1, safe_tts) + std::max(1, safe_voc);
    }
    const int required = cpu_tts ? safe_tts : (cpu_vocoder ? safe_voc : 1);
    return enabled_cpus >= std::max(1, required);
}

class OmniScopedCpuAffinity {
public:
    OmniScopedCpuAffinity(const bool * cpumask, bool mask_valid) {
#if defined(__linux__)
        if (mask_valid && cpumask != nullptr && sched_getaffinity(0, sizeof(saved_), &saved_) == 0) {
            restore_ = omni_apply_cpumask_to_current_thread(cpumask, mask_valid);
        }
#else
        (void) cpumask;
        (void) mask_valid;
#endif
    }

    ~OmniScopedCpuAffinity() {
#if defined(__linux__)
        if (restore_) {
            (void) sched_setaffinity(0, sizeof(saved_), &saved_);
        }
#endif
    }

    bool active() const { return restore_; }

    OmniScopedCpuAffinity(const OmniScopedCpuAffinity &) = delete;
    OmniScopedCpuAffinity & operator=(const OmniScopedCpuAffinity &) = delete;

private:
#if defined(__linux__)
    cpu_set_t saved_{};
#endif
    bool restore_ = false;
};
