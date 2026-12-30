#pragma once

#include "omni.h"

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
};

// Internal speech worker entry points shared by the model-free lifecycle test.
void omni_start_speech_workers(omni_context * ctx);
bool omni_wait_for_speech_marker(omni_context * ctx, bool reset_speech, int max_wait_ms);
