#pragma once

#include "ggml.h"
#include "llama.h"
#include "tts-condition-graph.h"

#include <cstdint>
#include <thread>
#include <memory>
#include <optional>
#include <vector>
#include <string>
#include <string_view>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <array>
#include <functional>

#include "omni_async_pipeline.h"
#include "omni_htp_arbiter.h"
#include <atomic>
#include <map>
#include <random>

// Windows compatibility: pid_t is not defined on MSVC
#ifdef _WIN32
    typedef int pid_t;
#endif

struct vision_ctx;
struct vision_image_u8;
struct audition_ctx;
struct audition_audio_f32;
struct audition_audio_u8;
struct audition_prefix_state;
struct common_speculative;

// Forward declaration for C++ Token2Wav
namespace omni {
namespace flow {
class Token2WavSession;
}
}

// 🔧 [Duplex Pipeline] 仅在 duplex_mode=true 时分配；
// 定义在 omni.cpp 的 "===== DUPLEX PIPELINE (Stage 1) =====" 区域，
// omni_context 只持有指针，simplex 路径不受影响。
struct DuplexPipeline;

// 定义在 omni.cpp 的 "===== DUPLEX SESSION (high-level) =====" 区域。
// 封装了 prefill_worker / decode_worker 两条调度线程，
// 让外部只需要 push_frame / wait_next_frame，无需知道 stream_prefill/stream_decode
// 的"index 语义"和并发约束。
struct DuplexSession;

// Per-frame pipeline timing breakdown (populated by encoder/llm threads, consumed by decode worker)
struct DuplexFrameTiming {
    double ms_encode_vpm = 0;   // VPM (vision) encoding time
    double ms_encode_apm = 0;   // APM (audio) encoding time
    double ms_encode_wall = 0;  // wall clock encoding time (max of VPM+APM in parallel)
    double ms_prefill_llm = 0;  // LLM prefill time (embedding injection into KV cache)
};

// Canvas M-RoPE position state (MiniCPM-o 5.5 / Qwen3.5-MoE)
// pos tracks the M-RoPE spatial/temporal coordinate cursor; text_pos tracks monotonic token index.
struct OmniCanvasPosState {
    int32_t pos = 0;
    int32_t text_pos = 0;
};

// Vision grid geometry metadata for an encoded image (overview + optional slices)
struct OmniVisionGridInfo {
    int llm_th = 0;       // overview grid height (in LLM tokens)
    int llm_tw = 0;       // overview grid width  (in LLM tokens)
    int slice_rows = 0;   // number of slice rows (0 if no slices)
    int slice_cols = 0;   // number of slice cols (0 if no slices)
    int slice_gh = 0;     // per-slice grid height (in LLM tokens)
    int slice_gw = 0;     // per-slice grid width  (in LLM tokens)
};

// Spec describing an image group for Canvas M-RoPE 4D position layout
struct OmniCanvasImageGroupSpec {
    int llm_th = 0;
    int llm_tw = 0;
    int slice_rows = 0;
    int slice_cols = 0;
    int slice_gh = 0;
    int slice_gw = 0;
    bool has_image_tags = true;        // <image> before thumbnail, </image> after thumbnail
    bool has_slice_tags = true;        // <slice> ... </slice> around each slice
    bool has_trailing_newline = false; // trailing \n after slices when sliced
};

//
// omni ctx
//
struct omni_embed {
    float * embed;
    int n_pos;
};
struct omni_embeds{
    // 🔧 [高清模式] vision_embed 改为二维 vector
    // vision_embed[0] = overview embed (variable tokens * hidden_size)
    // vision_embed[1..n] = slice embeds (variable tokens * hidden_size)
    std::vector<std::vector<float>> vision_embed;
    OmniVisionGridInfo vision_grid;
    std::vector<float> audio_embed;
    // 用户文本片段（与 audio/image 同为一种 modality 的载体）。
    // 非空时，LLM 线程会用 eval_string 将其作为 user-turn 的一部分投入 KV cache，
    // 不会自动包裹任何 role/special token。
    std::string user_text;
    int index = 0;
    int end_flag = false;
};

// Simplex prefill runs on a single worker. A drained queue can still have
// an entire batch writing KV. Publish completion under the same lock as
// work submission so the very first decode also waits for those writes.
struct LLMThreadInfo {
    using Batch = std::vector<std::unique_ptr<omni_embeds>>;

    explicit LLMThreadInfo(size_t capacity) : capacity(capacity) {}

    // Only restart after the previous worker has joined.
    void start_worker() {
        std::lock_guard<std::mutex> lock(mtx);
        stopped = false;
    }

    void stop_worker() {
        Batch discarded;
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopped = true;
            discarded.swap(queue);
        }
        cv.notify_all();
    }

    bool submit(std::unique_ptr<omni_embeds> input) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] { return stopped || queue.size() < capacity; });
        if (stopped) {
            return false;
        }
        queue.push_back(std::move(input));
        lock.unlock();
        cv.notify_all();
        return true;
    }

    bool take_batch(Batch & batch) {
        batch.clear();
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] { return stopped || !queue.empty(); });
        if (stopped) {
            return false;
        }
        in_flight = true;
        batch.swap(queue);
        lock.unlock();
        cv.notify_all();
        return true;
    }

    void finish_batch() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            in_flight = false;
        }
        cv.notify_all();
    }

    bool wait_for_prefill() {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] { return stopped || (!in_flight && queue.empty()); });
        return !stopped;
    }

    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;

private:
    const size_t capacity;
    Batch queue;
    std::mutex mtx;
    std::condition_variable cv;
    bool stopped = true;
    bool in_flight = false;
};

struct OmniSpeechAck;

struct OmniSpeechTiming {
    std::chrono::high_resolution_clock::time_point decode_start{};
    int wav_turn_base = 0;
};

struct T2WOut {
    OmniSpeechTiming timing;
    uint64_t perf_turn_id = 0;
    uint64_t audio_generation = 0;
    std::shared_ptr<OmniSpeechAck> speech_ack;
    bool reset_speech = false;
    std::vector<llama_token> audio_tokens;  // Audio token IDs (25 tokens per chunk)
    bool is_final = false;  // Whether this is the final chunk (turn end)
    bool is_chunk_end = false;  // Whether this is the end of a TTS chunk (flush buffer, but not final)
    int round_idx = -1;  // 🔧 [修复目录同步] 轮次索引，由 TTS 线程设置，T2W 线程使用此值确定输出目录
    std::chrono::steady_clock::time_point enqueue_time = std::chrono::steady_clock::now();
};

struct T2WThreadInfo {
    int MAX_QUEUE_SIZE;
    std::queue<T2WOut*> queue;
    std::unique_ptr<OmniStageQueue<T2WOut>> stage;
    std::mutex mtx;
    std::condition_variable cv;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;

    T2WThreadInfo(int maxQueueSize) : MAX_QUEUE_SIZE(maxQueueSize) {}

    ~T2WThreadInfo() {
        while (!queue.empty()) {
            delete queue.front();
            queue.pop();
        }
    }
};

// Projector Semantic: 2-layer MLP (LLM hidden states -> TTS embedding)
// forward(x): relu(linear1(x)) -> linear2
// ==================== 滑动窗口配置 ====================
// 🔧 [#39] 基于 Python stream_decoder.py 的 DuplexWindowConfig
struct SlidingWindowConfig {
    // 滑窗模式: "off" / "basic" / "context"
    // - "off": 禁用滑窗
    // - "basic": 基础滑窗（按 cache 长度触发）
    // - "context": 带 context 的滑窗（保留生成文本到 previous）
    std::string mode = "off";
    
    // 基础滑窗参数
    int high_water_tokens = 4000;  // 高水位线：超过此值触发滑窗
    int low_water_tokens = 3500;   // 低水位线：滑窗后保留到此值
    
    // RoPE 参数
    float rope_theta = 10000.0f;   // RoPE base frequency
};

// Unit 历史记录条目
struct UnitEntry {
    int unit_id = -1;              // Unit ID
    int length = 0;                // 该 unit 在 cache 中的长度（tokens 数）
    std::string type;              // 类型: "audio" / "video" / "omni" / "system" / "response"
    std::vector<llama_token> generated_tokens;  // 生成的 tokens
    bool is_listen = false;        // 是否是 listen 状态
    // 🔧 [turn 级滑窗] 该 unit 所属 turn 的 id
    // 一个 turn = 一轮完整的 [用户输入 prefill + 模型 response] 序列
    // 同一 turn 内的 prefill unit 和 response unit 共享同一个 turn_id，
    // turn 结束（TURN_EOS / ended_with_listen 等）时 current_turn_id++，
    // 滑窗时优先把整个最早的已完成 turn 一次性丢掉。
    int turn_id = 0;
};

struct projector_hparams {
    int32_t in_dim  = 4096;  // 输入维度 (LLM hidden size)
    int32_t out_dim = 768;   // 输出维度 (TTS embedding size)
};

struct projector_layer {
    struct ggml_tensor * linear1_weight = nullptr;  // [in_dim, out_dim]
    struct ggml_tensor * linear1_bias   = nullptr;  // [out_dim]
    struct ggml_tensor * linear2_weight = nullptr;  // [out_dim, out_dim]
    struct ggml_tensor * linear2_bias   = nullptr;  // [out_dim]
};

struct projector_model {
    projector_hparams hparams;
    projector_layer layer;
    
    struct ggml_context * ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buf_type = nullptr;
    bool initialized = false;
};

// ============================================================================
// Audio output callback type
// Called by T2W threads when a chunk of audio is generated.
// samples: float32 PCM, caller retains ownership (copy if you need to keep it)
// n_samples: number of float32 values
// sample_rate: sample rate of the audio (e.g. 24000 for Python T2W)
// is_final: true if this is the last chunk of the current turn
// generation: audio generation of the work that produced this chunk
// ============================================================================
// A final callback with zero samples marks the end of audio for the turn.
using audio_output_cb_t = std::function<void(const float * samples, int n_samples, int sample_rate, bool is_final, uint64_t generation)>;

// Optional internal encoder hooks (nullptr in production; used by host concurrency tests).
// The audio hook receives only the path; it is empty for in-memory (aud_wav) audio.
using omni_duplex_vision_encode_hook_t = std::function<bool(
    const std::string & img_fname,
    const vision_image_u8 * raw_rgb,
    int max_slice_nums,
    std::vector<std::vector<float>> & vision_embed_out,
    OmniVisionGridInfo * grid_out,
    double * encode_ms_out)>;
using omni_duplex_audio_encode_hook_t = std::function<bool(
    const std::string & aud_fname,
    int hidden_size,
    std::vector<float> & audio_embed_out)>;

// Per-invocation B=1 accounting; only the decode worker writes this state.
// End-token/unit-close evaluations are excluded, matching the existing b1_calls.
struct OmniDuplexB1Stats {
    enum Reason { step0, no_rows, empty_draft, suspended, unavailable, reason_count };
    struct Bucket { int64_t calls = 0; double ms = 0; };
    int64_t b1_calls = 0;
    double b1_ms = 0;
    std::array<Bucket, reason_count> reasons{};
    Bucket empty_confidence; // subset of empty_draft, not an additional reason

    static Reason target_only_reason(int decode_step, bool has_spec, bool is_suspended) {
        if (decode_step == 0) { return step0; }
        if (is_suspended) { return suspended; }
        return has_spec ? empty_draft : unavailable;
    }

    void record(Reason reason, double ms = 0, bool confidence = false) {
        ++b1_calls;
        b1_ms += ms;
        ++reasons[reason].calls;
        reasons[reason].ms += ms;
        if (reason == empty_draft && confidence) {
            ++empty_confidence.calls;
            empty_confidence.ms += ms;
        }
    }

    void add(const OmniDuplexB1Stats & other) {
        b1_calls += other.b1_calls;
        b1_ms += other.b1_ms;
        for (size_t i = 0; i < reasons.size(); ++i) {
            reasons[i].calls += other.reasons[i].calls;
            reasons[i].ms += other.reasons[i].ms;
        }
        empty_confidence.calls += other.empty_confidence.calls;
        empty_confidence.ms += other.empty_confidence.ms;
    }
};

#ifdef __ANDROID__
struct OmniDuplexPerf {
    struct Turn : OmniDuplexB1Stats {
        uint64_t id = 0;
        const char * outcome = nullptr;
        double vpm_ms = 0, apm_ms = 0, prefill_ms = 0, decode_ms = 0;
        double draft_ms = 0, verify_ms = 0, tts_wait_ms = 0;
        int64_t verify_calls = 0;
        double tts_ms = 0, tts_audio_ms = 0, t2w_ms = 0, audio_ms = 0;
        int64_t silent_elided = 0, prefill_tok = 0, decode_tok = 0;
        int64_t dspark_drafted = 0, dspark_accepted = 0, vpm_frames = 0;
        bool audio_done = false;
        bool audio_error = false;
    };

    uint64_t begin();
    void reset();
    std::string snapshot_json();

    template<class Record>
    void record(uint64_t id, Record apply) {
        std::lock_guard<std::mutex> lock(mtx);
        apply(total);
        auto & turn = turns[id % capacity];
        if (id != 0 && turn.id == id) {
            apply(turn);
        }
    }

    template<class Update>
    void update(uint64_t id, Update apply) {
        if (!id) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        auto & turn = turns[id % capacity];
        if (turn.id == id) {
            apply(turn);
        }
    }

    void finish(uint64_t id, const char * outcome, bool wait_for_audio);
    void finish_audio(uint64_t id);
    void interrupt();

private:
    static void emit(Turn & turn);
    // Keep completed LLM turns available while earlier audio drains.
    static constexpr size_t capacity = 64;
    Turn turns[capacity];
    Turn total;
    uint64_t next_id = 0;
    uint64_t active_id = 0;
    std::mutex mtx;
};
#endif

// Classifies whole token pieces so their text and hidden rows stay aligned.
struct OmniToolCallParseState {
    struct Result {
        bool release_pending = false;
        bool speak = false;
        bool hold = false;
    };
    Result consume(std::string_view piece);

    struct SpokenToken {
        llama_token id;
        std::string text;
        std::vector<float> hidden;
    };
    std::vector<SpokenToken> pending;
    bool in_fc_slot = false;

private:
    enum class Mode { speech, opening_tag, payload };
    Mode mode = Mode::speech;
    size_t tag_prefix = 0;
    bool closing_prefix = false;
    bool in_string = false;
    bool escaped = false;
};

struct OmniDuplexPrefixKey {
    std::string prefix;
    std::string suffix;
    std::string ref_audio_path;
    std::vector<uint8_t> ref_audio_bytes;
    int media_type;
    bool vision_loaded;
    bool use_tts;
    int n_batch;
    int n_audio_threads;

    bool operator==(const OmniDuplexPrefixKey & other) const;
};

struct omni_context {
    OmniDuplexB1Stats last_decode_b1; // Read only after duplex_do_decode returns; ms is Android-only.
#ifdef __ANDROID__
    OmniDuplexPerf duplex_perf;
#endif
    // Published once and retained until free, after the workers have joined.
    std::atomic<struct vision_ctx *> ctx_vision{nullptr};
    std::mutex vision_upgrade_mtx;
    struct audition_ctx * ctx_audio = NULL;
    
    struct llama_context * ctx_llama = NULL;
    struct llama_model * model = NULL;
    struct common_sampler * ctx_sampler = NULL;

    // Speculative decoding (DSpark / DFlash / common_speculative) state for duplex decode
    struct llama_model * model_dft = nullptr;
    struct llama_context * ctx_dft = nullptr;
    struct common_speculative * ctx_spec = nullptr;
    bool owns_dft = false;
    std::vector<llama_token> spec_prompt_tokens;
    bool spec_suspended = false; // Owned by the target LLM worker.
    
    // 🔧 [单双工适配] 是否拥有模型（用于 omni_free 时决定是否释放模型）
    // true: omni_init 内部加载的模型，omni_free 时需要释放
    // false: 外部传入的已有模型（模型复用），omni_free 时不释放
    bool owns_model = true;

    // 🔧 [Length Penalty] 用于调整 EOS token 的采样概率
    // length_penalty > 1.0 会降低 EOS 概率，让模型生成更长的输出
    // length_penalty < 1.0 会增加 EOS 概率，让模型更早结束
    float length_penalty = 1.0f;

    struct llama_context * ctx_tts_llama = NULL;
    struct llama_model * model_tts = NULL;
    struct common_sampler * ctx_tts_sampler = NULL;
    ggml_threadpool_t tts_threadpool = nullptr; // Non-owning; managed by omni_attach/free_tts_context.
    int tts_threadpool_n_threads = 0;           // Worker count of tts_threadpool (>0 when attached).
    std::vector<float> tts_logits;
    std::vector<float> tts_code_embedding;
    std::vector<std::pair<float, int>> tts_candidates;
    
    // struct TTSContext * ctx_tts = NULL;
    struct vocal_ctx * vocal = NULL;
    std::shared_ptr<std::vector<float>> spk_embeds;
    std::vector<float> audio_emb;
    std::vector<float> omni_emb;    
    int output_audio_round_per_text[5] = {16, 8, 4, 2, 2};
    int output_audio_chunk_size[5] = {5, 10, 20, 40, 40};
    
    struct omni_output *omni_output = NULL;
    int n_past = 0;
    int n_keep = 0;

    // Canvas M-RoPE position state (MiniCPM-o 5.5 / Qwen3.5-MoE)
    OmniCanvasPosState canvas_pos;

    // System prompt state snapshot for safe reset/rollover on hybrid GDN+Attention or M-RoPE models
    std::vector<uint8_t> system_state_snapshot;
    int system_snapshot_n_past = 0;
    std::atomic<bool> system_snapshot_restore_failed{false};
    OmniCanvasPosState system_snapshot_canvas_pos;
    std::vector<uint8_t> system_dft_state_snapshot;
    std::vector<llama_token> system_snapshot_spec_tokens;
    // A key marks the existing rollover snapshot as reusable across calls on this engine.
    bool retain_duplex_prefix = false;
    std::optional<OmniDuplexPrefixKey> duplex_prefix_key;
    std::shared_ptr<struct OmniPrefixSnapshot> prefix_snapshot;
    std::shared_ptr<const audition_prefix_state> duplex_audio_prefix;
    // A retained duplex prefix set aside while an uncached system prompt
    // (the post-call transcription) owns the rollover snapshot.
    struct ParkedDuplexPrefix {
        OmniDuplexPrefixKey key;
        std::shared_ptr<const audition_prefix_state> audio;
        std::vector<uint8_t> llm;
        std::vector<uint8_t> draft;
        std::vector<llama_token> spec_tokens;
        int n_past = 0;
        OmniCanvasPosState canvas_pos;
    };
    std::optional<ParkedDuplexPrefix> parked_duplex_prefix;

    // Dynamic LLM hidden size (replaces hardcoded 4096)
    int llm_n_embd = 0;
    
    // ==================== 轮次边界管理（用于智能滑动窗口） ====================
    // 每轮对话开始时的 n_past 位置
    // round_start_positions[i] 表示第 i 轮开始的 n_past 位置
    // 第 i 轮的范围是 [round_start_positions[i], round_start_positions[i+1])
    // 最后一轮的结束位置是当前 n_past
    std::vector<int> round_start_positions;
    
    // 滑动窗口保留的最大上下文长度（不包括 n_keep）
    // 设置为 0 表示使用旧的按比例删除策略
    int max_preserved_context = 2048;
    
    // ==================== 滑动窗口状态 (#39) ====================
    SlidingWindowConfig sliding_window_config;
    
    // Unit 历史管理（用于按 unit 粒度删除）
    std::vector<UnitEntry> unit_history;
    int next_unit_id = 0;
    int pending_unit_id = -1;           // 当前正在处理的 unit ID
    int pending_unit_start_cache_len = 0;  // pending unit 开始时的 cache 长度
    
    // System prompt 保护长度（这部分永远不会被滑窗删除）
    int system_preserve_length = 0;
    
    // RoPE 位置偏移（用于 RoPE 位置重对齐后的 position_ids 计算）
    int position_offset = 0;
    
    // 滑窗统计
    int sliding_event_count = 0;         // 滑窗触发次数
    int total_dropped_tokens = 0;        // 总共丢弃的 token 数
    int total_dropped_units = 0;         // 总共被移除的 UnitEntry 条目数；
                                         //   两种模式语义统一：turn 模式下含"整 turn 丢带走的 + fallback 丢的"，
                                         //   非 turn 模式下就是按 unit 丢的总数
    int total_dropped_turns = 0;         // 总共丢弃的 turn 数（按 turn 粒度）；非 turn 模式恒为 0
    int total_unit_fallbacks = 0;        // 仅 turn 模式：整 turn 丢不动 → 退化按 unit 丢的次数；
                                         //   非 turn 模式恒为 0

    // 🔧 [turn 级滑窗] 当前正在构建的 turn id
    // 每个 UnitEntry 注册时会被打上 current_turn_id，
    // 在 turn 边界（round_start_positions 推进处）会把 current_turn_id++。
    // sliding_window_enforce 先按 turn 丢，当 unit_history 里只剩 turn_id == current_turn_id
    // 的 unit（即只剩当前正在构建、还没收尾的 turn）时，退化为按 unit 丢。
    int current_turn_id = 0;
    
    bool async = false;
    bool apply_cpumask_to_speech = false;
    std::thread llm_thread;
    std::thread tts_thread;
    std::thread t2w_thread;
    struct LLMThreadInfo *llm_thread_info = NULL;
    struct TTSThreadInfo *tts_thread_info = NULL;
    struct T2WThreadInfo *t2w_thread_info = NULL;

    // 🔧 [Duplex Pipeline - Stage 1]
    // 仅在 duplex_mode=true && async=true 时由 omni_init / stream_prefill(index=0) 分配。
    // 作用：取代 duplex 路径下的老 llm_thread_func，把"VPM+APM 编码"和
    //      "LLM prefill + autoregressive decode" 拆成两个独立常驻线程，
    //      并通过自有的细粒度锁解耦，为后续阶段的 encoder 并行、
    //      batch 融合打基础。
    // 生命周期：omni_free 中通过 duplex_pipeline_free 销毁。
    // 非 duplex_mode 下始终为 nullptr。
    DuplexPipeline * duplex = NULL;

    // 高层 duplex 会话句柄；由 omni_duplex_session_begin 分配，session_end 销毁。
    // 持有内部 prefill_worker/decode_worker 线程及 frame 队列。
    // omni_free 时若仍存在，会被强制 session_end 释放。
    DuplexSession * duplex_session = NULL;

    // Per-frame pipeline timing. Keyed by frame index (matches DuplexEncodeReq::index).
    // Encoder thread writes ms_encode_*; llm thread writes ms_prefill_llm.
    // Decode worker reads and populates OmniDuplexFrameResult.
    std::mutex frame_timing_mtx;
    std::map<int, DuplexFrameTiming> frame_timing;
    
    std::atomic<bool> speek_done{true};
    std::mutex speek_mtx;
    std::condition_variable speek_cv;
    std::atomic<bool> tts_thread_running{false};
    std::atomic<bool> t2w_thread_running{false};
    std::atomic<uint64_t> audio_generation{0};
    // Serializes cancellation with publication and retirement of duplex workers.
    std::mutex duplex_lifecycle_mtx;

    void set_speech_done(bool done) {
        {
            std::lock_guard<std::mutex> lock(speek_mtx);
            speek_done = done;
        }
        speek_cv.notify_all();
    }
    
    // 预热标志：第一轮对话视为预热（例如音色克隆参考音频），完成后设为 true
    std::atomic<bool> warmup_done{false};
    
    // ==================== 双工模式状态 ====================
    // 当前轮次是否已结束（用于决策是否允许切换到 listen 状态）
    // Python: self.current_turn_ended
    std::atomic<bool> current_turn_ended{true};
    
    // 打断事件标志
    // break_event: 打断当前生成，但保持会话活跃（用于双工模式的用户打断）
    //              打断后可继续调用 prefill/decode
    std::atomic<bool> break_event{false};
    std::atomic<bool> tts_barge_reset{false};
    std::atomic<bool> t2w_barge_reset{false};
    
    // A user interruption can be cleared by a TTS worker. A session close
    // stays latched until the handler has joined the inference threads.
    std::atomic<bool> session_stop_event{false};

    bool generation_interrupted() const {
        return session_stop_event.load() || break_event.load();
    }
    
    // 🔧 [双工模式] 记录当前 decode 是否以 <|listen|> 结束
    // 如果是，则不清理 KV cache，让下一个音频片段可以累积上下文
    std::atomic<bool> ended_with_listen{false};
    
    // [滑窗专用] 记录最近一次 decode 结果是 LISTEN 还是 SPEAK
    // 与 ended_with_listen 不同：不在 stream_decode 开头重置，
    // 只由 decode 的实际输出驱动（LISTEN→true, SPEAK→false）
    std::atomic<bool> slide_last_was_listen{true};
    
    // 🔧 [与 Python 对齐] LLM 生成结束标志
    // 当 LLM 检测到 end token 时设置为 true
    // TTS 线程检查此标志来决定是否添加 text_eos_embed
    std::atomic<bool> llm_generation_done{false};
    
    // ==================== 双工模式参数 ====================
    // 每个 chunk 最大生成 token 数（用于限制单次 speak 长度，便于及时响应打断）
    // 设置为 0 表示无限制
    int max_new_speak_tokens_per_chunk = 26;
    
    // listen_prob_scale: 调整 <|listen|> token 的采样概率
    // 1.0: Python 默认
    float listen_prob_scale = 1.0f;

    // 会话开局强制 LISTEN 的 chunk 数（与 Python duplex_config.force_listen_count 对齐）
    // 防止 browser 打开 MediaStreamTrack 时的瞬态噪声 + 强 system prompt 组合
    // 导致模型在第一 chunk 就 SPEAK 产生"抢答"。
    // 每次 update_session_config 时重置 force_listen_used=0。
    int force_listen_count = 3;
    int force_listen_used  = 0;

    // TTS 采样温度（与 Python TTSSamplingParams.temperature 对齐，默认 0.8）
    // 通过 /v1/stream/update_session_config 的 "tts_temperature" 字段透传
    float tts_temperature = 0.8f;

    // Audio-first duplex vision Drop-stale budget (ms).
    // > 0: non-blocking audio + latest-frame-wins vision slot with stale cutoff (default 400 ms).
    //   0: pure zero-wait async vision attachment without pre-encode stale timeout.
    // < 0: legacy strict synchronous VPM/APM rendezvous fallback.
    int duplex_vision_budget_ms = 400;

    // Optional internal encoder hooks (nullptr in production; used by host concurrency tests).
    std::atomic<bool> duplex_vision_hook_active{false};
    omni_duplex_vision_encode_hook_t duplex_vision_encode_hook;
    omni_duplex_audio_encode_hook_t  duplex_audio_encode_hook;

    // 是否启用双工模式
    // simplex: 单工模式，用户说完后模型回复，回复完用户再说
    // duplex: 双工模式，模型可以在任意时刻决定听/说切换
    bool duplex_mode = false;
    
    // 系统 prompt 是否已初始化（防止 stream_prefill index=0 被重复调用导致 prompt 重复）
    bool system_prompt_initialized = false;
    
    class AudioInputManager * audio_input_manager = NULL;
    
    // models path and other configs
    struct common_params * params = NULL;
    
    // 当前是以「语音通话」还是「视频通话」模式进入的，0 = 语音，1 = 视频；
    int media_type = 0;
    int use_tts = false;
    std::string tts_bin_dir = "";
    std::string ref_audio_path = "";  // 参考音频路径（用于音色克隆）
    
    // 🔧 [高清/高刷模式] 
    // high_image: 高清模式，max_slice_nums 设置为 2，vision 可以看到更多细节
    // high_refresh: 高刷模式，1秒5帧，第1帧作为主图，后4帧stack合并成一张图
    //               注意：stack 处理在 Python server 层实现，C++ 只是标记
    bool high_image = false;
    bool high_refresh = false;
    
    // 🔧 [多实例支持] 可配置的输出目录，避免多个服务实例冲突
    std::string base_output_dir = "./tools/omni/output";
    
    // 每次会话，是否清除 kv cache（默认开启自动清理 kv cache）
    bool clean_kvcache = true;
    
    std::string omni_voice_clone_prompt = "";
    std::string omni_assistant_prompt = "";
    std::string audio_voice_clone_prompt = "";
    std::string audio_assistant_prompt = "";
    
    // 语言设置 (用于 prompt 生成)
    std::string language = "zh";

    // text_mtx protects only the text streaming state consumed by HTTP/WS
    // readers; broader omni_context lifecycle/prefill changes use server octx_mutex.
    std::mutex text_mtx;
    std::condition_variable text_cv;
    std::deque<std::string> text_queue;
    bool text_streaming = false;
    bool text_done_flag = false;

    // Live token-by-token clean spoken text accumulator for full-duplex subtitles
    // (guarded by text_mtx; excludes control/slot tokens and <tool_call>...</tool_call>).
    std::string live_duplex_spoken_text;
    bool live_duplex_is_speaking = false;
    bool live_duplex_reset_on_next_speak = false;

    OmniToolCallParseState tool_call_parse_state; // guarded by text_mtx

    // llama inference mutex - 保护 ctx_llama 的推理操作
    std::mutex llama_mtx;

    // Fine-grained shared-HTP0 baton enabling MoE UFS-bubble interleaving with Vision
    OmniHtpArbiter htp_arbiter;
    bool htp_bubble_yield_enabled = true;

    // Serializes APM GPU encode and Token2Wav Vulkan DiT inference on shared mobile GPU (Vulkan0)
    bool token2wav_use_vulkan = false;
    std::mutex vulkan_mtx;
    
    // TTS weights loaded from GGUF file
    // emb_code: (num_audio_tokens=6562, hidden_size=768) - for converting audio token IDs to embeddings
    float * emb_code_weight = nullptr;
    int emb_code_vocab_size = 0;  // num_audio_tokens = 6562
    int emb_code_hidden_size = 0; // hidden_size = 768
    bool emb_code_stored_as_transposed = false; // true if stored as [hidden_size, num_audio_tokens] = [768, 6562]
    
    // emb_text: (vocab_size=152064 for o4.5, 248144 for o5.5; hidden_size=768)
    float * emb_text_weight = nullptr;
    const ggml_fp16_t * emb_text_weight_f16 = nullptr;
    ggml_fp16_t * emb_text_weight_f16_owned = nullptr;
    void * emb_text_mmap_addr = nullptr;
    size_t emb_text_mmap_size = 0;
    int emb_text_vocab_size = 0;
    int emb_text_hidden_size = 0;
    int tts_emb_text_vocab_size = 0;
    int tts_audio_bos_token_id = 151687;
    int tts_text_eos_token_id  = 151692;

    bool has_tts_emb_text() const {
        return emb_text_weight != nullptr || emb_text_weight_f16 != nullptr;
    }
    
    // projector_semantic: two-layer MLP (4096 -> 768 -> 768)
    // Legacy float* weights (kept for backward compatibility)
    float * projector_semantic_linear1_weight = nullptr;  // (4096, 768)
    float * projector_semantic_linear1_bias = nullptr;   // (768,)
    float * projector_semantic_linear2_weight = nullptr; // (768, 768)
    float * projector_semantic_linear2_bias = nullptr;  // (768,)
    int projector_semantic_input_dim = 0;  // 4096
    int projector_semantic_output_dim = 0;  // 768
    
    // New ggml-based projector model (精度验证版本)
    struct projector_model projector;
    struct tts_condition_graph_model tts_condition_graph;
    
    // head_code: Linear layer (hidden_size=768 -> num_audio_tokens=6562)
    // Note: num_vq=1, so we only need one head_code layer
    // Row-major [num_audio_tokens, hidden_size]; load_tts_weights stores FP16 to halve
    // RSS and 25 Hz GEMV bandwidth, while head_code_weight remains supported as FP32 fallback.
    float * head_code_weight = nullptr;
    ggml_fp16_t * head_code_weight_f16 = nullptr;
    int head_code_hidden_size = 0;  // 768
    int head_code_num_audio_tokens = 0;  // 6562

    bool has_tts_head_code() const {
        return head_code_weight_f16 != nullptr || head_code_weight != nullptr;
    }
    
    // TTS condition embeddings (for first audio token re-forward)
    // Used to store the condition embeddings so we can re-forward them for the first audio token
    // This ensures KV cache state matches Python's behavior (past_key_values=None on first forward)
    std::vector<float> tts_condition_embeddings;  // Condition embeddings (n_tokens * n_embd)
    int tts_condition_length = 0;  // Number of tokens in condition
    int tts_condition_n_embd = 0;  // Embedding dimension (768)
    bool tts_condition_saved = false;  // Whether condition has been saved
    
    // 🔧 TTS KV cache 累计位置（用于保持跨 chunk 的上下文连续性）
    // Python TTSStreamingGenerator 使用 text_start_pos 来跟踪位置
    int tts_n_past_accumulated = 0;
    
    // 🔧 [关键修复] TTS 已生成的所有 audio tokens（跨 chunk 累积）
    // Python: self.all_generated_tokens 是类成员变量，跨 chunk 持续累积
    // 用于：1. RAS 重复检测（需要完整历史）2. 正确判断 audio_bos（只有第一个 token 才是）
    std::vector<llama_token> tts_all_generated_tokens;

    // WS callbacks can run while the LLM and TTS workers mutate their own
    // state. Only the writer may touch n_past or the TTS history directly.
    // These counters are telemetry, never a synchronization predicate.
    std::atomic<int> published_kv_length{0};
    std::atomic<int> published_decode_start{0};
    std::atomic<int> published_tts_length{0};

    void publish_kv_length() {
        published_kv_length.store(n_past, std::memory_order_relaxed);
    }

    void begin_decode_metrics() {
        published_decode_start.store(n_past, std::memory_order_relaxed);
        publish_kv_length();
    }

    void clear_tts_history() {
        tts_all_generated_tokens.clear();
        published_tts_length.store(0, std::memory_order_relaxed);
    }

    void append_tts_token(llama_token token) {
        tts_all_generated_tokens.push_back(token);
        published_tts_length.store((int)tts_all_generated_tokens.size(), std::memory_order_relaxed);
    }

    void discard_last_tts_token() {
        tts_all_generated_tokens.pop_back();
        published_tts_length.store((int)tts_all_generated_tokens.size(), std::memory_order_relaxed);
    }
    
    // 🔧 [与 Python 对齐] TTS audio token buffer（跨 text chunk 累积）
    // Python: self._token_buffer 是类成员变量，用于累积 audio token
    // 只有满足 chunk_size (25) 才会 yield，不足的保留到下一个 text chunk
    std::vector<int32_t> tts_token_buffer;
    
    // Timestamp for stream_decode start (used for WAV file naming)
    std::chrono::high_resolution_clock::time_point stream_decode_start_time;
    
    // C++ Token2Wav session for audio synthesis
    std::unique_ptr<omni::flow::Token2WavSession> token2wav_session;
    bool token2wav_initialized = false;
    int t2w_first_window = 28; // Effective C++ Token2Wav window including lookahead.
    std::string token2wav_model_dir;  // Directory containing token2wav GGUF models
    
    // 🔧 [Python Token2Wav] 使用 Python stepaudio2 库实现的 Token2Wav
    // 设置为 true 时使用 Python 实现（精度更高），false 时使用 C++ 实现
    // macOS 上默认使用 C++ 实现（无 CUDA）
    bool use_python_token2wav = false;
    std::mutex audio_output_cb_mtx;
    audio_output_cb_t audio_output_cb = nullptr; // called by T2W threads when a chunk of audio is ready
    std::string python_t2w_script_dir;  // Python Token2Wav 脚本目录
    std::string python_t2w_model_dir;   // Python Token2Wav 模型目录
    
    // Python Token2Wav 服务进程 (通过 popen 启动)
    FILE* python_t2w_stdin = nullptr;   // 写入命令
    FILE* python_t2w_stdout = nullptr;  // 读取响应
    pid_t python_t2w_pid = -1;          // 进程 ID
    bool python_t2w_initialized = false;
    std::string python_t2w_gpu_id;      // GPU ID (如 "0", "1")
    
    // 🔧 Python T2W 独立 GPU 配置
    // C++ LLM+TTS 占用约 22GB，Python T2W 占用约 3.3GB
    // 单卡 24GB 放不下，需要使用独立 GPU
    // 设置为空字符串表示使用与 C++ 相同的 GPU
    std::string python_t2w_dedicated_gpu = "";  // 独立 GPU ID，如 "1"
    
    // Token2Wav sliding window buffer (跨 chunk 保持状态)
    // Python 逻辑: buffer 初始填充 3 个静音 token (4218)
    // 每次取 28 个 tokens (25 main + 3 lookahead)，处理后移动 25 个，保留 3 个重叠
    std::vector<int32_t> token2wav_buffer;
    int token2wav_wav_idx = 0;  // 输出 WAV 文件计数器
    int wav_turn_base = 0;      // 每轮对话结束时 +1000，用于区分不同轮次的 WAV 文件
    
    // 🔧 [单工模式] 当前轮次索引（用于创建 round_000、round_001 等子目录）
    int simplex_round_idx = 0;
    
    // ==================== 特殊 Token ID ====================
    // 在 omni_init 时从词表查找并缓存
    llama_token special_token_speak = -1;        // <|speak|>: 模型开始说话
    llama_token special_token_listen = -1;       // <|listen|>: 模型开始听（双工）
    llama_token special_token_chunk_eos = -1;    // <|chunk_eos|>: 语义 chunk 结束
    llama_token special_token_chunk_tts_eos = -1;// <|chunk_tts_eos|>: TTS chunk 结束
    llama_token special_token_turn_eos = -1;     // <|turn_eos|>: 轮次结束
    llama_token special_token_tts_eos = -1;      // <|tts_eos|>: 旧版 TTS 结束
    llama_token special_token_eos = -1;          // </s>: 序列结束
    llama_token tts_bos_token_id = -1;           // <|tts_bos|>: TTS 开始（用于双工强制继续说话）
    llama_token special_token_unit_end = -1;     // </unit>: unit 结束标记（双工 chunk 边界）
    llama_token special_token_tts_pad = -1;      // <|tts_pad|>: TTS 填充（双工模式下禁止采样）

    // ==================== MiniCPM-o 5.5 Duplex Slot Protocol & Binary L/S ====================
    bool  duplex_slot_protocol = false;          // auto-enabled when vocab has all 6 duplex slot boundary tokens
    bool  ls_binary_mode       = false;          // auto-enabled with duplex_slot_protocol (or configurable)
    float ls_speak_threshold   = 0.3f;           // 2-way softmax threshold for <|speak|> vs <|listen|>

    llama_token slot_token_user_video_start = -1; // <user_video_slot>
    llama_token slot_token_user_video_end   = -1; // </user_video_slot>
    llama_token slot_token_user_audio_start = -1; // <user_audio_slot>
    llama_token slot_token_user_audio_end   = -1; // </user_audio_slot>
    llama_token slot_token_input_event_start      = -1; // <input_event_slot>
    llama_token slot_token_input_event_end        = -1; // </input_event_slot>
    llama_token slot_token_standalone_event_start = -1; // <standalone_event>
    llama_token slot_token_standalone_event_end   = -1; // </standalone_event>
    llama_token slot_token_ai_spoken_start  = -1; // <ai_spoken_slot>
    llama_token slot_token_ai_spoken_end    = -1; // </ai_spoken_slot>
    llama_token slot_token_ai_fc_start      = -1; // <ai_non_spoken_slot> / <ai_fc_slot> (optional)
    llama_token slot_token_ai_fc_end        = -1; // </ai_non_spoken_slot> / </ai_fc_slot> (optional)

    // Dynamically resolved special/control token IDs filtered out before TTS condition building
    std::vector<llama_token> tts_filtered_token_ids;
};

//
// MiniCPM-o 5.5 helpers (M-RoPE canvas, binary L/S, dynamic TTS token filter)
//
int omni_model_n_pos_per_embd(const struct llama_model * model);

void omni_fill_mrope_pos_1d(
    std::vector<llama_pos> & pos_out,
    int n_tokens,
    int n_pos_per_embd,
    OmniCanvasPosState & state);

int omni_fill_mrope_pos_image_group(
    std::vector<llama_pos> & pos_out,
    const OmniCanvasImageGroupSpec & spec,
    int n_pos_per_embd,
    OmniCanvasPosState & state);

bool omni_binary_listen_speak_decide(
    float logit_listen,
    float logit_speak,
    float threshold,
    bool mid_turn_locked,
    bool interrupted);

bool omni_is_valid_tts_token(const struct omni_context * ctx_omni, llama_token tid);

std::string omni_format_duplex_event_text(
    const struct omni_context * ctx_omni,
    const std::string & raw_user_text);

void omni_apply_duplex_step_logit_masks(
    const struct omni_context * ctx_omni,
    float * logits,
    int decode_step_idx);

//
// omni embed
//
bool prefill_with_emb(struct omni_context * ctx_omni, struct common_params * params, float* embed, int n_pos, int n_batch, int* n_past);
bool prefill_emb_with_hidden(struct omni_context * ctx_omni, struct common_params * params, float* embed, int n_pos, int n_batch, int* n_past, float *& hidden_states);
bool omni_eval_embed(struct llama_context * ctx_llama, const struct omni_embed * embed, int n_batch, int * n_past);
void omni_embed_free(struct omni_embed * embed);
struct omni_embed * omni_image_embed_make_with_bytes(struct vision_ctx * ctx_vision, int n_threads, const unsigned char * image_bytes, int image_bytes_length);
struct omni_embed * omni_image_embed_make_with_filename(struct vision_ctx * ctx_vision, int n_threads, std::string image_path);
struct omni_embed * omni_audio_embed_make_with_bytes(struct audition_ctx * ctx_audition, int n_threads, audition_audio_f32 * audio);
struct omni_embed * omni_audio_embed_make_with_filename(struct audition_ctx * ctx_audition, int n_threads, std::string audio_path);

//
// omni main
//
// Resolve target KV settings for a new duplex HTP context.
llama_context_params omni_duplex_htp_context_params(llama_context_params params, const char * kv_override,
                                                   bool paging_env_selected = false);
llama_context_params omni_tts_context_params(llama_context_params params);
uint32_t omni_tts_threadpool_poll(bool is_android, bool duplex_mode, const char * env_override);
// -1 when no Vulkan override was supplied.
int32_t omni_tts_vulkan_layers();
int omni_tts_sample_nucleus(const float * logits, int count, std::mt19937 & rng,
                            std::vector<std::pair<float, int>> & candidates);
void omni_tts_apply_repetition_penalty(float * logits, int count, llama_token audio_bos,
                                      const std::vector<llama_token> * history, bool simplex);
bool omni_tts_use_argmax(float llm_temperature, float tts_temperature);
float omni_tts_effective_temperature(float tts_temperature);
int omni_tts_select_argmax(const float * logits, int count, int eos_idx, bool force_no_eos);
void omni_tts_head_code_logits_f32(const float * hidden_state, const float * head_code_w,
                                   int num_audio_tokens, int hidden_size, float * audio_logits);
void omni_tts_head_code_logits_f16(const float * hidden_state, const ggml_fp16_t * head_code_w,
                                   int num_audio_tokens, int hidden_size, float * audio_logits);

// Under the target lock, trim the rejected suffix before publishing the accepted cursor.
bool omni_commit_verified_prefix(
    omni_context & ctx, const llama_batch & verified, int32_t n_committed, OmniCanvasPosState start);

// Whether the environment requests parallel init. Backend eligibility is separate.
bool omni_parallel_init_enabled();

// Runs HTP on the caller and joins Vulkan and CPU workers before returning.
using omni_init_lane = std::function<bool()>;
bool omni_run_parallel_init(const std::array<omni_init_lane, 3> & lanes);

struct omni_context * omni_init(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                int tts_gpu_layers = -1, const std::string & token2wav_device = "gpu:0",
                                bool duplex_mode = false,
                                llama_model * existing_model = nullptr, llama_context * existing_ctx = nullptr,
                                const std::string & base_output_dir = "./tools/omni/output",
                                bool audio_use_gpu = true,
                                const std::string & prompt_cache_override = "");

// Stage and publish an encoder without resetting the live session. Idempotent
// once loaded. The caller must keep the context alive through the operation.
bool omni_enable_vision(struct omni_context * ctx, const std::string & path, bool enforce_low_ram_ceiling = false);
bool omni_vision_loaded(const struct omni_context * ctx);

void omni_free(struct omni_context * ctx_omni);
void omni_request_stop(struct omni_context * ctx_omni);
// Stop/join inference threads and clear queues so the same context can serve a
// new session, without tearing down the loaded model (unlike omni_free).
void omni_prepare_for_reuse(struct omni_context * ctx_omni);

// Stop workers and reset call state, retaining any validated duplex prefix.
void omni_reset_session_for_reuse(struct omni_context * ctx_omni);

// Android full-duplex call metrics. A null context returns an empty JSON object.
std::string omni_get_session_perf_stats(struct omni_context * ctx_omni);

// Thread-safe registration, clearing, and dispatch for audio_output_cb.
void omni_set_audio_output_cb(struct omni_context * ctx_omni, audio_output_cb_t cb);
void omni_clear_audio_output_cb(struct omni_context * ctx_omni);
void omni_invoke_audio_output_cb(struct omni_context * ctx_omni,
                                 const float * samples, int n_samples,
                                 int sample_rate, bool is_final, uint64_t generation);

// ANE/CoreML warmup — call once after omni_init to pre-load models into NPU
void omni_warmup_ane(struct omni_context * ctx_omni);

// 检查 TTS 和 T2W 队列是否都为空
bool omni_tts_queues_empty(struct omni_context * ctx_omni);

// 停止所有线程（在 join 之前调用）
void omni_stop_threads(struct omni_context * ctx_omni);

struct OmniDuplexFrameTag {
    int frame_id;
    uint64_t generation;
};

bool stream_prefill(struct omni_context * ctx_omni,
                            std::string aud_fname,
                            std::string img_fname = "",
                            int index = 0,
                            int max_slice_nums = -1,  // -1 表示使用全局设置，>=1 表示本次 prefill 的 slice 数量
                            std::string text = "",
                            const OmniDuplexFrameTag * frame = nullptr,
                            std::shared_ptr<const vision_image_u8> raw_rgb = nullptr,
                            // In-memory WAV bytes for a user unit (exclusive with aud_fname; not for system prompt init).
                            std::shared_ptr<const audition_audio_u8> aud_wav = nullptr);

bool stream_decode(struct omni_context * ctx_omni,
                        std::string debug_dir,
                        int round_idx = -1,
                        bool generate_audio = true,
                        const OmniDuplexFrameTag * frame = nullptr);

// ============================================================================
// 高层 Duplex Session API（推荐外部调用方使用）
//
// 设计目标：
//   把"prefill 提前 submit + decode 等待 LLM 完成"的 producer/consumer 调度
//   完全收纳到 omni 内部。调用方按业务节奏（例如每秒一次）调 push_frame，
//   通过 wait_next_frame 取本帧的决策与文本。test/server/cli 都可以用同一套接口。
//
// 与底层 stream_prefill/stream_decode 的关系：
//   - omni_duplex_session_begin    内部调一次 stream_prefill(index=0)，初始化
//                                  system prompt + voice clone + 启动 duplex pipeline。
//   - omni_duplex_push_frame       通过 prefill_worker 调 stream_prefill(index>0)。
//   - 内部 decode_worker           每提交一帧 prefill 就触发一次 stream_decode，
//                                  保持 1:1 顺序（与 duplex_llm_thread_func 配合）。
//   - omni_duplex_wait_next_frame  按 push 顺序拿出本帧的 LLM 决策与文本。
//
// 仅在 duplex_mode=true && async=true 下可用；非 duplex 模式请直接使用 stream_*。
// ============================================================================

struct OmniDuplexFrame {
    std::string aud_fname;          // 该帧音频文件路径，空字符串表示无音频
    std::string img_fname;          // 该帧图片文件路径，空字符串表示无图片
    std::string text;               // 可选：注入本帧的用户/工具结果事件文本（如 <tool_response>...</tool_response>）
    int max_slice_nums = -1;        // 与 stream_prefill 同义；-1 表示用全局
    int64_t user_seq = 0;           // 调用方自定义序号，原样回传到 result
    std::shared_ptr<const vision_image_u8> raw_rgb; // Owned live snapshot, exclusive with img_fname.
    std::shared_ptr<const audition_audio_u8> aud_wav; // Owned in-memory WAV bytes, exclusive with aud_fname.
};

struct OmniDuplexFrameResult {
    int64_t  user_seq = 0;          // 与 OmniDuplexFrame.user_seq 一致
    int64_t  frame_id = -1;         // 内部分配的递增 id（1, 2, 3, ...）
    bool     ok = false;            // false = prefill 或 decode 失败
    bool     is_speak = false;      // false = LISTEN，true = SPEAK
    std::string text;               // 该帧 SPEAK 时生成的文本片段（已剔除控制 token）
    int      n_past_after = 0;      // 帧处理完成时的 ctx_llama n_past（调试用）
    double   ms_prefill_submit = 0; // push_frame → prefill_worker 完成提交（不等编码）
    double   ms_encode = 0;         // VPM+APM encoding wall time (encoder thread)
    double   ms_prefill = 0;        // LLM prefill time (llm thread, prefill → KV cache)
    double   ms_decode = 0;         // decode_worker 内部 stream_decode 阻塞时长
    double   ms_total = 0;          // push_frame → 本帧 result 出队的端到端 wall time
};

// 启动一次 duplex 会话。
//   ctx_omni      : 已经 omni_init() + ctx_omni->async = true + duplex_mode = true 的上下文
//   voice_audio   : 用作 voice clone reference 的音频文件路径，可空
//   debug_dir     : 每帧 audio chunk 输出目录（沿用 stream_decode 的语义）
// 失败原因通常是 omni_init 未完成、duplex_mode/async 没开、或 voice_audio prefill 出错。
bool omni_duplex_session_begin(struct omni_context * ctx_omni,
                               const std::string & voice_audio,
                               const std::string & debug_dir = "./");

// 提交一帧到 duplex pipeline。立即返回，不等 LLM 完成。
// 返回值：>=1 表示分配的 frame_id；<0 表示会话未启动或队列异常。
// 当内部 pending 队列已满时会阻塞直到有空位（避免无界增长）。
int64_t omni_duplex_push_frame(struct omni_context * ctx_omni,
                               const OmniDuplexFrame & frame);

// 阻塞拿下一帧的处理结果（按 push 顺序 FIFO）。
//   timeout_ms < 0 : 无限等待
//   timeout_ms = 0 : 非阻塞 try_pop
//   timeout_ms > 0 : 等待至多 N 毫秒
// 返回 false 表示超时或会话已结束且队列已空。
bool omni_duplex_wait_next_frame(struct omni_context * ctx_omni,
                                 OmniDuplexFrameResult * out,
                                 int timeout_ms = -1);

// Thread-safe non-blocking peek of the current duplex spoken turn's cumulative
// clean spoken text while tokens are streaming (before wait_next_frame completes).
// Returns empty string when not actively speaking or interrupted.
std::string omni_duplex_peek_live_text(struct omni_context * ctx_omni,
                                       bool * out_is_speaking = nullptr);

// 结束会话：等所有已 push 但未完成的帧 LLM 完成（drain），停止 worker 线程并释放。
// TTS / token2wav 后台音频生成线程不在此处停止，由 omni_free 负责。
void omni_duplex_session_end(struct omni_context * ctx_omni);

// 阻塞等待 TTS / token2wav 队列彻底空闲（即所有 speak 帧的 audio 文件已写盘）。
// 返回前会要求队列连续 idle_ms 毫秒为空，避免误判中间瞬态 idle。
// 仅在 ctx_omni->async && use_tts 时有意义；其他情况立即返回 true。
//   max_wait_ms : 总超时上限，超时返回 false
//   idle_ms     : 连续空闲达到该时长才算 drain 成功（默认 3s）
bool omni_duplex_drain_tts_audio(struct omni_context * ctx_omni,
                                 int max_wait_ms = 120000,
                                 int idle_ms = 3000);

// After ending a duplex session, flush pending native Token2Wav audio and wait
// for its WAV output. Call only after the caller has stopped submitting input.
// The Python Token2Wav backend does not support this operation.
bool omni_duplex_finish_tts_audio(struct omni_context * ctx_omni, int max_wait_ms = 120000);

uint64_t omni_advance_audio_generation(omni_context * ctx);
bool stop_speek(struct omni_context * ctx_omni);

bool clean_kvcache(struct omni_context * ctx_omni);

// TTS 推理函数声明（用于 test_tts_inference.cpp）
bool load_tts_weights_from_gguf(struct omni_context * ctx_omni, const char * tts_model_path);
bool tts_text_embedding_lookup(const struct omni_context * ctx_omni, llama_token token_id, float * embedding_out, int tts_n_embd);
bool prefill_with_emb_tts(struct omni_context* ctx_omni, common_params* params, float* embed, int n_pos, int n_batch, int* n_past_tts);

// Projector 函数声明（精度验证版本）
bool projector_init(projector_model & model, const std::string & fname, bool use_cuda);
void projector_free(projector_model & model);
std::vector<float> projector_forward(projector_model & model, const float * input_data, int n_tokens);

// ==================== 滑动窗口函数声明 (#39) ====================
// Unit 管理
int sliding_window_register_unit_start(struct omni_context * ctx_omni);
void sliding_window_register_unit_end(struct omni_context * ctx_omni, const std::string & input_type, 
                                      const std::vector<llama_token> & generated_tokens = {}, bool is_listen = false);
void sliding_window_register_system_prompt(struct omni_context * ctx_omni);

// 滑窗执行
bool sliding_window_enforce(struct omni_context * ctx_omni);
bool sliding_window_drop_tokens_from_cache(struct omni_context * ctx_omni, int length);
void sliding_window_reset(struct omni_context * ctx_omni);

// ==================== 高清模式函数声明 ====================
// 设置 vision max_slice_nums 覆盖值，用于高清模式
void vision_set_max_slice_nums(struct vision_ctx * ctx_vision, int max_slice_nums);

// benchmark: serial vs batched vision encoding
void omni_bench_vision(struct vision_ctx * ctx_vision, int n_threads, const char * image_path);
