#pragma once

#include <cstddef>
#include <cstdint>
#include "llama_shared_bridge.h"
#include "src/llama-kv-snapshot-store.h"

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class llama_kv_snapshot_store;
namespace mobiinfer {
class LocalApiKeyVerifier;
}

// One restored conversation turn: role is "system" / "user" / "assistant";
// images are raw encoded bytes (png/jpeg) attached to a user turn, in the
// order their media markers appear in text.
struct RestoreTurn {
    std::string role;
    std::string text;
    std::vector<std::vector<uint8_t>> images;
};

// Observable MoE window state (dynamic-window width/backing) and the result
// of one pressure step. Kept POD so the JNI layer can log it directly.
struct MoeWindowStats {
    bool     has_context = false;
    bool     dynamic_window_env = false;
    bool     mmproj_loaded = false;
    int32_t  context_size = 0;
    int32_t  startup_budget_mb = 0; // MoE planner input after startup limits, in decimal MB.
    std::string active_draft_family;
    int32_t  width = 0;
    size_t   window_bytes = 0;
    size_t   full_bytes = 0;
    size_t   pool_bytes = 0;
    uint64_t generation = 0;
    int64_t  unique_experts = 0;
    int64_t  miss_experts = 0;
    // Three-tier KV-First pressure ladder & Flash KV streamer observability
    int32_t  pressure_tier = 0;
    int32_t  kv_offload_mode = 0;
    uint64_t kv_trimmed_bytes = 0;
    uint64_t kv_offloaded_bytes = 0;
    uint64_t last_kv_trimmed_bytes = 0;
    uint64_t last_kv_offloaded_bytes = 0;
    uint64_t last_moe_freed_bytes = 0;
    uint64_t last_step_us = 0;
    int32_t  moe_slots_cur = 0;
    int32_t  moe_slots_max = 0;
    uint64_t streamer_prefetch_io_us = 0;
    uint64_t streamer_acquire_stall_us = 0;
    uint64_t streamer_qsa_gather_us = 0;
    uint64_t streamer_bytes_read = 0;
    uint64_t streamer_prefetch_reqs = 0;
    uint64_t streamer_qsa_gather_calls = 0;
};

struct MoePressureOutcome {
    bool           executed = false;   // llama_moe_pressure_step actually ran on worker owner
    bool           busy = false;       // worker did not complete within timeout or completion active
    int64_t        delta_bytes = 0;    // >0 released, <0 allocated, 0 no action
    MoeWindowStats stats{};            // post-step stats captured on sole owner thread
};

// Real-time prompt prefill progress emitted between prompt batches.
struct PrefillProgress {
    int32_t processed = 0;  // total prompt tokens evaluated so far (incl. cached prefix)
    int32_t total     = 0;  // total prompt tokens in this request
    int32_t cache     = 0;  // prompt tokens reused from KV cache
    int64_t time_ms   = 0;  // elapsed prompt processing time in ms
};

using PrefillProgressCallback = std::function<void(const PrefillProgress &)>;

// Backend & load-mode hints used when MoeRuntime hosts a dense GGUF
// (empty `experts` directory, #292 PR-C). Ignored for MoE bundles.
struct DenseRuntimeOptions {
    std::string backend_code = "hexagon"; // "hexagon", "vulkan", or "cpu"
    int32_t     n_gpu_layers = 99;
    bool        no_host      = false;
    bool        pure_mmap    = false;
    bool        tight_vmem   = false;
};

// In-process CLI core: owns target/draft contexts, media history, streaming
// requests, the worker loop, and an optional OpenAI HTTP API (loopback by
// default, with opt-in LAN binding on 0.0.0.0).
class MoeRuntime {
public:
    static constexpr int kLocalApiMinPort = 1024;
    static constexpr int kLocalApiMaxPort = 65535;
    static constexpr int kLocalApiDefaultPort = 8080;
    static constexpr const char * kLocalApiLoopbackHost = "127.0.0.1";
    static constexpr const char * kLocalApiLanHost      = "0.0.0.0";
    static bool isValidLocalApiBindHost(const std::string & host) {
        return host == kLocalApiLoopbackHost || host == kLocalApiLanHost;
    }

    MoeRuntime(const std::string & model, const std::string & experts, int memory_budget_mb = 6000,
               int context_size = 4096, int image_min_tokens = -1, int image_max_tokens = -1,
               bool elastic_resize = false, DenseRuntimeOptions dense_opts = {});
    ~MoeRuntime();
    void setVisionPath(const std::string & path);
    void setSessionKvSnapshotStore(
            std::shared_ptr<llama_kv_snapshot_store> store,
            std::shared_ptr<std::atomic<bool>>       enabled_flag,
            uint32_t                                 min_tokens = k_llama_kv_snapshot_default_min_tokens);
    void invalidateKvSnapPreload();
    bool start();
    // Starts the OpenAI-compatible HTTP server sharing the loaded server_context.
    // Defaults to loopback-only (127.0.0.1); bind_host is strictly restricted to
    // "127.0.0.1" or "0.0.0.0". Returns bound port (>0) on success, -2 if port
    // is outside [kLocalApiMinPort, kLocalApiMaxPort], -3 if bind_host is invalid,
    // or 0 on bind/start failure.
    int startLocalApi(int port, const mobiinfer::LocalApiKeyVerifier & key_verifier);
    int startLocalApi(int port, const mobiinfer::LocalApiKeyVerifier & key_verifier, const std::string & bind_host);
    // Atomically stops only the HTTP listener (preserving server_context, MoE
    // weights, and KV cache untouched in RAM) and re-binds the requested
    // (bind_host, port, api_key).
    int rebindLocalApi(const std::string & bind_host, int port, const mobiinfer::LocalApiKeyVerifier & key_verifier);
    int localApiPort() const;
    std::string localApiBindHost() const;
    std::string localApiInternalToken() const;
    std::string localApiTelemetryJson(int64_t mem_available_mb = -1) const;
    void resetLocalApiTelemetry();
    void stopLocalApi();
    const std::string & modelPath() const;
    const std::string & backendCode() const;
    bool isBorrowed() const;
    bool acquireBorrowedLlm(mobiinfer::BorrowedLlmHandles & out, int32_t sidecar_headroom_mb = 1800);
    void releaseBorrowedLlm();
    std::string chatTemplate() const;
    std::string lastError() const;
    void setThinking(bool enabled);
    void setSamplingTemperature(float temp);
    bool setResidualProjection(const std::string & path, float scale);
    bool setImageTokenLimits(int min_tokens, int max_tokens);
    bool setImageMaxSliceNums(int max_slice_nums);
    void setSystemPrompt(const std::string & text);
    void addImage(const uint8_t * data, size_t size);
    void submit(const std::string & text, int n_predict);
    std::string next(bool & done, const PrefillProgressCallback & on_progress = {});
    void cancel();
    void reset();
    // Replace the in-memory chat history (used when the user switches back to
    // a saved conversation). Does not prefill immediately: the KV prefix is
    // rebuilt by the next submit(), which the flag below forces to start from
    // scratch so the restored turns are actually evaluated.
    void restore(const std::vector<RestoreTurn> & turns);
    void resetPerformanceStats();
    std::array<double, 5> performanceStats() const;
    std::string lastRequestDiagnosticsJson() const;
    bool contextTruncated() const;
    // Submit a pressure step to the sole context owner (impl->worker) via
    // server_context::wakeup() and wait boundedly for completion. Never touches
    // ctx_tgt directly from the caller thread. Returns immediately (no-op) when
    // no elastic mode (dynamic_window / baseless_pool / chunk_paging) is active.
    MoePressureOutcome pressureStep(int32_t low_mb, int32_t high_mb, int32_t need_mb,
                                    int32_t cooldown_ms, int64_t requested_at_ms = 0);
    MoeWindowStats moeWindowStats() const;
    std::string moeWindowStatsJson() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

using MiniCPM47Runtime = MoeRuntime;
