#pragma once

// Standalone bounded-slot MoE executor built on llama_moe_slot_manager and the
// main repository's ggml CPU or Hexagon HTP backend. Independent of SDCPP,
// llama_model, llama_context, tokenizer, and KV cache.

#include "expert_store.h"
#include "sd_moe_abi.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mobi_moe {

enum class batch_strategy : uint8_t {
    AUTO              = 0, // full-resident / single-batch when |U| <= C, else grouped
    BATCH_CONTIGUOUS  = 1, // token-contiguous batches (requires C >= K)
    GROUPED_BY_EXPERT = 2, // group (token, rank) by logical expert (works even if C < K)
};

enum class executor_backend_kind : uint8_t {
    CPU  = 0, // main-repo ggml CPU backend (default)
    AUTO = 1, // prefer Hexagon HTP backend when available & supported, else CPU
    HTP  = 2, // require Hexagon HTP backend (fail explicitly if unavailable)
};

struct executor_options {
    uint32_t max_slots     = 16;   // C: max resident experts per layer bank (0 => full layer E)
    uint32_t max_tile_rows = 64;   // activation tile bound on T
    int32_t  n_threads     = 1;    // main-repo ggml CPU threads (keep isolated from caller pool)
    batch_strategy strategy = batch_strategy::AUTO;
    size_t   memory_budget_bytes = 0; // optional hard cap on per-layer slot arena bytes (0 => unbounded)
    executor_backend_kind backend_kind = executor_backend_kind::CPU;
    std::string backend_name;         // optional HTP device name, e.g. "HTP0"
};

struct executor_stats {
    uint64_t calls                 = 0;
    uint64_t batches               = 0;
    uint64_t slot_loads            = 0; // distinct slot fills (cache misses)
    uint64_t slot_hits             = 0;
    uint64_t expert_reads          = 0;
    uint64_t bytes_read            = 0;
    uint64_t unique_experts_sum    = 0;
    uint64_t active_pins           = 0;
    sd_moe_status_t last_status    = SD_MOE_OK;
    std::string last_error;
};

// Optional fault-injection hook for testing error/cancel recovery paths.
using fault_hook_t = std::function<sd_moe_status_t(const std::string & layer_path, int32_t logical_id, uint64_t load_index)>;

class expert_executor {
public:
    explicit expert_executor(
        std::shared_ptr<expert_store> store,
        executor_options opts = {});
    ~expert_executor();

    expert_executor(const expert_executor &) = delete;
    expert_executor & operator=(const expert_executor &) = delete;

    // sd_moe_provider_v1 entry points (session == this).
    sd_moe_status_t prepare(const sd_moe_layer_v1 * spec, uint64_t * handle_out);
    sd_moe_status_t run(const sd_moe_call_v1 * call);
    void cancel(uint64_t request_id);
    sd_moe_status_t drain(uint64_t generation);
    void release(uint64_t handle);

    // Build a C ABI function table targeting this instance.
    static sd_moe_provider_v1 make_provider_table();

    // Check known Hexagon HTP MUL_MAT_ID inner-dimension & dtype constraints
    // before building/submitting an MoE graph (prevents GGML_ASSERT aborts).
    static bool htp_supports_layer_shapes(const expert_layer_desc & desc);

    executor_stats stats() const;
    void reset_stats();
    void set_fault_hook(fault_hook_t hook);

    // Expose layer slot capacity after clamping to budget and E.
    uint32_t effective_slots(uint64_t handle) const;

    // Integer-only cross-runtime residency reporting (no backend pointers leaked).
    uint64_t reported_arena_bytes() const;
    executor_backend_kind active_backend_kind(uint64_t handle) const;

private:
    struct layer_state;

    std::shared_ptr<expert_store> store_;
    executor_options opts_;

    mutable std::mutex mutex_;
    std::condition_variable run_cv_;
    uint64_t next_handle_ = 1;
    std::unordered_map<uint64_t, std::shared_ptr<layer_state>> layers_;
    std::unordered_map<uint64_t, std::atomic<bool>> cancelled_requests_;
    std::mutex active_req_mutex_;
    uint64_t active_inflight_ = 0;

    mutable std::mutex stats_mutex_;
    executor_stats stats_;
    fault_hook_t fault_hook_;

    sd_moe_status_t fail_locked(sd_moe_status_t st, const std::string & msg);
    bool is_cancelled(uint64_t request_id);
    sd_moe_status_t run_layer_impl(
        layer_state & st,
        const sd_moe_call_v1 & call,
        const std::vector<int32_t> & unique_u);
    sd_moe_status_t run_batch_ggml(
        layer_state & st,
        const int32_t * slot_ids,   // [rows]
        const float   * x_rows,     // [H, rows]
        float         * y_rows,     // [H, rows]
        int64_t rows);
};

} // namespace mobi_moe
