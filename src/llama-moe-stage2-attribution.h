#pragma once

#include <cstddef>

namespace llama_moe {

// Ordered exactly as the graph gates, then layer_dsp_stage2_eligible.
// "engaged" means selected while building a graph, not executed on DSP.
enum class stage2_reason : size_t {
    no_slots,
    prefill_overlap,
    graph_no_window,
    split_experts,
    cropped_rows,
    stage1,
    no_runtime,
    no_env,
    no_window,
    was_not_window,
    shared_cache,
    direct_buft,
    matmul_split,
    no_tables,
    max_ids,
    rows,
    invalid_layer,
    disabled_layer,
    slab_released,
    floor,
    table,
    hit_log,
    desc_magic,
    runtime_ctx,
    cold_streak,
    engaged,
    count,
};

inline const char * stage2_reason_name(stage2_reason reason) {
    static constexpr const char * names[] = {
        "no_slots", "prefill_overlap", "graph_no_window", "split_experts",
        "cropped_rows", "stage1", "no_runtime", "no_env",
        "no_window", "was_not_window", "shared_cache", "direct_buft",
        "matmul_split", "no_tables", "max_ids", "rows",
        "invalid_layer", "disabled_layer", "slab_released", "floor",
        "table", "hit_log", "desc_magic", "runtime_ctx",
        "cold_streak", "engaged"
    };
    static_assert(sizeof(names) / sizeof(names[0]) == (size_t) stage2_reason::count, "reason names");
    return names[(size_t) reason];
}

// Pure first-failure policy for a read-only predicate accessor. Lazy evaluation
// preserves short-circuiting: never inspect a layer before validating its index,
// or count backed slots before the cheaper global gates have passed.
template<class Passes>
stage2_reason stage2_first_failure(Passes passes, stage2_reason first = stage2_reason::no_slots) {
    for (size_t i = (size_t) first; i < (size_t) stage2_reason::engaged; ++i) {
        const auto reason = (stage2_reason) i;
        if (!passes(reason)) {
            return reason;
        }
    }
    return stage2_reason::engaged;
}

} // namespace llama_moe
