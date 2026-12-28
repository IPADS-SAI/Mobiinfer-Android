#pragma once

#include "moe_memory.h"

#include <nlohmann/json.hpp>
#include <climits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace mobiinfer {

// Qwen3-MoE has no paged or elastic expert window. The slider is an
// upper bound on memory we can back at load time.
// Unlike a growable window we cannot fall back to the planner floor if
// doing so would spend the system reserve.
inline int qwen3_static_budget_mb(int requested_mb, int64_t available_mib, int64_t phys_bytes) {
    if (available_mib < 0) {
        return std::min(requested_mb, kMoeMinBudgetMb);
    }
    const bool tier16 = phys_bytes >= static_cast<int64_t>(kRamTier16GbBytes) &&
                        phys_bytes < static_cast<int64_t>(kRamTier24GbBytes);
    const int64_t usable_mib = std::max<int64_t>(0, available_mib - (tier16 ? 1800 : 2560));
    if (usable_mib >= requested_mb) return requested_mb;
    return (int) std::min<int64_t>(requested_mb, usable_mib * 1048576 / 1000000);
}

// HTP frees are not always reflected in MemAvailable when unload returns.
// Only wait on a recent teardown that is still limiting the window. Never
// credit the previous allocation or extend the deadline on a busy system.
inline int qwen3_release_poll_ms(int64_t elapsed_ms, int requested_mb, int budget_mb) {
    constexpr int grace_ms = 500;
    if (elapsed_ms < 0 || elapsed_ms >= grace_ms || budget_mb >= requested_mb) return 0;
    return std::min(25, grace_ms - (int) elapsed_ms);
}

using pack_expert_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);

// The split Q4_K_M bundle has both Q4_K and Q6_K down projections.
// Each device holds a separate prefill bank per physical tensor group.
// Ask the same backend packer used by the slot loader for the tiled stride.
// Never publish a partial layout for an older or incomplete manifest.
inline llama_moe::expert_layout qwen3_static_layout(
        const MoeMemoryProbe & probe, const nlohmann::json & entries,
        ggml_backend_dev_t first, ggml_backend_dev_t second, pack_expert_fn pack) {
    const int layers = probe.n_active_layers;
    if (!pack || !first || !entries.is_array() || layers <= 0 || layers == INT_MAX ||
        probe.n_expert <= 0 || entries.size() != 3u * (size_t) layers) {
        return {};
    }
    const std::vector<float> splits = second ? std::vector<float>{0.5f, 1.f} : std::vector<float>{1.f};
    llama_moe::expert_layout layout;
    std::set<std::pair<int, int>> seen;
    const auto number = [](const nlohmann::json & value) -> int64_t {
        if (!value.is_number_integer() || value < 0 || value > INT64_MAX) return -1;
        return value.get<int64_t>();
    };
    try {
        for (const auto & item : entries) {
            const int64_t layer = number(item.at("layer"));
            if (layer < 0 || layer >= layers) return {};
            const int il = (int) layer;
            const auto & name = item.at("tensor_family");
            const int family = name == "ffn_gate_exps" ? 0 : name == "ffn_up_exps" ? 1 : name == "ffn_down_exps" ? 2 : -1;
            if (family < 0 || !seen.emplace(il, family).second) return {};
            const auto & quant = item.at("quant_type");
            const auto type = quant == "Q4_K" ? GGML_TYPE_Q4_K : quant == "Q6_K" ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
            if (type == GGML_TYPE_COUNT) return {};
            const auto & shape = item.at("shape");
            if (!shape.is_array() || shape.size() != 3 || number(shape[2]) != probe.n_expert) return {};
            const int64_t ne0 = number(shape[0]);
            const int64_t ne1 = number(shape[1]);
            const int64_t raw = number(item.at("bytes_per_expert"));
            if (raw <= 0 || raw > probe.total_expert_bytes / probe.n_expert ||
                ne0 <= 0 || ne1 <= 0 || ne0 > INT_MAX || ne1 > INT_MAX || ne0 * ne1 / 2 > raw) return {};
            const size_t tiled = pack(nullptr, nullptr, type, ne0, ne1);
            if (!tiled) return {};
            // Layer splitting in llama-model includes the output layer.
            const int device = llama_moe::layer_device_index(il, layers + 1, splits);
            layout.add(il, {family, device == 0 ? first : second, type, ne0, ne1, false, (size_t) raw, tiled, 1});
        }
    } catch (const nlohmann::json::exception &) {
        return {};
    }
    if (probe.total_expert_bytes % probe.n_expert != 0 ||
        layout.slot_bytes != probe.total_expert_bytes / probe.n_expert) return {};
    layout.finish();
    return layout;
}

// The top-k floor and explicit runtime overrides can both exceed the
// solved window. Check the final physical configuration before loading.
inline bool qwen3_static_fits(const MoeMemoryProbe & probe, const MoeMemoryPlan & plan,
                              int width, int bank, int banks) {
    if (width <= 0 || bank <= 0 || banks <= 0) return false;
    // Legacy manifests only have a full-bank estimate. Keep that estimate
    // even if layer 0 was absent and the planner used an average instead.
    if (probe.layout.groups.empty() && bank > plan.bank) return false;
    const int64_t prefill = probe.layout.groups.empty()
        ? moe_byte_product(plan.bank_bytes / plan.prefill_banks, banks)
        : probe.layout.bank_bytes(moe_byte_product(bank, banks));
    const int64_t fixed = moe_byte_sum(plan.fixed_bytes - plan.bank_bytes, prefill);
    return moe_byte_sum(fixed, moe_byte_product(width, plan.slot_bytes)) <=
        (int64_t) probe.budget_mb * 1000000;
}

} // namespace mobiinfer
