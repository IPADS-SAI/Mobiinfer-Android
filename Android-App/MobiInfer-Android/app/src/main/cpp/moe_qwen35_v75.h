#pragma once

#include "moe_memory.h"
#include "include/llama.h"

#include <nlohmann/json.hpp>
#include <string_view>

namespace mobiinfer {

// Both LES models use the same GGUF filename. Match the 35B-A3B header against
// the actual tiled expert pack, including the higher precision down projections.
inline int qwen35_v75_cache_slots(
        const MoeMemoryProbe & probe, uint32_t file_type, const nlohmann::json & entries,
        std::string_view soc, int htp_arch, int n_htp) {
    if (!probe.low_vmem || htp_arch != 75 || n_htp != 1 || soc != "SM8650" ||
        ram_tier_from_bytes(probe.phys_ram_bytes) != RamTier::RAM_16G ||
        probe.n_active_layers != 40 || probe.n_expert != 256 || probe.n_expert_used != 8 ||
        !entries.is_array() || (entries.size() != 120 && entries.size() != 123)) {
        return 0;
    }
    const bool q2 = file_type == LLAMA_FTYPE_MOSTLY_Q2_K;
    if (!q2 && file_type != LLAMA_FTYPE_MOSTLY_Q4_K_M) {
        return 0;
    }
    // Physical tiled strides include alignment padding absent from the source GGUF.
    const int64_t layer_bytes = (q2 ? 296LL : 512LL) * 1024 * 1024;
    if (probe.layer0_bytes != layer_bytes || probe.total_expert_bytes != 40 * layer_bytes) {
        return 0;
    }
    bool seen[41][3] = {}; // Optional trailing MTP block is excluded from the active window.
    try {
        for (const auto & item : entries) {
            const auto & family = item.at("tensor_family");
            const int index = family == "ffn_gate_exps" ? 0 : family == "ffn_up_exps" ? 1 :
                              family == "ffn_down_exps" ? 2 : -1;
            const auto layer = item.at("layer").get<size_t>();
            if (index < 0 || layer >= entries.size() / 3 || seen[layer][index]) {
                return 0;
            }
            seen[layer][index] = true;
            const char * type = index == 2 ? (q2 ? "Q3_K" : "Q5_K") : (q2 ? "Q2_K" : "Q4_K");
            if (item.at("quant_type") != type) {
                return 0;
            }
        }
    } catch (const nlohmann::json::exception &) {
        return 0;
    }
    return q2 ? 24 : 12;
}

} // namespace mobiinfer
