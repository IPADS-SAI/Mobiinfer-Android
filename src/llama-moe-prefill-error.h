#pragma once

#include "llama.h"
#include <cstdio>
#include <string>
#include <stdexcept>

struct llama_moe_prefill_allocation_failure : std::runtime_error {
    llama_moe_prefill_allocation_failure(size_t layer, int group, int slots, const llama_moe_prefill_error & memory)
        : std::runtime_error(describe(layer, group, slots, memory)) {}

    static std::string describe(size_t layer, int group, int slots, const llama_moe_prefill_error & memory = {}) {
        std::string description = "shared-pf-pool: failed to allocate delta chunks for layer " + std::to_string(layer) +
               " group " + std::to_string(group) + " (need " + std::to_string(slots) + " slots)";
        if (memory.reserve_mib > 0) {
            description += " available_mib=" + std::to_string(memory.available_mib) +
                           " reserve_mib=" + std::to_string(memory.reserve_mib) +
                           " chunk_mib=" + std::to_string(memory.chunk_mib);
        }
        return description;
    }
};

// Worker and main-thread prefill failures already cross the bank boundary as
// text. Only project this exact internal diagnostic, never arbitrary backend
// messages (which can contain paths or request data), into the server API.
inline llama_moe_prefill_error llama_parse_moe_prefill_error(const std::string & message) {
    int callback_layer;
    llama_moe_prefill_error result{};
    const int fields = std::sscanf(message.c_str(),
            "layer %9d: shared-pf-pool: failed to allocate delta chunks for layer %9d group %9d (need %9d slots)"
            " available_mib=%9d reserve_mib=%9d chunk_mib=%9d",
            &callback_layer, &result.layer, &result.group, &result.required_slots,
            &result.available_mib, &result.reserve_mib, &result.chunk_mib);
    if ((fields == 4 || (fields == 7 && result.available_mib >= 0 && result.reserve_mib > 0 && result.chunk_mib > 0)) &&
            callback_layer == result.layer && result.layer >= 0 && result.group >= 0 && result.required_slots > 0 &&
            message == "layer " + std::to_string(result.layer) + ": " +
                       llama_moe_prefill_allocation_failure::describe(result.layer, result.group, result.required_slots, result)) {
        return result;
    }
    return {};
}
