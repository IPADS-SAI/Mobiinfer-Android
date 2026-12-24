#pragma once

#include "llama.h"
#include <cstdio>
#include <string>
#include <stdexcept>

struct llama_moe_prefill_allocation_failure : std::runtime_error {
    llama_moe_prefill_allocation_failure(size_t layer, int group, int slots)
        : std::runtime_error(describe(layer, group, slots)) {}

    static std::string describe(size_t layer, int group, int slots) {
        return "shared-pf-pool: failed to allocate delta chunks for layer " + std::to_string(layer) +
               " group " + std::to_string(group) + " (need " + std::to_string(slots) + " slots)";
    }
};

// Worker and main-thread prefill failures already cross the bank boundary as
// text. Only project this exact internal diagnostic, never arbitrary backend
// messages (which can contain paths or request data), into the server API.
inline llama_moe_prefill_error llama_parse_moe_prefill_error(const std::string & message) {
    int callback_layer, layer, group, slots;
    if (std::sscanf(message.c_str(),
            "layer %9d: shared-pf-pool: failed to allocate delta chunks for layer %9d group %9d (need %9d slots)",
            &callback_layer, &layer, &group, &slots) == 4 &&
            callback_layer == layer && layer >= 0 && group >= 0 && slots > 0 &&
            message == "layer " + std::to_string(layer) + ": " +
                       llama_moe_prefill_allocation_failure::describe(layer, group, slots)) {
        return {layer, group, slots};
    }
    return {};
}
