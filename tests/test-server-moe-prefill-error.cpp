#include "llama-moe-prefill-error.h"
#include "server-task.h"

#include <cstdio>

int main() {
    const auto prepare = format_decode_failure(-2, 128, true, false);
    const auto execute = format_decode_failure(-3, 4, false, true);
    if (prepare != "Decode preparation failed (memory or backend synchronization) (llama_decode=-2, batch_tokens=128, embeddings=1, any_slot_spec_verify=0)." ||
            execute != "Execution or state commit failed (llama_decode=-3, batch_tokens=4, embeddings=0, any_slot_spec_verify=1)." ||
            format_decode_failure(-9, 1, false, false).find("Compute error (llama_decode=-9,") != 0 ||
            format_error_response(execute, ERROR_TYPE_SERVER).at("code") != 500) {
        return 1;
    }
    const auto message = "layer 0: " + llama_moe_prefill_allocation_failure::describe(0, 1, 108);
    const auto failure = llama_parse_moe_prefill_error(message);
    if (failure.layer != 0 || failure.group != 1 || failure.required_slots != 108 ||
            llama_parse_moe_prefill_error(message + " /private/path").required_slots ||
            llama_parse_moe_prefill_error("layer 2: unrelated error").required_slots ||
            llama_parse_moe_prefill_error("layer 0: " + llama_moe_prefill_allocation_failure::describe(1, 1, 2)).required_slots ||
            llama_get_moe_prefill_error(nullptr).required_slots) {
        std::fprintf(stderr, "prefill diagnostic classification failed\n");
        return 1;
    }
    server_task_result_error error;
    error.err_type = ERROR_TYPE_MOE_PREFILL_ALLOCATION;
    error.prefill_error = failure;
    const auto data = error.to_json();
    if (data.at("type") != "moe_prefill_allocation_error" || data.at("code") != 503 ||
            data.at("layer") != 0 || data.at("group") != 1 || data.at("required_slots") != 108) {
        return 1;
    }
    const llama_moe_prefill_error memory = {0, 1, 108, 1043, 1024, 56};
    error.prefill_error = llama_parse_moe_prefill_error(
        "layer 0: " + llama_moe_prefill_allocation_failure::describe(0, 1, 108, memory));
    const auto pressure = error.to_json();
    if (data.contains("available_mib") || pressure.at("available_mib") != 1043 ||
            pressure.at("reserve_mib") != 1024 || pressure.at("chunk_mib") != 56) {
        return 1;
    }
    error.err_type = ERROR_TYPE_SERVER;
    const auto other = error.to_json();
    return other.at("code") == 500 && !other.contains("required_slots") ? 0 : 1;
}
