#pragma once

#include "arg.h"

#include <array>
#include <string>
#include <vector>

namespace common_arg_internal {

inline constexpr std::array<enum llama_example, 3> k_mmproj_examples = {
    LLAMA_EXAMPLE_MTMD,
    LLAMA_EXAMPLE_SERVER,
    LLAMA_EXAMPLE_CLI,
};

void add_opt(common_params_context & ctx_arg, common_arg arg);

std::string read_file(const std::string & fname);
std::vector<std::string> parse_csv_row(const std::string & input);
ggml_type kv_cache_type_from_str(const std::string & s);
std::string get_all_kv_cache_types();
std::vector<ggml_backend_dev_t> parse_device_list(const std::string & value);
void parse_tensor_buffer_overrides(const std::string & value, std::vector<llama_model_tensor_buft_override> & overrides);
void add_rpc_devices(const std::string & servers);

void register_sampling_options(common_params_context & ctx_arg);
void register_model_and_device_options(common_params_context & ctx_arg);
void register_server_and_chat_options(common_params_context & ctx_arg);
void register_speculative_options(common_params_context & ctx_arg);
void register_tools_and_preset_options(common_params_context & ctx_arg);

} // namespace common_arg_internal
