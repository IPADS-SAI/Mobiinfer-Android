#pragma once

#include <nlohmann/json.hpp>

#include <cstring>
#include <exception>
#include <typeinfo>

namespace mobiinfer {

// When a shared library hides internal C++ symbols (-fvisibility=hidden +
// linker version script), its local nlohmann::json::exception type_info is not
// merged with exceptions thrown across another DSO (e.g. libllama-common.so)
// under Android libc++abi (pointer-only type_info equality). Match by exact
// runtime type_info name so cross-DSO nlohmann::json errors keep HTTP 400
// classification without re-exporting nlohmann RTTI or inspecting e.what().
inline bool is_nlohmann_json_exception(const std::exception & e) noexcept {
    const char * actual = typeid(e).name();
    if (!actual) {
        return false;
    }
    const char * const expected_names[] = {
        typeid(nlohmann::json::exception).name(),
        typeid(nlohmann::json::parse_error).name(),
        typeid(nlohmann::json::invalid_iterator).name(),
        typeid(nlohmann::json::type_error).name(),
        typeid(nlohmann::json::out_of_range).name(),
        typeid(nlohmann::json::other_error).name(),
    };
    for (const char * expected : expected_names) {
        if (expected && std::strcmp(actual, expected) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace mobiinfer
