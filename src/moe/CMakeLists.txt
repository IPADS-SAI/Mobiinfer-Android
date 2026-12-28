add_library(mobi_moe_runtime STATIC
    expert_store.cpp
    expert_store.h
    expert_executor.cpp
    expert_executor.h
    sd_moe_abi.h
)

target_compile_features(mobi_moe_runtime PUBLIC cxx_std_17)
target_include_directories(mobi_moe_runtime
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_CURRENT_SOURCE_DIR}/../../vendor
)
target_link_libraries(mobi_moe_runtime PUBLIC ggml)
set_target_properties(mobi_moe_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
