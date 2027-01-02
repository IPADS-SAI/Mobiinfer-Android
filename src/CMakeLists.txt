llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES CONFIGURE_DEPENDS "models/*.cpp")

add_library(llama
            ../include/llama.h
            llama.cpp
            llama-adapter.cpp
            llama-arch.cpp
            llama-batch.cpp
            llama-chat.cpp
            llama-context.cpp
            llama-context-internal.h
            llama-context-graph.cpp
            llama-context-output.cpp
            llama-context-state.cpp
            llama-context-moe.cpp
            llama-context-api.cpp
            llama-cparams.cpp
            llama-grammar.cpp
            llama-graph.cpp
            llama-hparams.cpp
            llama-impl.cpp
            llama-io.cpp
            llama-kv-cache.cpp
            llama-kv-cache-internal.h
            llama-kv-cache-seq.cpp
            llama-kv-cache-graph.cpp
            llama-kv-cache-state.cpp
            llama-kv-cache-stream.cpp
            llama-kv-cache-iswa.cpp
            llama-kv-cache-dsa.cpp
            llama-kv-block-index.cpp
            llama-kv-block-index.h
            llama-kv-snapshot-store.cpp
            llama-kv-snapshot-store.h
            llama-memory.cpp
            llama-memory-hybrid.cpp
            llama-memory-hybrid-iswa.cpp
            llama-memory-hybrid-idx.cpp
            llama-memory-recurrent.cpp
            llama-mmap.cpp
            llama-moe-bindings.h
            llama-moe-compute.h
            llama-moe-env.cpp
            llama-moe-env.h
            llama-moe-expert-roles.inc
            llama-moe-experts.cpp
            llama-moe-experts.h
            llama-moe-hot-cache.h
            llama-moe-layout.h
            llama-moe-model-spec.h
            llama-moe-plan.h
            llama-moe-route.h
            llama-moe-step.h
            llama-moe-chunk-pager.cpp
            llama-moe-chunk-pager.h
            llama-moe-slot.cpp
            llama-moe-slot.h
            llama-moe-slot-detail.h
            llama-moe-slot-impl.h
            llama-moe-slot-io.cpp
            llama-moe-slot-io-wave.cpp
            llama-moe-slot-arena.cpp
            llama-moe-slot-arena-resize.cpp
            llama-moe-slot-pool.cpp
            llama-moe-slot-pool-pager.cpp
            llama-moe-slot-pf-delta.cpp
            llama-moe-slot-pressure.cpp
            llama-moe-slot-prefill.cpp
            llama-moe-slot-cache.cpp
            llama-moe-slot-dsp.cpp
            llama-moe-slot-prefetch.cpp
            llama-moe-slot-process.cpp
            llama-moe-slot-decode.cpp
            llama-moe-slot-prefill-exec.cpp
            llama-moe-slot-lookahead.cpp
            llama-moe-slot-step.cpp
            llama-model-loader.cpp
            llama-model-saver.cpp
            llama-model.cpp
            llama-quant.cpp
            llama-qwen4-kv-streamer.cpp
            llama-qwen4-kv-streamer.h
            llama-residual-proj.cpp
            llama-residual-proj.h
            llama-sampler.cpp
            llama-thread-affinity.h
            llama-vocab.cpp
            unicode-data.cpp
            unicode.cpp
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_INSTALL_VERSION}
    SOVERSION 0
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
)

target_include_directories(llama PRIVATE .)
target_include_directories(llama PRIVATE ../vendor)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

target_link_libraries(llama PUBLIC ggml)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
