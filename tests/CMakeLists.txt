llama_add_compile_flags()

function(llama_build source)
    set(TEST_SOURCES ${source} ${ARGN})

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_link_libraries(${TEST_TARGET} PRIVATE llama llama-common)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS} get-model.cpp)

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE llama-common)

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge          ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm      ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4           ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt               ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-sampling.cpp)
    llama_build_and_test(test-reasoning-budget.cpp)
    llama_build_and_test(test-grammar-parser.cpp)
    llama_build_and_test(test-grammar-integration.cpp)
    llama_build_and_test(test-llama-grammar.cpp)
    llama_build_and_test(test-grammar-lazy-guard.cpp)
    target_link_libraries(test-grammar-lazy-guard PRIVATE llama)
    llama_build_and_test(test-kv-shift-magnitude.cpp)
    target_link_libraries(test-kv-shift-magnitude PRIVATE llama)
    llama_build_and_test(test-kv-shift-quant.cpp)
    target_link_libraries(test-kv-shift-quant PRIVATE llama)
    llama_build_and_test(test-kv-seq-div-cp.cpp)
    target_link_libraries(test-kv-seq-div-cp PRIVATE llama)
    llama_build_and_test(test-chat.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
        llama_build_and_test(test-json-schema-to-grammar.cpp   WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        target_include_directories(test-json-schema-to-grammar PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    endif()

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2     ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt       ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-llama-archs.cpp)
    if (UNIX)
        llama_build_and_test(test-qwen4-kv-offload.cpp)
        llama_build_and_test(test-qwen4-kv-pressure-ladder.cpp)
        set_tests_properties(test-qwen4-kv-pressure-ladder PROPERTIES RUN_SERIAL TRUE)
        llama_build_and_test(test-qwen35-q80-paged-kv.cpp)
    endif()
    llama_build_and_test(test-kv-cells.cpp)
    llama_build_and_test(test-turboquant.cpp)
    set_tests_properties(test-turboquant PROPERTIES TIMEOUT 120)
    llama_build_and_test(test-kv-block-index.cpp)
    set_tests_properties(test-kv-block-index PROPERTIES TIMEOUT 120)
    llama_build_and_test(test-kv-kq-mask-fastpath.cpp)
    set_tests_properties(test-kv-kq-mask-fastpath PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-kv-snapshot-store.cpp)
    set_tests_properties(test-kv-snapshot-store PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-paged-kv-cache.cpp)
    llama_build_and_test(test-dflash-swa-sink.cpp)
    target_include_directories(test-dflash-swa-sink PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
    set_tests_properties(test-dflash-swa-sink PROPERTIES TIMEOUT 180)
    llama_build_and_test(test-dspine-clsm-dflash.cpp)
    set_tests_properties(test-dspine-clsm-dflash PROPERTIES TIMEOUT 600)
    llama_build_and_test(test-dspine-bm-sparse.cpp)
    set_tests_properties(test-dspine-bm-sparse PROPERTIES TIMEOUT 120)
    llama_build_and_test(test-dspine-minitail-cache.cpp)
    set_tests_properties(test-dspine-minitail-cache PROPERTIES TIMEOUT 360)
    llama_build_and_test(test-dspine-attn-rot.cpp)
    set_tests_properties(test-dspine-attn-rot PROPERTIES TIMEOUT 300)

    # Fast production-path contract tests.  They intentionally stay independent
    # of model files so ASan and UBSan can run them in seconds.
    add_executable(test-dspine-fast-asan test-dspine-fast-asan.cpp)
    target_compile_features(test-dspine-fast-asan PRIVATE cxx_std_17)
    target_include_directories(test-dspine-fast-asan PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../common)
    target_link_libraries(test-dspine-fast-asan PRIVATE llama llama-common)
    llama_test(test-dspine-fast-asan)
    set_tests_properties(test-dspine-fast-asan PROPERTIES TIMEOUT 30)

    if (UNIX)
        add_executable(test-qwen4-kv-fast-asan test-qwen4-kv-fast-asan.cpp)
        target_compile_features(test-qwen4-kv-fast-asan PRIVATE cxx_std_17)
        target_include_directories(test-qwen4-kv-fast-asan PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../src)
        target_link_libraries(test-qwen4-kv-fast-asan PRIVATE llama llama-common)
        llama_test(test-qwen4-kv-fast-asan)
        set_tests_properties(test-qwen4-kv-fast-asan PROPERTIES TIMEOUT 30)
    endif()

    if (LLAMA_BUILD_SERVER)
        add_executable(test-http-url test-http-url.cpp)
        target_compile_features(test-http-url PRIVATE cxx_std_17)
        target_include_directories(test-http-url PRIVATE ../common ../vendor)
        target_link_libraries(test-http-url PRIVATE cpp-httplib)
        llama_test(test-http-url)

        add_executable(test-server-moe-prefill-error test-server-moe-prefill-error.cpp)
        target_include_directories(test-server-moe-prefill-error PRIVATE ../tools/server ../src)
        target_link_libraries(test-server-moe-prefill-error PRIVATE server-context llama llama-common)
        llama_test(test-server-moe-prefill-error)

        add_executable(test-server-paged-kv test-server-paged-kv.cpp)
        target_include_directories(test-server-paged-kv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-paged-kv PRIVATE server-context llama llama-common)
        llama_test(test-server-paged-kv)
        set_tests_properties(test-server-paged-kv PROPERTIES TIMEOUT 60)

        add_executable(test-server-anthropic test-server-anthropic.cpp)
        target_include_directories(test-server-anthropic PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-anthropic PRIVATE server-context llama llama-common)
        llama_test(test-server-anthropic WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        set_tests_properties(test-server-anthropic PROPERTIES TIMEOUT 30)

        add_executable(test-server-thermal-guard test-server-thermal-guard.cpp)
        target_include_directories(test-server-thermal-guard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-thermal-guard PRIVATE server-context llama llama-common Threads::Threads)
        llama_test(test-server-thermal-guard)
        set_tests_properties(test-server-thermal-guard PROPERTIES TIMEOUT 30)

        add_executable(test-server-sampler-history test-server-sampler-history.cpp)
        target_include_directories(test-server-sampler-history PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-sampler-history PRIVATE server-context llama llama-common)
        llama_test(test-server-sampler-history)
        set_tests_properties(test-server-sampler-history PROPERTIES TIMEOUT 30)

        add_executable(test-server-kv-snapshot test-server-kv-snapshot.cpp)
        target_include_directories(test-server-kv-snapshot PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-kv-snapshot PRIVATE server-context llama llama-common Threads::Threads)
        llama_test(test-server-kv-snapshot)
        set_tests_properties(test-server-kv-snapshot PROPERTIES TIMEOUT 60)

        add_executable(test-server-kv-snapshot-stale-weights test-server-kv-snapshot-stale-weights.cpp)
        target_include_directories(test-server-kv-snapshot-stale-weights PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-kv-snapshot-stale-weights PRIVATE server-context llama llama-common Threads::Threads)
        llama_test(test-server-kv-snapshot-stale-weights)
        set_tests_properties(test-server-kv-snapshot-stale-weights PROPERTIES TIMEOUT 60)

        add_executable(test-server-hybrid-multiturn-cache test-server-hybrid-multiturn-cache.cpp)
        target_include_directories(test-server-hybrid-multiturn-cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-hybrid-multiturn-cache PRIVATE server-context llama llama-common Threads::Threads)
        # Exercise short reads on both static and shared builds, including Android.
        target_compile_definitions(llama-common PRIVATE LLAMA_TEST_PROMPT_RESTORE)
        target_compile_definitions(test-server-hybrid-multiturn-cache PRIVATE LLAMA_TEST_PROMPT_RESTORE)
        llama_test(test-server-hybrid-multiturn-cache)
        set_tests_properties(test-server-hybrid-multiturn-cache PROPERTIES TIMEOUT 60)

        add_executable(test-server-reader-deadline test-server-reader-deadline.cpp)
        target_include_directories(test-server-reader-deadline PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
        target_link_libraries(test-server-reader-deadline PRIVATE server-context llama llama-common Threads::Threads)
        llama_test(test-server-reader-deadline)
        set_tests_properties(test-server-reader-deadline PROPERTIES TIMEOUT 60)

        add_executable(test-server-mtmd-safety test-server-mtmd-safety.cpp)
        target_compile_features(test-server-mtmd-safety PRIVATE cxx_std_17)
        target_include_directories(test-server-mtmd-safety PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
            ${CMAKE_CURRENT_SOURCE_DIR}/../tools/mtmd)
        target_link_libraries(test-server-mtmd-safety PRIVATE server-context mtmd llama llama-common Threads::Threads)
        llama_test(test-server-mtmd-safety WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        set_tests_properties(test-server-mtmd-safety PROPERTIES TIMEOUT 60)
    endif()
    llama_build_and_test(test-qwen4-128k-context.cpp)
    llama_build_and_test(test-qwen4-1m-qsa-bounds.cpp)
    target_include_directories(test-qwen4-1m-qsa-bounds PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-hexagon/htp)
    set_tests_properties(test-qwen4-1m-qsa-bounds PROPERTIES TIMEOUT 240)
    llama_build_and_test(test-qwen4-qsa-blk-cache.cpp)
    set_tests_properties(test-qwen4-qsa-blk-cache PROPERTIES TIMEOUT 240)
    llama_build_and_test(test-spec-ddtree.cpp)
    set_tests_properties(test-spec-ddtree PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-gdn-deferred-commit.cpp)
    set_tests_properties(test-gdn-deferred-commit PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-spec-adaptive-ngram.cpp)
    set_tests_properties(test-spec-adaptive-ngram PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-spec-io-adaptive.cpp)
    set_tests_properties(test-spec-io-adaptive PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-spec-draft-batch-chunking.cpp)
    set_tests_properties(test-spec-draft-batch-chunking PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-sampling-248k-fast.cpp)
    llama_build_and_test(test-dflash-fused-inject-denoise.cpp)
    target_include_directories(test-dflash-fused-inject-denoise PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    set_tests_properties(test-dflash-fused-inject-denoise PROPERTIES TIMEOUT 30)
    llama_build_and_test(test-greedy-argmax-gating.cpp)
    target_include_directories(test-greedy-argmax-gating PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
    set_tests_properties(test-greedy-argmax-gating PROPERTIES TIMEOUT 60)
    set_tests_properties(test-sampling-248k-fast PROPERTIES TIMEOUT 60)
    llama_build_and_test(test-residual-proj.cpp)
    target_include_directories(test-residual-proj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    set_tests_properties(test-residual-proj PROPERTIES TIMEOUT 60)
endif()

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp)
llama_build_and_test(test-jinja.cpp)
llama_test(test-jinja NAME test-jinja-py ARGS -py LABEL python)
llama_build_and_test(test-chat-auto-parser.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp)
llama_build_and_test(test-json-partial.cpp)
llama_build_and_test(test-log.cpp)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-json-serialization.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
)
llama_build_and_test(test-regex-partial.cpp)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "tinyllamas/stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "tinyllamas/stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${CMAKE_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

llama_build_and_test(test-thread-safety.cpp ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp)
llama_build_and_test(test-load-mode-params.cpp)
target_compile_features(test-load-mode-params PRIVATE cxx_std_17)

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-mlock-lifetime test-mlock-lifetime.cpp)
    target_include_directories(test-mlock-lifetime PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-mlock-lifetime PRIVATE llama)
    llama_test(test-mlock-lifetime)
    set_tests_properties(test-mlock-lifetime PROPERTIES SKIP_RETURN_CODE 77)
endif()

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp)
endif()
llama_build_and_test(test-gguf.cpp)
llama_build_and_test(test-backend-ops.cpp)

llama_build_and_test(test-model-load-cancel.cpp LABEL "model" ARGS "${MODEL_DEST}")
set_tests_properties(test-model-load-cancel PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-decode-shared-abort.cpp LABEL "model" ARGS "${MODEL_DEST}")
set_tests_properties(test-decode-shared-abort PROPERTIES FIXTURES_REQUIRED test-download-model)

if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING AND LLAMA_BUILD_TOOLS)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    find_program(STRACE_EXECUTABLE strace)
    if (LLAMA_SANITIZE_ADDRESS OR GGML_SANITIZE_ADDRESS OR LLAMA_SANITIZE_THREAD OR GGML_SANITIZE_THREAD)
        message(STATUS "Skipping load-mode syscall tests: sanitizers interfere with tracing and mlock")
    elseif (Python3_Interpreter_FOUND AND STRACE_EXECUTABLE)
        foreach(mode mapping locking dio)
            # The direct I/O test also compiles a client against the shared library.
            if (mode STREQUAL "dio" AND NOT BUILD_SHARED_LIBS)
                message(STATUS "Skipping test-load-mode-dio: shared libllama required")
                continue()
            endif()
            llama_test_cmd("${Python3_EXECUTABLE}" NAME test-load-mode-${mode} LABEL "model"
                ARGS "${CMAKE_CURRENT_SOURCE_DIR}/test-load-mode-${mode}.py"
                     --binary "$<TARGET_FILE:llama-completion>" --model "${MODEL_DEST}")
            set_tests_properties(test-load-mode-${mode} PROPERTIES
                FIXTURES_REQUIRED test-download-model ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER}" TIMEOUT 180)
        endforeach()
    else()
        message(STATUS "Skipping load-mode syscall tests: Python 3.8+ and strace required")
    endif()
endif()

llama_build_and_test(test-autorelease.cpp       LABEL "model")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model")

# Test for state restore with fragmented KV cache
# Requires a model, uses same args pattern as test-thread-safety
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-recurrent-state-rollback.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-recurrent-state-rollback PROPERTIES FIXTURES_REQUIRED test-download-model)

# Test state save/load functionality
llama_build_and_test(test-save-load-state.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-save-load-state PROPERTIES FIXTURES_REQUIRED test-download-model)

if (NOT GGML_BACKEND_DL)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp)
    llama_build_and_test(test-quantize-fns.cpp)
    llama_build_and_test(test-quantize-q1-0-weighted.cpp)
    llama_build_and_test(test-quantize-perf.cpp)
    llama_build_and_test(test-rope.cpp)
endif()

# libmtmd
set(LLAMA_TEST_NAME test-mtmd-c-api)
llama_build_and_test(test-mtmd-c-api.c)
target_link_libraries(${LLAMA_TEST_NAME} PRIVATE mtmd)
unset(LLAMA_TEST_NAME)

set(LLAMA_TEST_NAME test-mtmd-image-preproc)
llama_build_and_test(test-mtmd-image-preproc.cpp)
target_link_libraries(${LLAMA_TEST_NAME} PRIVATE mtmd)
unset(LLAMA_TEST_NAME)

# Reads the in-tree Qwen vocabulary, so run from the project root.
set(LLAMA_TEST_NAME test-mtmd-qwen-vl-resize)
llama_build_and_test(test-mtmd-qwen-vl-resize.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
target_include_directories(${LLAMA_TEST_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/tools/mtmd)
target_link_libraries(${LLAMA_TEST_NAME} PRIVATE mtmd)
unset(LLAMA_TEST_NAME)

set(LLAMA_TEST_NAME test-clip-graph-cache)
llama_build_and_test(test-clip-graph-cache.cpp)
target_link_libraries(${LLAMA_TEST_NAME} PRIVATE mtmd)
unset(LLAMA_TEST_NAME)

llama_build_and_test(test-mtmd-bounds.cpp)
target_link_libraries(test-mtmd-bounds PRIVATE mtmd)

if (LLAMA_BUILD_TOOLS AND NOT EMSCRIPTEN)
    # MOSS-Audio-Tokenizer (v2 / Nano) streaming 48 kHz stereo audio codec
    add_executable(test-moss-audio-codec test-moss-audio-codec.cpp)
    target_include_directories(test-moss-audio-codec PRIVATE
        ${PROJECT_SOURCE_DIR}/tools/omni/moss_tts
        ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-moss-audio-codec PRIVATE moss-audio-codec ggml)
    target_compile_features(test-moss-audio-codec PRIVATE cxx_std_17)
    llama_test(test-moss-audio-codec)
    set_tests_properties(test-moss-audio-codec PROPERTIES TIMEOUT 60)

    # MOSS-TTS Local Depth, Qwen3 skip-lm_head, runtime, templates, sampler, and parity tests
    add_executable(test-moss-tts-forward test-moss-tts-forward.cpp)
    target_include_directories(test-moss-tts-forward PRIVATE
        ${PROJECT_SOURCE_DIR}/tools/omni/moss_tts
        ${PROJECT_SOURCE_DIR}/ggml/src)
    target_link_libraries(test-moss-tts-forward PRIVATE moss-tts-runtime llama ggml)
    target_compile_features(test-moss-tts-forward PRIVATE cxx_std_17)
    llama_test(test-moss-tts-forward)
    set_tests_properties(test-moss-tts-forward PROPERTIES TIMEOUT 60)
endif()

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data LABEL "model")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp LABEL "model")
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# Use only the public C interface and the repository vocabulary fixture.
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)
target_compile_features(${TEST_TARGET} PRIVATE c_std_11)
llama_test(${TEST_TARGET} ARGS ${CMAKE_CURRENT_SOURCE_DIR}/../models/ggml-vocab-llama-spm.gguf)

llama_build_and_test(test-alloc.cpp)
target_include_directories(test-alloc PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)

llama_build(export-graph-ops.cpp)
target_include_directories(export-graph-ops PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
if (TARGET gguf-model-data)
    target_link_libraries(export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

find_package(Threads REQUIRED)

add_executable(test-omni-async-pipeline test-omni-async-pipeline.cpp)
target_compile_features(test-omni-async-pipeline PRIVATE cxx_std_17)
target_link_libraries(test-omni-async-pipeline PRIVATE Threads::Threads)
llama_test(test-omni-async-pipeline)
set_tests_properties(test-omni-async-pipeline PROPERTIES TIMEOUT 30)

# Dense request/slot lifecycle and, when linked on Linux, Vulkan disk cache integration.
add_executable(test-vulkan-pipeline test-vulkan-pipeline.cpp)
target_link_libraries(test-vulkan-pipeline PRIVATE Threads::Threads)
llama_test(test-vulkan-pipeline)
set_tests_properties(test-vulkan-pipeline PROPERTIES TIMEOUT 30)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET ggml-vulkan AND NOT GGML_BACKEND_DL)
    target_compile_features(test-vulkan-pipeline PRIVATE cxx_std_17)
    target_compile_definitions(test-vulkan-pipeline PRIVATE TEST_VULKAN_PIPELINE_CACHE)
    target_link_libraries(test-vulkan-pipeline PRIVATE ggml-vulkan ggml-base)
    set_tests_properties(test-vulkan-pipeline PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 RESOURCE_LOCK vulkan)
endif()

add_executable(test-vulkan-uma test-vulkan-uma.cpp)
target_compile_features(test-vulkan-uma PRIVATE cxx_std_17)
llama_test(test-vulkan-uma)
set_tests_properties(test-vulkan-uma PROPERTIES TIMEOUT 30)

# Exercise actual pinned transfers and dispatches only with a linked Vulkan backend.
if (TARGET ggml-vulkan AND NOT GGML_BACKEND_DL)
    add_executable(test-vulkan-uma-async test-vulkan-uma-async.cpp)
    target_compile_features(test-vulkan-uma-async PRIVATE cxx_std_17)
    target_link_libraries(test-vulkan-uma-async PRIVATE ggml-vulkan ggml-base)
    add_test(NAME test-vulkan-uma-async COMMAND test-vulkan-uma-async)
    add_test(NAME test-vulkan-uma-transfer COMMAND test-vulkan-uma-async)
    set_tests_properties(test-vulkan-uma-transfer PROPERTIES ENVIRONMENT "GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1")
    set_tests_properties(test-vulkan-uma-async test-vulkan-uma-transfer PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 120 RESOURCE_LOCK vulkan)
endif()

add_executable(test-moe-ready test-moe-ready.cpp)
target_link_libraries(test-moe-ready PRIVATE Threads::Threads)
llama_test(test-moe-ready)
set_tests_properties(test-moe-ready PROPERTIES TIMEOUT 30)

# Shared expert IO budget and exact-ticket priority inheritance; no model needed.
add_executable(test-moe-io-admission test-moe-io-admission.cpp)
target_link_libraries(test-moe-io-admission PRIVATE Threads::Threads)
llama_test(test-moe-io-admission)
set_tests_properties(test-moe-io-admission PROPERTIES TIMEOUT 30)

add_executable(test-moe-prefetch-runtime test-moe-prefetch-runtime.cpp)
target_include_directories(test-moe-prefetch-runtime PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-moe-prefetch-runtime PRIVATE llama Threads::Threads)
target_compile_features(test-moe-prefetch-runtime PRIVATE cxx_std_17)
llama_test(test-moe-prefetch-runtime)
set_tests_properties(test-moe-prefetch-runtime PROPERTIES TIMEOUT 30)

add_executable(test-moe-slot-arena-group test-moe-slot-arena-group.cpp)
target_include_directories(test-moe-slot-arena-group PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-moe-slot-arena-group PRIVATE llama Threads::Threads)
target_compile_features(test-moe-slot-arena-group PRIVATE cxx_std_17)
llama_test(test-moe-slot-arena-group)
set_tests_properties(test-moe-slot-arena-group PROPERTIES TIMEOUT 30)

add_executable(test-moe-portable test-moe-portable.cpp)
target_include_directories(test-moe-portable PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test-moe-portable PRIVATE ggml-base Threads::Threads)
target_compile_features(test-moe-portable PRIVATE cxx_std_17)
option(LLAMA_TEST_MOE_VULKAN "Compare portable MoE kernels with CPU on a local Vulkan GPU" OFF)
if (LLAMA_TEST_MOE_VULKAN)
    if (NOT TARGET ggml-cpu OR GGML_BACKEND_DL)
        message(FATAL_ERROR "LLAMA_TEST_MOE_VULKAN requires a linked ggml-cpu backend")
    endif()
    find_package(Vulkan REQUIRED)
    find_program(Vulkan_GLSLC_EXECUTABLE glslc)
    if (NOT Vulkan_GLSLC_EXECUTABLE)
        message(FATAL_ERROR "LLAMA_TEST_MOE_VULKAN requires glslc")
    endif()
    include(${PROJECT_SOURCE_DIR}/src/llama-moe-portable/vulkan/portable-vulkan.cmake)
    target_moe_vulkan(test-moe-portable)
    target_link_libraries(test-moe-portable PRIVATE ggml-cpu)
endif()
llama_test(test-moe-portable)
set_tests_properties(test-moe-portable PROPERTIES TIMEOUT 30)

add_executable(test-moe-portable-pressure test-moe-portable-pressure.cpp)
target_include_directories(test-moe-portable-pressure PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-moe-portable-pressure PRIVATE ggml-base Threads::Threads)
target_compile_features(test-moe-portable-pressure PRIVATE cxx_std_17)
if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    target_sources(test-moe-portable-pressure PRIVATE ${PROJECT_SOURCE_DIR}/src/llama-moe-portable/provider.cpp)
    target_compile_definitions(test-moe-portable-pressure PRIVATE MOBI_TEST_HAS_PROVIDER=1)
    target_link_libraries(test-moe-portable-pressure PRIVATE llama ggml-cpu)
endif()
if (LLAMA_TEST_MOE_VULKAN)
    include(${PROJECT_SOURCE_DIR}/src/llama-moe-portable/vulkan/portable-vulkan.cmake)
    target_moe_vulkan(test-moe-portable-pressure)
endif()
llama_test(test-moe-portable-pressure)
set_tests_properties(test-moe-portable-pressure PROPERTIES TIMEOUT 60)

# `LLAMA_MOE_LIVE_UNION` 的准入决策（纯函数）：不需要模型、后端或线程。
add_executable(test-moe-live-union test-moe-live-union.cpp)
target_include_directories(test-moe-live-union PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-moe-live-union PRIVATE cxx_std_17)
llama_test(test-moe-live-union)
set_tests_properties(test-moe-live-union PROPERTIES TIMEOUT 30)

# Graph-level acceptance test for the Hexagon (HTP) op-fusion rules that test-backend-ops cannot
# cover (its cases are single-op graphs, so no consumer chain and no fusion). Runs each minimal
# graph on HTP and on CPU and compares, and counts the backend's own "fused <NAME>" log lines.
# See exps/op-bench-20261120/FUSION_TEST.md for the run protocol.
if (GGML_HEXAGON)
    add_executable(test-hexagon-fusion test-hexagon-fusion.cpp)
    target_link_libraries(test-hexagon-fusion PRIVATE ggml)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-hexagon-fusion RUNTIME)
    endif()

    add_executable(test-hexagon-session-recovery test-hexagon-session-recovery.cpp)
    target_link_libraries(test-hexagon-session-recovery PRIVATE ggml)
    target_compile_features(test-hexagon-session-recovery PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-hexagon-session-recovery RUNTIME)
    endif()

    add_executable(test-hexagon-q5-paths test-hexagon-q5-paths.cpp)
    target_link_libraries(test-hexagon-q5-paths PRIVATE ggml)
    target_compile_features(test-hexagon-q5-paths PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS test-hexagon-q5-paths RUNTIME)
    endif()
endif()
# R4a 预读读合并：空 batch / 连续/间隔 run / run > max / 跨层拒绝 /
# 部分读整段回退 / MERGE_PREFETCH=0|1|2 语义（纯函数，不需要模型/后端）。
add_executable(test-moe-prefetch-merge test-moe-prefetch-merge.cpp)
target_include_directories(test-moe-prefetch-merge PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_test(test-moe-prefetch-merge)
set_tests_properties(test-moe-prefetch-merge PROPERTIES TIMEOUT 30)

add_executable(test-moe-prefetch-rank-order test-moe-prefetch-rank-order.cpp)
target_compile_features(test-moe-prefetch-rank-order PRIVATE cxx_std_17)
llama_test(test-moe-prefetch-rank-order)
set_tests_properties(test-moe-prefetch-rank-order PROPERTIES TIMEOUT 30)

add_executable(test-moe-prefill-scatter test-moe-prefill-scatter.cpp)
target_link_libraries(test-moe-prefill-scatter PRIVATE ggml)
llama_test(test-moe-prefill-scatter)
set_tests_properties(test-moe-prefill-scatter PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)

add_executable(test-moe-dsp-slot-tables test-moe-dsp-slot-tables.cpp)
target_include_directories(test-moe-dsp-slot-tables PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-moe-dsp-slot-tables PRIVATE cxx_std_17)
llama_test(test-moe-dsp-slot-tables)
set_tests_properties(test-moe-dsp-slot-tables PROPERTIES TIMEOUT 30)

add_executable(test-moe-decode-split test-moe-decode-split.cpp ../src/llama-moe-env.cpp)
target_include_directories(test-moe-decode-split PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-moe-decode-split PRIVATE ggml)
target_compile_features(test-moe-decode-split PRIVATE cxx_std_17)
llama_test(test-moe-decode-split)
set_tests_properties(test-moe-decode-split PROPERTIES TIMEOUT 30)

# R4a 随机差分 + 系统化失败注入 + 8 线程并发 batch + 调用方边界约定。
# 纯 host（固定 seed；TIMEOUT 60s 兜住并发死锁）。
add_executable(test-moe-prefetch-merge-fuzz test-moe-prefetch-merge-fuzz.cpp)
target_include_directories(test-moe-prefetch-merge-fuzz PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-moe-prefetch-merge-fuzz PRIVATE Threads::Threads)
llama_test(test-moe-prefetch-merge-fuzz)
set_tests_properties(test-moe-prefetch-merge-fuzz PROPERTIES TIMEOUT 60)

# Declarative MoE model registry, pack/quant spec, execution plan, and layout tests.
add_executable(test-moe-model-spec test-moe-model-spec.cpp)
target_include_directories(test-moe-model-spec PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(test-moe-model-spec PRIVATE ggml)
target_compile_features(test-moe-model-spec PRIVATE cxx_std_17)
llama_test(test-moe-model-spec)
set_tests_properties(test-moe-model-spec PROPERTIES TIMEOUT 30)

# Logical / File-Position / Slot ID decoupling, role bindings, and manifest compilation tests.
add_executable(test-moe-compute test-moe-compute.cpp)
target_include_directories(test-moe-compute PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(test-moe-compute PRIVATE llama ggml)
target_compile_features(test-moe-compute PRIVATE cxx_std_17)
llama_test(test-moe-compute)
set_tests_properties(test-moe-compute PROPERTIES TIMEOUT 30)

foreach(test IN ITEMS test-moe-fixture-a test-moe-fixture-b test-moe-c-boundary-safety test-moe-stage2-lifecycle test-moe-slot)
    add_executable(${test} ${test}.cpp)
    target_include_directories(${test} PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/vendor)
    target_link_libraries(${test} PRIVATE llama ggml)
    target_compile_features(${test} PRIVATE cxx_std_17)
    llama_test(${test})
    set_tests_properties(${test} PROPERTIES TIMEOUT 60)
endforeach()

# Ordered, lazy Stage-2 graph/runtime eligibility attribution (no backend).
add_executable(test-moe-stage2-attribution test-moe-stage2-attribution.cpp)
target_include_directories(test-moe-stage2-attribution PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_test(test-moe-stage2-attribution)
set_tests_properties(test-moe-stage2-attribution PROPERTIES TIMEOUT 10)

# Read-only moe_profile v1 schema/parser/serializer and MoE package verification tests.
add_executable(test-moe-profile test-moe-profile.cpp)
target_include_directories(test-moe-profile PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-moe-profile PRIVATE ggml)
target_compile_features(test-moe-profile PRIVATE cxx_std_17)
llama_test(test-moe-profile)
set_tests_properties(test-moe-profile PROPERTIES TIMEOUT 30)

find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
    llama_test_cmd("${Python3_EXECUTABLE}" NAME test-moe-profile-generator
        ARGS "${CMAKE_CURRENT_SOURCE_DIR}/test-moe-profile-generator.py")
    set_tests_properties(test-moe-profile-generator PROPERTIES
        TIMEOUT 30
        ENVIRONMENT "LLAMA_TEST_MOE_PROFILE_BIN=$<TARGET_FILE:test-moe-profile>")
endif()

# Small generated GGUFs exercise production decode without downloading weights.
if (Python3_Interpreter_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
    set(moe_runtime_cases
        prefetch-threshold production-decode production-decode-manifest-mismatch cpu-mmap-load
        graph-recovery-abort graph-recovery-short-read
        pressure-release pressure-restore pressure-idle-pool
        resize-widths resize-partial-failure resize-rebuild-failure)
    # The scheduler fault injector interposes a symbol from shared libggml.
    if (BUILD_SHARED_LIBS)
        list(APPEND moe_runtime_cases graph-recovery-scheduler-failure)
    endif()
    foreach(case IN LISTS moe_runtime_cases)
        set(probe test-moe-${case})
        add_executable(${probe} ${probe}.cpp)
        target_compile_features(${probe} PRIVATE cxx_std_17)
        target_link_libraries(${probe} PRIVATE llama ggml)
        if (case STREQUAL "graph-recovery-scheduler-failure")
            set_target_properties(${probe} PROPERTIES ENABLE_EXPORTS ON)
            target_link_libraries(${probe} PRIVATE ${CMAKE_DL_LIBS})
        endif()
        llama_test_cmd("${Python3_EXECUTABLE}" NAME ${probe}
            ARGS -B "${CMAKE_CURRENT_SOURCE_DIR}/run-moe-runtime.py"
            --probe $<TARGET_FILE:${probe}> --case ${case})
        set_tests_properties(${probe} PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    endforeach()
endif()

# Pure graph-side MoE routing topology & execution-path priority tests.
add_executable(test-moe-route test-moe-route.cpp)
target_include_directories(test-moe-route PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test-moe-route PRIVATE cxx_std_17)
llama_test(test-moe-route)
set_tests_properties(test-moe-route PROPERTIES TIMEOUT 30)

# Per-submission MoE step transaction & FIFO delayed settlement tests.
add_executable(test-moe-step test-moe-step.cpp)
target_include_directories(test-moe-step PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/ggml/include)
target_compile_features(test-moe-step PRIVATE cxx_std_17)
llama_test(test-moe-step)
set_tests_properties(test-moe-step PROPERTIES TIMEOUT 30)

# layer-window / evict / prefetch 配置解析（纯函数）：空串、非法项、越界层号、
# 负 depth、BANK 太小、REFRESH 前置条件。不需要模型、后端或线程。
add_executable(test-moe-config test-moe-config.cpp)
target_include_directories(test-moe-config PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_test(test-moe-config)
set_tests_properties(test-moe-config PROPERTIES TIMEOUT 30)

add_executable(test-moe-env test-moe-env.cpp ../src/llama-moe-env.cpp)
target_include_directories(test-moe-env PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
llama_test(test-moe-env)
set_tests_properties(test-moe-env PROPERTIES TIMEOUT 30)

add_executable(test-moe-runtime-config test-moe-runtime-config.cpp ../src/llama-moe-env.cpp)
target_compile_features(test-moe-runtime-config PRIVATE cxx_std_17)
target_include_directories(test-moe-runtime-config PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/ggml/include)
llama_test(test-moe-runtime-config)
set_tests_properties(test-moe-runtime-config PROPERTIES TIMEOUT 30)

add_executable(test-moe-io-engine test-moe-io-engine.cpp)
target_include_directories(test-moe-io-engine PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_test(test-moe-io-engine)
set_tests_properties(test-moe-io-engine PROPERTIES TIMEOUT 30)

add_executable(test-moe-crc-cache test-moe-crc-cache.cpp)
target_include_directories(test-moe-crc-cache PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(test-moe-crc-cache PRIVATE llama Threads::Threads)
target_compile_features(test-moe-crc-cache PRIVATE cxx_std_17)
llama_test(test-moe-crc-cache)
set_tests_properties(test-moe-crc-cache PROPERTIES TIMEOUT 30)

add_executable(test-moe-dsp-slot-fastpath
    test-moe-dsp-slot-fastpath.cpp
    ../src/llama-moe-chunk-pager.cpp
    ../src/llama-moe-env.cpp
    ../ggml/src/ggml-hexagon/htp-repack.cpp
    ../ggml/src/ggml-hexagon/htp-repack-kquant-iq.cpp)
target_include_directories(test-moe-dsp-slot-fastpath PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
target_link_libraries(test-moe-dsp-slot-fastpath PRIVATE ggml Threads::Threads)
llama_test(test-moe-dsp-slot-fastpath)
set_tests_properties(test-moe-dsp-slot-fastpath PROPERTIES TIMEOUT 30)

if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
    add_executable(test-ggml-moe-provider test-ggml-moe-provider.cpp)
    target_link_libraries(test-ggml-moe-provider PRIVATE ggml-cpu ggml-base Threads::Threads)
    target_compile_features(test-ggml-moe-provider PRIVATE cxx_std_17)
    llama_test(test-ggml-moe-provider)
    set_tests_properties(test-ggml-moe-provider PROPERTIES TIMEOUT 30)
endif()

add_executable(test-moe-adaptive-prefetch test-moe-adaptive-prefetch.cpp)
target_include_directories(test-moe-adaptive-prefetch PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-moe-adaptive-prefetch PRIVATE Threads::Threads)
llama_test(test-moe-adaptive-prefetch)
set_tests_properties(test-moe-adaptive-prefetch PROPERTIES TIMEOUT 30)

add_executable(test-moe-lookahead-momentum test-moe-lookahead-momentum.cpp)
target_include_directories(test-moe-lookahead-momentum PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test-moe-lookahead-momentum PRIVATE Threads::Threads)
target_compile_features(test-moe-lookahead-momentum PRIVATE cxx_std_17)
llama_test(test-moe-lookahead-momentum)
set_tests_properties(test-moe-lookahead-momentum PROPERTIES TIMEOUT 30)

# T-0326：opbuf 复用位图 64 位 helper（纯头文件）：0/31/32/63 边界、位独立性、
# 越界索引安全、全 64 位置位/清除。不需要模型、后端或 DSP。
add_executable(test-opbuf-mask test-opbuf-mask.cpp)
target_include_directories(test-opbuf-mask PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
llama_test(test-opbuf-mask)
set_tests_properties(test-opbuf-mask PROPERTIES TIMEOUT 30)

# T-0327：RTT v1/v2 JSON 格式化（纯头文件）：v1 与历史 fprintf 逐字节一致、
# v2 追加 graph 字段、dropped 记录字段为 null、数字不走科学计数/locale。
add_executable(test-hexagon-rtt test-hexagon-rtt.cpp)
target_include_directories(test-hexagon-rtt PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
llama_test(test-hexagon-rtt)
set_tests_properties(test-hexagon-rtt PROPERTIES TIMEOUT 30)

add_executable(test-hexagon-wait test-hexagon-wait.cpp)
target_include_directories(test-hexagon-wait PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
target_link_libraries(test-hexagon-wait PRIVATE Threads::Threads)
llama_test(test-hexagon-wait)
set_tests_properties(test-hexagon-wait PROPERTIES TIMEOUT 30)

add_executable(test-hexagon-peer-dep test-hexagon-peer-dep.cpp)
target_compile_features(test-hexagon-peer-dep PRIVATE cxx_std_17)
target_include_directories(test-hexagon-peer-dep PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
llama_test(test-hexagon-peer-dep)
set_tests_properties(test-hexagon-peer-dep PROPERTIES TIMEOUT 30)

add_executable(test-image-policy ../tools/imagegen/test_image_policy.cpp)
target_include_directories(test-image-policy PRIVATE ${PROJECT_SOURCE_DIR}/tools/imagegen)
target_compile_features(test-image-policy PRIVATE cxx_std_17)
llama_test(test-image-policy)
set_tests_properties(test-image-policy PROPERTIES TIMEOUT 30)

add_executable(test-minimax-h3-regression ../tools/imagegen/test_minimax_h3_regression.cpp)
target_compile_features(test-minimax-h3-regression PRIVATE cxx_std_17)
target_link_libraries(test-minimax-h3-regression PRIVATE ggml)
llama_test(test-minimax-h3-regression)
set_tests_properties(test-minimax-h3-regression PROPERTIES TIMEOUT 30)

# R4a 合并门控真值表（纯函数）：MERGE_READS × MERGE_PREFETCH × io_budget ×
# read_mode × managed，n>1 的 162 组 + n==1 的 162 组；reason 优先级固定。
add_executable(test-moe-merge-gate test-moe-merge-gate.cpp)
target_include_directories(test-moe-merge-gate PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_test(test-moe-merge-gate)
set_tests_properties(test-moe-merge-gate PROPERTIES TIMEOUT 30)

# R4a demand 读路径硬化（纯函数 + 临时文件）：O_DIRECT 非对齐判据、缓冲回退、
# 合并读 false/异常时非 managed 逐专家各读一次、managed 保持 fail-all + rethrow。
add_executable(test-moe-merge-read-hardening test-moe-merge-read-hardening.cpp)
target_include_directories(test-moe-merge-read-hardening PRIVATE ${PROJECT_SOURCE_DIR}/src)
llama_test(test-moe-merge-read-hardening)
set_tests_properties(test-moe-merge-read-hardening PROPERTIES TIMEOUT 60)

# DSP mmap reuse bitmap & indirect slab table contract tests (host-only).
add_executable(test-htp-mmap-mask test-htp-mmap-mask.cpp)
llama_test(test-htp-mmap-mask)
set_tests_properties(test-htp-mmap-mask PROPERTIES TIMEOUT 30)

add_executable(test-htp-slab-table test-htp-slab-table.cpp)
llama_test(test-htp-slab-table)
set_tests_properties(test-htp-slab-table PROPERTIES TIMEOUT 30)

add_executable(test-htp-dcache test-htp-dcache.cpp)
llama_test(test-htp-dcache)
set_tests_properties(test-htp-dcache PROPERTIES TIMEOUT 30)

add_executable(test-htp-prof-contract test-htp-prof-contract.cpp)
target_compile_features(test-htp-prof-contract PRIVATE cxx_std_17)
target_include_directories(test-htp-prof-contract PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
llama_test(test-htp-prof-contract)
set_tests_properties(test-htp-prof-contract PROPERTIES TIMEOUT 30)

if (NOT WIN32)
    add_executable(test-htp-work-queue test-htp-work-queue.c)
    set_property(TARGET test-htp-work-queue PROPERTY C_STANDARD 11)
    target_include_directories(test-htp-work-queue PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/htp-work-queue-stubs
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
    target_link_libraries(test-htp-work-queue PRIVATE Threads::Threads)
    llama_test(test-htp-work-queue)
    set_tests_properties(test-htp-work-queue PROPERTIES TIMEOUT 120 PROCESSORS 4)
endif()

# Elastic window / HTP slab device harnesses.
llama_build(moe-window-resize.cpp)
llama_build(test-htp-many-mmaps.cpp)
llama_build(test-htp-extmap-probe.cpp)
llama_build(test-htp-indirect.cpp)
llama_build(test-htp-fixedva-slab.cpp)
llama_build(test-htp-hap-va.cpp)

# Dynamic MoE pool / paging / ledger / plan unit tests (host-only).
add_executable(test-moe-unmap-state test-moe-unmap-state.cpp)
target_include_directories(test-moe-unmap-state PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
llama_test(test-moe-unmap-state)
set_tests_properties(test-moe-unmap-state PROPERTIES TIMEOUT 30)

add_executable(test-moe-global-slot-pool test-moe-global-slot-pool.cpp)
llama_test(test-moe-global-slot-pool)
set_tests_properties(test-moe-global-slot-pool PROPERTIES TIMEOUT 30)

add_executable(test-moe-chunk-pager test-moe-chunk-pager.cpp ../src/llama-moe-chunk-pager.cpp)
target_include_directories(test-moe-chunk-pager PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
llama_test(test-moe-chunk-pager)
set_tests_properties(test-moe-chunk-pager PROPERTIES TIMEOUT 30)

add_executable(test-chunk-pager-rebalance test-chunk-pager-rebalance.cpp ../src/llama-moe-chunk-pager.cpp)
target_include_directories(test-chunk-pager-rebalance PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
llama_test(test-chunk-pager-rebalance)
set_tests_properties(test-chunk-pager-rebalance PROPERTIES TIMEOUT 30)

# WT-3 exercises Android's POSIX environment settings without a model or HTP device.
if (UNIX)
    add_executable(test-moe-wt3-opt test-moe-wt3-opt.cpp)
    target_compile_features(test-moe-wt3-opt PRIVATE cxx_std_17)
    target_include_directories(test-moe-wt3-opt PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-moe-wt3-opt PRIVATE Threads::Threads)
    llama_test(test-moe-wt3-opt)
    set_tests_properties(test-moe-wt3-opt PROPERTIES TIMEOUT 30)
endif()

add_executable(test-moe-memory-plan test-moe-memory-plan.cpp)
target_include_directories(test-moe-memory-plan PRIVATE
    ${PROJECT_SOURCE_DIR}/vendor
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp)
target_compile_features(test-moe-memory-plan PRIVATE cxx_std_17)
llama_test(test-moe-memory-plan)

# The Android memory planner is header-only and needs no JNI or platform SDK.
add_executable(test-jni-moe-plan
    ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp/tests/test-jni-moe-plan.cpp)
target_include_directories(test-jni-moe-plan PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/common)
target_compile_features(test-jni-moe-plan PRIVATE cxx_std_17)
llama_test(test-jni-moe-plan)
set_tests_properties(test-jni-moe-plan PROPERTIES TIMEOUT 10)

# Observe real JNI and shared mtmd decodes with a tiny CPU vision model.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BUILD_SHARED_LIBS AND LLAMA_BUILD_TOOLS
        AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(DENSE_MARKER_JNI_SOURCE ${PROJECT_SOURCE_DIR}/Android-App/MobiInfer-Android/app/src/main/cpp)
    add_executable(test-jni-dense-media-marker test-jni-dense-media-marker.cpp
        ${DENSE_MARKER_JNI_SOURCE}/jni_dense_chat.cpp
        ${DENSE_MARKER_JNI_SOURCE}/jni_dense_helpers.cpp
        ${DENSE_MARKER_JNI_SOURCE}/jni_dense_lifecycle.cpp
        ${DENSE_MARKER_JNI_SOURCE}/jni_device_probe.cpp)
    target_include_directories(test-jni-dense-media-marker PRIVATE
        ${DENSE_MARKER_JNI_SOURCE}/tests/host-log ${DENSE_MARKER_JNI_SOURCE}/tests/dense-marker-host
        ${DENSE_MARKER_JNI_SOURCE}
        ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(test-jni-dense-media-marker PRIVATE cxx_std_17)
    target_compile_options(test-jni-dense-media-marker PRIVATE
        -fno-access-control -ffunction-sections -fdata-sections)
    target_link_options(test-jni-dense-media-marker PRIVATE -Wl,--gc-sections)
    target_link_libraries(test-jni-dense-media-marker PRIVATE
        llama-common mtmd llama ggml ggml-base ${CMAKE_DL_LIBS})
    llama_test(test-jni-dense-media-marker ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
    set_tests_properties(test-jni-dense-media-marker PROPERTIES TIMEOUT 60)
endif()

add_executable(test-jni-qwen-text
    ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp/tests/test-jni-qwen-text.cpp)
target_link_libraries(test-jni-qwen-text PRIVATE llama-common)
target_compile_features(test-jni-qwen-text PRIVATE cxx_std_17)
llama_test(test-jni-qwen-text WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND LLAMA_BUILD_TOOLS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(DENSE_JNI_SOURCE ${PROJECT_SOURCE_DIR}/Android-App/MobiInfer-Android/app/src/main/cpp)
    add_executable(test-dense-jni-stream test-dense-jni-stream.cpp
        ${DENSE_JNI_SOURCE}/jni_dense_chat.cpp
        ${DENSE_JNI_SOURCE}/jni_dense_helpers.cpp
        ${DENSE_JNI_SOURCE}/jni_dense_lifecycle.cpp)
    target_include_directories(test-dense-jni-stream PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/dense-jni-host ${DENSE_JNI_SOURCE}
        ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_compile_features(test-dense-jni-stream PRIVATE cxx_std_17)
    # Inspect session state and discard unused Android device-policy sections.
    target_compile_options(test-dense-jni-stream PRIVATE -fno-access-control -ffunction-sections -fdata-sections)
    target_link_options(test-dense-jni-stream PRIVATE -Wl,--gc-sections)
    target_link_libraries(test-dense-jni-stream PRIVATE llama-common mtmd llama ggml ggml-base)
    llama_test(test-dense-jni-stream WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(test-dense-jni-stream PROPERTIES TIMEOUT 60)
endif()

# --wrap observes calls from the JNI sources into the shared core libraries.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BUILD_SHARED_LIBS AND LLAMA_BUILD_TOOLS
        AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(MINICPM5_JNI_SOURCE ${PROJECT_SOURCE_DIR}/Android-App/MobiInfer-Android/app/src/main/cpp)
    add_executable(test-jni-minicpm5-prompt test-jni-minicpm5-prompt.cpp
        ${MINICPM5_JNI_SOURCE}/jni_dense_chat.cpp
        ${MINICPM5_JNI_SOURCE}/jni_dense_helpers.cpp
        ${MINICPM5_JNI_SOURCE}/jni_dense_lifecycle.cpp)
    target_include_directories(test-jni-minicpm5-prompt PRIVATE
        ${MINICPM5_JNI_SOURCE}/tests/host-log ${MINICPM5_JNI_SOURCE}
        ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(test-jni-minicpm5-prompt PRIVATE cxx_std_17)
    target_compile_options(test-jni-minicpm5-prompt PRIVATE
        -fno-access-control -ffunction-sections -fdata-sections)
    target_link_options(test-jni-minicpm5-prompt PRIVATE
        -Wl,--gc-sections -Wl,--wrap=llama_decode -Wl,--wrap=llama_memory_clear)
    target_link_libraries(test-jni-minicpm5-prompt PRIVATE llama-common mtmd llama ggml ggml-base)
    llama_test(test-jni-minicpm5-prompt
        ARGS ${PROJECT_SOURCE_DIR}/models/templates/MiniCPM5-15B-A2.5B.jinja)
    set_tests_properties(test-jni-minicpm5-prompt PROPERTIES TIMEOUT 60)
endif()

if (UNIX)
    add_executable(test-android-env-guard test-android-env-guard.cpp)
    target_include_directories(test-android-env-guard PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/vendor
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp)
    target_compile_features(test-android-env-guard PRIVATE cxx_std_17)
    llama_test(test-android-env-guard)
    set_tests_properties(test-android-env-guard PROPERTIES TIMEOUT 10)

    add_executable(test-image-video-guard
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp/tests/test-image-video-guard.cpp)
    target_include_directories(test-image-video-guard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${PROJECT_SOURCE_DIR}/tools/imagegen)
    target_compile_features(test-image-video-guard PRIVATE cxx_std_17)
    llama_test(test-image-video-guard)
    set_tests_properties(test-image-video-guard PROPERTIES TIMEOUT 10)

    add_executable(test-jni-utf8
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp/tests/test-jni-utf8.cpp)
    target_include_directories(test-jni-utf8 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${PROJECT_SOURCE_DIR}/vendor)
    target_compile_features(test-jni-utf8 PRIVATE cxx_std_17)
    llama_test(test-jni-utf8)
    set_tests_properties(test-jni-utf8 PROPERTIES TIMEOUT 10)

    add_executable(test-jni-c-abi-guard
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp/tests/test-jni-c-abi-guard.cpp)
    target_include_directories(test-jni-c-abi-guard PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${PROJECT_SOURCE_DIR}/tools/imagegen)
    target_compile_features(test-jni-c-abi-guard PRIVATE cxx_std_17)
    llama_test(test-jni-c-abi-guard)
    set_tests_properties(test-jni-c-abi-guard PROPERTIES TIMEOUT 10)
endif()

# Compiles the Android dense session sources on the host. Unused lifecycle
# code is dropped by section GC; decode and KV-removal calls into the shared
# libraries are observed with --wrap, so the test needs GNU-style linking and
# shared libs.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BUILD_SHARED_LIBS AND LLAMA_BUILD_TOOLS)
    set(MOBI_ANDROID_CPP ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp)
    add_executable(test-jni-dense-turns
        ${MOBI_ANDROID_CPP}/tests/test-jni-dense-turns.cpp
        ${MOBI_ANDROID_CPP}/jni_dense_chat.cpp
        ${MOBI_ANDROID_CPP}/jni_dense_helpers.cpp
        ${MOBI_ANDROID_CPP}/jni_dense_lifecycle.cpp)
    target_include_directories(test-jni-dense-turns PRIVATE
        ${MOBI_ANDROID_CPP}/tests/host
        ${MOBI_ANDROID_CPP}
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/vendor
        ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_compile_features(test-jni-dense-turns PRIVATE cxx_std_17)
    target_compile_options(test-jni-dense-turns PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(test-jni-dense-turns PRIVATE
        -Wl,--gc-sections -Wl,--wrap=llama_decode -Wl,--wrap=mtmd_helper_eval_chunks
        -Wl,--wrap=llama_memory_seq_rm -Wl,--wrap=llama_memory_seq_add -Wl,--wrap=llama_memory_clear)
    target_link_libraries(test-jni-dense-turns PRIVATE mtmd llama-common llama ggml Threads::Threads)
    llama_test(test-jni-dense-turns)
    set_tests_properties(test-jni-dense-turns PROPERTIES TIMEOUT 60)
endif()

add_executable(test-sched-graph-cache test-sched-graph-cache.cpp)
target_link_libraries(test-sched-graph-cache PRIVATE ggml)
llama_test(test-sched-graph-cache)
set_tests_properties(test-sched-graph-cache PROPERTIES TIMEOUT 30)

add_executable(test-quant-int64-offsets test-quant-int64-offsets.cpp)
target_include_directories(test-quant-int64-offsets PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-quant-int64-offsets PRIVATE ggml)
target_compile_features(test-quant-int64-offsets PRIVATE cxx_std_17)
llama_test(test-quant-int64-offsets)
set_tests_properties(test-quant-int64-offsets PROPERTIES TIMEOUT 120)
set_tests_properties(test-moe-memory-plan PROPERTIES TIMEOUT 10)

add_executable(test-moe-pool-plan test-moe-pool-plan.cpp)
target_include_directories(test-moe-pool-plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
llama_test(test-moe-pool-plan)
set_tests_properties(test-moe-pool-plan PROPERTIES TIMEOUT 10)

add_executable(test-moe-pool-ledger test-moe-pool-ledger.cpp)
target_include_directories(test-moe-pool-ledger PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
llama_test(test-moe-pool-ledger)
set_tests_properties(test-moe-pool-ledger PROPERTIES TIMEOUT 10)

add_executable(test-moe-reclaim-policy test-moe-reclaim-policy.cpp)
target_include_directories(test-moe-reclaim-policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
llama_test(test-moe-reclaim-policy)
set_tests_properties(test-moe-reclaim-policy PROPERTIES TIMEOUT 10)

add_executable(test-moe-shared-pf-dec-pool test-moe-shared-pf-dec-pool.cpp)
target_include_directories(test-moe-shared-pf-dec-pool PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp)
target_compile_features(test-moe-shared-pf-dec-pool PRIVATE cxx_std_17)
llama_test(test-moe-shared-pf-dec-pool)
set_tests_properties(test-moe-shared-pf-dec-pool PROPERTIES TIMEOUT 10)

add_executable(test-dspark-shortlist test-dspark-shortlist.cpp)
target_include_directories(test-dspark-shortlist PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../common)
target_link_libraries(test-dspark-shortlist PRIVATE llama llama-common)
llama_test(test-dspark-shortlist)
set_tests_properties(test-dspark-shortlist PROPERTIES TIMEOUT 30)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    add_executable(test-context-runtime-config test-context-runtime-config.cpp)
    target_link_libraries(test-context-runtime-config PRIVATE ggml)
    target_compile_features(test-context-runtime-config PRIVATE cxx_std_17)
    target_include_directories(test-context-runtime-config PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src)
    llama_test(test-context-runtime-config)
    set_tests_properties(test-context-runtime-config PROPERTIES TIMEOUT 30)

    add_executable(test-kv-config test-kv-config.cpp)
    target_compile_features(test-kv-config PRIVATE cxx_std_17)
    target_include_directories(test-kv-config PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include)
    llama_test(test-kv-config)
    set_tests_properties(test-kv-config PROPERTIES TIMEOUT 30)

    add_executable(test-qwen4-model-config test-qwen4-model-config.cpp)
    target_compile_features(test-qwen4-model-config PRIVATE cxx_std_17)
    target_include_directories(test-qwen4-model-config PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include)
    llama_test(test-qwen4-model-config)
    set_tests_properties(test-qwen4-model-config PROPERTIES TIMEOUT 30)

    add_executable(test-spec-runtime-config test-spec-runtime-config.cpp)
    target_compile_features(test-spec-runtime-config PRIVATE cxx_std_17)
    target_include_directories(test-spec-runtime-config PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include)
    llama_test(test-spec-runtime-config)
    set_tests_properties(test-spec-runtime-config PROPERTIES TIMEOUT 30)

    add_executable(test-minicpm5-moe test-minicpm5-moe.cpp)
    target_compile_features(test-minicpm5-moe PRIVATE cxx_std_17)
    target_include_directories(test-minicpm5-moe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include)
    target_link_libraries(test-minicpm5-moe PRIVATE llama)
    llama_test(test-minicpm5-moe)
    set_tests_properties(test-minicpm5-moe PROPERTIES TIMEOUT 60)

    add_executable(test-perf-timer-mid-decode-sync test-perf-timer-mid-decode-sync.cpp)
    target_include_directories(test-perf-timer-mid-decode-sync PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../common)
    target_link_libraries(test-perf-timer-mid-decode-sync PRIVATE llama llama-common)
    llama_test(test-perf-timer-mid-decode-sync)
    set_tests_properties(test-perf-timer-mid-decode-sync PROPERTIES TIMEOUT 30)
endif()

if (LLAMA_BUILD_TOOLS AND NOT EMSCRIPTEN)
    add_executable(test-omni-tts-cond-cache test-omni-tts-cond-cache.cpp)
    target_link_libraries(test-omni-tts-cond-cache PRIVATE omni)
    target_compile_features(test-omni-tts-cond-cache PRIVATE cxx_std_17)
    llama_test(test-omni-tts-cond-cache)
    set_tests_properties(test-omni-tts-cond-cache PROPERTIES LABELS "main;omni;mobi-l0;mobi-asan" TIMEOUT 30)

    add_executable(test-omni-hift-upsample-fold test-omni-hift-upsample-fold.cpp)
    target_link_libraries(test-omni-hift-upsample-fold PRIVATE omni ggml)
    target_compile_features(test-omni-hift-upsample-fold PRIVATE cxx_std_17)
    llama_test(test-omni-hift-upsample-fold)
    set_tests_properties(test-omni-hift-upsample-fold PROPERTIES LABELS "main;omni;mobi-l0;mobi-asan" TIMEOUT 30)

    add_executable(test-omni-audio-precision test-omni-audio-precision.cpp)
    target_link_libraries(test-omni-audio-precision PRIVATE omni llama llama-common ggml Threads::Threads)
    target_compile_features(test-omni-audio-precision PRIVATE cxx_std_17)
    llama_test(test-omni-audio-precision)
    set_tests_properties(test-omni-audio-precision PROPERTIES LABELS "main;omni;mobi-l0;mobi-asan" TIMEOUT 60)

    add_executable(test-minicpmo-duplex-safety test-minicpmo-duplex-safety.cpp)
    target_include_directories(test-minicpmo-duplex-safety PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/omni)
    target_link_libraries(test-minicpmo-duplex-safety PRIVATE omni llama llama-common ggml Threads::Threads)
    target_compile_features(test-minicpmo-duplex-safety PRIVATE cxx_std_17)
    llama_test(test-minicpmo-duplex-safety)
    set_tests_properties(test-minicpmo-duplex-safety PROPERTIES LABELS "main;omni;mobi-l0;mobi-asan" TIMEOUT 60)

    add_executable(test-omni-duplex-moe-prewarm test-omni-duplex-moe-prewarm.cpp)
    target_include_directories(test-omni-duplex-moe-prewarm PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/ggml/include
        ${PROJECT_SOURCE_DIR}/vendor
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/omni)
    target_link_libraries(test-omni-duplex-moe-prewarm PRIVATE omni llama llama-common ggml Threads::Threads)
    target_compile_features(test-omni-duplex-moe-prewarm PRIVATE cxx_std_17)
    llama_test(test-omni-duplex-moe-prewarm)
    set_tests_properties(test-omni-duplex-moe-prewarm PROPERTIES LABELS "main;omni;mobi-l0;mobi-asan" TIMEOUT 60)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND LLAMA_BUILD_SERVER AND LLAMA_BUILD_TOOLS)
    # Compile Android session glue (including 64-bit device-probe structs) on the host.
    set(MOBI_ANDROID_CPP ${PROJECT_SOURCE_DIR}/Android-App/MobiInfer-Android/app/src/main/cpp)
    add_executable(test-moe-runtime-media
        test-moe-runtime-media.cpp
        ${MOBI_ANDROID_CPP}/moe_runtime.cpp
        ${MOBI_ANDROID_CPP}/moe_runtime_session.cpp
        ${MOBI_ANDROID_CPP}/moe_local_api.cpp
        ${MOBI_ANDROID_CPP}/moe_probe.cpp
        ${MOBI_ANDROID_CPP}/moe_pressure_controller.cpp
        ${MOBI_ANDROID_CPP}/moe_kvsnap.cpp
        ${MOBI_ANDROID_CPP}/jni_device_probe.cpp
        ${PROJECT_SOURCE_DIR}/tools/server/server-http.cpp)
    target_compile_features(test-moe-runtime-media PRIVATE cxx_std_17)
    target_compile_definitions(test-moe-runtime-media PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(test-moe-runtime-media PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/host-android ${MOBI_ANDROID_CPP}
        ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
    target_link_libraries(test-moe-runtime-media PRIVATE
        server-context llama llama-common cpp-httplib Threads::Threads)
    llama_test(test-moe-runtime-media)
    set_tests_properties(test-moe-runtime-media PROPERTIES TIMEOUT 60)
endif()

if (UNIX AND LLAMA_BUILD_SERVER AND LLAMA_BUILD_TOOLS AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    add_executable(test-server-e2e-smoke
        test-server-e2e-smoke.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/server-http.cpp)
    target_compile_features(test-server-e2e-smoke PRIVATE cxx_std_17)
    target_compile_definitions(test-server-e2e-smoke PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(test-server-e2e-smoke PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-server-e2e-smoke PRIVATE server-context llama llama-common cpp-httplib Threads::Threads)
    llama_test(test-server-e2e-smoke)
    set_tests_properties(test-server-e2e-smoke PROPERTIES TIMEOUT 30)
    # CI passes sanitizer flags directly. Reserve three CTest slots under ASan
    # so at most one other test competes with the loopback server on four-way CI.
    if (LLAMA_SANITIZE_ADDRESS OR GGML_SANITIZE_ADDRESS OR
            CMAKE_CXX_FLAGS MATCHES "(^|[ \t])-fsanitize=([^, \t]+,)*address(,|[ \t]|$)")
        set_tests_properties(test-server-e2e-smoke PROPERTIES PROCESSORS 3)
    endif()

    add_executable(test-server-spec-equivalence
        test-server-spec-equivalence.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/server-http.cpp)
    target_compile_features(test-server-spec-equivalence PRIVATE cxx_std_17)
    target_compile_definitions(test-server-spec-equivalence PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(test-server-spec-equivalence PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-server-spec-equivalence PRIVATE server-context llama llama-common cpp-httplib Threads::Threads)
    llama_test(test-server-spec-equivalence)
    set_tests_properties(test-server-spec-equivalence PROPERTIES TIMEOUT 120)

    add_executable(test-dspine-multiseq
        test-dspine-multiseq.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/server-http.cpp)
    target_compile_features(test-dspine-multiseq PRIVATE cxx_std_17)
    target_compile_definitions(test-dspine-multiseq PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(test-dspine-multiseq PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-dspine-multiseq PRIVATE server-context llama llama-common cpp-httplib Threads::Threads)
    llama_test(test-dspine-multiseq)
    set_tests_properties(test-dspine-multiseq PROPERTIES TIMEOUT 360)

    add_executable(test-server-http-stop
        test-server-http-stop.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/server-http.cpp)
    target_compile_features(test-server-http-stop PRIVATE cxx_std_17)
    target_compile_definitions(test-server-http-stop PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(test-server-http-stop PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-server-http-stop PRIVATE server-context llama llama-common cpp-httplib Threads::Threads)
    llama_test(test-server-http-stop)
    set_tests_properties(test-server-http-stop PROPERTIES TIMEOUT 30)

    add_executable(test-server-deferred-mmproj
        test-server-deferred-mmproj.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/server-http.cpp)
    target_compile_features(test-server-deferred-mmproj PRIVATE cxx_std_17)
    target_compile_definitions(test-server-deferred-mmproj PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(test-server-deferred-mmproj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-server-deferred-mmproj PRIVATE server-context llama llama-common cpp-httplib Threads::Threads)
    llama_test(test-server-deferred-mmproj)
    set_tests_properties(test-server-deferred-mmproj PROPERTIES TIMEOUT 30)

    add_executable(test-server-android-config test-server-android-config.cpp)
    target_compile_features(test-server-android-config PRIVATE cxx_std_17)
    target_include_directories(test-server-android-config PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../common)
    target_link_libraries(test-server-android-config PRIVATE llama llama-common)
    llama_test(test-server-android-config)
    set_tests_properties(test-server-android-config PROPERTIES TIMEOUT 30)

    add_executable(test-server-runtime-config test-server-runtime-config.cpp)
    target_compile_features(test-server-runtime-config PRIVATE cxx_std_17)
    target_include_directories(test-server-runtime-config PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
    llama_test(test-server-runtime-config)
    set_tests_properties(test-server-runtime-config PROPERTIES TIMEOUT 30)

    add_executable(test-server-media-embd-batch test-server-media-embd-batch.cpp)
    target_compile_features(test-server-media-embd-batch PRIVATE cxx_std_17)
    target_include_directories(test-server-media-embd-batch PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server)
    llama_test(test-server-media-embd-batch)
    set_tests_properties(test-server-media-embd-batch PROPERTIES TIMEOUT 30)

    add_executable(test-server-omni-safety
        test-server-omni-safety.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/session.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/protocol.cpp)
    target_compile_features(test-server-omni-safety PRIVATE cxx_std_17)
    target_include_directories(test-server-omni-safety PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/omni
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/omni/voxcpm2
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor/cpp-httplib)
    target_link_libraries(test-server-omni-safety PRIVATE omni llama-common cpp-httplib Threads::Threads)
    llama_test(test-server-omni-safety)
    set_tests_properties(test-server-omni-safety PROPERTIES TIMEOUT 60)

    add_executable(test-server-omni-ws-duplex
        test-server-omni-ws-duplex.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/ws_handler.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/session.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server/protocol.cpp)
    target_compile_features(test-server-omni-ws-duplex PRIVATE cxx_std_17)
    target_include_directories(test-server-omni-ws-duplex PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/omni
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor/cpp-httplib)
    target_link_libraries(test-server-omni-ws-duplex PRIVATE omni llama-common cpp-httplib Threads::Threads)
    llama_test(test-server-omni-ws-duplex)
    set_tests_properties(test-server-omni-ws-duplex PROPERTIES TIMEOUT 120)

    add_executable(test-omni-jni-safety test-omni-jni-safety.cpp)
    target_compile_features(test-omni-jni-safety PRIVATE cxx_std_17)
    target_include_directories(test-omni-jni-safety PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/omni
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/omni/voxcpm2)
    target_link_libraries(test-omni-jni-safety PRIVATE voxcpm2_runtime ggml llama-common Threads::Threads)
    llama_test(test-omni-jni-safety)
    set_tests_properties(test-omni-jni-safety PROPERTIES TIMEOUT 60)

    add_executable(test-moe-kvsnap-progressive-boot
        test-moe-kvsnap-progressive-boot.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp/moe_kvsnap.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/llama-moe-env.cpp)
    target_compile_features(test-moe-kvsnap-progressive-boot PRIVATE cxx_std_17)
    target_compile_definitions(test-moe-kvsnap-progressive-boot PRIVATE LLAMA_HTTP_NO_UI)
    target_include_directories(test-moe-kvsnap-progressive-boot PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../Android-App/MobiInfer-Android/app/src/main/cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../src
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/server
        ${CMAKE_CURRENT_SOURCE_DIR}/../vendor)
    target_link_libraries(test-moe-kvsnap-progressive-boot PRIVATE server-context llama llama-common Threads::Threads)
    llama_test(test-moe-kvsnap-progressive-boot)
    set_tests_properties(test-moe-kvsnap-progressive-boot PROPERTIES TIMEOUT 30)
endif()

# Single-point Hexagon backend configuration parser & summary formatting tests (pure host C++17).
add_library(test-vulkan-probe SHARED test-vulkan-probe.cpp)
target_compile_features(test-vulkan-probe PRIVATE cxx_std_17)
target_compile_definitions(test-vulkan-probe PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD GGML_BACKEND_SHARED)
target_include_directories(test-vulkan-probe PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/include)
# Keep this fixture outside bin so automatic backend discovery cannot probe it.
set_target_properties(test-vulkan-probe PROPERTIES
    OUTPUT_NAME ggml-vulkan-probe
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/vulkan-fixture"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/vulkan-fixture")

add_executable(test-hexagon-config
    test-hexagon-config.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/ggml-hexagon-config.cpp)
target_compile_features(test-hexagon-config PRIVATE cxx_std_17)
target_include_directories(test-hexagon-config PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
target_link_libraries(test-hexagon-config PRIVATE ggml)
add_dependencies(test-hexagon-config test-vulkan-probe)
target_compile_definitions(test-hexagon-config PRIVATE TEST_VULKAN_PROBE_PATH="$<TARGET_FILE:test-vulkan-probe>")
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(test-vulkan-probe PROPERTIES SOVERSION 1)
    target_compile_definitions(test-hexagon-config PRIVATE TEST_VULKAN_PROBE_LINK="$<TARGET_LINKER_FILE:test-vulkan-probe>")
endif()
llama_test(test-hexagon-config)
set_tests_properties(test-hexagon-config PROPERTIES TIMEOUT 30)

add_executable(test-arm64-cpu-features test-arm64-cpu-features.cpp)
target_include_directories(test-arm64-cpu-features PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(test-arm64-cpu-features PRIVATE cxx_std_17)
llama_test(test-arm64-cpu-features)
set_tests_properties(test-arm64-cpu-features PROPERTIES TIMEOUT 30)

# Standalone SDCPP MoE bridge runtime tests (links mobi_moe_runtime + ggml only, no llama).
add_executable(test-mobi-moe-bridge test-mobi-moe-bridge.cpp)
target_compile_features(test-mobi-moe-bridge PRIVATE cxx_std_17)
target_include_directories(test-mobi-moe-bridge PRIVATE
    ${PROJECT_SOURCE_DIR}/src/moe
    ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-mobi-moe-bridge PRIVATE mobi_moe_runtime ggml)
llama_test(test-mobi-moe-bridge)
set_tests_properties(test-mobi-moe-bridge PROPERTIES TIMEOUT 30)

# Pure-host Hexagon dense narrow-batch dispatch predicate tests.
add_executable(test-hexagon-mm-dispatch test-hexagon-mm-dispatch.cpp)
target_compile_features(test-hexagon-mm-dispatch PRIVATE cxx_std_17)
target_include_directories(test-hexagon-mm-dispatch PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
llama_test(test-hexagon-mm-dispatch)
set_tests_properties(test-hexagon-mm-dispatch PROPERTIES TIMEOUT 30)

# Pure-host Hexagon permanent rpcmem quarantine ledger, teardown dedup, policy,
# and RTLD_LOCAL dynamic-symbol resolution tests.
add_executable(test-hexagon-rpcmem-quarantine test-hexagon-rpcmem-quarantine.cpp)
target_compile_features(test-hexagon-rpcmem-quarantine PRIVATE cxx_std_17)
target_include_directories(test-hexagon-rpcmem-quarantine PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
target_link_libraries(test-hexagon-rpcmem-quarantine PRIVATE Threads::Threads)
if (UNIX)
    add_library(test-hexagon-quarantine-modern-plugin SHARED
        test-hexagon-rpcmem-quarantine-plugin.cpp)
    target_compile_features(test-hexagon-quarantine-modern-plugin PRIVATE cxx_std_17)
    target_compile_definitions(test-hexagon-quarantine-modern-plugin PRIVATE
        TEST_QUARANTINE_PLUGIN_MODERN_ABI=1)
    target_include_directories(test-hexagon-quarantine-modern-plugin PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
    set_target_properties(test-hexagon-quarantine-modern-plugin PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/hexagon-quarantine-fixture"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/hexagon-quarantine-fixture")

    add_library(test-hexagon-quarantine-legacy-plugin SHARED
        test-hexagon-rpcmem-quarantine-plugin.cpp)
    target_compile_features(test-hexagon-quarantine-legacy-plugin PRIVATE cxx_std_17)
    target_include_directories(test-hexagon-quarantine-legacy-plugin PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
    set_target_properties(test-hexagon-quarantine-legacy-plugin PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/hexagon-quarantine-fixture"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/hexagon-quarantine-fixture")

    add_dependencies(test-hexagon-rpcmem-quarantine
        test-hexagon-quarantine-modern-plugin
        test-hexagon-quarantine-legacy-plugin)
    target_compile_definitions(test-hexagon-rpcmem-quarantine PRIVATE
        TEST_QUARANTINE_MODERN_PLUGIN_PATH="$<TARGET_FILE:test-hexagon-quarantine-modern-plugin>"
        TEST_QUARANTINE_LEGACY_PLUGIN_PATH="$<TARGET_FILE:test-hexagon-quarantine-legacy-plugin>")
    target_link_libraries(test-hexagon-rpcmem-quarantine PRIVATE ${CMAKE_DL_LIBS})
endif()
llama_test(test-hexagon-rpcmem-quarantine)
set_tests_properties(test-hexagon-rpcmem-quarantine PROPERTIES TIMEOUT 30)

# Pure-host Qwen4 PLE hoist split reduction & async madvise pool tests.
if (UNIX)
    add_executable(test-qwen4-ple-hoist-sync test-qwen4-ple-hoist-sync.cpp)
    target_compile_features(test-qwen4-ple-hoist-sync PRIVATE cxx_std_17)
    target_include_directories(test-qwen4-ple-hoist-sync PRIVATE
        ${PROJECT_SOURCE_DIR}/ggml/src
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-qwen4-ple-hoist-sync PRIVATE ggml Threads::Threads)
    llama_test(test-qwen4-ple-hoist-sync)
    set_tests_properties(test-qwen4-ple-hoist-sync PROPERTIES TIMEOUT 60)
endif()

# Pure-host GDN direct ring-slot indexing & FP16 rollback snapshot contract tests.
add_executable(test-gdn-ring-fp16snap
    test-gdn-ring-fp16snap.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-fusion.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-fusion-moe.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-fusion-attn.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-fusion-qsa.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-fusion-gdn.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-mm.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-attn.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-conv.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-opnode.cpp)
target_compile_features(test-gdn-ring-fp16snap PRIVATE cxx_std_17)
if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)")
    target_compile_definitions(test-gdn-ring-fp16snap PRIVATE __fp16=uint16_t)
endif()
target_include_directories(test-gdn-ring-fp16snap PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
target_link_libraries(test-gdn-ring-fp16snap PRIVATE Threads::Threads)
if (UNIX AND NOT APPLE)
    target_link_libraries(test-gdn-ring-fp16snap PRIVATE m)
endif()
llama_test(test-gdn-ring-fp16snap)
set_tests_properties(test-gdn-ring-fp16snap PROPERTIES TIMEOUT 60)

add_executable(test-dspark-shortlist-winner test-dspark-shortlist-winner.cpp)
target_include_directories(test-dspark-shortlist-winner PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon)
target_link_libraries(test-dspark-shortlist-winner PRIVATE ggml)
llama_test(test-dspark-shortlist-winner)
set_tests_properties(test-dspark-shortlist-winner PROPERTIES TIMEOUT 30)

# Pure-host Hexagon contiguous Q8_0 copy solver & safe enqueue_cpy contract tests.
add_executable(test-hexagon-cpy-q8
    test-hexagon-cpy-q8.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-mm.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-attn.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-conv.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-opnode.cpp)
target_compile_features(test-hexagon-cpy-q8 PRIVATE cxx_std_17)
if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)")
    target_compile_definitions(test-hexagon-cpy-q8 PRIVATE __fp16=uint16_t)
endif()
target_include_directories(test-hexagon-cpy-q8 PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
target_link_libraries(test-hexagon-cpy-q8 PRIVATE ggml Threads::Threads)
if (UNIX AND NOT APPLE)
    target_link_libraries(test-hexagon-cpy-q8 PRIVATE m)
endif()
llama_test(test-hexagon-cpy-q8)
set_tests_properties(test-hexagon-cpy-q8 PROPERTIES TIMEOUT 30)

# Pure-host HTP tiled partial-read, F16-activation matmul dispatch, and
# row-offset tiled-view GET_ROWS contract tests (PR #603).
add_executable(test-htp-repack-partial
    test-htp-repack-partial.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-repack.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-repack-kquant-iq.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-mm.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-attn.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-kparams-conv.cpp
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp-opnode.cpp)
target_compile_features(test-htp-repack-partial PRIVATE cxx_std_17)
if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)")
    target_compile_definitions(test-htp-repack-partial PRIVATE __fp16=uint16_t)
endif()
target_include_directories(test-htp-repack-partial PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
target_link_libraries(test-htp-repack-partial PRIVATE ggml Threads::Threads)
if (UNIX AND NOT APPLE)
    target_link_libraries(test-htp-repack-partial PRIVATE m)
endif()
llama_test(test-htp-repack-partial)
set_tests_properties(test-htp-repack-partial PROPERTIES TIMEOUT 60)

# Pure-host HTP DMA 64-bit address arithmetic overflow regression tests.
add_executable(test-htp-dma-addr-overflow test-htp-dma-addr-overflow.c)
target_compile_features(test-htp-dma-addr-overflow PRIVATE c_std_11)
target_include_directories(test-htp-dma-addr-overflow PRIVATE
    ${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp)
llama_test(test-htp-dma-addr-overflow)
set_tests_properties(test-htp-dma-addr-overflow PROPERTIES TIMEOUT 30)

# -----------------------------------------------------------------------------
# Single source of truth for MobiInfer offline host CI CTest labels:
#   - mobi-l0   : run by `scripts/run-regression-suite.sh --tier L0` and Core CI `host`
#   - mobi-asan : run by Core CI `host-asan-ubsan` (all mobi-l0 tests minus explicit
#                 sanitizer-environment exclusions below)
# Validated statically by `scripts/ci/check-static-guards.py` (G7).
# -----------------------------------------------------------------------------
set(MOBI_L0_CTESTS
    test-android-env-guard
    test-arm64-cpu-features
    test-chat
    test-chunk-pager-rebalance
    test-context-runtime-config
    test-dflash-fused-inject-denoise
    test-dflash-swa-sink
    test-dspark-shortlist
    test-dspark-shortlist-winner
    test-dspine-attn-rot
    test-dspine-bm-sparse
    test-dspine-clsm-dflash
    test-dspine-fast-asan
    test-dspine-minitail-cache
    test-dspine-multiseq
    test-gdn-deferred-commit
    test-gdn-ring-fp16snap
    test-ggml-moe-provider
    test-grammar-lazy-guard
    test-hexagon-config
    test-hexagon-cpy-q8
    test-hexagon-mm-dispatch
    test-hexagon-peer-dep
    test-hexagon-rpcmem-quarantine
    test-hexagon-rtt
    test-hexagon-wait
    test-htp-dcache
    test-htp-dma-addr-overflow
    test-htp-mmap-mask
    test-htp-prof-contract
    test-htp-repack-partial
    test-htp-slab-table
    test-htp-work-queue
    test-http-url
    test-image-policy
    test-image-video-guard
    test-jni-c-abi-guard
    test-jni-dense-turns
    test-jni-moe-plan
    test-jni-qwen-text
    test-jni-dense-media-marker
    test-dense-jni-stream
    test-jni-utf8
    test-jni-minicpm5-prompt
    test-kv-block-index
    test-kv-cells
    test-kv-config
    test-kv-kq-mask-fastpath
    test-kv-seq-div-cp
    test-kv-shift-magnitude
    test-kv-shift-quant
    test-kv-snapshot-store
    test-load-mode-params
    test-minicpm5-moe
    test-minicpmo-duplex-safety
    test-minimax-h3-regression
    test-mlock-lifetime
    test-mobi-moe-bridge
    test-moe-adaptive-prefetch
    test-moe-c-boundary-safety
    test-moe-chunk-pager
    test-moe-compute
    test-moe-config
    test-moe-cpu-mmap-load
    test-moe-crc-cache
    test-moe-decode-split
    test-moe-dsp-slot-fastpath
    test-moe-dsp-slot-tables
    test-moe-env
    test-moe-fixture-a
    test-moe-fixture-b
    test-moe-global-slot-pool
    test-moe-graph-recovery-abort
    test-moe-graph-recovery-scheduler-failure
    test-moe-graph-recovery-short-read
    test-moe-io-admission
    test-moe-io-engine
    test-moe-kvsnap-progressive-boot
    test-moe-live-union
    test-moe-lookahead-momentum
    test-moe-memory-plan
    test-moe-merge-gate
    test-moe-merge-read-hardening
    test-moe-model-spec
    test-moe-pool-ledger
    test-moe-pool-plan
    test-moe-portable
    test-moe-portable-pressure
    test-moe-prefetch-merge
    test-moe-prefetch-merge-fuzz
    test-moe-prefetch-rank-order
    test-moe-prefetch-runtime
    test-moe-prefetch-threshold
    test-moe-prefill-scatter
    test-moe-pressure-idle-pool
    test-moe-pressure-release
    test-moe-pressure-restore
    test-moe-production-decode
    test-moe-production-decode-manifest-mismatch
    test-moe-profile
    test-moe-profile-generator
    test-moe-ready
    test-moe-reclaim-policy
    test-moe-resize-partial-failure
    test-moe-resize-rebuild-failure
    test-moe-resize-widths
    test-moe-route
    test-moe-runtime-config
    test-moe-runtime-media
    test-moe-shared-pf-dec-pool
    test-moe-slot
    test-moe-slot-arena-group
    test-moe-stage2-attribution
    test-moe-stage2-lifecycle
    test-moe-step
    test-moe-unmap-state
    test-moe-wt3-opt
    test-moss-audio-codec
    test-moss-tts-forward
    test-mtmd-image-preproc
    test-mtmd-qwen-vl-resize
    test-mtmd-bounds
    test-clip-graph-cache
    test-omni-async-pipeline
    test-omni-audio-precision
    test-omni-duplex-moe-prewarm
    test-omni-hift-upsample-fold
    test-omni-tts-cond-cache
    test-opbuf-mask
    test-paged-kv-cache
    test-perf-timer-mid-decode-sync
    test-quant-int64-offsets
    test-quantize-fns
    test-qwen35-q80-paged-kv
    test-qwen4-128k-context
    test-qwen4-1m-qsa-bounds
    test-qwen4-kv-offload
    test-qwen4-kv-pressure-ladder
    test-qwen4-kv-fast-asan
    test-qwen4-model-config
    test-qwen4-ple-hoist-sync
    test-qwen4-qsa-blk-cache
    test-residual-proj
    test-sampling
    test-sampling-248k-fast
    test-turboquant
    test-greedy-argmax-gating
    test-sched-graph-cache
    test-server-android-config
    test-server-anthropic
    test-server-deferred-mmproj
    test-server-sampler-history
    test-server-e2e-smoke
    test-server-http-stop
    test-server-hybrid-multiturn-cache
    test-server-kv-snapshot
    test-server-kv-snapshot-stale-weights
    test-server-media-embd-batch
    test-server-moe-prefill-error
    test-server-mtmd-safety
    test-server-omni-safety
    test-server-omni-ws-duplex
    test-omni-jni-safety
    test-server-paged-kv
    test-server-reader-deadline
    test-server-runtime-config
    test-server-spec-equivalence
    test-server-thermal-guard
    test-spec-adaptive-ngram
    test-spec-ddtree
    test-spec-draft-batch-chunking
    test-spec-io-adaptive
    test-spec-runtime-config
    test-vulkan-pipeline
    test-vulkan-uma
    test-vulkan-uma-async
    test-vulkan-uma-transfer
)

# Non-bug sanitizer-environment exclusions (all covered by non-ASAN `mobi-l0` host job):
#   - test-kv-cells           : raw RSS threshold (<40 MiB) exceeded by ASan shadow/redzone overhead
#   - test-paged-kv-cache     : exceeds timeout under ASan+UBSan instrumentation
#   - test-dspine-clsm-dflash : builds ~1.09 GiB F32 synthetic model; exceeds timeout under ASan+UBSan
#   - test-dspine-multiseq    : 4-slot loopback HTTP E2E spec+prefill; >500s solo (>15m on 4-vCPU CI) under ASan+UBSan
#   - test-mlock-lifetime     : ASan intercepts mlock() without locking pages (self-skips with rc=77)
set(MOBI_L0_NO_ASAN_CTESTS
    test-dspine-clsm-dflash
    test-dspine-multiseq
    test-kv-cells
    test-mlock-lifetime
    test-paged-kv-cache
)

foreach(_mobi_test IN LISTS MOBI_L0_CTESTS)
    if (TEST ${_mobi_test})
        set_property(TEST ${_mobi_test} APPEND PROPERTY LABELS mobi-l0)
        list(FIND MOBI_L0_NO_ASAN_CTESTS "${_mobi_test}" _mobi_no_asan_idx)
        if (_mobi_no_asan_idx EQUAL -1)
            set_property(TEST ${_mobi_test} APPEND PROPERTY LABELS mobi-asan)
        endif()
    endif()
endforeach()
