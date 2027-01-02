#!/usr/bin/env bash
# Linux host integration test; use an existing shared, CPU-only llama build.
# Usage: tests/run-jni-minicpm5-prompt-test.sh /path/to/build
# CTest: cmake --build build -j8 --target test-jni-minicpm5-prompt
#        ctest --test-dir build --output-on-failure -R '^test-jni-minicpm5-prompt$'
# Dev A/B (keep this runner/test/shim from the fixed tree):
#   mkdir -p /tmp/minicpm5-dev
#   git archive origin/dev | tar -x -C /tmp/minicpm5-dev
#   MOBI_TEST_SOURCE=/tmp/minicpm5-dev tests/run-jni-minicpm5-prompt-test.sh /path/to/build
# Unset MOBI_TEST_SOURCE to test the fix against the same shared core libraries.
set -euo pipefail

TEST_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOURCE_ROOT=${MOBI_TEST_SOURCE:-$(cd "$TEST_DIR/.." && pwd)}
BUILD_ROOT=$(cd "${1:?pass a shared host build directory}" && pwd)
APP_CPP="$SOURCE_ROOT/Android-App/MobiInfer-Android/app/src/main/cpp"
DENSE_PROMPT_TMP=$(mktemp -d "${TMPDIR:-/tmp}/jni-minicpm5-prompt.XXXXXX")
trap 'rm -rf "$DENSE_PROMPT_TMP"' EXIT
# CXXFLAGS/LDFLAGS intentionally support sanitizer runs. GNU-style --wrap
# observes calls from the production session into the shared core libraries.
read -r -a EXTRA_CXXFLAGS <<< "${CXXFLAGS:-}"
read -r -a EXTRA_LDFLAGS <<< "${LDFLAGS:-}"
"${CXX:-c++}" -std=c++17 -O1 -g -fno-access-control -ffunction-sections -fdata-sections \
    "${EXTRA_CXXFLAGS[@]}" \
    -I"$TEST_DIR/../Android-App/MobiInfer-Android/app/src/main/cpp/tests/host-log" -I"$APP_CPP" -I"$SOURCE_ROOT" -I"$SOURCE_ROOT/src" \
    -I"$SOURCE_ROOT/include" -I"$SOURCE_ROOT/common" -I"$SOURCE_ROOT/vendor" \
    -I"$SOURCE_ROOT/ggml/include" -I"$SOURCE_ROOT/tools/mtmd" \
    "$TEST_DIR/test-jni-minicpm5-prompt.cpp" \
    "$APP_CPP/jni_dense_chat.cpp" "$APP_CPP/jni_dense_helpers.cpp" "$APP_CPP/jni_dense_lifecycle.cpp" \
    -Wl,--gc-sections -Wl,--wrap=llama_decode -Wl,--wrap=llama_memory_clear \
    "${EXTRA_LDFLAGS[@]}" -L"$BUILD_ROOT/bin" -Wl,-rpath,"$BUILD_ROOT/bin" \
    -lllama-common -lmtmd -lllama -lggml -lggml-base -pthread \
    -o "$DENSE_PROMPT_TMP/test-jni-minicpm5-prompt"
"$DENSE_PROMPT_TMP/test-jni-minicpm5-prompt" "$SOURCE_ROOT/models/templates/MiniCPM5-15B-A2.5B.jinja"
