#!/usr/bin/env bash
# Host-only unit test runner for jni_guard.h and tools/imagegen/c_abi_guard.h.
# No Android NDK or device is touched; only a host C++17 compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/jni-c-abi-guard-test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/.." \
    -I "$REPO_ROOT/tools/imagegen" \
    "$HERE/test-jni-c-abi-guard.cpp" \
    -o "$TMP/test-jni-c-abi-guard"

"$TMP/test-jni-c-abi-guard"
