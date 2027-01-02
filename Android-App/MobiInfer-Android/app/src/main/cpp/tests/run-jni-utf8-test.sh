#!/usr/bin/env bash
# Host-only unit test runner for jni_utf8.h.
# No Android NDK or device is touched; only a host C++17 compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../../../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/jni-utf8-test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/.." -I "$ROOT/vendor" \
    "$HERE/test-jni-utf8.cpp" \
    -o "$TMP/test-jni-utf8"

"$TMP/test-jni-utf8"
