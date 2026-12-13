#!/usr/bin/env bash
# Host-only unit test runner for ggml-hexagon-skel.h.
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-skel.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/.." \
    "$HERE/test-skel-select.cpp" \
    -o "$TMP/test-skel-select"

"$TMP/test-skel-select"
