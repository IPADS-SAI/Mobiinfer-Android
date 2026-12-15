#!/usr/bin/env bash
# Host-only unit test runner for Q2_K 4-row tiled HVX dot + fused vdmpyacc + dispatch.
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-q2k-4row.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -D__fp16=uint16_t \
    -I "$GGML_DIR/include" \
    -I "$GGML_DIR/src" \
    -I "$HEX_DIR" \
    -I "$HEX_DIR/htp" \
    "$HERE/test-q2k-4row-hvx.cpp" \
    -lm \
    -o "$TMP/test-q2k-4row-hvx"

"$TMP/test-q2k-4row-hvx"
