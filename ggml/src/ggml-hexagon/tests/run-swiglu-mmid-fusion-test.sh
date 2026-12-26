#!/usr/bin/env bash
# Host-only unit test runner for SWIGLU + MUL_MAT_ID operator fusion.
# Compiles and links against the real htp-fusion.cpp and htp-opnode.cpp on the host.
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
source "$HERE/htp-fusion-srcs.sh"
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-swiglu-mmid.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -D__fp16=uint16_t \
    -I "$GGML_DIR/include" \
    -I "$GGML_DIR/src" \
    -I "$HEX_DIR" \
    -I "$HEX_DIR/htp" \
    "$HERE/test-swiglu-mmid-fusion.cpp" \
    "${HTP_FUSION_SRCS[@]}" \
    "$HEX_DIR/htp-opnode.cpp" \
    -o "$TMP/test-swiglu-mmid-fusion"

"$TMP/test-swiglu-mmid-fusion"
