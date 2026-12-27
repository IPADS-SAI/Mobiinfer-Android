#!/usr/bin/env bash
# Host-only C++17 unit test for #4 Shared Expert / Dense FFN fusions and #5 Inter-Op VTCM pinning.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
source "$HERE/htp-fusion-srcs.sh"
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-shexp-vtcm-pin.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -D__fp16=uint16_t \
    -I "$GGML_DIR/include" \
    -I "$GGML_DIR/src" \
    -I "$HEX_DIR" \
    -I "$HEX_DIR/htp" \
    "$HERE/test-shexp-vtcm-pin.cpp" \
    "${HTP_FUSION_SRCS[@]}" \
    "$HEX_DIR/htp-opnode.cpp" \
    -o "$TMP/test-shexp-vtcm-pin"

"$TMP/test-shexp-vtcm-pin"
