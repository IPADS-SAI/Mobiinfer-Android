#!/usr/bin/env bash
# Host-only C++17 integration test for P0 HTP fusion & #5 VTCM Pin quick-wins bundle.
# Links real ggml.c, ggml-quants.c, htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
source "$HERE/htp-fusion-srcs.sh"
GGML_SRC=$(cd "$HEX_DIR/.." && pwd)
GGML_INC=$(cd "$GGML_SRC/../include" && pwd)

CC=${CC:-cc}
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-fusion-vtcm-quickwins.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml.c" -o "$TMP/ggml.o"

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml-quants.c" -o "$TMP/ggml-quants.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wno-unused-function \
    -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    "$HERE/test-fusion-vtcm-quickwins.cpp" \
    "${HTP_FUSION_SRCS[@]}" \
    "$HEX_DIR/htp-kparams.cpp" \
    "$HEX_DIR/htp-kparams-mm.cpp" \
    "$HEX_DIR/htp-kparams-attn.cpp" \
    "$HEX_DIR/htp-kparams-conv.cpp" \
    "$HEX_DIR/htp-opnode.cpp" \
    "$TMP/ggml.o" "$TMP/ggml-quants.o" \
    -lm -lpthread \
    -o "$TMP/test-fusion-vtcm-quickwins"

"$TMP/test-fusion-vtcm-quickwins"
