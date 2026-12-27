#!/usr/bin/env bash
# Host-only unit test for non-32-aligned K float tiled repacking and zero-padding.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_SRC=$(cd "$HEX_DIR/.." && pwd)
GGML_INC=$(cd "$GGML_SRC/../include" && pwd)

CC=${CC:-cc}
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-repack-unaligned-k.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml.c" -o "$TMP/ggml.o"

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml-quants.c" -o "$TMP/ggml-quants.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-function \
    -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    -c "$HEX_DIR/htp-repack.cpp" -o "$TMP/htp-repack.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-function \
    -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    -c "$HEX_DIR/htp-repack-kquant-iq.cpp" -o "$TMP/htp-repack-kquant-iq.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    "$HERE/test-repack-unaligned-k.cpp" \
    "$TMP/htp-repack.o" "$TMP/htp-repack-kquant-iq.o" "$TMP/ggml.o" "$TMP/ggml-quants.o" \
    -lm -lpthread \
    -o "$TMP/test-repack-unaligned-k"

"$TMP/test-repack-unaligned-k"
