#!/usr/bin/env bash
# Host-only contract & 0-ULP numerical parity test for DFlash2 optimizations:
#   Part 1: Row 1..n_draft LM-head/TOP_K slice + post-GET_ROWS positive f_logit_scale
#   Part 2: Fused DFlash2 dynamic grouped causal 1D conv (HTP_FUSE_DFLASH2_CONV)
# Links real htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp, ggml.c, ggml-quants.c.
# No Hexagon SDK, DSP, or device is touched.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
source "$HERE/htp-fusion-srcs.sh"
GGML_SRC=$(cd "$HEX_DIR/.." && pwd)
GGML_INC=$(cd "$GGML_SRC/../include" && pwd)

CC=${CC:-cc}
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-dflash2-opt.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml.c" -o "$TMP/ggml.o"

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml-quants.c" -o "$TMP/ggml-quants.o"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -Werror \
    -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    "$HERE/test-dflash2-opt.cpp" \
    "${HTP_FUSION_SRCS[@]}" \
    "$HEX_DIR/htp-kparams.cpp" \
    "$HEX_DIR/htp-kparams-mm.cpp" \
    "$HEX_DIR/htp-kparams-attn.cpp" \
    "$HEX_DIR/htp-kparams-conv.cpp" \
    "$HEX_DIR/htp-opnode.cpp" \
    "$TMP/ggml.o" "$TMP/ggml-quants.o" \
    -lm -lpthread \
    -o "$TMP/test-dflash2-opt"

"$TMP/test-dflash2-opt"
