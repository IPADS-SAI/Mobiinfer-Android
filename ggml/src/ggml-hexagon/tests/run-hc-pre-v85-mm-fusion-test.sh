#!/usr/bin/env bash
# Host-only contract unit test for:
#   Part A: Qwen4 MUL_MAT(hc_up) + DSV4_HC_PRE streaming (M <= 32 on 4/8/12 MiB) & HVX M=1..4 fusion
#   Part B: >=10 MiB VTCM (v85) HVX prefetch ring (n_prefetch=32 with >=1 MiB headroom) & <=8 MiB invariance
# Links real htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp, and ggml.c.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
source "$HERE/htp-fusion-srcs.sh"
GGML_SRC=$(cd "$HEX_DIR/.." && pwd)
GGML_INC=$(cd "$GGML_SRC/../include" && pwd)

CC=${CC:-cc}
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-hc-pre-v85-mm.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml.c" -o "$TMP/ggml.o"

"$CC" -std=gnu11 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -I "$GGML_INC" -I "$GGML_SRC" \
    -c "$GGML_SRC/ggml-quants.c" -o "$TMP/ggml-quants.o"

"$CXX" -std=c++17 -O2 -DGGML_VERSION=\"test\" -DGGML_COMMIT=\"test\" \
    -D__fp16=uint16_t \
    -I "$GGML_INC" -I "$GGML_SRC" -I "$HEX_DIR" -I "$HEX_DIR/htp" \
    "$HERE/test-hc-pre-v85-mm-fusion.cpp" \
    "${HTP_FUSION_SRCS[@]}" \
    "$HEX_DIR/htp-kparams.cpp" \
    "$HEX_DIR/htp-kparams-mm.cpp" \
    "$HEX_DIR/htp-kparams-attn.cpp" \
    "$HEX_DIR/htp-kparams-conv.cpp" \
    "$HEX_DIR/htp-opnode.cpp" \
    "$TMP/ggml.o" "$TMP/ggml-quants.o" \
    -lm -lpthread \
    -o "$TMP/test-hc-pre-v85-mm-fusion"

"$TMP/test-hc-pre-v85-mm-fusion"
