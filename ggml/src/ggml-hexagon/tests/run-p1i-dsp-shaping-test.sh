#!/usr/bin/env bash
# Host-only unit test runner for P1-I.1 Adaptive DMA Transfer / Bus-Master Pacing.
# Compiles and executes both exact htp/dma-queue.h pacing logic and htp-bw-controller.h.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-p1i-shaping.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -g -Wall -Wextra -Werror -Wno-missing-field-initializers \
    -fsanitize=address,undefined \
    -I "$HERE/.." \
    "$HERE/test-p1i-dsp-shaping.cpp" \
    -o "$TMP/test-p1i-dsp-shaping"

"$TMP/test-p1i-dsp-shaping"
