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

export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"
if command -v setarch >/dev/null 2>&1 && setarch "$(uname -m)" -R true 2>/dev/null; then
    setarch "$(uname -m)" -R "$TMP/test-p1i-dsp-shaping"
else
    "$TMP/test-p1i-dsp-shaping"
fi
