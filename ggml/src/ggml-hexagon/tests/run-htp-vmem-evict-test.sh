#!/usr/bin/env bash
# Host-only unit test & Qwen4 40-layer cyclic trace replay for htp-vmem-evict.h.
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-vmem-evict.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/../htp" \
    "$HERE/test-htp-vmem-evict.cpp" \
    -o "$TMP/test-htp-vmem-evict"

"$TMP/test-htp-vmem-evict"
