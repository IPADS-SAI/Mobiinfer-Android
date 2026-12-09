#!/usr/bin/env bash
# Host-only unit test runner for ggml-hexagon-graph-cache.h
# (GGML_HEXAGON_GRAPH_CACHE_ENTRIES, per-split-uid LRU).
# No Hexagon SDK, DSP, or device is touched; only a host C++17 compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-graph-cache.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/.." \
    "$HERE/test-graph-cache.cpp" \
    -o "$TMP/test-graph-cache"

"$TMP/test-graph-cache"
