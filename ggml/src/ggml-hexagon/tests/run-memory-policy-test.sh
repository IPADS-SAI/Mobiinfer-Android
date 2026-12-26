#!/usr/bin/env bash
# Host-only unit test runner for ggml-hexagon-mem-policy.h (vendored sdcpp ggml).
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-mem-policy.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${SDCPP_SOURCE_DIR:-}" ]]; then
    CACHE_DIR="${IMAGEGEN_SOURCE_CACHE_DIR:-$TMP/imagegen-source}"
    SDCPP_SOURCE_DIR=$(python3 "$REPO_ROOT/tools/imagegen/prepare-sdcpp" \
        --repo-root "$REPO_ROOT" \
        --out-dir "$CACHE_DIR" \
        --format path)
fi

if [[ ! -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-mem-policy.h" || \
      ! -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-sd-config.h" ]]; then
    echo "run-memory-policy-test: missing policy/config headers under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
    exit 1
fi

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon" \
    "$HERE/test-memory-policy.cpp" \
    -o "$TMP/test-memory-policy"

"$TMP/test-memory-policy"

if [[ -f "$REPO_ROOT/tools/imagegen/test_sd_graph_cache.cpp" && \
      -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-sd-graph-cache.h" ]]; then
    "$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
        -I "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon" \
        "$REPO_ROOT/tools/imagegen/test_sd_graph_cache.cpp" \
        -o "$TMP/test-sd-graph-cache"
    "$TMP/test-sd-graph-cache"
fi
