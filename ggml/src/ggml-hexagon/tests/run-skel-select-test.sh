#!/usr/bin/env bash
# Host-only unit test runner for ggml-hexagon-skel.h and ggml-hexagon-image-skel.h.
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-skel.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${SDCPP_SOURCE_DIR:-}" ]]; then
    CACHE_DIR="${IMAGEGEN_SOURCE_CACHE_DIR:-$TMP/imagegen-source}"
    SDCPP_SOURCE_DIR=$(python3 "$REPO_ROOT/tools/imagegen/prepare-sdcpp" \
        --repo-root "$REPO_ROOT" \
        --out-dir "$CACHE_DIR" \
        --format path)
fi

if [[ ! -f "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/ggml-hexagon-image-skel.h" ]]; then
    echo "run-skel-select-test: missing ggml-hexagon-image-skel.h under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
    exit 1
fi

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/.." \
    -I "$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon" \
    "$HERE/test-skel-select.cpp" \
    -o "$TMP/test-skel-select"

"$TMP/test-skel-select"
