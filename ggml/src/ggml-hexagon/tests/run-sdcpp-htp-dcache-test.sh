#!/usr/bin/env bash
# Host-only unit test runner for vendored sdcpp Hexagon HTP 64B dcache range
# and dirty-overlap helpers.
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-sdcpp-dcache.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${SDCPP_SOURCE_DIR:-}" ]]; then
    CACHE_DIR="${IMAGEGEN_SOURCE_CACHE_DIR:-$TMP/imagegen-source}"
    PREP_ARGS=(--repo-root "$REPO_ROOT" --out-dir "$CACHE_DIR" --format path)
    if [[ -n "${SDCPP_SD_DIR:-}" ]]; then
        PREP_ARGS+=(--sd-dir "$SDCPP_SD_DIR")
    fi
    if [[ -n "${SDCPP_GGML_DIR:-}" ]]; then
        PREP_ARGS+=(--ggml-dir "$SDCPP_GGML_DIR")
    fi
    SDCPP_SOURCE_DIR=$(python3 "$REPO_ROOT/tools/imagegen/prepare-sdcpp" "${PREP_ARGS[@]}")
fi

SD_HTP_DIR="$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon/htp"
if [[ ! -f "$SD_HTP_DIR/htp-dcache.h" ]]; then
    echo "run-sdcpp-htp-dcache-test: missing htp-dcache.h under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
    exit 1
fi

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$SD_HTP_DIR" \
    "$HERE/test-sdcpp-htp-dcache.cpp" \
    -o "$TMP/test-sdcpp-htp-dcache"

"$TMP/test-sdcpp-htp-dcache"
