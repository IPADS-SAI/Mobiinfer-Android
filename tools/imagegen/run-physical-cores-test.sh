#!/usr/bin/env bash
# Host-only unit test runner for sdcpp src/core/physical_cores.h.
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/sd-physical-cores.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [[ -z "${SDCPP_SOURCE_DIR:-}" ]]; then
    CACHE_DIR="${IMAGEGEN_SOURCE_CACHE_DIR:-$TMP/imagegen-source}"
    SDCPP_SOURCE_DIR=$(python3 "$REPO_ROOT/tools/imagegen/prepare-sdcpp" \
        --repo-root "$REPO_ROOT" \
        --out-dir "$CACHE_DIR" \
        --format path)
fi

if [[ ! -f "$SDCPP_SOURCE_DIR/src/core/physical_cores.h" ]]; then
    echo "run-physical-cores-test: missing src/core/physical_cores.h under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
    exit 1
fi

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -DNDEBUG \
    -I "$SDCPP_SOURCE_DIR/src" \
    "$HERE/test_sd_physical_cores.cpp" \
    -o "$TMP/test_sd_physical_cores"

"$TMP/test_sd_physical_cores"
