#!/usr/bin/env bash
# Host-only unit test runner for minicpm47_moe_config.h DDTree policy helpers.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../../../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ddtree-config-test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/.." \
    -I "$ROOT/vendor" \
    "$HERE/test-ddtree-config.cpp" \
    -o "$TMP/test-ddtree-config"

"$TMP/test-ddtree-config"
