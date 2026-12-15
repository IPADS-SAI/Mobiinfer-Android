#!/usr/bin/env bash
# Host-only unit test runner for fused GDN gate/beta prep (HTP_FUSE_GDN_GATE_PREP).
# No Hexagon SDK, DSP, or device is touched; only a host C++ compiler is needed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/gdn-gate-prep.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I "$HERE/.." \
    -I "$HERE/../htp" \
    "$HERE/test-gdn-gate-prep.cpp" \
    -lm \
    -o "$TMP/test-gdn-gate-prep"

"$TMP/test-gdn-gate-prep"
