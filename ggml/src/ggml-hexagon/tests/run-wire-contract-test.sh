#!/usr/bin/env bash
# Compile the shared AP/DSP descriptors as both C11 and C++17, then run guards.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CC=${CC:-cc}
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/htp-wire-contract.XXXXXX")
trap 'rm -rf -- "$TMP"' EXIT

for mode in Debug Release; do
    opts=(-O0)
    if [[ "$mode" == Release ]]; then opts=(-O2 -DNDEBUG); fi
    "$CC" -std=c11 "${opts[@]}" -Wall -Wextra -Werror -pedantic \
        -I "$HERE/.." -I "$HERE/../../../include" \
        "$HERE/test-wire-contract.c" -o "$TMP/test-c"
    "$CXX" -x c++ -std=c++17 "${opts[@]}" -Wall -Wextra -Werror -pedantic \
        -I "$HERE/.." -I "$HERE/../../../include" \
        "$HERE/test-wire-contract.c" -o "$TMP/test-cxx"
    "$TMP/test-c"
    "$TMP/test-cxx"
done
