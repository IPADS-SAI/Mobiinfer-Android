#!/usr/bin/env bash
# Host build + run of test_h3_vae_gate_match.cpp against the sdcpp ggml sources.
# Usage: run-h3-vae-gate-match-host-test.sh --sdcpp-dir <materialized sdcpp tree> \
#          [--extra-inc <dir containing generated ggml-version.h>]
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SDCPP_DIR=""
EXTRA_INCS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --sdcpp-dir)
            SDCPP_DIR="$2"
            shift 2
            ;;
        --extra-inc)
            EXTRA_INCS+=("$2")
            shift 2
            ;;
        *)
            echo "ERROR: unknown argument $1" >&2
            exit 1
            ;;
    esac
done

if [ -z "$SDCPP_DIR" ]; then
    if [ -d "$HERE/../../.sdcpp-src/ggml/src" ]; then
        SDCPP_DIR="$HERE/../.."
    else
        echo "ERROR: --sdcpp-dir is required when .sdcpp-src is not present" >&2
        exit 1
    fi
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-vae-gate-match-host.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

CFLAGS=(-O2 -DNDEBUG -fno-strict-aliasing -ffunction-sections -fdata-sections)
INCS=(-I "$SDCPP_DIR/ggml/include" -I "$SDCPP_DIR/ggml/src" -I "$SDCPP_DIR/ggml/src/ggml-hexagon")
for d in "${EXTRA_INCS[@]}"; do
    INCS+=(-I "$d")
done

gcc "${CFLAGS[@]}" "${INCS[@]}" -c "$SDCPP_DIR/ggml/src/ggml.c" -o "$TMP/ggml.o"
gcc "${CFLAGS[@]}" "${INCS[@]}" -c "$SDCPP_DIR/ggml/src/ggml-quants.c" -o "$TMP/ggml-quants.o"
g++ -std=c++17 "${CFLAGS[@]}" "${INCS[@]}" -c "$SDCPP_DIR/ggml/src/ggml-threading.cpp" -o "$TMP/ggml-threading.o"
g++ -std=c++17 "${CFLAGS[@]}" "${INCS[@]}" -c "$HERE/test_h3_vae_gate_match.cpp" -o "$TMP/test.o"
g++ -Wl,--gc-sections "$TMP/ggml.o" "$TMP/ggml-quants.o" "$TMP/ggml-threading.o" "$TMP/test.o" -lm -lpthread -o "$TMP/test"
"$TMP/test" | tee "$TMP/out.txt"
if grep -q "^FAIL" "$TMP/out.txt" || ! grep -q "^PASS: test_h3_vae_gate_match" "$TMP/out.txt"; then
    echo "ERROR: test_h3_vae_gate_match failed" >&2
    exit 1
fi
