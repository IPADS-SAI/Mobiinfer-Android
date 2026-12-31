#!/usr/bin/env bash
# Offline Hexagon simulator bit-exact parity test for H3-D8 two-bank HMX short-K dot.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
ARCH="${1:-v79}"
SRC="${H3_SDCPP_SRC:-$REPO_ROOT/.sdcpp-src}"
if [ -n "${HEXAGON_TOOLS_ROOT:-}" ] && [ -x "${HEXAGON_TOOLS_ROOT}/Tools/bin/hexagon-clang" ]; then
    HT="$HEXAGON_TOOLS_ROOT"
else
    HT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}/tools/HEXAGON_Tools/21.0.04"
fi
HBIN="$HT/Tools/bin"
if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi
if [ ! -f "$SRC/ggml/src/ggml-hexagon/htp/matmul-ops.c" ]; then
    echo "ERROR: set H3_SDCPP_SRC to the edited stable-diffusion.cpp source tree" >&2
    exit 1
fi
TMP=$(mktemp -d "${TMPDIR:-/tmp}/h3-d8-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
if ldd "$HBIN/hexagon-sim" 2>/dev/null | grep -q "libncurses.so.5 => not found"; then
    for cand in /usr/lib/x86_64-linux-gnu/libncurses.so.6 /lib/x86_64-linux-gnu/libncurses.so.6; do
        if [ -r "$cand" ]; then
            mkdir -p "$TMP/simlib"; ln -s "$cand" "$TMP/simlib/libncurses.so.5"
            export LD_LIBRARY_PATH="$TMP/simlib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; break
        fi
    done
fi
ELF="$TMP/test-d8-hmx-$ARCH"
"$HBIN/hexagon-clang" "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B -mhmx -O2 -DNDEBUG \
    -w -I "$HERE/d8-sim-stubs" -I "$SRC/ggml/src/ggml-hexagon/htp" -I "$SRC/ggml/src/ggml-hexagon" \
    -I "$SRC/ggml/src" -I "$SRC/ggml/include" \
    "$HERE/h3-v2b-sim-stubs.c" "$HERE/test_d8_hmx_sim.c" -lhexagon -lm -o "$ELF"
"$HBIN/hexagon-sim" "-m${ARCH}" "$ELF" 2>&1 | tee "$TMP/sim.out"
if grep -q "^FAIL" "$TMP/sim.out" || ! grep -q "^RESULT: PASS" "$TMP/sim.out"; then
    echo "ERROR: test_d8_hmx_sim failed on $ARCH" >&2
    exit 1
fi
