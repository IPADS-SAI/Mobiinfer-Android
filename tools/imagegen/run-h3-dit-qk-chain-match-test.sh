#!/usr/bin/env bash
# Host-side structural matcher test for the DiT attention projection chain.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)

if [ -z "${SDCPP_DIR:-}" ]; then
    if [ -d "$REPO_ROOT/.sdcpp-src/ggml/src/ggml-hexagon/htp" ]; then
        SDCPP_DIR="$REPO_ROOT/.sdcpp-src"
    elif [ -d "$REPO_ROOT/../sdcpp-dev/src/ggml/src/ggml-hexagon/htp" ]; then
        SDCPP_DIR="$REPO_ROOT/../sdcpp-dev/src"
    else
        echo "ERROR: no materialized sdcpp tree found" >&2
        exit 1
    fi
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/dit-qk-chain-match.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/ggml-version.h" <<'VH'
#define GGML_VERSION "0.0.0"
#define GGML_COMMIT  "test"
VH

cat > "$TMP/stubs.c" <<'ST'
#include "ggml.h"
#include "ggml-backend.h"
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    (void) tensor; (void) data; (void) offset; (void) size;
}
void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    (void) tensor; (void) value; (void) offset; (void) size;
}
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    (void) buffer;
    return GGML_BACKEND_BUFFER_USAGE_ANY;
}
ST
gcc -O1 -c "$TMP/stubs.c" -I"$TMP" -I"$SDCPP_DIR/ggml/include" -I"$SDCPP_DIR/ggml/src" -o "$TMP/stubs.o"

gcc -O1 -c "$SDCPP_DIR/ggml/src/ggml.c" \
    -I"$TMP" -I"$SDCPP_DIR/ggml/include" -I"$SDCPP_DIR/ggml/src" -o "$TMP/ggml.o"
gcc -O1 -c "$SDCPP_DIR/ggml/src/ggml-quants.c" -I"$TMP" -I"$SDCPP_DIR/ggml/include" -I"$SDCPP_DIR/ggml/src" -o "$TMP/ggml-quants.o"
for VAR in \
    "base:" \
    "hd64:-DT_HEAD_DIM=64 -DT_HALF=24" \
    "hd96reject:-DT_HEAD_DIM=96 -DT_HALF=32 -DT_EXPECT_REJECT"; do
    VNAME="${VAR%%:*}"
    VFLAGS="${VAR#*:}"
    # shellcheck disable=SC2086
    g++ -std=c++17 -O1 -g -Wall -Wextra -Wno-unused-parameter \
        -I"$TMP" -I"$SDCPP_DIR/ggml/include" -I"$SDCPP_DIR/ggml/src" \
        -I"$SDCPP_DIR/ggml/src/ggml-hexagon" \
        $VFLAGS "$HERE/test_h3_dit_qk_chain_match.cpp" "$TMP/ggml.o" "$TMP/ggml-quants.o" "$TMP/stubs.o" -lm -lpthread -o "$TMP/test_match_$VNAME"
    "$TMP/test_match_$VNAME"
done
