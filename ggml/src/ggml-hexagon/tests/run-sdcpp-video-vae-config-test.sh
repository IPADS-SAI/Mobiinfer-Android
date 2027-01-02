#!/usr/bin/env bash
# Host-only unit test runner for vendored sdcpp Video VAE HMX epilogue ABI,
# 4-buffer 2D solver VTCM sizing, and unified SD_HEXAGON_* config toggles.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../../../.." && pwd)
CXX=${CXX:-c++}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ggml-hex-sdcpp-video-vae.XXXXXX")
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

SD_HEX_DIR="$SDCPP_SOURCE_DIR/ggml/src/ggml-hexagon"
SD_HTP_DIR="$SD_HEX_DIR/htp"
for req in htp-ops.h matmul-ops.h unary-ops.h hex-common.h; do
    if [[ ! -f "$SD_HTP_DIR/$req" ]]; then
        echo "run-sdcpp-video-vae-config-test: missing $req under SDCPP_SOURCE_DIR=$SDCPP_SOURCE_DIR" >&2
        exit 1
    fi
done

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror ${CXXFLAGS:-} ${LDFLAGS:-} \
    -D__fp16=uint16_t -D_Float16=uint16_t \
    -I "$SDCPP_SOURCE_DIR/ggml/src" \
    -I "$SDCPP_SOURCE_DIR/ggml/include" \
    -I "$SD_HEX_DIR" \
    -I "$SD_HTP_DIR" \
    "$HERE/test-sdcpp-video-vae-config.cpp" \
    -o "$TMP/test-sdcpp-video-vae-config"

"$TMP/test-sdcpp-video-vae-config"
