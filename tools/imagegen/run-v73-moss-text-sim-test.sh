#!/usr/bin/env bash
# Multi-arch Hexagon simulator (default: v73; overridable via HVX_ARCHS="v73 v75 v79 v81")
# verification for mid-range v73 VTCM/HMX resilience and HVX F16 fallback kernel parity.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SDCPP_SRC_DIR="${SDCPP_SRC_DIR:-}"
if [ -z "$SDCPP_SRC_DIR" ] || [ ! -d "$SDCPP_SRC_DIR/ggml/src/ggml-hexagon/htp" ]; then
    echo "ERROR: set SDCPP_SRC_DIR to a prepared sdcpp src dir containing ggml/src/ggml-hexagon/htp" >&2
    exit 1
fi

HEX_DIR="$SDCPP_SRC_DIR/ggml/src/ggml-hexagon"
GGML_DIR="$SDCPP_SRC_DIR/ggml"

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/android-build-env/hexagon/6.6.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

ARCHS="${HVX_ARCHS:-v73 v75 v79 v81}"

run_one_arch() {
    local ARCH="$1"
    local TMP
    TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-v73-moss-text-${ARCH}.XXXXXX")
    trap 'rm -rf "$TMP"' RETURN
    mkdir -p "$TMP/stubs"
    if [ -n "${HEXAGON_SIM_LIB_DIR:-}" ] && [ -d "$HEXAGON_SIM_LIB_DIR" ]; then
        export LD_LIBRARY_PATH="$HEXAGON_SIM_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    if ldd "$HBIN/hexagon-sim" 2>/dev/null | grep -q "libncurses.so.5 => not found"; then
        for cand in /usr/lib/x86_64-linux-gnu/libncurses.so.6 /lib/x86_64-linux-gnu/libncurses.so.6; do
            if [ -r "$cand" ]; then
                mkdir -p "$TMP/simlib"
                ln -sf "$cand" "$TMP/simlib/libncurses.so.5"
                export LD_LIBRARY_PATH="$TMP/simlib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                break
            fi
        done
    fi

    cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
EOF
    for h in qurt_memory.h HAP_compute_res.h HAP_perf.h qurt_thread.h qurt_futex.h; do
        echo "#pragma once" > "$TMP/stubs/$h"
    done
    printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"

    cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#define HTP_DMA_H
#include <stdint.h>
#include <stddef.h>
typedef uint64_t dma_addr_t;
typedef struct dma_queue_s { int dummy; } dma_queue;
typedef dma_queue * dma_queue_t;
EOF

    local XQF_FLAGS=()
    case "$ARCH" in
        v79|v81) XQF_FLAGS=(-mllvm -enable-xqf-gen=true) ;;
    esac

    "$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 -DNDEBUG \
        "${XQF_FLAGS[@]}" \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test_v73_moss_text_sim.c" -lhexagon -lm \
        -o "$TMP/test_v73_moss_text_sim"

    echo "=== [$ARCH] v73 VTCM/HMX resilience & HVX F16 parity ==="
    timeout 60 "$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test_v73_moss_text_sim" | tee "$TMP/sim.out"
    grep -q "test_v73_moss_text_sim: PASS" "$TMP/sim.out"
}

for a in $ARCHS; do
    run_one_arch "$a"
done
echo "ALL ARCHS PASS: $ARCHS"
