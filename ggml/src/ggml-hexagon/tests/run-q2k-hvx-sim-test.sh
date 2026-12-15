#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v79, v81) 0-ULP bit-exact parity, HVX spill audit,
# and cycle benchmark for Q2_K tiled HVX dot (32x1/32x2/32x4) and Q8_1_S16 activation quantizer.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

ARCHS="${1:-v73 v79 v81}"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-q2k-hvx-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0; }
EOF
cat > "$TMP/stubs/qurt_memory.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/qurt_thread.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
EOF
cat > "$TMP/stubs/qurt_futex.h" << 'EOF'
#pragma once
static inline void qurt_futex_wake(void * addr, int n) { (void)addr; (void)n; }
EOF
cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_compute_res.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef struct dma_queue_s * dma_queue_t;
typedef struct dma_queue_s dma_queue;
typedef uint64_t dma_addr_t;
EOF

for ARCH in $ARCHS; do
    echo "================ Testing Q2_K HVX on Hexagon $ARCH ================"
    ELF="$TMP/test-q2k-hvx-sim-$ARCH"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx \
        -mllvm -enable-xqf-gen=true -fvectorize -O2 -DNDEBUG \
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-q2k-hvx-sim.c" -lhexagon -lm \
        -o "$ELF"

    for sym in tiled_vec_dot_q2_k_32x1 tiled_vec_dot_q2_k_32x2 tiled_vec_dot_q2_k_32x4 quantize_row_f32_q8_1_s16_tiled; do
        spills=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF" | grep -c "vmem(r29" || true)
        loop_spills=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF" | awk "/loop0/,/endloop0/" | grep -c "vmem(r29" || true)
        alloc=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "  [%-3s] %-32s: spills=%2d (loop0=%d) | %s\n" "$ARCH" "$sym" "$spills" "$loop_spills" "$alloc"
        if [ "$ARCH" = "v81" ] && { [ "$sym" = "tiled_vec_dot_q2_k_32x1" ] || [ "$sym" = "tiled_vec_dot_q2_k_32x4" ]; }; then
            if [ "$spills" -ne 0 ]; then
                echo "ERROR: unexpected HVX spill in $sym on v81" >&2
                exit 1
            fi
        fi
        if [ "$sym" = "tiled_vec_dot_q2_k_32x1" ] && [ "$spills" -ne 0 ]; then
            echo "ERROR: unexpected HVX spill in $sym on $ARCH" >&2
            exit 1
        fi
    done

    SIM_ARGS=("-m$ARCH")
    if [ "$ARCH" = "v81" ]; then
        SIM_ARGS+=("--timing")
    fi
    "$HBIN/hexagon-sim" "${SIM_ARGS[@]}" "$ELF"
done
