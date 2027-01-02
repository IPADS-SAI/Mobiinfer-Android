#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73 / v75 / v79 / v81 / v85) parity,
# zero-spill & qf32-mix audit & cycle benchmark for IQ{2,3,5}_NL_G16 vs Q2_K/Q3_K/Q4_0/IQ4_NL.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

ARCHS="${*:-${HVX_ARCH:-v81}}"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-iq-nl-g16-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0=0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0; }
EOF
for h in qurt_memory.h qurt_thread.h HAP_perf.h HAP_compute_res.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
printf "#pragma once\nstatic inline void qurt_futex_wake(void * a, int n) { (void)a; (void)n; }\n" > "$TMP/stubs/qurt_futex.h"
printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"
cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef struct dma_queue_s * dma_queue_t;
typedef struct dma_queue_s dma_queue;
#if __HEXAGON_ARCH__ < 81
typedef uint32_t dma_addr_t;
#else
typedef uint64_t dma_addr_t;
#endif
EOF

for ARCH in $ARCHS; do
    ELF="$TMP/test-iq-nl-g16-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" = "v79" ] || [ "$ARCH" = "v81" ] || [ "$ARCH" = "v85" ]; then
        EXTRA_FLAGS+=(-mhmx)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B "${EXTRA_FLAGS[@]}" \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" -I "$HEX_DIR/htp" -I "$HEX_DIR" -I "$GGML_DIR/src" -I "$GGML_DIR/include" \
        "$HERE/test-iq-nl-g16-sim.c" -lhexagon -lm -o "$ELF"

    echo "=== AUDIT [$ARCH] HVX Stack Spill & Rule 6ae qf16-mix Instruction Audit ==="
    for sym in wrap_hmx_iq2_nl_g16 wrap_hmx_iq3_nl_g16 wrap_hmx_iq5_nl_g16 wrap_hmx_iq4_nl \
               wrap_hvx_iq2_nl_g16_32x1 wrap_hvx_iq2_nl_g16_32x2 wrap_hvx_iq2_nl_g16_32x4 \
               wrap_hvx_iq3_nl_g16_32x1 wrap_hvx_iq3_nl_g16_32x2 wrap_hvx_iq3_nl_g16_32x4 \
               wrap_hvx_iq5_nl_g16_32x1 wrap_hvx_iq5_nl_g16_32x2 wrap_hvx_iq5_nl_g16_32x4 \
               wrap_hvx_iq4nl_32x1 wrap_hvx_iq4nl_32x2 wrap_hvx_iq4nl_32x4 \
               wrap_get_rows_flat_iq2_nl_g16 hvx_dequantize_iq2_nl_g16_8blk_f32_loop wrap_get_rows_tiled_iq2_nl_g16 \
               wrap_get_rows_flat_iq3_nl_g16 hvx_dequantize_iq3_nl_g16_8blk_f32_loop wrap_get_rows_tiled_iq3_nl_g16 \
               wrap_get_rows_flat_iq5_nl_g16 hvx_dequantize_iq5_nl_g16_8blk_f32_loop wrap_get_rows_tiled_iq5_nl_g16 \
               wrap_get_rows_flat_iq4_nl wrap_get_rows_tiled_iq4_nl; do
        d=$("$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols="$sym" "$ELF")
        spills=$(echo "$d" | grep -c "vmem(r29" || true)
        qfmix=$(echo "$d" | grep -Ec 'vmpy\([^)]*\.qf16[^)]*\.hf' || true)
        pkts=$(echo "$d" | grep -c "}" || true)
        hvx_insns=$(echo "$d" | grep -Ec '\bv[0-9]+' || true)
        alloc=$(echo "$d" | grep -m1 "allocframe" | sed 's/.*allocframe/allocframe/' || echo "none")
        printf "AUDIT [%s] %-40s: spills=%3d | qf16mix=%2d | pkts=%3d | hvx=%3d | %s\n" "$ARCH" "$sym" "$spills" "$qfmix" "$pkts" "$hvx_insns" "$alloc"
        if [ "$pkts" -eq 0 ] || [ "$spills" -ne 0 ] || [ "$qfmix" -ne 0 ]; then
            echo "ERROR: missing symbol (pkts=$pkts), HVX spill ($spills), or Rule 6ae qf16-mix ($qfmix) in $sym ($ARCH)" >&2
            exit 1
        fi
        case "$sym" in
            hvx_dequantize_iq*_nl_g16_8blk_f32_loop)
                if [ "$hvx_insns" -lt 32 ]; then
                    echo "ERROR: expected HVX vectorization in $sym ($ARCH), got hvx_insns=$hvx_insns" >&2
                    exit 1
                fi
                ;;
        esac
    done

    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" -m"$ARCH" --timing "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS:" "$SIM_LOG" || grep -q "^FAIL:" "$SIM_LOG"; then
        echo "ERROR: hexagon-sim verification failed on $ARCH (missing ^PASS: or found ^FAIL:)" >&2
        exit 1
    fi
done
