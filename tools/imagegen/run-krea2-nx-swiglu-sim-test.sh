#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73/v75/v79/v81) parity, timing, and ISA/spill audit
# for Krea 2 Phase 2 HTP_MM_EPI_NX_SWIGLU HVX epilogue & VTCM layout builder.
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
    TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-krea2-nx-swiglu-${ARCH}.XXXXXX")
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
enum { QURT_PMUCNT0 = 0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0u; }
EOF
    for h in qurt_memory.h HAP_compute_res.h; do
        echo "#pragma once" > "$TMP/stubs/$h"
    done
    cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
#include <stdint.h>
static inline uint64_t HAP_perf_get_qtimer_count(void) { return 0ull; }
EOF
    printf "#pragma once\n#include <stdint.h>\ntypedef uint32_t qurt_thread_t;\n" > "$TMP/stubs/qurt_thread.h"
    printf "#pragma once\nstatic inline void qurt_futex_wake(void * addr, int n) { (void)addr; (void)n; }\n" > "$TMP/stubs/qurt_futex.h"
    printf "#pragma once\n#define FARF(level, ...) ((void)0)\n" > "$TMP/stubs/HAP_farf.h"

    cat > "$TMP/stubs/dma-queue.h" << 'EOF'
#pragma once
#define HTP_DMA_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdbool.h>
typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst; dma_addr_t src; } dma_desc_t;
typedef struct dma_queue_s { int dummy; } dma_queue;
typedef dma_queue * dma_queue_t;
#define dma_make_data(dst, src) ((dma_desc_t){ (dma_addr_t)(uintptr_t)(dst), (dma_addr_t)(uintptr_t)(src) })
static inline bool dma_queue_push(dma_queue * q, dma_desc_t d, size_t dst_s, size_t src_s, size_t w, size_t h) {
    (void)q;
    uint8_t * dp = (uint8_t *)(uintptr_t)d.dst;
    const uint8_t * sp = (const uint8_t *)(uintptr_t)d.src;
    for (size_t r = 0; r < h; ++r) memcpy(dp + r * dst_s, sp + r * src_s, w);
    return true;
}
static inline dma_desc_t dma_queue_pop(dma_queue * q) { (void)q; return (dma_desc_t){0, 0}; }
static inline void dma_queue_flush(dma_queue * q) { (void)q; }
EOF

    local XQF_FLAGS=()
    case "$ARCH" in
        v79|v81|v85) XQF_FLAGS=(-mllvm -enable-xqf-gen=true) ;;
    esac

    "$HBIN/hexagon-clang" "-m${ARCH}" -mhvx -mhvx-length=128B -O3 -DNDEBUG \
        "${XQF_FLAGS[@]}" \
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test_krea2_nx_swiglu_sim.c" -lhexagon -lm \
        -o "$TMP/test_krea2_nx_swiglu_sim"

    echo "=== [$ARCH] Functional parity & VTCM layout ==="
    "$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test_krea2_nx_swiglu_sim" | tee "$TMP/parity.out"
    grep -q "test_krea2_nx_swiglu_sim: PASS" "$TMP/parity.out"

    echo "=== [$ARCH] Timing sanity (--timing --bench-only) ==="
    "$HBIN/hexagon-sim" "-m${ARCH}" --timing "$TMP/test_krea2_nx_swiglu_sim" -- --bench-only | tee "$TMP/bench.out"
    grep -q "test_krea2_nx_swiglu_sim: BENCH_PASS" "$TMP/bench.out"

    echo "=== [$ARCH] ISA / Spill / XQF audit ==="
    ARCH="$ARCH" BIN="$TMP/test_krea2_nx_swiglu_sim" OBJDUMP="$HBIN/hexagon-llvm-objdump" python3 - << 'PY'
import os, re, subprocess, sys

arch = os.environ["ARCH"]
arch_num = int(arch[1:])
out = subprocess.check_output([os.environ["OBJDUMP"], "-d", os.environ["BIN"]], text=True, errors="ignore")
funcs = {}
cur = None
pkts = spills = bad_5082 = bad_cur_qf32 = 0
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
    if m:
        if cur is not None:
            funcs[cur] = (pkts, spills, bad_5082, bad_cur_qf32)
        cur = m.group(1)
        pkts = spills = bad_5082 = bad_cur_qf32 = 0
        continue
    if cur is None:
        continue
    if "{" in line:
        pkts += 1
    if "vmem(r29" in line or "vmemu(r29" in line or "vmem(r30" in line or "vmemu(r30" in line:
        spills += 1
    if "#0x5082" in line:
        bad_5082 += 1
    if arch_num < 81 and ".cur" in line and "qf32" in line:
        bad_cur_qf32 += 1
if cur is not None:
    funcs[cur] = (pkts, spills, bad_5082, bad_cur_qf32)

for target in (
    "hvx_hmx_tiles_swiglu_to_f32_col_chunk",
    "hvx_hmx_tiles_swiglu_to_f32_odd_row",
    "hvx_hmx_tiles_swiglu_to_f32_even_rows",
):
    if target not in funcs:
        print(f"FAIL [{arch}] missing symbol: {target}")
        sys.exit(1)
    p, s, b, cq = funcs[target]
    print(f"  [{arch}] {target}: pkts={p} spills={s} #0x5082={b} cur_qf32={cq}")
    if p == 0 or s != 0 or b != 0 or cq != 0:
        print(f"FAIL [{arch}] {target} failed audit!")
        sys.exit(1)
print(f"AUDIT PASS [{arch}]")
PY
}

for a in $ARCHS; do
    run_one_arch "$a"
done
echo "ALL ARCHS PASS: $ARCHS"
