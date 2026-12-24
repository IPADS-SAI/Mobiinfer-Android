#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73/v79/v81/v85) parity, timing, and ISA/spill audit for
# hmx-mm-kernels-tiled.h MXFP4 dequant, gathered/DMA activation transfer, and SwiGLU HMX helpers.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

ARCH="${HVX_ARCH:-v81}"
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-hmx-act-swiglu-mxfp4-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum { QURT_PMUCNT0 = 0, QURT_PMUCNT1, QURT_PMUCNT2, QURT_PMUCNT3, QURT_PMUCNT4, QURT_PMUCNT5, QURT_PMUCNT6, QURT_PMUCNT7 };
static inline uint32_t qurt_pmu_get(int id) { (void)id; return 0u; }
EOF
for h in qurt_memory.h HAP_perf.h HAP_compute_res.h; do
    echo "#pragma once" > "$TMP/stubs/$h"
done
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
#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif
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

XQF_FLAGS=()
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
    "$HERE/test-hmx-act-swiglu-mxfp4-sim.c" -lhexagon -lm \
    -o "$TMP/test-hmx-act-swiglu-mxfp4-sim"

echo "=== [$ARCH] Functional parity ==="
"$HBIN/hexagon-sim" "-m${ARCH}" "$TMP/test-hmx-act-swiglu-mxfp4-sim" | tee "$TMP/parity.out"
grep -q "test-hmx-act-swiglu-mxfp4-sim: PASS" "$TMP/parity.out"

echo "=== [$ARCH] Cycle timing (--timing --bench-only) ==="
"$HBIN/hexagon-sim" "-m${ARCH}" --timing "$TMP/test-hmx-act-swiglu-mxfp4-sim" -- --bench-only | tee "$TMP/bench.out"
grep -q "test-hmx-act-swiglu-mxfp4-sim: BENCH_PASS" "$TMP/bench.out"

echo "=== [$ARCH] ISA / Spill audit ==="
OBJDUMP="$HBIN/hexagon-llvm-objdump"
ARCH="$ARCH" BIN="$TMP/test-hmx-act-swiglu-mxfp4-sim" OBJDUMP="$OBJDUMP" python3 - << 'PY'
import os, re, subprocess, sys

arch = os.environ["ARCH"]
out = subprocess.check_output([os.environ["OBJDUMP"], "-d", os.environ["BIN"]], text=True, errors="ignore")
funcs = {}
cur = None
pkts = spills = bad_5082 = 0
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
    if m:
        if cur is not None:
            funcs[cur] = (pkts, spills, bad_5082)
        cur = m.group(1)
        pkts = spills = bad_5082 = 0
        continue
    if cur is None:
        continue
    if "{" in line:
        pkts += 1
    if "vmem(r29" in line or "vmemu(r29" in line or "vmem(r30" in line or "vmemu(r30" in line:
        spills += 1
    if "#0x5082" in line:
        bad_5082 += 1
if cur is not None:
    funcs[cur] = (pkts, spills, bad_5082)

TARGETS = {
    "dequantize_tiled_weight_to_fp16_task_mxfp4":                0,
    "hvx_f32_pair_to_f16_span":                                  0,
    "hvx_f32_pair_to_f16_tail_pad":                              0,
    "hvx_f32_single_to_f16_row":                                 0,
    "hvx_swiglu_pair_f32_to_f16_span":                           0,
    "hvx_swiglu_pair_f32_to_f16_tail":                           0,
    "hvx_swiglu_single_f32_to_f16_row":                          0,
    "transfer_activation_row_pair_fp32_swiglu_to_fp16":          0,
    "transfer_activation_row_pair_fp32_swiglu_main":             0,
    "transfer_activation_row_pair_fp32_swiglu_single":           0,
}

err = 0
for name, max_spills in TARGETS.items():
    if name not in funcs:
        print(f"FAIL [{arch}] missing symbol: {name}")
        err += 1
        continue
    p, s, b = funcs[name]
    print(f"  [{arch}] {name:50s}: pkts={p:4d} spills={s:2d} (max={max_spills}) #0x5082={b}")
    if p == 0 or b != 0 or s > max_spills:
        print(f"FAIL [{arch}] {name} failed audit!")
        err += 1

if err:
    sys.exit(1)
print(f"AUDIT PASS [{arch}] ({len(TARGETS)} symbols)")
PY
