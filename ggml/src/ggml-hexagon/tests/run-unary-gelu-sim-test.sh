#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v79, v81, v85) accuracy, in-place parity, timing,
# and 0-spill ISA audit for 4-way ILP hvx_gelu_f32_aa and hvx_gelu_quick_f32_aa.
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

ARCHS="${1:-v73 v79 v81 v85}"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-unary-gelu-sim.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/stubs"

cat > "$TMP/stubs/qurt.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
enum {
    QURT_PMUCNT0 = 0, QURT_PMUCNT1 = 1, QURT_PMUCNT2 = 2, QURT_PMUCNT3 = 3,
    QURT_PMUCNT4 = 4, QURT_PMUCNT5 = 5, QURT_PMUCNT6 = 6, QURT_PMUCNT7 = 7,
};
static inline uint32_t qurt_pmu_get(int id) { (void) id; return 0; }
EOF
cat > "$TMP/stubs/qurt_memory.h" << 'EOF'
#pragma once
EOF
cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF

python3 - "$HEX_DIR/htp/unary-ops.c" "$TMP/stubs/unary_gelu_extracted.h" << 'EOF'
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
lines = open(src_path, "r", encoding="utf-8").readlines()
s = next(i for i, l in enumerate(lines) if "hvx_vec_gelu_f32(" in l and "static" in l)
ef = next(i for i in range(s, len(lines)) if "hvx_gelu_quick_f32_aa(" in lines[i] and "static" in lines[i])
depth = 0; seen = False; e = None
for i in range(ef, len(lines)):
    for ch in lines[i]:
        if ch == "{": depth += 1; seen = True
        elif ch == "}":
            depth -= 1
            if seen and depth == 0: e = i + 1; break
    if e is not None: break
if e is None:
    raise SystemExit("ERROR: unmatched braces for hvx_gelu_quick_f32_aa")
open(dst_path, "w", encoding="utf-8").writelines(lines[s:e])
EOF

for ARCH in $ARCHS; do
    echo "================ Testing 4-way GELU / GELU_QUICK HVX on Hexagon $ARCH ================"
    ELF="$TMP/test-unary-gelu-$ARCH"
    EXTRA_FLAGS=()
    if [ "$ARCH" != "v73" ] && [ "$ARCH" != "v75" ]; then
        EXTRA_FLAGS+=(-mllvm -enable-xqf-gen=true)
    fi
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx \
        "${EXTRA_FLAGS[@]}" -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-unary-gelu-sim.c" -lhexagon -lm \
        -o "$ELF"

    python3 - "$ARCH" "$HBIN/hexagon-llvm-objdump" "$ELF" << 'EOF'
import re, subprocess, sys

arch, objdump, elf = sys.argv[1], sys.argv[2], sys.argv[3]
for sym in ("hvx_gelu_f32_aa", "hvx_gelu_quick_f32_aa"):
    dis = subprocess.check_output([objdump, "-d", f"--disassemble-symbols={sym}", elf], text=True)
    if f"<{sym}>:" not in dis:
        raise SystemExit(f"ERROR [{arch}]: missing symbol {sym}")
    pkts = dis.count("}")
    if pkts == 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has 0 packets")
    if "#0x5082" in dis:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains forbidden #0x5082")
    in_l = False; pend = None; loop_sp = 0; cur_qf32 = 0; pkt = []
    for line in dis.splitlines():
        ma = re.match(r"\s*([0-9a-f]+):", line)
        addr = int(ma.group(1), 16) if ma else None
        if pend is not None and addr is not None and addr >= pend:
            in_l = True; pend = None
        ml = re.search(r"loop0\(0x([0-9a-f]+),", line)
        if ml: pend = int(ml.group(1), 16)
        if in_l and ("vmem(r29" in line or "vmem(r30" in line):
            loop_sp += 1
        if ":endloop0" in line: in_l = False; pend = None
        if "{" in line: pkt = [line]
        elif pkt: pkt.append(line)
        if "}" in line and pkt:
            txt = "\n".join(pkt)
            mc = re.search(r"\b(v\d+)\.cur\s*=\s*vmem\(r29", txt)
            if mc and re.search(rf"\b{mc.group(1)}\.qf32\b", txt):
                cur_qf32 += 1
            pkt = []
    sp = len(re.findall(r"vmem\(r29|vmem\(r30", dis))
    af = next((m.group(1) for m in [re.search(r"allocframe\(#(0x[0-9a-f]+)\)", dis)] if m), "0x0")
    print(f"  AUDIT [{arch}] {sym:24s}: pkts={pkts:3d} frame={af:5s} vmem={sp:2d} loop={loop_sp:2d} cur_qf32={cur_qf32}")
    if cur_qf32 != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has cur_qf32={cur_qf32}")
    if sp != 0 or loop_sp != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has spills vmem={sp} loop={loop_sp}")
EOF

    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" "-m$ARCH" --timing "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS: all unary gelu / gelu_quick HVX tests passed$" "$SIM_LOG"; then
        echo "ERROR: hexagon-sim did not report PASS on $ARCH" >&2
        exit 1
    fi
done
