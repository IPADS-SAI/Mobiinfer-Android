#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v79, v81, v85) accuracy, timing, and ISA/spill audit
# for GDN decode kernels (gdn_step_scalar_128_rows_f32, gdn_step_scalar_f32, gdn_step_kda_f32).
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
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-gdn-decode-sim.XXXXXX")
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

# Extract exact production GDN decode helpers from gated-delta-net-ops.c
python3 - "$HEX_DIR/htp/gated-delta-net-ops.c" "$TMP/stubs/gdn_decode_extracted.h" << 'EOF'
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
lines = open(src_path, "r", encoding="utf-8").readlines()

start = None
for i, line in enumerate(lines):
    if "gdn_mul_dot_f32(" in line and "static" in line:
        start = i
        break
if start is None:
    raise SystemExit("ERROR: gdn_mul_dot_f32 not found")

# Find end of gdn_step_scalar_f32
sc_start = None
for i in range(start, len(lines)):
    if "gdn_step_scalar_f32(" in lines[i] and "static" in lines[i]:
        sc_start = i
        break
if sc_start is None:
    raise SystemExit("ERROR: gdn_step_scalar_f32 not found")

depth = 0
seen = False
end = None
for i in range(sc_start, len(lines)):
    for ch in lines[i]:
        if ch == "{":
            depth += 1
            seen = True
        elif ch == "}":
            depth -= 1
            if seen and depth == 0:
                end = i + 1
                break
    if end is not None:
        break
if end is None:
    raise SystemExit("ERROR: unmatched braces for gdn_step_scalar_f32")

with open(dst_path, "w", encoding="utf-8") as f:
    f.writelines(lines[start:end])
EOF

for ARCH in $ARCHS; do
    echo "================ Testing GDN decode HVX suite on Hexagon $ARCH ================"
    ELF="$TMP/test-gdn-decode-$ARCH"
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
        "$HERE/test-gdn-decode-phase1b-sim.c" -lhexagon -lm \
        -o "$ELF"

    # Disassembly & ISA audit on all noinline GDN decode symbols
    python3 - "$ARCH" "$HBIN/hexagon-llvm-objdump" "$ELF" << 'EOF'
import re, subprocess, sys

arch, objdump, elf = sys.argv[1], sys.argv[2], sys.argv[3]
syms = [
    "gdn_step_scalar_128_rows_f32",
    "call_step_scalar_generic",
    "call_step_kda_generic",
]
for sym in syms:
    dis = subprocess.check_output([objdump, "-d", f"--disassemble-symbols={sym}", elf], text=True)
    if f"<{sym}>:" not in dis:
        raise SystemExit(f"ERROR [{arch}]: missing symbol {sym} (inlined?)")
    pkts = dis.count("}")
    if pkts == 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has 0 packets")
    if "#0x5082" in dis:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains forbidden #0x5082 qf16 literal")
    in_l = False
    pend = None
    loop_st = 0
    cur_qf32 = 0
    pkt = []
    for line in dis.splitlines():
        ma = re.match(r"\s*([0-9a-f]+):", line)
        addr = int(ma.group(1), 16) if ma else None
        if pend is not None and addr is not None and addr >= pend:
            in_l = True
            pend = None
        ml = re.search(r"loop0\(0x([0-9a-f]+),", line)
        if ml:
            pend = int(ml.group(1), 16)
        if in_l and re.search(r"vmem\(r29[^)]*\)\s*=", line):
            loop_st += 1
        if ":endloop0" in line:
            in_l = False
            pend = None
        if "{" in line:
            pkt = [line]
        elif pkt:
            pkt.append(line)
        if "}" in line and pkt:
            txt = "\n".join(pkt)
            mc = re.search(r"\b(v\d+)\.cur\s*=\s*vmem\(r29", txt)
            if mc and re.search(rf"\b{mc.group(1)}\.qf32\b", txt):
                cur_qf32 += 1
            pkt = []
    sp = len(re.findall(r"vmem\(r29", dis))
    af = next((m.group(1) for m in [re.search(r"allocframe\(#(0x[0-9a-f]+)\)", dis)] if m), "0x0")
    print(f"  AUDIT [{arch}] {sym:28s}: pkts={pkts:3d} frame={af:6s} sp={sp:2d} loop_st={loop_st} cur_qf32={cur_qf32}")
    if cur_qf32 != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has cur_qf32={cur_qf32}")
    if sym == "gdn_step_scalar_128_rows_f32" and loop_st != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has loop_st={loop_st}")
EOF

    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" "-m$ARCH" --timing "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS: all GDN decode HVX tests passed$" "$SIM_LOG"; then
        echo "ERROR: hexagon-sim did not report PASS on $ARCH" >&2
        exit 1
    fi
done
