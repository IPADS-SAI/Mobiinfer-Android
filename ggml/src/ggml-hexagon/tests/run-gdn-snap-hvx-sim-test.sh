#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v79, v81) 0-ULP parity + HVX loop-spill audit
# for gdn_step_scalar_128_rows_f32 (ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c).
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

ARCHS="${1:-v73 v75 v79 v81}"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-gdn-snap-sim.XXXXXX")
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

# Extract exact production gdn_step_scalar_128_rows_f32 from gated-delta-net-ops.c
python3 - "$HEX_DIR/htp/gated-delta-net-ops.c" "$TMP/stubs/gdn_step_128_extracted.h" << 'EOF'
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
lines = open(src_path, "r", encoding="utf-8").readlines()
start = None
for i, line in enumerate(lines):
    if "gdn_step_scalar_128_rows_f32(" in line and "static" in line:
        start = i
        break
if start is None:
    raise SystemExit("ERROR: gdn_step_scalar_128_rows_f32 not found in " + src_path)

depth = 0
seen_brace = False
end = None
for i in range(start, len(lines)):
    for ch in lines[i]:
        if ch == "{":
            depth += 1
            seen_brace = True
        elif ch == "}":
            depth -= 1
            if seen_brace and depth == 0:
                end = i + 1
                break
    if end is not None:
        break
if end is None:
    raise SystemExit("ERROR: unmatched braces for gdn_step_scalar_128_rows_f32")

with open(dst_path, "w", encoding="utf-8") as f:
    f.writelines(lines[start:end])
EOF

for ARCH in $ARCHS; do
    echo "================ Testing GDN 128x128 snap_f16 HVX on Hexagon $ARCH ================"
    ELF="$TMP/test-gdn-snap-hvx-sim-$ARCH"
    "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx \
        -mllvm -enable-xqf-gen=true -fvectorize -O3 -DNDEBUG \
        -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
        -I "$TMP/stubs" \
        -I "$HEX_DIR/htp" \
        -I "$HEX_DIR" \
        -I "$GGML_DIR/src" \
        -I "$GGML_DIR/include" \
        "$HERE/test-gdn-snap-hvx-sim.c" -lhexagon -lm \
        -o "$ELF"

    # Disassembly audit: assert 0 HVX stack-spill stores inside loop0 and
    # 0 vX.cur -> .qf32 spill-reload packets in gdn_step_scalar_128_rows_f32.
    DISASM="$TMP/gdn-$ARCH.dis"
    "$HBIN/hexagon-llvm-objdump" -d --disassemble-symbols=gdn_step_scalar_128_rows_f32 "$ELF" > "$DISASM"
    python3 - "$ARCH" "$DISASM" << 'EOF'
import re, sys

arch, dis_path = sys.argv[1], sys.argv[2]
lines = open(dis_path, "r", encoding="utf-8").readlines()
in_loop = False
pending_loop_start = None
loop_spill_stores = []
cur_qf32_pkts = []
pkt = []

for line in lines:
    m_addr = re.match(r"\s*([0-9a-f]+):", line)
    addr = int(m_addr.group(1), 16) if m_addr else None
    if pending_loop_start is not None and addr is not None and addr >= pending_loop_start:
        in_loop = True
        pending_loop_start = None
    m_loop = re.search(r"loop0\(0x([0-9a-f]+),", line)
    if m_loop:
        pending_loop_start = int(m_loop.group(1), 16)
    if in_loop and re.search(r"vmem\(r29[^)]*\)\s*=", line):
        loop_spill_stores.append(line.strip())
    if ":endloop0" in line:
        in_loop = False
        pending_loop_start = None

    if "{" in line:
        pkt = [line]
    elif pkt:
        pkt.append(line)
    if "}" in line and pkt:
        txt = "\n".join(pkt)
        m_cur = re.search(r"\b(v\d+)\.cur\s*=\s*vmem\(r29", txt)
        if m_cur:
            vreg = m_cur.group(1)
            if re.search(rf"\b{vreg}\.qf32\b", txt):
                cur_qf32_pkts.append(txt)
        pkt = []

alloc = next((l.strip() for l in lines if "allocframe(#0x" in l and "allocframe(#0x0)" not in l), "none")
print(f"  [{arch}] gdn_step_scalar_128_rows_f32: loop0_spill_stores={len(loop_spill_stores)} cur_qf32_reloads={len(cur_qf32_pkts)} | {alloc}")
if loop_spill_stores:
    print("ERROR: HVX stack spill store(s) inside loop0:", file=sys.stderr)
    for s in loop_spill_stores:
        print("  " + s, file=sys.stderr)
    sys.exit(1)
if cur_qf32_pkts:
    print("ERROR: .cur -> .qf32 stack-spill reload packet(s) found:", file=sys.stderr)
    for p in cur_qf32_pkts:
        print(p, file=sys.stderr)
    sys.exit(1)
EOF

    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" "-m$ARCH" "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS: all GDN 128x128 snap_f16 HVX tests passed on $ARCH$" "$SIM_LOG"; then
        echo "ERROR: hexagon-sim did not report PASS on $ARCH" >&2
        exit 1
    fi
done
