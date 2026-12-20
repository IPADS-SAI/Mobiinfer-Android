#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v79, v81, v85) accuracy, timing, and ISA/spill audit
# for top_k_small_256_hvx, dsv4_hc_post_apply_sigmoid_f32, and dflash2 conv helpers.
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
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-topk_dflash_hc-sim.XXXXXX")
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

# Extract exact production functions from argsort-ops.c, dsv4-hc-ops.c, binary-ops.c
python3 - "$HEX_DIR/htp" "$TMP/stubs/topk_dflash_hc_extracted.h" << 'EOF'
import sys

htp_dir, dst_path = sys.argv[1], sys.argv[2]

def extract_range(path, start_pat, end_fn_pat):
    lines = open(path, "r", encoding="utf-8").readlines()
    s = next(i for i, l in enumerate(lines) if start_pat in l)
    ef = next(i for i in range(s, len(lines)) if end_fn_pat in lines[i])
    depth = 0
    seen = False
    e = None
    for i in range(ef, len(lines)):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0:
                    e = i + 1
                    break
        if e is not None:
            break
    if e is None:
        raise SystemExit(f"ERROR: unmatched braces for {end_fn_pat} in {path}")
    return "".join(lines[s:e])

parts = [
    extract_range(f"{htp_dir}/argsort-ops.c", "hvx_f32_to_sort_key_u32(", "top_k_small_256_hvx("),
    extract_range(f"{htp_dir}/dsv4-hc-ops.c", "dsv4_hc_post_apply_sigmoid_f32(", "dsv4_hc_post_apply_sigmoid_f32("),
    extract_range(f"{htp_dir}/binary-ops.c", "dflash2_hvx_add_f32(", "hvx_dflash2_conv_tok_general("),
]
open(dst_path, "w", encoding="utf-8").write("\n\n".join(parts) + "\n")
EOF

for ARCH in $ARCHS; do
    echo "================ Testing topk / dflash2 / hc-sigmoid on Hexagon $ARCH ================"
    ELF="$TMP/test-topk_dflash_hc-$ARCH"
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
        "$HERE/test-topk-dflash-hc-sig-sim.c" -lhexagon -lm \
        -o "$ELF"

    python3 - "$ARCH" "$HBIN/hexagon-llvm-objdump" "$ELF" << 'EOF'
import re, subprocess, sys

arch, objdump, elf = sys.argv[1], sys.argv[2], sys.argv[3]
syms = [
    "top_k_small_256_hvx",
    "dsv4_hc_post_apply_sigmoid_f32",
    "hvx_dflash2_conv_tok_k2_g16",
    "hvx_dflash2_conv_tok_multi_aligned",
    "hvx_dflash2_conv_tok_general",
]
for sym in syms:
    dis = subprocess.check_output([objdump, "-d", f"--disassemble-symbols={sym}", elf], text=True)
    if f"<{sym}>:" not in dis:
        raise SystemExit(f"ERROR [{arch}]: missing symbol {sym}")
    pkts = dis.count("}")
    if pkts == 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has 0 packets")
    if "#0x5082" in dis:
        raise SystemExit(f"ERROR [{arch}]: {sym} contains forbidden #0x5082")
    in_l = False; pend = None; loop_sp = 0; loop_st = 0; cur_qf32 = 0
    pkt = []
    for line in dis.splitlines():
        ma = re.match(r"\s*([0-9a-f]+):", line)
        addr = int(ma.group(1), 16) if ma else None
        if pend is not None and addr is not None and addr >= pend:
            in_l = True; pend = None
        ml = re.search(r"loop0\(0x([0-9a-f]+),", line)
        if ml: pend = int(ml.group(1), 16)
        if in_l and ("vmem(r29" in line or "vmem(r30" in line):
            loop_sp += 1
            if re.search(r"vmem\(r(?:29|30)[^)]*\)\s*=", line):
                loop_st += 1
        if ":endloop0" in line:
            in_l = False; pend = None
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
    print(f"  AUDIT [{arch}] {sym:34s}: pkts={pkts:3d} frame={af:6s} vmem={sp:2d} loop={loop_sp:2d}(st={loop_st}) cur_qf32={cur_qf32}")
    if cur_qf32 != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has cur_qf32={cur_qf32}")
    if sym in ("top_k_small_256_hvx", "dsv4_hc_post_apply_sigmoid_f32") and loop_sp != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has loop_sp={loop_sp}")
EOF

    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" "-m$ARCH" --timing "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS: all topk / dflash2 / hc-sigmoid HVX tests passed$" "$SIM_LOG"; then
        echo "ERROR: hexagon-sim did not report PASS on $ARCH" >&2
        exit 1
    fi
done
