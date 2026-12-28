#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v75, v79, v81, v85) parity, guard-sentinel,
# ISA spill/XQF32 audit, and HW VTCM Pcycles benchmark for hvx-turboquant.h.
# Usage: ./run-turboquant-sim.sh [archs...]   (default: "v79 v81 v85")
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

ARCHS="${*:-v79 v81 v85}"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-turboquant-sim.XXXXXX")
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
cat > "$TMP/stubs/qurt_thread.h" << 'EOF'
#pragma once
#include <stdint.h>
typedef uint32_t qurt_thread_t;
EOF
cat > "$TMP/stubs/HAP_farf.h" << 'EOF'
#pragma once
#define FARF(level, ...) ((void)0)
EOF
cat > "$TMP/stubs/HAP_perf.h" << 'EOF'
#pragma once
EOF

for ARCH in $ARCHS; do
    echo "================ Testing TurboQuant HVX on Hexagon $ARCH ================"
    ELF="$TMP/test-turboquant-sim-$ARCH"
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
        "$HERE/test-turboquant-sim.c" -lhexagon -lm \
        -o "$ELF"

    # ISA audit: 0 HVX-PRED-SPILL, 0 stack vmem spills, 0 XQF32 hazards (v79+), 0 cur_qf32, 0 #0x5082
    python3 - "$ARCH" "$HBIN/hexagon-llvm-objdump" "$ELF" << 'EOF'
import re, subprocess, sys

arch, objdump, elf = sys.argv[1], sys.argv[2], sys.argv[3]
syms = (
    "hvx_tq_row_rms_scalar_f32",
    "hvx_tq_row_rms_f32",
    "hvx_fwht_blocks_f32_inplace",
    "hvx_tq_apply_signs_f32",
    "hvx_tq4_quantize_row_f32",
    "hvx_tq4_dequantize_row_f16",
    "hvx_tq4_dequantize_block_f16",
    "hvx_tq4_dot_f16",
    "hvx_tq3_quantize_row_f32",
    "hvx_tq3_dequantize_row_f16",
    "hvx_tq3_dequantize_block_f16",
    "hvx_tq3_dot_f16",
    "hvx_tq_qjl_encode_f32",
    "hvx_tq_qjl_dot_f16",
    "hvx_tq3_qjl_quantize_row_f32",
    "hvx_tq3_qjl_dequantize_mse_f16",
    "hvx_tq3_qjl_dot_f16",
    "hvx_tq4_qjl_quantize_row_f32",
    "hvx_tq4_qjl_dot_f16",
)
is_v79_plus = arch not in ("v73", "v75")

def parse_insn(asm):
    s = asm.replace("{", "").replace("}", "").split(":endloop")[0].strip()
    return [x.strip() for x in s.split(";") if x.strip()]

def regs_in_tok(tok):
    m = re.match(r"^v(\d+):(\d+)$", tok)
    return [f"v{m.group(1)}", f"v{m.group(2)}"] if m else [tok]

def check_xqf_hazards(dis_text):
    pkts, cur_pkt = [], []
    for line in dis_text.splitlines():
        m = re.match(r"^\s*([0-9a-fA-F]+):\s*(.*)$", line)
        if not m:
            continue
        addr, rest = m.group(1), m.group(2)
        parts = rest.split("\t")
        asm = parts[-1].strip() if len(parts) >= 2 else rest.strip()
        if asm.startswith("{"):
            cur_pkt = [(addr, asm)]
        else:
            cur_pkt.append((addr, asm))
        if "}" in asm:
            pkts.append(cur_pkt)
            cur_pkt = []
    if cur_pkt:
        pkts.append(cur_pkt)
    if not any(".qf32" in asm or ".qf16" in asm for pkt in pkts for _, asm in pkt):
        return []
    qf_live, qf_corrupt, qf_spilled, hits = set(), {}, {}, []
    for _ in range(2):
        for pkt in pkts:
            insns = [(a, sub) for a, asm in pkt for sub in parse_insn(asm)]
            for a, sub in insns:
                eq = sub.find("=")
                rhs = sub[eq + 1:].strip() if eq != -1 else sub
                for mu in re.finditer(r"\b(v\d+)(?::(\d+))?\.(qf32|qf16)\b", rhs):
                    for r in [mu.group(1)] + (["v" + mu.group(2)] if mu.group(2) else []):
                        if r in qf_corrupt:
                            hits.append((qf_corrupt[r][2], qf_corrupt[r][0], a, sub))
            nl, nc = set(qf_live), dict(qf_corrupt)
            vmem_stores, cur_defs, is_ret = [], set(), False
            for a, sub in insns:
                if "jumpr r31" in sub or "dealloc_return" in sub:
                    is_ret = True
                if "=" not in sub:
                    continue
                lhs, rhs = [x.strip() for x in sub.split("=", 1)]
                lc = re.sub(r"^if\s*\([^)]*\)\s*", "", lhs).strip()
                if lc.startswith("vmem("):
                    vmem_stores.append((a, sub, lc, rhs))
                    continue
                md = re.match(r"^(v\d+(?::\d+)?)(?:\.(qf32|sf|hf|qf16|ub|b|uh|h|uw|w|cur))?$", lc)
                if not md:
                    continue
                dr, dt = regs_in_tok(md.group(1)), md.group(2)
                if dt == "cur":
                    for r in dr: cur_defs.add(r); nl.discard(r); nc.pop(r, None)
                    continue
                if dt in ("qf32", "qf16"):
                    for r in dr: nl.add(r); nc.pop(r, None)
                    continue
                if dt is None:
                    mz = re.match(r"^vxor\((v\d+)\s*,\s*(v\d+)\)$", rhs)
                    if mz and mz.group(1) == mz.group(2):
                        for r in dr: nl.discard(r); nc.pop(r, None)
                        continue
                    if rhs.startswith("vmem(") and rhs in qf_spilled:
                        for r in dr: nl.discard(r); nc[r] = (a, sub, "vmem_reload")
                        continue
                    src_regs = []
                    for ms in re.finditer(r"\b(v\d+)(?::(\d+))?(?:\.(qf32|sf|hf|qf16|ub|b|uh|h|uw|w|cur))?\b", rhs):
                        if ms.group(3) is None:
                            src_regs.append(ms.group(1))
                            if ms.group(2): src_regs.append("v" + ms.group(2))
                    if any(r in qf_live or r in qf_corrupt for r in src_regs):
                        op = rhs.split("(")[0].strip() if "(" in rhs else "vassign"
                        for r in dr: nl.discard(r); nc[r] = (a, sub, op)
                        continue
                for r in dr: nl.discard(r); nc.pop(r, None)
            for a, sub, lc, rhs in vmem_stores:
                ms = re.match(r"^(v\d+)(\.new)?$", rhs)
                if ms and ms.group(1) not in cur_defs:
                    live_set = nl if ms.group(2) else qf_live
                    if ms.group(1) in live_set:
                        qf_spilled[lc] = (a, sub)
            if is_ret:
                qf_live, qf_corrupt = set(), {}
            else:
                qf_live, qf_corrupt = nl, nc
    return hits

for sym in syms:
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
    af_m = re.search(r"allocframe\(#(0x[0-9a-f]+)\)", dis)
    af = af_m.group(1) if af_m else "0x0"
    af_int = int(af, 16)
    pred_spill = 1 if af_int >= 0xf80 else 0
    xqf_hits = check_xqf_hazards(dis) if is_v79_plus else []
    print(f"  AUDIT [{arch}] {sym:32s}: pkts={pkts:3d} frame={af:5s} vmem={sp:2d} loop={loop_sp:2d} pred_spill={pred_spill} cur_qf32={cur_qf32} xqf32={len(xqf_hits)}")
    if cur_qf32 != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has cur_qf32={cur_qf32}")
    if pred_spill != 0:
        raise SystemExit(f"ERROR [{arch}]: {sym} has HVX-PRED-SPILL (frame={af})")
    if loop_sp != 0 or (sym != "hvx_fwht_blocks_f32_inplace" and sp != 0):
        for line in dis.splitlines():
            if "vmem(r29" in line or "vmem(r30" in line:
                print(f"        {line.strip()}")
        raise SystemExit(f"ERROR [{arch}]: {sym} has HVX stack spills vmem={sp} loop={loop_sp}")
    if xqf_hits:
        for h in xqf_hits[:5]:
            print(f"        XQF32_HAZARD: {h}")
        raise SystemExit(f"ERROR [{arch}]: {sym} has {len(xqf_hits)} XQF32 hazard(s)")
EOF

    # Run cycle-accurate timing simulation on $ARCH
    SIM_LOG="$TMP/sim-$ARCH.log"
    "$HBIN/hexagon-sim" "-m$ARCH" --timing "$ELF" | tee "$SIM_LOG"
    if ! grep -q "^PASS: all turboquant HVX tests passed$" "$SIM_LOG"; then
        echo "ERROR: hexagon-sim did not report PASS on $ARCH" >&2
        exit 1
    fi
done
