#!/usr/bin/env bash
# Multi-arch Hexagon simulator (v73, v79, v81) + LTO ELF disassembly regression test
# for HVX XQF32 compliance:
#   1. Verifies cmake-toolchain.cmake forwards _HTP_LTO_CFLAG + XQF_ARGS to link flags.
#   2. Compiles & LTO-links production HVX kernels (hvx_vec_f16_to_f32_shuff,
#      hvx_ssm_conv_direct_snap_conv4, hvx_ssm_conv_decode_4, hvx_fwht_row_f32)
#      using both -flto=thin and -flto, audits the linked ELF for 0 XQF hazards
#      and 0 v*.cur->.qf32 packets, and runs exact numeric parity on hexagon-sim.
#   3. Optional mode: --audit-so <path.so> audits any built HTP skel ELF directly.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEX_DIR=$(cd "$HERE/.." && pwd)
GGML_DIR=$(cd "$HEX_DIR/../.." && pwd)

HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/env/hexagon/6.7.0.0}"
HEXAGON_TOOLS_ROOT="${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04}"
HBIN="$HEXAGON_TOOLS_ROOT/Tools/bin"

audit_elf() {
    local elf="$1"
    local label="$2"
    python3 - "$HBIN/hexagon-llvm-objdump" "$elf" "$label" << 'PY'
import re, subprocess, sys

objdump, elf, label = sys.argv[1], sys.argv[2], sys.argv[3]
out = subprocess.check_output([objdump, "-d", elf], text=True)

funcs = []
cur_fn, cur_pkts, cur_pkt = None, [], []
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
    if m:
        if cur_fn:
            if cur_pkt:
                cur_pkts.append(cur_pkt)
            funcs.append((cur_fn, cur_pkts))
        cur_fn, cur_pkts, cur_pkt = m.group(1), [], []
        continue
    if not cur_fn or "\t" not in line:
        continue
    parts = line.split("\t")
    if len(parts) < 3:
        continue
    addr, asm = parts[0].strip().rstrip(":"), parts[-1].strip()
    if asm.startswith("{"):
        cur_pkt = [(addr, asm)]
    else:
        cur_pkt.append((addr, asm))
    if "}" in asm:
        cur_pkts.append(cur_pkt)
        cur_pkt = []
if cur_fn:
    if cur_pkt:
        cur_pkts.append(cur_pkt)
    funcs.append((cur_fn, cur_pkts))

def parse_insn(asm):
    s = asm.replace("{", "").replace("}", "").split(":endloop")[0].strip()
    return [x.strip() for x in s.split(";") if x.strip()]

def regs_in_tok(tok):
    m = re.match(r"^v(\d+):(\d+)$", tok)
    return [f"v{m.group(1)}", f"v{m.group(2)}"] if m else [tok]

xqf_hits = {}
cur_qf32_hits = []

for fn, pkts in funcs:
    qf_live = set()
    qf_corrupt = {}
    qf_spilled = {}
    fn_hits = []
    for it in range(2):
        for pkt in pkts:
            pkt_text = " ".join(asm for _, asm in pkt)
            if it == 0:
                m_cur = re.search(r"\b(v\d+)\.cur\s*=\s*vmem\(", pkt_text)
                if m_cur and re.search(rf"\b{m_cur.group(1)}\.(qf32|qf16)\b", pkt_text):
                    cur_qf32_hits.append((fn, pkt[0][0], pkt_text))
            insns = [(a, sub) for a, asm in pkt for sub in parse_insn(asm)]
            for a, sub in insns:
                eq = sub.find("=")
                rhs = sub[eq + 1:].strip() if eq != -1 else sub
                for mu in re.finditer(r"\b(v\d+)(?::(\d+))?\.(qf32|qf16)\b", rhs):
                    for r in [mu.group(1)] + (["v" + mu.group(2)] if mu.group(2) else []):
                        if r in qf_corrupt:
                            fn_hits.append((qf_corrupt[r][2], qf_corrupt[r][0], qf_corrupt[r][1], a, sub))
            nl, nc = set(qf_live), dict(qf_corrupt)
            vmem_stores = []
            cur_defs = set()
            is_ret = False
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
                    for r in dr:
                        cur_defs.add(r)
                        nl.discard(r)
                        nc.pop(r, None)
                    continue
                if dt in ("qf32", "qf16"):
                    for r in dr:
                        nl.add(r)
                        nc.pop(r, None)
                    continue
                if dt is None:
                    # vX = vxor(vX, vX) is an exact zeroing idiom (hardware clears XQF metadata).
                    mz = re.match(r"^vxor\((v\d+)\s*,\s*(v\d+)\)$", rhs)
                    if mz and mz.group(1) == mz.group(2):
                        for r in dr:
                            nl.discard(r)
                            nc.pop(r, None)
                        continue
                    if rhs.startswith("vmem(") and rhs in qf_spilled:
                        for r in dr:
                            nl.discard(r)
                            nc[r] = (a, sub, "vmem_reload")
                        continue
                    src_regs = []
                    for ms in re.finditer(r"\b(v\d+)(?::(\d+))?(?:\.(qf32|sf|hf|qf16|ub|b|uh|h|uw|w|cur))?\b", rhs):
                        if ms.group(3) is None:
                            src_regs.append(ms.group(1))
                            if ms.group(2):
                                src_regs.append("v" + ms.group(2))
                    if any(r in qf_live or r in qf_corrupt for r in src_regs):
                        op = rhs.split("(")[0].strip() if "(" in rhs else "vassign"
                        for r in dr:
                            nl.discard(r)
                            nc[r] = (a, sub, op)
                        continue
                for r in dr:
                    nl.discard(r)
                    nc.pop(r, None)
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
    if fn_hits:
        uniq, seen = [], set()
        for h in fn_hits:
            k = (h[0], h[1], h[3])
            if k not in seen:
                seen.add(k)
                uniq.append(h)
        xqf_hits[fn] = uniq

total_xqf = sum(len(v) for v in xqf_hits.values())
print(f"  [{label}] XQF audit: xqf_hazards={total_xqf} ({len(xqf_hits)} funcs), cur_qf32={len(cur_qf32_hits)}")
if cur_qf32_hits:
    for fn, addr, pkt in cur_qf32_hits[:5]:
        print(f"    ERROR cur_qf32 in {fn} @ {addr}: {pkt}", file=sys.stderr)
if xqf_hits:
    for fn, hs in sorted(xqf_hits.items())[:10]:
        h = hs[0]
        print(f"    ERROR xqf_hazard in {fn} ({len(hs)}): {h[0]} @ {h[1]} `{h[2]}` -> {h[3]} `{h[4]}`", file=sys.stderr)
if total_xqf > 0 or cur_qf32_hits:
    sys.exit(1)
PY
}

if [ "${1:-}" = "--audit-so" ]; then
    shift
    for so in "$@"; do
        audit_elf "$so" "$(basename "$so")"
    done
    exit 0
fi

# 1. Static toolchain contract check
python3 - "$HEX_DIR/htp/cmake-toolchain.cmake" << 'PY'
import re, sys
txt = open(sys.argv[1], "r", encoding="utf-8").read()
m = re.search(r"set\(PIC_SHARED_LD_FLAGS(.*?)\)", txt, re.S)
if not m:
    raise SystemExit("ERROR: PIC_SHARED_LD_FLAGS not found in cmake-toolchain.cmake")
ld_block = m.group(1)
has_lto_var = "_HTP_LD_LTO_FLAGS" in ld_block and re.search(r"set\(_HTP_LD_LTO_FLAGS\s+\"\$\{_HTP_LTO_CFLAG\}\s+\$\{XQF_ARGS\}\"\)", txt)
has_direct = ("${_HTP_LTO_CFLAG}" in ld_block and "${XQF_ARGS}" in ld_block)
if not (has_lto_var or has_direct):
    raise SystemExit("ERROR: cmake-toolchain.cmake PIC_SHARED_LD_FLAGS must forward _HTP_LTO_CFLAG and XQF_ARGS")
print("  [toolchain] cmake-toolchain.cmake LTO + XQF link forwarding: OK")
PY

if [ ! -x "$HBIN/hexagon-clang" ] || [ ! -x "$HBIN/hexagon-sim" ]; then
    echo "ERROR: hexagon-clang / hexagon-sim not found under $HBIN" >&2
    exit 1
fi

ARCHS="${1:-v73 v79 v81}"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hex-xqf-sim.XXXXXX")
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

# Extract exact production functions from ssm-conv.c and unary-ops.c
python3 - "$HEX_DIR/htp/ssm-conv.c" "$HEX_DIR/htp/unary-ops.c" "$TMP/stubs/xqf_kernels_extracted.h" << 'PY'
import sys

ssm_path, unary_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

def extract_fn(path, needle):
    lines = open(path, "r", encoding="utf-8").readlines()
    start = None
    for i, line in enumerate(lines):
        if needle in line and "static" in line:
            start = i
            break
    if start is None:
        raise SystemExit(f"ERROR: {needle} not found in {path}")
    depth = 0
    seen = False
    for i in range(start, len(lines)):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth == 0:
                    return "".join(lines[start:i + 1]) + "\n"
    raise SystemExit(f"ERROR: unmatched braces for {needle} in {path}")

with open(out_path, "w", encoding="utf-8") as f:
    f.write("#pragma once\n")
    f.write(extract_fn(ssm_path, "hvx_ssm_conv_direct_snap_conv4("))
    f.write(extract_fn(ssm_path, "hvx_ssm_conv_decode_4("))
    f.write(extract_fn(unary_path, "hvx_fwht_stage_pair("))
    f.write(extract_fn(unary_path, "hvx_fwht32_pair("))
    f.write(extract_fn(unary_path, "hvx_fwht_store32("))
    f.write(extract_fn(unary_path, "hvx_fwht_store64("))
    f.write(extract_fn(unary_path, "hvx_fwht_tail_f32("))
    f.write(extract_fn(unary_path, "hvx_fwht_row_f32("))
PY

for ARCH in $ARCHS; do
    XQF_FLAGS=()
    if [ "$ARCH" != "v73" ] && [ "$ARCH" != "v75" ]; then
        XQF_FLAGS=(-mllvm -enable-xqf-gen=true)
    fi
    for LTO_FLAG in -flto=thin -flto; do
        echo "================ Testing XQF32 compliance on Hexagon $ARCH ($LTO_FLAG) ================"
        OBJ="$TMP/test-xqf-$ARCH${LTO_FLAG//=/-}.o"
        ELF="$TMP/test-xqf-$ARCH${LTO_FLAG//=/-}"

        # Mirror cmake-toolchain.cmake: compile to LLVM bitcode, then LTO link forwarding LTO + XQF_ARGS.
        "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx \
            "$LTO_FLAG" "${XQF_FLAGS[@]}" -fvectorize -O2 -DNDEBUG \
            -Wall -Wextra -Werror -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare \
            -I "$TMP/stubs" \
            -I "$HEX_DIR/htp" \
            -I "$HEX_DIR" \
            -I "$GGML_DIR/src" \
            -I "$GGML_DIR/include" \
            -c "$HERE/test-xqf-compliance-sim.c" -o "$OBJ"

        "$HBIN/hexagon-clang" -mcpu="$ARCH" -m"$ARCH" -mhvx="$ARCH" -mhvx-length=128B -mhmx \
            "$LTO_FLAG" "${XQF_FLAGS[@]}" "$OBJ" -lhexagon -lm -o "$ELF"

        if [ "$ARCH" != "v73" ] && [ "$ARCH" != "v75" ]; then
            audit_elf "$ELF" "$ARCH $LTO_FLAG"
        fi

        SIM_LOG="$TMP/sim-$ARCH${LTO_FLAG//=/-}.log"
        "$HBIN/hexagon-sim" "-m$ARCH" "$ELF" | tee "$SIM_LOG"
        if ! grep -q "^PASS: all XQF32 compliance tests passed" "$SIM_LOG"; then
            echo "ERROR: hexagon-sim did not report PASS on $ARCH ($LTO_FLAG)" >&2
            exit 1
        fi
    done
done
