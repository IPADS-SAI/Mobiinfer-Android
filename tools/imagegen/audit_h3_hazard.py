#!/usr/bin/env python3
import re, subprocess, sys
from typing import Dict, Iterable, List, Optional, Tuple
def find_cur_qf32_packets(lines: Iterable[str]) -> List[Tuple[str, str]]:
    """
    Scan hexagon-llvm-objdump disassembly lines for VLIW packets '{ ... }'
    where a vector register is loaded via '.cur = vmem(...)' and consumed
    as '.qf32' in the same packet (silicon NaN hazard on __HVX_ARCH__ < 81).
    Returns a list of (function_name, packet_text) tuples.
    """
    func_hdr_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
    cur_vmem_re = re.compile(r"\b(v(\d+))\.cur\s*=\s*vmem")
    func = "<unknown>"
    pkt: List[str] = []
    hits: List[Tuple[str, str]] = []
    for raw_line in lines:
        line = raw_line.rstrip("\n")
        mf = func_hdr_re.match(line)
        if mf:
            func = mf.group(1)
            pkt = []
            continue
        if "{" in line:
            pkt = [line]
        elif pkt:
            pkt.append(line)
        if "}" in line and pkt:
            txt = "\n".join(pkt)
            if ".cur" in txt and ".qf32" in txt:
                for m_cur in cur_vmem_re.finditer(txt):
                    vreg, num = m_cur.group(1), m_cur.group(2)
                    if re.search(rf"(?:\b{vreg}|\bv\d+:{num}|\bv{num}:\d+)\.qf32\b", txt):
                        hits.append((func, txt))
                        break
            pkt = []
    return hits


def find_pred_spill_packets(lines: Iterable[str]) -> Tuple[List[Tuple[str, int, str]], Dict[str, Tuple[int, int]]]:
    """
    Scan hexagon-llvm-objdump disassembly lines across all HVX arches (v73..v85)
    for HVX predicate-register spill/reload packets:
      - literal `vand(v[0-9]+\\.cur`
      - or same-packet `qN = vand(vM, rK)` + `vM.cur = vmem(...)`.
    Returns (high_frame_hits, per_func_stats) where:
      - high_frame_hits: [(func, max_alloc_bytes, packet_text), ...] for allocframe >= 0xf80
      - per_func_stats: {func: (max_alloc_bytes, hit_count)}
    """
    func_hdr_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
    alloc_re = re.compile(r"\ballocframe\(#(0x[0-9a-fA-F]+)\)")
    lit_vand_cur_re = re.compile(r"\bvand\(v[0-9]+\.cur\b")
    cur_vmem_re = re.compile(r"\b(v(\d+))\.cur\s*=\s*vmem")
    func = "<unknown>"
    max_alloc = 0
    pkt: List[str] = []
    stats: Dict[str, Tuple[int, int]] = {}
    high_hits: List[Tuple[str, int, str]] = []

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        mf = func_hdr_re.match(line)
        if mf:
            func = mf.group(1)
            max_alloc = 0
            pkt = []
            continue
        ma = alloc_re.search(line)
        if ma:
            sz = int(ma.group(1), 16)
            if sz > max_alloc:
                max_alloc = sz
        if "{" in line:
            pkt = [line]
        elif pkt:
            pkt.append(line)
        if "}" in line and pkt:
            txt = "\n".join(pkt)
            matched = bool(lit_vand_cur_re.search(txt))
            if not matched and "vand(" in txt and ".cur" in txt:
                for m_cur in cur_vmem_re.finditer(txt):
                    vreg = m_cur.group(1)
                    if re.search(rf"\bq\d+\s*=\s*vand\({vreg}\b", txt):
                        matched = True
                        break
            if matched:
                prev_alloc, prev_cnt = stats.get(func, (max_alloc, 0))
                cur_alloc = max(prev_alloc, max_alloc)
                stats[func] = (cur_alloc, prev_cnt + 1)
                if cur_alloc >= 0xF80:
                    high_hits.append((func, cur_alloc, txt))
            pkt = []
    return high_hits, stats


def find_xqf32_hazards(lines: Iterable[str]) -> Dict[str, List[Tuple[str, str, str, str, str]]]:
    """
    2-pass packet-level XQF32 ELF analyzer (ported from run-xqf-compliance-sim-test.sh):
    Detects untyped HVX ops (vassign, vcombine, etc.) or stack spills/reloads
    consuming live .qf32/.qf16 registers on Hexagon v79+.
    Returns {func_name: [(op, src_addr, src_sub, use_addr, use_sub), ...]}.
    """
    func_hdr_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
    insn_line_re = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.*)$")
    raw_hex_re = re.compile(r"^[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})+\s*$")
    pair_re = re.compile(r"^v(\d+):(\d+)$")
    qf_use_re = re.compile(r"\b(v\d+)(?::(\d+))?\.(qf32|qf16)\b")
    lhs_reg_re = re.compile(r"^(v\d+(?::\d+)?)(?:\.(qf32|sf|hf|qf16|ub|b|uh|h|uw|w|cur))?$")
    vxor_zero_re = re.compile(r"^vxor\((v\d+)\s*,\s*(v\d+)\)$")
    src_reg_re = re.compile(r"\b(v\d+)(?::(\d+))?(?:\.(qf32|sf|hf|qf16|ub|b|uh|h|uw|w|cur))?\b")
    vmem_rhs_re = re.compile(r"^(v\d+)(\.new)?$")
    if_pred_re = re.compile(r"^if\s*\([^)]*\)\s*")

    def parse_insn(asm: str) -> List[str]:
        s = asm.replace("{", "").replace("}", "").split(":endloop")[0].strip()
        return [x.strip() for x in s.split(";") if x.strip()]

    def regs_in_tok(tok: str) -> List[str]:
        m = pair_re.match(tok)
        return [f"v{m.group(1)}", f"v{m.group(2)}"] if m else [tok]

    funcs: List[Tuple[str, List[List[Tuple[str, str]]]]] = []
    cur_fn: Optional[str] = None
    cur_pkts: List[List[Tuple[str, str]]] = []
    cur_pkt: List[Tuple[str, str]] = []

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        mf = func_hdr_re.match(line)
        if mf:
            if cur_fn is not None:
                if cur_pkt:
                    cur_pkts.append(cur_pkt)
                funcs.append((cur_fn, cur_pkts))
            cur_fn, cur_pkts, cur_pkt = mf.group(1), [], []
            continue
        if not cur_fn or "\t" not in line:
            continue
        mi = insn_line_re.match(line)
        if not mi:
            continue
        addr = mi.group(1)
        rest = mi.group(2)
        if "\t" in rest:
            first_field, tail = rest.split("\t", 1)
            asm = tail.strip() if raw_hex_re.match(first_field) else rest.strip()
        else:
            asm = rest.strip()
        if asm.startswith("{"):
            cur_pkt = [(addr, asm)]
        else:
            cur_pkt.append((addr, asm))
        if "}" in asm:
            cur_pkts.append(cur_pkt)
            cur_pkt = []

    if cur_fn is not None:
        if cur_pkt:
            cur_pkts.append(cur_pkt)
        funcs.append((cur_fn, cur_pkts))

    xqf_hits: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for fn, pkts in funcs:
        # Mathematically invariant: functions without any .qf32/.qf16 instruction can never populate qf_live/qf_corrupt.
        if not any(".qf32" in asm or ".qf16" in asm for pkt in pkts for _, asm in pkt):
            continue
        qf_live = set()
        qf_corrupt: Dict[str, Tuple[str, str, str]] = {}
        qf_spilled: Dict[str, Tuple[str, str]] = {}
        fn_hits: List[Tuple[str, str, str, str, str]] = []
        for _it in range(2):
            for pkt in pkts:
                insns = [(a, sub) for a, asm in pkt for sub in parse_insn(asm)]
                for a, sub in insns:
                    if qf_corrupt and ".qf" in sub:
                        eq = sub.find("=")
                        rhs = sub[eq + 1:].strip() if eq != -1 else sub
                        for mu in qf_use_re.finditer(rhs):
                            for r in [mu.group(1)] + (["v" + mu.group(2)] if mu.group(2) else []):
                                if r in qf_corrupt:
                                    fn_hits.append((qf_corrupt[r][2], qf_corrupt[r][0], qf_corrupt[r][1], a, sub))
                nl, nc = set(qf_live), dict(qf_corrupt)
                vmem_stores: List[Tuple[str, str, str, str]] = []
                cur_defs = set()
                is_ret = False
                for a, sub in insns:
                    if "jumpr r31" in sub or "dealloc_return" in sub:
                        is_ret = True
                    if "=" not in sub:
                        continue
                    lhs, rhs = [x.strip() for x in sub.split("=", 1)]
                    lc = if_pred_re.sub("", lhs).strip() if lhs.startswith("if") else lhs
                    if lc.startswith("vmem("):
                        vmem_stores.append((a, sub, lc, rhs))
                        continue
                    md = lhs_reg_re.match(lc)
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
                        mz = vxor_zero_re.match(rhs)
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
                        if (qf_live or qf_corrupt) and "v" in rhs:
                            src_regs = []
                            for ms in src_reg_re.finditer(rhs):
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
                    ms = vmem_rhs_re.match(rhs)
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
    return xqf_hits


def find_hvx_stack_oob_loads(lines: Iterable[str]) -> List[Tuple[str, str, str, str]]:
    """
    Scan hexagon-llvm-objdump disassembly lines across all HVX arches (v73..v85)
    for HVX vector stack spills (`vmem(r*+#...) = v*`) followed by indexed scalar
    loads (`mem{w,uh,h,ub,b}(rBase + rIdx<<#...)`) whose index is not provably
    bounded to < 128 bytes (e.g., Clang-21 HexagonVExtract `and(r2, #-0x4)` OOB).
    Returns [(func_name, addr_hex, insn, reason), ...].
    """
    func_hdr_re = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
    insn_line_re = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.*)$")
    raw_hex_re = re.compile(r"^[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})+\s*$")
    vmem_store_re = re.compile(
        r"\bvmem\(\s*(r\d+)(?:\s*\+\s*#(-?0x[0-9a-fA-F]+|-?\d+))?\s*\)\s*=\s*(v\d+)(?:\.new)?"
    )
    idx_load_re = re.compile(
        r"^(?:if\s*\([^)]*\)\s*)?r\d+\s*=\s*(mem(?:w|uh|h|ub|b))\(\s*(r\d+)\s*\+\s*(r\d+)\s*<<\s*#(0x[0-9a-fA-F]+|\d+)\s*\)"
    )
    idx_store_re = re.compile(
        r"^(?:if\s*\([^)]*\)\s*)?mem(?:w|uh|h|ub|b|d)\(\s*(r\d+)\s*\+\s*r\d+\s*<<"
    )
    and_imm_re = re.compile(r"^and\(\s*(r\d+)\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)\s*\)$")
    extractu_re = re.compile(
        r"^extractu\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$"
    )
    minu_re = re.compile(r"^minu\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$")
    lsr_imm_re = re.compile(r"^lsr\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$")
    imm_re = re.compile(r"^#(-?0x[0-9a-fA-F]+|-?\d+)$")
    sp_add_re = re.compile(r"^add\(\s*(r\d+)\s*,\s*#(-?0x[0-9a-fA-F]+|-?\d+)\s*\)$")
    reg_copy_re = re.compile(r"^(r\d+)$")
    vxor_zero_re = re.compile(r"^vxor\(\s*(v\d+)\s*,\s*(v\d+)\s*\)$")
    cmp_gtu_re = re.compile(r"^p\d+\s*=\s*cmp\.gtu\(\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F]+|\d+)\s*\)$")
    if_pred_re = re.compile(r"^if\s*\([^)]*\)\s*")
    elem_sizes = {"memw": 4, "memuh": 2, "memh": 2, "memub": 1, "memb": 1}

    def parse_sub(asm: str) -> List[str]:
        s = asm.replace("{", "").replace("}", "").split(":endloop")[0].strip()
        return [x.strip() for x in s.split(";") if x.strip()]

    funcs: List[Tuple[str, List[List[Tuple[int, str]]]]] = []
    cur_fn: Optional[str] = None
    cur_pkts: List[List[Tuple[int, str]]] = []
    cur_pkt: List[Tuple[int, str]] = []
    for raw in lines:
        line = raw.rstrip("\n")
        mf = func_hdr_re.match(line)
        if mf:
            if cur_fn is not None:
                if cur_pkt:
                    cur_pkts.append(cur_pkt)
                funcs.append((cur_fn, cur_pkts))
            cur_fn, cur_pkts, cur_pkt = mf.group(2), [], []
            continue
        if cur_fn is None:
            continue
        mi = insn_line_re.match(line)
        if not mi:
            continue
        addr = int(mi.group(1), 16)
        rest = mi.group(2)
        if "\t" in rest:
            first_field, tail = rest.split("\t", 1)
            asm = tail.strip() if raw_hex_re.match(first_field) else rest.strip()
        else:
            asm = rest.strip()
        if "{" in asm:
            cur_pkt = [(addr, asm)]
        elif cur_pkt:
            cur_pkt.append((addr, asm))
        if "}" in asm and cur_pkt:
            cur_pkts.append(cur_pkt)
            cur_pkt = []
    if cur_fn is not None:
        if cur_pkt:
            cur_pkts.append(cur_pkt)
        funcs.append((cur_fn, cur_pkts))

    hits: List[Tuple[str, str, str, str]] = []
    for fn, pkts in funcs:
        has_vstore = False
        has_iload = False
        for p in pkts:
            for _, a in p:
                if "vmem(" in a and "=" in a:
                    has_vstore = True
                if "<<" in a and "mem" in a:
                    has_iload = True
        if not (has_vstore and has_iload):
            continue

        sp_off: Dict[str, int] = {"r29": 0}
        spilled_slots: Dict[int, bool] = {}
        scalar_array_slots = set()
        vreg_is_zero: Dict[str, bool] = {}
        reg_bound: Dict[str, object] = {}
        reg_def: Dict[str, str] = {}
        cmp_bounded: Dict[str, int] = {}

        for p in pkts:
            pkt_addr = p[0][0]
            insns = [sub for _, a in p for sub in parse_sub(a)]
            for sub in insns:
                mv = vmem_store_re.search(sub)
                if mv:
                    breg, k_s, vreg = mv.group(1), mv.group(2), mv.group(3)
                    if breg in sp_off:
                        k = int(k_s, 0) if k_s else 0
                        slot = sp_off[breg] + k * 128
                        is_nz = not vreg_is_zero.get(vreg, False)
                        spilled_slots[slot] = spilled_slots.get(slot, False) or is_nz
                ms = idx_store_re.match(sub)
                if ms and ms.group(1) in sp_off:
                    scalar_array_slots.add(sp_off[ms.group(1)])
                ml = idx_load_re.match(sub)
                if ml:
                    op, breg, ireg, sh_s = ml.group(1), ml.group(2), ml.group(3), ml.group(4)
                    sh = int(sh_s, 0)
                    esize = elem_sizes[op]
                    if breg in sp_off and sp_off[breg] in spilled_slots:
                        slot = sp_off[breg]
                        bnd = reg_bound.get(ireg)
                        dstr = reg_def.get(ireg, "<unknown>")
                        if isinstance(bnd, tuple) and bnd[0] == "NEG_MASK":
                            hits.append(
                                (
                                    fn,
                                    hex(pkt_addr),
                                    sub,
                                    f"base={breg}(sp+{slot:#x}) idx={ireg} def=`{dstr}` (negative alignment mask)",
                                )
                            )
                        elif sh == 0 and spilled_slots[slot] and slot not in scalar_array_slots:
                            is_safe = (
                                (isinstance(bnd, int) and ((bnd << sh) + esize) <= 128)
                                or (ireg in cmp_bounded and ((cmp_bounded[ireg] << sh) + esize) <= 128)
                            )
                            if not is_safe:
                                hits.append(
                                    (
                                        fn,
                                        hex(pkt_addr),
                                        sub,
                                        f"base={breg}(sp+{slot:#x}) idx={ireg} def=`{dstr}` not bounded < 128",
                                    )
                                )

            next_sp = dict(sp_off)
            next_bound = dict(reg_bound)
            next_def = dict(reg_def)
            next_vzero = dict(vreg_is_zero)
            next_cmp = dict(cmp_bounded)
            caller_saved_regs = tuple(f"r{i}" for i in range(16)) + ("r28",)
            for sub in insns:
                if "call " in sub or "callr " in sub:
                    for r in caller_saved_regs:
                        next_sp.pop(r, None)
                        next_bound.pop(r, None)
                        next_def.pop(r, None)
                        next_cmp.pop(r, None)
                mc = cmp_gtu_re.match(sub)
                if mc:
                    lim = int(mc.group(2), 0)
                    if 0 <= lim < 128:
                        next_cmp[mc.group(1)] = lim
                if "=" not in sub:
                    continue
                lhs_raw, rhs = [x.strip() for x in sub.split("=", 1)]
                is_cond = lhs_raw.startswith("if")
                lc_raw = if_pred_re.sub("", lhs_raw).strip() if is_cond else lhs_raw
                comp_op = ""
                if lc_raw and lc_raw[-1] in "+-|&^":
                    comp_op = lc_raw[-1]
                    lc = lc_raw[:-1].strip()
                else:
                    lc = lc_raw
                mvreg = re.match(r"^(v\d+)(?:\.[a-z0-9]+)?$", lc)
                if mvreg:
                    vr = mvreg.group(1)
                    mz = vxor_zero_re.match(rhs) if not comp_op else None
                    if mz and mz.group(1) == mz.group(2):
                        next_vzero[vr] = True
                    elif not is_cond:
                        next_vzero[vr] = False
                    continue
                if re.fullmatch(r"r\d+", lc):
                    if lc == "r29":
                        if "and(r29" in rhs:
                            next_sp = {"r29": 0}
                            spilled_slots.clear()
                            scalar_array_slots.clear()
                        continue
                    next_def[lc] = sub
                    if comp_op:
                        next_cmp.pop(lc, None)
                        if not is_cond:
                            next_sp.pop(lc, None)
                        if comp_op == "&":
                            m_ci = imm_re.match(rhs)
                            if m_ci:
                                cimm = int(m_ci.group(1), 0)
                                if 0 <= cimm < 128 and not is_cond:
                                    next_bound[lc] = cimm
                                elif cimm < 0:
                                    next_bound[lc] = ("NEG_MASK", cimm)
                                else:
                                    next_bound.pop(lc, None)
                            else:
                                next_bound.pop(lc, None)
                        else:
                            next_bound.pop(lc, None)
                        continue
                    if not is_cond:
                        next_cmp.pop(lc, None)
                    m_sa = sp_add_re.match(rhs)
                    m_rc = reg_copy_re.match(rhs)
                    if m_sa and m_sa.group(1) in sp_off:
                        next_sp[lc] = sp_off[m_sa.group(1)] + int(m_sa.group(2), 0)
                    elif m_rc and m_rc.group(1) in sp_off:
                        next_sp[lc] = sp_off[m_rc.group(1)]
                    elif not is_cond:
                        next_sp.pop(lc, None)
                    m_and = and_imm_re.match(rhs)
                    m_ext = extractu_re.match(rhs)
                    m_min = minu_re.match(rhs)
                    m_lsr = lsr_imm_re.match(rhs)
                    m_imm = imm_re.match(rhs)
                    if m_and:
                        imm = int(m_and.group(2), 0)
                        if 0 <= imm < 128:
                            next_bound[lc] = imm
                        elif imm < 0:
                            next_bound[lc] = ("NEG_MASK", imm)
                        else:
                            next_bound.pop(lc, None)
                    elif m_ext:
                        w = int(m_ext.group(2), 0)
                        if 0 < w < 31:
                            next_bound[lc] = (1 << w) - 1
                        else:
                            next_bound.pop(lc, None)
                    elif m_min:
                        next_bound[lc] = int(m_min.group(2), 0)
                    elif m_lsr:
                        s = int(m_lsr.group(2), 0)
                        if s >= 25:
                            next_bound[lc] = (1 << (32 - s)) - 1
                        else:
                            next_bound.pop(lc, None)
                    elif m_imm:
                        v = int(m_imm.group(1), 0)
                        if v >= 0:
                            next_bound[lc] = v
                        else:
                            next_bound.pop(lc, None)
                    elif m_rc and m_rc.group(1) in reg_bound:
                        next_bound[lc] = reg_bound[m_rc.group(1)]
                    elif not is_cond:
                        next_bound.pop(lc, None)
                elif re.fullmatch(r"r\d+:\d+", lc) and not is_cond:
                    a, b = lc[1:].split(":")
                    for r in (f"r{a}", f"r{b}"):
                        next_sp.pop(r, None)
                        next_bound.pop(r, None)
                        next_def.pop(r, None)
                        next_cmp.pop(r, None)
            sp_off, reg_bound, reg_def, vreg_is_zero, cmp_bounded = (
                next_sp, next_bound, next_def, next_vzero, next_cmp
            )
    return hits


def find_use_after_deallocframe(lines: Iterable[str]) -> List[Tuple[str, str, str, str]]:
    """
    CFG + frame-depth + SP-alias analyzer detecting memory accesses via a saved
    stack-frame pointer register after `deallocframe` on a reachable non-returning
    path (Clang-21 HexagonVExtract hoisted `deallocframe` bug on no-red-zone QuRT).
    Returns [(func_name, addr_hex, reg, insn), ...].
    """
    from collections import deque as _deque

    func_hdr_re = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
    insn_line_re = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.*)$")
    raw_hex_re = re.compile(r"^[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})+\s*$")
    alloc_re = re.compile(r"\ballocframe\(#(0x[0-9a-fA-F]+|\d+)\)")
    dealloc_re = re.compile(r"\bdeallocframe\b")
    dealloc_ret_re = re.compile(r"\bdealloc_return\b")
    jump_tgt_re = re.compile(r"\bjump(?::n?t)?\s+0x([0-9a-fA-F]+)\b")
    jumpr_re = re.compile(r"^(?:if\s*\([^)]*\)\s*)?jumpr\b")
    mem_ref_re = re.compile(r"\b(?:vmemu?|mem(?:w|uh|h|ub|b|d)(?:_locked)?)\(\s*(r\d+)\b")
    sp_deriv_re = re.compile(r"^(?:add\(\s*(r\d+)\s*,|addasl\(\s*(r\d+)\s*,|(r\d+)$)")
    if_pred_re = re.compile(r"^if\s*\([^)]*\)\s*")

    def parse_sub(asm: str) -> List[str]:
        s = asm.replace("{", "").replace("}", "").split(":endloop")[0].strip()
        return [x.strip() for x in s.split(";") if x.strip()]

    funcs: List[Tuple[str, List[List[Tuple[int, str]]]]] = []
    cur_fn: Optional[str] = None
    cur_pkts: List[List[Tuple[int, str]]] = []
    cur_pkt: List[Tuple[int, str]] = []
    for raw in lines:
        line = raw.rstrip("\n")
        mf = func_hdr_re.match(line)
        if mf:
            if cur_fn is not None:
                if cur_pkt:
                    cur_pkts.append(cur_pkt)
                funcs.append((cur_fn, cur_pkts))
            cur_fn, cur_pkts, cur_pkt = mf.group(2), [], []
            continue
        if cur_fn is None:
            continue
        mi = insn_line_re.match(line)
        if not mi:
            continue
        addr = int(mi.group(1), 16)
        rest = mi.group(2)
        if "\t" in rest:
            first_field, tail = rest.split("\t", 1)
            asm = tail.strip() if raw_hex_re.match(first_field) else rest.strip()
        else:
            asm = rest.strip()
        if "{" in asm:
            cur_pkt = [(addr, asm)]
        elif cur_pkt:
            cur_pkt.append((addr, asm))
        if "}" in asm and cur_pkt:
            cur_pkts.append(cur_pkt)
            cur_pkt = []
    if cur_fn is not None:
        if cur_pkt:
            cur_pkts.append(cur_pkt)
        funcs.append((cur_fn, cur_pkts))

    hits: List[Tuple[str, str, str, str]] = []
    for fn, pkts in funcs:
        if not pkts or not any(dealloc_re.search(a) for p in pkts for _, a in p):
            continue
        addr_to_idx = {p[0][0]: i for i, p in enumerate(pkts)}
        pkt_insns = [[sub for _, a in p for sub in parse_sub(a)] for p in pkts]
        succs: List[List[int]] = [[] for _ in range(len(pkts))]
        for i, insns in enumerate(pkt_insns):
            uncond_term = False
            for sub in insns:
                is_cond = sub.startswith("if") or "; if" in sub
                if dealloc_ret_re.search(sub):
                    if not is_cond:
                        uncond_term = True
                    continue
                if jumpr_re.match(sub):
                    if not is_cond:
                        uncond_term = True
                    continue
                mj = jump_tgt_re.search(sub)
                if mj:
                    tgt = int(mj.group(1), 16)
                    if tgt in addr_to_idx:
                        succs[i].append(addr_to_idx[tgt])
                    if not is_cond:
                        uncond_term = True
            if not uncond_term and i + 1 < len(pkts):
                succs[i].append(i + 1)

        visited = set()
        q = _deque([(0, (0, False, frozenset()))])
        seen_fn_hits = set()
        while q and len(visited) < 20000:
            idx, st = q.popleft()
            key = (idx, st[0], st[1], st[2])
            if key in visited:
                continue
            visited.add(key)
            depth, dealloced, aliases = st
            insns = pkt_insns[idx]
            pkt_addr = pkts[idx][0][0]
            if dealloced and aliases:
                for sub in insns:
                    for mm in mem_ref_re.finditer(sub):
                        reg = mm.group(1)
                        if reg in aliases:
                            hk = (pkt_addr, reg, sub)
                            if hk not in seen_fn_hits:
                                seen_fn_hits.add(hk)
                                hits.append((fn, hex(pkt_addr), reg, sub))
            new_depth = depth
            new_dealloced = dealloced
            new_aliases = set(aliases)
            has_uncond_dealloc = False
            caller_saved_regs = tuple(f"r{i}" for i in range(16)) + ("r28",)
            for sub in insns:
                if "call " in sub or "callr " in sub:
                    for r in caller_saved_regs:
                        new_aliases.discard(r)
                if alloc_re.search(sub):
                    new_depth = min(depth + 1, 4)
                    new_dealloced = False
                if dealloc_re.search(sub) and not sub.startswith("if"):
                    has_uncond_dealloc = True
            for sub in insns:
                if "=" not in sub:
                    continue
                lhs_raw, rhs = [x.strip() for x in sub.split("=", 1)]
                is_cond = lhs_raw.startswith("if")
                lc_raw = if_pred_re.sub("", lhs_raw).strip() if is_cond else lhs_raw
                comp_op = ""
                if lc_raw and lc_raw[-1] in "+-|&^":
                    comp_op = lc_raw[-1]
                    lc = lc_raw[:-1].strip()
                else:
                    lc = lc_raw
                if re.fullmatch(r"r\d+", lc) and lc not in ("r29", "r30", "r31"):
                    if comp_op:
                        if comp_op in ("+", "-") and lc in aliases:
                            new_aliases.add(lc)
                        elif not is_cond:
                            new_aliases.discard(lc)
                        continue
                    ms = sp_deriv_re.match(rhs)
                    src = (ms.group(1) or ms.group(2) or ms.group(3)) if ms else None
                    if src and ((src == "r29" and depth >= 1 and not dealloced) or (src in aliases)):
                        new_aliases.add(lc)
                    elif not is_cond:
                        new_aliases.discard(lc)
                elif re.fullmatch(r"r\d+:\d+", lc) and not is_cond:
                    a, b = lc[1:].split(":")
                    new_aliases.discard(f"r{a}")
                    new_aliases.discard(f"r{b}")
            if has_uncond_dealloc:
                if new_depth <= 1:
                    new_depth = 0
                    new_dealloced = True
                else:
                    new_depth -= 1
            nst = (new_depth, new_dealloced, frozenset(new_aliases))
            for s in succs[idx]:
                if (s, nst[0], nst[1], nst[2]) not in visited:
                    q.append((s, nst))
    return hits




objdump_bin=sys.argv[1]; so_path=sys.argv[2]; arch_ver=int(sys.argv[3])
proc=subprocess.Popen([objdump_bin,"-d","--no-show-raw-insn",so_path],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,errors="replace")
all_lines=proc.stdout.readlines(); proc.wait()
qf32=find_cur_qf32_packets(all_lines) if arch_ver<81 else []
pred_high,pred_stats=find_pred_spill_packets(all_lines) if hasattr(__import__("builtins"),"x") else find_pred_spill_packets(all_lines)
xqf=find_xqf32_hazards(all_lines) if arch_ver>=79 else {}
oob=find_hvx_stack_oob_loads(all_lines)
uad=find_use_after_deallocframe(all_lines)
from collections import Counter
qf_funcs=Counter(f for f,_ in qf32)
print(f"AUDIT arch=v{arch_ver} file={so_path} qf32={len(qf32)} qf_funcs={dict(qf_funcs)} xqf_funcs={len(xqf)} xqf_hits={sum(len(v) for v in xqf.values())} pred_high={len(pred_high)} max_allocframe=0x{max((v[0] for v in pred_stats.values()), default=0):x} oob={len(oob)} uad={len(uad)}")
print("XQF_FUNCS", sorted(xqf.keys()))
for k,v in xqf.items():
    if "dit" in k:
        for h in v: print("XQFHIT", k, h)
print("PRED_HIGH_FUNCS", sorted(set(h[0] for h in pred_high)))
print("OOB_FUNCS", sorted(set(h[0] for h in oob)))
print("UAD_FUNCS", sorted(set(h[0] for h in uad)))
# selected function info
want=["core_dot_chunk_fp16","hmx_act_conv_worker","dequantize_tiled_conv_worker","hmx_act_conv_pair_cols","hmx_mm_2d_f32","hmx_mm_2d_dit_epi_worker_fn","dit_qk_row_rope","hmx_mm_op_matmul_dit_qk_rope","op_matmul_qk_norm","hmx_mm_2d_dit_epi_threaded","dit_build_pe_table_threaded"]
import re
func=""; info={}
for ln in all_lines:
    m=re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$", ln)
    if m:
        func=m.group(1); info.setdefault(func,{"alloc":0,"insns":0})
        continue
    if not func: continue
    info[func]["insns"]+=1
    ma=re.search(r"allocframe\(#(0x[0-9a-fA-F]+)\)", ln)
    if ma:
        info[func]["alloc"]=max(info[func]["alloc"], int(ma.group(1),16))
for w in want:
    matches=[(k,v) for k,v in info.items() if w in k]
    for k,v in matches:
        print(f"FUNC {k} insns={v['insns']} allocframe=0x{v['alloc']:x}")
