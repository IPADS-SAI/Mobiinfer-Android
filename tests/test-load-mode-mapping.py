#!/usr/bin/env python3
"""Linux CLI probe for requested vs effective --load-mode model mapping.

Standalone run from the repository root (stdlib only, Linux strace required):

    python3 tests/test-load-mode-mapping.py \
        --binary ../build/bin/llama-completion \
        --model ../inputs/stories15M-q4_0.gguf

Optional: --log-dir DIR keeps raw help/stdout/stderr/strace files per mode.
The test fails when a mode that requests "none" actually mmaps the model file.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

COMMON = [
    "-p", "Once upon a time",
    "-n", "8",
    "-t", "1",
    "-s", "42",
    "--temp", "0",
    "--offline",
    "--no-display-prompt",
    "--no-conversation",
    "--simple-io",
    "-v",
]
MODES = [
    ("no-arg", []),
    ("auto", ["--load-mode", "auto"]),
    ("none", ["--load-mode", "none"]),
    ("mmap", ["--load-mode", "mmap"]),
]


def subtract(intervals, cut_a, cut_b):
    out = []
    for a, b, base, foff in intervals:
        if cut_b <= a or cut_a >= b:
            out.append((a, b, base, foff))
            continue
        if a < cut_a:
            out.append((a, cut_a, base, foff))
        if cut_b < b:
            out.append((cut_b, b, base, foff))
    return out


def parse_model_mappings(strace_path, model_path):
    """Report observed mappings and the last nonempty snapshot before unmapping."""
    target = os.path.realpath(model_path)
    mmap_re = re.compile(
        r"mmap\((?:0x[0-9a-f]+|NULL),\s*(\d+),\s*([^,]+),\s*([^,]+),"
        r"\s*(-?\d+)<([^>]*)>,\s*(0x[0-9a-f]+|\d+)\)\s*=\s*(0x[0-9a-f]+)"
    )
    munmap_re = re.compile(r"munmap\((0x[0-9a-f]+),\s*(\d+)\)\s*=\s*0")

    full = []
    live = []
    last_nonempty = []
    for line in Path(strace_path).read_text(errors="replace").splitlines():
        m = munmap_re.search(line)
        if m:
            addr = int(m.group(1), 16)
            length = int(m.group(2))
            live = subtract(live, addr, addr + length)
            if live:
                last_nonempty = list(live)
            continue
        m = mmap_re.search(line)
        if not m:
            continue
        length, _prot, flags, _fd, path, off = m.group(1, 2, 3, 4, 5, 6)
        ret = m.group(7)
        if os.path.realpath(path) != target:
            continue
        length, off, addr = int(length), int(off, 0), int(ret, 16)
        full.append((off, off + length, flags))
        live.append((addr, addr + length, addr, off))
        last_nonempty = list(live)

    surviving = []
    for a, b, base, foff in last_nonempty:
        surviving.append((foff + (a - base), foff + (b - base)))
    return full, surviving


def fmt(ranges, with_flags=False):
    if not ranges:
        return "-"
    parts = []
    for r in ranges:
        if with_flags:
            parts.append(f"[{r[0]}..{r[1]}) {r[2]}")
        else:
            parts.append(f"[{r[0]}..{r[1]})")
    return ",".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True, help="path to llama-completion")
    ap.add_argument("--model", required=True, help="GGUF model path")
    ap.add_argument("--log-dir", help="optional directory for raw logs")
    args = ap.parse_args()

    binary = os.path.abspath(args.binary)
    model = os.path.abspath(args.model)
    if not os.path.isfile(binary) or not os.path.isfile(model):
        sys.exit(f"missing binary or model: {binary} / {model}")
    strace = shutil.which("strace")
    if not strace:
        sys.exit("strace not found; this Linux probe requires strace")

    log_dir = Path(args.log_dir) if args.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    # Help probe: exit code, stdout, stderr, and documented load modes.
    help_proc = subprocess.run(
        [binary, "--help"], capture_output=True, text=True, timeout=60
    )
    help_text = help_proc.stdout
    if log_dir:
        (log_dir / "help.stdout").write_text(help_proc.stdout)
        (log_dir / "help.stderr").write_text(help_proc.stderr)
        (log_dir / "help.rc").write_text(f"{help_proc.returncode}\n")
    failures = []
    if help_proc.returncode != 0:
        failures.append(f"help exit code {help_proc.returncode} != 0")
    for token in ("--load-mode", "auto", "none", "mmap"):
        if token not in help_text:
            failures.append(f"help missing {token!r}")
    print(f"help: rc={help_proc.returncode} has_load_mode={'--load-mode' in help_text}")

    rows = []
    reference_text = None
    env = {k: v for k, v in os.environ.items() if k != "LLAMA_ARG_LOAD_MODE"}
    for label, extra in MODES:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = (log_dir or Path(tmp)) / f"{label}.strace"
            cmd = [
                strace, "-f", "-yy", "-e", "trace=mmap,munmap", "-o", str(trace_path),
                binary, "-m", model, *COMMON, *extra,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
            full, surviving = parse_model_mappings(trace_path, model)
        stdout, stderr = proc.stdout, proc.stderr
        if log_dir:
            (log_dir / f"{label}.stdout").write_text(stdout)
            (log_dir / f"{label}.stderr").write_text(stderr)
            (log_dir / f"{label}.rc").write_text(f"{proc.returncode}\n")
        log_modes = re.findall(r"load_mode = ([a-z+]+)", stderr)
        requested = extra[1] if extra else "(unset/auto)"
        expect_mmap = requested != "none"
        got_mmap = bool(full)
        actual_text = stdout.strip()

        if proc.returncode != 0:
            failures.append(f"{label}: exit code {proc.returncode} != 0")
        if not actual_text:
            failures.append(f"{label}: empty generated text")
        if reference_text is None:
            reference_text = actual_text
        elif actual_text != reference_text:
            failures.append(f"{label}: output differs from no-arg control")
        if got_mmap != expect_mmap:
            failures.append(
                f"{label}: requested={requested} expected_mmap={expect_mmap} "
                f"observed_model_mmap={got_mmap} full={fmt(full)} "
                f"effective={fmt(surviving)}"
            )

        rows.append(
            (label, requested, proc.returncode, expect_mmap, got_mmap,
             fmt(full, True), fmt(surviving), ",".join(log_modes) or "-",
             actual_text)
        )

    print()
    print("| mode | requested | rc | expect_mmap | got_mmap | mmap_syscall [off..off) flags | last_nonempty_range | logged load_mode | output |")
    print("|---|---|---:|---|---:|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} | {r[8]!r} |")
    print()

    if failures:
        print("FAIL:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("PASS: all requested load modes matched actual model mappings and output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
