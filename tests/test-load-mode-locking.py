#!/usr/bin/env python3
"""Regression test for the effective scope of --load-mode mlock / mmap+mlock.

Independent run (no CMake registration required):
  python3 tests/test-load-mode-locking.py \
      --binary ../build/bin/llama-completion \
      --model /path/to/model.gguf

The test is read-only and uses strace plus Python stdlib only. It compares a
no-load-mode control, --load-mode mlock and --load-mode mmap+mlock with the
same fixed prompt, seed, thread count and generation length. A requested mode
must reach the loader and produce real mlock syscalls; a missing syscall means
the parameter was not propagated (not a host mlock limit). If RLIMIT_MEMLOCK is
too small, the test records the failed mlock errno as a system limit instead of
expecting success. It never changes host limits or production code.
"""

import argparse
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROMPT = "Once upon a time"
SEED = "42"
N_PREDICT = "8"
N_THREADS = "1"

MMAP_RE = re.compile(
    r"\bmmap2?\((?:0x[0-9a-f]+|NULL), (\d+), ([^,]+), ([^,]+), "
    r"(\d+)<([^>]*)>, (\d+)\)\s+=\s+(0x[0-9a-f]+)"
)
MLOCK_RE = re.compile(
    r"\bmlock2?\((0x[0-9a-f]+), (\d+)(?:,\s*[^)]*)?\)\s+=\s+"
    r"(-?\d+)(?:\s+([A-Z0-9_]+))?"
)


def parse_trace(text, model_path):
    model_paths = {os.path.abspath(model_path), os.path.realpath(model_path)}
    mmaps = []
    mlocks = []
    for raw in text.splitlines():
        line = raw.strip()
        if "mmap" in line:
            m = MMAP_RE.search(line)
            if m and "MAP_SHARED" in m.group(3):
                path = m.group(5)
                if any(p == path or p in path for p in model_paths):
                    mmaps.append({
                        "addr": int(m.group(7), 16),
                        "size": int(m.group(1)),
                        "path": path,
                    })
        m = MLOCK_RE.search(line)
        if m:
            mlocks.append({
                "addr": int(m.group(1), 16),
                "size": int(m.group(2)),
                "rc": int(m.group(3)),
                "errno": m.group(4) or "",
            })
    return mmaps, mlocks


def mlock_limit():
    try:
        cur, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        return int(cur), int(hard), resource.RLIM_INFINITY
    except (AttributeError, ValueError, OSError):
        return None, None, None


def classify_locks(mlocks, model_size, limit_cur, rl_inf):
    if not mlocks:
        return "not-attempted"
    failed = [m for m in mlocks if m["rc"] != 0]
    if not failed:
        return "success"
    errnos = {m["errno"] for m in failed if m["errno"]}
    limit_allows = (
        limit_cur is None
        or limit_cur == rl_inf
        or limit_cur >= model_size
    )
    if not limit_allows and errnos and errnos <= {"ENOMEM", "EPERM"}:
        return "partial-limit" if len(failed) < len(mlocks) else "system-limit"
    return "failed(" + ",".join(sorted(errnos or {"unknown"})) + ")"


def run_case(name, binary, model, base_args, extra_args, timeout):
    env = os.environ.copy()
    for key in (
        "LLAMA_ARG_LOAD_MODE",
        "LLAMA_ARG_MLOCK",
        "LLAMA_ARG_MMAP",
        "LLAMA_ARG_DIO",
    ):
        env.pop(key, None)

    with tempfile.TemporaryDirectory(prefix="load-mode-lock-") as tmpdir:
        trace_path = os.path.join(tmpdir, "trace.log")
        cmd = [
            "strace", "-f", "-yy",
            "-e", "trace=mmap,munlock,mlock,mlock2,munlockall,prlimit64,openat",
            "-o", trace_path,
            "--", binary,
        ] + base_args + extra_args
        print(f"=== {name} ===")
        print("command: " + " ".join(cmd))
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "name": name, "cmd": cmd, "timeout": True,
                "rc": None, "stdout": exc.stdout or "", "stderr": exc.stderr or "",
                "mmaps": [], "mlocks": [], "trace_error": "",
            }
        trace_text = ""
        trace_error = ""
        try:
            trace_text = Path(trace_path).read_text(errors="replace")
        except OSError as exc:
            trace_error = str(exc)
        mmaps, mlocks = parse_trace(trace_text, model)

    print(f"exit: {proc.returncode}")
    print(f"stdout: {proc.stdout.strip()!r}")
    lock_lines = [
        line for line in proc.stderr.splitlines()
        if "mlock" in line.lower() or "load_mode" in line
    ]
    if lock_lines:
        print("stderr lock/mode lines: " + " | ".join(lock_lines))
    print("model mmaps: " + repr([
        (hex(m["addr"]), m["size"], m["path"]) for m in mmaps
    ]))
    print("mlock calls: " + repr([
        (hex(m["addr"]), m["size"], m["rc"], m["errno"]) for m in mlocks[:20]
    ]) + (f" (+{len(mlocks) - 20} more)" if len(mlocks) > 20 else ""))
    if trace_error:
        print("trace read error: " + trace_error)
    return {
        "name": name, "cmd": cmd, "timeout": False,
        "rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
        "mmaps": mmaps, "mlocks": mlocks, "trace_error": trace_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="llama-completion or compatible binary")
    parser.add_argument("--model", required=True, help="GGUF model path")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per run")
    args = parser.parse_args()

    if not shutil.which("strace"):
        print("FAIL: strace not found in PATH", file=sys.stderr)
        return 2
    binary = os.path.abspath(args.binary)
    model = os.path.abspath(args.model)
    if not os.path.isfile(binary):
        print(f"FAIL: binary not found: {binary}", file=sys.stderr)
        return 2
    if not os.path.isfile(model):
        print(f"FAIL: model not found: {model}", file=sys.stderr)
        return 2

    limit_cur, limit_hard, rl_inf = mlock_limit()
    model_size = os.path.getsize(model)
    print(f"binary: {binary}")
    print(f"model: {model} ({model_size} bytes)")
    print(
        "RLIMIT_MEMLOCK: "
        f"soft={'unlimited' if limit_cur == rl_inf else limit_cur} "
        f"hard={'unlimited' if limit_hard == rl_inf else limit_hard}"
    )

    base_args = [
        "-m", model,
        "-p", PROMPT,
        "-n", N_PREDICT,
        "--seed", SEED,
        "-t", N_THREADS,
        "-ngl", "0",
        "-c", "128",
        "--temp", "0",
        "--no-warmup",
        "-fit", "off",
        "-no-cnv",
        "--no-display-prompt",
        "--no-perf",
        "--simple-io",
    ]

    cases = [
        ("control", []),
        ("mlock", ["--load-mode", "mlock"]),
        ("mmap+mlock", ["--load-mode", "mmap+mlock"]),
    ]
    results = {}
    failures = []
    for name, extra in cases:
        res = run_case(name, binary, model, base_args, extra, args.timeout)
        results[name] = res
        if res["timeout"]:
            failures.append(f"{name}: timed out after {args.timeout}s")
            continue
        if res["rc"] != 0:
            failures.append(f"{name}: exit code {res['rc']}")
        if res["trace_error"]:
            failures.append(f"{name}: strace trace unreadable: {res['trace_error']}")
        cls = classify_locks(res["mlocks"], model_size, limit_cur, rl_inf)
        res["classification"] = cls
        print(f"classification: {cls}")

    control = results["control"]
    control_out = control["stdout"].strip()
    if not control_out:
        failures.append("control: empty stdout")
    if control["mlocks"]:
        failures.append("control: unexpected mlock syscall without --load-mode/--mlock")
    if not control["mmaps"]:
        failures.append("control: model file was not mmap'd under default auto mode")

    mlock_res = results["mlock"]
    if mlock_res["stdout"].strip() != control_out:
        failures.append("mlock: generated output differs from no-load-mode control")
    if not mlock_res["mlocks"]:
        failures.append(
            "mlock: --load-mode mlock accepted but no mlock/mlock2 syscall observed "
            "(parameter not propagated to model loader; not a host mlock limit)"
        )
    if mlock_res["mmaps"]:
        failures.append("mlock: model file was still mmap'd instead of non-mmap load")
    if mlock_res["classification"] in ("not-attempted",) or mlock_res["classification"].startswith("failed("):
        failures.append(f"mlock: locking outcome unexpected: {mlock_res['classification']}")
    if mlock_res["classification"] == "success":
        locked = sum(m["size"] for m in mlock_res["mlocks"] if m["rc"] == 0)
        if locked < max(1, model_size // 2):
            failures.append(
                f"mlock: successful locked bytes {locked} too small for model {model_size}"
            )

    mm_res = results["mmap+mlock"]
    if mm_res["stdout"].strip() != control_out:
        failures.append("mmap+mlock: generated output differs from no-load-mode control")
    if not mm_res["mmaps"]:
        failures.append("mmap+mlock: model file was not mmap'd")
    if not mm_res["mlocks"]:
        failures.append(
            "mmap+mlock: --load-mode mmap+mlock accepted but no mlock/mlock2 syscall "
            "observed (parameter not propagated to model loader; not a host mlock limit)"
        )
    if mm_res["classification"] == "not-attempted" or mm_res["classification"].startswith("failed("):
        failures.append(f"mmap+mlock: locking outcome unexpected: {mm_res['classification']}")

    attempted_overlap = 0
    successful_overlap = 0
    for lock in mm_res["mlocks"]:
        l_start = lock["addr"]
        l_end = l_start + lock["size"]
        for mmap in mm_res["mmaps"]:
            m_start = mmap["addr"]
            m_end = m_start + mmap["size"]
            overlap = max(0, min(l_end, m_end) - max(l_start, m_start))
            attempted_overlap += overlap
            if lock["rc"] == 0:
                successful_overlap += overlap
    if mm_res["mlocks"] and attempted_overlap <= 0:
        failures.append("mmap+mlock: mlock ranges do not overlap the model mmap")
    if mm_res["classification"] == "success":
        if successful_overlap < max(1, model_size // 2):
            failures.append(
                "mmap+mlock: successful mlock does not cover model mapping "
                f"({successful_overlap} of {model_size} bytes)"
            )

    if failures:
        print("RESULT: FAIL")
        for item in failures:
            print("FAIL: " + item)
        return 1
    print(
        "RESULT: PASS "
        f"(mlock={mlock_res['classification']}, "
        f"mmap+mlock={mm_res['classification']}, output={control_out!r})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
