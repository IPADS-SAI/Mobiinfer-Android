#!/usr/bin/env python3
"""DIO load-mode probe tests.

Standalone run (stdlib + system compiler/strace only):
  python3 tests/test-load-mode-dio.py \
      --model /path/to/model.gguf --build-dir /path/to/build

--binary /path/to/llama-completion may be given instead of --build-dir.
The test exits non-zero when the CLI -lm/--load-mode dio request does not
reach the model loader or when explicit model-layer DIRECT_IO/NONE probes
do not match the traced file opens and reads.
"""

import argparse
import mmap
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROBE_CPP = r'''
#include "llama.h"
#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    const char * model_path = argv[1];
    const char * mode = argv[2];

    enum llama_load_mode lm = LLAMA_LOAD_MODE_NONE;
    if (std::strcmp(mode, "dio") == 0) lm = LLAMA_LOAD_MODE_DIRECT_IO;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = lm;
    mp.n_gpu_layers = 0;
    mp.check_tensors = true;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        std::printf("load_ok=0\n");
        llama_backend_free();
        return 7;
    }
    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof(desc));
    std::printf("load_ok=1 model_size=%llu desc=%s\n",
                (unsigned long long) llama_model_size(model), desc);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
'''


def compare_page(path):
    """Check direct-read support independently of the CLI and loader."""
    with open(path, "rb") as stream, mmap.mmap(-1, 4096) as page:
        normal = stream.read(4096)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except OSError as exc:
            print("Direct open unavailable:", exc)
            return False
        try:
            size = os.preadv(fd, [page], 0)
            if size != len(normal) or page[:size] != normal:
                fail("aligned direct data differs from the buffered read")
            try:
                print("Unaligned direct read returned", os.preadv(fd, [page], 1))
            except OSError as exc:
                print("Unaligned direct read:", exc)
            return size > 0
        finally:
            os.close(fd)


FAILURES = []


def fail(msg):
    print("FAIL: " + msg)
    FAILURES.append(msg)


def run(cmd, trace_path=None, env=None, timeout=120):
    if trace_path is not None:
        cmd = ["strace", "-f", "-yy", "-e", "trace=openat,open,read,pread64,close",
               "-o", str(trace_path)] + cmd
    return subprocess.run(cmd, text=True, capture_output=True, env=env, timeout=timeout)


def parse_trace(path):
    opens = []       # dict(path, flags, fd, ok)
    read_bytes = {}  # path -> bytes read while open flags had O_DIRECT
    buffered_bytes = {}
    fd_flags = {}    # The traced loader threads share descriptors.
    rx_pid = re.compile(r"^(\d+)\s+(.*)$")
    rx_open = re.compile(r'^open(?:at)?\(.*?"([^"]+)",\s*([^)]*)\)\s*=\s*(-?\d+)(?:<([^>]*)>)?')
    rx_close = re.compile(r"^close\((\d+)<([^>]*)>\)\s*=\s*0")
    rx_read = re.compile(r"^(?:read|pread64)\((\d+)<([^>]*)>,.*\)\s*=\s*(-?\d+)\s*$")
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            mpid = rx_pid.match(line)
            body = mpid.group(2) if mpid else line
            m = rx_open.match(body)
            if m:
                p, flags, fd, fdpath = m.group(1), m.group(2), int(m.group(3)), m.group(4)
                if fd >= 0:
                    opens.append({"path": fdpath or p, "flags": flags, "fd": fd, "ok": True})
                    fd_flags[fd] = (fdpath or p, flags)
                continue
            m = rx_close.match(body)
            if m:
                fd_flags.pop(int(m.group(1)), None)
                continue
            m = rx_read.match(body)
            if m:
                fd, fdpath, n = int(m.group(1)), m.group(2), int(m.group(3))
                if n <= 0:
                    continue
                flags = fd_flags.get(fd, (fdpath, ""))[1]
                if "O_DIRECT" in flags:
                    read_bytes[fdpath] = read_bytes.get(fdpath, 0) + n
                else:
                    buffered_bytes[fdpath] = buffered_bytes.get(fdpath, 0) + n
    return opens, read_bytes, buffered_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", help="path to llama-completion")
    ap.add_argument("--build-dir", help="build directory (locates bin/llama-completion and libs)")
    ap.add_argument("--include-dir", help="repository include directory containing llama.h")
    args = ap.parse_args()

    os.environ.pop("LLAMA_ARG_LOAD_MODE", None)

    model = os.path.realpath(args.model)
    inc_dir = Path(args.include_dir) if args.include_dir else Path(__file__).resolve().parent.parent / "include"
    ggml_inc_dir = inc_dir.parent / "ggml" / "include"
    if args.binary:
        binary = Path(args.binary).resolve()
    elif args.build_dir:
        build_dir = Path(args.build_dir).resolve()
        binary = build_dir / "bin" / "llama-completion"
    else:
        sys.exit("need --binary or --build-dir")
    lib_dir = binary.parent

    if not os.path.isfile(model):
        sys.exit("missing model: " + model)
    if not binary.is_file():
        sys.exit("missing llama-completion: " + str(binary))
    if shutil.which("strace") is None:
        sys.exit("strace not found")
    if not (inc_dir / "llama.h").is_file():
        sys.exit("missing llama.h under " + str(inc_dir))

    base_args = [
        str(binary), "--offline", "--no-conversation", "--simple-io",
        "--no-warmup", "--no-display-prompt", "-lv", "4",
        "-m", model, "-p", "Once upon a time", "-n", "4",
        "-t", "1", "--seed", "42", "--temp", "0", "-c", "256",
    ]

    with tempfile.TemporaryDirectory(prefix="load-mode-dio-") as td:
        td = Path(td)
        print("model=" + model)
        print("binary=" + str(binary))
        print("filesystem=" + str(subprocess.run(
            ["stat", "-f", "-c", "%T", model], text=True,
            stdout=subprocess.PIPE).stdout.strip()))

        raw_direct_ok = compare_page(model)
        print("Direct read supported:", raw_direct_ok)
        # CLI no-arg control.
        tn = td / "normal.trace"
        pn = run(base_args, tn)
        if pn.returncode != 0:
            fail("normal CLI exited %d" % pn.returncode)
        n_opens, _, _ = parse_trace(tn)
        n_model_opens = [o for o in n_opens if o["path"] == model]
        if any("O_DIRECT" in o["flags"] for o in n_model_opens):
            fail("no-arg CLI unexpectedly opened model with O_DIRECT")
        if "(load_mode = mmap)" not in pn.stderr and "(load_mode = none)" not in pn.stderr:
            fail("no-arg CLI missing mmap/none load_mode log")
        if "(load_mode = dio)" in pn.stderr:
            fail("no-arg CLI unexpectedly reports load_mode = dio")
        print("CLI no-arg: rc=%d model_opens=%d stdout=%r" %
              (pn.returncode, len(n_model_opens), pn.stdout))

        # CLI --load-mode dio must reach the model loader.
        tdio = td / "dio.trace"
        pd = run(base_args + ["--load-mode", "dio"], tdio)
        if pd.returncode != 0:
            fail("dio CLI exited %d" % pd.returncode)
        if not pn.stdout.strip() or pd.stdout != pn.stdout:
            fail("dio CLI output differs from no-arg: %r vs %r" % (pd.stdout, pn.stdout))
        d_opens, d_dir, _ = parse_trace(tdio)
        d_model_opens = [o for o in d_opens if o["path"] == model]
        cli_has_odirect = any("O_DIRECT" in o["flags"] for o in d_model_opens)
        cli_fell_back = "Falling back to buffered I/O" in pd.stderr or "Falling back to buffered IO" in pd.stderr
        if not cli_has_odirect and not cli_fell_back:
            fail("CLI --load-mode dio did not open model with O_DIRECT")
        elif raw_direct_ok and not d_dir.get(model) and "Falling back" not in pd.stderr:
            fail("dio did not read from a direct fd or report fallback")
        if "(load_mode = dio)" not in pd.stderr:
            fail("CLI --load-mode dio log does not report load_mode = dio")
        print("CLI --load-mode dio: rc=%d output_match=%s O_DIRECT_opens=%d direct_bytes=%d" %
              (pd.returncode, pd.stdout == pn.stdout,
               sum(1 for o in d_model_opens if "O_DIRECT" in o["flags"]),
               d_dir.get(model, 0)))
        if "Falling back to buffered" in pd.stderr:
            print("info CLI dio fell back to buffered I/O: " +
                  next((l for l in pd.stderr.splitlines() if "Falling back" in l), ""))

        # Model-layer explicit load_mode probe.
        probe_src = td / "probe.cpp"
        probe_src.write_text(PROBE_CPP)
        probe_exe = td / "probe"
        cxx = os.environ.get("CXX", "g++")
        cc = subprocess.run([
            cxx, "-std=c++11", "-O2", "-I" + str(inc_dir), "-I" + str(ggml_inc_dir), str(probe_src),
            "-L" + str(lib_dir), "-Wl,-rpath," + str(lib_dir), "-lllama",
            "-o", str(probe_exe)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if cc.returncode != 0:
            sys.exit("probe compile failed:\n" + cc.stdout)
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = str(lib_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

        sizes = {}
        for mode, expect_direct in (("none", False), ("dio", True)):
            tpath = td / (mode + "_probe.trace")
            p = run([str(probe_exe), model, mode], tpath, env=env)
            if p.returncode != 0:
                fail("model probe %s exited %d: %s" % (mode, p.returncode, p.stdout.strip()))
            m = re.search(r"load_ok=1 model_size=(\d+)", p.stdout)
            if not m:
                fail("model probe %s did not load model: %s" % (mode, p.stdout.strip()))
            else:
                sizes[mode] = int(m.group(1))
            if "(load_mode = %s)" % mode not in p.stderr:
                fail("model probe %s log missing load_mode = %s" % (mode, mode))
            opens, direct, buffered = parse_trace(tpath)
            mopens = [o for o in opens if o["path"] == model]
            has_direct_open = any("O_DIRECT" in o["flags"] for o in mopens)
            fell_back = ("Falling back to buffered I/O" in p.stderr or
                         "Falling back to buffered IO" in p.stderr)
            if expect_direct:
                if raw_direct_ok:
                    if not has_direct_open:
                        fail("DIRECT_IO probe did not open model with O_DIRECT")
                    if direct.get(model, 0) <= 0:
                        fail("DIRECT_IO probe read no bytes from O_DIRECT fd")
                    if fell_back:
                        fail("DIRECT_IO probe unexpectedly fell back on O_DIRECT-capable filesystem")
                elif not fell_back:
                    fail("DIRECT_IO probe neither succeeded directly nor reported buffered fallback")
                if not has_direct_open and not fell_back:
                    fail("DIRECT_IO probe missing O_DIRECT open attempt and fallback log")
            else:
                if has_direct_open:
                    fail("NONE probe unexpectedly opened model with O_DIRECT")
                if direct.get(model, 0) > 0:
                    fail("NONE probe read bytes from an O_DIRECT fd")
                if buffered.get(model, 0) <= 0:
                    fail("NONE probe read no buffered bytes from model")
            print("model probe %s: load_ok=%s O_DIRECT_opens=%d direct_bytes=%d buffered_bytes=%d fallback=%s" %
                  (mode, "1" if mode in sizes else "0",
                   sum(1 for o in mopens if "O_DIRECT" in o["flags"]),
                   direct.get(model, 0), buffered.get(model, 0), str(fell_back).lower()))

        if len(sizes) == 2 and sizes["none"] != sizes["dio"]:
            fail("model sizes differ between NONE and DIRECT_IO: %r" % sizes)

    if FAILURES:
        print("RESULT: FAIL (%d failures)" % len(FAILURES))
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
