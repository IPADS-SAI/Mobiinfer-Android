#!/usr/bin/env python3
"""Plan, smoke-test or run Mobiinfer against five synthetic foreground workloads."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import statistics
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
TRACES = ("01_browser_burst", "02_social_feed_scroll", "03_video_stream",
          "04_heavy_3d_game", "05_camera_burst_record")
SECONDS = 20
BLOCK = "ABBA"
TOKENS = 768


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profiles(directory=HERE / "templates"):
    result = {}
    for name in TRACES:
        path = directory / (name + ".csv")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["ts_ms"]) for row in rows] != list(range(0, SECONDS * 1000, 100)):
            raise ValueError(f"{name}: expected 200 consecutive 100 ms ticks")
        budgets = {float(row["frame_budget_ms"]) for row in rows}
        if budgets != {8.33 if name[:2] in ("01", "02") else 16.67}:
            raise ValueError(f"{name}: unexpected frame budget")
        result[name] = dict(sha256=digest(path), ticks=len(rows), seconds=SECONDS,
                            phases=sorted({row["phase"] for row in rows}),
                            frame_budget_ms=budgets.pop(),
                            peaks={k: max(float(r[k]) for r in rows)
                                   for k in ("mem_mib", "ddr_gbps", "ufs_read_mbps")})
    return result


def schedule(smoke=False):
    for name in TRACES:
        yield name, "solo", 0, 0
    if not smoke:
        for name in ("llm_only", *TRACES):
            for block in (1, 2):
                for position, arm in enumerate(BLOCK, 1):
                    yield name, arm, block, position


def check_trace(log, name, profile, fixed, scale):
    *ticks, s = [json.loads(line) for line in log.splitlines() if line.strip()]
    if (s.get("summary") is not True or Path(s["trace"]).stem != name
            or s["ticks"] != profile["ticks"]
            or [t["ts_ms"] for t in ticks] != list(range(1000, SECONDS * 1000 + 1, 1000))
            or not SECONDS <= s["duration_s"] < SECONDS + 1):
        raise ValueError(f"{name}: incomplete or mistimed trace")
    if (sorted(s["phases"]) != profile["phases"]
            or not all(p["frames"] > 0 for p in s["phases"].values())
            or sum(p["frames"] for p in s["phases"].values()) != s["frames_total"]
            or sum(p["jank"] for p in s["phases"].values()) != s["jank_frames"]
            or not 0 <= s["severe_jank_frames"] <= s["jank_frames"] <= s["frames_total"]
            or not math.isclose(100 * s["jank_frames"] / s["frames_total"],
                                s["jank_rate_pct"], abs_tol=0.001)):
        raise ValueError(f"{name}: missing phases or bad frame counts")
    peak = math.ceil(int(profile["peaks"]["mem_mib"] * scale) / 16) * 16
    if (s.get("carry_quota") is not True or s["ufs_mode"] != "direct" or s["ufs_errors"] or s["pin_failures"]
            or s["peak_mem_mib"] != peak
            or not all(math.isfinite(s[k]) and s[k] > 0 for k in (
                "iters_per_ms", "frame_p99_ms", "ufs_target_mbps", "ufs_actual_mbps",
                "ddr_target_gbps", "ddr_actual_gbps"))):
        raise ValueError(f"{name}: invalid CPU affinity, memory, DDR or direct IO")
    if fixed is not None and not math.isclose(s["iters_per_ms"], fixed, rel_tol=1e-5):
        raise ValueError(f"{name}: calibration changed within suite")
    if any(not 0 < s[k] <= 100.01 for k in ("ufs_fulfillment_pct", "ddr_fulfillment_pct")):
        raise ValueError(f"{name}: impossible delivered/target ratio with fractional carry")
    return s


def replay_args(root, name, ufs_file, fixed, smoke):
    cmd = [str(root / "app_workload_replayer"), "--trace", str(root / "templates" / (name + ".csv")),
           "--ufs-file", str(ufs_file), "--duration-s", str(SECONDS), "--carry-quota", "1"]
    cmd += ["--iters-per-ms", str(fixed)] if fixed else ["--frame-calib-ms", "500"]
    if smoke:
        cpus = sorted(os.sched_getaffinity(0))
        cmd += ["--prime-cpus", str(cpus[-1]), "--perf-cpus", str(cpus[0])]
        for resource in ("mem", "ddr", "cpu", "ufs"):
            cmd += [f"--{resource}-scale", "0.02"]
    return cmd


def smoke_setup(root):
    (root / "templates").symlink_to(HERE / "templates")
    subprocess.run(["c++", "-std=c++17", "-pthread", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(HERE / "app_workload_replayer.cpp"), "-o", str(root / "app_workload_replayer")],
                   check=True)
    # Non-sparse, temporary read target on the output filesystem. Never touch model data.
    ufs = root / "io.bin"
    with ufs.open("xb") as stream:
        for _ in range(16):
            stream.write(os.urandom(1024 * 1024))
    return ufs


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def run_matrix(args, plan, root, ufs):
    smoke = args.mode == "smoke"
    fixed = args.iters_per_ms
    rows = []
    golden = None
    for name, arm, block, position in plan["schedule"]:
        tag = f"{name}-{block}-{position}-{arm}"
        print(tag, flush=True)
        folder = args.out / tag
        folder.mkdir()
        row = dict(profile=name, arm=arm, block=block, position=position)
        fg = None
        if name != "llm_only":
            fg = replay_args(root, name, ufs, fixed, smoke)
            if not smoke:
                fg = remote(args, fg, 40)
        if arm == "solo":
            with (folder / "frames.jsonl").open("wb") as out, (folder / "replay.log").open("wb") as err:
                subprocess.run(fg, stdout=out, stderr=err, check=True, timeout=50)
        else:
            htp_arch = int(getattr(args, "htp_arch", 81))
            cli = ["env", f"GGML_HEXAGON_ARCH={htp_arch}",
                   f"GGML_HEXAGON_HOSTBUF={1 if htp_arch >= 81 else 0}"]
            model_profile = getattr(args, "model_profile", None)
            if model_profile:
                cli.append(f"MOBI_MODEL_PROFILE={model_profile}")
            decode_window = getattr(args, "decode_window", None)
            if decode_window is not None:
                cli.append(f"LLAMA_MOE_DECODE_WINDOW={decode_window}")
            cli += ["sh", str(root / "mobiinfer_cli.sh"), args.a if arm == "A" else args.b,
                    args.model_dir, str(args.tokens)]
            row.update(run_cli(remote(args, cli, 240), fg, folder, args.tokens))
            if golden is None:
                golden = row["prompt_tokens"], row["body_sha256"]
            if (row["prompt_tokens"], row["body_sha256"]) != golden:
                raise ValueError(f"{tag}: prompt length or generated text diverges from first A")
        if fg:
            log = (folder / "frames.jsonl").read_text()
            summary = check_trace(log, name, plan["profiles"][name], fixed, 0.02 if smoke else 1)
            fixed = summary["iters_per_ms"]
            row.update({k: v for k, v in summary.items() if k not in ("summary", "trace", "phases")})
            if summary["late_ticks"]:
                print(f"Review {tag}: {summary['late_ticks']} missed tick deadlines", flush=True)
        save(folder / "sample.json", row)
        rows.append(row)
        if not smoke:
            time.sleep(2)
    with (args.out / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    if not smoke:
        compare(args.out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "smoke", "run"))
    parser.add_argument("--out", type=Path, help="new host output directory")
    parser.add_argument("--iters-per-ms", type=float, help="reuse the calibration from A/A")
    parser.add_argument("--tokens", type=int, default=TOKENS, help="fixed generation length for all CLI arms")
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--adb-port", type=int, help="optional ADB server port (passes -P)")
    parser.add_argument("--htp-arch", type=int, default=81, help="Hexagon HTP arch suffix (e.g. 79, 81, 85)")
    parser.add_argument("--model-profile", choices=("minicpm47", "qwen4"),
                        help="optional MOBI_MODEL_PROFILE forwarded to mobiinfer_cli.sh (default: minicpm47)")
    parser.add_argument("--decode-window", type=int,
                        help="optional LLAMA_MOE_DECODE_WINDOW override forwarded to mobiinfer_cli.sh")
    parser.add_argument("--serial", help="explicit ADB serial for run")
    parser.add_argument("--device-dir", type=Path, help="device directory with replayer, launcher and templates/")
    parser.add_argument("--ufs-file", help="existing large device file on UFS, read only")
    parser.add_argument("--model-dir", help="device directory with MiniCPM, tiled experts and DSpark")
    parser.add_argument("--a", help="baseline runtime directory on device")
    parser.add_argument("--b", help="candidate runtime directory on device, same as --a for A/A")
    args = parser.parse_args()
    if args.iters_per_ms is not None and not (0 < args.iters_per_ms < math.inf):
        parser.error("invalid calibration")
    if not 0 < args.tokens < 2048:
        parser.error("generation length must be positive and fit the 2048-token context")
    plan = dict(mode=args.mode, profiles=profiles(), schedule=list(schedule(args.mode == "smoke")),
                replayer_source_sha256=digest(HERE / "app_workload_replayer.cpp"),
                launcher_sha256=digest(HERE / "mobiinfer_cli.sh"), carry_quota=True,
                driver_sha256=digest(Path(__file__)), iters_per_ms=args.iters_per_ms,
                tokens=None if args.mode == "smoke" else args.tokens,
                resource_scale=0.02 if args.mode == "smoke" else 1)
    if args.mode == "plan":
        print(json.dumps(plan, indent=2))
        return
    if not args.out:
        parser.error("--out is required for smoke and run")
    if args.mode == "run":
        if not all([args.serial, args.device_dir, args.ufs_file, args.model_dir, args.a, args.b]):
            parser.error("run requires --serial --device-dir --ufs-file --model-dir --a --b")
        if not all(Path(p).is_absolute() for p in (args.device_dir, args.ufs_file, args.model_dir, args.a, args.b)):
            parser.error("all device paths must be absolute")
        plan["device"] = preflight(args, plan["profiles"])
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "plan.json", plan)
    if args.mode == "smoke":
        with tempfile.TemporaryDirectory(dir=args.out.resolve()) as tmp:
            root = Path(tmp)
            run_matrix(args, plan, root, smoke_setup(root))
    else:
        run_matrix(args, plan, args.device_dir, args.ufs_file)
    save(args.out / "collection.json", dict(mode=args.mode, samples=len(plan["schedule"]),
                                            admission="unscored"))


def remote(args, cmd, seconds):
    adb_cmd = shlex.split(args.adb)
    port = getattr(args, "adb_port", None)
    if port is not None:
        adb_cmd += ["-P", str(port)]
    return [*adb_cmd, "-s", args.serial, "shell", "-T",
            shlex.join(["timeout", "-k", "5", str(seconds), *cmd])]


def preflight(args, traces):
    root = args.device_dir
    htp_arch = str(getattr(args, "htp_arch", "81"))
    hashes = {str(root / "templates" / (k + ".csv")): v["sha256"] for k, v in traces.items()}
    hashes[str(root / "mobiinfer_cli.sh")] = digest(HERE / "mobiinfer_cli.sh")
    hashes[str(root / "app_workload_replayer")] = None
    for runtime in (Path(args.a), Path(args.b)):
        for binary in ("bin/llama-cli", f"lib/libggml-htp-v{htp_arch}.so", "lib/libllama.so", "lib/libggml-hexagon.so"):
            hashes[str(runtime / binary)] = None
    lines = subprocess.check_output(remote(args, ["sha256sum", *hashes], 60),
                                    text=True, timeout=70).splitlines()
    actual = dict()
    for line in lines:
        sha, path = line.split(maxsplit=1)
        actual[path] = sha
    if actual.keys() != hashes.keys() or any(sha and actual[k] != sha for k, sha in hashes.items()):
        raise ValueError("device templates or launcher differ from local inputs")
    return dict(serial=args.serial, inputs=actual, a=args.a, b=args.b, model_dir=args.model_dir,
                ufs_file=args.ufs_file)


# This CLI flushes a spinner terminator before the first visible answer, then prints timings.
# Refuse unknown terminal formats rather than hashing prompts, banners or timing text.
PROMPT = b"\n> "
SPINNER_END = b"\x08 \x08"
FOOTER = b"\n\n[ Prompt: "


def body_start(data):
    prompt = data.find(PROMPT)
    i = data.find(SPINNER_END, prompt) if prompt >= 0 else -1
    return i + len(SPINNER_END) if i >= 0 else None


def parse_cli(data, log, chunks, window, expected):
    start = body_start(data)
    end = data.rfind(FOOTER)
    if start is None or end <= start or b"Exiting..." not in data[end:]:
        raise ValueError("incomplete single-turn output")
    timings = re.findall(r"\|\s+(prompt )?eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens", log)
    if [t[0] for t in timings] != ["prompt ", ""] or int(timings[1][2]) != expected:
        raise ValueError("wrong generation length or missing CLI timings")
    (_, p_ms, p_n), (_, d_ms, d_n) = timings
    if min(float(p_ms), float(d_ms), int(p_n)) <= 0:
        raise ValueError("invalid CLI timings")
    row = dict(body_sha256=hashlib.sha256(data[start:end]).hexdigest(),
               prompt_tokens=int(p_n), output_tokens=int(d_n),
               prompt_tps=1000 * int(p_n) / float(p_ms), decode_tps=1000 * int(d_n) / float(d_ms))
    if window:
        begin, finish = window
        stamps = [ts for lo, hi, ts in chunks if lo < end and hi > start]
        # Use real body bytes on both sides. A running process or its final banner proves nothing.
        during = [ts for ts in stamps if begin <= ts <= finish]
        if (not during or min(stamps) > begin or max(stamps) < finish
                or float(d_ms) < SECONDS * 1000 or finish - begin < SECONDS):
            raise ValueError("visible generation did not span the entire foreground run")
        points = [begin, *during, finish]
        row.update(stream_events=len(during), replay_wall_s=finish - begin,
                   max_stream_gap_s=max(b - a for a, b in zip(points, points[1:])))
    return row


def run_cli(command, replay, folder, expected=TOKENS):
    data = bytearray()
    chunks = []
    window = None
    fg = None
    start = time.monotonic()
    with (folder / "stdout").open("wb") as output, (folder / "stderr").open("wb") as err:
        cli = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        try:
            while True:
                now = time.monotonic() - start
                if now > 255 or (fg and not window and now - begin > 50):
                    raise TimeoutError("timed out during collection")
                if fg and not window and fg.poll() is not None:
                    if fg.returncode:
                        raise RuntimeError("replay failed")
                    window = begin, now
                if not select.select([cli.stdout], [], [], 0.05)[0]:
                    continue
                buf = os.read(cli.stdout.fileno(), 65536)
                if not buf:
                    break
                chunks.append((len(data), len(data) + len(buf), time.monotonic() - start))
                output.write(buf)
                data.extend(buf)
                if replay and fg is None:
                    i = body_start(data)
                    if i is not None and len(data) > i:
                        begin = time.monotonic() - start
                        with (folder / "frames.jsonl").open("wb") as out, (folder / "replay.log").open("wb") as log:
                            fg = subprocess.Popen(replay, stdout=out, stderr=log)
            if cli.wait(timeout=5):
                raise RuntimeError("CLI failed")
            if replay and not window:
                raise ValueError("CLI finished before replay or no answer was observed")
        finally:
            for process in (fg, cli):
                if process and process.poll() is None:
                    process.kill()
                    process.wait()
            cli.stdout.close()
            save(folder / "stream.json", dict(chunks=chunks, replay_window=window))
    return parse_cli(data, (folder / "stderr").read_text(errors="replace"), chunks, window, expected)


def compare(out, rows):
    metrics = ("prompt_tps", "decode_tps", "jank_rate_pct", "frame_p99_ms",
               "severe_jank_frames", "ddr_actual_gbps", "ufs_actual_mbps", "late_ticks")
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile", "block", "metric", "solo", "A", "B", "B-A", "change_pct",
                         "n_A", "n_B", "cv_A_pct", "cv_B_pct"])
        for name in ("llm_only", *TRACES):
            group = [r for r in rows if r["profile"] == name]
            for block in (1, 2, "all"):
                both = [r for r in group if r["arm"] != "solo" and block in ("all", r["block"])]
                for k in metrics:
                    if name == "llm_only" and k not in ("prompt_tps", "decode_tps"):
                        continue
                    solo = next((r[k] for r in group if r["arm"] == "solo" and k in r), "")
                    samples = [[r[k] for r in both if r["arm"] == arm] for arm in "AB"]
                    a, b = map(statistics.median, samples)
                    rel = 100 * (b / a - 1) if a and k != "jank_rate_pct" else ""
                    cv = [100 * statistics.stdev(v) / statistics.mean(v) if any(v) else "" for v in samples]
                    writer.writerow([name, block, k, solo, a, b, b - a, rel, *map(len, samples), *cv])


if __name__ == "__main__":
    main()
