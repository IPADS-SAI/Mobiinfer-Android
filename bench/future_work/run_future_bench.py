#!/usr/bin/env python3
"""Deferred experimental benchmark runner (Future Work).

Contains deferred evaluation tracks not currently part of the active bench matrix:
  - multi-turn : Shared-prefix multi-turn dialogue + optional snapshot-reload hook
  - cold-start : Cold page-cache drop / restart hook + first-token TTFT
  - thermal    : Sustained steady-state decode + temperature & J/token telemetry
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "speed"))
import run_speed_bench as sb  # noqa: E402


def sample_device_telemetry(serial: Optional[str] = None, adb_port: int = 5037) -> Dict[str, Optional[float]]:
    """Sample battery temperature (C) and instantaneous power (mW) via ADB or sysfs."""
    if serial:
        cmd = ["adb", "-P", str(adb_port), "-s", serial, "shell", "dumpsys battery"]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=5)
            temp_c = None
            volt_mv = None
            curr_ua = None
            for line in out.splitlines():
                s = line.strip().lower()
                if s.startswith("temperature:"):
                    temp_c = float(s.split(":", 1)[1].strip()) / 10.0
                elif s.startswith("voltage:"):
                    volt_mv = float(s.split(":", 1)[1].strip())
                elif s.startswith("current now:"):
                    curr_ua = abs(float(s.split(":", 1)[1].strip()))
            power_mw = (volt_mv * curr_ua / 1e6) if (volt_mv is not None and curr_ua is not None) else None
            return {"battery_temp_c": temp_c, "power_mw": round(power_mw, 1) if power_mw is not None else None}
        except Exception:
            return {"battery_temp_c": None, "power_mw": None}

    temp_c = None
    tz_root = Path("/sys/class/thermal")
    if tz_root.exists():
        for tz in sorted(tz_root.glob("thermal_zone*/temp")):
            try:
                val = float(tz.read_text().strip())
                temp_c = val / 1000.0 if val > 200 else val
                break
            except Exception:
                continue
    return {"battery_temp_c": round(temp_c, 1) if temp_c is not None else None, "power_mw": None}


def _load_long_doc_prefix(context_tokens: int) -> str:
    """Load a real long-document excerpt from bench/speed/datasets/en/."""
    rows = sb.load_builtin_datasets("en", ["long_summary"])
    doc = rows[0]["prompt"]
    char_budget = max(1000, int(context_tokens * 4))
    return doc[:char_budget]


def cmd_multi_turn(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = _load_long_doc_prefix(args.context_tokens)
    followups = [
        "Summarize the three most frequent operational themes from the archive above.",
        "Which sections showed the highest variance in latency metrics? List up to 4.",
        "Draft a 5-point operational checklist based strictly on the report.",
        "Convert that checklist into a compact JSON schema with priority levels.",
        "Identify any missing telemetry signals that should be added in the next survey cycle.",
        "Write a concise two-sentence executive conclusion for leadership.",
    ][: args.turns]

    messages: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    for idx in range(1, args.turns + 1):
        q = followups[(idx - 1) % len(followups)]
        user_content = f"Archive:\n\n{doc}\n\nQuestion 1: {q}" if idx == 1 else f"Question {idx}: {q}"
        if args.reload_hook and idx == args.reload_before_turn:
            subprocess.run(args.reload_hook, shell=True, check=True, timeout=120)
        messages.append({"role": "user", "content": user_content})
        res = sb.stream_chat_completion(
            base_url=args.base_url,
            model=args.model,
            messages=messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            cache_prompt=True,
            timeout=args.timeout,
            api_key=args.api_key,
        )
        reply = res.pop("output_text", "") or f"Turn {idx} response ({res['sha256']})."
        messages.append({"role": "assistant", "content": reply})
        records.append({"id": f"turn_{idx}", "turn": idx, "bucket": "cold_turn1" if idx == 1 else "warm_followup", **res})

    warm_ttfts = [r["ttft_ms"] for r in records[1:]]
    summary = {
        "mode": "multi-turn",
        "label": args.label,
        "context_tokens": args.context_tokens,
        "turns": len(records),
        "turn1_ttft_ms": records[0]["ttft_ms"] if records else None,
        "warm_median_ttft_ms": round(statistics.median(warm_ttfts), 2) if warm_ttfts else None,
        "records": records,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def cmd_thermal(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = (
        "Analyze the following report and produce a thorough technical breakdown:\n\n"
        + _load_long_doc_prefix(args.context_tokens)
        + "\n\nDetailed analysis:"
    )

    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    step = 0
    while True:
        elapsed = time.perf_counter() - t0
        if step > 0 and elapsed >= args.duration_sec:
            break
        if args.max_iterations > 0 and step >= args.max_iterations:
            break
        step += 1
        tel_before = sample_device_telemetry(args.serial, args.adb_port)
        res = sb.stream_chat_completion(
            base_url=args.base_url,
            model=args.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            ignore_eos=args.ignore_eos,
            timeout=args.timeout,
            api_key=args.api_key,
        )
        res.pop("output_text", None)
        tel_after = sample_device_telemetry(args.serial, args.adb_port)
        power_mw = tel_after["power_mw"] if tel_after.get("power_mw") is not None else tel_before.get("power_mw")
        temp_c = tel_after["battery_temp_c"] if tel_after.get("battery_temp_c") is not None else tel_before.get("battery_temp_c")
        energy_j = (power_mw / 1000.0) * (res["wall_ms"] / 1000.0) if power_mw is not None else None
        j_per_tok = (energy_j / res["completion_tokens"]) if (energy_j is not None and res["completion_tokens"] > 0) else None
        records.append({
            "id": f"thermal_iter_{step:03d}",
            "bucket": "thermal",
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "temp_c": temp_c,
            "power_mw": power_mw,
            "j_per_tok": round(j_per_tok, 4) if j_per_tok is not None else None,
            **res,
        })

    decs = [r["decode_tps"] for r in records if r.get("decode_tps") is not None]
    temps = [r["temp_c"] for r in records if r.get("temp_c") is not None]
    jtoks = [r["j_per_tok"] for r in records if r.get("j_per_tok") is not None]
    steady_slice = decs[len(decs) // 2 :] if decs else []
    summary = {
        "mode": "thermal",
        "label": args.label,
        "duration_sec": round(time.perf_counter() - t0, 1),
        "iterations": len(records),
        "initial_decode_tps": decs[0] if decs else None,
        "steady_median_decode_tps": round(statistics.median(steady_slice), 2) if steady_slice else None,
        "throttle_ratio": round(statistics.median(steady_slice) / decs[0], 3) if (decs and decs[0] > 0 and steady_slice) else None,
        "peak_temp_c": max(temps) if temps else None,
        "median_j_per_tok": round(statistics.median(jtoks), 4) if jtoks else None,
        "records": records,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def cmd_cold_start(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for rep in range(1, args.repeats + 1):
        hook_ms = 0.0
        if args.cold_hook:
            t_h = time.perf_counter()
            subprocess.run(args.cold_hook, shell=True, check=True, timeout=120)
            hook_ms = (time.perf_counter() - t_h) * 1000.0
        res = sb.stream_chat_completion(
            base_url=args.base_url,
            model=args.model,
            messages=[{"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            timeout=args.timeout,
            api_key=args.api_key,
        )
        res.pop("output_text", None)
        records.append({
            "id": f"cold_r{rep}",
            "bucket": "cold_start",
            "repeat": rep,
            "cold_hook_ms": round(hook_ms, 2),
            "total_cold_ttft_ms": round(hook_ms + res["ttft_ms"], 2),
            **res,
        })
    summary = {
        "mode": "cold-start",
        "label": args.label,
        "median_total_cold_ttft_ms": round(statistics.median(r["total_cold_ttft_ms"] for r in records), 2) if records else None,
        "summary": sb._summarize_records(records),
        "records": records,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MobiInfer deferred benchmark runner (future work)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mt = sub.add_parser("multi-turn", help="Multi-turn shared-prefix cache & optional snapshot reload test")
    sb._add_common_http_args(p_mt)
    p_mt.add_argument("--context-tokens", type=int, default=4096)
    p_mt.add_argument("--turns", type=int, default=6)
    p_mt.add_argument("--max-tokens", type=int, default=256)
    p_mt.add_argument("--reload-hook", default="")
    p_mt.add_argument("--reload-before-turn", type=int, default=4)

    p_th = sub.add_parser("thermal", help="Sustained thermal steady-state & J/token power benchmark")
    sb._add_common_http_args(p_th)
    p_th.add_argument("--context-tokens", type=int, default=4096)
    p_th.add_argument("--duration-sec", type=float, default=300.0)
    p_th.add_argument("--max-iterations", type=int, default=0)
    p_th.add_argument("--max-tokens", type=int, default=512)
    p_th.add_argument("--ignore-eos", action="store_true")
    p_th.add_argument("--serial", default="")
    p_th.add_argument("--adb-port", type=int, default=5037)

    p_cs = sub.add_parser("cold-start", help="Cold page-cache drop / load + first-token TTFT benchmark")
    sb._add_common_http_args(p_cs)
    p_cs.add_argument("--cold-hook", default="")
    p_cs.add_argument("--prompt", default="Summarize the main architectural bottlenecks of mobile MoE inference.")
    p_cs.add_argument("--max-tokens", type=int, default=128)
    p_cs.add_argument("--repeats", type=int, default=3)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch: Dict[str, Callable[[argparse.Namespace], int]] = {
        "multi-turn": cmd_multi_turn,
        "thermal": cmd_thermal,
        "cold-start": cmd_cold_start,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
