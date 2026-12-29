#!/usr/bin/env python3
"""MiniCPM-o 5.5 full-duplex regression gates.

Run --tier all --dry-run to see the plan. Host tests require a configured
build and run through CTest and the Android Gradle wrapper by default.
For device runs, provision the app, model and fixtures separately and pass
--device-cmd 'path/to/probe'. The harness invokes this host-side automation
adapter as PROBE SCENARIO [scenario options] --adb-bin BIN --package-name PKG
[--serial SERIAL] [--adb-port PORT] [--model-dir DEVICE_DIR]. The adapter may
drive instrumentation, a device CLI, or UI automation. Stdout must contain
one JSON object. Stderr and raw evidence are never included in reports.

Scenarios and evidence contract (keys are required unless stated):
  forced-speak: step0 (branch tokens for one listen and one speak fixture),
    event_slot_consumed, forced_branch (token) for an otherwise-listen fixture.
  dspark --verify-width N --temp 0: width, temperature, token_ids (same fixture
    and seed each time), tokens_per_second (decode), tts_hidden_aligned.
  t2w: sample_rate_hz, nt3, causal_hift_dtype, nonfinite_samples (PCM scan),
    logs (native T2W RTF lines plus 'ai_speaking=true APM=0ms' measurements
    covering AI speech with silent mic input).
  barge-in: interrupted_during_speech, latency_ms (onset to output stop),
    pre_roll_ms (captured audio before onset), same_session.
  vision --watch-seconds N: backend, encoder, cdsp_ssr (new system events),
    stale_mic_units, stale_camera_frames (exercise mute/off while work is
    pending), mic_mute_exercised, camera_off_exercised, samples (continuous
    camera-on interval, relative seconds in time_s, badge seq and peak
    in_flight since prior sample; include the start and end).
  quick-tasks: tasks (one record per id in QUICK_TASKS), each with id,
    live_subtitle, vector_icon, chat_card (committed in MainActivity),
    completed_during_speech, speech_uninterrupted, effect_verified (note,
    spoken time and battery, or clipboard OCR as applicable).
  soak-status: main_activity, call_active, teardown_complete (native
    teardown), dmabuf_bytes (call-owned DMA-BUF allocation measurement in
    the same scope throughout, even after teardown).
  soak-enter: open Video Phone from MainActivity and return once live
    (JSON object, possibly empty). The harness sends KEYCODE_BACK itself.
  rollover --ctx-size 4096: borrow_fallback, ctx_size, logs (snapshot
    rollover diagnostic with restored=1), recovered (successful next turn).

Adapters must run the specified stimuli and return observed values. The
soak requires an idle MainActivity at entry and polls soak-status after
KEYCODE_BACK. Status probes should be fast and have no UI side effects.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[3]
LISTEN = "<|listen|>"
SPEAK = "<|speak|>"
QUICK_TASKS = {
    "watch_notes": "边看边记笔记",
    "time_battery": "播报时间与电量",
    "ocr_clipboard": "提取画面文字到剪贴板",
}
RTF_LIMIT = 0.80
MIN_CALL_MIB = 1500
MAX_RECOVERY_SHORTFALL_MIB = 250
TEARDOWN_LIMIT_S = 3.0
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"
NONFINITE = r"[+-]?(?:nan|inf(?:inity)?)"
METRIC = rf"(?:{NUMBER}|{NONFINITE})"


def result(errors, **metrics):
    return {"status": "fail" if errors else "pass", "errors": errors, "metrics": metrics}


def number(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def count(value):
    return type(value) is int and value >= 0


def require_true(data, keys):
    return [f"{key} must be true" for key in keys if data.get(key) is not True]


def parse_memavailable(text):
    """Convert Linux MemAvailable (reported in KiB) to MiB."""
    match = re.search(r"^MemAvailable:\s*(\d+)\s+kB[ \t]*$", text, re.M)
    if match is None:
        raise ValueError("MemAvailable is missing from /proc/meminfo")
    return int(match[1]) / 1024


def evaluate_dmabuf_soak(cycles, expected_cycles=3):
    errors = []
    metrics = []
    if len(cycles) != expected_cycles:
        errors.append("incorrect number of soak cycles")
    for index, cycle in enumerate(cycles, 1):
        initial = cycle.get("baseline_mib")
        minimum = cycle.get("in_call_min_mib")
        recovered = cycle.get("post_hangup_mib")
        latency = cycle.get("teardown_s")
        before = cycle.get("baseline_dmabuf_bytes")
        after = cycle.get("post_dmabuf_bytes")
        if not all(number(value) for value in (initial, minimum, recovered, latency)):
            errors.append(f"cycle {index}: missing or invalid memory or timing measurement")
            continue
        if not count(before) or not count(after):
            errors.append(f"cycle {index}: missing or invalid DMA-BUF measurement")
            continue
        shortfall = max(0, initial - recovered)
        growth = after - before
        metrics.append({
            "cycle": index, "baseline_mib": initial, "in_call_min_mib": minimum,
            "post_hangup_mib": recovered, "recovery_shortfall_mib": shortfall,
            "teardown_s": latency, "dmabuf_growth_bytes": growth,
        })
        if minimum < MIN_CALL_MIB:
            errors.append(f"cycle {index}: in-call MemAvailable below 1500 MiB")
        if latency >= TEARDOWN_LIMIT_S:
            errors.append(f"cycle {index}: teardown took 3 seconds or more")
        if shortfall > MAX_RECOVERY_SHORTFALL_MIB:
            errors.append(f"cycle {index}: MemAvailable shortfall exceeds 250 MiB")
        if growth > 0:
            errors.append(f"cycle {index}: DMA-BUF bytes grew")
    if metrics:
        first = cycles[0]
        if count(first.get("baseline_dmabuf_bytes")) and any(
            count(row.get("post_dmabuf_bytes"))
            and row["post_dmabuf_bytes"] > first["baseline_dmabuf_bytes"]
            for row in cycles
        ):
            errors.append("DMA-BUF bytes exceeded the initial baseline")
        if number(first.get("baseline_mib")) and any(
            first["baseline_mib"] - row["post_hangup_mib"] > MAX_RECOVERY_SHORTFALL_MIB
            for row in metrics
        ):
            errors.append("MemAvailable shortfall from the initial baseline exceeds 250 MiB")
    return result(errors, cycles=metrics)


def parse_t2w_logs(logs):
    rtf = []
    apm = []
    nonfinite = 0
    invalid = 0
    for line in logs.splitlines():
        t2w = re.search(r"\bT2W(?:线程|\b)|\bToken2Wav\b|\[profile\].*\bRTF\b", line, re.I)
        ai_speech = re.search(r"\bai_speaking\s*[:=]\s*(?:true|1)\b", line, re.I)
        if (t2w or ai_speech) and re.search(rf"(?<![\w.]){NONFINITE}(?![\w.])", line, re.I):
            nonfinite += 1
        for key, target, relevant in (("RTF", rtf, t2w), ("APM", apm, ai_speech)):
            if not relevant:
                continue
            raw = re.search(rf"\b{key}\s*[:=]\s*(\S+)", line, re.I)
            if raw:
                value = raw[1].rstrip(",;|")
                unit = r"(?:ms)?" if key == "APM" else ""
                parsed = re.fullmatch(rf"({METRIC}){unit}", value, re.I)
                if parsed and number(float(parsed[1])):
                    target.append(float(parsed[1]))
                else:
                    invalid += 1
    return rtf, apm, nonfinite, invalid


def evaluate_t2w_rtf_logs(logs, *, sample_rate_hz, nt3, causal_hift_dtype, nonfinite_samples):
    rtf, apm, nonfinite, invalid = parse_t2w_logs(logs)
    errors = []
    if sample_rate_hz != 24000 or nt3 is not True or causal_hift_dtype != "F16":
        errors.append("24 kHz nt3 + causal_hift-F16 configuration was not observed")
    if not count(nonfinite_samples) or nonfinite_samples != 0 or nonfinite:
        errors.append("zero NaN/Inf was not established")
    if invalid:
        errors.append("invalid RTF or APM metric")
    if not rtf or max(rtf) >= RTF_LIMIT:
        errors.append("T2W RTF must be observed and stay below 0.80")
    if not apm or any(apm):
        errors.append("APM must be observed at 0 ms throughout silent AI speech")
    return result(errors, rtf_samples=len(rtf), max_rtf=max(rtf, default=None),
                  apm_samples=len(apm), max_apm_ms=max(apm, default=None))


def evaluate_vision_pacing_samples(samples, *, watch_seconds=60, cdsp_ssr):
    errors = []
    if not count(cdsp_ssr) or cdsp_ssr != 0:
        errors.append("zero CDSP SSR events was not established")
    if len(samples) < 2 or any(
        not isinstance(row, dict) or not number(row.get("time_s"))
        or not count(row.get("seq")) or not count(row.get("in_flight"))
        for row in samples
    ):
        return result(errors + ["missing or invalid vision telemetry"])
    duration = samples[-1]["time_s"] - samples[0]["time_s"]
    peak = max(row["in_flight"] for row in samples)
    if duration < watch_seconds:
        errors.append("vision watch is shorter than requested")
    if peak > 1:
        errors.append("vision in_flight exceeded 1")
    last_change = samples[0]["time_s"]
    updates = 0
    for previous, current in zip(samples, samples[1:]):
        dt = current["time_s"] - previous["time_s"]
        step = current["seq"] - previous["seq"]
        if not 0 < dt <= 3 or step not in (0, 1):
            errors.append("vision sampling gap, time regression, or badge sequence discontinuity")
            break
        if step:
            if not 0.8 <= current["time_s"] - last_change <= 3:
                errors.append("vision badge cadence is outside the 1 Hz pacing tolerance")
                break
            last_change = current["time_s"]
            updates += 1
    if not updates or samples[-1]["time_s"] - last_change > 3:
        errors.append("vision badge stalled")
    if duration > 0 and updates < 0.8 * duration:
        errors.append("vision badge update rate fell below 0.8 Hz")
    return result(errors, duration_s=duration, peak_in_flight=peak, badge_updates=updates)


def parse_exit_info(text):
    """Return stable exit records without the rotating history index."""
    lines = text.splitlines()
    headers = [line for line in lines if "ApplicationExitInfo" in line]
    records = re.split(r"(?m)^\s*ApplicationExitInfo\s*#\d+\s*:\s*", text)
    if ("ACTIVITY MANAGER PROCESS EXIT INFO" not in text
            or re.search(r"permission denial|securityexception", text, re.I)):
        raise ValueError("dumpsys activity exit-info did not return exit history")
    if not records[1:] and (headers or re.search(r"\breason\s*=", text, re.I)):
        raise ValueError("unrecognized ApplicationExitInfo records")
    for record in records[1:]:
        match = re.search(r"\breason\s*=\s*(\d+|(?:REASON_)?[A-Z_]+)\b", record, re.I)
        if not match:
            raise ValueError("ApplicationExitInfo record is missing a reason")
        if match[1].upper() in {"3", "LOW_MEMORY", "REASON_LOW_MEMORY"}:
            identity = re.search(r"\btimestamp=(.*?)\s+pid=(\d+)\b", record)
            process = re.search(r"\bprocess=(\S+)", record)
            if not identity or not process:
                raise ValueError("low-memory exit record is missing its process or timestamp")
            yield identity[1], identity[2], process[1]


def evaluate_exit_info_lmk(before, after):
    try:
        existing = Counter(parse_exit_info(before))
        current = Counter(parse_exit_info(after))
    except ValueError as exc:
        return result([str(exc)])
    new = sum((current - existing).values())
    return result(["new ApplicationExitInfo REASON_LOW_MEMORY"] if new else [],
                  new_low_memory_exits=new)


def evaluate_forced_speak(data):
    errors = require_true(data, ("event_slot_consumed",))
    if data.get("step0") != [LISTEN, SPEAK] or data.get("forced_branch") != SPEAK:
        errors.append("step-0 listen/speak or input-event forced speak did not match")
    return result(errors)


def evaluate_dspark(b5, b1, min_ratio=1.0):
    errors = []
    for data, width in ((b5, 5), (b1, 1)):
        if (type(data.get("width")) is not int or data["width"] != width
                or not number(data.get("temperature")) or data["temperature"] != 0):
            errors.append(f"incorrect B={width} or temperature")
        errors.extend(require_true(data, ("tts_hidden_aligned",)))
    tokens = b1.get("token_ids")
    draft_tokens = b5.get("token_ids")
    if (not isinstance(tokens, list) or not tokens or not all(map(count, tokens))
            or not isinstance(draft_tokens, list) or not all(map(count, draft_tokens))
            or tokens != draft_tokens):
        errors.append("greedy token parity failed")
    rates = [data.get("tokens_per_second") for data in (b5, b1)]
    if not all(number(rate) and rate > 0 for rate in rates):
        return result(errors + ["missing or invalid DSpark tok/s"])
    ratio = rates[0] / rates[1]
    if not number(ratio) or ratio < min_ratio:
        errors.append("DSpark throughput ratio below configured minimum or invalid")
    return result(errors, b5_tok_s=rates[0], b1_tok_s=rates[1],
                  throughput_ratio=ratio if number(ratio) else None)


def evaluate_barge_in(data):
    errors = require_true(data, ("interrupted_during_speech", "same_session"))
    latency = data.get("latency_ms")
    pre_roll = data.get("pre_roll_ms")
    if not number(latency) or not 0 < latency < 140:
        errors.append("barge-in latency must be positive and below 140 ms")
    if pre_roll != 200:
        errors.append("expected 200 ms of pre-roll")
    return result(errors, latency_ms=latency if number(latency) else None)


def evaluate_quick_tasks(data):
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or any(not isinstance(row, dict) for row in tasks):
        return result(["missing or invalid quick-task evidence"])
    ids = [row.get("id") for row in tasks]
    if any(not isinstance(task, str) for task in ids) or Counter(ids) != Counter(QUICK_TASKS.keys()):
        return result(["expected exactly one observation for each of the three quick tasks"])
    errors = []
    for row in tasks:
        failures = require_true(row, ("live_subtitle", "vector_icon", "chat_card",
                                      "completed_during_speech", "speech_uninterrupted",
                                      "effect_verified"))
        errors.extend(f"{QUICK_TASKS[row['id']]}: {failure}" for failure in failures)
    return result(errors, task_count=len(tasks))


def evaluate_rollover(data, before, after):
    out = evaluate_exit_info_lmk(before, after)
    errors = out["errors"] + require_true(data, ("borrow_fallback", "recovered"))
    logs = data.get("logs", "")
    if data.get("ctx_size") != 4096 or not isinstance(logs, str) or not re.search(
        r"hybrid/M-RoPE snapshot rollover done:.*\brestored=1\b", logs
    ):
        errors.append("4096-context system_state_snapshot restore was not observed")
    return result(errors, **out["metrics"])


DIMENSIONS = (
    "Step-0 binary routing and input-event forced speak",
    "DSpark verify, 4D M-RoPE and TTS hidden alignment",
    "24 kHz Token2Wav RTF and zero-APM continuation",
    "Mid-speech barge-in and 200 ms pre-roll",
    "HTP0 vision pacing, backpressure and mic/camera privacy",
    "Async quick tasks and mid-speech isolation",
    "MainActivity / Video Phone DMA-BUF soak",
    "High-window borrow fallback and 4096-context snapshot rollover",
)

NATIVE_TESTS = {
    1: ("test-omni-o55", "test-omni-fc-protocol"),
    2: ("test-omni-o55", "test-dspark-shortlist"),
}
JVM_DIMENSIONS = (4, 5)
DEFAULT_JVM = (
    "Android-App/MobiInfer-Android/gradlew", "-p", "Android-App/MobiInfer-Android",
    ":app:testDebugUnitTest", "--tests", "*OmniDuplexToolBridgeTest",
)


def argv(value):
    try:
        pieces = shlex.split(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a quoted argv string") from None
    if not pieces or not pieces[0]:
        raise argparse.ArgumentTypeError("command cannot be empty")
    return pieces


def positive_int(value):
    integer = int(value)
    if integer <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return integer


def port(value):
    integer = positive_int(value)
    if integer > 65535:
        raise argparse.ArgumentTypeError("expected a TCP port between 1 and 65535")
    return integer


def positive_float(value):
    scalar = float(value)
    if not number(scalar) or scalar == 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return scalar


def parse_args(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                     epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=("host", "device", "all"), default="host")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--host-cmd", type=argv, help="override CTest; each test name is appended")
    parser.add_argument("--jvm-cmd", type=argv, help="override the complete JVM test command")
    parser.add_argument("--device-cmd", type=argv, help="device automation adapter argv")
    parser.add_argument("--device-smoke", action="store_true", help="run optional CLI/DSpark/barge-in cases")
    parser.add_argument("--adb-bin", default="adb")
    parser.add_argument("--serial", default="")
    parser.add_argument("--adb-port", type=port)
    parser.add_argument("--package-name", default="com.mobiinfer.demo")
    parser.add_argument("--model-dir", default="", help="model bundle directory on the device")
    parser.add_argument("--soak-cycles", type=positive_int, default=3)
    parser.add_argument("--watch-seconds", type=positive_int, default=60)
    parser.add_argument("--soak-seconds", type=positive_int, default=10, help="time to sample each live call")
    parser.add_argument("--command-timeout", type=positive_float, default=180, help="seconds per command")
    parser.add_argument("--dspark-min-ratio", type=positive_float, default=1.0)
    opts = parser.parse_args(args)
    if not re.fullmatch(r"[A-Za-z][\w]*(?:\.[A-Za-z][\w]*)+", opts.package_name, re.ASCII):
        parser.error("--package-name must be a valid Android application ID")
    return opts


def native_command(opts, test, public=False):
    if opts.host_cmd:
        return (["<host-cmd>"] if public else opts.host_cmd) + [test]
    build_dir = "<build-dir>" if public and opts.build_dir != "build" else opts.build_dir
    return ["ctest", "--test-dir", build_dir, "--output-on-failure", "--no-tests=error", "-R", f"^{test}$"]


def jvm_command(opts, public=False):
    if opts.jvm_cmd:
        return ["<jvm-cmd>"] if public else opts.jvm_cmd
    return list(DEFAULT_JVM)


def adb_command(opts, *parts, public=False):
    command = ["<adb-bin>" if public and opts.adb_bin != "adb" else opts.adb_bin]
    if opts.adb_port is not None:
        command.extend(("-P", "<adb-port>" if public else str(opts.adb_port)))
    if opts.serial:
        command.extend(("-s", "<serial>" if public else opts.serial))
    return command + list(parts)


def probe_command(opts, scenario, *parts, public=False):
    if public:
        return ["<device-cmd>", scenario, *parts, "<device options>"]
    command = opts.device_cmd + [scenario, *parts, "--adb-bin", opts.adb_bin,
                                 "--package-name", opts.package_name]
    if opts.serial:
        command.extend(("--serial", opts.serial))
    if opts.adb_port is not None:
        command.extend(("--adb-port", str(opts.adb_port)))
    if opts.model_dir:
        command.extend(("--model-dir", opts.model_dir))
    return command


def device_actions(opts, public=False):
    def probe(scenario, *parts):
        return probe_command(opts, scenario, *parts, public=public)

    def adb(*parts):
        return adb_command(opts, "shell", *parts, public=public)

    package = "<package-name>" if public else opts.package_name
    exit_info = adb("dumpsys", "activity", "exit-info", package)
    return {
        1: [probe("forced-speak")],
        2: [probe("dspark", "--verify-width", str(width), "--temp", "0") for width in (5, 1)],
        3: [probe("t2w")],
        4: [probe("barge-in")],
        5: [probe("vision", "--watch-seconds", str(opts.watch_seconds))],
        6: [probe("quick-tasks")],
        7: [probe("soak-status"), adb("cat", "/proc/meminfo"), probe("soak-enter"),
            adb("input", "keyevent", "KEYCODE_BACK")],
        8: [exit_info, probe("rollover", "--ctx-size", "4096"), exit_info],
    }


def build_plan(opts):
    device = device_actions(opts, public=True)
    plan = []
    for dimension, name in enumerate(DIMENSIONS, 1):
        if opts.tier in ("host", "all"):
            commands = [native_command(opts, test, public=True) for test in NATIVE_TESTS.get(dimension, ())]
            if dimension in JVM_DIMENSIONS:
                commands.append(jvm_command(opts, public=True))
            if commands:
                plan.append({"dimension": dimension, "name": name, "tier": "host", "commands": commands})
        if opts.tier in ("device", "all"):
            entry = {"dimension": dimension, "name": name, "tier": "device", "commands": device[dimension]}
            if dimension in (1, 2, 4):
                entry["optional"] = True
                entry["enabled"] = opts.device_smoke
            elif dimension == 7:
                entry["cycles"] = opts.soak_cycles
                entry["sample_seconds_per_call"] = opts.soak_seconds
                entry["sequence"] = (
                    "Check idle MainActivity, read baseline memory, enter call, sample memory, "
                    "send BACK, poll teardown, then read recovery memory."
                )
            plan.append(entry)
    return plan


class ProbeError(Exception):
    """Errors containing only fixed, report-safe messages."""


class Runner:
    def __init__(self, opts):
        self.opts = opts
        self.host_results = {}

    def run(self, command, timeout=None):
        try:
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8",
                                       errors="replace", timeout=timeout or self.opts.command_timeout, check=False)
        except subprocess.TimeoutExpired:
            raise ProbeError("command timed out") from None
        except (OSError, ValueError):
            raise ProbeError("could not start command") from None
        if completed.returncode:
            raise ProbeError(f"command exited with status {completed.returncode}")
        return completed.stdout

    def host(self, dimension):
        commands = [native_command(self.opts, test) for test in NATIVE_TESTS.get(dimension, ())]
        if dimension in JVM_DIMENSIONS:
            commands.append(jvm_command(self.opts))
        errors = []
        for index, command in enumerate(commands, 1):
            key = tuple(command)
            if key not in self.host_results:
                try:
                    self.run(command)
                    self.host_results[key] = None
                except ProbeError as exc:
                    self.host_results[key] = str(exc)
            if self.host_results[key]:
                errors.append(f"host command {index}: {self.host_results[key]}")
        return result(errors)

    def probe(self, command, timeout=None):
        try:
            data = json.loads(self.run(command, timeout))
        except ValueError:
            raise ProbeError("device adapter must return a JSON object") from None
        if not isinstance(data, dict):
            raise ProbeError("device adapter must return a JSON object")
        return data

    def soak(self, actions):
        status, memory, enter, back = actions
        cycles = []
        for _ in range(self.opts.soak_cycles):
            initial = self.probe(status)
            if (initial.get("main_activity") is not True or initial.get("call_active") is not False
                    or initial.get("teardown_complete") is not True):
                raise ProbeError("soak requires idle MainActivity and completed teardown")
            baseline = parse_memavailable(self.run(memory))
            minimum = math.inf
            try:
                self.probe(enter)
                if self.probe(status).get("call_active") is not True:
                    raise ProbeError("Video Phone did not become active")
                until = time.monotonic() + self.opts.soak_seconds
                while True:
                    minimum = min(minimum, parse_memavailable(self.run(memory)))
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(0.25, remaining))
                if self.probe(status).get("call_active") is not True:
                    raise ProbeError("Video Phone closed during the soak")
            finally:
                start = time.monotonic()
                self.run(back, TEARDOWN_LIMIT_S)
            while True:
                remaining = TEARDOWN_LIMIT_S - (time.monotonic() - start)
                if remaining <= 0:
                    raise ProbeError("Video Phone teardown exceeded 3 seconds")
                final = self.probe(status, remaining)
                latency = time.monotonic() - start
                if (final.get("teardown_complete") is True and final.get("main_activity") is True
                        and final.get("call_active") is False):
                    break
                time.sleep(0.05)
            cycles.append({
                "baseline_mib": baseline, "in_call_min_mib": minimum,
                "post_hangup_mib": parse_memavailable(self.run(memory)),
                "teardown_s": latency,
                "baseline_dmabuf_bytes": initial.get("dmabuf_bytes"),
                "post_dmabuf_bytes": final.get("dmabuf_bytes"),
            })
        return evaluate_dmabuf_soak(cycles, self.opts.soak_cycles)

    def device(self, dimension, actions):
        if dimension == 7:
            return self.soak(actions)
        if dimension == 8:
            before = self.run(actions[0])
            data = self.probe(actions[1])
            return evaluate_rollover(data, before, self.run(actions[2]))
        data = self.probe(actions[0])
        if dimension == 1:
            return evaluate_forced_speak(data)
        if dimension == 2:
            return evaluate_dspark(data, self.probe(actions[1]), self.opts.dspark_min_ratio)
        if dimension == 3:
            logs = data.get("logs")
            if not isinstance(logs, str):
                return result(["missing Token2Wav logs"])
            return evaluate_t2w_rtf_logs(
                logs, sample_rate_hz=data.get("sample_rate_hz"), nt3=data.get("nt3"),
                causal_hift_dtype=data.get("causal_hift_dtype"), nonfinite_samples=data.get("nonfinite_samples"),
            )
        if dimension == 4:
            return evaluate_barge_in(data)
        if dimension == 5:
            samples = data.get("samples")
            if not isinstance(samples, list):
                return result(["missing vision samples"])
            out = evaluate_vision_pacing_samples(samples, watch_seconds=self.opts.watch_seconds,
                                                 cdsp_ssr=data.get("cdsp_ssr"))
            errors = out["errors"] + require_true(data, ("mic_mute_exercised", "camera_off_exercised"))
            if data.get("backend") != "HTP0" or data.get("encoder") != "16x-Q8_0":
                errors.append("shared HTP0 and 16x-Q8_0 were not observed")
            for key in ("stale_mic_units", "stale_camera_frames"):
                if not count(data.get(key)) or data[key] != 0:
                    errors.append(f"{key} must be measured at zero")
            return result(errors, **out["metrics"])
        return evaluate_quick_tasks(data)


def execute(opts, plan):
    if opts.dry_run:
        return [{"status": "planned"} for _ in plan]
    runner = Runner(opts)
    actions = device_actions(opts) if opts.device_cmd and opts.tier != "host" else {}
    reports = []
    for entry in plan:
        dimension = entry["dimension"]
        try:
            if entry["tier"] == "host":
                report = runner.host(dimension)
            elif entry.get("optional") and not entry["enabled"]:
                report = {"status": "skip", "reason": "enable with --device-smoke"}
            elif not opts.device_cmd:
                report = result(["device check requires --device-cmd"])
            else:
                report = runner.device(dimension, actions[dimension])
        except ProbeError as exc:
            report = result([str(exc)])
        except ValueError:
            report = result(["invalid device telemetry"])
        reports.append(report)
    return reports


def main(args=None):
    opts = parse_args(args)
    plan = build_plan(opts)
    entries = execute(opts, plan)
    for entry, outcome in zip(plan, entries):
        entry.update(outcome)
        print(f"[{entry['status']}] {entry['tier']} {entry['dimension']}. {entry['name']}")
        if opts.dry_run:
            for command in entry["commands"]:
                print(f"  {shlex.join(command)}")
            if entry.get("optional"):
                print("  Optional via --device-smoke")
            if "sequence" in entry:
                print(f"  {entry['cycles']} cycles, {entry['sample_seconds_per_call']} s per call")
                print(f"  {entry['sequence']}")
        for error in entry.get("errors", ()):
            print(f"  {error}")
    passed = all(entry["status"] != "fail" for entry in plan)
    if opts.json_out is not None:
        try:
            with opts.json_out.open("w", encoding="utf-8") as file:
                json.dump({"tier": opts.tier, "dry_run": opts.dry_run, "checks": plan},
                          file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
        except OSError:
            print("could not write JSON report", file=sys.stderr)
            return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
