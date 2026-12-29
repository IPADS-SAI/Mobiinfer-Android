#!/usr/bin/env python3
"""Bridge the duplex regression harness to a provisioned Android probe.

Set OMNI_DUPLEX_DEVICE_PROBE to the absolute device path of an executable.
The executable receives SCENARIO, its scenario options, --package-name, and
optionally --model-dir. It must run the stimuli and emit the evidence object
described in run_duplex_regression.py. Use --dry-run to validate the invocation
without requiring the executable or contacting a device.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys

from run_duplex_regression import port, positive_int


SCENARIOS = {
    "forced-speak": (),
    "dspark": ("verify_width", "temp"),
    "t2w": (),
    "barge-in": (),
    "vision": ("watch_seconds",),
    "quick-tasks": (),
    "soak-status": (),
    "soak-enter": (),
    "rollover": ("ctx_size",),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--verify-width", type=positive_int)
    parser.add_argument("--temp", type=float, choices=(0.0,))
    parser.add_argument("--watch-seconds", type=positive_int)
    parser.add_argument("--ctx-size", type=positive_int)
    parser.add_argument("--adb-bin", required=True)
    parser.add_argument("--package-name", required=True)
    parser.add_argument("--serial")
    parser.add_argument("--adb-port", type=port)
    parser.add_argument("--model-dir")
    parser.add_argument("--device-probe", help="overrides OMNI_DUPLEX_DEVICE_PROBE")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    allowed = SCENARIOS[args.scenario]
    for name in {name for names in SCENARIOS.values() for name in names}:
        flag = "--" + name.replace("_", "-")
        if name in allowed and getattr(args, name) is None:
            parser.error(f"{args.scenario} requires {flag}")
        if name not in allowed and getattr(args, name) is not None:
            parser.error(f"{flag} is only valid for its associated scenario")
    return args


def scenario_argv(args):
    parts = [args.scenario]
    for name in SCENARIOS[args.scenario]:
        value = getattr(args, name)
        parts.extend(("--" + name.replace("_", "-"), "0" if name == "temp" else str(value)))
    return parts


def build_command(args, device_probe):
    if not device_probe or not device_probe.startswith("/") or "\0" in device_probe:
        raise ValueError("configure an absolute device probe path")
    adb = [args.adb_bin]
    if args.adb_port is not None:
        adb.extend(("-P", str(args.adb_port)))
    if args.serial:
        adb.extend(("-s", args.serial))

    remote = [device_probe, *scenario_argv(args), "--package-name", args.package_name]
    if args.model_dir:
        remote.extend(("--model-dir", args.model_dir))
    # adb forwards a command string to the device shell. Quote each remote arg.
    return adb + ["shell", "-T", shlex.join(remote)]


def parse_evidence(stdout):
    def reject_constant(value):
        raise ValueError("probe response contains a non-JSON number")

    try:
        evidence = json.loads(stdout, parse_constant=reject_constant)
        # json.loads can also overflow a syntactically valid numeric literal.
        json.dumps(evidence, allow_nan=False)
    except (ValueError, RecursionError):
        raise ValueError("device probe must emit one valid JSON object") from None
    if not isinstance(evidence, dict):
        raise ValueError("device probe must emit one valid JSON object")
    return evidence


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "scenario_argv": scenario_argv(args)}))
        return 0

    device_probe = args.device_probe or os.environ.get("OMNI_DUPLEX_DEVICE_PROBE")
    try:
        command = build_command(args, device_probe)
        # Keep raw transport diagnostics out of the harness and its reports.
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True)
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        print("device probe command failed", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        evidence = parse_evidence(completed.stdout)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(evidence, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
