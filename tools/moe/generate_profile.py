#!/usr/bin/env python3
"""Emit a deterministic v1 moe_profile from explicit target and verified settings.

Example: generate_profile.py --profile-id ID --device D --soc S \
  --ram-tier-gib 16 --backend hexagon --htp-sessions 1 --model-id M \
  --quant Q2_K --package-revision R --runtime-compat moe-v1 --mode text \
  --context-size 4096 --budget-mb 6144 --prefetch 4 > profile.json
"""

import argparse
import hashlib
import json
import re
import sys

INT64_MAX = (1 << 63) - 1
INT_RE = re.compile(r"^-?(0|[1-9][0-9]*)$")
STRING_KEYS = (
    "device", "soc", "backend", "model_id",
    "quant", "package_revision", "runtime_compat", "mode",
)
INT_KEYS = ("ram_tier_gib", "htp_sessions", "context_size", "budget_mb")
SUPPORTED_BACKENDS = ("hexagon",)
SUPPORTED_MODES = ("text", "vision")
SUPPORTED_SESSIONS = (1, 2)


def parse_int(text):
    if not INT_RE.match(text):
        raise argparse.ArgumentTypeError("expected a base-10 integer")
    value = int(text)
    if value < -(1 << 63) or value > INT64_MAX:
        raise argparse.ArgumentTypeError("integer out of signed 64-bit range")
    return value


def parse_bool(text):
    if text == "true":
        return True
    if text == "false":
        return False
    raise argparse.ArgumentTypeError("expected true or false")


SETTING_SPECS = (
    ("prefetch", parse_int, 0, 16),
    ("lookahead_horizon", parse_int, 1, 4),
    ("cache_slots", parse_int, 8, 256),
    ("io_threads", parse_int, 1, 32),
    ("draft_n_max", parse_int, 1, 15),
    ("spec_io_adaptive", parse_bool, None, None),
)


def option(name):
    return "--" + name.replace("_", "-")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate a deterministic v1 moe_profile; all target fields are explicit."
    )
    parser.add_argument("--profile-id", required=True)
    for name in STRING_KEYS:
        if name != "package_revision":
            parser.add_argument(option(name), required=True)
    identity = parser.add_mutually_exclusive_group(required=True)
    identity.add_argument("--package-revision", help="revision recorded by the verified installer")
    identity.add_argument("--checksums", action="append", metavar="FILE",
                          help="verified SHA256SUMS, repeat for a supplemental draft")
    for name in INT_KEYS:
        parser.add_argument(option(name), required=True, type=parse_int)
    for name, convert, _low, _high in SETTING_SPECS:
        parser.add_argument(option(name), type=convert)
    parser.add_argument(
        "--runtime-json",
        help="read-only top-level config used to report overridden fields",
    )
    parser.add_argument(
        "--merge-runtime", action="store_true",
        help="emit a copy of --runtime-json with its moe_profile block replaced",
    )
    parser.add_argument("--output", help="new output file, defaults to stdout")
    return parser


def package_revision(paths):
    """Mirror MoeProfile.revisionOf, including paths relative to the bundle root."""
    entries = {}
    for path in paths:
        with open(path, encoding="utf-8") as manifest:
            for line in manifest:
                if not line.strip():
                    continue
                sha, name = line.strip().split(None, 1)
                name = name.removeprefix("*").replace("\\", "/").removeprefix("./")
                if (not re.fullmatch(r"[0-9a-fA-F]{64}", sha) or "\x00" in name or
                        any(part in ("", ".", "..") for part in name.split("/"))):
                    raise ValueError(f"invalid manifest entry in {path}")
                if entries.setdefault(name, sha.lower()) != sha.lower():
                    raise ValueError(f"conflicting digests for {name}")
    if not entries:
        raise ValueError("empty checksum manifest")
    digest = hashlib.sha256()
    for name in sorted(entries, key=lambda item: item.encode("utf-16-be")):
        digest.update(f"{entries[name]}  {name}\n".encode())
    return digest.hexdigest()


def validate(args, parser):
    if args.checksums:
        try:
            args.package_revision = package_revision(args.checksums)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if not args.profile_id:
        parser.error("--profile-id must not be empty")
    match = {}
    for name in STRING_KEYS:
        value = getattr(args, name)
        if not value:
            parser.error("--{} must not be empty".format(name.replace("_", "-")))
        if name == "backend" and value not in SUPPORTED_BACKENDS:
            parser.error("--backend must be hexagon")
        if name == "mode" and value not in SUPPORTED_MODES:
            parser.error("--mode must be text or vision")
        match[name] = value
    for name in INT_KEYS:
        value = getattr(args, name)
        if value <= 0:
            parser.error("--{} must be a positive integer".format(name.replace("_", "-")))
        if name == "htp_sessions" and value not in SUPPORTED_SESSIONS:
            parser.error("--htp-sessions must be 1 or 2")
        match[name] = value

    settings = {}
    for name, _convert, low, high in SETTING_SPECS:
        value = getattr(args, name)
        if value is None:
            continue
        if low is not None and not low <= value <= high:
            parser.error("--{} must be in {}..{}".format(name.replace("_", "-"), low, high))
        settings[name] = value
    if not settings:
        parser.error("at least one setting must be provided")

    document = {
        "moe_profile": {
            "version": 1,
            "profile_id": args.profile_id,
            "match": match,
            "settings": settings,
        }
    }
    return document, settings


def read_runtime(path):
    with open(path, encoding="utf-8") as handle:
        top = json.load(handle)
    if not isinstance(top, dict):
        raise ValueError("--runtime-json top level must be an object")
    return top


def emit(document, output_path):
    payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output_path is None or output_path == "-":
        sys.stdout.write(payload)
        return
    with open(output_path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.merge_runtime and not args.runtime_json:
        parser.error("--merge-runtime requires --runtime-json")
    document, settings = validate(args, parser)
    try:
        runtime = read_runtime(args.runtime_json) if args.runtime_json is not None else {}
        overridden = [key for key in settings if key in runtime]
        print("top-level overrides profile field(s):", ", ".join(overridden) or "none", file=sys.stderr)
        if args.merge_runtime:
            document = {**runtime, **document}
        emit(document, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
