#!/usr/bin/env python3
"""Offline deterministic moe_profile v1 generator and verifier.

Generates canonical, sorted-key `moe_profile` v1 JSON matching both:
  - native C++ `llama_moe::parse_moe_profile*()` / `inspect_moe_expert_manifest()`
    (`src/llama-moe-profile.h`), and
  - Android `MoePackageVerify.computePackageRevision()` /
    `extractExpertShardPathsFromDisk()` (`MoePackageVerify.kt`).

Pure Python 3 standard library (zero external dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROFILE_VERSION = 1
MAX_PROFILE_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_TOKEN_BYTES = 256
MAX_JSON_DEPTH = 16
HASH_CHUNK_BYTES = 1024 * 1024

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SHA256SUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")

ROUTED_FAMILIES = frozenset(
    {
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
        "ffn_gate_up_exps",
    }
)

STRING_MATCH_KEYS = (
    "device",
    "soc",
    "backend",
    "model_id",
    "quant",
    "package_revision",
    "runtime_compat",
    "mode",
)

INT_MATCH_BOUNDS: Dict[str, Tuple[int, int]] = {
    "ram_tier_gib": (1, 1024),
    "htp_sessions": (1, 2),
    "context_size": (1, 1048576),
    "budget_mb": (1, 1048576),
}

INT_SETTING_BOUNDS: Dict[str, Tuple[int, int]] = {
    "prefetch": (0, 16),
    "lookahead_horizon": (1, 4),
    "cache_slots": (8, 256),
    "io_threads": (1, 32),
    "draft_n_max": (1, 15),
}

DEFAULT_EXPERTS_CANDIDATES = ("experts-htp-tiled", "experts")


def is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def valid_profile_token(value: Any, max_len: int = MAX_TOKEN_BYTES) -> bool:
    if not isinstance(value, str):
        return False
    encoded = value.encode("utf-8")
    if not encoded or len(encoded) > max_len:
        return False
    for b in encoded:
        if b < 0x20 or b == 0x7F:
            return False
    return True


def valid_hex_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64_RE.match(value))


def valid_shard_path(raw: Any) -> bool:
    """Strictly matches llama_moe::valid_shard_path() and MoePackageVerify.validShardPath()."""
    if not isinstance(raw, str):
        return False
    if not raw or raw.startswith("/") or "\\" in raw or "\x00" in raw:
        return False
    parts = raw.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            return False
    return True


def normalize_manifest_path(raw: Any) -> Optional[str]:
    """Matches MoePackageVerify.normalizeManifestPath() (allows one leading './')."""
    if not isinstance(raw, str):
        return None
    trimmed = raw[2:] if raw.startswith("./") else raw
    return trimmed if valid_shard_path(trimmed) else None


def json_nesting_within_limit(text: str, max_depth: int = MAX_JSON_DEPTH) -> bool:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if ch == "\x00":
            return False
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                return False
        elif ch in ("}", "]"):
            depth -= 1
            if depth < 0:
                return False
    return not in_string and depth == 0


def compute_package_revision(entries: Iterable[Tuple[str, str]]) -> str:
    """Compute deterministic SHA-256 package revision over sorted (sha256, relpath) pairs.

    Matches `MoePackageVerify.computePackageRevision()` byte-for-byte.
    """
    dedup: Dict[str, str] = {}
    for sha_raw, path_raw in entries:
        if not isinstance(sha_raw, str):
            raise ValueError("package entry sha256 must be a string")
        sha = sha_raw.lower()
        if not valid_hex_sha256(sha):
            raise ValueError(f"invalid sha256 digest: {sha_raw!r}")
        rel = normalize_manifest_path(path_raw)
        if rel is None:
            raise ValueError(f"unsafe relative package path: {path_raw!r}")
        prev = dedup.get(rel)
        if prev is not None and prev != sha:
            raise ValueError(f"conflicting sha256 digests for '{rel}'")
        dedup[rel] = sha

    if not dedup:
        raise ValueError("package entry list is empty")

    canonical = "".join(f"{dedup[path]}  {path}\n" for path in sorted(dedup.keys()))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_contained_regular_file(bundle_root: Path, rel_path: str) -> Path:
    """Resolve rel_path inside bundle_root and verify containment, regularity, and size > 0."""
    if not valid_shard_path(rel_path):
        raise ValueError(f"unsafe relative package path: {rel_path!r}")
    root_real = os.path.realpath(str(bundle_root))
    if not os.path.isdir(root_real):
        raise ValueError(f"bundle directory does not exist: {bundle_root}")
    candidate_real = os.path.realpath(os.path.join(root_real, rel_path))
    try:
        common = os.path.commonpath([root_real, candidate_real])
    except ValueError as exc:
        raise ValueError(f"package file escapes bundle directory: {rel_path}") from exc
    if common != root_real or candidate_real == root_real:
        raise ValueError(f"package file escapes bundle directory: {rel_path}")
    if not os.path.isfile(candidate_real):
        raise ValueError(f"missing or non-regular package file: {rel_path}")
    if os.path.getsize(candidate_real) <= 0:
        raise ValueError(f"package file is empty: {rel_path}")
    if not os.access(candidate_real, os.R_OK):
        raise ValueError(f"package file is not readable: {rel_path}")
    return Path(candidate_real)


def read_bounded_utf8(path: Path, max_bytes: int) -> str:
    size = path.stat().st_size
    if size <= 0 or size > max_bytes:
        raise ValueError(f"file size out of bounds ({size} bytes, max {max_bytes}): {path}")
    with path.open("rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes or not data:
        raise ValueError(f"file size out of bounds while reading: {path}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"file is not valid UTF-8: {path}") from exc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_experts_manifest(bundle_root: Path, experts_dir: str) -> Tuple[List[str], int]:
    """Validate experts/manifest.json and return (sorted relative paths, max_layer)."""
    if not valid_shard_path(experts_dir):
        raise ValueError(f"unsafe experts directory path: {experts_dir!r}")
    manifest_rel = f"{experts_dir}/manifest.json"
    manifest_path = resolve_contained_regular_file(bundle_root, manifest_rel)
    text = read_bounded_utf8(manifest_path, MAX_MANIFEST_BYTES)
    if not json_nesting_within_limit(text, MAX_JSON_DEPTH):
        raise ValueError("invalid manifest JSON structure (nesting or NUL)")
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed manifest JSON: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("manifest root is not a JSON object")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest missing non-empty entries array")

    shards = set()
    max_layer = -1
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("manifest entry is not a JSON object")
        family = item.get("tensor_family")
        if not isinstance(family, str):
            raise ValueError("manifest entry missing string tensor_family")
        if family not in ROUTED_FAMILIES:
            continue
        repacked = item.get("repacked_file")
        if not isinstance(repacked, str) or not valid_shard_path(repacked):
            raise ValueError(f"unsafe repacked_file path: {repacked!r}")
        if "layer" in item:
            layer_val = item["layer"]
            if not is_strict_int(layer_val) or layer_val < 0 or layer_val > 4096:
                raise ValueError(f"invalid layer index in manifest entry: {layer_val!r}")
            if layer_val > max_layer:
                max_layer = layer_val
        shards.add(f"{experts_dir}/{repacked}")

    if not shards:
        raise ValueError("manifest contains no routed expert entries")

    rel_paths = [manifest_rel] + sorted(shards)
    for rel in rel_paths:
        resolve_contained_regular_file(bundle_root, rel)
    return rel_paths, max_layer


def detect_experts_dir(bundle_root: Path) -> str:
    root_real = os.path.realpath(str(bundle_root))
    for candidate in DEFAULT_EXPERTS_CANDIDATES:
        manifest_abs = os.path.join(root_real, candidate, "manifest.json")
        if os.path.isfile(manifest_abs):
            return candidate
    raise ValueError(
        f"could not locate experts manifest under {bundle_root} "
        f"(checked {', '.join(DEFAULT_EXPERTS_CANDIDATES)}; pass --experts-dir)"
    )


def discover_model_files(bundle_root: Path) -> List[str]:
    root_real = Path(os.path.realpath(str(bundle_root)))
    found: List[str] = []
    models_sub = root_real / "models"
    if models_sub.is_dir() and not models_sub.is_symlink():
        for child in sorted(models_sub.iterdir()):
            if child.suffix == ".gguf":
                found.append(f"models/{child.name}")
    for child in sorted(root_real.iterdir()):
        if child.suffix == ".gguf":
            found.append(child.name)
    if not found:
        raise ValueError(
            f"no .gguf model files found under {bundle_root} (pass --model-file)"
        )
    return found


def inspect_bundle(
    bundle_root: Path,
    experts_dir: Optional[str] = None,
    model_files: Optional[Sequence[str]] = None,
) -> Tuple[str, List[Tuple[str, str]], int]:
    """Inspect an unpacked MoE bundle directory and compute its package_revision SHA-256.

    Returns (package_revision, sorted_entries[(sha256, relpath)], max_layer).
    """
    exp_dir = experts_dir if experts_dir is not None else detect_experts_dir(bundle_root)
    expert_rel_paths, max_layer = inspect_experts_manifest(bundle_root, exp_dir)
    gguf_rel_paths = list(model_files) if model_files else discover_model_files(bundle_root)

    all_rel_paths = sorted(set(expert_rel_paths) | set(gguf_rel_paths))
    hashed_entries: List[Tuple[str, str]] = []
    for rel in all_rel_paths:
        resolved = resolve_contained_regular_file(bundle_root, rel)
        hashed_entries.append((sha256_file(resolved), rel))

    revision = compute_package_revision(hashed_entries)
    return revision, hashed_entries, max_layer


def parse_sha256sums_text(text: str) -> List[Tuple[str, str]]:
    entries: List[Tuple[str, str]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = SHA256SUM_LINE_RE.match(raw_line.rstrip("\r\n"))
        if not m:
            raise ValueError(f"malformed SHA256SUMS line {lineno}: {raw_line!r}")
        entries.append((m.group(1), m.group(2)))
    if not entries:
        raise ValueError("SHA256SUMS input contains no entries")
    return entries


def validate_target_dict(target: Any) -> None:
    if not isinstance(target, dict):
        raise ValueError("invalid match: must be an object")
    expected_keys = set(STRING_MATCH_KEYS) | set(INT_MATCH_BOUNDS.keys())
    actual_keys = set(target.keys())
    missing = sorted(expected_keys - actual_keys)
    if missing:
        raise ValueError(f"invalid match: missing key(s): {', '.join(missing)}")
    extra = sorted(actual_keys - expected_keys)
    if extra:
        raise ValueError(f"invalid match: extra target field(s): {', '.join(extra)}")

    for key in STRING_MATCH_KEYS:
        if not valid_profile_token(target[key]):
            raise ValueError(f"invalid match: {key}")
    if target["backend"] != "hexagon":
        raise ValueError("invalid match: backend must be 'hexagon'")
    if target["mode"] not in ("text", "vision"):
        raise ValueError("invalid match: mode must be 'text' or 'vision'")
    if not valid_hex_sha256(target["package_revision"]):
        raise ValueError("invalid match: package_revision must be 64 lowercase hex chars")

    for key, (lo, hi) in INT_MATCH_BOUNDS.items():
        val = target[key]
        if not is_strict_int(val) or val < lo or val > hi:
            raise ValueError(f"invalid match: {key} must be an integer in [{lo}, {hi}]")


def validate_settings_dict(settings: Any) -> None:
    if not isinstance(settings, dict) or not settings:
        raise ValueError("invalid moe_profile settings: must be a non-empty object")
    allowed = set(INT_SETTING_BOUNDS.keys()) | {"spec_io_adaptive"}
    unknown = sorted(set(settings.keys()) - allowed)
    if unknown:
        raise ValueError(f"invalid moe_profile settings: unknown key(s): {', '.join(unknown)}")
    for key, (lo, hi) in INT_SETTING_BOUNDS.items():
        if key in settings:
            val = settings[key]
            if not is_strict_int(val) or val < lo or val > hi:
                raise ValueError(
                    f"invalid moe_profile settings: {key} must be an integer in [{lo}, {hi}]"
                )
    if "spec_io_adaptive" in settings and not isinstance(settings["spec_io_adaptive"], bool):
        raise ValueError("invalid moe_profile settings: spec_io_adaptive must be a boolean")


def validate_profile_document(document: Any) -> None:
    if not isinstance(document, dict) or "moe_profile" not in document:
        raise ValueError("invalid moe_profile document: missing 'moe_profile' root key")
    prof = document["moe_profile"]
    required_keys = {"version", "profile_id", "match", "settings"}
    if not isinstance(prof, dict) or set(prof.keys()) != required_keys:
        raise ValueError("invalid moe_profile fields")
    if not is_strict_int(prof["version"]) or prof["version"] != PROFILE_VERSION:
        raise ValueError(f"unsupported moe_profile version: {prof['version']!r}")
    if not valid_profile_token(prof["profile_id"]):
        raise ValueError("invalid profile_id")
    validate_target_dict(prof["match"])
    validate_settings_dict(prof["settings"])


def build_profile_document(
    profile_id: str,
    match: Dict[str, Any],
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        "moe_profile": {
            "version": PROFILE_VERSION,
            "profile_id": profile_id,
            "match": dict(match),
            "settings": dict(settings),
        }
    }
    validate_profile_document(doc)
    return doc


def serialize_profile_document(document: Dict[str, Any]) -> str:
    validate_profile_document(document)
    text = json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    if len(text.encode("utf-8")) > MAX_PROFILE_BYTES:
        raise ValueError(f"serialized moe_profile exceeds {MAX_PROFILE_BYTES} bytes")
    if not json_nesting_within_limit(text, MAX_JSON_DEPTH):
        raise ValueError("serialized moe_profile exceeds JSON nesting limit")
    return text


def parse_bool_arg(raw: str) -> bool:
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise argparse.ArgumentTypeError("expected 'true' or 'false'")


def verify_profile_file(
    profile_path: Path,
    bundle_dir: Optional[Path] = None,
    experts_dir: Optional[str] = None,
    model_files: Optional[Sequence[str]] = None,
    sha256sums_path: Optional[Path] = None,
) -> Dict[str, Any]:
    text = read_bounded_utf8(profile_path, MAX_PROFILE_BYTES)
    if not json_nesting_within_limit(text, MAX_JSON_DEPTH):
        raise ValueError("invalid moe_profile JSON structure")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed moe_profile JSON: {exc}") from exc
    validate_profile_document(doc)

    if bundle_dir is not None:
        actual_rev, _, _ = inspect_bundle(bundle_dir, experts_dir=experts_dir, model_files=model_files)
        expected_rev = doc["moe_profile"]["match"]["package_revision"]
        if actual_rev != expected_rev:
            raise ValueError(
                f"package_revision mismatch: profile={expected_rev} bundle={actual_rev}"
            )
    elif sha256sums_path is not None:
        sums_text = read_bounded_utf8(sha256sums_path, MAX_MANIFEST_BYTES)
        actual_rev = compute_package_revision(parse_sha256sums_text(sums_text))
        expected_rev = doc["moe_profile"]["match"]["package_revision"]
        if actual_rev != expected_rev:
            raise ValueError(
                f"package_revision mismatch: profile={expected_rev} sha256sums={actual_rev}"
            )
    return doc


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate or verify a deterministic moe_profile v1 JSON document."
    )
    p.add_argument("--verify", type=Path, help="Verify an existing moe_profile v1 JSON file.")

    # Package revision sources (mutually exclusive)
    rev_grp = p.add_mutually_exclusive_group()
    rev_grp.add_argument(
        "--bundle-dir",
        type=Path,
        help="Inspect an unpacked MoE bundle directory and compute package_revision SHA-256.",
    )
    rev_grp.add_argument(
        "--sha256sums",
        type=Path,
        help="Compute package_revision SHA-256 from a SHA256SUMS file.",
    )
    rev_grp.add_argument(
        "--package-revision",
        type=str,
        help="Explicit 64-char lowercase hex SHA-256 package_revision.",
    )

    p.add_argument(
        "--experts-dir",
        type=str,
        default=None,
        help="Relative experts directory under --bundle-dir (default: auto-detect experts-htp-tiled or experts).",
    )
    p.add_argument(
        "--model-file",
        action="append",
        dest="model_files",
        default=None,
        help="Relative GGUF path under --bundle-dir (repeatable; default: auto-discover *.gguf).",
    )

    # Target identity fields
    p.add_argument("--profile-id", type=str)
    p.add_argument("--device", type=str)
    p.add_argument("--soc", type=str)
    p.add_argument("--backend", type=str, default="hexagon")
    p.add_argument("--model-id", type=str)
    p.add_argument("--quant", type=str)
    p.add_argument("--runtime-compat", type=str, default="v1")
    p.add_argument("--mode", type=str, default="text", choices=("text", "vision"))
    p.add_argument("--ram-tier-gib", type=int)
    p.add_argument("--htp-sessions", type=int)
    p.add_argument("--context-size", type=int)
    p.add_argument("--budget-mb", type=int)

    # Optional tuning settings (explicit 0 / false preserved)
    p.add_argument("--prefetch", type=int, default=None)
    p.add_argument("--lookahead-horizon", type=int, default=None)
    p.add_argument("--cache-slots", type=int, default=None)
    p.add_argument("--io-threads", type=int, default=None)
    p.add_argument("--draft-n-max", type=int, default=None)
    p.add_argument("--spec-io-adaptive", type=parse_bool_arg, default=None)

    # Output modes
    out_grp = p.add_mutually_exclusive_group()
    out_grp.add_argument("--output", "-o", type=Path, help="Write canonical JSON to file.")
    out_grp.add_argument(
        "--merge-runtime-json",
        type=Path,
        help="Insert/update the 'moe_profile' block inside an existing runtime.json.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.verify is not None:
            doc = verify_profile_file(
                args.verify,
                bundle_dir=args.bundle_dir,
                experts_dir=args.experts_dir,
                model_files=args.model_files,
                sha256sums_path=args.sha256sums,
            )
            pid = doc["moe_profile"]["profile_id"]
            rev = doc["moe_profile"]["match"]["package_revision"]
            print(f"OK: moe_profile v1 '{pid}' valid (package_revision={rev})")
            return 0

        if args.bundle_dir is not None:
            revision, _, _ = inspect_bundle(
                args.bundle_dir,
                experts_dir=args.experts_dir,
                model_files=args.model_files,
            )
        elif args.sha256sums is not None:
            sums_text = read_bounded_utf8(args.sha256sums, MAX_MANIFEST_BYTES)
            revision = compute_package_revision(parse_sha256sums_text(sums_text))
        elif args.package_revision is not None:
            revision = args.package_revision
        else:
            raise ValueError(
                "one of --bundle-dir, --sha256sums, or --package-revision is required"
            )

        required_args = (
            ("profile_id", "--profile-id"),
            ("device", "--device"),
            ("soc", "--soc"),
            ("model_id", "--model-id"),
            ("quant", "--quant"),
            ("ram_tier_gib", "--ram-tier-gib"),
            ("htp_sessions", "--htp-sessions"),
            ("context_size", "--context-size"),
            ("budget_mb", "--budget-mb"),
        )
        missing = [flag for attr, flag in required_args if getattr(args, attr) is None]
        if missing:
            raise ValueError(f"missing required option(s): {', '.join(missing)}")

        match: Dict[str, Any] = {
            "device": args.device,
            "soc": args.soc,
            "backend": args.backend,
            "model_id": args.model_id,
            "quant": args.quant,
            "package_revision": revision,
            "runtime_compat": args.runtime_compat,
            "mode": args.mode,
            "ram_tier_gib": args.ram_tier_gib,
            "htp_sessions": args.htp_sessions,
            "context_size": args.context_size,
            "budget_mb": args.budget_mb,
        }

        settings: Dict[str, Any] = {}
        if args.prefetch is not None:
            settings["prefetch"] = args.prefetch
        if args.lookahead_horizon is not None:
            settings["lookahead_horizon"] = args.lookahead_horizon
        if args.cache_slots is not None:
            settings["cache_slots"] = args.cache_slots
        if args.io_threads is not None:
            settings["io_threads"] = args.io_threads
        if args.draft_n_max is not None:
            settings["draft_n_max"] = args.draft_n_max
        if args.spec_io_adaptive is not None:
            settings["spec_io_adaptive"] = args.spec_io_adaptive

        doc = build_profile_document(args.profile_id, match, settings)

        if args.merge_runtime_json is not None:
            target_path = args.merge_runtime_json
            if target_path.exists():
                existing_text = read_bounded_utf8(target_path, MAX_PROFILE_BYTES)
                if not json_nesting_within_limit(existing_text, MAX_JSON_DEPTH):
                    raise ValueError(f"invalid existing runtime.json structure: {target_path}")
                merged = json.loads(existing_text)
                if not isinstance(merged, dict):
                    raise ValueError(f"existing runtime.json root is not an object: {target_path}")
            else:
                merged = {}
            merged["moe_profile"] = doc["moe_profile"]
            out_text = serialize_profile_document(merged)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(out_text, encoding="utf-8")
        else:
            out_text = serialize_profile_document(doc)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(out_text, encoding="utf-8")
            else:
                sys.stdout.write(out_text)
        return 0
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
