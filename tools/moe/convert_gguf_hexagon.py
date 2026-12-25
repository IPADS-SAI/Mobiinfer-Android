#!/usr/bin/env python3
"""One-command converter from a quantized MoE GGUF to a Hexagon HTP LES bundle.

Pipeline:
  1. Inspect source GGUF (check architecture, split status, MTP layers, quant types).
  2. Extract routed MoE experts to layer-major raw shards (`experts.py extract`).
  3. Verify extracted raw bytes against the source GGUF (`experts.py verify`).
  4. Strip extracted routed experts from the base GGUF (`strip_experts.py`),
     optionally embedding a standalone PLE/n-gram table (`--extra-ple-gguf`).
  5. Pack raw experts into Hexagon HTP tiled or Q3_K_COMPACT layout with
     per-expert IEEE CRC32 checksums (`pack_hexagon.py [--compact-q3k]`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Sequence

TOOLS_MOE_DIR = Path(__file__).resolve().parent
LLAMA_ROOT = TOOLS_MOE_DIR.parents[1]
sys.path.insert(0, str(TOOLS_MOE_DIR))
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import experts as experts_tool  # noqa: E402
import pack_hexagon as pack_tool  # noqa: E402
import strip_experts as strip_tool  # noqa: E402
from gguf import GGUFReader  # noqa: E402


def _scalar(reader: GGUFReader, key: str, default=None):
    field = reader.get_field(key)
    return field.contents() if field is not None else default


def _inspect_model(model_path: Path, extra_ple_gguf: Path | None) -> dict:
    reader = GGUFReader(str(model_path), "r")
    arch = str(_scalar(reader, "general.architecture", "unknown"))
    split_count = int(_scalar(reader, "split.count", 1))
    split_no = int(_scalar(reader, "split.no", 0))
    block_count = int(_scalar(reader, f"{arch}.block_count", 0))
    nextn = int(_scalar(reader, f"{arch}.nextn_predict_layers", 0))
    expert_count = int(_scalar(reader, f"{arch}.expert_count", 0))

    routed_layers: set[int] = set()
    unsupported_types: set[str] = set()
    routed_types: dict[str, int] = {}
    has_ple = False
    for t in reader.tensors:
        if t.name == "per_layer_token_embd.weight":
            has_ple = True
        parsed = experts_tool.tensor_info(t.name)
        if parsed is None:
            continue
        layer, _ = parsed
        routed_layers.add(layer)
        qtype = t.tensor_type.name
        routed_types[qtype] = routed_types.get(qtype, 0) + 1
        if qtype not in pack_tool.QUANT_TYPES:
            unsupported_types.add(qtype)

    if split_count > 2:
        raise SystemExit(
            f"error: '{model_path.name}' is a {split_count}-shard split GGUF (split.count={split_count}).\n"
            "  --extra-ple-gguf only supports 2-shard models where shard 1 holds all model weights "
            "and shard 2 is a standalone PLE/n-gram table.\n"
            "  Merge multi-shard GGUFs first with:\n"
            "    llama-gguf-split --merge <first-shard.gguf> <merged.gguf>"
        )
    if split_count == 2:
        if extra_ple_gguf is None:
            raise SystemExit(
                f"error: '{model_path.name}' is a split GGUF (split.count=2).\n"
                "  - For Qwen4 / GSQ-RCO models where shard 2 is a standalone PLE/n-gram table:\n"
                "      pass --extra-ple-gguf /path/to/ngram.gguf\n"
                "  - For general multi-shard GGUFs:\n"
                "      merge shards first with: llama-gguf-split --merge <first-shard.gguf> <merged.gguf>"
            )
        if split_no != 0:
            raise SystemExit(
                f"error: '{model_path.name}' has split.no={split_no} (expected primary shard split.no=0 "
                "when using --extra-ple-gguf)"
            )

    if expert_count <= 0 or not routed_layers:
        raise SystemExit(f"error: '{model_path}' does not contain routed MoE expert tensors")

    if unsupported_types:
        supported = ", ".join(sorted(pack_tool.QUANT_TYPES))
        raise SystemExit(
            f"error: routed expert tensors use unsupported Hexagon pack quant type(s): "
            f"{', '.join(sorted(unsupported_types))}\n"
            f"  Supported routed expert types: {supported}"
        )

    # For models with MTP layers (e.g., Qwen4 block_count=41, nextn_predict_layers=1),
    # only trunk layers [0 .. block_count - nextn - 1] are loaded via LES; MTP layers
    # remain resident in the base GGUF.
    default_layers: str | None = None
    if nextn > 0 and block_count > nextn:
        trunk_end = block_count - nextn - 1
        trunk_routed = sorted(l for l in routed_layers if l <= trunk_end)
        if trunk_routed:
            default_layers = f"{trunk_routed[0]}-{trunk_routed[-1]}"

    return {
        "arch": arch,
        "split_count": split_count,
        "block_count": block_count,
        "nextn": nextn,
        "expert_count": expert_count,
        "routed_types": routed_types,
        "default_layers": default_layers,
        "has_ple": has_ple,
    }


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="input quantized MoE GGUF file")
    ap.add_argument("--out-dir", required=True, type=Path, help="output bundle directory (created if missing)")
    ap.add_argument("--lib-dir", required=True, type=Path,
                    help="directory containing libggml-base.so and libggml-hexagon.so "
                         "(built via tools/moe/build_host_pack.sh)")
    ap.add_argument("--compact-q3k", action="store_true",
                    help="pack Q3_K routed experts in zero-inflation hexagon-tiled-q3k-compact-v1 layout "
                         "(recommended; non-Q3_K tensors in mixed models keep standard tiled layout)")
    ap.add_argument("--layers", default=None,
                    help="explicit routed layer range (e.g. '0-39'); default auto-excludes MTP layers")
    ap.add_argument("--extra-ple-gguf", default=None, type=Path,
                    help="optional standalone PLE/n-gram GGUF containing per_layer_token_embd.weight "
                         "(merges into the stripped single-file LES base GGUF)")
    ap.add_argument("--out-gguf-name", default=None,
                    help="output filename under <out-dir>/models/ (default: <input-stem>-les.gguf)")
    ap.add_argument("--expert-order", default=None, type=Path,
                    help="optional dpsk-pack-order-v1 JSON passed to pack_hexagon.py")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                    help="parallel layer-packing workers (default: min(8, cpu_count))")
    ap.add_argument("--keep-raw", action="store_true",
                    help="keep intermediate experts-raw/ directory after packing")
    ap.add_argument("--skip-verify", action="store_true",
                    help="skip byte-for-byte verification of extracted raw experts")
    ap.add_argument("--basename-source", action="store_true",
                    help="pass --basename-source to pack_hexagon.py so manifest.json stores basenames only")
    args = ap.parse_args(argv)

    model_path = args.model.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    lib_dir = args.lib_dir.expanduser().resolve()
    extra_ple = args.extra_ple_gguf.expanduser().resolve() if args.extra_ple_gguf else None

    if not model_path.is_file():
        raise SystemExit(f"error: model not found: {model_path}")
    if not (lib_dir / "libggml-hexagon.so").is_file() or not (lib_dir / "libggml-base.so").is_file():
        raise SystemExit(
            f"error: '{lib_dir}' must contain libggml-base.so and libggml-hexagon.so.\n"
            "  Build them first with: tools/moe/build_host_pack.sh <repo-root> <build-dir>"
        )

    info = _inspect_model(model_path, extra_ple)
    layers_spec = args.layers if args.layers is not None else info["default_layers"]
    single_shard = info["split_count"] > 1

    raw_dir = out_dir / "experts-raw"
    packed_dir_name = "experts-htp-compact" if args.compact_q3k else "experts-htp-tiled"
    packed_dir = out_dir / packed_dir_name
    models_dir = out_dir / "models"
    if args.out_gguf_name:
        les_name = args.out_gguf_name
        if (not les_name or les_name in (".", "..") or "/" in les_name or "\\" in les_name or
                Path(les_name).name != les_name):
            raise SystemExit(
                f"error: --out-gguf-name must be a plain filename without path separators: {les_name!r}"
            )
    else:
        stem = model_path.stem
        for suffix in ("-00001-of-00002", "-00001-of-00003", "-00001-of-00004"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        les_name = f"{stem}-les.gguf"
    les_gguf = models_dir / les_name

    if packed_dir.exists() and any(packed_dir.iterdir()):
        raise SystemExit(f"error: output experts directory is not empty: {packed_dir}")

    print(
        f"[convert] arch={info['arch']} experts={info['expert_count']} "
        f"layers={layers_spec or 'all'} routed_types={info['routed_types']} "
        f"compact_q3k={args.compact_q3k}",
        flush=True,
    )

    # Step 1: Extract raw experts
    extract_argv = ["extract", "--model", str(model_path), "--out-dir", str(raw_dir), "--force"]
    if layers_spec:
        extract_argv += ["--layers", layers_spec]
    if single_shard:
        extract_argv.append("--single-shard")
    print("[1/4] Extracting raw experts ...", flush=True)
    experts_tool.main(extract_argv)

    # Step 2: Verify raw experts
    if not args.skip_verify:
        verify_argv = ["verify", "--model", str(model_path), "--experts", str(raw_dir)]
        if layers_spec:
            verify_argv += ["--layers", layers_spec]
        if single_shard:
            verify_argv.append("--single-shard")
        print("[2/4] Verifying raw experts byte-for-byte ...", flush=True)
        experts_tool.main(verify_argv)
    else:
        print("[2/4] Skipping raw expert verification (--skip-verify)", flush=True)

    # Step 3: Strip routed experts from base GGUF (and optionally embed PLE)
    strip_argv = ["--model", str(model_path), "--experts", str(raw_dir), "--out", str(les_gguf)]
    if extra_ple is not None:
        strip_argv += ["--extra-ple-gguf", str(extra_ple)]
    elif single_shard:
        strip_argv.append("--strip-split-meta")
    print("[3/4] Writing stripped LES base GGUF ...", flush=True)
    strip_tool.main(strip_argv)

    # Step 4: Pack experts for Hexagon HTP
    pack_argv = [
        "--experts", str(raw_dir),
        "--out-dir", str(packed_dir),
        "--lib-dir", str(lib_dir),
        "--workers", str(args.workers),
    ]
    if args.compact_q3k:
        pack_argv.append("--compact-q3k")
    if args.expert_order is not None:
        pack_argv += ["--expert-order", str(args.expert_order)]
    if args.basename_source:
        pack_argv.append("--basename-source")
    print("[4/4] Packing experts for Hexagon HTP ...", flush=True)
    pack_tool.main(pack_argv)

    raw_bytes = _dir_bytes(raw_dir)
    packed_bytes = _dir_bytes(packed_dir)
    les_bytes = les_gguf.stat().st_size

    if not args.keep_raw:
        shutil.rmtree(raw_dir)

    manifest = json.loads((packed_dir / "manifest.json").read_text(encoding="utf-8"))
    layout = manifest.get("backend_layout", "unknown")
    n_shards = len(manifest.get("hexagon_conversion", {}).get("expert_checksums", {}))
    ratio = packed_bytes / raw_bytes if raw_bytes else 1.0
    print(
        "\n=== Hexagon LES Conversion Complete ===\n"
        f"  Layout        : {layout} ({n_shards} layer shard(s) with IEEE CRC32)\n"
        f"  Base GGUF     : {les_gguf} ({les_bytes / 2**30:.3f} GiB)\n"
        f"  Experts dir   : {packed_dir} ({packed_bytes / 2**30:.3f} GiB, inflation={ratio:.4f}x vs raw)\n"
        f"  Total bundle  : {(les_bytes + packed_bytes) / 2**30:.3f} GiB\n"
        "\nRun on Android (example):\n"
        f"  LLAMA_MOE_HTP_PACKED_DIR={packed_dir_name} LLAMA_MOE_DECODE_WINDOW=64 \\\n"
        f"  LLAMA_MOE_SHARED_PF_DEC_POOL=1 LLAMA_MOE_O_DIRECT=1 \\\n"
        f"  ./llama-cli -m models/{les_name} --moe-experts {packed_dir_name} "
        f"--moe-slot-bank {info['expert_count']} -ngl 99 -t 4 -c 8192 -b 512 -ub 512",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
