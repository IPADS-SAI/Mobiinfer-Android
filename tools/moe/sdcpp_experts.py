#!/usr/bin/env python3
"""SDCPP MoE source-catalog inspector and offline expert-pack exporter.

Reads GGUF files containing LLaDA2-style (experts.{gate,up,down}_proj.weight)
or LingBot-style (experts.w{1,2,3}) sparse routed layers, validates role
coverage, shapes, and supported quantizations, and extracts a
layer_major_expert bundle (layer_NNN.bin + manifest.json + optional CRC32 and
expert_order bijection) consumable by mobi_moe::expert_store.

Reuses atomic_file / validate_order from tools/moe/experts.py and gguf-py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LLAMA_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

from experts import atomic_file, scalar, validate_order  # type: ignore  # noqa: E402
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader  # type: ignore  # noqa: E402

LLADA_TENSOR_RE = re.compile(
    r"^(?P<prefix>(?:.*?)layers?\.(?P<layer>\d+)\.mlp)\.experts\.(?P<role>gate_proj|up_proj|down_proj|gate_up_proj)\.weight$"
)
LINGBOT_TENSOR_RE = re.compile(
    r"^(?P<prefix>(?:.*?)\.(?P<layer>\d+)\.ffn)\.experts\.(?P<role>w1|w2|w3)(?:\.weight)?$"
)

ROLE_TO_FAMILY = {
    "gate_proj": "ffn_gate_exps",
    "up_proj": "ffn_up_exps",
    "down_proj": "ffn_down_exps",
    "gate_up_proj": "ffn_gate_up_exps",
    "w1": "ffn_gate_exps",
    "w2": "ffn_down_exps",
    "w3": "ffn_up_exps",
}
FAMILY_ORDER = {
    "ffn_gate_exps": 0,
    "ffn_up_exps": 1,
    "ffn_down_exps": 2,
}

SUPPORTED_CPU_QUANTS = {
    "F32": GGMLQuantizationType.F32,
    "F16": GGMLQuantizationType.F16,
    "Q4_0": GGMLQuantizationType.Q4_0,
    "Q4_1": GGMLQuantizationType.Q4_1,
    "Q8_0": GGMLQuantizationType.Q8_0,
    "Q4_K": GGMLQuantizationType.Q4_K,
    "Q5_K": GGMLQuantizationType.Q5_K,
    "Q6_K": GGMLQuantizationType.Q6_K,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_layer_path(prefix: str, layer_path_prefix: str | None) -> str:
    if not layer_path_prefix:
        return prefix
    norm = layer_path_prefix.rstrip(".")
    if not norm:
        return prefix
    if prefix == norm or prefix.startswith(norm + "."):
        return prefix
    return f"{norm}.{prefix}"


def read_expert_used_count(reader: GGUFReader) -> int | None:
    arch = scalar(reader, "general.architecture", None)
    if arch:
        val = scalar(reader, f"{arch}.expert_used_count", None)
        if val is not None:
            return int(val)
    matches = [
        int(field.contents())
        for key, field in reader.fields.items()
        if key.endswith(".expert_used_count")
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def tensor_byte_view(tensor: Any) -> memoryview:
    arr = tensor.data
    if not arr.flags.c_contiguous:
        import numpy as np
        arr = np.ascontiguousarray(arr)
    return memoryview(arr).cast("B")


def inspect_gguf(
    gguf_path: Path,
    component: str = "conditioner",
    *,
    layer_path_prefix: str | None = None,
) -> dict[str, Any]:
    reader = GGUFReader(str(gguf_path), "r")
    by_layer: dict[int, dict[str, Any]] = defaultdict(dict)
    fused_layers: list[int] = []
    bias_tensors: list[str] = []
    layout_errors: list[str] = []
    duplicate_errors: list[str] = []
    expert_used_count = read_expert_used_count(reader)

    for tensor in reader.tensors:
        name = tensor.name
        if ".experts." in name and ("bias" in name or "scale" in name):
            bias_tensors.append(name)
            continue

        m = LLADA_TENSOR_RE.match(name) or LINGBOT_TENSOR_RE.match(name)
        if not m:
            continue
        layer_idx = int(m.group("layer"))
        role = m.group("role")
        family = ROLE_TO_FAMILY[role]
        qname = tensor.tensor_type.name
        shape = [int(d) for d in tensor.shape]
        if family == "ffn_gate_up_exps":
            fused_layers.append(layer_idx)
        layout_error: str | None = None
        if len(shape) == 2:
            layout_error = (
                f"2D-flattened expert tensor '{name}' (shape={shape}) is unsupported; "
                "restoring (E, F) requires explicit model config (expert_count and expert_ffn_size)"
            )
            layout_errors.append(layout_error)
        elif len(shape) != 3:
            layout_error = (
                f"unsupported tensor rank {len(shape)} for '{name}' (shape={shape}); expected 3D expert tensor"
            )
            layout_errors.append(layout_error)

        if family in by_layer[layer_idx]:
            existing_name = by_layer[layer_idx][family]["source_tensor_name"]
            duplicate_errors.append(
                f"duplicate role '{family}' for layer {layer_idx}: '{existing_name}' and '{name}'"
            )

        norm_path = normalize_layer_path(m.group("prefix"), layer_path_prefix)
        entry: dict[str, Any] = {
            "layer": layer_idx,
            "sdcpp_component": component,
            "sdcpp_layer_path": norm_path,
            "tensor_name": f"blk.{layer_idx}.{family}.weight",
            "source_tensor_name": name,
            "tensor_family": family,
            "quant_type": qname,
            "shape": shape,
            "supported": qname in SUPPORTED_CPU_QUANTS and len(shape) == 3,
            "n_bytes": int(tensor.n_bytes),
        }
        if layout_error is not None:
            entry["layout_error"] = layout_error
        by_layer[layer_idx][family] = entry

    report_layers = []
    seen_layer_paths: dict[str, int] = {}
    for layer_idx in sorted(by_layer):
        fams = by_layer[layer_idx]
        layer_path = next(iter(fams.values()))["sdcpp_layer_path"]
        if layer_path in seen_layer_paths:
            duplicate_errors.append(
                f"duplicate sdcpp_layer_path '{layer_path}' shared by layers {seen_layer_paths[layer_path]} and {layer_idx}"
            )
        else:
            seen_layer_paths[layer_path] = layer_idx
        complete_split = all(k in fams for k in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
        shape_valid = True
        if complete_split and all(len(fams[k]["shape"]) == 3 for k in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
            g_shape = fams["ffn_gate_exps"]["shape"]
            u_shape = fams["ffn_up_exps"]["shape"]
            d_shape = fams["ffn_down_exps"]["shape"]
            if (
                any(d <= 0 for d in (*g_shape, *u_shape, *d_shape))
                or u_shape != g_shape
                or d_shape[0] != g_shape[1]
                or d_shape[1] != g_shape[0]
                or d_shape[2] != g_shape[2]
            ):
                shape_valid = False
                layout_errors.append(
                    f"mismatched gate/up/down shapes for layer {layer_idx}: "
                    f"gate={g_shape}, up={u_shape}, down={d_shape}"
                )
        all_supported = (
            complete_split
            and shape_valid
            and all(fams[k]["supported"] for k in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
        )
        report_layers.append({
            "layer": layer_idx,
            "sdcpp_layer_path": layer_path,
            "complete_split": complete_split,
            "all_supported_v1": all_supported,
            "families": fams,
        })

    return {
        "source": str(gguf_path.resolve()),
        "component": component,
        "layer_path_prefix": layer_path_prefix,
        "expert_used_count": expert_used_count,
        "fused_layers": sorted(set(fused_layers)),
        "expert_bias_or_scale_tensors": sorted(bias_tensors),
        "layout_errors": layout_errors,
        "duplicate_errors": duplicate_errors,
        "layer_count": len(report_layers),
        "v1_ready": (
            bool(report_layers)
            and not fused_layers
            and not bias_tensors
            and not layout_errors
            and not duplicate_errors
            and all(l["all_supported_v1"] for l in report_layers)
        ),
        "layers": report_layers,
    }


def extract_gguf(
    gguf_path: Path,
    out_dir: Path,
    *,
    component: str = "conditioner",
    top_k: int | None = None,
    layer_path_prefix: str | None = None,
    pack_id: str | None = None,
    expert_order_path: Path | None = None,
    compute_crc32: bool = True,
) -> dict[str, Any]:
    gguf_path = gguf_path.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"output directory must be empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = inspect_gguf(gguf_path, component=component, layer_path_prefix=layer_path_prefix)
    if catalog["layout_errors"]:
        raise ValueError("; ".join(catalog["layout_errors"]))
    if catalog["duplicate_errors"]:
        raise ValueError("; ".join(catalog["duplicate_errors"]))
    if not catalog["v1_ready"]:
        raise ValueError(
            "source GGUF is not v1-ready for separate gate/up/down extraction: "
            f"layers={catalog['layer_count']} fused={catalog['fused_layers']} "
            f"bias_or_scale={catalog['expert_bias_or_scale_tensors']}"
        )

    reader = GGUFReader(str(gguf_path), "r")
    tensor_map = {t.name: t for t in reader.tensors}

    expert_counts = {
        layer["families"]["ffn_gate_exps"]["shape"][2]
        for layer in catalog["layers"]
    }
    if len(expert_counts) != 1:
        raise ValueError(f"inconsistent expert counts across layers: {sorted(expert_counts)}")
    n_expert = int(next(iter(expert_counts)))

    meta_top_k = catalog.get("expert_used_count")
    if top_k is not None:
        resolved_top_k = int(top_k)
    elif meta_top_k is not None and int(meta_top_k) > 0:
        resolved_top_k = int(meta_top_k)
    else:
        raise ValueError("missing expert_used_count in GGUF metadata; specify --top-k explicitly")

    if resolved_top_k <= 0 or resolved_top_k > n_expert:
        raise ValueError(f"invalid top_k={resolved_top_k} for expert_count={n_expert}")

    order_by_layer: dict[int, list[int]] = {}
    if expert_order_path is not None:
        raw_order = json.loads(expert_order_path.read_text(encoding="utf-8"))
        for layer in catalog["layers"]:
            li = layer["layer"]
            arr = raw_order["orders"][str(li)]
            order_by_layer[li] = validate_order(arr, n_expert, f"orders[{li}]")

    entries: list[dict[str, Any]] = []
    entry_checksums: dict[str, list[int]] = {}
    seen_layer_paths: set[str] = set()
    seen_down_tensors: set[str] = set()

    for layer in catalog["layers"]:
        li = layer["layer"]
        layer_path = layer["sdcpp_layer_path"]
        if layer_path in seen_layer_paths:
            raise ValueError(f"duplicate sdcpp_layer_path '{layer_path}' at layer {li}")
        seen_layer_paths.add(layer_path)

        down_src = layer["families"]["ffn_down_exps"]["source_tensor_name"]
        if down_src in seen_down_tensors:
            raise ValueError(f"duplicate down tensor name '{down_src}' at layer {li}")
        seen_down_tensors.add(down_src)

        ordered_fams = sorted(
            ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"),
            key=lambda f: FAMILY_ORDER[f],
        )
        pos_to_logical = order_by_layer.get(li, list(range(n_expert)))
        shard_name = f"layer_{li:03d}.bin"
        shard_path = out_dir / shard_name

        # Compute exact per-expert byte lengths, offsets, and contiguous byte views once per family.
        fam_meta = []
        running_off = 0
        for fam in ordered_fams:
            info = layer["families"][fam]
            t = tensor_map[info["source_tensor_name"]]
            block, block_bytes = GGML_QUANT_SIZES[t.tensor_type]
            ne0, ne1, ne2 = (int(d) for d in t.shape)
            if ne0 % block != 0 or ne2 != n_expert:
                raise ValueError(f"invalid quantized shape {t.shape} for {t.name}")
            bpe = (ne0 // block) * block_bytes * ne1
            raw_mv = tensor_byte_view(t)
            if len(raw_mv) != bpe * n_expert:
                raise ValueError(f"tensor byte size mismatch for {t.name}: {len(raw_mv)} != {bpe * n_expert}")
            fam_meta.append((fam, info, raw_mv, bpe, running_off))
            running_off += bpe
        expert_stride = running_off

        crc_by_src: dict[str, list[int]] = {
            info["source_tensor_name"]: [] for _, info, _, _, _ in fam_meta
        }

        with atomic_file(shard_path, "wb") as out_f:
            for pos in range(n_expert):
                logical = pos_to_logical[pos]
                for _, info, raw_mv, bpe, _ in fam_meta:
                    start = logical * bpe
                    chunk = raw_mv[start : start + bpe]
                    out_f.write(chunk)
                    if compute_crc32:
                        crc_by_src[info["source_tensor_name"]].append(zlib.crc32(chunk) & 0xFFFFFFFF)

        for fam, info, _, bpe, off in fam_meta:
            entries.append({
                "layer": li,
                "sdcpp_component": component,
                "sdcpp_layer_path": info["sdcpp_layer_path"],
                "tensor_name": info["tensor_name"],
                "source_tensor_name": info["source_tensor_name"],
                "tensor_family": fam,
                "quant_type": info["quant_type"],
                "shape": info["shape"],
                "repacked_file": shard_name,
                "repacked_offset": off,
                "exact_byte_length": bpe * n_expert,
                "bytes_per_expert": bpe,
                "expert_stride": expert_stride,
                "expert_count": n_expert,
            })
            if compute_crc32:
                entry_checksums[info["source_tensor_name"]] = crc_by_src[info["source_tensor_name"]]

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experts_kind": "sdcpp_moe_gguf",
        "layout": "layer_major_expert",
        "pack_id": pack_id or out_dir.name,
        "source_sha256": sha256_file(gguf_path),
        "model": {
            "arch": component,
            "expert_count": n_expert,
            "expert_used_count": resolved_top_k,
        },
        "entries": entries,
    }
    if expert_order_path is not None:
        manifest["expert_order"] = {
            "format": "dpsk-pack-order-v1",
            "orders": {str(li): order_by_layer[li] for li in sorted(order_by_layer)},
        }
    if compute_crc32:
        manifest["entry_checksums"] = entry_checksums

    manifest_path = out_dir / "manifest.json"
    with atomic_file(manifest_path, "w") as mf:
        json.dump(manifest, mf, indent=2, sort_keys=True)
        mf.write("\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect SDCPP GGUF sparse routed layers")
    p_ins.add_argument("gguf", type=Path)
    p_ins.add_argument("--component", default="conditioner")
    p_ins.add_argument("--layer-path-prefix", default=None, help="Canonical prefix to prepend to sdcpp_layer_path (e.g. text_encoders.llm.)")

    p_ext = sub.add_parser("extract", help="Extract layer_major_expert shards and manifest.json")
    p_ext.add_argument("gguf", type=Path)
    p_ext.add_argument("--out-dir", required=True, type=Path)
    p_ext.add_argument("--component", default="conditioner")
    p_ext.add_argument("--top-k", type=int, default=None, help="Override <arch>.expert_used_count from GGUF metadata")
    p_ext.add_argument("--layer-path-prefix", default=None, help="Canonical prefix to prepend to sdcpp_layer_path (e.g. text_encoders.llm.)")
    p_ext.add_argument("--pack-id", default=None)
    p_ext.add_argument("--expert-order", type=Path, default=None)
    p_ext.add_argument("--no-crc32", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        print(json.dumps(inspect_gguf(args.gguf, component=args.component, layer_path_prefix=args.layer_path_prefix), indent=2))
        return 0
    manifest = extract_gguf(
        args.gguf,
        args.out_dir,
        component=args.component,
        top_k=args.top_k,
        layer_path_prefix=args.layer_path_prefix,
        pack_id=args.pack_id,
        expert_order_path=args.expert_order,
        compute_crc32=not args.no_crc32,
    )
    print(f"OK: extracted {len(manifest['entries']) // 3} layers to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
