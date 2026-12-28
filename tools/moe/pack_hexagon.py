#!/usr/bin/env python3
"""Convert extracted raw expert files to the Hexagon backend's tiled or compact layout."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes as C
import hashlib
import json
import os
import zlib
from contextlib import ExitStack
from pathlib import Path
from typing import Sequence

from experts import atomic_file, load_expert_order
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

# Expert quantizations supported by Hexagon HTP tiled / compact packing.
# Under --compact-q3k, Q3_K uses the zero-inflation compact slab layout while
# other quantizations in mixed-precision models (e.g., Q2_0/Q2_K/Q4_K/Q5_K)
# transparently use their standard Hexagon tiled layout.
QUANT_TYPES = {
    "Q4_0": 2,
    "Q4_1": 3,
    "Q8_0": 8,
    "Q2_K": 10,
    "Q3_K": 11,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "IQ4_NL": 20,
    "Q1_0": 41,
    "Q2_0": 42,
    "IQ2_NL": 43,
    "IQ3_NL": 44,
    "IQ2_NL_G16": 45,
    "IQ3_NL_G16": 46,
    "IQ5_NL_G16": 47,
}

# Tiled weight inner-dimension alignment for formats whose Hexagon 32xK tile has K > 32.
TILE_K_ALIGN = {
    "IQ2_NL": 64,
    "IQ3_NL": 64,
    "IQ2_NL_G16": 64,
    "IQ3_NL_G16": 64,
    "IQ5_NL_G16": 64,
}


def _basename_source_path(value: str) -> str:
    """Strip directory prefixes from POSIX or Windows paths so local build paths stay out of manifests."""
    return value.replace("\\", "/").rsplit("/", 1)[-1]


def sanitize_manifest_source_paths(manifest: dict) -> dict:
    """Rewrite source.model_files and entries[*].source_shard to basenames in-place."""
    source_meta = manifest.get("source")
    if isinstance(source_meta, dict) and isinstance(source_meta.get("model_files"), list):
        source_meta["model_files"] = [
            _basename_source_path(str(p)) for p in source_meta["model_files"]
        ]
    for entry in manifest.get("entries", []):
        if isinstance(entry, dict) and entry.get("source_shard"):
            entry["source_shard"] = _basename_source_path(str(entry["source_shard"]))
    return manifest


def relative_file(directory: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"invalid expert file name: {name!r}")
    result = (directory / path).resolve()
    if not result.is_relative_to(directory):
        raise ValueError(f"expert file escapes directory: {name!r}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", required=True, type=Path, help="raw experts.py extract output")
    parser.add_argument("--out-dir", required=True, type=Path, help="new or empty tiled output directory")
    parser.add_argument("--lib-dir", required=True, type=Path, help="directory containing matching native Hexagon libraries")
    parser.add_argument("--compact-q3k", action="store_true",
                        help="pack Q3_K experts in zero-inflation hexagon-tiled-q3k-compact-v1 layout "
                             "(mixed non-Q3_K layers transparently keep standard tiled layout)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="number of parallel layer-packing workers (default: min(8, cpu_count))")
    parser.add_argument("--expert-order", type=Path,
                        help="optional dpsk-pack-order-v1 JSON; orders[layer] is position -> logical")
    parser.add_argument("--basename-source", action="store_true",
                        help="store only basenames in manifest source.model_files and entries[*].source_shard "
                             "(avoids leaking local host directory paths in published bundles)")
    args = parser.parse_args(argv)
    if args.workers <= 0:
        raise ValueError("--workers must be >= 1")
    source = args.experts.expanduser().resolve()
    destination = args.out_dir.expanduser().resolve()
    libraries = args.lib_dir.expanduser().resolve()
    if source == destination or (destination.exists() and any(destination.iterdir())):
        raise ValueError("output directory must be distinct and empty; existing files are not reused")

    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("layout") != "layer_major_expert" or manifest.get("backend_layout"):
        raise ValueError("input must be a raw layer_major_expert manifest, not already tiled")
    count = int(manifest["model"]["expert_count"])
    if count <= 0 or not manifest["entries"]:
        raise ValueError("manifest must contain experts")
    if manifest.get("expert_order"):
        raise ValueError("input raw manifest already contains expert_order; pack from an identity raw extract")
    groups: dict[str, list[dict]] = {}
    for entry in manifest["entries"]:
        name = entry["repacked_file"]
        relative_file(source, name)
        relative_file(destination, name)
        shape = entry["shape"]
        qtype = entry["quant_type"]
        if qtype not in QUANT_TYPES or len(shape) != 3 or shape[0] <= 0 or shape[1] <= 0 or shape[2] != count:
            raise ValueError(f"unsupported expert type/shape: {entry['tensor_name']}")
        block, block_bytes = GGML_QUANT_SIZES[GGMLQuantizationType(QUANT_TYPES[qtype])]
        min_k_align = 256 if (args.compact_q3k and qtype == "Q3_K") else max(32, block, TILE_K_ALIGN.get(qtype, 32))
        if shape[0] % min_k_align != 0:
            raise ValueError(
                f"unsupported expert inner dimension {shape[0]} (must be multiple of {min_k_align}): "
                f"{entry['tensor_name']}"
            )
        expected = shape[0] // block * block_bytes * shape[1]
        if entry["bytes_per_expert"] != expected:
            raise ValueError(f"raw expert size disagrees with shape/type: {entry['tensor_name']}")
        groups.setdefault(name, []).append(entry)
    # The runtime derives tiled offsets from raw family order, not from rewritten offsets.
    for name, entries in groups.items():
        entries.sort(key=lambda e: e["repacked_offset"])
        offset = 0
        stride = sum(int(e["bytes_per_expert"]) for e in entries)
        for entry in entries:
            if (entry["repacked_offset"] != offset or entry["expert_stride"] != stride or
                    entry["bytes_per_expert"] <= 0):
                raise ValueError(f"non-contiguous expert families in {name}")
            offset += entry["bytes_per_expert"]
        if relative_file(source, name).stat().st_size != stride * count:
            raise ValueError(f"unexpected raw expert file size: {name}")

    layers = sorted({int(entries[0]["layer"]) for entries in groups.values()})
    for name, entries in groups.items():
        layer_ids = {int(entry["layer"]) for entry in entries}
        if len(layer_ids) != 1:
            raise ValueError(f"expert file {name} mixes layers: {sorted(layer_ids)}")
    order_by_layer = None
    if args.expert_order is not None:
        order_by_layer = load_expert_order(args.expert_order.expanduser().resolve(), layers, count)

    base = C.CDLL(str(libraries / "libggml-base.so"), mode=C.RTLD_GLOBAL)
    backend_path = libraries / "libggml-hexagon.so"
    backend = C.CDLL(str(backend_path), mode=C.RTLD_GLOBAL)
    backend.ggml_backend_hexagon_reg.restype = C.c_void_p
    base.ggml_backend_reg_get_proc_address.argtypes = [C.c_void_p, C.c_char_p]
    base.ggml_backend_reg_get_proc_address.restype = C.c_void_p
    proc_name = b"ggml_backend_pack_moe_expert_compact" if args.compact_q3k else b"ggml_backend_pack_moe_expert"
    address = base.ggml_backend_reg_get_proc_address(backend.ggml_backend_hexagon_reg(), proc_name)
    if not address:
        raise ValueError(f"Hexagon library does not export {proc_name.decode()}")
    pack = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_void_p, C.c_int, C.c_int64, C.c_int64)(address)

    destination.mkdir(parents=True, exist_ok=True)
    sorted_items = sorted(groups.items())

    def pack_shard(item: tuple[str, list[dict]]) -> tuple[str, int, int, int, str, list[int]]:
        name, entries = item
        sizes = [pack(None, None, QUANT_TYPES[e["quant_type"]], *e["shape"][:2]) for e in entries]
        if not all(sizes):
            raise ValueError(f"backend cannot pack {name}")
        packed_stride = sum(sizes)
        raw_total = sum(int(e["bytes_per_expert"]) for e in entries) * count
        digest = hashlib.sha256()
        crcs: list[int] = []
        with ExitStack() as stack:
            src = stack.enter_context(relative_file(source, name).open("rb"))
            out = stack.enter_context(atomic_file(relative_file(destination, name), "wb"))
            layer = int(entries[0]["layer"])
            order = order_by_layer[layer] if order_by_layer is not None else list(range(count))
            for logical in order:
                expert_crc = 0
                for entry, size in zip(entries, sizes):
                    src.seek(entry["repacked_offset"] + logical * entry["expert_stride"])
                    raw = src.read(entry["bytes_per_expert"])
                    if len(raw) != entry["bytes_per_expert"]:
                        raise ValueError(f"short read: {name}, expert {logical}")
                    data = C.create_string_buffer(raw, len(raw))
                    tiled = C.create_string_buffer(size)
                    written = pack(tiled, data, QUANT_TYPES[entry["quant_type"]], *entry["shape"][:2])
                    if written != size:
                        raise ValueError(f"backend size mismatch: {name}, expert {logical}")
                    view = memoryview(tiled).cast("B")
                    out.write(view)
                    digest.update(view)
                    expert_crc = zlib.crc32(view, expert_crc)
                crcs.append(expert_crc & 0xFFFFFFFF)
            if out.tell() != packed_stride * count:
                raise ValueError(f"unexpected tiled output size: {name}")
        return name, raw_total, packed_stride * count, packed_stride, digest.hexdigest(), crcs

    if args.workers == 1 or len(sorted_items) <= 1:
        shard_results = [pack_shard(item) for item in sorted_items]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(sorted_items))) as pool:
            shard_results = list(pool.map(pack_shard, sorted_items))

    checksums: dict[str, str] = {}
    expert_checksums: dict[str, dict[str, object]] = {}
    total_raw = 0
    total_packed = 0
    for name, raw_bytes, packed_bytes, packed_stride, fsha, crcs in shard_results:
        checksums[name] = fsha
        expert_checksums[name] = {"stride": packed_stride, "crc32": crcs}
        total_raw += raw_bytes
        total_packed += packed_bytes
        print(f"packed {name}: {packed_bytes} bytes (stride={packed_stride}), sha256={fsha}", flush=True)

    result = copy.deepcopy(manifest)
    if args.basename_source:
        sanitize_manifest_source_paths(result)
    result["backend_layout"] = "hexagon-tiled-q3k-compact-v1" if args.compact_q3k else "hexagon-tiled-v1"
    # Keep raw shape/type/stride metadata: the runtime computes backend strides separately.
    backend_digest = hashlib.sha256()
    with backend_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            backend_digest.update(chunk)
    result["hexagon_conversion"] = {
        "backend_sha256": backend_digest.hexdigest(),
        "files_sha256": checksums,
        "expert_checksums": expert_checksums,
    }
    if order_by_layer is not None:
        canonical = json.dumps({str(layer): order_by_layer[layer] for layer in layers},
                               sort_keys=True, separators=(",", ":")).encode()
        result["expert_order"] = {
            "format": "dpsk-pack-order-v1",
            "direction": "position_to_logical",
            "orders_sha256": hashlib.sha256(canonical).hexdigest(),
            "orders": {str(layer): order_by_layer[layer] for layer in layers},
        }
    with atomic_file(destination / "manifest.json", "w") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    ratio = total_packed / total_raw if total_raw else 1.0
    print(
        f"packed {len(shard_results)} layer(s) [{result['backend_layout']}]: "
        f"{total_raw / 2**30:.3f} GiB -> {total_packed / 2**30:.3f} GiB ({ratio:.4f}x)",
        flush=True,
    )
    print(destination / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
