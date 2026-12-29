#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert MiniCPM-o TTS `projector_semantic` weights to GGUF.

`projector_semantic` projects LLM hidden states (e.g. 2048 for MiniCPM-o 5.5,
4096 for MiniCPM-o 4.5) into TTS hidden space (768):
    forward(x): linear2(relu(linear1(x))) [+ optional LayerNorm]

Exports:
    - linear1.weight, linear1.bias (F32)
    - linear2.weight, linear2.bias (F32)
    - norm.weight, norm.bias       (F32, optional if projector_semantic_norm exists)
Metadata:
    - general.architecture = "projector"
    - general.file_type    = 0 (ALL_F32)
    - projector.in_dim     (uint32)
    - projector.out_dim    (uint32)

Usage:
    python3 tools/omni/convert/convert_projector.py --model /path/to/hf_dir --output /path/to/projector.gguf
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if "NO_LOCAL_GGUF" not in os.environ:
    _gguf_py = REPO_ROOT / "gguf-py"
    if _gguf_py.is_dir():
        sys.path.insert(0, str(_gguf_py))

import gguf  # noqa: E402

_TARGET_MAP = {
    "tts.projector_semantic.linear1.weight": "linear1.weight",
    "tts.projector_semantic.linear1.bias": "linear1.bias",
    "tts.projector_semantic.linear2.weight": "linear2.weight",
    "tts.projector_semantic.linear2.bias": "linear2.bias",
    "tts.projector_semantic_norm.weight": "norm.weight",
    "tts.projector_semantic_norm.bias": "norm.bias",
    "projector_semantic.linear1.weight": "linear1.weight",
    "projector_semantic.linear1.bias": "linear1.bias",
    "projector_semantic.linear2.weight": "linear2.weight",
    "projector_semantic.linear2.bias": "linear2.bias",
    "projector_semantic_norm.weight": "norm.weight",
    "projector_semantic_norm.bias": "norm.bias",
}

_REQUIRED_TENSORS = (
    "linear1.weight",
    "linear1.bias",
    "linear2.weight",
    "linear2.bias",
)


def _read_safetensors_header_keys(shard_path: Path) -> list[str]:
    with shard_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return [k for k in header.keys() if k != "__metadata__"]


def _read_safetensors_keys_f32(
    shard_path: Path, keys: list[str]
) -> Iterator[tuple[str, np.ndarray]]:
    try:
        import torch  # noqa: F401
        from safetensors import safe_open

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                yield k, f.get_tensor(k).detach().float().cpu().numpy()
        return
    except ImportError:
        pass

    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "F64": np.float64,
        "BF16": None,
    }
    with shard_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for k in keys:
            meta = header[k]
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_base + start)
            raw = f.read(end - start)
            if dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape).copy()
            elif dtype_str in dtype_map:
                arr = np.frombuffer(raw, dtype=dtype_map[dtype_str]).reshape(shape)
                arr = arr.astype(np.float32, copy=True)
            else:
                raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for {k}")
            yield k, arr


def _load_projector_weights(model_path: Path) -> dict[str, np.ndarray]:
    shard_to_keys: dict[Path, list[str]] = defaultdict(list)

    if model_path.is_file():
        for key in _read_safetensors_header_keys(model_path):
            if key in _TARGET_MAP:
                shard_to_keys[model_path].append(key)
    elif model_path.is_dir():
        index_path = model_path / "model.safetensors.index.json"
        if index_path.is_file():
            with index_path.open("r", encoding="utf-8") as f:
                weight_map: dict[str, str] = json.load(f)["weight_map"]
            for key, shard_name in weight_map.items():
                if key in _TARGET_MAP:
                    shard_to_keys[model_path / shard_name].append(key)
        else:
            single_st = model_path / "model.safetensors"
            st_files = (
                [single_st]
                if single_st.is_file()
                else sorted(model_path.glob("*.safetensors"))
            )
            if not st_files:
                raise FileNotFoundError(
                    f"No model.safetensors.index.json or *.safetensors found in {model_path}"
                )
            for st_path in st_files:
                for key in _read_safetensors_header_keys(st_path):
                    if key in _TARGET_MAP:
                        shard_to_keys[st_path].append(key)
    else:
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    weights: dict[str, np.ndarray] = {}
    for shard_path in sorted(shard_to_keys.keys()):
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
        keys = sorted(shard_to_keys[shard_path])
        print(f"Loading {len(keys)} projector tensor(s) from {shard_path.name}")
        for raw_key, arr_f32 in _read_safetensors_keys_f32(shard_path, keys):
            dst_name = _TARGET_MAP[raw_key]
            weights[dst_name] = np.ascontiguousarray(arr_f32, dtype=np.float32)
            print(f"  {raw_key} -> {dst_name}: shape={weights[dst_name].shape}")

    missing = [name for name in _REQUIRED_TENSORS if name not in weights]
    if missing:
        raise ValueError(
            f"Missing required projector_semantic tensor(s): {', '.join(missing)}"
        )

    return weights


def convert_projector(model_path: Path, output_path: Path) -> Path:
    """Convert `projector_semantic` (+ optional norm) to a 32-byte aligned GGUF."""
    weights = _load_projector_weights(model_path)

    # PyTorch nn.Linear(in_features, out_features) weight shape is (out_features, in_features).
    in_dim = int(weights["linear1.weight"].shape[1])
    out_dim = int(weights["linear2.weight"].shape[0])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(path=output_path, arch="projector")
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_uint32("projector.in_dim", in_dim)
    writer.add_uint32("projector.out_dim", out_dim)

    ordered_names = [
        "linear1.weight",
        "linear1.bias",
        "linear2.weight",
        "linear2.bias",
        "norm.weight",
        "norm.bias",
    ]
    for name in ordered_names:
        if name in weights:
            writer.add_tensor(name, weights[name])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"Done. Wrote {len(weights)} tensors (in_dim={in_dim}, out_dim={out_dim}) -> "
        f"{output_path.as_posix()} ({size_mb:.2f} MiB)"
    )
    return output_path


def verify_gguf(gguf_path: Path) -> bool:
    """Verify generated GGUF file using gguf.GGUFReader."""
    reader = gguf.GGUFReader(str(gguf_path))
    in_dim_field = reader.get_field("projector.in_dim")
    out_dim_field = reader.get_field("projector.out_dim")
    in_dim = in_dim_field.contents() if in_dim_field is not None else None
    out_dim = out_dim_field.contents() if out_dim_field is not None else None
    print(
        f"Verified {gguf_path.name}: {len(reader.tensors)} tensors, "
        f"in_dim={in_dim}, out_dim={out_dim}"
    )
    for tensor in reader.tensors:
        print(f"  {tensor.name}: ggml_shape={tuple(int(x) for x in tensor.shape)}, type={tensor.tensor_type.name}")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MiniCPM-o TTS projector_semantic weights to GGUF."
    )
    parser.add_argument(
        "model_pos",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional model path (HF directory or safetensors file).",
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="model",
        type=Path,
        default=None,
        help="Model path (HF directory or safetensors file).",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--outfile",
        dest="output",
        type=Path,
        default=Path("projector.gguf"),
        help="Output GGUF file path (default: projector.gguf).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip GGUFReader verification after writing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = args.model or args.model_pos
    if model_path is None:
        raise SystemExit("error: --model / -m (or positional model path) is required")

    output_path = args.output
    if output_path.is_dir() or (not output_path.exists() and output_path.suffix != ".gguf"):
        output_path = output_path / "projector.gguf"

    written = convert_projector(model_path, output_path)
    if not args.no_verify:
        verify_gguf(written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
