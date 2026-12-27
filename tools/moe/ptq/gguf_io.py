#!/usr/bin/env python3
"""Pure-Python GGUF v2/v3 tensor index parser and byte-size validator.

Supports Hexagon NPU-native nonlinear GGML quantization type IDs:
  - IQ4_NL     = 20 (32 weights, 18 bytes/block)
  - IQ2_NL     = 43 (32 weights, 10 bytes/block)
  - IQ3_NL     = 44 (32 weights, 14 bytes/block)
  - IQ2_NL_G16 = 45 (16 weights,  5 bytes/block)
  - IQ3_NL_G16 = 46 (16 weights,  7 bytes/block)
  - IQ5_NL_G16 = 47 (16 weights, 11 bytes/block)
"""
from __future__ import annotations

import argparse
import os
import struct
import time
from dataclasses import dataclass
from typing import Dict, Tuple

GGUF_MAGIC = b"GGUF"

# (blck_size, type_size) mirroring ggml/include/ggml.h and gguf-py/gguf/constants.py
GGML_TYPE_SIZES: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    20: (32, 18),   # IQ4_NL
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
    40: (64, 36),   # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),   # Q2_0
    43: (32, 10),   # IQ2_NL
    44: (32, 14),   # IQ3_NL
    45: (16, 5),    # IQ2_NL_G16
    46: (16, 7),    # IQ3_NL_G16
    47: (16, 11),   # IQ5_NL_G16
}


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]   # ggml order: ne[0], ne[1], ne[2], ...
    ggml_type: int
    rel_offset: int
    abs_offset: int

    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    def n_bytes(self) -> int:
        if self.ggml_type not in GGML_TYPE_SIZES:
            raise KeyError(f"Unsupported ggml_type id {self.ggml_type} for tensor {self.name}")
        bs, ts = GGML_TYPE_SIZES[self.ggml_type]
        if not self.dims:
            raise ValueError(f"Tensor {self.name} has empty dims")
        if self.dims[0] % bs != 0:
            raise ValueError(
                f"Tensor {self.name} inner dim ne[0]={self.dims[0]} is not divisible by block size {bs}"
            )
        ne = self.n_elements()
        return (ne // bs) * ts


def _read_u32(f) -> int:
    raw = f.read(4)
    if len(raw) != 4:
        raise ValueError("Unexpected EOF reading uint32")
    return struct.unpack("<I", raw)[0]


def _read_u64(f) -> int:
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("Unexpected EOF reading uint64")
    return struct.unpack("<Q", raw)[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError(f"Unexpected EOF reading string of length {n}")
    return raw.decode("utf-8")


def _skip_val(f, vtype: int) -> None:
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in scalar:
        f.seek(scalar[vtype], os.SEEK_CUR)
    elif vtype == 8:  # STRING
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        etype = _read_u32(f)
        cnt = _read_u64(f)
        if etype in scalar:
            f.seek(scalar[etype] * cnt, os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_val(f, etype)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def parse_gguf(path: str | os.PathLike[str], *, validate_layout: bool = False) -> Tuple[int, Dict[str, TensorInfo]]:
    """Parse a GGUF v2/v3 header and return (data_offset, {tensor_name: TensorInfo})."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Bad GGUF magic {magic!r} in {path}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        alignment = 32
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment" and vtype == 4:
                alignment = _read_u32(f)
            else:
                _skip_val(f, vtype)
        if not alignment or alignment & (alignment - 1):
            raise ValueError(f"Invalid GGUF alignment {alignment} in {path}")
        raw_tensors = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = _read_u32(f)
            if validate_layout and not 1 <= nd <= 4:
                raise ValueError(f"Invalid dimension count for {name} in {path}")
            dims = tuple(_read_u64(f) for _ in range(nd))
            gtype = _read_u32(f)
            rel_off = _read_u64(f)
            raw_tensors.append((name, dims, gtype, rel_off))
        pos = f.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment
        tensors: Dict[str, TensorInfo] = {}
        for name, dims, gtype, rel_off in raw_tensors:
            if validate_layout and (not name or name in tensors or not all(dims) or rel_off % alignment):
                raise ValueError(f"Invalid or duplicate tensor {name!r} in {path}")
            tensors[name] = TensorInfo(name, dims, gtype, rel_off, data_offset + rel_off)
        if validate_layout:
            # A patch to one named projection must never overwrite an unrelated tensor.
            end = data_offset
            file_size = os.fstat(f.fileno()).st_size
            for t in sorted(tensors.values(), key=lambda t: t.abs_offset):
                if t.abs_offset < end:
                    raise ValueError(f"Overlapping tensor {t.name} in {path}")
                end = t.abs_offset + t.n_bytes()
                if end > file_size:
                    raise ValueError(f"Truncated tensor {t.name} in {path}")
        return data_offset, tensors


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect GGUF tensor offsets and routed expert entries.")
    ap.add_argument("gguf", nargs="+", help="Path(s) to GGUF file(s)")
    ap.add_argument("--limit", type=int, default=3, help="Number of routed expert tensors to print per file")
    args = ap.parse_args()

    for path in args.gguf:
        t0 = time.time()
        doff, ts = parse_gguf(path)
        exps = [v for k, v in ts.items() if ".ffn_" in k and k.endswith("_exps.weight")]
        print(
            f"{os.path.basename(path)} ({time.time() - t0:.3f}s): "
            f"n_tensors={len(ts)}, exps={len(exps)}, data_offset={doff}"
        )
        for t in exps[: args.limit]:
            size_str = str(t.n_bytes()) if t.ggml_type in GGML_TYPE_SIZES else "unknown"
            print(f"  {t.name:32s} dims={t.dims} type={t.ggml_type} nbytes={size_str} abs_off={t.abs_offset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
