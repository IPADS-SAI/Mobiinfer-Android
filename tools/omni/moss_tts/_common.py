#!/usr/bin/env python3
"""Shared pure-Python + NumPy utilities for MOSS-TTS GGUF conversion.

Designed to work with zero ``torch`` or ``safetensors`` runtime dependency so
conversion and offline synthetic unit tests run in minimal Python + NumPy CI
environments (using the repository's in-tree ``gguf-py`` library).
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Hexagon HTP / ggml quantization alignment invariants:
# - ne[0] % 32 != 0: low-bit quantization unsupported -> keep F16 / F32.
# - ne[0] % 32 == 0 and ne[0] % 256 != 0: K-quants (Q4_K/Q6_K) unsupported ->
#   forbid K-quants (use Q8_0 / F16 / F32).
HTP_QUANT_ALIGN = 32
HTP_KQUANT_ALIGN = 256

SUPPORTED_OUTTYPES = ("f16", "f32", "bf16")

_SAFETENSORS_DTYPE_SIZES: Dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

_SAFETENSORS_NP_DTYPES: Dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "BOOL": np.dtype("?"),
}


def ensure_gguf_importable():
    """Import and return the repository's ``gguf`` Python package."""
    try:
        import gguf  # type: ignore

        return gguf
    except ImportError:
        repo_root = Path(__file__).resolve().parents[3]
        gguf_py = repo_root / "gguf-py"
        if gguf_py.is_dir() and str(gguf_py) not in sys.path:
            sys.path.insert(0, str(gguf_py))
        import gguf  # type: ignore

        return gguf


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw BF16 bit patterns stored as uint16 to float32 losslessly."""
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """Convert float32 array to BF16 uint16 using IEEE round-to-nearest-even."""
    arr = np.ascontiguousarray(f32, dtype=np.float32)
    bits = arr.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    # Preserve quiet NaN payloads instead of letting carry turn NaN into Inf.
    nan_bf16 = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bf16, rounded)


def check_array_finite(arr: np.ndarray, *, is_bf16_u16: bool = False, name: str = "") -> None:
    """Raise ``ValueError`` if *arr* contains any NaN or Inf element."""
    if is_bf16_u16:
        # BF16 exponent mask is bits [14:7] == 0x7F80 (all ones => Inf or NaN).
        non_finite = (arr & np.uint16(0x7F80)) == np.uint16(0x7F80)
        if bool(np.any(non_finite)):
            bad_count = int(np.count_nonzero(non_finite))
            raise ValueError(f"Tensor '{name}' contains {bad_count} non-finite (NaN/Inf) BF16 values")
        return

    if np.issubdtype(arr.dtype, np.floating):
        if not bool(np.all(np.isfinite(arr))):
            bad_count = int(np.count_nonzero(~np.isfinite(arr)))
            raise ValueError(f"Tensor '{name}' contains {bad_count} non-finite (NaN/Inf) values")


def prepare_tensor_for_gguf(
    arr: np.ndarray,
    src_dtype: str,
    target_type: str,
    *,
    name: str = "",
    check_finite: bool = True,
) -> Tuple[np.ndarray, Any]:
    """Convert a numpy array from *src_dtype* to a GGUF-ready contiguous array.

    Returns ``(contiguous_array, gguf.GGMLQuantizationType)``.
    For BF16 tensors, the array has dtype ``uint16`` with raw BF16 bit patterns.
    """
    gguf = ensure_gguf_importable()
    dst = target_type.lower()
    if dst not in SUPPORTED_OUTTYPES:
        raise ValueError(f"Unsupported target_type '{target_type}', expected one of {SUPPORTED_OUTTYPES}")

    if src_dtype == "BF16":
        if arr.dtype != np.uint16:
            raise ValueError(f"Expected uint16 buffer for BF16 tensor '{name}', got {arr.dtype}")
        if check_finite:
            check_array_finite(arr, is_bf16_u16=True, name=name)
        if dst == "bf16":
            return np.ascontiguousarray(arr, dtype="<u2"), gguf.GGMLQuantizationType.BF16
        f32 = bf16_u16_to_f32(arr)
        if dst == "f32":
            return np.ascontiguousarray(f32, dtype="<f4"), gguf.GGMLQuantizationType.F32
        f16 = f32.astype(np.float16)
        if check_finite:
            check_array_finite(f16, name=name)
        return np.ascontiguousarray(f16, dtype="<f2"), gguf.GGMLQuantizationType.F16

    if src_dtype in ("F32", "F16", "F64"):
        if check_finite:
            check_array_finite(arr, name=name)
        if dst == "f32":
            out = np.ascontiguousarray(arr, dtype="<f4")
            return out, gguf.GGMLQuantizationType.F32
        if dst == "f16":
            out = np.ascontiguousarray(arr, dtype="<f2")
            if check_finite:
                check_array_finite(out, name=name)
            return out, gguf.GGMLQuantizationType.F16
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        bf16_u16 = f32_to_bf16_u16(f32)
        return np.ascontiguousarray(bf16_u16, dtype="<u2"), gguf.GGMLQuantizationType.BF16

    raise ValueError(f"Unsupported floating source dtype '{src_dtype}' for tensor '{name}'")


def file_type_for_outtype(outtype: str):
    """Map CLI ``--outtype`` string to ``gguf.LlamaFileType``."""
    gguf = ensure_gguf_importable()
    key = outtype.lower()
    mapping = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported outtype '{outtype}', expected one of {SUPPORTED_OUTTYPES}")
    return mapping[key]


def add_str_array(writer: Any, key: str, values: Sequence[str]) -> None:
    """Write a GGUF string array (preserving empty arrays explicitly)."""
    gguf = ensure_gguf_importable()
    writer.add_key_value(key, list(values), gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.STRING)


def add_uint32_array(writer: Any, key: str, values: Sequence[int]) -> None:
    """Write a GGUF uint32 array (preserving empty arrays explicitly)."""
    gguf = ensure_gguf_importable()
    writer.add_key_value(
        key,
        [int(v) for v in values],
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.UINT32,
    )


def add_int32_array(writer: Any, key: str, values: Sequence[int]) -> None:
    """Write a GGUF int32 array (preserving empty arrays explicitly)."""
    gguf = ensure_gguf_importable()
    writer.add_key_value(
        key,
        [int(v) for v in values],
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.INT32,
    )


def add_float32_array(writer: Any, key: str, values: Sequence[float]) -> None:
    """Write a GGUF float32 array (preserving empty arrays explicitly)."""
    gguf = ensure_gguf_importable()
    writer.add_key_value(
        key,
        [float(v) for v in values],
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.FLOAT32,
    )


def add_bool_array(writer: Any, key: str, values: Sequence[bool]) -> None:
    """Write a GGUF bool array (preserving empty arrays explicitly)."""
    gguf = ensure_gguf_importable()
    writer.add_key_value(
        key,
        [bool(v) for v in values],
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.BOOL,
    )


def read_gguf_metadata(reader: Any) -> Dict[str, Any]:
    """Extract all GGUF header metadata fields into plain Python values."""
    result: Dict[str, Any] = {}
    for key, field in reader.fields.items():
        result[key] = field.contents()
    return result


def classify_matrix_alignment(shape: Sequence[int]) -> Tuple[bool, bool]:
    """Classify a PyTorch weight shape against Hexagon HTP alignment rules.

    In ggml, ``ne[0]`` corresponds to the trailing dimension ``shape[-1]`` of a
    row-major PyTorch weight tensor ``[out_features, in_features]``.

    Returns ``(forbid_quant, forbid_kquant)``:
      - ``forbid_quant``: True when ``len(shape) >= 2`` and ``shape[-1] % 32 != 0``.
      - ``forbid_kquant``: True when ``len(shape) >= 2`` and ``shape[-1] % 32 == 0``
        and ``shape[-1] % 256 != 0``.
    """
    if len(shape) < 2:
        return False, False
    ne0 = int(shape[-1])
    if ne0 % HTP_QUANT_ALIGN != 0:
        return True, True
    if ne0 % HTP_KQUANT_ALIGN != 0:
        return False, True
    return False, False


def merge_weight_norm_np(
    weight_g: np.ndarray,
    weight_v: np.ndarray,
    *,
    dim: int = 0,
    squeeze_unit_kernel: bool = True,
    name: str = "",
) -> Tuple[np.ndarray, float]:
    """Merge PyTorch ``weight_norm`` parameters ``weight_g`` and ``weight_v``.

    Computes ``weight = weight_g * weight_v / ||weight_v||_2`` along all axes
    other than *dim* in float64 precision, then casts to float32.

    Returns ``(merged_f32, max_norm_error)`` where ``max_norm_error`` measures
    ``max(| ||merged||_2 - |weight_g| |)`` across output channels for numerical
    sanity verification.
    """
    g = np.asarray(weight_g, dtype=np.float64)
    v = np.asarray(weight_v, dtype=np.float64)
    if v.ndim == 0:
        raise ValueError(f"weight_v for '{name}' must have ndim >= 1, got scalar")
    if dim < 0:
        dim += v.ndim
    if dim < 0 or dim >= v.ndim:
        raise ValueError(f"Invalid weight_norm dim={dim} for shape {v.shape}")

    if g.ndim == 1 and g.shape[0] == v.shape[dim]:
        expand_shape = [1] * v.ndim
        expand_shape[dim] = g.shape[0]
        g = g.reshape(expand_shape)

    reduce_axes = tuple(ax for ax in range(v.ndim) if ax != dim)
    v_norm = np.sqrt(np.sum(v * v, axis=reduce_axes, keepdims=True))
    safe_norm = np.where(v_norm == 0.0, 1.0, v_norm)
    merged64 = g * (v / safe_norm)
    merged64 = np.where(v_norm == 0.0, 0.0, merged64)

    merged_f32 = np.ascontiguousarray(merged64, dtype=np.float32)
    check_array_finite(merged_f32, name=name or "weight_norm_merged")

    # Verify channel norms match |weight_g| where weight_v is non-zero.
    merged_norm = np.sqrt(np.sum(merged_f32.astype(np.float64) ** 2, axis=reduce_axes, keepdims=True))
    expected_norm = np.where(v_norm == 0.0, 0.0, np.abs(g))
    max_norm_err = float(np.max(np.abs(merged_norm - expected_norm))) if merged_norm.size > 0 else 0.0

    if squeeze_unit_kernel and merged_f32.ndim == 3 and merged_f32.shape[2] == 1:
        merged_f32 = np.ascontiguousarray(merged_f32[:, :, 0], dtype=np.float32)

    return merged_f32, max_norm_err


class _SafeTensorEntry:
    __slots__ = ("shard_path", "dtype", "shape", "data_offset", "nbytes")

    def __init__(self, shard_path: Path, dtype: str, shape: Tuple[int, ...], data_offset: int, nbytes: int) -> None:
        self.shard_path = shard_path
        self.dtype = dtype
        self.shape = shape
        self.data_offset = data_offset
        self.nbytes = nbytes


class SafeTensorsStore:
    """Pure-Python + NumPy reader for single or sharded ``.safetensors`` checkpoints."""

    def __init__(self, model_path: Path | str) -> None:
        self.root = Path(model_path)
        self._entries: Dict[str, _SafeTensorEntry] = {}
        self._files: Dict[Path, BinaryIO] = {}
        self._shard_paths: List[Path] = []
        self._load_index()

    def _load_index(self) -> None:
        if self.root.is_file():
            shard_paths = [self.root]
        elif self.root.is_dir():
            index_file = self.root / "model.safetensors.index.json"
            single_file = self.root / "model.safetensors"
            if index_file.is_file():
                with open(index_file, "r", encoding="utf-8") as fh:
                    index_data = json.load(fh)
                weight_map = index_data.get("weight_map", {})
                if not weight_map:
                    raise ValueError(f"Empty weight_map in {index_file}")
                unique_shards = sorted(set(weight_map.values()))
                shard_paths = [self.root / rel for rel in unique_shards]
            elif single_file.is_file():
                shard_paths = [single_file]
            else:
                shard_paths = sorted(self.root.glob("*.safetensors"))
            if not shard_paths:
                raise FileNotFoundError(f"No .safetensors files found under {self.root}")
        else:
            raise FileNotFoundError(f"Checkpoint path does not exist: {self.root}")

        self._shard_paths = shard_paths
        for shard_path in shard_paths:
            if not shard_path.is_file():
                raise FileNotFoundError(f"Referenced safetensors shard missing: {shard_path}")
            fh = open(shard_path, "rb")
            self._files[shard_path] = fh
            hdr_len_bytes = fh.read(8)
            if len(hdr_len_bytes) != 8:
                raise ValueError(f"Truncated safetensors header length in {shard_path}")
            header_size = struct.unpack("<Q", hdr_len_bytes)[0]
            header_bytes = fh.read(header_size)
            if len(header_bytes) != header_size:
                raise ValueError(f"Truncated safetensors JSON header in {shard_path}")
            header = json.loads(header_bytes.decode("utf-8"))
            data_start = 8 + header_size
            file_size = shard_path.stat().st_size

            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                if key in self._entries:
                    raise ValueError(f"Duplicate tensor key '{key}' across shards")
                dtype = meta["dtype"]
                if dtype not in _SAFETENSORS_DTYPE_SIZES:
                    raise ValueError(f"Unsupported safetensors dtype '{dtype}' for key '{key}'")
                shape = tuple(int(d) for d in meta["shape"])
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                nbytes = end - start
                expected_nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_SIZES[dtype] if shape else _SAFETENSORS_DTYPE_SIZES[dtype]
                if nbytes != expected_nbytes:
                    raise ValueError(
                        f"Byte size mismatch for '{key}': header offsets give {nbytes}B, "
                        f"expected {expected_nbytes}B for shape={shape} dtype={dtype}"
                    )
                if data_start + end > file_size:
                    raise ValueError(f"Tensor '{key}' extends past EOF in {shard_path}")
                self._entries[key] = _SafeTensorEntry(
                    shard_path=shard_path,
                    dtype=dtype,
                    shape=shape,
                    data_offset=data_start + start,
                    nbytes=nbytes,
                )

    def close(self) -> None:
        for fh in self._files.values():
            try:
                fh.close()
            except OSError:
                pass
        self._files.clear()

    def __enter__(self) -> "SafeTensorsStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def keys(self) -> List[str]:
        return sorted(self._entries.keys())

    def has(self, key: str) -> bool:
        return key in self._entries

    def shape(self, key: str) -> Tuple[int, ...]:
        return self._entries[key].shape

    def dtype(self, key: str) -> str:
        return self._entries[key].dtype

    def nbytes(self, key: str) -> int:
        return self._entries[key].nbytes

    def numel(self, key: str) -> int:
        shape = self._entries[key].shape
        return int(math.prod(shape)) if shape else 1

    def total_params(self) -> int:
        return sum(self.numel(k) for k in self._entries)

    def read_raw_bytes(self, key: str) -> bytes:
        entry = self._entries[key]
        fh = self._files[entry.shard_path]
        fh.seek(entry.data_offset)
        raw = fh.read(entry.nbytes)
        if len(raw) != entry.nbytes:
            raise IOError(f"Short read for tensor '{key}': got {len(raw)} of {entry.nbytes} bytes")
        return raw

    def raw_bytes_equal(self, key_a: str, key_b: str, chunk_bytes: int = 16 * 1024 * 1024) -> bool:
        """Exact byte-for-byte comparison of two tensors using bounded memory."""
        ea = self._entries[key_a]
        eb = self._entries[key_b]
        if ea.shape != eb.shape or ea.dtype != eb.dtype or ea.nbytes != eb.nbytes:
            return False
        if ea.nbytes == 0:
            return True

        fha = self._files[ea.shard_path]
        fhb = self._files[eb.shard_path]
        remaining = ea.nbytes
        off_a = ea.data_offset
        off_b = eb.data_offset
        while remaining > 0:
            step = min(chunk_bytes, remaining)
            fha.seek(off_a)
            ba = fha.read(step)
            fhb.seek(off_b)
            bb = fhb.read(step)
            if ba != bb:
                return False
            off_a += step
            off_b += step
            remaining -= step
        return True

    def read_rows_raw(self, key: str, row_indices: Sequence[int]) -> bytes:
        """Read specific leading-dimension rows as raw bytes without loading full tensor."""
        entry = self._entries[key]
        if len(entry.shape) < 1:
            raise ValueError(f"Cannot slice rows from scalar tensor '{key}'")
        nrows = entry.shape[0]
        row_elems = int(math.prod(entry.shape[1:])) if len(entry.shape) > 1 else 1
        row_bytes = row_elems * _SAFETENSORS_DTYPE_SIZES[entry.dtype]
        fh = self._files[entry.shard_path]
        chunks: List[bytes] = []
        for idx in row_indices:
            r = int(idx)
            if r < 0 or r >= nrows:
                raise IndexError(f"Row index {r} out of range [0, {nrows}) for '{key}'")
            fh.seek(entry.data_offset + r * row_bytes)
            chunks.append(fh.read(row_bytes))
        return b"".join(chunks)

    def read_numpy(self, key: str) -> np.ndarray:
        """Read tensor into a C-contiguous NumPy array (BF16 returned as uint16)."""
        entry = self._entries[key]
        raw = self.read_raw_bytes(key)
        np_dtype = _SAFETENSORS_NP_DTYPES[entry.dtype]
        return np.frombuffer(raw, dtype=np_dtype).reshape(entry.shape).copy()

    def read_f32(self, key: str) -> np.ndarray:
        """Read floating-point tensor as C-contiguous float32 NumPy array."""
        entry = self._entries[key]
        arr = self.read_numpy(key)
        if entry.dtype == "BF16":
            return bf16_u16_to_f32(arr)
        return np.ascontiguousarray(arr, dtype=np.float32)


def write_safetensors(
    path: Path | str,
    tensors: Mapping[str, Tuple[str, np.ndarray] | np.ndarray],
    metadata: Optional[Mapping[str, str]] = None,
) -> None:
    """Write a ``.safetensors`` file using pure Python + NumPy (no ``safetensors`` pkg).

    Each value in *tensors* may be either:
      - a NumPy array (dtype inferred: ``float32 -> F32``, ``float16 -> F16``,
        ``int64 -> I64``, ``int32 -> I32``), or
      - a ``(dtype_str, np_array)`` tuple (e.g. ``("BF16", uint16_array)`` or
        ``("BF16", float32_array)`` which auto-converts float32 to BF16 uint16).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    raw_blobs: List[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        val = tensors[key]
        if isinstance(val, tuple):
            dtype_str, arr = val
            dtype_str = dtype_str.upper()
            if dtype_str == "BF16":
                if arr.dtype == np.uint16:
                    buf_arr = np.ascontiguousarray(arr, dtype="<u2")
                else:
                    buf_arr = np.ascontiguousarray(f32_to_bf16_u16(arr.astype(np.float32)), dtype="<u2")
            else:
                buf_arr = np.ascontiguousarray(arr, dtype=_SAFETENSORS_NP_DTYPES[dtype_str])
        else:
            arr = np.asarray(val)
            if arr.dtype == np.float32:
                dtype_str = "F32"
            elif arr.dtype == np.float16:
                dtype_str = "F16"
            elif arr.dtype == np.float64:
                dtype_str = "F64"
            elif arr.dtype == np.int64:
                dtype_str = "I64"
            elif arr.dtype == np.int32:
                dtype_str = "I32"
            else:
                raise ValueError(f"Unsupported inferred dtype {arr.dtype} for tensor '{key}'")
            buf_arr = np.ascontiguousarray(arr, dtype=_SAFETENSORS_NP_DTYPES[dtype_str])

        blob = buf_arr.tobytes()
        header[key] = {
            "dtype": dtype_str,
            "shape": list(buf_arr.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        raw_blobs.append(blob)
        offset += len(blob)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # 8-byte pad header JSON with trailing spaces (matches official safetensors alignment).
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    with open(out_path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in raw_blobs:
            fh.write(blob)


def stream_write_gguf(
    writer: Any,
    tensor_specs: Sequence[Tuple[str, Tuple[int, ...], str]],
    tensor_loader: Any,
) -> None:
    """Two-phase streaming GGUF writer using constant O(largest_tensor) memory.

    Args:
        writer: Initialized ``gguf.GGUFWriter`` with all KV metadata already added.
        tensor_specs: Ordered list of ``(gguf_name, shape, target_dtype_str)``
            where ``target_dtype_str`` is ``"f32"``, ``"f16"``, or ``"bf16"``.
        tensor_loader: Callable ``(gguf_name, target_dtype_str) -> np.ndarray``
            producing the exact contiguous little-endian numpy array (float32,
            float16, or uint16 for BF16) matching ``shape`` and ``target_dtype_str``.
    """
    gguf = ensure_gguf_importable()
    dtype_map = {
        "f32": (np.dtype("<f4"), None, 4),
        "f16": (np.dtype("<f2"), None, 2),
        "bf16": (np.dtype("<u2"), gguf.GGMLQuantizationType.BF16, 2),
    }

    for name, shape, target_dtype in tensor_specs:
        dt_key = target_dtype.lower()
        if dt_key not in dtype_map:
            raise ValueError(f"Unsupported GGUF tensor target dtype '{target_dtype}' for '{name}'")
        np_dt, raw_dt, elem_bytes = dtype_map[dt_key]
        nbytes = (int(math.prod(shape)) if shape else 1) * elem_bytes
        writer.add_tensor_info(name, shape, np_dt, nbytes, raw_dtype=raw_dt)

    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()

        for name, shape, target_dtype in tensor_specs:
            arr = tensor_loader(name, target_dtype)
            expected_shape = tuple(shape)
            if tuple(arr.shape) != expected_shape:
                raise ValueError(
                    f"Loaded tensor '{name}' shape {tuple(arr.shape)} != declared shape {expected_shape}"
                )
            writer.write_tensor_data(arr)
    finally:
        writer.close()
