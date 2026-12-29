#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone regression test suite for the MiniCPM-o 5.5 GGUF conversion pipeline.

Exercises all MiniCPM-o 5.5 conversion components against tiny synthetic
checkpoints inside a temporary directory and validates every emitted GGUF
via ``gguf.GGUFReader``:

  1. ``MiniCPMOTextModel`` (Qwen3.5-MoE & dense arch resolution, ``llm.*`` prefix
     stripping, multimodal tensor filtering, missing-MTP guard when
     ``mtp_num_hidden_layers > 0`` has no ``mtp.*`` weights, Qwen3.5 regex
     pre-tokenizer fallback, GDN V-head reorder, F32 precision preservation).
  2. ``MiniCPMOVisionModel`` in both ``16x`` (scale_factor=4, ``v.vit_merger.*``
     kept) and ``4x`` (scale_factor=2, ``v.vit_merger.*`` stripped) modes,
     ``slice_config`` resolution fallback, and F32 precision preservation.
  3. ``tools/omni/convert/convert_apm.py`` (sharded HF safetensors streaming +
     legacy 3-arg state-dict mode, ``whisper`` arch KV metadata, conv bias 2D
     reshaping, and regression check against FP16-before-FP32 truncation).
  4. ``tools/omni/convert/convert_tts.py`` (``llama`` arch + ``minicpmtts.*`` KV
     metadata, Q/K RoPE head un-permutation, cross-shard ``head_code.0.weight``
     row-major ``weight_norm`` reconstruction, and F32 norm/bias precision).
  5. ``tools/omni/convert/convert_projector.py`` (``projector`` arch, ``ALL_F32``
     weights + optional LayerNorm, ``projector.in_dim`` / ``projector.out_dim``).
  6. ``tools/omni/convert/convert_token2wav.py`` (``flow.pt`` -> ``encoder.gguf``,
     ``flow_matching.gguf``, ``flow_extra.gguf``; ``hift.pt`` ->
     ``causal_hift.gguf`` vs ``hift_original.pt`` -> ``hifigan2.gguf`` causal KV
     & Conv1d/ConvTranspose1d shape contracts + ``weight_norm`` folding).

Run from the repository root:
    python3 tests/test-minicpmo55-converter.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import math
import os
import pickle
import re
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GGUF_PY_DIR = REPO_ROOT / "gguf-py"
OMNI_CONVERT_DIR = REPO_ROOT / "tools" / "omni" / "convert"

for _p in (str(GGUF_PY_DIR), str(REPO_ROOT), str(OMNI_CONVERT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gguf  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight NumPy-backed torch / transformers fallback shims for minimal
# test hosts that only have stdlib + numpy + pyyaml installed. When real
# PyTorch / HuggingFace transformers are installed, they are used directly.
# ---------------------------------------------------------------------------


def _ensure_torch_and_transformers() -> tuple[bool, bool]:
    """Ensure ``torch`` and ``transformers`` are importable; return (real_torch, real_tf)."""
    has_real_torch = importlib.util.find_spec("torch") is not None
    if not has_real_torch and "torch" not in sys.modules:
        sys.modules["torch"] = _build_numpy_torch_shim()

    has_real_tf = importlib.util.find_spec("transformers") is not None
    if not has_real_tf and "transformers" not in sys.modules:
        tf_mod, gpt2_tok_mod = _build_transformers_shim()
        sys.modules["transformers"] = tf_mod
        sys.modules["transformers.models"] = types.ModuleType("transformers.models")
        sys.modules["transformers.models.gpt2"] = types.ModuleType("transformers.models.gpt2")
        sys.modules["transformers.models.gpt2.tokenization_gpt2"] = gpt2_tok_mod

    return has_real_torch, has_real_tf


def _build_numpy_torch_shim() -> types.ModuleType:
    mod = types.ModuleType("torch")

    class _DType:
        def __init__(self, name: str, np_dtype: Any, itemsize: int):
            self.name = name
            self.np_dtype = np.dtype(np_dtype)
            self.itemsize = itemsize

        def __repr__(self) -> str:
            return f"torch.{self.name}"

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _DType) and self.name == other.name

        def __hash__(self) -> int:
            return hash(self.name)

    dt_f64 = _DType("float64", np.float64, 8)
    dt_f32 = _DType("float32", np.float32, 4)
    dt_f16 = _DType("float16", np.float16, 2)
    dt_bf16 = _DType("bfloat16", np.uint16, 2)
    dt_i64 = _DType("int64", np.int64, 8)
    dt_i32 = _DType("int32", np.int32, 4)
    dt_i16 = _DType("int16", np.int16, 2)
    dt_i8 = _DType("int8", np.int8, 1)
    dt_u8 = _DType("uint8", np.uint8, 1)
    dt_bool = _DType("bool", np.bool_, 1)
    dt_fp8_e4m3 = _DType("float8_e4m3fn", np.uint8, 1)
    dt_fp8_e5m2 = _DType("float8_e5m2", np.uint8, 1)

    _NP_TO_DT = {
        np.dtype(np.float64): dt_f64,
        np.dtype(np.float32): dt_f32,
        np.dtype(np.float16): dt_f16,
        np.dtype(np.int64): dt_i64,
        np.dtype(np.int32): dt_i32,
        np.dtype(np.int16): dt_i16,
        np.dtype(np.int8): dt_i8,
        np.dtype(np.uint8): dt_u8,
        np.dtype(np.bool_): dt_bool,
    }

    class _Tensor:
        def __init__(self, arr: np.ndarray, dtype: _DType | None = None):
            if dtype is None:
                dtype = _NP_TO_DT.get(arr.dtype, dt_f32)
            self._arr = arr
            self.dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(int(x) for x in self._arr.shape)

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def dim(self) -> int:
            return self._arr.ndim

        def numel(self) -> int:
            return int(self._arr.size)

        @property
        def T(self) -> "_Tensor":
            return _Tensor(self._arr.T, self.dtype)

        def detach(self) -> "_Tensor":
            return self

        def cpu(self) -> "_Tensor":
            return self

        def contiguous(self) -> "_Tensor":
            return _Tensor(np.ascontiguousarray(self._arr), self.dtype)

        def to(self, *args: Any, **kwargs: Any) -> "_Tensor":
            target_dt: _DType | None = kwargs.get("dtype")
            for a in args:
                if isinstance(a, _DType):
                    target_dt = a
            if target_dt is None or target_dt == self.dtype:
                return self
            if self.dtype == dt_bf16:
                u32 = self._arr.astype(np.uint32) << 16
                f32 = u32.view(np.float32)
                if target_dt == dt_f32:
                    return _Tensor(f32.copy(), dt_f32)
                return _Tensor(f32.astype(target_dt.np_dtype), target_dt)
            if target_dt == dt_bf16:
                f32 = self._arr.astype(np.float32)
                u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
                return _Tensor(u16, dt_bf16)
            return _Tensor(self._arr.astype(target_dt.np_dtype), target_dt)

        def float(self) -> "_Tensor":
            return self.to(dt_f32)

        def view(self, *args: Any) -> "_Tensor":
            if len(args) == 1 and isinstance(args[0], _DType):
                dt = args[0]
                raw = np.ascontiguousarray(self._arr).view(dt.np_dtype)
                return _Tensor(raw, dt)
            shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
            return _Tensor(np.ascontiguousarray(self._arr).reshape(shape), self.dtype)

        def reshape(self, *args: Any) -> "_Tensor":
            shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
            return _Tensor(self._arr.reshape(shape), self.dtype)

        def permute(self, *dims: Any) -> "_Tensor":
            axes = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
            return _Tensor(np.transpose(self._arr, axes), self.dtype)

        def swapaxes(self, axis1: int, axis2: int) -> "_Tensor":
            return _Tensor(np.swapaxes(self._arr, axis1, axis2), self.dtype)

        def transpose(self, dim0: int, dim1: int) -> "_Tensor":
            return self.swapaxes(dim0, dim1)

        def squeeze(self, dim: int | None = None) -> "_Tensor":
            if dim is None:
                return _Tensor(np.squeeze(self._arr), self.dtype)
            if self._arr.shape[dim] == 1:
                return _Tensor(np.squeeze(self._arr, axis=dim), self.dtype)
            return self

        def unsqueeze(self, dim: int) -> "_Tensor":
            return _Tensor(np.expand_dims(self._arr, axis=dim), self.dtype)

        def numpy(self) -> np.ndarray:
            if self.dtype == dt_bf16:
                return self.to(dt_f32)._arr
            return self._arr

        def tolist(self) -> Any:
            return self.numpy().tolist()

        def sum(self) -> "_Tensor":
            return _Tensor(np.asarray(self.numpy().sum()), dt_f32 if self.dtype == dt_bf16 else self.dtype)

        def __len__(self) -> int:
            return len(self._arr)

        def __getitem__(self, idx: Any) -> "_Tensor":
            if isinstance(idx, _Tensor):
                idx = idx._arr
            res = self._arr[idx]
            return _Tensor(np.asarray(res), self.dtype)

        def __neg__(self) -> "_Tensor":
            base = self.to(dt_f32) if self.dtype == dt_bf16 else self
            return _Tensor(-base._arr, base.dtype)

        def __add__(self, other: Any) -> "_Tensor":
            base = self.to(dt_f32) if self.dtype == dt_bf16 else self
            rhs = other._arr if isinstance(other, _Tensor) else other
            out = base._arr + rhs
            return _Tensor(np.asarray(out, dtype=base._arr.dtype), base.dtype)

        def __radd__(self, other: Any) -> "_Tensor":
            return self.__add__(other)

        def __sub__(self, other: Any) -> "_Tensor":
            base = self.to(dt_f32) if self.dtype == dt_bf16 else self
            rhs = other._arr if isinstance(other, _Tensor) else other
            out = base._arr - rhs
            return _Tensor(np.asarray(out, dtype=base._arr.dtype), base.dtype)

        def __mul__(self, other: Any) -> "_Tensor":
            base = self.to(dt_f32) if self.dtype == dt_bf16 else self
            rhs = other._arr if isinstance(other, _Tensor) else other
            out = base._arr * rhs
            return _Tensor(np.asarray(out, dtype=base._arr.dtype), base.dtype)

        def __truediv__(self, other: Any) -> "_Tensor":
            base = self.to(dt_f32) if self.dtype == dt_bf16 else self
            rhs = other._arr if isinstance(other, _Tensor) else other
            out = base._arr / rhs
            return _Tensor(np.asarray(out, dtype=np.float32), dt_f32)

        def __reduce__(self) -> Any:
            return (_unpickle_shim_tensor, (np.ascontiguousarray(self._arr), self.dtype.name))

    def _find_torch_fn_subclass(obj: Any) -> type | None:
        if hasattr(type(obj), "__torch_function__") and not isinstance(obj, _Tensor):
            return type(obj)
        if isinstance(obj, (list, tuple)):
            for item in obj:
                found = _find_torch_fn_subclass(item)
                if found is not None:
                    return found
        return None

    def _wrap_torch_fn(fn: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            subcls = _find_torch_fn_subclass(args)
            if subcls is not None:
                return subcls.__torch_function__(wrapper, (subcls,), args, kwargs)
            return fn(*args, **kwargs)

        return wrapper

    def _empty(size: Any, *extra: int, dtype: _DType | None = None, device: Any = None) -> _Tensor:
        shape = tuple(size) if isinstance(size, (tuple, list)) else (int(size),) + tuple(int(x) for x in extra)
        dt = dtype or dt_f32
        if device == "meta":
            zero = np.zeros(1, dtype=dt.np_dtype)
            arr = np.lib.stride_tricks.as_strided(zero, shape=shape, strides=(0,) * len(shape))
            return _Tensor(arr, dt)
        return _Tensor(np.empty(shape, dtype=dt.np_dtype), dt)

    def _tensor(data: Any, dtype: _DType | None = None, device: Any = None) -> _Tensor:
        del device
        dt = dtype or dt_f32
        if dt == dt_bf16:
            f32 = np.asarray(data, dtype=np.float32)
            u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
            return _Tensor(u16, dt_bf16)
        arr = np.asarray(data, dtype=dt.np_dtype if dtype is not None else None)
        resolved = dtype or _NP_TO_DT.get(arr.dtype, dt_f32)
        return _Tensor(arr.astype(resolved.np_dtype, copy=False), resolved)

    def _from_numpy(arr: np.ndarray) -> _Tensor:
        dt = _NP_TO_DT.get(arr.dtype, dt_f32)
        return _Tensor(arr, dt)

    @_wrap_torch_fn
    def _exp(t: _Tensor) -> _Tensor:
        base = t.to(dt_f32) if t.dtype == dt_bf16 else t
        return _Tensor(np.exp(base._arr), base.dtype)

    @_wrap_torch_fn
    def _cat(tensors: list[_Tensor] | tuple[_Tensor, ...], dim: int = 0) -> _Tensor:
        dt = tensors[0].dtype
        arrs = [t._arr for t in tensors]
        return _Tensor(np.concatenate(arrs, axis=dim), dt)

    @_wrap_torch_fn
    def _stack(tensors: list[_Tensor] | tuple[_Tensor, ...], dim: int = 0) -> _Tensor:
        dt = tensors[0].dtype
        arrs = [t._arr for t in tensors]
        return _Tensor(np.stack(arrs, axis=dim), dt)

    @_wrap_torch_fn
    def _split(t: _Tensor, split_size_or_sections: int | list[int], dim: int = 0) -> tuple[_Tensor, ...]:
        if isinstance(split_size_or_sections, int):
            n = t.shape[dim]
            indices = list(range(split_size_or_sections, n, split_size_or_sections))
        else:
            indices = list(np.cumsum(split_size_or_sections)[:-1])
        parts = np.split(t._arr, indices, axis=dim)
        return tuple(_Tensor(p, t.dtype) for p in parts)

    def _arange(*args: Any, dtype: _DType | None = None) -> _Tensor:
        dt = dtype or dt_i64
        return _Tensor(np.arange(*args, dtype=dt.np_dtype), dt)

    def _save(obj: Any, f: str | os.PathLike[str]) -> None:
        def _to_plain(x: Any) -> Any:
            if isinstance(x, _Tensor):
                return ("__np_tensor__", np.ascontiguousarray(x.numpy()), x.dtype.name)
            if isinstance(x, dict):
                return {k: _to_plain(v) for k, v in x.items()}
            return x

        with open(f, "wb") as fp:
            pickle.dump(_to_plain(obj), fp, protocol=pickle.HIGHEST_PROTOCOL)

    def _load(f: str | os.PathLike[str], map_location: Any = None, weights_only: bool = True, mmap: bool = False) -> Any:
        del map_location, weights_only, mmap
        dt_by_name = {
            "float64": dt_f64,
            "float32": dt_f32,
            "float16": dt_f16,
            "bfloat16": dt_bf16,
            "int64": dt_i64,
            "int32": dt_i32,
            "int16": dt_i16,
            "int8": dt_i8,
            "uint8": dt_u8,
            "bool": dt_bool,
        }

        def _from_plain(x: Any) -> Any:
            if isinstance(x, tuple) and len(x) == 3 and x[0] == "__np_tensor__":
                arr, dname = x[1], x[2]
                dt = dt_by_name.get(dname, dt_f32)
                if dt == dt_bf16:
                    u16 = (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
                    return _Tensor(u16, dt_bf16)
                return _Tensor(np.asarray(arr, dtype=dt.np_dtype), dt)
            if isinstance(x, np.ndarray):
                return _from_numpy(x)
            if isinstance(x, dict):
                return {k: _from_plain(v) for k, v in x.items()}
            return x

        with open(f, "rb") as fp:
            return _from_plain(pickle.load(fp))

    def _unpickle_shim_tensor(arr: np.ndarray, dname: str) -> _Tensor:
        dt = getattr(mod, dname, dt_f32)
        return _Tensor(arr, dt)

    mod.dtype = _DType  # type: ignore[attr-defined]
    mod.Size = tuple  # type: ignore[attr-defined]
    mod.Tensor = _Tensor  # type: ignore[attr-defined]
    mod.float64 = dt_f64  # type: ignore[attr-defined]
    mod.float32 = dt_f32  # type: ignore[attr-defined]
    mod.float16 = dt_f16  # type: ignore[attr-defined]
    mod.bfloat16 = dt_bf16  # type: ignore[attr-defined]
    mod.int64 = dt_i64  # type: ignore[attr-defined]
    mod.long = dt_i64  # type: ignore[attr-defined]
    mod.int32 = dt_i32  # type: ignore[attr-defined]
    mod.int16 = dt_i16  # type: ignore[attr-defined]
    mod.int8 = dt_i8  # type: ignore[attr-defined]
    mod.uint8 = dt_u8  # type: ignore[attr-defined]
    mod.bool = dt_bool  # type: ignore[attr-defined]
    mod.float8_e4m3fn = dt_fp8_e4m3  # type: ignore[attr-defined]
    mod.float8_e5m2 = dt_fp8_e5m2  # type: ignore[attr-defined]
    mod.empty = _empty  # type: ignore[attr-defined]
    mod.tensor = _tensor  # type: ignore[attr-defined]
    mod.from_numpy = _from_numpy  # type: ignore[attr-defined]
    mod.exp = _exp  # type: ignore[attr-defined]
    mod.cat = _cat  # type: ignore[attr-defined]
    mod.stack = _stack  # type: ignore[attr-defined]
    mod.split = _split  # type: ignore[attr-defined]
    mod.arange = _arange  # type: ignore[attr-defined]
    mod.save = _save  # type: ignore[attr-defined]
    mod.load = _load  # type: ignore[attr-defined]
    return mod


def _build_transformers_shim() -> tuple[types.ModuleType, types.ModuleType]:
    tf_mod = types.ModuleType("transformers")
    gpt2_mod = types.ModuleType("transformers.models.gpt2.tokenization_gpt2")

    def bytes_to_unicode() -> dict[int, str]:
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))

    gpt2_mod.bytes_to_unicode = bytes_to_unicode  # type: ignore[attr-defined]

    class _AddedTokenInfo:
        def __init__(self, content: str, special: bool, normalized: bool):
            self.content = content
            self.special = special
            self.normalized = normalized

    class PreTrainedTokenizerFast:
        def __init__(self, tokenizer_file: str | os.PathLike[str]):
            with open(tokenizer_file, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            base_vocab: dict[str, int] = dict(data.get("model", {}).get("vocab", {}))
            self._added_vocab: dict[str, int] = {}
            self.added_tokens_decoder: dict[int, _AddedTokenInfo] = {}
            for entry in data.get("added_tokens", []):
                tok = str(entry["content"])
                tid = int(entry["id"])
                base_vocab[tok] = tid
                self._added_vocab[tok] = tid
                self.added_tokens_decoder[tid] = _AddedTokenInfo(
                    content=tok,
                    special=bool(entry.get("special", False)),
                    normalized=bool(entry.get("normalized", True)),
                )
            self.vocab = base_vocab
            self._id_to_tok = {v: k for k, v in base_vocab.items()}

        def get_vocab(self) -> dict[str, int]:
            return dict(self.vocab)

        def get_added_vocab(self) -> dict[str, int]:
            return dict(self._added_vocab)

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            del add_special_tokens
            if text in self.vocab:
                return [self.vocab[text]]
            return [self.vocab.get(ch, 0) for ch in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(self._id_to_tok.get(i, "") for i in ids)

    class AutoConfig:
        @staticmethod
        def from_pretrained(dir_model: Any, trust_remote_code: bool = False) -> Any:
            del dir_model, trust_remote_code
            raise ValueError("Custom architecture requires config.json fallback")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(dir_model: Any, trust_remote_code: bool = False) -> Any:
            del trust_remote_code
            p = Path(dir_model)
            cfg_path = p / "tokenizer_config.json"
            if cfg_path.is_file():
                with open(cfg_path, "r", encoding="utf-8") as fp:
                    tok_cls = json.load(fp).get("tokenizer_class", "")
                if tok_cls and tok_cls not in ("PreTrainedTokenizerFast", "GPT2TokenizerFast"):
                    raise ValueError(f"Tokenizer class {tok_cls!r} is custom; use tokenizer.json fallback")
            return PreTrainedTokenizerFast(tokenizer_file=str(p / "tokenizer.json"))

    tf_mod.AutoConfig = AutoConfig  # type: ignore[attr-defined]
    tf_mod.AutoTokenizer = AutoTokenizer  # type: ignore[attr-defined]
    tf_mod.PreTrainedTokenizerFast = PreTrainedTokenizerFast  # type: ignore[attr-defined]
    return tf_mod, gpt2_mod


_REAL_TORCH, _REAL_TRANSFORMERS = _ensure_torch_and_transformers()

import torch  # noqa: E402
from conversion import ModelType, get_model_architecture, get_model_class  # noqa: E402
from conversion.minicpm import MiniCPMOTextModel, MiniCPMOVisionModel  # noqa: E402
import convert_apm  # noqa: E402
import convert_projector  # noqa: E402
import convert_token2wav  # noqa: E402
import convert_tts  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-Python Safetensors & Checkpoint Builders
# ---------------------------------------------------------------------------

# Sub-FP16 F32 sentinel: 1.0 + 2^-15 (1.000030517578125).
# In IEEE-754 FP32 this is exact; casting through FP16 rounds it to 1.0!
SUB_FP16_SENTINEL = np.float32(1.0 + 2.0**-15)
SUB_FP16_SENTINEL_ALT = np.float32(0.5 + 2.0**-16)


def _assert_sub_fp16_distinct() -> None:
    assert float(SUB_FP16_SENTINEL) != float(np.float16(SUB_FP16_SENTINEL).astype(np.float32))
    assert float(SUB_FP16_SENTINEL_ALT) != float(np.float16(SUB_FP16_SENTINEL_ALT).astype(np.float32))


_assert_sub_fp16_distinct()


def write_safetensors(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
) -> None:
    """Write a standard ``.safetensors`` file supporting ``F32``, ``F16``, and ``BF16``."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0

    for name in sorted(tensors.keys()):
        arr, dtype_tag = tensors[name]
        if dtype_tag == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dtype_tag == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif dtype_tag == "BF16":
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            u16 = (f32.view(np.uint32) >> 16).astype("<u2")
            raw = u16.tobytes()
        else:
            raise ValueError(f"Unsupported dtype_tag: {dtype_tag}")

        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_tag,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for chunk in chunks:
            fp.write(chunk)


def save_torch_checkpoint(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Save a dict of ``torch.Tensor`` objects to ``.pt`` via ``torch.save``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in arrays.items()}
    torch.save(state, str(path))


def read_gguf_kv(reader: gguf.GGUFReader, key: str) -> Any:
    field = reader.get_field(key)
    if field is None:
        return None
    return field.contents()


def get_gguf_tensors(reader: gguf.GGUFReader) -> dict[str, gguf.ReaderTensor]:
    return {t.name: t for t in reader.tensors}


def build_synthetic_minicpmo55_hf_dir(hf_dir: Path) -> dict[str, Any]:
    """Create a tiny sharded MiniCPM-o 5.5 Omni HF checkpoint in ``hf_dir``.

    Bundles all 4 sub-modules inside 2 safetensors shards + ``model.safetensors.index.json``:
      - ``llm.*`` (2-layer Qwen3.5-MoE: layer 0 GDN linear_attn, layer 1 full self_attn)
      - ``vpm.*`` + ``resampler.mlp.*`` (SigLIP + ``vit_merger`` + DownsampleMLP)
      - ``apm.*`` + ``audio_projection_layer.*`` (Whisper audio encoder + projector)
      - ``tts.*`` (Llama TTS backbone + ``projector_semantic`` + ``head_code.0`` weight_norm)
    """
    rng = np.random.default_rng(20261229)

    dims = {
        # LLM (Qwen3.5-MoE)
        "vocab_size": 64,
        "llm_hidden": 32,
        "llm_ff": 64,
        "llm_layers": 2,
        "mtp_declared_layers": 1,  # Declared > 0 without mtp.* weights to test guard!
        "llm_heads": 4,
        "llm_kv_heads": 2,
        "llm_head_dim": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_ff": 16,
        "shared_ff": 16,
        "lin_k_heads": 2,
        "lin_v_heads": 4,
        "lin_k_dim": 8,
        "lin_v_dim": 8,
        "lin_conv_k": 4,
        # Vision (SigLIP + vit_merger + resampler.mlp)
        "vis_hidden": 16,
        "vis_ff": 32,
        "vis_layers": 2,
        "vis_heads": 4,
        "vis_patch": 14,
        "vis_bucket_image_size": 980,
        "slice_scale_resolution": 448,
        "slice_max_nums": 9,
        "insert_layer_id": 1,
        "vis_num_patches": 16,
        "vis_merged_dim": 64,  # 2x2 spatial merge of vis_hidden=16 -> 64
        # Audio (Whisper APM + audio_projection_layer)
        "apm_d_model": 16,
        "apm_layers": 2,
        "apm_heads": 4,
        "apm_ff": 32,
        "apm_mels": 80,
        "apm_max_pos": 24,
        "audio_pool_step": 5,
        # TTS (Llama + weight_norm head_code + projector_semantic)
        "tts_hidden": 16,
        "tts_ff": 32,
        "tts_layers": 2,
        "tts_heads": 4,
        "tts_kv_heads": 2,
        "tts_vocab": 260,
        "tts_num_text_tokens": 64,
        "tts_num_audio_tokens": 20,  # Intentionally != tts_hidden (20 != 16) to catch transpose bugs!
        "tts_proj_mid": 24,
        "tts_audio_bos": 58,
        "tts_text_eos": 59,
    }

    def rand_f32(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32) * np.float32(0.1)

    config = {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "hidden_size": dims["llm_hidden"],
        "audio_pool_step": dims["audio_pool_step"],
        "insert_layer_id": dims["insert_layer_id"],
        "slice_config": {
            "scale_resolution": dims["slice_scale_resolution"],
            "max_slice_nums": dims["slice_max_nums"],
        },
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "vocab_size": dims["vocab_size"],
            "hidden_size": dims["llm_hidden"],
            "intermediate_size": dims["llm_ff"],
            "num_hidden_layers": dims["llm_layers"],
            "mtp_num_hidden_layers": dims["mtp_declared_layers"],
            "num_attention_heads": dims["llm_heads"],
            "num_key_value_heads": dims["llm_kv_heads"],
            "head_dim": dims["llm_head_dim"],
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-6,
            "num_experts": dims["num_experts"],
            "num_experts_per_tok": dims["num_experts_per_tok"],
            "moe_intermediate_size": dims["moe_ff"],
            "shared_expert_intermediate_size": dims["shared_ff"],
            "linear_conv_kernel_dim": dims["lin_conv_k"],
            "linear_key_head_dim": dims["lin_k_dim"],
            "linear_value_head_dim": dims["lin_v_dim"],
            "linear_num_key_heads": dims["lin_k_heads"],
            "linear_num_value_heads": dims["lin_v_heads"],
            "full_attention_interval": 2,
            "rope_parameters": {
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5,
            },
        },
        "vision_config": {
            "model_type": "siglip_vision_model",
            "hidden_size": dims["vis_hidden"],
            "intermediate_size": dims["vis_ff"],
            "num_hidden_layers": dims["vis_layers"],
            "num_attention_heads": dims["vis_heads"],
            "image_size": dims["vis_bucket_image_size"],
            "patch_size": dims["vis_patch"],
            "layer_norm_eps": 1e-6,
        },
        "audio_config": {
            "d_model": dims["apm_d_model"],
            "encoder_layers": dims["apm_layers"],
            "num_hidden_layers": dims["apm_layers"],
            "encoder_attention_heads": dims["apm_heads"],
            "encoder_ffn_dim": dims["apm_ff"],
            "num_mel_bins": dims["apm_mels"],
            "max_source_positions": dims["apm_max_pos"],
        },
        "tts_config": {
            "hidden_size": dims["tts_hidden"],
            "intermediate_size": dims["tts_ff"],
            "num_hidden_layers": dims["tts_layers"],
            "num_attention_heads": dims["tts_heads"],
            "num_key_value_heads": dims["tts_kv_heads"],
            "max_position_embeddings": 1024,
            "vocab_size": dims["tts_vocab"],
            "llm_hidden_size": dims["llm_hidden"],
            "num_text_tokens": dims["tts_num_text_tokens"],
            "num_audio_tokens": dims["tts_num_audio_tokens"],
            "audio_bos_token_id": dims["tts_audio_bos"],
            "text_eos_token_id": dims["tts_text_eos"],
            "normalize_projected_hidden": True,
            "normalize_projected_hidden_type": "l2_norm",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
        },
    }

    hf_dir.mkdir(parents=True, exist_ok=True)
    (hf_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Minimal preprocessor_config.json deliberately omitting scale_resolution & max_slice_nums
    # to test MiniCPMOVisionModel's slice_config fallback and norm_mean/norm_std fallback.
    (hf_dir / "preprocessor_config.json").write_text(
        json.dumps({"norm_mean": [0.5, 0.5, 0.5], "norm_std": [0.5, 0.5, 0.5]}, indent=2),
        encoding="utf-8",
    )

    # Synthetic BPE tokenizer.json + tokenizer_config.json compatible with both
    # HuggingFace's Rust `tokenizers` crate (strict serde schema, unk_token, merged
    # tokens present in vocab) and the lightweight fallback shim.
    base_vocab: dict[str, int] = {"<unk>": 0}
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    for idx in range(1, 58):
        base_vocab[alphabet[idx - 1]] = idx
    base_vocab["ab"] = 58
    base_vocab["cd"] = 59

    def _added_tok(tid: int, content: str) -> dict[str, Any]:
        return {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }

    added_tokens = [
        _added_tok(60, "<|endoftext|>"),
        _added_tok(61, "<|im_start|>"),
        _added_tok(62, "<|im_end|>"),
        _added_tok(63, "<|audio_start|>"),
    ]
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": base_vocab,
            "merges": ["a b", "c d"],
        },
    }
    (hf_dir / "tokenizer.json").write_text(json.dumps(tokenizer_json, indent=2), encoding="utf-8")
    (hf_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "MiniCPMOTokenizerFast",
                "bos_token": "<|im_start|>",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "pretokenize_regex": MiniCPMOTextModel._QWEN35_PRETOKENIZE_REGEX,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    shard1: dict[str, tuple[np.ndarray, str]] = {}
    shard2: dict[str, tuple[np.ndarray, str]] = {}

    # Sentinels for F32-without-FP16-truncation verification across all converters
    f32_vec_h = np.full((dims["llm_hidden"],), SUB_FP16_SENTINEL, dtype=np.float32)
    f32_vec_vis = np.full((dims["vis_hidden"],), SUB_FP16_SENTINEL, dtype=np.float32)
    f32_vec_apm = np.full((dims["apm_d_model"],), SUB_FP16_SENTINEL, dtype=np.float32)
    f32_vec_tts = np.full((dims["tts_hidden"],), SUB_FP16_SENTINEL, dtype=np.float32)

    # --- 1) LLM tensors (`llm.*`) ---
    H = dims["llm_hidden"]
    shard1["llm.model.embed_tokens.weight"] = (rand_f32(dims["vocab_size"], H), "BF16")
    shard1["llm.model.norm.weight"] = (np.full((H,), SUB_FP16_SENTINEL_ALT, dtype=np.float32), "F32")
    shard1["llm.lm_head.weight"] = (rand_f32(dims["vocab_size"], H), "BF16")

    # Layer 0: GDN linear attention + MoE FFN
    q_lin = dims["lin_k_heads"] * dims["lin_k_dim"]
    v_lin = dims["lin_v_heads"] * dims["lin_v_dim"]
    qkv_lin = 2 * q_lin + v_lin
    shard1["llm.model.layers.0.input_layernorm.weight"] = (f32_vec_h.copy(), "F32")
    shard1["llm.model.layers.0.linear_attn.in_proj_qkv.weight"] = (rand_f32(qkv_lin, H), "BF16")
    shard1["llm.model.layers.0.linear_attn.in_proj_z.weight"] = (rand_f32(v_lin, H), "BF16")
    shard1["llm.model.layers.0.linear_attn.in_proj_a.weight"] = (rand_f32(dims["lin_v_heads"], H), "BF16")
    shard1["llm.model.layers.0.linear_attn.in_proj_b.weight"] = (rand_f32(dims["lin_v_heads"], H), "BF16")
    shard1["llm.model.layers.0.linear_attn.A_log"] = (np.linspace(0.1, 0.4, dims["lin_v_heads"], dtype=np.float32), "F32")
    shard1["llm.model.layers.0.linear_attn.dt_bias"] = (
        np.full((dims["lin_v_heads"],), SUB_FP16_SENTINEL, dtype=np.float32),
        "F32",
    )
    shard1["llm.model.layers.0.linear_attn.conv1d.weight"] = (rand_f32(qkv_lin, 1, dims["lin_conv_k"]), "F32")
    shard1["llm.model.layers.0.linear_attn.norm.weight"] = (
        np.full((dims["lin_v_dim"],), SUB_FP16_SENTINEL, dtype=np.float32),
        "F32",
    )
    shard1["llm.model.layers.0.linear_attn.out_proj.weight"] = (rand_f32(H, v_lin), "BF16")

    # Layer 1: Full attention + MoE FFN
    q_full = dims["llm_heads"] * dims["llm_head_dim"] * 2  # gated Q in Qwen3.5
    kv_full = dims["llm_kv_heads"] * dims["llm_head_dim"]
    shard1["llm.model.layers.1.input_layernorm.weight"] = (f32_vec_h.copy(), "F32")
    shard1["llm.model.layers.1.self_attn.q_proj.weight"] = (rand_f32(q_full, H), "BF16")
    shard1["llm.model.layers.1.self_attn.k_proj.weight"] = (rand_f32(kv_full, H), "BF16")
    shard1["llm.model.layers.1.self_attn.v_proj.weight"] = (rand_f32(kv_full, H), "BF16")
    shard1["llm.model.layers.1.self_attn.o_proj.weight"] = (rand_f32(H, dims["llm_heads"] * dims["llm_head_dim"]), "BF16")
    shard1["llm.model.layers.1.self_attn.q_norm.weight"] = (
        np.full((dims["llm_head_dim"],), SUB_FP16_SENTINEL, dtype=np.float32),
        "F32",
    )
    shard1["llm.model.layers.1.self_attn.k_norm.weight"] = (
        np.full((dims["llm_head_dim"],), SUB_FP16_SENTINEL, dtype=np.float32),
        "F32",
    )

    # MoE FFN for layers 0 & 1
    E, MFF, SFF = dims["num_experts"], dims["moe_ff"], dims["shared_ff"]
    for bid in range(dims["llm_layers"]):
        p = f"llm.model.layers.{bid}"
        shard1[f"{p}.post_attention_layernorm.weight"] = (f32_vec_h.copy(), "F32")
        router_w = np.full((E, H), SUB_FP16_SENTINEL, dtype=np.float32)
        shard1[f"{p}.mlp.gate.weight"] = (router_w, "F32")
        shard1[f"{p}.mlp.experts.gate_up_proj"] = (rand_f32(E, 2 * MFF, H), "BF16")
        shard1[f"{p}.mlp.experts.down_proj"] = (rand_f32(E, H, MFF), "BF16")
        shard1[f"{p}.mlp.shared_expert_gate.weight"] = (np.full((1, H), SUB_FP16_SENTINEL, dtype=np.float32), "F32")
        shard1[f"{p}.mlp.shared_expert.gate_proj.weight"] = (rand_f32(SFF, H), "BF16")
        shard1[f"{p}.mlp.shared_expert.up_proj.weight"] = (rand_f32(SFF, H), "BF16")
        shard1[f"{p}.mlp.shared_expert.down_proj.weight"] = (rand_f32(H, SFF), "BF16")

    # --- 2) Vision tower (`vpm.*` + `resampler.mlp.*`) ---
    VH, VFF, VP = dims["vis_hidden"], dims["vis_ff"], dims["vis_patch"]
    VM = dims["vis_merged_dim"]
    vis_pos = np.full((dims["vis_num_patches"], VH), SUB_FP16_SENTINEL, dtype=np.float32)
    shard1["vpm.embeddings.patch_embedding.weight"] = (rand_f32(VH, 3, VP, VP), "BF16")
    shard1["vpm.embeddings.patch_embedding.bias"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.embeddings.position_embedding.weight"] = (vis_pos, "F32")
    for lidx in range(dims["vis_layers"]):
        vp = f"vpm.encoder.layers.{lidx}"
        shard1[f"{vp}.layer_norm1.weight"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.layer_norm1.bias"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.self_attn.q_proj.weight"] = (rand_f32(VH, VH), "BF16")
        shard1[f"{vp}.self_attn.q_proj.bias"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.self_attn.k_proj.weight"] = (rand_f32(VH, VH), "BF16")
        shard1[f"{vp}.self_attn.k_proj.bias"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.self_attn.v_proj.weight"] = (rand_f32(VH, VH), "BF16")
        shard1[f"{vp}.self_attn.v_proj.bias"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.self_attn.out_proj.weight"] = (rand_f32(VH, VH), "BF16")
        shard1[f"{vp}.self_attn.out_proj.bias"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.layer_norm2.weight"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.layer_norm2.bias"] = (f32_vec_vis.copy(), "F32")
        shard1[f"{vp}.mlp.fc1.weight"] = (rand_f32(VFF, VH), "BF16")
        shard1[f"{vp}.mlp.fc1.bias"] = (np.zeros((VFF,), dtype=np.float32), "F32")
        shard1[f"{vp}.mlp.fc2.weight"] = (rand_f32(VH, VFF), "BF16")
        shard1[f"{vp}.mlp.fc2.bias"] = (f32_vec_vis.copy(), "F32")

    shard1["vpm.post_layernorm.weight"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.post_layernorm.bias"] = (f32_vec_vis.copy(), "F32")

    # vit_merger (retained in 16x mode, dropped in 4x mode)
    shard1["vpm.vit_merger.layer_norm1.weight"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.vit_merger.layer_norm1.bias"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.vit_merger.self_attn.q_proj.weight"] = (rand_f32(VH, VH), "BF16")
    shard1["vpm.vit_merger.self_attn.q_proj.bias"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.vit_merger.self_attn.k_proj.weight"] = (rand_f32(VH, VH), "BF16")
    shard1["vpm.vit_merger.self_attn.k_proj.bias"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.vit_merger.self_attn.v_proj.weight"] = (rand_f32(VH, VH), "BF16")
    shard1["vpm.vit_merger.self_attn.v_proj.bias"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.vit_merger.self_attn.out_proj.weight"] = (rand_f32(VH, VH), "BF16")
    shard1["vpm.vit_merger.self_attn.out_proj.bias"] = (f32_vec_vis.copy(), "F32")
    shard1["vpm.vit_merger.pre_norm.weight"] = (np.full((VM,), SUB_FP16_SENTINEL, dtype=np.float32), "F32")
    shard1["vpm.vit_merger.pre_norm.bias"] = (np.full((VM,), SUB_FP16_SENTINEL, dtype=np.float32), "F32")
    shard1["vpm.vit_merger.linear_1.weight"] = (rand_f32(VM, VM), "BF16")
    shard1["vpm.vit_merger.linear_1.bias"] = (np.zeros((VM,), dtype=np.float32), "F32")
    shard1["vpm.vit_merger.linear_2.weight"] = (rand_f32(VH, VM), "BF16")
    shard1["vpm.vit_merger.linear_2.bias"] = (f32_vec_vis.copy(), "F32")

    # Final vision merger (`resampler.mlp.0.*` -> `model.merger.mlp.0.*` -> `mm.*`)
    shard2["resampler.mlp.0.pre_norm.weight"] = (np.full((VM,), SUB_FP16_SENTINEL, dtype=np.float32), "F32")
    shard2["resampler.mlp.0.pre_norm.bias"] = (np.full((VM,), SUB_FP16_SENTINEL, dtype=np.float32), "F32")
    shard2["resampler.mlp.0.linear_1.weight"] = (rand_f32(H, VM), "BF16")
    shard2["resampler.mlp.0.linear_1.bias"] = (f32_vec_h.copy(), "F32")
    shard2["resampler.mlp.0.linear_2.weight"] = (rand_f32(H, H), "BF16")
    shard2["resampler.mlp.0.linear_2.bias"] = (f32_vec_h.copy(), "F32")

    # --- 3) Audio encoder (`apm.*` + `audio_projection_layer.*`) split across shard1 & shard2 ---
    AD, AFF = dims["apm_d_model"], dims["apm_ff"]
    apm_pos_emb = np.full((dims["apm_max_pos"], AD), SUB_FP16_SENTINEL, dtype=np.float32)
    apm_conv1_bias = np.full((AD,), SUB_FP16_SENTINEL, dtype=np.float32)
    apm_conv2_bias = np.full((AD,), SUB_FP16_SENTINEL_ALT, dtype=np.float32)

    shard1["apm.conv1.weight"] = (rand_f32(AD, dims["apm_mels"], 3), "BF16")
    shard1["apm.conv1.bias"] = (apm_conv1_bias, "F32")
    shard1["apm.conv2.weight"] = (rand_f32(AD, AD, 3), "BF16")
    shard1["apm.conv2.bias"] = (apm_conv2_bias, "F32")
    shard1["apm.embed_positions.weight"] = (apm_pos_emb, "F32")
    for al in range(dims["apm_layers"]):
        ap = f"apm.layers.{al}"
        dst = shard1 if al == 0 else shard2
        dst[f"{ap}.self_attn_layer_norm.weight"] = (f32_vec_apm.copy(), "F32")
        dst[f"{ap}.self_attn_layer_norm.bias"] = (f32_vec_apm.copy(), "F32")
        dst[f"{ap}.self_attn.q_proj.weight"] = (rand_f32(AD, AD), "BF16")
        dst[f"{ap}.self_attn.q_proj.bias"] = (f32_vec_apm.copy(), "F32")
        dst[f"{ap}.self_attn.k_proj.weight"] = (rand_f32(AD, AD), "BF16")
        dst[f"{ap}.self_attn.v_proj.weight"] = (rand_f32(AD, AD), "BF16")
        dst[f"{ap}.self_attn.v_proj.bias"] = (f32_vec_apm.copy(), "F32")
        dst[f"{ap}.self_attn.out_proj.weight"] = (rand_f32(AD, AD), "BF16")
        dst[f"{ap}.self_attn.out_proj.bias"] = (f32_vec_apm.copy(), "F32")
        dst[f"{ap}.final_layer_norm.weight"] = (f32_vec_apm.copy(), "F32")
        dst[f"{ap}.final_layer_norm.bias"] = (f32_vec_apm.copy(), "F32")
        dst[f"{ap}.fc1.weight"] = (rand_f32(AFF, AD), "BF16")
        dst[f"{ap}.fc1.bias"] = (np.full((AFF,), SUB_FP16_SENTINEL, dtype=np.float32), "F32")
        dst[f"{ap}.fc2.weight"] = (rand_f32(AD, AFF), "BF16")
        dst[f"{ap}.fc2.bias"] = (f32_vec_apm.copy(), "F32")

    shard2["apm.layer_norm.weight"] = (f32_vec_apm.copy(), "F32")
    shard2["apm.layer_norm.bias"] = (f32_vec_apm.copy(), "F32")
    shard2["audio_projection_layer.linear1.weight"] = (rand_f32(H, AD), "BF16")
    shard2["audio_projection_layer.linear1.bias"] = (f32_vec_h.copy(), "F32")
    shard2["audio_projection_layer.linear2.weight"] = (rand_f32(H, H), "BF16")
    shard2["audio_projection_layer.linear2.bias"] = (f32_vec_h.copy(), "F32")

    # --- 4) TTS (`tts.*`) with cross-shard weight_norm head_code.0 ---
    TH, TFF = dims["tts_hidden"], dims["tts_ff"]
    THD = TH // dims["tts_heads"]
    TKV = dims["tts_kv_heads"] * THD
    NAUD = dims["tts_num_audio_tokens"]
    PMID = dims["tts_proj_mid"]

    tts_q0_orig = np.arange(TH * TH, dtype=np.float32).reshape(TH, TH) * np.float32(0.01)
    tts_q0_bias_orig = np.full((TH,), SUB_FP16_SENTINEL, dtype=np.float32) + (
        np.arange(TH, dtype=np.float32) * np.float32(1e-3)
    )

    shard2["tts.model.embed_tokens.weight"] = (rand_f32(dims["tts_vocab"], TH), "BF16")
    shard2["tts.model.norm.weight"] = (f32_vec_tts.copy(), "F32")
    shard2["tts.lm_head.weight"] = (rand_f32(dims["tts_vocab"], TH), "BF16")
    for tl in range(dims["tts_layers"]):
        tp = f"tts.model.layers.{tl}"
        shard2[f"{tp}.input_layernorm.weight"] = (f32_vec_tts.copy(), "F32")
        shard2[f"{tp}.post_attention_layernorm.weight"] = (f32_vec_tts.copy(), "F32")
        q_w = tts_q0_orig if tl == 0 else rand_f32(TH, TH)
        q_b = tts_q0_bias_orig if tl == 0 else f32_vec_tts.copy()
        shard2[f"{tp}.self_attn.q_proj.weight"] = (q_w, "F32" if tl == 0 else "BF16")
        shard2[f"{tp}.self_attn.q_proj.bias"] = (q_b, "F32")
        shard2[f"{tp}.self_attn.k_proj.weight"] = (rand_f32(TKV, TH), "BF16")
        shard2[f"{tp}.self_attn.v_proj.weight"] = (rand_f32(TKV, TH), "BF16")
        shard2[f"{tp}.self_attn.o_proj.weight"] = (rand_f32(TH, TH), "BF16")
        shard2[f"{tp}.mlp.gate_proj.weight"] = (rand_f32(TFF, TH), "BF16")
        shard2[f"{tp}.mlp.up_proj.weight"] = (rand_f32(TFF, TH), "BF16")
        shard2[f"{tp}.mlp.down_proj.weight"] = (rand_f32(TH, TFF), "BF16")

    shard2["tts.emb_code.0.weight"] = (rand_f32(NAUD, TH), "BF16")
    shard2["tts.emb_text.weight"] = (rand_f32(dims["tts_num_text_tokens"], TH), "BF16")

    # Put original0 in shard1 and original1 in shard2 to exercise cross-shard weight_norm pairing!
    wn_g = np.linspace(0.5, 2.4, NAUD, dtype=np.float32).reshape(NAUD, 1) + np.float32(2.0**-15)
    wn_v = (
        np.arange(1, NAUD * TH + 1, dtype=np.float32).reshape(NAUD, TH) * np.float32(0.03)
        + SUB_FP16_SENTINEL_ALT
    )
    shard1["tts.head_code.0.parametrizations.weight.original0"] = (wn_g, "F32")
    shard2["tts.head_code.0.parametrizations.weight.original1"] = (wn_v, "F32")

    # projector_semantic (used by both convert_tts.py and convert_projector.py)
    proj_l1_w = rand_f32(PMID, H)
    proj_l1_w[0, 0] = SUB_FP16_SENTINEL
    proj_l1_b = np.full((PMID,), SUB_FP16_SENTINEL, dtype=np.float32)
    proj_l2_w = rand_f32(TH, PMID)
    proj_l2_w[0, 0] = SUB_FP16_SENTINEL_ALT
    proj_l2_b = np.full((TH,), SUB_FP16_SENTINEL_ALT, dtype=np.float32)
    proj_norm_w = np.full((TH,), SUB_FP16_SENTINEL, dtype=np.float32)
    proj_norm_b = np.full((TH,), SUB_FP16_SENTINEL_ALT, dtype=np.float32)

    shard2["tts.projector_semantic.linear1.weight"] = (proj_l1_w, "F32")
    shard2["tts.projector_semantic.linear1.bias"] = (proj_l1_b, "F32")
    shard2["tts.projector_semantic.linear2.weight"] = (proj_l2_w, "F32")
    shard2["tts.projector_semantic.linear2.bias"] = (proj_l2_b, "F32")
    shard2["tts.projector_semantic_norm.weight"] = (proj_norm_w, "F32")
    shard2["tts.projector_semantic_norm.bias"] = (proj_norm_b, "F32")

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"
    write_safetensors(hf_dir / shard1_name, shard1)
    write_safetensors(hf_dir / shard2_name, shard2)

    weight_map: dict[str, str] = {}
    for k in sorted(shard1.keys()):
        weight_map[k] = shard1_name
    for k in sorted(shard2.keys()):
        weight_map[k] = shard2_name

    (hf_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    expected_wn = (
        wn_g.astype(np.float64)
        * wn_v.astype(np.float64)
        / (np.linalg.norm(wn_v.astype(np.float64), axis=1, keepdims=True) + 1e-12)
    ).astype(np.float32)

    return {
        "dims": dims,
        "wn_g": wn_g,
        "wn_v": wn_v,
        "expected_head_code_w": expected_wn,
        "tts_q0_orig": tts_q0_orig,
        "tts_q0_bias_orig": tts_q0_bias_orig,
        "proj_l1_w": proj_l1_w,
        "proj_l1_b": proj_l1_b,
        "proj_l2_w": proj_l2_w,
        "proj_l2_b": proj_l2_b,
        "proj_norm_w": proj_norm_w,
        "proj_norm_b": proj_norm_b,
        "apm_conv1_bias": apm_conv1_bias,
        "apm_conv2_bias": apm_conv2_bias,
        "apm_pos_emb": apm_pos_emb,
        "vis_pos_emb": vis_pos,
    }


def build_synthetic_token2wav_assets(hf_dir: Path) -> dict[str, Any]:
    """Create tiny synthetic ``assets/token2wav_causal_vocoder/`` checkpoints."""
    rng = np.random.default_rng(5502026)
    asset_dir = hf_dir / "assets" / "token2wav_causal_vocoder"
    asset_dir.mkdir(parents=True, exist_ok=True)

    (asset_dir / "config.yaml").write_text(
        "sample_rate: 24000\n"
        "in_channels: 80\n"
        "base_channels: 16\n"
        "nb_harmonics: 8\n"
        "n_fft: 16\n"
        "hop_len: 4\n"
        "conv_pre_look_right: 4\n"
        "lrelu_slope: 0.1\n"
        "audio_limit: 0.99\n",
        encoding="utf-8",
    )

    def r32(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * np.float32(0.05)) + SUB_FP16_SENTINEL_ALT

    # 1) flow.pt (1 encoder block, 1 up_encoder block, 1 DiT block, flow_extra, + skipped pos_enc.pe)
    C = 8
    MEL = 80
    SPK = 192
    VOCAB = 24
    DIT_H = 16
    DIT_IN = 32

    flow_sd: dict[str, np.ndarray] = {
        # Skipped sinusoidal PE buffer
        "encoder.embed.pos_enc.pe": r32(1, 32, C),
        # Encoder top-level
        "encoder.embed.out.0.weight": r32(C, C),
        "encoder.embed.out.0.bias": np.full((C,), SUB_FP16_SENTINEL, dtype=np.float32),
        "encoder.embed.out.1.weight": r32(C),
        "encoder.embed.out.1.bias": r32(C),
        # K=4 -> pre_lookahead_len = 4 - 1 = 3
        "encoder.pre_lookahead_layer.conv1.weight": r32(C, C, 4),
        "encoder.pre_lookahead_layer.conv1.bias": r32(C),
        "encoder.pre_lookahead_layer.conv2.weight": r32(C, C, 3),
        "encoder.pre_lookahead_layer.conv2.bias": r32(C),
        "encoder.up_layer.conv.weight": r32(C, C, 5),
        "encoder.up_layer.conv.bias": r32(C),
        "encoder.up_embed.out.0.weight": r32(C, C),
        "encoder.up_embed.out.0.bias": r32(C),
        "encoder.up_embed.out.1.weight": r32(C),
        "encoder.up_embed.out.1.bias": r32(C),
        "encoder.after_norm.weight": r32(C),
        "encoder.after_norm.bias": r32(C),
    }
    for prefix in ("encoder.encoders.0", "encoder.up_encoders.0"):
        flow_sd.update(
            {
                f"{prefix}.norm_ff.weight": r32(C),
                f"{prefix}.norm_ff.bias": r32(C),
                f"{prefix}.norm_mha.weight": r32(C),
                f"{prefix}.norm_mha.bias": r32(C),
                f"{prefix}.self_attn.linear_q.weight": r32(C, C),
                f"{prefix}.self_attn.linear_q.bias": r32(C),
                f"{prefix}.self_attn.linear_k.weight": r32(C, C),
                f"{prefix}.self_attn.linear_k.bias": r32(C),
                f"{prefix}.self_attn.linear_v.weight": r32(C, C),
                f"{prefix}.self_attn.linear_v.bias": r32(C),
                f"{prefix}.self_attn.linear_out.weight": r32(C, C),
                f"{prefix}.self_attn.linear_out.bias": r32(C),
                f"{prefix}.self_attn.linear_pos.weight": r32(C, C),
                f"{prefix}.self_attn.pos_bias_u": r32(2, C // 2),
                f"{prefix}.self_attn.pos_bias_v": r32(2, C // 2),
                f"{prefix}.feed_forward.w_1.weight": r32(C * 2, C),
                f"{prefix}.feed_forward.w_1.bias": r32(C * 2),
                f"{prefix}.feed_forward.w_2.weight": r32(C, C * 2),
                f"{prefix}.feed_forward.w_2.bias": r32(C),
            }
        )

    # DiT (`decoder.estimator.*`)
    flow_sd.update(
        {
            "decoder.estimator.t_embedder.mlp.0.weight": r32(DIT_H, DIT_H),
            "decoder.estimator.t_embedder.mlp.0.bias": r32(DIT_H),
            "decoder.estimator.t_embedder.mlp.2.weight": r32(DIT_H, DIT_H),
            "decoder.estimator.t_embedder.mlp.2.bias": r32(DIT_H),
            "decoder.estimator.in_proj.weight": r32(DIT_H, DIT_IN),
            "decoder.estimator.in_proj.bias": np.full((DIT_H,), SUB_FP16_SENTINEL, dtype=np.float32),
            "decoder.estimator.final_layer.adaLN_modulation.1.weight": r32(DIT_H * 2, DIT_H),
            "decoder.estimator.final_layer.adaLN_modulation.1.bias": r32(DIT_H * 2),
            "decoder.estimator.final_layer.linear.weight": r32(MEL, DIT_H),
            "decoder.estimator.final_layer.linear.bias": r32(MEL),
        }
    )
    bp = "decoder.estimator.blocks.0"
    flow_sd.update(
        {
            f"{bp}.adaLN_modulation.1.weight": r32(DIT_H * 6, DIT_H),
            f"{bp}.adaLN_modulation.1.bias": r32(DIT_H * 6),
            f"{bp}.attn.to_q.weight": r32(DIT_H, DIT_H),
            f"{bp}.attn.to_q.bias": r32(DIT_H),
            f"{bp}.attn.to_k.weight": r32(DIT_H, DIT_H),
            f"{bp}.attn.to_k.bias": r32(DIT_H),
            f"{bp}.attn.to_v.weight": r32(DIT_H, DIT_H),
            f"{bp}.attn.to_v.bias": r32(DIT_H),
            f"{bp}.attn.q_norm.weight": r32(DIT_H // 2),
            f"{bp}.attn.q_norm.bias": r32(DIT_H // 2),
            f"{bp}.attn.k_norm.weight": r32(DIT_H // 2),
            f"{bp}.attn.k_norm.bias": r32(DIT_H // 2),
            f"{bp}.attn.proj.weight": r32(DIT_H, DIT_H),
            f"{bp}.attn.proj.bias": r32(DIT_H),
            f"{bp}.conv.block.1.weight": r32(DIT_H, DIT_H, 1),
            f"{bp}.conv.block.1.bias": r32(DIT_H),
            f"{bp}.conv.block.3.weight": r32(DIT_H, 1, 3),
            f"{bp}.conv.block.3.bias": r32(DIT_H),
            f"{bp}.conv.block.6.weight": r32(DIT_H, DIT_H, 1),
            f"{bp}.conv.block.6.bias": r32(DIT_H),
            f"{bp}.mlp.fc1.weight": r32(DIT_H * 2, DIT_H),
            f"{bp}.mlp.fc1.bias": r32(DIT_H * 2),
            f"{bp}.mlp.fc2.weight": r32(DIT_H, DIT_H * 2),
            f"{bp}.mlp.fc2.bias": r32(DIT_H),
        }
    )

    # Flow extra
    flow_sd.update(
        {
            "input_embedding.weight": np.full((VOCAB, C), SUB_FP16_SENTINEL, dtype=np.float32),
            "spk_embed_affine_layer.weight": r32(MEL, SPK),
            "spk_embed_affine_layer.bias": r32(MEL),
            "encoder_proj.weight": r32(MEL, C),
            "encoder_proj.bias": r32(MEL),
        }
    )
    save_torch_checkpoint(asset_dir / "flow.pt", flow_sd)

    # 2) Build both CausalHiFT (hift.pt) and legacy non-causal HiFT (hift_original.pt)
    # Matching C++ auto-detection contracts in token2wav-impl.cpp:6113-6118:
    #   - CausalHiFT: conv_pre K=5, ups.0 Conv1d [Cout=8, Cin=16, K=16] (Cout < Cin), f0.condnet.0 K=4
    #   - LegacyHiFT: conv_pre K=7, ups.0 ConvTranspose1d [Cin=16, Cout=8, K=16] (Cin > Cout), f0.condnet.0 K=3
    def _make_hift_sd(is_causal: bool) -> tuple[dict[str, np.ndarray], np.ndarray]:
        sd: dict[str, np.ndarray] = {}
        req_keys = convert_token2wav._expected_hift_keys()

        conv_pre_k = 5 if is_causal else 7
        f0_k0 = 4 if is_causal else 3
        up0_shape = (8, 16, 16) if is_causal else (16, 8, 16)

        g_conv_pre = np.linspace(0.7, 1.5, 16, dtype=np.float32).reshape(16, 1, 1)
        v_conv_pre = r32(16, 80, conv_pre_k)
        expected_conv_pre = convert_token2wav.fold_weight_norm(g_conv_pre, v_conv_pre)

        for key in sorted(req_keys):
            if key == "conv_pre.weight":
                # New parametrizations weight_norm format
                sd["conv_pre.parametrizations.weight.original0"] = g_conv_pre
                sd["conv_pre.parametrizations.weight.original1"] = v_conv_pre
            elif key == "ups.0.weight":
                # Legacy weight_g / weight_v format
                d0 = up0_shape[0]
                sd["ups.0.weight_g"] = np.linspace(0.8, 1.2, d0, dtype=np.float32).reshape(d0, 1, 1)
                sd["ups.0.weight_v"] = r32(*up0_shape)
            elif key == "f0_predictor.condnet.0.weight":
                sd[key] = r32(8, 80, f0_k0)
            elif key == "conv_post.weight":
                sd[key] = r32(18, 4, 7)
            elif key == "conv_post.bias":
                sd[key] = np.full((18,), SUB_FP16_SENTINEL, dtype=np.float32)
            elif key.endswith(".alpha"):
                sd[key] = r32(1, 4, 1)
            elif key.endswith(".bias"):
                sd[key] = r32(8)
            elif "l_linear.weight" in key or "classifier.weight" in key:
                sd[key] = r32(1, 8)
            else:
                sd[key] = r32(8, 8, 3)

        return sd, expected_conv_pre

    causal_sd, expected_causal_conv_pre = _make_hift_sd(is_causal=True)
    legacy_sd, expected_legacy_conv_pre = _make_hift_sd(is_causal=False)
    save_torch_checkpoint(asset_dir / "hift.pt", causal_sd)
    save_torch_checkpoint(asset_dir / "hift_original.pt", legacy_sd)

    return {
        "asset_dir": asset_dir,
        "vocab": VOCAB,
        "enc_dim": C,
        "mel_dim": MEL,
        "spk_dim": SPK,
        "dit_hidden": DIT_H,
        "dit_in": DIT_IN,
        "expected_causal_conv_pre": expected_causal_conv_pre,
        "expected_legacy_conv_pre": expected_legacy_conv_pre,
    }


# ---------------------------------------------------------------------------
# Regression Test Suite
# ---------------------------------------------------------------------------


class TestMiniCPMO55ConverterPipeline(unittest.TestCase):
    """End-to-end GGUF conversion regression tests for MiniCPM-o 5.5."""

    tmpdir_obj: tempfile.TemporaryDirectory[str]
    work_dir: Path
    hf_dir: Path
    out_dir: Path
    hf_fixture: dict[str, Any]
    t2w_fixture: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        logging.getLogger("hf-to-gguf").setLevel(logging.ERROR)
        logging.getLogger("gguf").setLevel(logging.ERROR)
        cls.tmpdir_obj = tempfile.TemporaryDirectory(prefix="test_minicpmo55_conv_")
        cls.work_dir = Path(cls.tmpdir_obj.name)
        cls.hf_dir = cls.work_dir / "synthetic_minicpmo55_hf"
        cls.out_dir = cls.work_dir / "gguf_out"
        cls.out_dir.mkdir(parents=True, exist_ok=True)
        cls.hf_fixture = build_synthetic_minicpmo55_hf_dir(cls.hf_dir)
        cls.t2w_fixture = build_synthetic_token2wav_assets(cls.hf_dir)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmpdir_obj.cleanup()

    def _assert_no_fp16_truncation(self, tensor: gguf.ReaderTensor, expected_f32: np.ndarray) -> None:
        """Verify tensor is stored as true F32 and preserves sub-FP16 mantissa bits."""
        self.assertEqual(
            tensor.tensor_type,
            gguf.GGMLQuantizationType.F32,
            f"Expected {tensor.name} to be F32, got {tensor.tensor_type.name}",
        )
        actual = np.asarray(tensor.data, dtype=np.float32).reshape(expected_f32.shape)
        fp16_truncated = expected_f32.astype(np.float16).astype(np.float32)
        self.assertFalse(
            np.array_equal(expected_f32, fp16_truncated),
            f"Test sentinel for {tensor.name} must differ under FP16 truncation",
        )
        np.testing.assert_allclose(actual, expected_f32, rtol=0.0, atol=1e-7)
        self.assertFalse(
            np.allclose(actual, fp16_truncated, rtol=0.0, atol=1e-6),
            f"{tensor.name} suffered FP16-before-FP32 precision truncation!",
        )

    def test_01_minicpmo_text_model_moe_missing_mtp_and_precision(self) -> None:
        dims = self.hf_fixture["dims"]
        with open(self.hf_dir / "config.json", "r", encoding="utf-8") as fp:
            hparams = json.load(fp)

        self.assertEqual(get_model_architecture(hparams, ModelType.TEXT), "MiniCPMO")
        self.assertIs(get_model_class("MiniCPMO", mmproj=False), MiniCPMOTextModel)

        # Arch resolution: MoE vs dense Qwen3.5 fallback
        self.assertEqual(MiniCPMOTextModel._resolve_model_arch(hparams), gguf.MODEL_ARCH.QWEN35MOE)
        dense_hparams = {"architectures": ["MiniCPMO"], "text_config": {"model_type": "qwen3_5_text", "num_experts": 0}}
        self.assertEqual(MiniCPMOTextModel._resolve_model_arch(dense_hparams), gguf.MODEL_ARCH.QWEN35)

        # Requesting --mtp export when config declares mtp_num_hidden_layers > 0 without mtp.* weights must fail cleanly
        MiniCPMOTextModel.mtp_only = True
        MiniCPMOTextModel.no_mtp = False
        try:
            with self.assertRaisesRegex(ValueError, "no MTP tensors were found"):
                MiniCPMOTextModel(
                    dir_model=self.hf_dir,
                    ftype=gguf.LlamaFileType.MOSTLY_F16,
                    fname_out=self.out_dir / "unused_mtp.gguf",
                )
        finally:
            MiniCPMOTextModel.mtp_only = False
            MiniCPMOTextModel.no_mtp = False

        llm_gguf = self.out_dir / "model-f16.gguf"
        model = MiniCPMOTextModel(
            dir_model=self.hf_dir,
            ftype=gguf.LlamaFileType.MOSTLY_F16,
            fname_out=llm_gguf,
        )
        model.write()
        self.assertTrue(llm_gguf.is_file())

        reader = gguf.GGUFReader(str(llm_gguf))
        self.assertEqual(read_gguf_kv(reader, "general.architecture"), "qwen35moe")
        # Must NOT inflate block_count from 2 -> 3 despite mtp_num_hidden_layers=1 without mtp.* weights
        self.assertEqual(read_gguf_kv(reader, "qwen35moe.block_count"), dims["llm_layers"])
        self.assertIsNone(read_gguf_kv(reader, "qwen35moe.nextn_predict_layers"))
        self.assertEqual(read_gguf_kv(reader, "qwen35moe.embedding_length"), dims["llm_hidden"])
        self.assertEqual(read_gguf_kv(reader, "qwen35moe.expert_count"), dims["num_experts"])
        self.assertEqual(read_gguf_kv(reader, "qwen35moe.expert_used_count"), dims["num_experts_per_tok"])
        self.assertEqual(read_gguf_kv(reader, "qwen35moe.expert_feed_forward_length"), dims["moe_ff"])
        self.assertEqual(read_gguf_kv(reader, "qwen35moe.expert_shared_feed_forward_length"), dims["shared_ff"])
        self.assertEqual(
            read_gguf_kv(reader, "qwen35moe.rope.dimension_count"),
            int(dims["llm_head_dim"] * 0.5),
        )
        self.assertEqual(read_gguf_kv(reader, "qwen35moe.rope.dimension_sections"), [11, 11, 10, 0])
        self.assertEqual(read_gguf_kv(reader, "tokenizer.ggml.model"), "gpt2")
        self.assertEqual(read_gguf_kv(reader, "tokenizer.ggml.pre"), "qwen35")
        self.assertEqual(len(read_gguf_kv(reader, "tokenizer.ggml.tokens")), dims["vocab_size"])

        tensors = get_gguf_tensors(reader)
        H, E, MFF = dims["llm_hidden"], dims["num_experts"], dims["moe_ff"]
        self.assertEqual(tuple(int(x) for x in tensors["token_embd.weight"].shape), (H, dims["vocab_size"]))
        self.assertEqual(tuple(int(x) for x in tensors["output.weight"].shape), (H, dims["vocab_size"]))
        self.assertEqual(tuple(int(x) for x in tensors["blk.0.ffn_gate_exps.weight"].shape), (H, MFF, E))
        self.assertEqual(tuple(int(x) for x in tensors["blk.0.ffn_up_exps.weight"].shape), (H, MFF, E))
        self.assertEqual(tuple(int(x) for x in tensors["blk.0.ffn_down_exps.weight"].shape), (MFF, H, E))
        self.assertIn("blk.0.ssm_a", tensors)
        self.assertIn("blk.0.ssm_dt.bias", tensors)
        self.assertIn("blk.0.ssm_conv1d.weight", tensors)
        self.assertIn("blk.1.attn_q.weight", tensors)

        # Ensure zero multimodal or MTP tensor leaks
        for tname in tensors:
            self.assertFalse(
                tname.startswith(("v.", "mm.", "encoder.", "audio_projector.", "tts.", "head_code.", "emb_code.")),
                f"Leaked non-LLM tensor into LLM GGUF: {tname}",
            )
            self.assertNotIn("nextn", tname)

        # Verify no FP16-before-FP32 truncation on router gate, SSM dt_bias, and output_norm (+1.0 in Qwen3.5)
        self._assert_no_fp16_truncation(
            tensors["blk.0.ffn_gate_inp.weight"],
            np.full((E, H), SUB_FP16_SENTINEL, dtype=np.float32),
        )
        self._assert_no_fp16_truncation(
            tensors["blk.0.ssm_dt.bias"],
            np.full((dims["lin_v_heads"],), SUB_FP16_SENTINEL, dtype=np.float32),
        )
        self._assert_no_fp16_truncation(
            tensors["output_norm.weight"],
            np.full((H,), np.float32(1.0) + SUB_FP16_SENTINEL_ALT, dtype=np.float32),
        )

    def test_02_minicpmo_vision_model_16x_and_4x(self) -> None:
        dims = self.hf_fixture["dims"]
        with open(self.hf_dir / "config.json", "r", encoding="utf-8") as fp:
            hparams = json.load(fp)

        self.assertEqual(get_model_architecture(hparams, ModelType.MMPROJ), "MiniCPMO")
        self.assertIs(get_model_class("MiniCPMO", mmproj=True), MiniCPMOVisionModel)

        # 1) Default 16x vision export
        vis_16x_gguf = self.out_dir / "vision-16x-f16.gguf"
        old_env = os.environ.pop("MINICPMO_DOWNSAMPLE_MODE", None)
        try:
            vis_16x = MiniCPMOVisionModel(
                dir_model=self.hf_dir,
                ftype=gguf.LlamaFileType.MOSTLY_F16,
                fname_out=vis_16x_gguf,
            )
            vis_16x.write()

            # 2) 4x vision export via MINICPMO_DOWNSAMPLE_MODE=4x
            os.environ["MINICPMO_DOWNSAMPLE_MODE"] = "4x"
            vis_4x_gguf = self.out_dir / "vision-4x-f16.gguf"
            vis_4x = MiniCPMOVisionModel(
                dir_model=self.hf_dir,
                ftype=gguf.LlamaFileType.MOSTLY_F16,
                fname_out=vis_4x_gguf,
            )
            vis_4x.write()
        finally:
            if old_env is None:
                os.environ.pop("MINICPMO_DOWNSAMPLE_MODE", None)
            else:
                os.environ["MINICPMO_DOWNSAMPLE_MODE"] = old_env

        r16 = gguf.GGUFReader(str(vis_16x_gguf))
        r4 = gguf.GGUFReader(str(vis_4x_gguf))

        for reader, expected_scale in ((r16, 4), (r4, 2)):
            self.assertEqual(read_gguf_kv(reader, "general.architecture"), "clip")
            self.assertEqual(read_gguf_kv(reader, "general.type"), "mmproj")
            self.assertEqual(read_gguf_kv(reader, "clip.projector_type"), "minicpmv4_7")
            self.assertEqual(read_gguf_kv(reader, "clip.has_vision_encoder"), True)
            self.assertEqual(read_gguf_kv(reader, "clip.use_gelu"), True)
            self.assertEqual(read_gguf_kv(reader, "clip.vision.projector.scale_factor"), expected_scale)
            # Must use slice_config.scale_resolution (448), NOT vision_config.image_size (980)
            self.assertEqual(read_gguf_kv(reader, "clip.vision.image_size"), dims["slice_scale_resolution"])
            self.assertEqual(read_gguf_kv(reader, "clip.vision.max_slice_nums"), dims["slice_max_nums"])
            self.assertEqual(read_gguf_kv(reader, "clip.vision.projection_dim"), dims["llm_hidden"])
            self.assertEqual(read_gguf_kv(reader, "clip.vision.wa_layer_indexes"), [dims["insert_layer_id"]])

        t16 = get_gguf_tensors(r16)
        t4 = get_gguf_tensors(r4)

        vit_merger_16 = [k for k in t16 if "vit_merger" in k]
        vit_merger_4 = [k for k in t4 if "vit_merger" in k]
        self.assertGreater(len(vit_merger_16), 0, "16x vision GGUF must retain v.vit_merger.* tensors")
        self.assertEqual(vit_merger_4, [], "4x vision GGUF must strip all v.vit_merger.* tensors")

        VH, VM, H = dims["vis_hidden"], dims["vis_merged_dim"], dims["llm_hidden"]
        for tmap in (t16, t4):
            self.assertIn("v.patch_embd.weight", tmap)
            self.assertEqual(tuple(int(x) for x in tmap["mm.up.weight"].shape), (VM, H))
            self.assertEqual(tuple(int(x) for x in tmap["mm.down.weight"].shape), (H, H))
            for k in tmap:
                self.assertTrue(k.startswith(("v.", "mm.")), f"Unexpected tensor in vision GGUF: {k}")
            self._assert_no_fp16_truncation(tmap["v.position_embd.weight"], self.hf_fixture["vis_pos_emb"])
            self._assert_no_fp16_truncation(
                tmap["mm.input_norm.weight"],
                np.full((VM,), SUB_FP16_SENTINEL, dtype=np.float32),
            )

    def test_03_convert_apm_cli_sharded_and_no_fp16_before_fp32_truncation(self) -> None:
        dims = self.hf_fixture["dims"]
        apm_gguf = self.out_dir / "MiniCPM-o-5-audio-F16.gguf"

        # Exercise actual standalone subprocess CLI on sharded HF checkpoint
        proc = subprocess.run(
            [
                sys.executable,
                str(OMNI_CONVERT_DIR / "convert_apm.py"),
                str(self.hf_dir),
                str(apm_gguf),
                "--outtype",
                "f16",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"convert_apm.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertTrue(apm_gguf.is_file())

        reader = gguf.GGUFReader(str(apm_gguf))
        self.assertEqual(read_gguf_kv(reader, "general.architecture"), "whisper")
        self.assertEqual(read_gguf_kv(reader, "general.file_type"), 1)
        self.assertEqual(read_gguf_kv(reader, "d_model"), dims["apm_d_model"])
        self.assertEqual(read_gguf_kv(reader, "encoder_layers"), dims["apm_layers"])
        self.assertEqual(read_gguf_kv(reader, "num_hidden_layers"), dims["apm_layers"])
        self.assertEqual(read_gguf_kv(reader, "encoder_attention_heads"), dims["apm_heads"])
        self.assertEqual(read_gguf_kv(reader, "encoder_ffn_dim"), dims["apm_ff"])
        self.assertEqual(read_gguf_kv(reader, "max_source_positions"), dims["apm_max_pos"])
        self.assertEqual(read_gguf_kv(reader, "audio_pool_step"), dims["audio_pool_step"])
        self.assertEqual(read_gguf_kv(reader, "use_f16"), 1)
        self.assertEqual(read_gguf_kv(reader, "n_mel"), dims["apm_mels"])
        self.assertEqual(read_gguf_kv(reader, "n_fft"), 201)
        self.assertEqual(len(read_gguf_kv(reader, "filters")), dims["apm_mels"] * 201)

        tensors = get_gguf_tensors(reader)
        AD, H = dims["apm_d_model"], dims["llm_hidden"]
        self.assertEqual(tensors["encoder.conv1.weight"].tensor_type, gguf.GGMLQuantizationType.F16)
        self.assertEqual(tuple(int(x) for x in tensors["encoder.conv1.weight"].shape), (3, dims["apm_mels"], AD))
        # Conv1/Conv2 biases reshaped from [AD] -> PyTorch [AD, 1] -> GGML (1, AD)
        self.assertEqual(tuple(int(x) for x in tensors["encoder.conv1.bias"].shape), (1, AD))
        self.assertEqual(tuple(int(x) for x in tensors["encoder.conv2.bias"].shape), (1, AD))
        self.assertEqual(tuple(int(x) for x in tensors["encoder.positional_embedding"].shape), (AD, dims["apm_max_pos"]))
        self.assertEqual(tuple(int(x) for x in tensors["audio_projector.linear1.weight"].shape), (AD, H))
        self.assertEqual(tensors["audio_projector.linear1.weight"].tensor_type, gguf.GGMLQuantizationType.F16)
        self.assertEqual(tuple(int(x) for x in tensors["audio_projector.linear2.weight"].shape), (H, H))

        # Explicit regression test for old FP16-before-FP32 cast bug on 2D ALWAYS_F32 & 1D biases/norms
        self._assert_no_fp16_truncation(
            tensors["encoder.conv1.bias"],
            self.hf_fixture["apm_conv1_bias"].reshape(AD, 1),
        )
        self._assert_no_fp16_truncation(
            tensors["encoder.conv2.bias"],
            self.hf_fixture["apm_conv2_bias"].reshape(AD, 1),
        )
        self._assert_no_fp16_truncation(
            tensors["encoder.positional_embedding"],
            self.hf_fixture["apm_pos_emb"],
        )
        self._assert_no_fp16_truncation(
            tensors["encoder.ln_post.weight"],
            np.full((AD,), SUB_FP16_SENTINEL, dtype=np.float32),
        )
        self._assert_no_fp16_truncation(
            tensors["audio_projector.linear1.bias"],
            np.full((H,), SUB_FP16_SENTINEL, dtype=np.float32),
        )

        # Also verify legacy 3-argument state-dict mode (`convert_apm.py <dir_model> <pt> <dir_out>`)
        legacy_pt = self.work_dir / "legacy_apm.pt"
        save_torch_checkpoint(
            legacy_pt,
            {
                "apm.conv1.weight": np.ones((AD, dims["apm_mels"], 3), dtype=np.float32),
                "apm.conv1.bias": self.hf_fixture["apm_conv1_bias"],
                "audio_projection_layer.linear1.weight": np.ones((H, AD), dtype=np.float32),
                "audio_projection_layer.linear1.bias": np.full((H,), SUB_FP16_SENTINEL, dtype=np.float32),
            },
        )
        legacy_out_dir = self.out_dir / "apm_legacy"
        with contextlib.redirect_stdout(io.StringIO()):
            rc_leg = convert_apm.main([str(self.hf_dir), str(legacy_pt), str(legacy_out_dir)])
        self.assertEqual(rc_leg, 0)
        leg_reader = gguf.GGUFReader(str(legacy_out_dir / "minicpmo-apm.gguf"))
        self.assertEqual(read_gguf_kv(leg_reader, "general.architecture"), "whisper")
        leg_tensors = get_gguf_tensors(leg_reader)
        self._assert_no_fp16_truncation(
            leg_tensors["encoder.conv1.bias"],
            self.hf_fixture["apm_conv1_bias"].reshape(AD, 1),
        )

    def test_04_convert_tts_llama_arch_and_head_code_row_major_weight_norm(self) -> None:
        dims = self.hf_fixture["dims"]
        tts_f16_gguf = self.out_dir / "MiniCPM-o-5-tts-F16.gguf"
        tts_f32_gguf = self.out_dir / "MiniCPM-o-5-tts-F32.gguf"

        proc_f16 = subprocess.run(
            [
                sys.executable,
                str(OMNI_CONVERT_DIR / "convert_tts.py"),
                str(self.hf_dir),
                "--outtype",
                "f16",
                "--output",
                str(tts_f16_gguf),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_f16.returncode, 0, msg=f"convert_tts.py f16 failed:\n{proc_f16.stderr}")

        with contextlib.redirect_stdout(io.StringIO()):
            rc_f32 = convert_tts.main(
                [str(self.hf_dir), "--outtype", "f32", "--output", str(tts_f32_gguf)]
            )
        self.assertEqual(rc_f32, 0)

        TH = dims["tts_hidden"]
        NAUD = dims["tts_num_audio_tokens"]
        NTEXT = dims["tts_num_text_tokens"]

        for gguf_path, is_f16 in ((tts_f16_gguf, True), (tts_f32_gguf, False)):
            reader = gguf.GGUFReader(str(gguf_path))
            self.assertEqual(read_gguf_kv(reader, "general.architecture"), "llama")
            self.assertEqual(read_gguf_kv(reader, "general.file_type"), 1 if is_f16 else 0)
            self.assertEqual(read_gguf_kv(reader, "llama.block_count"), dims["tts_layers"])
            self.assertEqual(read_gguf_kv(reader, "llama.embedding_length"), TH)
            self.assertEqual(read_gguf_kv(reader, "llama.feed_forward_length"), dims["tts_ff"])
            self.assertEqual(read_gguf_kv(reader, "llama.attention.head_count"), dims["tts_heads"])
            self.assertEqual(read_gguf_kv(reader, "llama.attention.head_count_kv"), dims["tts_kv_heads"])
            self.assertEqual(read_gguf_kv(reader, "llama.vocab_size"), dims["tts_vocab"])
            self.assertEqual(read_gguf_kv(reader, "tokenizer.ggml.model"), "llama")
            tok_list = read_gguf_kv(reader, "tokenizer.ggml.tokens")
            self.assertEqual(len(tok_list), dims["tts_vocab"])
            self.assertEqual(tok_list[:3], ["<unk>", "<s>", "</s>"])
            # All byte fallbacks follow the three reserved special tokens.
            self.assertEqual(tok_list[3:259], [f"<0x{byte:02X}>" for byte in range(256)])
            self.assertEqual(tok_list[259], "<tts_tok_259>")
            tok_types = read_gguf_kv(reader, "tokenizer.ggml.token_type")
            self.assertEqual(tok_types[3:259], [int(gguf.TokenType.BYTE)] * 256)

            # MiniCPM-TTS specific dynamic KV contract
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.llm_hidden_size"), dims["llm_hidden"])
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.audio_bos_token_id"), dims["tts_audio_bos"])
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.text_eos_token_id"), dims["tts_text_eos"])
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.num_text_tokens"), NTEXT)
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.num_audio_tokens"), NAUD)
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.normalize_projected_hidden"), True)
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.normalize_projected_hidden_type"), "l2_norm")
            self.assertEqual(read_gguf_kv(reader, "minicpmtts.head_code_layout"), "row_major")

            tensors = get_gguf_tensors(reader)
            # Raw weight_norm parts must never leak into GGUF
            for tname in tensors:
                self.assertNotIn("parametrizations", tname)
                self.assertNotIn("original0", tname)
                self.assertNotIn("original1", tname)

            # Row-major PyTorch [NAUD, TH] -> GGML ne=[TH, NAUD] (note NAUD=20 != TH=16)
            self.assertEqual(tuple(int(x) for x in tensors["emb_code.0.weight"].shape), (TH, NAUD))
            self.assertEqual(tuple(int(x) for x in tensors["emb_text.weight"].shape), (TH, NTEXT))
            self.assertEqual(tuple(int(x) for x in tensors["head_code.0.weight"].shape), (TH, NAUD))

            # Verify exact row-major memory layout of reconstructed head_code.0.weight
            expected_hc = self.hf_fixture["expected_head_code_w"]  # shape (NAUD=20, TH=16)
            raw_hc = np.asarray(tensors["head_code.0.weight"].data, dtype=np.float32).reshape(NAUD, TH)
            # Also confirm interpreting raw bytes as legacy pre-transposed (TH, NAUD).T does NOT match
            legacy_col_major = np.asarray(tensors["head_code.0.weight"].data, dtype=np.float32).reshape(TH, NAUD).T
            self.assertFalse(np.allclose(raw_hc, legacy_col_major, atol=1e-2))

            if is_f16:
                self.assertEqual(tensors["head_code.0.weight"].tensor_type, gguf.GGMLQuantizationType.F16)
                np.testing.assert_allclose(raw_hc, expected_hc, rtol=1e-3, atol=1e-3)
            else:
                self._assert_no_fp16_truncation(tensors["head_code.0.weight"], expected_hc)
                expected_q0 = convert_tts.permute_llama_qk(self.hf_fixture["tts_q0_orig"], dims["tts_heads"])
                np.testing.assert_allclose(
                    np.asarray(tensors["blk.0.attn_q.weight"].data, dtype=np.float32).reshape(TH, TH),
                    expected_q0,
                    rtol=0.0,
                    atol=1e-7,
                )

            # 1D norms/biases must remain exact F32 even when --outtype f16
            expected_q0_b = convert_tts.permute_llama_qk(self.hf_fixture["tts_q0_bias_orig"], dims["tts_heads"])
            self._assert_no_fp16_truncation(tensors["blk.0.attn_q.bias"], expected_q0_b)
            self._assert_no_fp16_truncation(
                tensors["output_norm.weight"],
                np.full((TH,), SUB_FP16_SENTINEL, dtype=np.float32),
            )
            self._assert_no_fp16_truncation(
                tensors["projector_semantic_norm.weight"],
                self.hf_fixture["proj_norm_w"],
            )

    def test_05_convert_projector_all_f32_and_kv(self) -> None:
        dims = self.hf_fixture["dims"]
        proj_gguf = self.out_dir / "projector.gguf"

        proc = subprocess.run(
            [
                sys.executable,
                str(OMNI_CONVERT_DIR / "convert_projector.py"),
                "--model",
                str(self.hf_dir),
                "--output",
                str(proj_gguf),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"convert_projector.py failed:\n{proc.stderr}")
        self.assertTrue(proj_gguf.is_file())

        reader = gguf.GGUFReader(str(proj_gguf))
        self.assertEqual(read_gguf_kv(reader, "general.architecture"), "projector")
        self.assertEqual(read_gguf_kv(reader, "general.file_type"), 0)
        self.assertEqual(read_gguf_kv(reader, "projector.in_dim"), dims["llm_hidden"])
        self.assertEqual(read_gguf_kv(reader, "projector.out_dim"), dims["tts_hidden"])

        tensors = get_gguf_tensors(reader)
        self.assertEqual(
            set(tensors.keys()),
            {"linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias", "norm.weight", "norm.bias"},
        )
        H, PMID, TH = dims["llm_hidden"], dims["tts_proj_mid"], dims["tts_hidden"]
        self.assertEqual(tuple(int(x) for x in tensors["linear1.weight"].shape), (H, PMID))
        self.assertEqual(tuple(int(x) for x in tensors["linear1.bias"].shape), (PMID,))
        self.assertEqual(tuple(int(x) for x in tensors["linear2.weight"].shape), (PMID, TH))
        self.assertEqual(tuple(int(x) for x in tensors["linear2.bias"].shape), (TH,))
        self.assertEqual(tuple(int(x) for x in tensors["norm.weight"].shape), (TH,))
        self.assertEqual(tuple(int(x) for x in tensors["norm.bias"].shape), (TH,))

        self._assert_no_fp16_truncation(tensors["linear1.weight"], self.hf_fixture["proj_l1_w"])
        self._assert_no_fp16_truncation(tensors["linear1.bias"], self.hf_fixture["proj_l1_b"])
        self._assert_no_fp16_truncation(tensors["linear2.weight"], self.hf_fixture["proj_l2_w"])
        self._assert_no_fp16_truncation(tensors["norm.weight"], self.hf_fixture["proj_norm_w"])

    def test_06_convert_token2wav_flow_and_causal_hift_vs_hifigan2(self) -> None:
        t2w_out = self.out_dir / "token2wav-gguf"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = convert_token2wav.main(
                [
                    "--model-dir",
                    str(self.hf_dir),
                    "--output-dir",
                    str(t2w_out),
                    "--verify",
                ]
            )
        self.assertEqual(rc, 0)

        # 1) encoder.gguf
        enc_r = gguf.GGUFReader(str(t2w_out / "encoder.gguf"))
        self.assertEqual(read_gguf_kv(enc_r, "general.architecture"), "cosyvoice2_encoder")
        self.assertEqual(read_gguf_kv(enc_r, "general.file_type"), 0)
        self.assertEqual(read_gguf_kv(enc_r, "encoder.num_blocks"), 1)
        self.assertEqual(read_gguf_kv(enc_r, "encoder.num_up_blocks"), 1)
        self.assertEqual(read_gguf_kv(enc_r, "encoder.pre_lookahead_len"), 3)
        enc_t = get_gguf_tensors(enc_r)
        self.assertNotIn("embed.pos_enc.pe", enc_t)
        self._assert_no_fp16_truncation(
            enc_t["embed.out.0.bias"],
            np.full((self.t2w_fixture["enc_dim"],), SUB_FP16_SENTINEL, dtype=np.float32),
        )

        # 2) flow_matching.gguf
        fm_r = gguf.GGUFReader(str(t2w_out / "flow_matching.gguf"))
        self.assertEqual(read_gguf_kv(fm_r, "general.architecture"), "cosyvoice2_dit")
        self.assertEqual(read_gguf_kv(fm_r, "dit.depth"), 1)
        self.assertEqual(read_gguf_kv(fm_r, "dit.hidden_size"), self.t2w_fixture["dit_hidden"])
        self.assertEqual(read_gguf_kv(fm_r, "dit.in_channels"), self.t2w_fixture["dit_in"])
        self.assertEqual(read_gguf_kv(fm_r, "dit.out_channels"), self.t2w_fixture["mel_dim"])
        fm_t = get_gguf_tensors(fm_r)
        self.assertIn("estimator.blocks.0.attn.to_q.weight", fm_t)
        self._assert_no_fp16_truncation(
            fm_t["estimator.in_proj.bias"],
            np.full((self.t2w_fixture["dit_hidden"],), SUB_FP16_SENTINEL, dtype=np.float32),
        )

        # 3) flow_extra.gguf
        fe_r = gguf.GGUFReader(str(t2w_out / "flow_extra.gguf"))
        self.assertEqual(read_gguf_kv(fe_r, "general.architecture"), "cosyvoice2_flow_extra")
        self.assertEqual(read_gguf_kv(fe_r, "flow.vocab_size"), self.t2w_fixture["vocab"])
        self.assertEqual(read_gguf_kv(fe_r, "flow.input_size"), self.t2w_fixture["enc_dim"])
        self.assertEqual(read_gguf_kv(fe_r, "flow.spk_embed_dim"), self.t2w_fixture["spk_dim"])
        self.assertEqual(read_gguf_kv(fe_r, "flow.output_size"), self.t2w_fixture["mel_dim"])
        fe_t = get_gguf_tensors(fe_r)
        self.assertEqual(set(fe_t.keys()), set(convert_token2wav.FLOW_EXTRA_KEYS))
        self._assert_no_fp16_truncation(
            fe_t["input_embedding.weight"],
            np.full((self.t2w_fixture["vocab"], self.t2w_fixture["enc_dim"]), SUB_FP16_SENTINEL, dtype=np.float32),
        )

        # 4) causal_hift.gguf vs hifigan2.gguf
        causal_r = gguf.GGUFReader(str(t2w_out / "causal_hift.gguf"))
        legacy_r = gguf.GGUFReader(str(t2w_out / "hifigan2.gguf"))

        self.assertEqual(read_gguf_kv(causal_r, "general.architecture"), "hift")
        self.assertEqual(read_gguf_kv(legacy_r, "general.architecture"), "hift")
        self.assertEqual(read_gguf_kv(causal_r, "general.name"), "MiniCPM-o-5.5-CausalHiFT")
        self.assertEqual(read_gguf_kv(legacy_r, "general.name"), "MiniCPM-o-5.5-HiFT")

        self.assertEqual(read_gguf_kv(causal_r, "hift.causal"), True)
        self.assertEqual(read_gguf_kv(causal_r, "hift.conv_pre_look_right"), 4)
        self.assertEqual(read_gguf_kv(causal_r, "hift.sample_rate"), 24000)

        self.assertEqual(read_gguf_kv(legacy_r, "hift.causal"), False)
        self.assertEqual(read_gguf_kv(legacy_r, "hift.conv_pre_look_right"), 0)
        self.assertEqual(read_gguf_kv(legacy_r, "hift.sample_rate"), 24000)

        causal_t = get_gguf_tensors(causal_r)
        legacy_t = get_gguf_tensors(legacy_r)
        expected_keys = convert_token2wav._expected_hift_keys()
        self.assertEqual(set(causal_t.keys()), expected_keys)
        self.assertEqual(set(legacy_t.keys()), expected_keys)

        # Shape contracts distinguishing CausalHiFT (Conv1d ups, K=5 conv_pre, K=4 f0) vs
        # legacy HiFT (ConvTranspose1d ups, K=7 conv_pre, K=3 f0) in GGML ne=[K, dim1, dim2]:
        c_pre_ne = tuple(int(x) for x in causal_t["conv_pre.weight"].shape)
        l_pre_ne = tuple(int(x) for x in legacy_t["conv_pre.weight"].shape)
        self.assertEqual(c_pre_ne[0], 5)
        self.assertEqual(l_pre_ne[0], 7)

        c_up0_ne = tuple(int(x) for x in causal_t["ups.0.weight"].shape)  # PyTorch (8, 16, 16) -> GGML (16, 16, 8)
        l_up0_ne = tuple(int(x) for x in legacy_t["ups.0.weight"].shape)  # PyTorch (16, 8, 16) -> GGML (16, 8, 16)
        self.assertGreater(c_up0_ne[1], c_up0_ne[2], "CausalHiFT ups.0 must have GGML ne[1] (Cin) > ne[2] (Cout)")
        self.assertLess(l_up0_ne[1], l_up0_ne[2], "Legacy HiFT ups.0 must have GGML ne[1] (Cout) < ne[2] (Cin)")

        self.assertEqual(int(causal_t["f0_predictor.condnet.0.weight"].shape[0]), 4)
        self.assertEqual(int(legacy_t["f0_predictor.condnet.0.weight"].shape[0]), 3)

        # Verify weight_norm folding accuracy & F32 precision preservation
        self._assert_no_fp16_truncation(
            causal_t["conv_pre.weight"],
            self.t2w_fixture["expected_causal_conv_pre"],
        )
        self._assert_no_fp16_truncation(
            legacy_t["conv_pre.weight"],
            self.t2w_fixture["expected_legacy_conv_pre"],
        )
        self._assert_no_fp16_truncation(
            causal_t["conv_post.bias"],
            np.full((18,), SUB_FP16_SENTINEL, dtype=np.float32),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
