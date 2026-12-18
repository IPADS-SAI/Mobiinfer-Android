#!/usr/bin/env python3
"""
Extract, validate, and inspect low-rank runtime residual projection adapters
(`.safetensors`) compatible with llama.cpp / MobiInfer `--residual-proj`.

Runtime operation applied at selected transformer layers:
    y' = y - (strength * scale) * B @ (B^T @ y)

where B has shape [D, r] with orthonormal columns (B^T @ B = I_r) and strength
is a scalar [1] F32 tensor.

Core extraction (`--hidden-npz`, `--hidden-dir`, `--inspect`) requires only
Python 3.9+ and NumPy (pure-Python safetensors reader/writer included).
Optional `--hf-model` extraction uses PyTorch + HuggingFace `transformers`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_SITES = (
    "self_attn.o_proj",
    "mlp.shared_expert.down_proj",
    "mlp.experts.down_proj",
)

RECOGNIZED_SUBLAYERS = {
    "self_attn.o_proj": "attn",
    "linear_attn.out_proj": "attn",
    "mlp.experts.down_proj": "ffn_moe",
    "mlp.down_proj": "ffn_moe",
    "mlp.shared_expert.down_proj": "ffn_shexp",
    "mlp.shared_experts.down_proj": "ffn_shexp",
}

MAX_SAFETENSORS_BYTES = 256 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_ALLOWED_RANK = 1024
ORTH_TOL = 1e-5


# ---------------------------------------------------------------------------
# Pure-Python Safetensors I/O (100% compatible with src/llama-residual-proj.cpp)
# ---------------------------------------------------------------------------


def _decode_bf16_bytes(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def write_safetensors(
    path: str | Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Optional[Mapping[str, str]] = None,
) -> int:
    """Write a spec-compliant .safetensors file with deterministic key ordering."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: List[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[key])
        if arr.dtype == np.float32:
            dtype_str = "F32"
            raw = arr.astype("<f4", copy=False).tobytes()
        elif arr.dtype == np.float16:
            dtype_str = "F16"
            raw = arr.astype("<f2", copy=False).tobytes()
        else:
            raise ValueError(f"Unsupported tensor dtype {arr.dtype} for '{key}' (use float32 or float16)")

        if not np.all(np.isfinite(arr.astype(np.float32))):
            raise ValueError(f"Tensor '{key}' contains non-finite (NaN/Inf) values")

        end = offset + len(raw)
        header[key] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    return 8 + len(header_bytes) + offset


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _read_safetensors_internal(
    path: str | Path,
    key_filter: Optional[Callable[[str], bool]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str], Dict[str, str], int, str, List[str]]:
    """Read a .safetensors file with pre-read size cap, strict JSON validation, and single-read SHA-256."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Safetensors file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 8:
        raise ValueError(f"File too small ({file_size} bytes) to be safetensors: {p}")
    if file_size > MAX_SAFETENSORS_BYTES:
        raise ValueError(f"File exceeds maximum size ({MAX_SAFETENSORS_BYTES} bytes): {p}")

    data = p.read_bytes()
    if len(data) != file_size:
        file_size = len(data)
        if file_size < 8 or file_size > MAX_SAFETENSORS_BYTES:
            raise ValueError(f"Invalid safetensors file size ({file_size} bytes): {p}")

    sha256 = hashlib.sha256(data).hexdigest()

    header_len = struct.unpack("<Q", data[:8])[0]
    if header_len == 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > len(data):
        raise ValueError(f"Invalid safetensors header length {header_len} for {p}")

    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid safetensors JSON header in {p}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")

    blob = memoryview(data)[8 + header_len :]
    blob_len = len(blob)

    metadata: Dict[str, str] = {}
    tensors: Dict[str, np.ndarray] = {}
    dtypes: Dict[str, str] = {}
    skipped_keys: List[str] = []

    for key, val in header.items():
        if key == "__metadata__":
            if not isinstance(val, dict):
                raise ValueError("Safetensors '__metadata__' entry must be a JSON object")
            metadata = {str(k): str(v) for k, v in val.items()}
            continue

        if key_filter is not None and not key_filter(key):
            skipped_keys.append(key)
            continue

        if not isinstance(val, dict):
            raise ValueError(f"Header entry for '{key}' must be a JSON object")

        dtype = val.get("dtype")
        raw_shape = val.get("shape")
        offs = val.get("data_offsets")

        if not isinstance(dtype, str):
            raise ValueError(f"Header entry '{key}' missing valid string 'dtype'")
        if not isinstance(raw_shape, list) or not all(_is_strict_int(d) and d >= 0 for d in raw_shape):
            raise ValueError(f"Header entry '{key}' has invalid 'shape': {raw_shape!r}")
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or not _is_strict_int(offs[0])
            or not _is_strict_int(offs[1])
            or offs[0] < 0
            or offs[1] < offs[0]
            or offs[1] > blob_len
        ):
            raise ValueError(f"Invalid data_offsets {offs!r} for '{key}'")

        shape = list(raw_shape)
        raw = bytes(blob[offs[0] : offs[1]])
        n_elems = 1
        for d in shape:
            n_elems *= d

        if dtype == "F32":
            if len(raw) != n_elems * 4:
                raise ValueError(f"F32 byte length mismatch for '{key}'")
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
        elif dtype == "F16":
            if len(raw) != n_elems * 2:
                raise ValueError(f"F16 byte length mismatch for '{key}'")
            arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        elif dtype == "BF16":
            if len(raw) != n_elems * 2:
                raise ValueError(f"BF16 byte length mismatch for '{key}'")
            arr = _decode_bf16_bytes(raw, shape)
        else:
            raise ValueError(f"Unsupported dtype '{dtype}' for '{key}'")

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Tensor '{key}' contains non-finite (NaN/Inf) values")

        tensors[key] = arr
        dtypes[key] = dtype

    return tensors, dtypes, metadata, file_size, sha256, skipped_keys


def read_safetensors(
    path: str | Path,
    key_filter: Optional[Callable[[str], bool]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str], Dict[str, str]]:
    """Read a .safetensors file into float32 NumPy arrays plus dtype map and metadata."""
    tensors, dtypes, metadata, _, _, _ = _read_safetensors_internal(path, key_filter=key_filter)
    return tensors, dtypes, metadata


def parse_residual_proj_key(key: str) -> Optional[Tuple[int, str, str]]:
    """Mirror parse_safetensors_key() in src/llama-residual-proj.cpp.

    Returns (layer_idx, sublayer_kind, suffix) where suffix is 'B' or 's',
    or None if unrecognized.
    """
    if key.endswith(".B"):
        suffix = "B"
        base = key[:-2]
    elif key.endswith(".s"):
        suffix = "s"
        base = key[:-2]
    else:
        return None

    m = re.search(r"(?:^|\.)layers\.([0-9]{1,9})\.(.+)$", base)
    if not m:
        return None
    layer = int(m.group(1))
    rest = m.group(2)
    if rest.endswith(".weight"):
        rest = rest[:-7]
    kind = RECOGNIZED_SUBLAYERS.get(rest)
    if kind is None:
        return None
    return layer, kind, suffix


# ---------------------------------------------------------------------------
# Linear Algebra: Reference-Orthogonalized QR Basis & Diagnostics
# ---------------------------------------------------------------------------


def project_orthogonal_to_ref(target: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute v = target - ((target . ref) / ||ref||^2) * ref so v . ref == 0."""
    t = np.asarray(target, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    if t.shape != r.shape:
        raise ValueError(f"Shape mismatch: target {t.shape} vs ref {r.shape}")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
        raise ValueError("Non-finite input vector in project_orthogonal_to_ref")
    ref_norm_sq = float(np.dot(r, r))
    if ref_norm_sq <= eps:
        raise ValueError("Reference mean vector has near-zero norm; cannot orthogonalize")
    v = t - (float(np.dot(t, r)) / ref_norm_sq) * r
    if float(np.linalg.norm(v)) <= 1e-8:
        raise ValueError("Target vector is collinear with reference vector (orthogonal residual norm ~ 0)")
    return v


def orthonormalize_columns(vectors: Sequence[np.ndarray], tol: float = ORTH_TOL) -> np.ndarray:
    """Orthonormalize a list of [D] vectors via Gram-Schmidt + QR -> F32 [D, r]."""
    if not vectors:
        raise ValueError("At least one basis vector is required")
    cols: List[np.ndarray] = []
    dim: Optional[int] = None
    for idx, vec in enumerate(vectors):
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if dim is None:
            dim = v.shape[0]
        elif v.shape[0] != dim:
            raise ValueError(f"Vector {idx} dimension {v.shape[0]} != {dim}")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Vector {idx} contains NaN or Inf")
        for prev in cols:
            v = v - float(np.dot(prev, v)) * prev
        n = float(np.linalg.norm(v))
        if n <= 1e-8:
            raise ValueError(f"Vector {idx} is linearly dependent / zero-norm after orthogonalization (norm={n:.3e})")
        cols.append(v / n)

    B64 = np.stack(cols, axis=1)  # [D, r]
    Q, _ = np.linalg.qr(B64, mode="reduced")
    # Deterministic sign alignment with the Gram-Schmidt sequence
    for c in range(Q.shape[1]):
        if float(np.dot(Q[:, c], cols[c])) < 0.0:
            Q[:, c] = -Q[:, c]

    B32 = np.ascontiguousarray(Q, dtype=np.float32)
    gram = B32.T @ B32
    orth_err = float(np.max(np.abs(gram - np.eye(B32.shape[1], dtype=np.float32))))
    if orth_err >= tol:
        raise ValueError(f"Orthonormality check failed: max |B^T B - I| = {orth_err:.3e} >= {tol}")
    if not np.all(np.isfinite(B32)):
        raise ValueError("Non-finite values produced during orthonormalization")
    return B32


def _group_mean(states: Mapping[str, np.ndarray], key: str) -> Optional[np.ndarray]:
    if key not in states:
        return None
    arr = np.asarray(states[key], dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Group '{key}' must have shape [N, D] with N >= 1, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Group '{key}' contains non-finite (NaN/Inf) values")
    return arr.mean(axis=0)


def compute_layer_basis(
    layer_states: Mapping[str, np.ndarray],
    mode: str = "concise_orth",
    rank: int = 2,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute orthonormal [D, rank] basis B and per-layer alignment diagnostics."""
    if rank <= 0 or rank > MAX_ALLOWED_RANK:
        raise ValueError(f"Invalid rank {rank}; must be in [1, {MAX_ALLOWED_RANK}]")

    mu_c = _group_mean(layer_states, "concise")
    mu_n = _group_mean(layer_states, "neutral")
    mu_v = _group_mean(layer_states, "verbose")
    mu_ct = _group_mean(layer_states, "concise_think")
    mu_nt = _group_mean(layer_states, "neutral_think")
    mu_vt = _group_mean(layer_states, "verbose_think")

    if mu_c is None:
        raise ValueError("Missing required reference group 'concise'")

    raw_vecs: List[np.ndarray] = []
    basis_desc: List[str] = []

    if mode == "concise_orth":
        # Axis 1: prefer neutral orthogonalized to concise so neutral default style
        # moves directly toward concise while concise stays 100% invariant (u1 . mu_c == 0).
        if mu_n is not None:
            raw_vecs.append(project_orthogonal_to_ref(mu_n, mu_c))
            basis_desc.append("neutral_orth_concise")
        elif mu_v is not None:
            raw_vecs.append(project_orthogonal_to_ref(mu_v, mu_c))
            basis_desc.append("verbose_orth_concise")
        else:
            raise ValueError("concise_orth requires at least 'neutral' or 'verbose' alongside 'concise'")

        if rank >= 2:
            if mu_vt is not None and mu_ct is not None:
                raw_vecs.append(project_orthogonal_to_ref(mu_vt, mu_ct))
                basis_desc.append("verbose_think_orth_concise_think")
            elif mu_nt is not None and mu_ct is not None:
                raw_vecs.append(project_orthogonal_to_ref(mu_nt, mu_ct))
                basis_desc.append("neutral_think_orth_concise_think")
            elif mu_v is not None and mu_n is not None:
                raw_vecs.append(project_orthogonal_to_ref(mu_v, mu_c))
                basis_desc.append("verbose_orth_concise")

        # Optional higher-rank expansion via SVD of concise-orthogonalized source samples
        if len(raw_vecs) < rank:
            src_key = "verbose" if "verbose" in layer_states else ("neutral" if "neutral" in layer_states else None)
            if src_key is None:
                raise ValueError(f"Cannot build rank={rank} basis: insufficient distinct groups")
            H = np.asarray(layer_states[src_key], dtype=np.float64)
            if H.ndim == 1:
                H = H[None, :]
            c_unit = mu_c / (float(np.linalg.norm(mu_c)) + 1e-12)
            H_orth = H - np.outer(H @ c_unit, c_unit)
            # Project out existing directions before SVD
            Q_cur = orthonormalize_columns(raw_vecs).astype(np.float64)
            H_rem = H_orth - (H_orth @ Q_cur) @ Q_cur.T
            _, svals, vt = np.linalg.svd(H_rem, full_matrices=False)
            needed = rank - len(raw_vecs)
            added = 0
            for j in range(min(len(svals), vt.shape[0])):
                if svals[j] <= 1e-7:
                    break
                raw_vecs.append(vt[j])
                basis_desc.append(f"svd_{src_key}_{j}")
                added += 1
                if added == needed:
                    break
            if len(raw_vecs) < rank:
                raise ValueError(
                    f"Requested rank={rank}, but only {len(raw_vecs)} linearly independent directions available"
                )

    elif mode == "diff_means":
        if mu_v is not None:
            raw_vecs.append(mu_v - mu_c)
            basis_desc.append("verbose_minus_concise")
        elif mu_n is not None:
            raw_vecs.append(mu_n - mu_c)
            basis_desc.append("neutral_minus_concise")
        else:
            raise ValueError("diff_means requires 'verbose' or 'neutral' alongside 'concise'")

        if rank >= 2:
            if mu_vt is not None and mu_ct is not None:
                raw_vecs.append(mu_vt - mu_ct)
                basis_desc.append("verbose_think_minus_concise_think")
            elif mu_nt is not None and mu_ct is not None:
                raw_vecs.append(mu_nt - mu_ct)
                basis_desc.append("neutral_think_minus_concise_think")
            elif mu_v is not None and mu_n is not None:
                raw_vecs.append(mu_n - mu_c)
                basis_desc.append("neutral_minus_concise")

        if len(raw_vecs) < rank:
            raise ValueError(
                f"diff_means mode has only {len(raw_vecs)} contrast pairs available for requested rank={rank}"
            )
    else:
        raise ValueError(f"Unsupported mode '{mode}' (expected 'concise_orth' or 'diff_means')")

    B = orthonormalize_columns(raw_vecs[:rank])
    u1 = B[:, 0].astype(np.float64)
    gram = B.T @ B
    orth_err = float(np.max(np.abs(gram - np.eye(rank, dtype=np.float32))))

    diag: Dict[str, Any] = {
        "mode": mode,
        "rank": rank,
        "basis_desc": basis_desc[:rank],
        "orth_err": orth_err,
        "u1_dot_concise": float(np.dot(u1, mu_c)),
        "u1_dot_neutral": float(np.dot(u1, mu_n)) if mu_n is not None else None,
        "u1_dot_verbose": float(np.dot(u1, mu_v)) if mu_v is not None else None,
        "raw_norms": [float(np.linalg.norm(v)) for v in raw_vecs[:rank]],
    }
    if rank >= 2:
        u2 = B[:, 1].astype(np.float64)
        diag["u2_dot_concise_think"] = float(np.dot(u2, mu_ct)) if mu_ct is not None else None
        diag["u2_dot_neutral_think"] = float(np.dot(u2, mu_nt)) if mu_nt is not None else None
        diag["u2_dot_verbose_think"] = float(np.dot(u2, mu_vt)) if mu_vt is not None else None

    return B, diag


# ---------------------------------------------------------------------------
# Input Loaders: NPZ, Directory (.npy / .htap.f16), or HuggingFace PyTorch Hooks
# ---------------------------------------------------------------------------


def load_hidden_states_npz(npz_path: str | Path) -> Tuple[Dict[int, Dict[str, np.ndarray]], int, int]:
    """Load per-layer hidden states from a .npz file.

    Supported layouts:
      1. 3D arrays keyed by group name: e.g. `concise` of shape [N, n_layers, D],
         optionally accompanied by `layer_indices` [n_layers] (default 0..n_layers-1).
      2. 2D arrays keyed as `L<layer>_<group>` or `layer_<layer>_<group>`: shape [N, D].
    """
    data = np.load(str(npz_path), allow_pickle=False)
    layer_indices: Optional[List[int]] = None
    if "layer_indices" in data:
        layer_indices = [int(x) for x in data["layer_indices"].tolist()]

    per_layer: Dict[int, Dict[str, np.ndarray]] = {}
    dim: Optional[int] = None

    for key in data.files:
        if key == "layer_indices":
            continue
        arr = data[key]
        m = re.match(r"^(?:L|layer_)(\d+)_(.+)$", key)
        if m and arr.ndim == 2:
            lid = int(m.group(1))
            grp = m.group(2)
            per_layer.setdefault(lid, {})[grp] = arr.astype(np.float32, copy=False)
            dim = arr.shape[1] if dim is None else dim
            if arr.shape[1] != dim:
                raise ValueError(f"Inconsistent hidden dimension in '{key}': {arr.shape[1]} != {dim}")
        elif arr.ndim == 3:
            n_seq, n_l, d = arr.shape
            if n_seq == 0:
                raise ValueError(f"Group '{key}' has 0 sequences")
            lids = layer_indices if layer_indices is not None else list(range(n_l))
            if len(lids) != n_l:
                raise ValueError(f"layer_indices length {len(lids)} != array layers {n_l}")
            dim = d if dim is None else dim
            if d != dim:
                raise ValueError(f"Inconsistent hidden dimension in '{key}': {d} != {dim}")
            for i, lid in enumerate(lids):
                per_layer.setdefault(lid, {})[key] = arr[:, i, :].astype(np.float32, copy=False)
        else:
            raise ValueError(
                f"Unsupported array '{key}' shape {arr.shape} in {npz_path} "
                f"(expected 3D [N, n_layers, D] or 2D L<layer>_<group> [N, D])"
            )

    if not per_layer or dim is None:
        raise ValueError(f"No hidden-state arrays found in {npz_path}")
    n_layers_total = max(per_layer.keys()) + 1
    return per_layer, n_layers_total, dim


def load_hidden_states_dir(hidden_dir: str | Path) -> Tuple[Dict[int, Dict[str, np.ndarray]], int, int]:
    """Load pre-extracted hidden states from a directory of .npy files or .htap.f16 dumps.

    Supported layouts inside `hidden_dir`:
      A. `<group>.npy` with shape [N, n_layers, D] (optional `layer_indices.json`).
      B. `layer_<L>/<group>.npy` with shape [N, D].
      C. `htap_dump.htap.f16` + `htap_dump.meta.json` + `htap_dump.groups.json`
         (where `groups.json` stores `{"tap_layers": [...], "seq_lengths": [...], "groups": [...]}`).
    """
    dpath = Path(hidden_dir)
    if not dpath.is_dir():
        raise ValueError(f"Hidden-state directory does not exist: {dpath}")

    # Layout C: raw F16 htap dump (e.g., tapped directly from a quantized GGUF via libllama)
    htap_files = sorted(dpath.glob("*.htap.f16"))
    if htap_files:
        htap_file = htap_files[0]
        prefix = str(htap_file)[: -len(".htap.f16")]
        meta_path = Path(prefix + ".meta.json")
        grp_path = Path(prefix + ".groups.json")
        if not meta_path.is_file() or not grp_path.is_file():
            raise ValueError(f"Missing companion .meta.json or .groups.json for {htap_file}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        grp_info = json.loads(grp_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not isinstance(grp_info, dict):
            raise ValueError("htap .meta.json and .groups.json must be JSON objects")

        raw_tap_layers = grp_info.get("tap_layers")
        raw_seq_lengths = grp_info.get("seq_lengths")
        raw_seq_groups = grp_info.get("groups")
        layer_offset = grp_info.get("layer_offset", 0)
        n_embd = meta.get("n_embd")
        total_tokens = meta.get("total_tokens")

        if not isinstance(raw_tap_layers, list) or len(raw_tap_layers) == 0 or not all(_is_strict_int(x) for x in raw_tap_layers):
            raise ValueError("htap groups.json 'tap_layers' must be a non-empty list of integers")
        if not _is_strict_int(layer_offset):
            raise ValueError(f"htap groups.json 'layer_offset' must be an integer, got {layer_offset!r}")
        if not all(x + layer_offset >= 0 for x in raw_tap_layers):
            raise ValueError("htap layer index (tap_layer + layer_offset) must be >= 0")
        if not _is_strict_int(n_embd) or n_embd <= 0:
            raise ValueError(f"htap meta.json 'n_embd' must be a positive integer, got {n_embd!r}")
        if (
            not isinstance(raw_seq_lengths, list)
            or len(raw_seq_lengths) == 0
            or not all(_is_strict_int(s) and s > 0 for s in raw_seq_lengths)
        ):
            raise ValueError("htap groups.json 'seq_lengths' must be a non-empty list of positive integers")
        if not isinstance(raw_seq_groups, list) or len(raw_seq_groups) != len(raw_seq_lengths):
            raise ValueError(
                f"htap groups.json length mismatch: len(groups)={len(raw_seq_groups) if isinstance(raw_seq_groups, list) else None} "
                f"!= len(seq_lengths)={len(raw_seq_lengths)}"
            )
        if not _is_strict_int(total_tokens) or total_tokens != sum(raw_seq_lengths):
            raise ValueError(f"Token count mismatch: meta={total_tokens!r} vs sum(seq_lengths)={sum(raw_seq_lengths)}")

        tap_layers: List[int] = list(raw_tap_layers)
        seq_lengths: List[int] = list(raw_seq_lengths)
        seq_groups: List[str] = [str(x) for x in raw_seq_groups]

        expected_bytes = total_tokens * len(tap_layers) * n_embd * 2
        actual_bytes = htap_file.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"htap file size mismatch for {htap_file}: got {actual_bytes} bytes, expected {expected_bytes}"
            )

        mm = np.memmap(htap_file, dtype=np.float16, mode="r", shape=(total_tokens, len(tap_layers), n_embd))
        last = np.empty((len(seq_lengths), len(tap_layers), n_embd), dtype=np.float32)
        off = 0
        for i, slen in enumerate(seq_lengths):
            last[i] = mm[off + slen - 1].astype(np.float32)
            off += slen
        del mm

        per_layer: Dict[int, Dict[str, np.ndarray]] = {}
        grp_indices: Dict[str, List[int]] = {}
        for i, g in enumerate(seq_groups):
            grp_indices.setdefault(g, []).append(i)
        for ti, raw_l in enumerate(tap_layers):
            lid = raw_l + layer_offset
            for g, idxs in grp_indices.items():
                per_layer.setdefault(lid, {})[g] = last[idxs, ti, :]
        return per_layer, max(per_layer.keys()) + 1, n_embd

    # Layout B: layer_<L>/<group>.npy
    layer_dirs = sorted(p for p in dpath.iterdir() if p.is_dir() and re.match(r"^layer_\d+$", p.name))
    if layer_dirs:
        per_layer = {}
        dim: Optional[int] = None
        for ldir in layer_dirs:
            lid = int(ldir.name.split("_", 1)[1])
            for npy in sorted(ldir.glob("*.npy")):
                arr = np.load(str(npy), allow_pickle=False)
                if arr.ndim != 2:
                    raise ValueError(f"Expected 2D [N, D] in {npy}, got {arr.shape}")
                dim = arr.shape[1] if dim is None else dim
                if arr.shape[1] != dim:
                    raise ValueError(f"Inconsistent hidden dim in {npy}: {arr.shape[1]} != {dim}")
                per_layer.setdefault(lid, {})[npy.stem] = arr.astype(np.float32, copy=False)
        if not per_layer or dim is None:
            raise ValueError(f"No .npy files found under {dpath}/layer_*")
        return per_layer, max(per_layer.keys()) + 1, dim

    # Layout A: <group>.npy [N, n_layers, D]
    npy_files = sorted(dpath.glob("*.npy"))
    if npy_files:
        layer_indices: Optional[List[int]] = None
        li_file = dpath / "layer_indices.json"
        if li_file.exists():
            layer_indices = [int(x) for x in json.loads(li_file.read_text(encoding="utf-8"))]
        per_layer = {}
        dim = None
        for npy in npy_files:
            arr = np.load(str(npy), allow_pickle=False)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D [N, n_layers, D] in {npy}, got {arr.shape}")
            _, n_l, d = arr.shape
            lids = layer_indices if layer_indices is not None else list(range(n_l))
            if len(lids) != n_l:
                raise ValueError(f"layer_indices.json length {len(lids)} != {n_l} in {npy}")
            dim = d if dim is None else dim
            if d != dim:
                raise ValueError(f"Inconsistent hidden dim in {npy}: {d} != {dim}")
            for i, lid in enumerate(lids):
                per_layer.setdefault(lid, {})[npy.stem] = arr[:, i, :].astype(np.float32, copy=False)
        return per_layer, max(per_layer.keys()) + 1, dim

    raise ValueError(f"No supported hidden-state files (.npy / .htap.f16) found in {dpath}")


def extract_hidden_states_hf(
    model_id: str,
    prompts_json: str | Path,
    device: str = "auto",
    dtype_str: str = "bf16",
    with_thinking: bool = False,
    save_npz: Optional[str | Path] = None,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], int, int]:
    """Extract last-token post-layer residual states via PyTorch forward hooks."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace extraction (--hf-model) requires 'torch' and 'transformers'. "
            "Install them with: pip install torch transformers"
        ) from exc

    pairs = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
    if isinstance(pairs, dict) and "pairs" in pairs:
        pairs = pairs["pairs"]
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"Prompt JSON {prompts_json} must contain a non-empty list of prompt dicts")

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_str]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    # Locate decoder layer module list (Llama / Qwen / Qwen-VL / MiniCPM / Mistral / Gemma)
    layers_mod = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers_mod = model.model.layers
    elif hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        layers_mod = model.model.language_model.layers
    elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        layers_mod = model.language_model.layers
    elif hasattr(model, "layers"):
        layers_mod = model.layers
    if layers_mod is None:
        raise RuntimeError(
            "Could not locate decoder layers (expected model.model.layers, "
            "model.model.language_model.layers, or model.layers)"
        )

    n_layers = len(layers_mod)
    text_cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(getattr(text_cfg, "hidden_size"))

    captured: Dict[int, np.ndarray] = {}
    handles = []

    def _make_hook(layer_idx: int):
        def _hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            # Capture last token [D] in float32 (handle both 3D [B, T, D] and 2D [T, D])
            last_tok = h[-1, :] if h.ndim == 2 else h[0, -1, :]
            captured[layer_idx] = last_tok.detach().to(torch.float32).cpu().numpy()

        return _hook

    for lid in range(n_layers):
        handles.append(layers_mod[lid].register_forward_hook(_make_hook(lid)))

    def _render_chat(user_text: str, enable_thinking: bool) -> str:
        messages = [{"role": "user", "content": user_text}]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return f"User: {user_text}\nAssistant:"

    group_keys = ["concise", "neutral", "verbose"]
    if with_thinking:
        group_keys += ["concise_think", "neutral_think", "verbose_think"]

    collected: Dict[str, List[np.ndarray]] = {g: [] for g in group_keys}

    warned_think_noop = False
    try:
        model_device = next(model.parameters()).device
        with torch.no_grad():
            for item in pairs:
                for base_g in ("concise", "neutral", "verbose"):
                    if base_g not in item:
                        continue
                    text = _render_chat(str(item[base_g]), enable_thinking=False)
                    inputs = tokenizer(text, return_tensors="pt").to(model_device)
                    captured.clear()
                    model(**inputs, use_cache=False)
                    vec = np.stack([captured[l] for l in range(n_layers)], axis=0)  # [n_layers, D]
                    collected[base_g].append(vec)

                    if with_thinking:
                        think_g = f"{base_g}_think"
                        text_t = _render_chat(str(item[base_g]), enable_thinking=True)
                        if text_t == text and not warned_think_noop:
                            print(
                                "Warning: --with-thinking was requested, but tokenizer chat_template produced "
                                "identical prompts for enable_thinking=True and False; thinking-on states will match "
                                "thinking-off states.",
                                file=sys.stderr,
                            )
                            warned_think_noop = True
                        inputs_t = tokenizer(text_t, return_tensors="pt").to(model_device)
                        captured.clear()
                        model(**inputs_t, use_cache=False)
                        vec_t = np.stack([captured[l] for l in range(n_layers)], axis=0)
                        collected[think_g].append(vec_t)
    finally:
        for h in handles:
            h.remove()

    per_layer: Dict[int, Dict[str, np.ndarray]] = {}
    npz_payload: Dict[str, np.ndarray] = {"layer_indices": np.arange(n_layers, dtype=np.int32)}
    for g, seq_list in collected.items():
        if not seq_list:
            continue
        arr = np.stack(seq_list, axis=0).astype(np.float32)  # [N, n_layers, D]
        npz_payload[g] = arr
        for lid in range(n_layers):
            per_layer.setdefault(lid, {})[g] = arr[:, lid, :]

    if save_npz is not None:
        out_npz = Path(save_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out_npz), **npz_payload)

    return per_layer, n_layers, hidden_size


# ---------------------------------------------------------------------------
# Export & Inspection
# ---------------------------------------------------------------------------


def export_residual_proj_safetensors(
    per_layer_bases: Mapping[int, Tuple[np.ndarray, float]],
    out_path: str | Path,
    sites: Sequence[str] = DEFAULT_SITES,
    dtype: str = "F32",
    metadata: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Write PR #302 compatible .safetensors using identical (B, s) per layer for 3x dedup."""
    if not per_layer_bases:
        raise ValueError("No active layers to export")
    if not sites:
        raise ValueError("At least one projection site is required")
    for site in sites:
        if site not in RECOGNIZED_SUBLAYERS:
            raise ValueError(f"Unrecognized sublayer site '{site}'. Valid: {sorted(RECOGNIZED_SUBLAYERS)}")

    np_dtype = np.float32 if dtype == "F32" else (np.float16 if dtype == "F16" else None)
    if np_dtype is None:
        raise ValueError(f"Unsupported export dtype '{dtype}' (use F32 or F16)")

    tensors: Dict[str, np.ndarray] = {}
    for layer_idx in sorted(per_layer_bases.keys()):
        B, strength = per_layer_bases[layer_idx]
        if not math.isfinite(strength):
            raise ValueError(f"Layer {layer_idx}: strength must be finite, got {strength}")
        B_out = np.ascontiguousarray(B, dtype=np_dtype)
        s_out = np.ascontiguousarray(np.array([strength], dtype=np_dtype))
        for site in sites:
            tensors[f"model.layers.{layer_idx}.{site}.B"] = B_out
            tensors[f"model.layers.{layer_idx}.{site}.s"] = s_out

    n_bytes = write_safetensors(out_path, tensors, metadata=metadata)
    sha256 = hashlib.sha256(Path(out_path).read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "bytes": n_bytes,
        "sha256": sha256,
        "n_tensors": len(tensors),
        "n_layers": len(per_layer_bases),
        "sites": list(sites),
        "dtype": dtype,
    }


def inspect_safetensors(path: str | Path) -> Dict[str, Any]:
    """Validate and summarize an existing residual-projection .safetensors file."""
    p = Path(path)
    tensors, dtypes, metadata, file_bytes, sha256, unrecognized = _read_safetensors_internal(
        p,
        key_filter=lambda k: parse_residual_proj_key(k) is not None,
    )

    # Group by (layer, sublayer_kind)
    by_layer: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for key, arr in tensors.items():
        parsed = parse_residual_proj_key(key)
        if parsed is None:
            unrecognized.append(key)
            continue
        lid, kind, suffix = parsed
        entry = by_layer.setdefault(lid, {}).setdefault(kind, {"strength": 1.0})
        if suffix == "B":
            if (
                arr.ndim != 2
                or arr.shape[0] <= 0
                or arr.shape[1] <= 0
                or arr.shape[1] > min(arr.shape[0], MAX_ALLOWED_RANK)
            ):
                raise ValueError(f"Invalid B shape {arr.shape} for '{key}'")
            entry["B"] = arr
            entry["dtype"] = dtypes[key]
        else:
            if arr.size != 1:
                raise ValueError(f"Strength tensor '{key}' must have 1 element, got shape {arr.shape}")
            entry["strength"] = float(arr.reshape(-1)[0])

    if not by_layer:
        raise ValueError(f"No recognized residual-projection tensors found in {p}")

    dims = set()
    ranks = set()
    strengths = set()
    b_dtypes = set()
    max_orth_err = 0.0
    total_entries = 0
    unique_pairs = 0
    runtime_bytes = 0

    for lid in sorted(by_layer.keys()):
        kinds = by_layer[lid]
        # Verify shared FFN basis invariant enforced by llama_residual_proj::load_safetensors
        if "ffn_moe" in kinds and "ffn_shexp" in kinds:
            b_moe, s_moe = kinds["ffn_moe"].get("B"), kinds["ffn_moe"].get("strength")
            b_sh, s_sh = kinds["ffn_shexp"].get("B"), kinds["ffn_shexp"].get("strength")
            if b_moe is not None and b_sh is not None:
                if b_moe.shape != b_sh.shape or s_moe != s_sh or not np.array_equal(b_moe, b_sh):
                    raise ValueError(
                        f"Layer {lid}: distinct ffn_moe and ffn_shexp bases; "
                        f"llama_residual_proj requires identical shared FFN basis"
                    )

        seen_in_layer: List[Tuple[np.ndarray, float]] = []
        for kind, entry in kinds.items():
            if "B" not in entry:
                raise ValueError(f"Layer {lid} ({kind}): strength (.s) present without basis (.B)")
            B = entry["B"].astype(np.float32, copy=False)
            s = float(entry["strength"])
            d, r = B.shape
            dims.add(d)
            ranks.add(r)
            strengths.add(round(s, 6))
            b_dtypes.add(entry.get("dtype", "F32"))
            gram = B.T @ B
            err = float(np.max(np.abs(gram - np.eye(r, dtype=np.float32))))
            max_orth_err = max(max_orth_err, err)
            total_entries += 1

            matched = any(
                b_prev.shape == B.shape and s_prev == s and np.array_equal(b_prev, B)
                for b_prev, s_prev in seen_in_layer
            )
            if not matched:
                seen_in_layer.append((B, s))
                unique_pairs += 1
                # Runtime allocates both B [D, r] and B_t [r, D] in F32
                runtime_bytes += 2 * d * r * 4

    if len(dims) != 1:
        raise ValueError(f"Inconsistent hidden dimensions across layers: {sorted(dims)}")
    orth_limit = 2.5e-2 if "BF16" in b_dtypes else (5e-3 if "F16" in b_dtypes else 1e-4)
    if max_orth_err >= orth_limit:
        raise ValueError(
            f"Basis columns are not orthonormal: max |B^T B - I| = {max_orth_err:.3e} >= {orth_limit:.1e}"
        )

    active_layers = sorted(by_layer.keys())
    return {
        "path": str(p),
        "file_bytes": file_bytes,
        "sha256": sha256,
        "hidden_dim": next(iter(dims)),
        "active_layers": active_layers,
        "n_layers_active": len(active_layers),
        "layer_range": f"{active_layers[0]}..{active_layers[-1]}",
        "ranks": sorted(ranks),
        "max_rank": max(ranks),
        "strengths": sorted(strengths),
        "total_sublayer_entries": total_entries,
        "unique_dedup_pairs": unique_pairs,
        "dedup_ratio": round(total_entries / max(unique_pairs, 1), 2),
        "runtime_bytes": runtime_bytes,
        "runtime_mib": round(runtime_bytes / (1024 * 1024), 3),
        "max_orth_err": max_orth_err,
        "unrecognized_keys": unrecognized,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Extract or inspect runtime residual projection .safetensors adapters for --residual-proj."
    )
    ap.add_argument("--inspect", metavar="FILE", help="Validate and summarize an existing .safetensors file and exit.")

    src = ap.add_argument_group("Input source (choose one when extracting)")
    src.add_argument("--hidden-npz", metavar="FILE", help="Pre-extracted hidden states (.npz).")
    src.add_argument("--hidden-dir", metavar="DIR", help="Directory of .npy or .htap.f16 hidden-state dumps.")
    src.add_argument("--hf-model", metavar="MODEL", help="HuggingFace model ID or local path for PyTorch hook extraction.")
    src.add_argument("--prompts", metavar="JSON", help="Benign contrastive prompt pairs JSON (required with --hf-model).")
    src.add_argument("--hf-device", default="auto", help="HuggingFace device_map (default: auto).")
    src.add_argument("--hf-dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="HuggingFace load dtype.")
    src.add_argument("--with-thinking", action="store_true", help="Also extract thinking-on hidden states with --hf-model.")
    src.add_argument("--save-hidden-npz", metavar="FILE", help="Cache extracted --hf-model hidden states to .npz.")

    ext = ap.add_argument_group("Extraction & export options")
    ext.add_argument("--out", metavar="FILE", help="Output .safetensors path.")
    ext.add_argument("--mode", choices=["concise_orth", "diff_means"], default="concise_orth", help="Basis construction mode.")
    ext.add_argument("--rank", type=int, default=2, help="Projection rank r (default: 2; HTP fused kernel supports 1..8).")
    ext.add_argument("--layer-start", type=int, default=None, help="First layer index to steer (inclusive).")
    ext.add_argument("--layer-end", type=int, default=None, help="Last layer index to steer (inclusive).")
    ext.add_argument("--strength", type=float, default=0.65, help="Per-layer strength scalar s (default: 0.65).")
    ext.add_argument(
        "--sites",
        default=",".join(DEFAULT_SITES),
        help="Comma-separated projection sites (default: self_attn.o_proj,mlp.shared_expert.down_proj,mlp.experts.down_proj).",
    )
    ext.add_argument("--dtype", choices=["F32", "F16"], default="F32", help="Safetensors storage dtype (default: F32).")
    ext.add_argument("--arch", default="unknown", help="Architecture tag recorded in __metadata__.")
    ext.add_argument("--report-json", metavar="FILE", help="Optional path to write full JSON diagnostics report.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.inspect:
        summary = inspect_safetensors(args.inspect)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    sources = [bool(args.hidden_npz), bool(args.hidden_dir), bool(args.hf_model)]
    if sum(sources) != 1:
        ap.error("Specify exactly one of --hidden-npz, --hidden-dir, or --hf-model (or use --inspect FILE).")
    if not args.out:
        ap.error("--out FILE is required when extracting.")

    if args.hidden_npz:
        per_layer, n_layers, hidden_dim = load_hidden_states_npz(args.hidden_npz)
    elif args.hidden_dir:
        per_layer, n_layers, hidden_dim = load_hidden_states_dir(args.hidden_dir)
    else:
        if not args.prompts:
            ap.error("--prompts JSON is required when using --hf-model.")
        per_layer, n_layers, hidden_dim = extract_hidden_states_hf(
            args.hf_model,
            args.prompts,
            device=args.hf_device,
            dtype_str=args.hf_dtype,
            with_thinking=args.with_thinking,
            save_npz=args.save_hidden_npz,
        )

    avail_layers = sorted(per_layer.keys())
    l_start = args.layer_start if args.layer_start is not None else max(avail_layers[0], int(round(n_layers * 0.20)))
    l_end = args.layer_end if args.layer_end is not None else min(avail_layers[-1], int(round(n_layers * 0.85)))
    if l_start > l_end:
        raise ValueError(f"Invalid layer range: layer_start ({l_start}) > layer_end ({l_end})")

    sites = [s.strip() for s in args.sites.split(",") if s.strip()]
    per_layer_bases: Dict[int, Tuple[np.ndarray, float]] = {}
    diagnostics: List[Dict[str, Any]] = []

    print(
        f"Extracting residual projection (mode={args.mode}, rank={args.rank}, "
        f"layers={l_start}..{l_end}/{n_layers}, D={hidden_dim}, s={args.strength:.3f})"
    )
    print(f"{'L':>3s} | {'active':>6s} | {'orth_err':>9s} | {'u1.mu_c':>9s} | {'u1.mu_n':>9s} | {'u1.mu_v':>9s} | basis")

    for lid in avail_layers:
        B, diag = compute_layer_basis(per_layer[lid], mode=args.mode, rank=args.rank)
        is_active = l_start <= lid <= l_end
        diag["layer"] = lid
        diag["active"] = is_active
        diagnostics.append(diag)

        u1c = f"{diag['u1_dot_concise']:9.4f}"
        u1n = f"{diag['u1_dot_neutral']:9.2f}" if diag["u1_dot_neutral"] is not None else f"{'n/a':>9s}"
        u1v = f"{diag['u1_dot_verbose']:9.2f}" if diag["u1_dot_verbose"] is not None else f"{'n/a':>9s}"
        mark = "YES" if is_active else "-"
        print(f"{lid:3d} | {mark:>6s} | {diag['orth_err']:9.2e} | {u1c} | {u1n} | {u1v} | {','.join(diag['basis_desc'])}")

        if is_active:
            per_layer_bases[lid] = (B, float(args.strength))

    if not per_layer_bases:
        raise ValueError(f"No available layers fell within [{l_start}, {l_end}] (available: {avail_layers[0]}..{avail_layers[-1]})")

    export_info = export_residual_proj_safetensors(
        per_layer_bases,
        args.out,
        sites=sites,
        dtype=args.dtype,
        metadata={
            "arch": args.arch,
            "purpose": "benign_representation_steering",
            "mode": args.mode,
            "rank": str(args.rank),
            "layers": f"{l_start}..{l_end}",
            "strength": f"{args.strength:.4f}",
        },
    )
    verify_info = inspect_safetensors(args.out)

    print(
        f"\nExported {export_info['path']}: {export_info['bytes']:,} bytes "
        f"({export_info['bytes'] / (1024 * 1024):.3f} MiB), {export_info['n_tensors']} tensors, "
        f"dedup={verify_info['dedup_ratio']}x (runtime={verify_info['runtime_mib']:.3f} MiB), "
        f"max_orth_err={verify_info['max_orth_err']:.2e}, sha256={export_info['sha256']}"
    )

    if args.report_json:
        report = {
            "export": export_info,
            "inspect": verify_info,
            "layers": diagnostics,
        }
        rep_path = Path(args.report_json)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
