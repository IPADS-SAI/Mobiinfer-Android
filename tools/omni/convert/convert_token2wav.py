#!/usr/bin/env python3
"""Convert MiniCPM-o 5.5 Token2Wav checkpoints to GGUF files + optional prompt bundle.

Converts ``assets/token2wav_causal_vocoder/`` into the GGUF files expected by
``tools/omni/token2wav/`` (all tensors stored in F32 with raw PyTorch C-contiguous
layout; GGUF automatically reverses dimensions into ggml ``ne[0..3]`` order):

1. ``encoder.gguf``        <- ``flow.pt`` ``encoder.*`` (strip ``encoder.`` prefix)
2. ``flow_matching.gguf``  <- ``flow.pt`` ``decoder.estimator.*`` (strip ``decoder.`` prefix;
                              keys remain ``estimator.*``)
3. ``flow_extra.gguf``     <- ``flow.pt`` ``input_embedding.weight``,
                              ``spk_embed_affine_layer.{weight,bias}``,
                              ``encoder_proj.{weight,bias}``
4. ``causal_hift.gguf``    <- ``hift.pt`` (weight_norm folded into ``.weight``;
                              GGUF KV ``hift.causal=true``, ``hift.conv_pre_look_right=4``)
5. ``hifigan2.gguf``       <- optional ``hift_original.pt`` (weight_norm folded into ``.weight``;
                              GGUF KV ``hift.causal=false``, ``hift.conv_pre_look_right=0``)
6. Prompt bundle (optional, with ``--ref-wav <path.wav>``):
   - ``spk_f32.bin``            [192] float32 via ``campplus.onnx``
   - ``prompt_tokens_i32.bin``  [T_tok] int32 via ``speech_tokenizer_v2_25hz.onnx``
   - ``prompt_mel_btc_f32.bin`` [T_mel, 80] float32 (24 kHz Matcha mel, ``T_mel=(T_tok-3)*2``)
   Pass the resulting bundle to ``Token2Mel::start_stream_with_prompt`` with
   ``T2W_EXPORT_CACHE_DIR=<out_dir>`` to produce bit-exact ``prompt_cache.gguf``.

Usage:
    python tools/omni/convert/convert_token2wav.py \\
        --model-dir /path/to/MiniCPM-o-5_5 \\
        --output-dir /path/to/out/token2wav-gguf \\
        [--ref-wav /path/to/ref.wav]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing the in-repo gguf-py package without a separate pip install.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_GGUF_PY_DIR = _REPO_ROOT / "gguf-py"
if _GGUF_PY_DIR.is_dir() and str(_GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY_DIR))

from gguf import GGUFWriter  # noqa: E402

# GGUF file_type enum values
LLAMA_FTYPE_ALL_F32 = 0
LLAMA_FTYPE_MOSTLY_F16 = 1

# Exact keys required by flowExtraModelLoaderGGUF / bind_flow_extra_weights
FLOW_EXTRA_KEYS = (
    "input_embedding.weight",
    "spk_embed_affine_layer.weight",
    "spk_embed_affine_layer.bias",
    "encoder_proj.weight",
    "encoder_proj.bias",
)


# ---------------------------------------------------------------------------
# Helpers: checkpoint loading, YAML scalar reading, weight_norm folding
# ---------------------------------------------------------------------------


def _load_torch_state_dict(pt_path: Path) -> dict[str, np.ndarray]:
    """Load a PyTorch checkpoint and return a flat dict of float32 numpy arrays."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`torch`) is required to convert .pt checkpoints to GGUF."
        ) from exc

    try:
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(str(pt_path), map_location="cpu")
    except Exception:
        # Fallback for checkpoints containing non-tensor metadata objects
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict):
        for container_key in ("state_dict", "model", "generator", "flow"):
            if container_key in ckpt and isinstance(ckpt[container_key], dict):
                ckpt = ckpt[container_key]
                break

    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict state_dict in {pt_path}, got {type(ckpt).__name__}")

    out: dict[str, np.ndarray] = {}
    for k, v in ckpt.items():
        if hasattr(v, "detach"):
            arr = v.detach().cpu().to(torch.float32).numpy()
            out[k] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def _parse_yaml_scalars(yaml_path: Path) -> dict[str, str]:
    """Extract simple ``key: value`` scalars without requiring HyperPyYAML."""
    scalars: dict[str, str] = {}
    if not yaml_path.is_file():
        return scalars
    line_re = re.compile(r"^\s*([A-Za-z0-9_]+)\s*:\s*([^#!][^#]*?)\s*(?:#.*)?$")
    with yaml_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = line_re.match(line)
            if m:
                key, val = m.group(1), m.group(2).strip().strip("'\"")
                if val:
                    scalars[key] = val
    return scalars


def fold_weight_norm(g: np.ndarray, v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Fold PyTorch weight_norm ``(g=original0, v=original1)`` into a single weight tensor.

    Computes ``w = g * v / (||v||_per_dim + eps)`` in float64 and casts back to float32.
    For both Conv1d ``[Cout, Cin, K]`` and ConvTranspose1d ``[Cin, Cout, K]``, PyTorch's
    default ``dim=0`` stores ``original0`` with shape ``(D0, 1, 1)``, so the L2 norm is
    taken over axes ``(1, 2)``.  The normalized axis is inferred from ``g.shape`` so any
    weight_norm dim is handled cleanly.
    """
    if g.ndim != v.ndim:
        raise ValueError(f"weight_norm rank mismatch: g.shape={g.shape}, v.shape={v.shape}")

    non_singleton = [ax for ax, sz in enumerate(g.shape) if sz != 1]
    if len(non_singleton) == 1:
        dim = non_singleton[0]
    elif len(non_singleton) == 0:
        dim = 0
    else:
        raise ValueError(f"Unexpected weight_norm magnitude shape {g.shape} for v shape {v.shape}")

    if g.shape[dim] != v.shape[dim]:
        raise ValueError(f"weight_norm dim {dim} mismatch: g.shape={g.shape}, v.shape={v.shape}")

    g64 = g.astype(np.float64, copy=False)
    v64 = v.astype(np.float64, copy=False)
    reduce_axes = tuple(ax for ax in range(v64.ndim) if ax != dim)
    v_norm = np.linalg.norm(v64, axis=reduce_axes, keepdims=True)
    w = g64 * (v64 / (v_norm + eps))
    return np.ascontiguousarray(w, dtype=np.float32)


def fold_all_weight_norms(tensors: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    """Fold all PyTorch weight_norm pairs (both new parametrizations and legacy weight_g/v)."""
    out: dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    n_folded = 0

    suffix_orig0 = ".parametrizations.weight.original0"
    suffix_orig1 = ".parametrizations.weight.original1"

    for key in sorted(tensors.keys()):
        if key in consumed:
            continue

        if key.endswith(suffix_orig0):
            prefix = key[: -len(suffix_orig0)]
            key1 = prefix + suffix_orig1
            if key1 not in tensors:
                raise KeyError(f"Found {key} without matching {key1}")
            out[prefix + ".weight"] = fold_weight_norm(tensors[key], tensors[key1])
            consumed.add(key)
            consumed.add(key1)
            n_folded += 1
        elif key.endswith(suffix_orig1):
            prefix = key[: -len(suffix_orig1)]
            key0 = prefix + suffix_orig0
            if key0 not in tensors:
                raise KeyError(f"Found {key} without matching {key0}")
            # Will be handled when key0 is visited (already sorted before key1)
            continue
        elif key.endswith(".weight_g"):
            prefix = key[: -len(".weight_g")]
            key_v = prefix + ".weight_v"
            if key_v not in tensors:
                raise KeyError(f"Found {key} without matching {key_v}")
            out[prefix + ".weight"] = fold_weight_norm(tensors[key], tensors[key_v])
            consumed.add(key)
            consumed.add(key_v)
            n_folded += 1
        elif key.endswith(".weight_v"):
            prefix = key[: -len(".weight_v")]
            key_g = prefix + ".weight_g"
            if key_g not in tensors:
                raise KeyError(f"Found {key} without matching {key_g}")
            continue
        else:
            out[key] = np.ascontiguousarray(tensors[key], dtype=np.float32)

    return out, n_folded


def hift_tensors_to_f16(tensors: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    """Convert 3D Conv1d / ConvTranspose1d weights to F16 while keeping 1D/2D sensitive tensors in F32.

    Specifically:
    - All 3D ``*.weight`` tensors (Conv1d / ConvTranspose1d kernels) -> ``np.float16``
    - All 1D ``*.bias`` / Snake ``*.alpha`` tensors and 2D F0/harmonic linear heads -> ``np.float32``
    """
    out: dict[str, np.ndarray] = {}
    n_f16 = 0
    for tname, arr in tensors.items():
        if arr.ndim == 3 and tname.endswith(".weight"):
            out[tname] = np.ascontiguousarray(arr, dtype=np.float16)
            n_f16 += 1
        else:
            out[tname] = np.ascontiguousarray(arr, dtype=np.float32)
    return out, n_f16


def _write_gguf(
    out_path: Path,
    arch: str,
    name: str,
    tensors: dict[str, np.ndarray],
    kv_items: list[tuple[str, str, Any]] | None = None,
    *,
    file_type: int = LLAMA_FTYPE_ALL_F32,
) -> None:
    """Write a dictionary of F32/F16 tensors and KV metadata to a GGUF v3 file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(path=out_path, arch=arch)
    writer.add_name(name)
    writer.add_file_type(file_type)

    if kv_items:
        for k, vtype, val in kv_items:
            if vtype == "bool":
                writer.add_bool(k, bool(val))
            elif vtype == "int32":
                writer.add_int32(k, int(val))
            elif vtype == "uint32":
                writer.add_uint32(k, int(val))
            elif vtype == "float32":
                writer.add_float32(k, float(val))
            elif vtype == "string":
                writer.add_string(k, str(val))
            else:
                raise ValueError(f"Unsupported KV type: {vtype}")

    for tname in sorted(tensors.keys()):
        src = tensors[tname]
        target_dtype = np.float16 if src.dtype == np.float16 else np.float32
        arr = np.ascontiguousarray(src, dtype=target_dtype)
        if len(tname.encode("utf-8")) >= 64:
            raise ValueError(f"Tensor name exceeds GGML 64-byte limit ({len(tname)}): {tname}")
        writer.add_tensor(name=tname, tensor=arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[wrote] {out_path} ({len(tensors)} tensors, {size_mb:.2f} MiB)")


# ---------------------------------------------------------------------------
# Tensor-list validators matching tools/omni/token2wav/token2wav-impl.cpp
# ---------------------------------------------------------------------------


def _expected_encoder_keys(num_blocks: int, num_up_blocks: int) -> set[str]:
    req: set[str] = {
        "embed.out.0.weight",
        "embed.out.0.bias",
        "embed.out.1.weight",
        "embed.out.1.bias",
        "pre_lookahead_layer.conv1.weight",
        "pre_lookahead_layer.conv1.bias",
        "pre_lookahead_layer.conv2.weight",
        "pre_lookahead_layer.conv2.bias",
        "up_layer.conv.weight",
        "up_layer.conv.bias",
        "up_embed.out.0.weight",
        "up_embed.out.0.bias",
        "up_embed.out.1.weight",
        "up_embed.out.1.bias",
        "after_norm.weight",
        "after_norm.bias",
    }
    for prefix, count in (("encoders", num_blocks), ("up_encoders", num_up_blocks)):
        for i in range(count):
            p = f"{prefix}.{i}"
            req.update(
                {
                    f"{p}.norm_ff.weight",
                    f"{p}.norm_ff.bias",
                    f"{p}.norm_mha.weight",
                    f"{p}.norm_mha.bias",
                    f"{p}.self_attn.linear_q.weight",
                    f"{p}.self_attn.linear_q.bias",
                    f"{p}.self_attn.linear_k.weight",
                    f"{p}.self_attn.linear_k.bias",
                    f"{p}.self_attn.linear_v.weight",
                    f"{p}.self_attn.linear_v.bias",
                    f"{p}.self_attn.linear_out.weight",
                    f"{p}.self_attn.linear_out.bias",
                    f"{p}.self_attn.linear_pos.weight",
                    f"{p}.self_attn.pos_bias_u",
                    f"{p}.self_attn.pos_bias_v",
                    f"{p}.feed_forward.w_1.weight",
                    f"{p}.feed_forward.w_1.bias",
                    f"{p}.feed_forward.w_2.weight",
                    f"{p}.feed_forward.w_2.bias",
                }
            )
    return req


def _expected_flow_matching_keys(depth: int) -> set[str]:
    req: set[str] = {
        "estimator.t_embedder.mlp.0.weight",
        "estimator.t_embedder.mlp.0.bias",
        "estimator.t_embedder.mlp.2.weight",
        "estimator.t_embedder.mlp.2.bias",
        "estimator.in_proj.weight",
        "estimator.in_proj.bias",
        "estimator.final_layer.adaLN_modulation.1.weight",
        "estimator.final_layer.adaLN_modulation.1.bias",
        "estimator.final_layer.linear.weight",
        "estimator.final_layer.linear.bias",
    }
    for i in range(depth):
        p = f"estimator.blocks.{i}"
        req.update(
            {
                f"{p}.adaLN_modulation.1.weight",
                f"{p}.adaLN_modulation.1.bias",
                f"{p}.attn.to_q.weight",
                f"{p}.attn.to_q.bias",
                f"{p}.attn.to_k.weight",
                f"{p}.attn.to_k.bias",
                f"{p}.attn.to_v.weight",
                f"{p}.attn.to_v.bias",
                f"{p}.attn.q_norm.weight",
                f"{p}.attn.q_norm.bias",
                f"{p}.attn.k_norm.weight",
                f"{p}.attn.k_norm.bias",
                f"{p}.attn.proj.weight",
                f"{p}.attn.proj.bias",
                f"{p}.conv.block.1.weight",
                f"{p}.conv.block.1.bias",
                f"{p}.conv.block.3.weight",
                f"{p}.conv.block.3.bias",
                f"{p}.conv.block.6.weight",
                f"{p}.conv.block.6.bias",
                f"{p}.mlp.fc1.weight",
                f"{p}.mlp.fc1.bias",
                f"{p}.mlp.fc2.weight",
                f"{p}.mlp.fc2.bias",
            }
        )
    return req


def _expected_hift_keys() -> set[str]:
    req: set[str] = {
        "f0_predictor.condnet.0.weight",
        "f0_predictor.condnet.0.bias",
        "f0_predictor.condnet.2.weight",
        "f0_predictor.condnet.2.bias",
        "f0_predictor.condnet.4.weight",
        "f0_predictor.condnet.4.bias",
        "f0_predictor.condnet.6.weight",
        "f0_predictor.condnet.6.bias",
        "f0_predictor.condnet.8.weight",
        "f0_predictor.condnet.8.bias",
        "f0_predictor.classifier.weight",
        "f0_predictor.classifier.bias",
        "m_source.l_linear.weight",
        "m_source.l_linear.bias",
        "conv_pre.weight",
        "conv_pre.bias",
        "conv_post.weight",
        "conv_post.bias",
    }
    for i in range(3):
        req.add(f"ups.{i}.weight")
        req.add(f"ups.{i}.bias")
        req.add(f"source_downs.{i}.weight")
        req.add(f"source_downs.{i}.bias")
        for j in range(3):
            req.add(f"source_resblocks.{i}.convs1.{j}.weight")
            req.add(f"source_resblocks.{i}.convs1.{j}.bias")
            req.add(f"source_resblocks.{i}.convs2.{j}.weight")
            req.add(f"source_resblocks.{i}.convs2.{j}.bias")
            req.add(f"source_resblocks.{i}.activations1.{j}.alpha")
            req.add(f"source_resblocks.{i}.activations2.{j}.alpha")
    for idx in range(9):
        for j in range(3):
            req.add(f"resblocks.{idx}.convs1.{j}.weight")
            req.add(f"resblocks.{idx}.convs1.{j}.bias")
            req.add(f"resblocks.{idx}.convs2.{j}.weight")
            req.add(f"resblocks.{idx}.convs2.{j}.bias")
            req.add(f"resblocks.{idx}.activations1.{j}.alpha")
            req.add(f"resblocks.{idx}.activations2.{j}.alpha")
    return req


def _infer_max_index(keys: set[str], pattern: str) -> int:
    rx = re.compile(pattern)
    max_idx = -1
    for k in keys:
        m = rx.match(k)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


# ---------------------------------------------------------------------------
# Converters: flow.pt -> encoder/flow_matching/flow_extra; hift.pt -> vocoder
# ---------------------------------------------------------------------------


def convert_flow(flow_pt: Path, out_dir: Path) -> dict[str, Path]:
    """Convert ``flow.pt`` into ``encoder.gguf``, ``flow_matching.gguf``, ``flow_extra.gguf``."""
    print(f"[flow] Loading {flow_pt} ...")
    raw = _load_torch_state_dict(flow_pt)
    state, n_folded = fold_all_weight_norms(raw)
    if n_folded:
        print(f"[flow] Folded {n_folded} weight_norm layers")

    encoder_tensors: dict[str, np.ndarray] = {}
    fm_tensors: dict[str, np.ndarray] = {}
    extra_tensors: dict[str, np.ndarray] = {}
    skipped_keys: list[str] = []

    for k, v in state.items():
        if k.startswith("encoder."):
            sub = k[len("encoder.") :]
            # Skip non-weight sinusoidal PE buffers (recomputed at runtime)
            if sub.endswith(".pos_enc.pe") or sub == "pos_enc.pe":
                skipped_keys.append(k)
                continue
            encoder_tensors[sub] = v
        elif k.startswith("decoder.estimator."):
            sub = k[len("decoder.") :]  # Keep "estimator.*" prefix
            fm_tensors[sub] = v
        elif k in FLOW_EXTRA_KEYS:
            extra_tensors[k] = v
        else:
            skipped_keys.append(k)

    if skipped_keys:
        print(f"[flow] Skipped {len(skipped_keys)} non-weight/unused buffer keys: {skipped_keys[:8]}")

    # 1) Validate & write encoder.gguf
    num_blocks = _infer_max_index(set(encoder_tensors.keys()), r"^encoders\.(\d+)\.")
    num_up_blocks = _infer_max_index(set(encoder_tensors.keys()), r"^up_encoders\.(\d+)\.")
    req_enc = _expected_encoder_keys(num_blocks, num_up_blocks)
    missing_enc = sorted(req_enc - set(encoder_tensors.keys()))
    if missing_enc:
        raise KeyError(f"encoder.gguf missing required tensors ({len(missing_enc)}): {missing_enc[:10]}")

    pre_lookahead_len = int(encoder_tensors["pre_lookahead_layer.conv1.weight"].shape[-1]) - 1
    enc_path = out_dir / "encoder.gguf"
    _write_gguf(
        enc_path,
        arch="cosyvoice2_encoder",
        name="MiniCPM-o-5.5-FlowEncoder",
        tensors=encoder_tensors,
        kv_items=[
            ("encoder.num_blocks", "int32", num_blocks),
            ("encoder.num_up_blocks", "int32", num_up_blocks),
            ("encoder.pre_lookahead_len", "int32", pre_lookahead_len),
        ],
    )

    # 2) Validate & write flow_matching.gguf
    depth = _infer_max_index(set(fm_tensors.keys()), r"^estimator\.blocks\.(\d+)\.")
    req_fm = _expected_flow_matching_keys(depth)
    missing_fm = sorted(req_fm - set(fm_tensors.keys()))
    if missing_fm:
        raise KeyError(f"flow_matching.gguf missing required tensors ({len(missing_fm)}): {missing_fm[:10]}")

    in_proj_w = fm_tensors["estimator.in_proj.weight"]
    final_w = fm_tensors["estimator.final_layer.linear.weight"]
    fm_path = out_dir / "flow_matching.gguf"
    _write_gguf(
        fm_path,
        arch="cosyvoice2_dit",
        name="MiniCPM-o-5.5-FlowMatchingDiT",
        tensors=fm_tensors,
        kv_items=[
            ("dit.depth", "int32", depth),
            ("dit.hidden_size", "int32", int(in_proj_w.shape[0])),
            ("dit.in_channels", "int32", int(in_proj_w.shape[1])),
            ("dit.out_channels", "int32", int(final_w.shape[0])),
        ],
    )

    # 3) Validate & write flow_extra.gguf
    missing_extra = [k for k in FLOW_EXTRA_KEYS if k not in extra_tensors]
    if missing_extra:
        raise KeyError(f"flow_extra.gguf missing required tensors: {missing_extra}")

    emb_w = extra_tensors["input_embedding.weight"]
    spk_w = extra_tensors["spk_embed_affine_layer.weight"]
    prj_w = extra_tensors["encoder_proj.weight"]
    extra_path = out_dir / "flow_extra.gguf"
    _write_gguf(
        extra_path,
        arch="cosyvoice2_flow_extra",
        name="MiniCPM-o-5.5-FlowExtra",
        tensors=extra_tensors,
        kv_items=[
            ("flow.vocab_size", "int32", int(emb_w.shape[0])),
            ("flow.input_size", "int32", int(emb_w.shape[1])),
            ("flow.spk_embed_dim", "int32", int(spk_w.shape[1])),
            ("flow.output_size", "int32", int(prj_w.shape[0])),
        ],
    )

    return {
        "encoder": enc_path,
        "flow_matching": fm_path,
        "flow_extra": extra_path,
    }


def convert_hift(
    hift_pt: Path,
    out_path: Path,
    *,
    is_causal: bool,
    conv_pre_look_right: int,
    config_scalars: dict[str, str] | None = None,
    weight_dtype: str = "f32",
) -> Path:
    """Convert ``hift.pt`` (causal) or ``hift_original.pt`` (legacy) to GGUF (F32 or mixed F16)."""
    if weight_dtype not in ("f32", "f16"):
        raise ValueError(f"Unsupported HiFT weight_dtype: {weight_dtype} (expected 'f32' or 'f16')")
    tag = "causal_hift" if is_causal else "hifigan2"
    if weight_dtype == "f16":
        tag = f"{tag}-F16"
    print(f"[{tag}] Loading {hift_pt} ...")
    raw = _load_torch_state_dict(hift_pt)
    tensors, n_folded = fold_all_weight_norms(raw)
    print(f"[{tag}] Folded {n_folded} weight_norm layers ({len(raw)} -> {len(tensors)} tensors)")

    # Validate no residual weight_norm parametrization keys remain
    leftover_wn = [
        k for k in tensors if "parametrizations." in k or k.endswith((".weight_g", ".weight_v"))
    ]
    if leftover_wn:
        raise ValueError(f"[{tag}] Unfolded weight_norm keys remain: {leftover_wn[:5]}")

    req = _expected_hift_keys()
    missing = sorted(req - set(tensors.keys()))
    if missing:
        raise KeyError(f"[{tag}] Missing required HiFT tensors ({len(missing)}): {missing[:10]}")

    extra = sorted(set(tensors.keys()) - req)
    if extra:
        print(f"[{tag}] Warning: {len(extra)} unexpected tensors included: {extra[:8]}")

    # Sanity-check ups.0 layout against causal flag:
    # - CausalHiFT uses Conv1d [Cout=256, Cin=512, K=16] (shape[0] < shape[1])
    # - Legacy HiFT uses ConvTranspose1d [Cin=512, Cout=256, K=16] (shape[0] > shape[1])
    up0_shape = tensors["ups.0.weight"].shape
    if is_causal and up0_shape[0] > up0_shape[1]:
        print(
            f"[{tag}] WARNING: ups.0.weight shape {up0_shape} looks like legacy ConvTranspose1d "
            f"(Cin>Cout), not CausalHiFT Conv1d (Cout<Cin)!"
        )
    elif (not is_causal) and up0_shape[0] < up0_shape[1]:
        print(
            f"[{tag}] WARNING: ups.0.weight shape {up0_shape} looks like CausalHiFT Conv1d "
            f"(Cout<Cin), not legacy ConvTranspose1d (Cin>Cout)!"
        )

    cfg = config_scalars or {}
    sample_rate = int(cfg.get("sample_rate", 24000))
    in_channels = int(cfg.get("in_channels", 80))
    base_channels = int(cfg.get("base_channels", 512))
    nb_harmonics = int(cfg.get("nb_harmonics", 8))
    istft_n_fft = int(cfg.get("n_fft", 16)) if int(cfg.get("n_fft", 16)) <= 64 else 16
    istft_hop_len = int(cfg.get("hop_len", 4))
    lrelu_slope = float(cfg.get("lrelu_slope", 0.1))
    audio_limit = float(cfg.get("audio_limit", 0.99))

    kv_items: list[tuple[str, str, Any]] = [
        ("hift.causal", "bool", is_causal),
        ("hift.conv_pre_look_right", "int32", conv_pre_look_right if is_causal else 0),
        ("hift.sample_rate", "int32", sample_rate),
        ("hift.in_channels", "int32", in_channels),
        ("hift.base_channels", "int32", base_channels),
        ("hift.nb_harmonics", "int32", nb_harmonics),
        ("hift.istft_n_fft", "int32", istft_n_fft),
        ("hift.istft_hop_len", "int32", istft_hop_len),
        ("hift.lrelu_slope", "float32", lrelu_slope),
        ("hift.audio_limit", "float32", audio_limit),
    ]

    file_type = LLAMA_FTYPE_ALL_F32
    out_tensors = tensors
    if weight_dtype == "f16":
        out_tensors, n_f16 = hift_tensors_to_f16(tensors)
        file_type = LLAMA_FTYPE_MOSTLY_F16
        print(
            f"[{tag}] Converted {n_f16}/{len(out_tensors)} 3D Conv weights to F16 "
            f"(kept {len(out_tensors) - n_f16} bias/alpha/head tensors in F32)"
        )

    _write_gguf(
        out_path,
        arch="hift",
        name="MiniCPM-o-5.5-CausalHiFT" if is_causal else "MiniCPM-o-5.5-HiFT",
        tensors=out_tensors,
        kv_items=kv_items,
        file_type=file_type,
    )
    return out_path


# ---------------------------------------------------------------------------
# Prompt bundle extraction (--ref-wav): campplus + speech_tokenizer_v2 + 24kHz mel
# ---------------------------------------------------------------------------


def _load_audio_mono_f32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load audio file as mono float32 in [-1.0, 1.0]."""
    try:
        import soundfile as sf

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        return np.ascontiguousarray(audio, dtype=np.float32), int(sr)
    except ImportError:
        pass

    try:
        import torchaudio

        wav_t, sr = torchaudio.load(str(wav_path))
        if wav_t.shape[0] > 1:
            wav_t = wav_t.mean(dim=0, keepdim=True)
        return np.ascontiguousarray(wav_t.squeeze(0).numpy(), dtype=np.float32), int(sr)
    except ImportError:
        pass

    # Fallback: stdlib wave reader for uncompressed PCM WAV
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(
            f"Unsupported WAV sample width {sampwidth} bytes (install `soundfile` or `torchaudio`)."
        )

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _resample_f32(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio from orig_sr to target_sr."""
    if orig_sr == target_sr:
        return np.ascontiguousarray(audio, dtype=np.float32)

    try:
        import torch
        import torchaudio

        t = torch.from_numpy(audio).unsqueeze(0)
        out = torchaudio.functional.resample(t, orig_sr, target_sr).squeeze(0).numpy()
        return np.ascontiguousarray(out, dtype=np.float32)
    except ImportError:
        pass

    try:
        from scipy.signal import resample_poly

        g = math.gcd(orig_sr, target_sr)
        out = resample_poly(audio.astype(np.float64), target_sr // g, orig_sr // g)
        return np.ascontiguousarray(out, dtype=np.float32)
    except ImportError:
        pass

    try:
        import librosa

        out = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
        return np.ascontiguousarray(out, dtype=np.float32)
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot resample audio from {orig_sr} Hz to {target_sr} Hz: "
            "install `torchaudio`, `scipy`, or `librosa`."
        ) from exc


def _slaney_mel_filterbank(
    sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None
) -> np.ndarray:
    """Slaney-normalized mel filterbank identical to librosa.filters.mel(htk=False, norm='slaney')."""
    if fmax is None:
        fmax = float(sr) / 2.0

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        if hz < min_log_hz:
            return hz / f_sp
        return min_log_mel + math.log(hz / min_log_hz) / logstep

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        hz = mels * f_sp
        log_region = mels >= min_log_mel
        hz[log_region] = min_log_hz * np.exp(logstep * (mels[log_region] - min_log_mel))
        return hz

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    hz_points = mel_to_hz(mel_points)
    fftfreqs = np.linspace(0.0, float(sr) / 2.0, 1 + n_fft // 2, dtype=np.float64)

    fdiff = np.diff(hz_points)
    ramps = hz_points[:, None] - fftfreqs[None, :]

    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization
    enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _kaldi_fbank_80_16k(wav_16k: np.ndarray) -> np.ndarray:
    """Compute 80-bin Kaldi log-mel fbank at 16 kHz with per-bin mean subtraction.

    Uses ``torchaudio.compliance.kaldi.fbank`` when available for exact parity with
    CosyVoice2/3D-Speaker CamPlus, with a pure-NumPy Kaldi-compatible fallback.
    Returns shape ``[T_frames, 80]`` float32.
    """
    try:
        import torch
        import torchaudio.compliance.kaldi as kaldi

        speech = torch.from_numpy(wav_16k).unsqueeze(0).to(torch.float32)
        feat = kaldi.fbank(speech, num_mel_bins=80, dither=0.0, sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        return np.ascontiguousarray(feat.numpy(), dtype=np.float32)
    except ImportError:
        pass

    # Pure-NumPy Kaldi fbank fallback (25ms Povey window, 10ms shift, preemph=0.97, 80 HTK mel bins)
    sr = 16000
    frame_len = 400
    frame_shift = 160
    n_fft = 512
    num_mels = 80
    low_freq = 20.0
    high_freq = float(sr) / 2.0
    preemph = 0.97

    if len(wav_16k) < frame_len:
        raise ValueError(f"Audio too short for Kaldi fbank: {len(wav_16k)} < {frame_len} samples")

    n_frames = 1 + (len(wav_16k) - frame_len) // frame_shift
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * frame_shift)[:, None]
    frames = wav_16k[idx].astype(np.float64)

    # Remove DC offset per frame
    frames -= frames.mean(axis=1, keepdims=True)
    # Preemphasis (Kaldi style: x[0] = (1 - a) * x[0], x[n] = x[n] - a * x[n-1])
    pre = np.empty_like(frames)
    pre[:, 0] = (1.0 - preemph) * frames[:, 0]
    pre[:, 1:] = frames[:, 1:] - preemph * frames[:, :-1]

    # Povey window: (0.5 - 0.5 * cos(2*pi*n / (N - 1))) ** 0.85
    n = np.arange(frame_len, dtype=np.float64)
    povey = np.power(0.5 - 0.5 * np.cos(2.0 * math.pi * n / (frame_len - 1)), 0.85)
    pre *= povey[None, :]

    spec = np.fft.rfft(pre, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2)

    # Kaldi HTK mel scale: mel(f) = 1127 * ln(1 + f / 700)
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    mel_bins = np.linspace(mel_low, mel_high, num_mels + 2)
    fft_freqs = np.linspace(0.0, float(sr) / 2.0, n_fft // 2 + 1)
    fft_mels = 1127.0 * np.log(1.0 + fft_freqs / 700.0)

    fb = np.zeros((num_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(num_mels):
        left, center, right = mel_bins[i], mel_bins[i + 1], mel_bins[i + 2]
        up = (fft_mels - left) / (center - left)
        down = (right - fft_mels) / (right - center)
        fb[i] = np.maximum(0.0, np.minimum(up, down))

    mel_energies = power @ fb.T
    eps = float(np.finfo(np.float32).eps)
    feat = np.log(np.maximum(mel_energies, eps)).astype(np.float32)
    feat -= feat.mean(axis=0, keepdims=True)
    return np.ascontiguousarray(feat, dtype=np.float32)


def _whisper_log_mel_128_16k(wav_16k: np.ndarray) -> np.ndarray:
    """Compute Whisper 128-mel log spectrogram at 16 kHz for ``speech_tokenizer_v2_25hz.onnx``.

    Matches ``whisper.log_mel_spectrogram(audio, n_mels=128)``.
    Returns shape ``[1, 128, T_frames]`` float32.
    """
    n_fft = 400
    hop_length = 160
    n_mels = 128

    # Reflect-pad by n_fft // 2 on both sides (matches torch.stft center=True, pad_mode='reflect')
    pad = n_fft // 2
    padded = np.pad(wav_16k.astype(np.float64), (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - n_fft) // hop_length
    # Whisper drops the final STFT frame: stft[..., :-1]
    n_frames_out = max(1, n_frames - 1)

    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames_out) * hop_length)[:, None]
    frames = padded[idx]

    # Periodic Hann window matching torch.hann_window(n_fft, periodic=True)
    window = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(n_fft, dtype=np.float64) / n_fft))
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=1)  # [T, 201]
    magnitudes = (spec.real ** 2 + spec.imag ** 2).T.astype(np.float32)  # [201, T]

    mel_basis = _slaney_mel_filterbank(sr=16000, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=8000.0)
    mel_spec = mel_basis @ magnitudes  # [128, T]

    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return np.ascontiguousarray(log_spec[None, :, :], dtype=np.float32)


def _matcha_mel_80_24k(
    wav_24k: np.ndarray,
    *,
    sr: int = 24000,
    n_fft: int = 1920,
    num_mels: int = 80,
    hop_size: int = 480,
    win_size: int = 1920,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Compute 80-bin 24 kHz mel spectrogram matching ``matcha.utils.audio.mel_spectrogram``.

    Parameters match ``assets/token2wav_causal_vocoder/config.yaml`` (``center=false`` with
    reflect padding of ``(n_fft - hop_size) // 2`` on both sides).
    Returns shape ``[T_mel, 80]`` float32 (BTC layout for B=1).
    """
    pad = (n_fft - hop_size) // 2
    padded = np.pad(wav_24k.astype(np.float64), (pad, pad), mode="reflect")
    if len(padded) < win_size:
        raise ValueError(f"Audio too short for 24 kHz mel: {len(padded)} < {win_size} samples")

    n_frames = 1 + (len(padded) - win_size) // hop_size
    idx = np.arange(win_size)[None, :] + (np.arange(n_frames) * hop_size)[:, None]
    frames = padded[idx]

    window = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(win_size, dtype=np.float64) / win_size))
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=n_fft, axis=1)  # [T_mel, n_fft//2 + 1]
    mag = np.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-9).T.astype(np.float32)  # [961, T_mel]

    mel_basis = _slaney_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)
    mel = mel_basis @ mag  # [80, T_mel]
    log_mel = np.log(np.maximum(mel, 1e-5))
    # Transpose [80, T_mel] -> [T_mel, 80] (BTC layout expected by Token2Mel::load_prompt_bundle_dir)
    return np.ascontiguousarray(log_mel.T, dtype=np.float32)


def extract_prompt_bundle(
    ref_wav: Path,
    asset_dir: Path,
    bundle_dir: Path,
    *,
    pre_lookahead: int = 3,
    max_prompt_sec: float = 30.0,
) -> Path:
    """Extract raw prompt bundle (spk_f32.bin, prompt_tokens_i32.bin, prompt_mel_btc_f32.bin)."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "`onnxruntime` is required for --ref-wav prompt bundle extraction."
        ) from exc

    campplus_onnx = asset_dir / "campplus.onnx"
    s3_onnx = asset_dir / "speech_tokenizer_v2_25hz.onnx"
    for p in (campplus_onnx, s3_onnx):
        if not p.is_file():
            raise FileNotFoundError(f"Required ONNX model not found: {p}")

    print(f"[prompt] Loading reference audio: {ref_wav}")
    audio, orig_sr = _load_audio_mono_f32(ref_wav)
    duration_sec = len(audio) / float(orig_sr)
    if duration_sec > max_prompt_sec:
        print(
            f"[prompt] Reference audio is {duration_sec:.2f}s > {max_prompt_sec:.1f}s; "
            f"truncating to first {max_prompt_sec:.1f}s (Whisper 30s limit)."
        )
        audio = audio[: int(round(max_prompt_sec * orig_sr))]

    wav_16k = _resample_f32(audio, orig_sr, 16000)
    wav_24k = _resample_f32(audio, orig_sr, 24000)

    # 1) Speaker embedding via campplus.onnx
    # Verified ONNX signature: input 'input' float32 [batch, seq_len, 80] -> output 'output' float32 [batch, 192]
    fbank = _kaldi_fbank_80_16k(wav_16k)  # [T_fbank, 80]
    camp_sess = ort.InferenceSession(str(campplus_onnx), providers=["CPUExecutionProvider"])
    camp_in_names = [inp.name for inp in camp_sess.get_inputs()]
    camp_out_names = [out.name for out in camp_sess.get_outputs()]
    camp_in_name = "input" if "input" in camp_in_names else camp_in_names[0]
    camp_out_name = "output" if "output" in camp_out_names else camp_out_names[0]
    spk_out = camp_sess.run(
        [camp_out_name],
        {camp_in_name: np.ascontiguousarray(fbank[None, :, :], dtype=np.float32)},
    )[0]
    spk_f32 = np.ascontiguousarray(spk_out.reshape(-1), dtype=np.float32)
    if spk_f32.shape != (192,):
        raise ValueError(f"Expected 192-dim speaker embedding from campplus.onnx, got {spk_f32.shape}")

    # 2) 25 Hz S3 speech tokens via speech_tokenizer_v2_25hz.onnx
    # Verified ONNX signature:
    #   inputs 'feats' float32 [1, 128, T] + 'feats_length' int32 [1]
    #   output 'indices' int32 [1, T//4]
    whisper_mel = _whisper_log_mel_128_16k(wav_16k)  # [1, 128, T_100hz]
    s3_sess = ort.InferenceSession(str(s3_onnx), providers=["CPUExecutionProvider"])
    s3_inputs = {inp.name: inp for inp in s3_sess.get_inputs()}
    s3_in_list = s3_sess.get_inputs()
    s3_out_names = [out.name for out in s3_sess.get_outputs()]
    feats_inp = s3_inputs.get("feats", s3_in_list[0])
    feats_len_inp = s3_inputs.get("feats_length", s3_in_list[1])
    s3_out_name = "indices" if "indices" in s3_out_names else s3_out_names[0]
    len_dtype = np.int64 if "int64" in feats_len_inp.type else np.int32
    feats_len = np.array([whisper_mel.shape[2]], dtype=len_dtype)
    tok_out = s3_sess.run(
        [s3_out_name],
        {
            feats_inp.name: np.ascontiguousarray(whisper_mel, dtype=np.float32),
            feats_len_inp.name: feats_len,
        },
    )[0]
    tokens_raw = np.ascontiguousarray(tok_out.reshape(-1), dtype=np.int32)

    # 3) 24 kHz 80-bin prompt mel spectrogram
    mel_raw_btc = _matcha_mel_80_24k(wav_24k)  # [T_mel_raw, 80]

    # 4) Enforce exact Token2Mel::load_prompt_bundle_dir invariant:
    #    T_prompt_mel == (T_prompt_token - kPreLookahead) * up_rate (up_rate=2, kPreLookahead=3)
    up_rate = 2
    t_tok = min(int(tokens_raw.shape[0]), int(mel_raw_btc.shape[0]) // up_rate + pre_lookahead)
    if t_tok <= pre_lookahead:
        raise ValueError(
            f"Reference audio too short: T_prompt_token={t_tok} <= pre_lookahead={pre_lookahead}"
        )
    t_mel = (t_tok - pre_lookahead) * up_rate
    prompt_tokens = np.ascontiguousarray(tokens_raw[:t_tok], dtype=np.int32)
    prompt_mel_btc = np.ascontiguousarray(mel_raw_btc[:t_mel, :], dtype=np.float32)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    spk_path = bundle_dir / "spk_f32.bin"
    tok_path = bundle_dir / "prompt_tokens_i32.bin"
    mel_path = bundle_dir / "prompt_mel_btc_f32.bin"
    meta_path = bundle_dir / "prompt_meta.json"

    spk_f32.tofile(spk_path)
    prompt_tokens.tofile(tok_path)
    prompt_mel_btc.tofile(mel_path)

    meta = {
        "ref_wav": ref_wav.name,
        "orig_sample_rate": orig_sr,
        "duration_sec": round(len(wav_16k) / 16000.0, 4),
        "spk_shape": list(spk_f32.shape),
        "prompt_tokens_shape": list(prompt_tokens.shape),
        "prompt_mel_btc_shape": list(prompt_mel_btc.shape),
        "raw_tokens_len": int(tokens_raw.shape[0]),
        "raw_mel_len": int(mel_raw_btc.shape[0]),
        "pre_lookahead": pre_lookahead,
        "up_rate": up_rate,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[prompt] Wrote prompt bundle to {bundle_dir}:\n"
        f"  spk_f32.bin            shape={spk_f32.shape} ({spk_path.stat().st_size} bytes)\n"
        f"  prompt_tokens_i32.bin  shape={prompt_tokens.shape} ({tok_path.stat().st_size} bytes)\n"
        f"  prompt_mel_btc_f32.bin shape={prompt_mel_btc.shape} ({mel_path.stat().st_size} bytes)\n"
        f"[prompt] To export bit-exact prompt_cache.gguf, run Token2Mel::start_stream_with_prompt "
        f"(or token2wav-example) with T2W_EXPORT_CACHE_DIR={bundle_dir.parent}"
    )
    return bundle_dir


# ---------------------------------------------------------------------------
# Optional GGUF verification
# ---------------------------------------------------------------------------


def verify_gguf(gguf_path: Path) -> None:
    """Verify a written GGUF file can be read back cleanly with GGUFReader."""
    from gguf import GGUFReader

    reader = GGUFReader(str(gguf_path))
    n_tensors = len(reader.tensors)
    n_kv = len(reader.fields)
    if n_tensors == 0:
        raise RuntimeError(f"GGUF verification failed: {gguf_path} has 0 tensors")
    print(f"[verify] OK: {gguf_path.name} ({n_tensors} tensors, {n_kv} KV fields)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_asset_dir(model_dir: Path) -> Path:
    sub = model_dir / "assets" / "token2wav_causal_vocoder"
    if sub.is_dir():
        return sub
    return model_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert MiniCPM-o 5.5 Token2Wav checkpoints to GGUF files."
    )
    parser.add_argument(
        "--model-dir",
        "-m",
        type=Path,
        required=True,
        help="Path to MiniCPM-o 5.5 HF model root or assets/token2wav_causal_vocoder directory",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        required=True,
        help="Output directory for GGUF files (e.g. <out>/token2wav-gguf)",
    )
    parser.add_argument("--flow-pt", type=Path, default=None, help="Override path to flow.pt")
    parser.add_argument("--hift-pt", type=Path, default=None, help="Override path to causal hift.pt")
    parser.add_argument(
        "--hift-original-pt",
        type=Path,
        default=None,
        help="Override path to legacy non-causal hift_original.pt",
    )
    parser.add_argument("--config-yaml", type=Path, default=None, help="Override path to config.yaml")
    parser.add_argument("--skip-flow", action="store_true", help="Skip converting flow.pt")
    parser.add_argument(
        "--skip-hift",
        action="store_true",
        help="Skip converting causal hift.pt -> causal_hift.gguf (F32)",
    )
    parser.add_argument(
        "--hift-f16",
        action="store_true",
        help="Also convert causal hift.pt -> causal_hift-F16.gguf (3D Conv weights in F16, 1D/2D sensitive tensors in F32)",
    )
    parser.add_argument(
        "--hift-f16-only",
        action="store_true",
        help="Convert causal hift.pt -> causal_hift-F16.gguf only (skip F32 causal_hift.gguf)",
    )
    parser.add_argument(
        "--skip-legacy-vocoder",
        action="store_true",
        help="Skip converting legacy hift_original.pt -> hifigan2.gguf",
    )
    parser.add_argument(
        "--conv-pre-look-right",
        type=int,
        default=None,
        help="Override hift.conv_pre_look_right KV for causal_hift.gguf (default: from config.yaml or 4)",
    )
    parser.add_argument(
        "--ref-wav",
        type=Path,
        default=None,
        help="Optional reference WAV to extract prompt bundle (spk_f32.bin, prompt_tokens_i32.bin, prompt_mel_btc_f32.bin)",
    )
    parser.add_argument(
        "--prompt-bundle-dir",
        type=Path,
        default=None,
        help="Output directory for prompt bundle (default: <output-dir>/prompt_bundle)",
    )
    parser.add_argument(
        "--pre-lookahead",
        type=int,
        default=3,
        help="Encoder pre_lookahead token count for prompt alignment (default: 3)",
    )
    parser.add_argument(
        "--max-prompt-sec",
        type=float,
        default=30.0,
        help="Maximum reference audio duration in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read back each generated GGUF with GGUFReader to verify integrity",
    )
    args = parser.parse_args(argv)

    asset_dir = _resolve_asset_dir(args.model_dir)
    if not asset_dir.is_dir():
        raise FileNotFoundError(f"Token2Wav asset directory not found: {asset_dir}")

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    config_yaml = args.config_yaml or (asset_dir / "config.yaml")
    cfg_scalars = _parse_yaml_scalars(config_yaml)
    look_right = (
        args.conv_pre_look_right
        if args.conv_pre_look_right is not None
        else int(cfg_scalars.get("conv_pre_look_right", 4))
    )

    written: list[Path] = []

    # 1) flow.pt -> encoder.gguf, flow_matching.gguf, flow_extra.gguf
    if not args.skip_flow:
        flow_pt = args.flow_pt or (asset_dir / "flow.pt")
        if not flow_pt.is_file():
            raise FileNotFoundError(f"flow.pt not found: {flow_pt}")
        flow_paths = convert_flow(flow_pt, out_dir)
        written.extend(flow_paths.values())

    # 2) hift.pt -> causal_hift.gguf (F32) and/or causal_hift-F16.gguf (mixed F16)
    want_hift_f32 = (not args.skip_hift) and (not args.hift_f16_only)
    want_hift_f16 = bool(args.hift_f16 or args.hift_f16_only)
    if want_hift_f32 or want_hift_f16:
        hift_pt = args.hift_pt or (asset_dir / "hift.pt")
        if not hift_pt.is_file():
            raise FileNotFoundError(f"hift.pt not found: {hift_pt}")
        if want_hift_f32:
            written.append(
                convert_hift(
                    hift_pt,
                    out_dir / "causal_hift.gguf",
                    is_causal=True,
                    conv_pre_look_right=look_right,
                    config_scalars=cfg_scalars,
                    weight_dtype="f32",
                )
            )
        if want_hift_f16:
            written.append(
                convert_hift(
                    hift_pt,
                    out_dir / "causal_hift-F16.gguf",
                    is_causal=True,
                    conv_pre_look_right=look_right,
                    config_scalars=cfg_scalars,
                    weight_dtype="f16",
                )
            )

    # 3) Optional hift_original.pt -> hifigan2.gguf
    if not args.skip_legacy_vocoder:
        hift_orig_pt = args.hift_original_pt or (asset_dir / "hift_original.pt")
        if hift_orig_pt.is_file():
            written.append(
                convert_hift(
                    hift_orig_pt,
                    out_dir / "hifigan2.gguf",
                    is_causal=False,
                    conv_pre_look_right=0,
                    config_scalars=cfg_scalars,
                )
            )
        elif args.hift_original_pt is not None:
            raise FileNotFoundError(f"hift_original.pt not found: {hift_orig_pt}")

    # 4) Optional prompt bundle extraction from --ref-wav
    if args.ref_wav is not None:
        bundle_dir = args.prompt_bundle_dir or (out_dir / "prompt_bundle")
        extract_prompt_bundle(
            args.ref_wav,
            asset_dir,
            bundle_dir,
            pre_lookahead=args.pre_lookahead,
            max_prompt_sec=args.max_prompt_sec,
        )

    if args.verify:
        for p in written:
            verify_gguf(p)

    print(f"[done] Generated {len(written)} GGUF file(s) in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
