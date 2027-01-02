#!/usr/bin/env python3
"""Convert MOSS-Audio-Tokenizer (v2 / Nano) checkpoints to split or unified GGUF.

Supports:
  - ``MOSS-Audio-Tokenizer-v2`` (48 kHz stereo interleaved, 12.5 Hz, 6-stage
    92L causal Transformer per side, 32-codebook RLFQ / optional 12-codebook
    prefix for v1.5 deployment, ~2.12B total params)
  - ``MOSS-Audio-Tokenizer-Nano`` (48 kHz stereo interleaved, 12.5 Hz, 4-stage
    12L causal Transformer per side, 16-codebook RLFQ, ~22M total params)

Key guarantees:
  - Automatically folds ``weight_norm`` (both PyTorch 2.x
    ``parametrizations.weight.original0/original1`` and legacy
    ``weight_g``/``weight_v``) in float64 precision and verifies norm accuracy.
  - Computes exact per-block sliding context windows accounting for stereo
    channel interleaving (e.g., v2 encoder ``[400, 400, 400, 400, 250, 125]``,
    decoder ``[125, 250, 400, 400, 400, 400]``).
  - Enforces Hexagon HTP / ggml alignment and quantization safety guards:
      * ``dim=240`` audio patch projections (``ne[0] % 32 != 0`` and final PCM
        patch output projection): forced F16/F32 and marked ``no_quant``.
      * ``dim=384`` / ``dim=640`` layers (``ne[0] % 32 == 0`` and
        ``ne[0] % 256 != 0``): marked ``no_kquant`` (forbid Q4_K/Q6_K).
      * All ``quantizer.*`` tensors (codebooks + folded projections + biases)
        and all norm/layer-scale/bias tensors: forced F32.
  - Supports ``--split encoder|decoder|both|unified``, ``--outtype f16|f32|bf16``,
    ``--num-quantizers``, ``--dry-run``, and ``--verify-only``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _common as common  # type: ignore
else:
    from . import _common as common

SCHEMA_VERSION = 1
SUPPORTED_SPLITS = ("encoder", "decoder", "both", "unified")


@dataclass
class CodecStageSpec:
    module_index: int
    module_type: str  # "PatchedPretransform" or "Transformer"
    patch_size: int = 1
    input_dim: int = 0
    output_dim: int = 0
    d_model: int = 0
    num_heads: int = 0
    num_layers: int = 0
    dim_feedforward: int = 0
    causal: bool = True
    norm: str = "layer_norm"
    positional_embedding: str = "rope"
    max_period: float = 10000.0
    gating: str = "none"
    layer_scale: float = 0.0
    context_duration: float = 10.0
    frame_rate_hz: float = 0.0
    context_tokens: int = 0


@dataclass
class AudioCodecConfigSpec:
    variant: str  # "v2", "nano", or "custom"
    model_type: str
    sampling_rate: int
    downsample_rate: int
    number_channels: int
    enable_channel_interleave: bool
    channel_interleave_factor: int
    internal_sample_rate: int
    frame_rate_hz: float
    channel_layout: str
    code_dim: int

    encoder_stages: List[CodecStageSpec]
    decoder_stages: List[CodecStageSpec]

    quantizer_type: str
    quantizer_input_dim: int
    quantizer_rvq_dim: int
    quantizer_output_dim: int
    source_num_quantizers: int
    exported_num_quantizers: int
    codebook_size: int
    codebook_dim: int


@dataclass
class WeightNormPair:
    g_key: str
    v_key: str


@dataclass
class CodecTensorEntry:
    gguf_name: str
    shape: Tuple[int, ...]
    target_dtype: str
    source_key: Optional[str] = None
    weight_norm: Optional[WeightNormPair] = None
    squeeze_rms_alpha: bool = False


@dataclass
class CodecSplitPlan:
    role: str  # "encoder", "decoder", or "unified"
    gguf_arch: str
    outtype: str
    spec: AudioCodecConfigSpec
    entries: List[CodecTensorEntry] = field(default_factory=list)
    total_params: int = 0
    weight_norm_merged_count: int = 0
    no_quant_tensors: List[str] = field(default_factory=list)
    unaligned_32_tensors: List[str] = field(default_factory=list)
    pcm_patch_proj_tensors: List[str] = field(default_factory=list)
    no_kquant_tensors: List[str] = field(default_factory=list)
    force_f32_tensors: List[str] = field(default_factory=list)


def _derive_decoder_kwargs(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    if cfg.get("decoder_kwargs"):
        return [dict(m) for m in cfg["decoder_kwargs"]]
    rev = cfg.get("reversed_decoder_kwargs")
    if not rev:
        raise ValueError("Audio codec config.json missing both 'decoder_kwargs' and 'reversed_decoder_kwargs'")
    out: List[Dict[str, Any]] = []
    for item in reversed(rev):
        d = dict(item)
        if d.get("module_type") == "Transformer":
            d["input_dimension"], d["output_dimension"] = d["output_dimension"], d["input_dimension"]
        out.append(d)
    return out


def parse_audio_codec_config(
    cfg: Dict[str, Any],
    *,
    num_quantizers: Optional[int] = None,
) -> AudioCodecConfigSpec:
    sampling_rate = int(cfg.get("sampling_rate", cfg.get("sample_rate", 48000)))
    downsample_rate = int(cfg.get("downsample_rate", 3840))
    number_channels = int(cfg.get("number_channels", cfg.get("channels_numbers", 2)))
    enable_interleave = bool(cfg.get("enable_channel_interleave", True))
    interleave_factor = number_channels if (enable_interleave and number_channels > 1) else 1
    internal_sr = sampling_rate * interleave_factor
    fallback_ctx_dur = float(cfg.get("causal_transformer_context_duration", 10.0))

    raw_enc = [dict(m) for m in cfg.get("encoder_kwargs", [])]
    if not raw_enc:
        raise ValueError("Audio codec config.json missing 'encoder_kwargs'")
    raw_dec = _derive_decoder_kwargs(cfg)

    enc_stages: List[CodecStageSpec] = []
    cur_rate = float(internal_sr)
    for idx, m in enumerate(raw_enc):
        mtype = str(m["module_type"])
        if mtype == "PatchedPretransform":
            ps = int(m["patch_size"])
            enc_stages.append(
                CodecStageSpec(module_index=idx, module_type=mtype, patch_size=ps, frame_rate_hz=cur_rate)
            )
            cur_rate /= float(ps)
        elif mtype == "Transformer":
            ctx_dur = float(m.get("context_duration", fallback_ctx_dur))
            ctx_tok = int(round(cur_rate * ctx_dur))
            ls = m.get("layer_scale")
            enc_stages.append(
                CodecStageSpec(
                    module_index=idx,
                    module_type=mtype,
                    input_dim=int(m["input_dimension"]),
                    output_dim=int(m["output_dimension"]),
                    d_model=int(m["d_model"]),
                    num_heads=int(m["num_heads"]),
                    num_layers=int(m["num_layers"]),
                    dim_feedforward=int(m.get("dim_feedforward", 4 * int(m["d_model"]))),
                    causal=bool(m.get("causal", True)),
                    norm=str(m.get("norm", "layer_norm")),
                    positional_embedding=str(m.get("positional_embedding", "rope")),
                    max_period=float(m.get("max_period", 10000.0)),
                    gating=str(m.get("gating", "none")),
                    layer_scale=0.0 if ls is None else float(ls),
                    context_duration=ctx_dur,
                    frame_rate_hz=cur_rate,
                    context_tokens=ctx_tok,
                )
            )
        else:
            raise ValueError(f"Unsupported encoder module_type: {mtype!r}")

    latent_frame_rate = cur_rate
    expected_frame_rate = float(sampling_rate) / float(downsample_rate)
    if abs(latent_frame_rate - expected_frame_rate) > 1e-4:
        raise ValueError(
            f"Encoder patch downsampling yields frame rate {latent_frame_rate} Hz, "
            f"expected sampling_rate/downsample_rate = {expected_frame_rate} Hz"
        )

    dec_stages: List[CodecStageSpec] = []
    for idx, m in enumerate(raw_dec):
        mtype = str(m["module_type"])
        if mtype == "PatchedPretransform":
            ps = int(m["patch_size"])
            dec_stages.append(
                CodecStageSpec(module_index=idx, module_type=mtype, patch_size=ps, frame_rate_hz=cur_rate)
            )
            cur_rate *= float(ps)
        elif mtype == "Transformer":
            ctx_dur = float(m.get("context_duration", fallback_ctx_dur))
            ctx_tok = int(round(cur_rate * ctx_dur))
            ls = m.get("layer_scale")
            dec_stages.append(
                CodecStageSpec(
                    module_index=idx,
                    module_type=mtype,
                    input_dim=int(m["input_dimension"]),
                    output_dim=int(m["output_dimension"]),
                    d_model=int(m["d_model"]),
                    num_heads=int(m["num_heads"]),
                    num_layers=int(m["num_layers"]),
                    dim_feedforward=int(m.get("dim_feedforward", 4 * int(m["d_model"]))),
                    causal=bool(m.get("causal", True)),
                    norm=str(m.get("norm", "layer_norm")),
                    positional_embedding=str(m.get("positional_embedding", "rope")),
                    max_period=float(m.get("max_period", 10000.0)),
                    gating=str(m.get("gating", "none")),
                    layer_scale=0.0 if ls is None else float(ls),
                    context_duration=ctx_dur,
                    frame_rate_hz=cur_rate,
                    context_tokens=ctx_tok,
                )
            )
        else:
            raise ValueError(f"Unsupported decoder module_type: {mtype!r}")

    if int(round(cur_rate)) != int(round(internal_sr)):
        raise ValueError(
            f"Decoder stack does not invert encoder frame rate: got {cur_rate}, expected {internal_sr}"
        )

    q_cfg = dict(cfg.get("quantizer_kwargs") or {})
    q_type = str(q_cfg.get("quantizer_type", cfg.get("quantizer_type", "rlfq")))
    source_nq = int(q_cfg.get("num_quantizers", 32))
    exported_nq = source_nq if num_quantizers is None else int(num_quantizers)
    if exported_nq <= 0 or exported_nq > source_nq:
        raise ValueError(f"--num-quantizers must be in [1, {source_nq}], got {exported_nq}")

    q_in = int(q_cfg.get("input_dim", cfg.get("code_dim", 768)))
    q_rvq = int(q_cfg.get("rvq_dim", q_in))
    q_out = int(q_cfg.get("output_dim", q_in))
    cb_size = int(q_cfg.get("codebook_size", 1024))
    cb_dim = int(q_cfg.get("codebook_dim", 8))

    tf_enc = [s for s in enc_stages if s.module_type == "Transformer"]
    total_enc_layers = sum(s.num_layers for s in tf_enc)
    max_d_model = max((s.d_model for s in tf_enc), default=0)
    if len(tf_enc) == 6:
        variant = "v2"
    elif len(tf_enc) <= 4 and max_d_model <= 384 and total_enc_layers <= 24:
        variant = "nano"
    else:
        variant = "custom"

    if number_channels == 2 and enable_interleave:
        channel_layout = "interleaved_stereo"
    elif number_channels == 1:
        channel_layout = "mono"
    else:
        channel_layout = f"channels_{number_channels}_{'interleaved' if enable_interleave else 'planar'}"

    return AudioCodecConfigSpec(
        variant=variant,
        model_type=str(cfg.get("model_type", "moss-audio-tokenizer")),
        sampling_rate=sampling_rate,
        downsample_rate=downsample_rate,
        number_channels=number_channels,
        enable_channel_interleave=enable_interleave,
        channel_interleave_factor=interleave_factor,
        internal_sample_rate=internal_sr,
        frame_rate_hz=latent_frame_rate,
        channel_layout=channel_layout,
        code_dim=int(cfg.get("code_dim", q_in)),
        encoder_stages=enc_stages,
        decoder_stages=dec_stages,
        quantizer_type=q_type,
        quantizer_input_dim=q_in,
        quantizer_rvq_dim=q_rvq,
        quantizer_output_dim=q_out,
        source_num_quantizers=source_nq,
        exported_num_quantizers=exported_nq,
        codebook_size=cb_size,
        codebook_dim=cb_dim,
    )


def _canonicalize_legacy_codec_key(key: str) -> str:
    """Normalize v1/legacy checkpoint keys to the canonical v2 schema."""
    key = key.replace(".self_attn.in_projs.0.weight", ".self_attn.in_proj.weight")
    key = key.replace(".self_attn.in_proj_weight", ".self_attn.in_proj.weight")
    key = key.replace(".self_attn.out_projs.0.weight", ".self_attn.out_proj.weight")
    key = re.sub(r"\.linear1\.(weight|bias)$", r".ffn.0.\1", key)
    key = re.sub(r"\.linear2\.(weight|bias)$", r".ffn.2.\1", key)
    return key


def _group_checkpoint_keys(
    store: common.SafeTensorsStore,
) -> Tuple[Dict[str, str], Dict[str, WeightNormPair]]:
    """Group safetensors keys into plain tensors and ``weight_norm`` pairs.

    Returns:
      - ``plain``: canonical_key -> original safetensors key
      - ``wn_pairs``: canonical_merged_weight_key -> WeightNormPair(g_key, v_key)
    """
    plain: Dict[str, str] = {}
    wn_g: Dict[str, str] = {}
    wn_v: Dict[str, str] = {}

    for orig_key in store.keys():
        canon = _canonicalize_legacy_codec_key(orig_key)
        if canon.endswith(".parametrizations.weight.original0"):
            base = canon[: -len(".parametrizations.weight.original0")] + ".weight"
            wn_g[base] = orig_key
        elif canon.endswith(".parametrizations.weight.original1"):
            base = canon[: -len(".parametrizations.weight.original1")] + ".weight"
            wn_v[base] = orig_key
        elif canon.endswith(".weight_g"):
            base = canon[: -len(".weight_g")] + ".weight"
            wn_g[base] = orig_key
        elif canon.endswith(".weight_v"):
            base = canon[: -len(".weight_v")] + ".weight"
            wn_v[base] = orig_key
        else:
            if canon in plain:
                raise ValueError(f"Duplicate canonical key '{canon}' from '{plain[canon]}' and '{orig_key}'")
            plain[canon] = orig_key

    all_wn = sorted(set(wn_g.keys()) | set(wn_v.keys()))
    wn_pairs: Dict[str, WeightNormPair] = {}
    for base in all_wn:
        if base not in wn_g or base not in wn_v:
            raise ValueError(
                f"Incomplete weight_norm pair for '{base}': "
                f"g={wn_g.get(base)!r}, v={wn_v.get(base)!r}"
            )
        if base in plain:
            raise ValueError(f"Both plain weight and weight_norm pair exist for '{base}'")
        wn_pairs[base] = WeightNormPair(g_key=wn_g[base], v_key=wn_v[base])

    return plain, wn_pairs


def _map_codec_key(canon_key: str) -> Optional[Tuple[str, str, bool]]:
    """Map canonical checkpoint key to ``(partition, gguf_name, squeeze_rms_alpha)``.

    ``partition`` is one of:
      - ``"encoder"``
      - ``"decoder"``
      - ``"quantizer_enc"`` (only needed for encoder)
      - ``"quantizer_dec"`` (only needed for decoder)
      - ``"quantizer_shared"`` (needed for BOTH encoder residual subtraction and decoder)
    """
    m = re.match(r"^(encoder|decoder)\.(\d+)\.(.+)$", canon_key)
    if m:
        side = m.group(1)
        short = "enc" if side == "encoder" else "dec"
        mod_idx = m.group(2)
        rest = m.group(3)
        if rest == "input_proj.weight":
            return side, f"{short}.{mod_idx}.in_proj.weight", False
        if rest == "input_proj.bias":
            return side, f"{short}.{mod_idx}.in_proj.bias", False
        if rest == "output_proj.weight":
            return side, f"{short}.{mod_idx}.out_proj.weight", False
        if rest == "output_proj.bias":
            return side, f"{short}.{mod_idx}.out_proj.bias", False

        ml = re.match(r"^transformer\.layers\.(\d+)\.(.+)$", rest)
        if ml:
            lid, lrest = ml.group(1), ml.group(2)
            layer_map: Dict[str, Tuple[str, bool]] = {
                "norm1.weight": (f"{short}.{mod_idx}.blk.{lid}.attn_norm.weight", False),
                "norm1.bias": (f"{short}.{mod_idx}.blk.{lid}.attn_norm.bias", False),
                "norm1.alpha": (f"{short}.{mod_idx}.blk.{lid}.attn_norm.weight", True),
                "norm2.weight": (f"{short}.{mod_idx}.blk.{lid}.ffn_norm.weight", False),
                "norm2.bias": (f"{short}.{mod_idx}.blk.{lid}.ffn_norm.bias", False),
                "norm2.alpha": (f"{short}.{mod_idx}.blk.{lid}.ffn_norm.weight", True),
                "self_attn.in_proj.weight": (f"{short}.{mod_idx}.blk.{lid}.attn_qkv.weight", False),
                "self_attn.in_proj.bias": (f"{short}.{mod_idx}.blk.{lid}.attn_qkv.bias", False),
                "self_attn.out_proj.weight": (f"{short}.{mod_idx}.blk.{lid}.attn_output.weight", False),
                "self_attn.out_proj.bias": (f"{short}.{mod_idx}.blk.{lid}.attn_output.bias", False),
                "ffn.0.weight": (f"{short}.{mod_idx}.blk.{lid}.ffn_up.weight", False),
                "ffn.0.bias": (f"{short}.{mod_idx}.blk.{lid}.ffn_up.bias", False),
                "ffn.2.weight": (f"{short}.{mod_idx}.blk.{lid}.ffn_down.weight", False),
                "ffn.2.bias": (f"{short}.{mod_idx}.blk.{lid}.ffn_down.bias", False),
                "ffn.linear_in.weight": (f"{short}.{mod_idx}.blk.{lid}.ffn_gate_up.weight", False),
                "ffn.linear_out.weight": (f"{short}.{mod_idx}.blk.{lid}.ffn_down.weight", False),
                "layer_scale_1.scale": (f"{short}.{mod_idx}.blk.{lid}.attn_scale", False),
                "layer_scale_2.scale": (f"{short}.{mod_idx}.blk.{lid}.ffn_scale", False),
            }
            if lrest in layer_map:
                gname, squeeze_alpha = layer_map[lrest]
                return side, gname, squeeze_alpha
        return None

    if canon_key in ("quantizer.input_proj.weight", "quantizer.input_proj.bias"):
        suffix = canon_key.split(".")[-1]
        return "quantizer_enc", f"quantizer.in_proj.{suffix}", False
    if canon_key in ("quantizer.output_proj.weight", "quantizer.output_proj.bias"):
        suffix = canon_key.split(".")[-1]
        return "quantizer_dec", f"quantizer.out_proj.{suffix}", False

    mq = re.match(r"^quantizer\.quantizers\.(\d+)\.(.+)$", canon_key)
    if mq:
        qidx, qrest = mq.group(1), mq.group(2)
        if qrest == "codebook.weight":
            return "quantizer_shared", f"quantizer.vq.{qidx}.codebook.weight", False
        if qrest in ("in_proj.weight", "in_proj.bias"):
            return "quantizer_enc", f"quantizer.vq.{qidx}.{qrest}", False
        if qrest in ("out_proj.weight", "out_proj.bias"):
            # Needed by BOTH encoder (residual subtraction) and decoder (code decoding).
            return "quantizer_shared", f"quantizer.vq.{qidx}.{qrest}", False

    return None


def _partition_included(partition: str, role: str) -> bool:
    if role == "unified":
        return True
    if role == "encoder":
        return partition in ("encoder", "quantizer_enc", "quantizer_shared")
    if role == "decoder":
        return partition in ("decoder", "quantizer_dec", "quantizer_shared")
    raise ValueError(f"Invalid split role: {role!r}")


def _extract_quantizer_index(canon_key: str) -> Optional[int]:
    m = re.match(r"^quantizer\.quantizers\.(\d+)\.", canon_key)
    return int(m.group(1)) if m else None


def _is_pcm_patch_projection(gguf_name: str, shape: Sequence[int], spec: AudioCodecConfigSpec) -> bool:
    """Identify audio patch projection layers directly interfacing with raw PCM patches (e.g. dim=240)."""
    if len(shape) != 2:
        return False
    # Identify initial encoder patch size (typically 240) and final decoder patch size (typically 240).
    first_enc_tf = next((s for s in spec.encoder_stages if s.module_type == "Transformer"), None)
    last_dec_tf = next((s for s in reversed(spec.decoder_stages) if s.module_type == "Transformer"), None)
    if first_enc_tf is not None and gguf_name == f"enc.{first_enc_tf.module_index}.in_proj.weight":
        return True
    if last_dec_tf is not None and gguf_name == f"dec.{last_dec_tf.module_index}.out_proj.weight":
        return True
    return False


def build_codec_split_plan(
    store: common.SafeTensorsStore,
    spec: AudioCodecConfigSpec,
    *,
    role: str,
    outtype: str = "f16",
) -> CodecSplitPlan:
    if role not in ("encoder", "decoder", "unified"):
        raise ValueError(f"role must be encoder|decoder|unified, got {role!r}")
    outtype = outtype.lower()
    if outtype not in common.SUPPORTED_OUTTYPES:
        raise ValueError(f"Unsupported outtype '{outtype}', expected one of {common.SUPPORTED_OUTTYPES}")

    arch_map = {
        "encoder": "moss_audio_encoder",
        "decoder": "moss_audio_decoder",
        "unified": "moss_audio_codec",
    }
    plan = CodecSplitPlan(role=role, gguf_arch=arch_map[role], outtype=outtype, spec=spec)
    plain, wn_pairs = _group_checkpoint_keys(store)

    all_canonical = sorted(set(plain.keys()) | set(wn_pairs.keys()))
    unmapped: List[str] = []

    for canon_key in all_canonical:
        q_idx = _extract_quantizer_index(canon_key)
        if q_idx is not None and q_idx >= spec.exported_num_quantizers:
            continue

        mapped = _map_codec_key(canon_key)
        if mapped is None:
            unmapped.append(canon_key)
            continue

        partition, gguf_name, squeeze_alpha = mapped
        if not _partition_included(partition, role):
            continue

        wn = wn_pairs.get(canon_key)
        src_key = plain.get(canon_key)
        if wn is not None:
            raw_shape = store.shape(wn.v_key)
            if len(raw_shape) == 3 and raw_shape[2] == 1:
                shape = (raw_shape[0], raw_shape[1])
            else:
                shape = raw_shape
            plan.weight_norm_merged_count += 1
        else:
            assert src_key is not None
            raw_shape = store.shape(src_key)
            if squeeze_alpha:
                shape = (int(raw_shape[-1]),)
            elif len(raw_shape) == 3 and raw_shape[2] == 1 and gguf_name.startswith("quantizer."):
                shape = (raw_shape[0], raw_shape[1])
            else:
                shape = raw_shape

        # Hard-enforced alignment & dtype safety guards:
        is_quantizer = gguf_name.startswith("quantizer.")
        is_1d_or_norm = (
            len(shape) <= 1
            or "norm" in gguf_name
            or gguf_name.endswith(".bias")
            or gguf_name.endswith("_scale")
        )
        is_pcm_proj = _is_pcm_patch_projection(gguf_name, shape, spec)
        forbid_quant_32, forbid_kquant_256 = common.classify_matrix_alignment(shape)

        if is_quantizer:
            target_dt = "f32"
            plan.force_f32_tensors.append(gguf_name)
            plan.no_quant_tensors.append(gguf_name)
        elif is_1d_or_norm:
            target_dt = "f32"
            plan.force_f32_tensors.append(gguf_name)
        elif forbid_quant_32 or is_pcm_proj:
            # Force F16 or F32 (never BF16/low-bit quantized) for dim=240 audio patch
            # projections and any ne[0] % 32 != 0 layer.
            target_dt = "f32" if outtype == "f32" else "f16"
            if target_dt == "f32":
                plan.force_f32_tensors.append(gguf_name)
            plan.no_quant_tensors.append(gguf_name)
            if forbid_quant_32:
                plan.unaligned_32_tensors.append(gguf_name)
            if is_pcm_proj:
                plan.pcm_patch_proj_tensors.append(gguf_name)
        else:
            target_dt = outtype
            if target_dt == "f32":
                plan.force_f32_tensors.append(gguf_name)
            if forbid_kquant_256:
                plan.no_kquant_tensors.append(gguf_name)

        plan.entries.append(
            CodecTensorEntry(
                gguf_name=gguf_name,
                shape=shape,
                target_dtype=target_dt,
                source_key=src_key,
                weight_norm=wn,
                squeeze_rms_alpha=squeeze_alpha,
            )
        )
        plan.total_params += int(math.prod(shape)) if shape else 1

    if unmapped:
        raise ValueError(
            f"Refusing to drop {len(unmapped)} unmapped audio codec tensor(s): {unmapped[:8]}"
        )

    return plan


def _write_stage_metadata(writer: Any, prefix: str, stages: Sequence[CodecStageSpec]) -> None:
    tf_stages = [s for s in stages if s.module_type == "Transformer"]
    patch_stages = [s for s in stages if s.module_type == "PatchedPretransform"]

    writer.add_uint32(f"{prefix}.stage_count", len(stages))
    writer.add_uint32(f"{prefix}.transformer_block_count", len(tf_stages))
    writer.add_uint32(f"{prefix}.total_layer_count", sum(s.num_layers for s in tf_stages))
    common.add_str_array(writer, f"{prefix}.module_types", [s.module_type for s in stages])
    common.add_uint32_array(writer, f"{prefix}.patch_sizes", [s.patch_size for s in patch_stages])
    common.add_uint32_array(writer, f"{prefix}.patch_module_indices", [s.module_index for s in patch_stages])

    common.add_uint32_array(writer, f"{prefix}.block_module_indices", [s.module_index for s in tf_stages])
    common.add_uint32_array(writer, f"{prefix}.block_input_dims", [s.input_dim for s in tf_stages])
    common.add_uint32_array(writer, f"{prefix}.block_output_dims", [s.output_dim for s in tf_stages])
    common.add_uint32_array(writer, f"{prefix}.block_d_models", [s.d_model for s in tf_stages])
    common.add_uint32_array(writer, f"{prefix}.block_num_heads", [s.num_heads for s in tf_stages])
    common.add_uint32_array(writer, f"{prefix}.block_num_layers", [s.num_layers for s in tf_stages])
    common.add_uint32_array(writer, f"{prefix}.block_ffn_dims", [s.dim_feedforward for s in tf_stages])
    common.add_uint32_array(writer, f"{prefix}.block_contexts", [s.context_tokens for s in tf_stages])
    common.add_float32_array(writer, f"{prefix}.block_context_durations", [s.context_duration for s in tf_stages])
    common.add_float32_array(writer, f"{prefix}.block_frame_rates", [s.frame_rate_hz for s in tf_stages])
    common.add_float32_array(writer, f"{prefix}.block_layer_scales", [s.layer_scale for s in tf_stages])
    common.add_float32_array(writer, f"{prefix}.block_max_periods", [s.max_period for s in tf_stages])
    common.add_bool_array(writer, f"{prefix}.block_causal", [s.causal for s in tf_stages])
    common.add_str_array(writer, f"{prefix}.block_norms", [s.norm for s in tf_stages])
    common.add_str_array(writer, f"{prefix}.block_gating", [s.gating for s in tf_stages])


def _write_codec_metadata(writer: Any, plan: CodecSplitPlan, model_name: str) -> None:
    spec = plan.spec
    writer.add_name(f"{model_name}-{plan.role}")
    writer.add_file_type(common.file_type_for_outtype(plan.outtype))

    writer.add_uint32("moss_audio.schema_version", SCHEMA_VERSION)
    writer.add_string("moss_audio.variant", spec.variant)
    writer.add_string("moss_audio.model_type", spec.model_type)
    writer.add_string("moss_audio.split_role", plan.role)

    # Waveform & stereo interleaving contract
    writer.add_uint32("moss_audio.sample_rate", spec.sampling_rate)
    writer.add_uint32("moss_audio.downsample_rate", spec.downsample_rate)
    writer.add_uint32("moss_audio.num_channels", spec.number_channels)
    writer.add_bool("moss_audio.enable_channel_interleave", spec.enable_channel_interleave)
    writer.add_uint32("moss_audio.channel_interleave_factor", spec.channel_interleave_factor)
    writer.add_uint32("moss_audio.internal_sample_rate", spec.internal_sample_rate)
    writer.add_float32("moss_audio.frame_rate_hz", spec.frame_rate_hz)
    writer.add_string("moss_audio.channel_layout", spec.channel_layout)
    writer.add_uint32("moss_audio.code_dim", spec.code_dim)

    # Transformer numerical conventions (exact PyTorch parity)
    writer.add_string("moss_audio.activation", "gelu_erf")
    writer.add_float32("moss_audio.norm_eps", 1e-5)
    writer.add_string("moss_audio.rope_type", "normal")

    # Per-block encoder & decoder metadata (contexts, patch sizes, dimensions)
    _write_stage_metadata(writer, "moss_audio.encoder", spec.encoder_stages)
    _write_stage_metadata(writer, "moss_audio.decoder", spec.decoder_stages)
    # Convenience flat top-level context array for the active role
    active_stages = spec.decoder_stages if plan.role == "decoder" else spec.encoder_stages
    active_contexts = [s.context_tokens for s in active_stages if s.module_type == "Transformer"]
    common.add_uint32_array(writer, "moss_audio.context_windows", active_contexts)

    # Quantizer (RLFQ / RVQ) metadata
    writer.add_string("moss_audio.quantizer.type", spec.quantizer_type)
    writer.add_uint32("moss_audio.quantizer.input_dim", spec.quantizer_input_dim)
    writer.add_uint32("moss_audio.quantizer.rvq_dim", spec.quantizer_rvq_dim)
    writer.add_uint32("moss_audio.quantizer.output_dim", spec.quantizer_output_dim)
    writer.add_uint32("moss_audio.quantizer.source_num_quantizers", spec.source_num_quantizers)
    writer.add_uint32("moss_audio.quantizer.num_quantizers", spec.exported_num_quantizers)
    writer.add_uint32("moss_audio.quantizer.codebook_size", spec.codebook_size)
    writer.add_uint32("moss_audio.quantizer.codebook_dim", spec.codebook_dim)
    writer.add_float32("moss_audio.quantizer.l2_norm_eps", 1e-12)
    writer.add_bool("moss_audio.quantizer.weight_norm_folded", True)
    writer.add_uint32("moss_audio.quantizer.weight_norm_folded_count", plan.weight_norm_merged_count)
    writer.add_uint32("moss_audio.quantizer.conv_kernel_size", 1)

    # Parameter stats
    writer.add_uint64("moss_audio.stats.param_count", plan.total_params)

    # Alignment & quantization safety guards
    writer.add_uint32("moss_audio.quant_guard.htp_quant_align", common.HTP_QUANT_ALIGN)
    writer.add_uint32("moss_audio.quant_guard.htp_kquant_align", common.HTP_KQUANT_ALIGN)
    writer.add_string("moss_audio.quant_guard.recommended_decoder_quant", "Q8_0")
    common.add_str_array(writer, "moss_audio.quant_guard.no_quant_tensors", plan.no_quant_tensors)
    common.add_str_array(writer, "moss_audio.quant_guard.unaligned_32_tensors", plan.unaligned_32_tensors)
    common.add_str_array(writer, "moss_audio.quant_guard.pcm_patch_proj_tensors", plan.pcm_patch_proj_tensors)
    common.add_str_array(writer, "moss_audio.quant_guard.no_kquant_tensors", plan.no_kquant_tensors)
    common.add_str_array(writer, "moss_audio.quant_guard.force_f32_tensors", plan.force_f32_tensors)


def _resolve_split_outputs(
    split: str,
    output: Optional[Path],
    output_dir: Optional[Path],
    output_encoder: Optional[Path],
    output_decoder: Optional[Path],
    model_name: str,
    outtype: str,
) -> Dict[str, Path]:
    if split == "both":
        enc_out = output_encoder
        dec_out = output_decoder
        if output is not None:
            stem = output.with_suffix("")
            enc_out = enc_out or Path(f"{stem}-encoder.gguf")
            dec_out = dec_out or Path(f"{stem}-decoder.gguf")
        elif output_dir is not None:
            enc_out = enc_out or (output_dir / f"{model_name}-encoder-{outtype}.gguf")
            dec_out = dec_out or (output_dir / f"{model_name}-decoder-{outtype}.gguf")
        if enc_out is None or dec_out is None:
            raise ValueError(
                "For --split both, provide --output, --output-dir, or both --output-encoder and --output-decoder"
            )
        return {"encoder": enc_out, "decoder": dec_out}

    if split == "encoder":
        out = output_encoder or output
        if out is None and output_dir is not None:
            out = output_dir / f"{model_name}-encoder-{outtype}.gguf"
        if out is None:
            raise ValueError("Provide --output, --output-encoder, or --output-dir for --split encoder")
        return {"encoder": out}

    if split == "decoder":
        out = output_decoder or output
        if out is None and output_dir is not None:
            out = output_dir / f"{model_name}-decoder-{outtype}.gguf"
        if out is None:
            raise ValueError("Provide --output, --output-decoder, or --output-dir for --split decoder")
        return {"decoder": out}

    if split == "unified":
        out = output
        if out is None and output_dir is not None:
            out = output_dir / f"{model_name}-unified-{outtype}.gguf"
        if out is None:
            raise ValueError("Provide --output or --output-dir for --split unified")
        return {"unified": out}

    raise ValueError(f"Unsupported --split '{split}', expected one of {SUPPORTED_SPLITS}")


def convert_moss_audio_codec(
    model_dir: Path | str,
    *,
    split: str = "both",
    output: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    output_encoder: Optional[Path | str] = None,
    output_decoder: Optional[Path | str] = None,
    outtype: str = "f16",
    num_quantizers: Optional[int] = None,
    dry_run: bool = False,
    check_finite: bool = True,
) -> Dict[str, Any]:
    """Convert a MOSS-Audio-Tokenizer checkpoint into split or unified GGUF file(s)."""
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split '{split}', expected one of {SUPPORTED_SPLITS}")

    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    spec = parse_audio_codec_config(cfg, num_quantizers=num_quantizers)
    roles = ["encoder", "decoder"] if split == "both" else [split]

    out_paths: Dict[str, Path] = {}
    if not dry_run:
        out_paths = _resolve_split_outputs(
            split=split,
            output=Path(output) if output is not None else None,
            output_dir=Path(output_dir) if output_dir is not None else None,
            output_encoder=Path(output_encoder) if output_encoder is not None else None,
            output_decoder=Path(output_decoder) if output_decoder is not None else None,
            model_name=model_dir.name,
            outtype=outtype,
        )

    report: Dict[str, Any] = {
        "variant": spec.variant,
        "split": split,
        "outtype": outtype,
        "dry_run": dry_run,
        "sample_rate": spec.sampling_rate,
        "num_channels": spec.number_channels,
        "channel_layout": spec.channel_layout,
        "downsample_rate": spec.downsample_rate,
        "frame_rate_hz": spec.frame_rate_hz,
        "source_num_quantizers": spec.source_num_quantizers,
        "exported_num_quantizers": spec.exported_num_quantizers,
        "encoder_block_contexts": [s.context_tokens for s in spec.encoder_stages if s.module_type == "Transformer"],
        "decoder_block_contexts": [s.context_tokens for s in spec.decoder_stages if s.module_type == "Transformer"],
        "splits": {},
    }

    gguf = common.ensure_gguf_importable()

    with common.SafeTensorsStore(model_dir) as store:
        report["source_param_count"] = store.total_params()
        for role in roles:
            plan = build_codec_split_plan(store, spec, role=role, outtype=outtype)
            max_wn_norm_err = 0.0

            role_summary: Dict[str, Any] = {
                "role": role,
                "gguf_arch": plan.gguf_arch,
                "tensor_count": len(plan.entries),
                "param_count": plan.total_params,
                "weight_norm_merged_count": plan.weight_norm_merged_count,
                "no_quant_tensors": list(plan.no_quant_tensors),
                "unaligned_32_tensors": list(plan.unaligned_32_tensors),
                "pcm_patch_proj_tensors": list(plan.pcm_patch_proj_tensors),
                "no_kquant_tensors": list(plan.no_kquant_tensors),
                "force_f32_count": len(plan.force_f32_tensors),
            }

            if dry_run:
                # Even in dry-run, validate all weight_norm folds numerically so
                # bad checkpoints fail early.
                for entry in plan.entries:
                    if entry.weight_norm is not None:
                        g_arr = store.read_f32(entry.weight_norm.g_key)
                        v_arr = store.read_f32(entry.weight_norm.v_key)
                        _, err = common.merge_weight_norm_np(
                            g_arr, v_arr, dim=0, squeeze_unit_kernel=True, name=entry.gguf_name
                        )
                        max_wn_norm_err = max(max_wn_norm_err, err)
                role_summary["weight_norm_max_norm_err"] = max_wn_norm_err
                report["splits"][role] = role_summary
                continue

            out_file = out_paths[role]
            out_file.parent.mkdir(parents=True, exist_ok=True)
            writer = gguf.GGUFWriter(str(out_file), plan.gguf_arch)
            _write_codec_metadata(writer, plan, model_name=model_dir.name)

            entries_by_name = {e.gguf_name: e for e in plan.entries}
            tensor_specs = [(e.gguf_name, e.shape, e.target_dtype) for e in plan.entries]

            def _load_one(gguf_name: str, target_dt: str) -> np.ndarray:
                nonlocal max_wn_norm_err
                entry = entries_by_name[gguf_name]
                if entry.weight_norm is not None:
                    g_arr = store.read_f32(entry.weight_norm.g_key)
                    v_arr = store.read_f32(entry.weight_norm.v_key)
                    merged_f32, norm_err = common.merge_weight_norm_np(
                        g_arr, v_arr, dim=0, squeeze_unit_kernel=True, name=gguf_name
                    )
                    if norm_err > 1e-4:
                        raise ValueError(
                            f"weight_norm verification failed for '{gguf_name}': max_norm_err={norm_err}"
                        )
                    max_wn_norm_err = max(max_wn_norm_err, norm_err)
                    prepared, _ = common.prepare_tensor_for_gguf(
                        merged_f32, "F32", target_dt, name=gguf_name, check_finite=check_finite
                    )
                    return prepared

                assert entry.source_key is not None
                arr = store.read_numpy(entry.source_key)
                src_dt = store.dtype(entry.source_key)
                if entry.squeeze_rms_alpha:
                    arr = arr.reshape(-1)
                elif arr.ndim == 3 and arr.shape[2] == 1 and gguf_name.startswith("quantizer."):
                    arr = arr[:, :, 0]
                prepared, _ = common.prepare_tensor_for_gguf(
                    arr, src_dt, target_dt, name=gguf_name, check_finite=check_finite
                )
                return prepared

            common.stream_write_gguf(writer, tensor_specs, _load_one)
            role_summary["output_path"] = str(out_file)
            role_summary["output_nbytes"] = out_file.stat().st_size
            role_summary["weight_norm_max_norm_err"] = max_wn_norm_err
            report["splits"][role] = role_summary

    return report


def verify_moss_audio_codec_gguf(gguf_path: Path | str) -> Dict[str, Any]:
    """Read back and validate a MOSS-Audio-Tokenizer GGUF via ``gguf.GGUFReader``."""
    gguf = common.ensure_gguf_importable()
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    reader = gguf.GGUFReader(str(path))
    meta = common.read_gguf_metadata(reader)

    required_keys = [
        "general.architecture",
        "moss_audio.schema_version",
        "moss_audio.variant",
        "moss_audio.split_role",
        "moss_audio.sample_rate",
        "moss_audio.downsample_rate",
        "moss_audio.num_channels",
        "moss_audio.enable_channel_interleave",
        "moss_audio.channel_layout",
        "moss_audio.frame_rate_hz",
        "moss_audio.encoder.block_contexts",
        "moss_audio.decoder.block_contexts",
        "moss_audio.context_windows",
        "moss_audio.quantizer.type",
        "moss_audio.quantizer.num_quantizers",
        "moss_audio.quantizer.codebook_size",
        "moss_audio.quantizer.codebook_dim",
        "moss_audio.quantizer.weight_norm_folded",
        "moss_audio.quant_guard.no_quant_tensors",
        "moss_audio.quant_guard.no_kquant_tensors",
        "moss_audio.quant_guard.force_f32_tensors",
        "moss_audio.stats.param_count",
    ]
    missing = [k for k in required_keys if k not in meta]
    if missing:
        raise ValueError(f"Audio codec GGUF missing required metadata keys: {missing}")

    tensors_by_name = {t.name: t for t in reader.tensors}
    total_params = 0
    for t in reader.tensors:
        total_params += int(math.prod(int(d) for d in t.shape))
        # Ensure zero unmerged weight_norm leftovers.
        if "parametrizations" in t.name or t.name.endswith(".weight_g") or t.name.endswith(".weight_v"):
            raise ValueError(f"Unmerged weight_norm tensor leaked into GGUF: '{t.name}'")
        # Enforce quantizer F32 guard.
        if t.name.startswith("quantizer.") and t.tensor_type != gguf.GGMLQuantizationType.F32:
            raise ValueError(f"Quantizer tensor '{t.name}' must be F32, got {t.tensor_type}")

    expected_params = int(meta["moss_audio.stats.param_count"])
    if total_params != expected_params:
        raise ValueError(f"Tensor param count {total_params} != moss_audio.stats.param_count {expected_params}")

    # Enforce dim=240 / unaligned-32 F16/F32 guard (never BF16 or low-bit quantized).
    allowed_unaligned = {gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32}
    for tname in meta.get("moss_audio.quant_guard.unaligned_32_tensors", []):
        if tname not in tensors_by_name:
            raise ValueError(f"unaligned_32 tensor '{tname}' missing from GGUF")
        if tensors_by_name[tname].tensor_type not in allowed_unaligned:
            raise ValueError(
                f"Unaligned tensor '{tname}' must be F16/F32, got {tensors_by_name[tname].tensor_type}"
            )
    for tname in meta.get("moss_audio.quant_guard.pcm_patch_proj_tensors", []):
        if tname not in tensors_by_name:
            raise ValueError(f"pcm_patch_proj tensor '{tname}' missing from GGUF")
        if tensors_by_name[tname].tensor_type not in allowed_unaligned:
            raise ValueError(
                f"PCM patch projection '{tname}' must be F16/F32, got {tensors_by_name[tname].tensor_type}"
            )

    # Verify all force_f32 tensors are F32.
    for tname in meta["moss_audio.quant_guard.force_f32_tensors"]:
        if tname not in tensors_by_name:
            raise ValueError(f"force_f32 tensor '{tname}' missing from GGUF")
        if tensors_by_name[tname].tensor_type != gguf.GGMLQuantizationType.F32:
            raise ValueError(
                f"force_f32 tensor '{tname}' expected F32, got {tensors_by_name[tname].tensor_type}"
            )

    return {
        "verified": True,
        "path": str(path),
        "variant": meta["moss_audio.variant"],
        "split_role": meta["moss_audio.split_role"],
        "architecture": meta["general.architecture"],
        "sample_rate": int(meta["moss_audio.sample_rate"]),
        "num_channels": int(meta["moss_audio.num_channels"]),
        "channel_layout": meta["moss_audio.channel_layout"],
        "encoder_block_contexts": [int(x) for x in meta["moss_audio.encoder.block_contexts"]],
        "decoder_block_contexts": [int(x) for x in meta["moss_audio.decoder.block_contexts"]],
        "num_quantizers": int(meta["moss_audio.quantizer.num_quantizers"]),
        "tensor_count": len(reader.tensors),
        "param_count": total_params,
        "weight_norm_folded_count": int(meta["moss_audio.quantizer.weight_norm_folded_count"]),
        "no_quant_count": len(meta["moss_audio.quant_guard.no_quant_tensors"]),
        "no_kquant_count": len(meta["moss_audio.quant_guard.no_kquant_tensors"]),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert MOSS-Audio-Tokenizer (v2 / Nano) checkpoint to split or unified GGUF."
    )
    parser.add_argument("--model-dir", type=Path, help="Input HF audio tokenizer directory")
    parser.add_argument(
        "--split",
        choices=SUPPORTED_SPLITS,
        default="both",
        help="Export mode: encoder, decoder, both (2 split GGUFs), or unified (default: both)",
    )
    parser.add_argument("--output", "-o", type=Path, help="Output GGUF path (or base stem for --split both)")
    parser.add_argument("--output-dir", type=Path, help="Output directory when auto-naming split GGUFs")
    parser.add_argument("--output-encoder", type=Path, help="Explicit output path for encoder GGUF")
    parser.add_argument("--output-decoder", type=Path, help="Explicit output path for decoder GGUF")
    parser.add_argument(
        "--outtype",
        choices=common.SUPPORTED_OUTTYPES,
        default="f16",
        help="Target floating dtype for Transformer weights (default: f16; quantizer always F32)",
    )
    parser.add_argument(
        "--num-quantizers",
        type=int,
        default=None,
        help="Optional prefix of RVQ/RLFQ quantizers to export (e.g. 12 for v1.5; default: all in config)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze checkpoint, verify weight_norm folds & guards, print JSON summary without writing GGUF",
    )
    parser.add_argument(
        "--verify-only",
        type=Path,
        metavar="GGUF_PATH",
        help="Read back and verify an existing audio codec GGUF file",
    )
    parser.add_argument(
        "--no-check-finite",
        action="store_true",
        help="Skip per-tensor NaN/Inf scan during streaming export",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_only is not None:
        report = verify_moss_audio_codec_gguf(args.verify_only)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.model_dir is None:
        parser.error("--model-dir is required unless --verify-only is used")

    report = convert_moss_audio_codec(
        args.model_dir,
        split=args.split,
        output=args.output,
        output_dir=args.output_dir,
        output_encoder=args.output_encoder,
        output_decoder=args.output_decoder,
        outtype=args.outtype,
        num_quantizers=args.num_quantizers,
        dry_run=args.dry_run,
        check_finite=not args.no_check_finite,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
