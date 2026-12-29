#!/usr/bin/env python3
"""Offline synthetic unit tests for MOSS-TTS & MOSS-Audio-Tokenizer GGUF converters.

Runs with zero network access, zero large checkpoints, and zero hard dependency
on ``torch`` or ``safetensors`` (uses pure Python + NumPy + in-repo ``gguf-py``).
PyTorch forward-pass reference export tests run automatically when ``torch`` is
available and skip cleanly in minimal NumPy-only CI environments.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common as common  # type: ignore
import convert_moss_audio_codec_to_gguf as codec_conv  # type: ignore
import convert_moss_tts_to_gguf as tts_conv  # type: ignore
import export_moss_tts_ref as ref_exp  # type: ignore

try:
    HAS_TORCH = importlib.util.find_spec("torch") is not None
except ModuleNotFoundError:
    HAS_TORCH = False


def _rng(seed: int = 1234) -> np.random.Generator:
    return np.random.default_rng(seed)


def _create_mini_v15_checkpoint(
    root: Path,
    *,
    hidden: int = 160,
    global_layers: int = 2,
    global_heads: int = 4,
    global_kv_heads: int = 2,
    global_head_dim: int = 40,
    global_ffn: int = 256,
    local_heads: int = 2,  # 160 / 2 == 80 (exercises head_dim=80 HTP F16 KV guard!)
    local_ffn: int = 256,
    vocab_size: int = 128,
    n_vq: int = 12,
    audio_vocab_size: int = 32,
    untie_text_head: bool = False,
    untie_audio_head_idx: int | None = None,
    extra_unmapped_key: str | None = None,
    inject_nan_in_norm: bool = False,
) -> Dict[str, np.ndarray]:
    """Create a synthetic MOSS-TTS-Local-Transformer-v1.5 BF16 checkpoint."""
    rng = _rng(101)
    root.mkdir(parents=True, exist_ok=True)
    slot_id = 120
    end_id = 121

    cfg = {
        "model_type": "moss_tts_local",
        "architectures": ["MossTTSLocalModel"],
        "qwen3_config": {
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": global_ffn,
            "num_hidden_layers": global_layers,
            "num_attention_heads": global_heads,
            "num_key_value_heads": global_kv_heads,
            "head_dim": global_head_dim,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "vocab_size": vocab_size,
            "hidden_act": "silu",
            "pad_token_id": 115,
            "eos_token_id": 115,
            "bos_token_id": 115,
            "tie_word_embeddings": True,
        },
        "gpt2_config": {
            "model_type": "gpt2",
            "n_embd": hidden,
            "n_head": local_heads,
            "n_inner": local_ffn,
            "n_layer": 1,
            "n_positions": n_vq + 1,
            "n_ctx": n_vq + 1,
            "activation_function": "silu",
            "layer_norm_epsilon": 1e-6,
            "position_embedding_type": "rope",
            "rope_base": 1000000.0,
            "vocab_size": vocab_size,
        },
        "n_vq": n_vq,
        "audio_vocab_size": audio_vocab_size,
        "audio_codebook_sizes": [audio_vocab_size] * n_vq,
        "audio_pad_token_id": audio_vocab_size,
        "audio_pad_code": audio_vocab_size,
        "pad_token_id": 115,
        "im_start_token_id": 116,
        "im_end_token_id": 117,
        "audio_start_token_id": 118,
        "audio_end_token_id": end_id,
        "audio_user_slot_token_id": 119,
        "audio_assistant_slot_token_id": slot_id,
        "audio_assistant_gen_slot_token_id": slot_id,
        "sampling_rate": 48000,
        "local_transformer_layers": 1,
        "local_text_head_mode": "binary",
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Minimal Qwen2-style BPE tokenizer.json
    vocab = {f"tok_{i}": i for i in range(115)}
    added = [
        {"id": 115, "content": "<|endoftext|>", "special": True},
        {"id": 116, "content": "<|im_start|>", "special": True},
        {"id": 117, "content": "<|im_end|>", "special": True},
        {"id": 118, "content": "<|audio_start|>", "special": True},
        {"id": 119, "content": "<|vision_pad|>", "special": True},
        {"id": slot_id, "content": "<|video_pad|>", "special": True},
        {"id": end_id, "content": "<|audio_end|>", "special": True},
    ]
    tok_json = {
        "version": "1.0",
        "added_tokens": added,
        "model": {
            "type": "BPE",
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [["tok_0", "tok_1"], ["tok_2", "tok_3"]],
        },
    }
    (root / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "add_bos_token": False,
            }
        ),
        encoding="utf-8",
    )

    def _bf16(shape: Tuple[int, ...], scale: float = 0.05) -> Tuple[str, np.ndarray]:
        f32 = (rng.standard_normal(shape) * scale).astype(np.float32)
        return ("BF16", common.f32_to_bf16_u16(f32))

    tensors: Dict[str, Tuple[str, np.ndarray]] = {}
    emb_bf16 = _bf16((vocab_size, hidden))
    tensors["transformer.embed_tokens.weight"] = emb_bf16

    if untie_text_head:
        lm_u16 = emb_bf16[1].copy()
        lm_u16[0, 0] ^= np.uint16(1)  # 1-ULP difference -> must NOT be dropped!
        tensors["text_lm_head.weight"] = ("BF16", lm_u16)
    else:
        tensors["text_lm_head.weight"] = ("BF16", emb_bf16[1].copy())

    # Independently fine-tuned local_text_lm_head != embed_tokens[[slot_id, end_id]]
    lth_f32 = common.bf16_u16_to_f32(emb_bf16[1][[slot_id, end_id]]) + np.float32(0.125)
    lth_u16 = common.f32_to_bf16_u16(lth_f32)
    tensors["local_text_lm_head.weight"] = ("BF16", lth_u16)

    final_norm = np.ones((hidden,), dtype=np.float32)
    if inject_nan_in_norm:
        final_norm[0] = np.nan
    tensors["transformer.norm.weight"] = ("BF16", common.f32_to_bf16_u16(final_norm))

    for lid in range(global_layers):
        p = f"transformer.layers.{lid}"
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", common.f32_to_bf16_u16(np.ones((hidden,), np.float32)))
        tensors[f"{p}.post_attention_layernorm.weight"] = (
            "BF16",
            common.f32_to_bf16_u16(np.ones((hidden,), np.float32)),
        )
        tensors[f"{p}.self_attn.q_proj.weight"] = _bf16((global_heads * global_head_dim, hidden))
        tensors[f"{p}.self_attn.k_proj.weight"] = _bf16((global_kv_heads * global_head_dim, hidden))
        tensors[f"{p}.self_attn.v_proj.weight"] = _bf16((global_kv_heads * global_head_dim, hidden))
        tensors[f"{p}.self_attn.o_proj.weight"] = _bf16((hidden, global_heads * global_head_dim))
        tensors[f"{p}.self_attn.q_norm.weight"] = (
            "BF16",
            common.f32_to_bf16_u16(np.ones((global_head_dim,), np.float32)),
        )
        tensors[f"{p}.self_attn.k_norm.weight"] = (
            "BF16",
            common.f32_to_bf16_u16(np.ones((global_head_dim,), np.float32)),
        )
        tensors[f"{p}.mlp.gate_proj.weight"] = _bf16((global_ffn, hidden))
        tensors[f"{p}.mlp.up_proj.weight"] = _bf16((global_ffn, hidden))
        tensors[f"{p}.mlp.down_proj.weight"] = _bf16((hidden, global_ffn))

    # Local 1L GPT-2
    lp = "local_transformer.h.0"
    tensors[f"{lp}.ln_1.weight"] = ("BF16", common.f32_to_bf16_u16(np.ones((hidden,), np.float32)))
    tensors[f"{lp}.ln_1.bias"] = ("BF16", common.f32_to_bf16_u16(np.zeros((hidden,), np.float32)))
    tensors[f"{lp}.ln_2.weight"] = ("BF16", common.f32_to_bf16_u16(np.ones((hidden,), np.float32)))
    tensors[f"{lp}.ln_2.bias"] = ("BF16", common.f32_to_bf16_u16(np.zeros((hidden,), np.float32)))
    tensors[f"{lp}.attn.c_attn.weight"] = _bf16((3 * hidden, hidden))
    tensors[f"{lp}.attn.c_attn.bias"] = _bf16((3 * hidden,), scale=0.01)
    tensors[f"{lp}.attn.c_proj.weight"] = _bf16((hidden, hidden))
    tensors[f"{lp}.attn.c_proj.bias"] = _bf16((hidden,), scale=0.01)
    tensors[f"{lp}.mlp.fc_in.weight"] = _bf16((local_ffn, hidden))
    tensors[f"{lp}.mlp.fc_in.bias"] = _bf16((local_ffn,), scale=0.01)
    tensors[f"{lp}.mlp.fc_out.weight"] = _bf16((hidden, local_ffn))
    tensors[f"{lp}.mlp.fc_out.bias"] = _bf16((hidden,), scale=0.01)
    tensors["local_transformer.ln_f.weight"] = ("BF16", common.f32_to_bf16_u16(np.ones((hidden,), np.float32)))
    tensors["local_transformer.ln_f.bias"] = ("BF16", common.f32_to_bf16_u16(np.zeros((hidden,), np.float32)))

    # 12 RVQ audio embeddings & heads
    for i in range(n_vq):
        ae = _bf16((audio_vocab_size, hidden))
        tensors[f"audio_embeddings.{i}.weight"] = ae
        if untie_audio_head_idx is not None and i == untie_audio_head_idx:
            ah_u16 = ae[1].copy()
            ah_u16[1, 2] ^= np.uint16(1)
            tensors[f"audio_lm_heads.{i}.weight"] = ("BF16", ah_u16)
        else:
            tensors[f"audio_lm_heads.{i}.weight"] = ("BF16", ae[1].copy())

    if extra_unmapped_key is not None:
        tensors[extra_unmapped_key] = _bf16((4, 4))

    common.write_safetensors(root / "model.safetensors", tensors)
    return {
        "local_text_lm_head_u16": lth_u16,
        "local_text_lm_head_f32": common.bf16_u16_to_f32(lth_u16),
    }


def _create_mini_nano_tts_checkpoint(root: Path) -> None:
    """Create a synthetic MOSS-TTS-Nano (GPT-2 Global + 1L Depth + 16 RVQ) checkpoint."""
    rng = _rng(202)
    root.mkdir(parents=True, exist_ok=True)
    hidden = 64
    n_heads = 4
    n_inner = 128
    global_layers = 2
    n_vq = 16
    vocab_size = 96
    audio_vocab_size = 32

    cfg = {
        "model_type": "moss_tts_nano",
        "architectures": ["MossTTSNanoForCausalLM"],
        "gpt2_config": {
            "model_type": "gpt2",
            "n_embd": hidden,
            "n_head": n_heads,
            "n_inner": n_inner,
            "n_layer": global_layers,
            "n_positions": 2048,
            "activation_function": "gelu_new",
            "layer_norm_epsilon": 1e-5,
            "position_embedding_type": "rope",
            "rope_base": 10000.0,
            "vocab_size": vocab_size,
        },
        "local_transformer_layers": 1,
        "n_vq": n_vq,
        "audio_vocab_size": audio_vocab_size,
        "audio_pad_token_id": audio_vocab_size,
        "sampling_rate": 48000,
        "local_text_head_mode": "binary",
        "audio_assistant_slot_token_id": 90,
        "audio_end_token_id": 91,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _f32(shape: Tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    tensors: Dict[str, np.ndarray] = {}
    wte = _f32((vocab_size, hidden))
    tensors["transformer.wte.weight"] = wte
    tensors["text_lm_head.weight"] = wte.copy()
    tensors["local_text_lm_head.weight"] = _f32((2, hidden))

    for prefix, n_layers in (("transformer", global_layers), ("local_transformer", 1)):
        tensors[f"{prefix}.ln_f.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{prefix}.ln_f.bias"] = np.zeros((hidden,), dtype=np.float32)
        for lid in range(n_layers):
            bp = f"{prefix}.h.{lid}"
            tensors[f"{bp}.ln_1.weight"] = np.ones((hidden,), dtype=np.float32)
            tensors[f"{bp}.ln_1.bias"] = np.zeros((hidden,), dtype=np.float32)
            tensors[f"{bp}.ln_2.weight"] = np.ones((hidden,), dtype=np.float32)
            tensors[f"{bp}.ln_2.bias"] = np.zeros((hidden,), dtype=np.float32)
            tensors[f"{bp}.attn.c_attn.weight"] = _f32((3 * hidden, hidden))
            tensors[f"{bp}.attn.c_attn.bias"] = _f32((3 * hidden,), 0.01)
            tensors[f"{bp}.attn.c_proj.weight"] = _f32((hidden, hidden))
            tensors[f"{bp}.attn.c_proj.bias"] = _f32((hidden,), 0.01)
            tensors[f"{bp}.mlp.fc_in.weight"] = _f32((n_inner, hidden))
            tensors[f"{bp}.mlp.fc_in.bias"] = _f32((n_inner,), 0.01)
            tensors[f"{bp}.mlp.fc_out.weight"] = _f32((hidden, n_inner))
            tensors[f"{bp}.mlp.fc_out.bias"] = _f32((hidden,), 0.01)

    for i in range(n_vq):
        ae = _f32((audio_vocab_size, hidden))
        tensors[f"audio_embeddings.{i}.weight"] = ae
        tensors[f"audio_lm_heads.{i}.weight"] = ae.copy()

    common.write_safetensors(root / "model.safetensors", tensors)


def _create_mini_audio_tokenizer_v2_checkpoint(
    root: Path,
    *,
    use_legacy_keys: bool = False,
    num_quantizers: int = 16,
) -> Dict[str, np.ndarray]:
    """Create a synthetic 6-stage MOSS-Audio-Tokenizer-v2 checkpoint preserving
    real alignment-critical dimensions (240, 384, 640) and exact 48 kHz stereo
    context durations ``[1, 2, 4, 8, 10, 10]`` -> ``[400, 400, 400, 400, 250, 125]``.
    """
    rng = _rng(303)
    root.mkdir(parents=True, exist_ok=True)

    # Keep transformer internal width tiny (d_model=64, 1 layer/stage) for instant CI
    # while preserving exact patch sizes [240,2,2,2,2,2] and real projection dims (240/384/640)!
    enc_kwargs = [
        {"module_type": "PatchedPretransform", "patch_size": 240},
        {
            "module_type": "Transformer",
            "input_dimension": 240,
            "output_dimension": 384,
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 1,
            "dim_feedforward": 128,
            "causal": True,
            "norm": "layer_norm",
            "positional_embedding": "rope",
            "max_period": 10000,
            "gating": "none",
            "layer_scale": 0.01,
            "context_duration": 1.0,
        },
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {
            "module_type": "Transformer",
            "input_dimension": 768,
            "output_dimension": 384,
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 1,
            "dim_feedforward": 128,
            "causal": True,
            "norm": "layer_norm",
            "positional_embedding": "rope",
            "max_period": 10000,
            "gating": "none",
            "layer_scale": 0.01,
            "context_duration": 2.0,
        },
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {
            "module_type": "Transformer",
            "input_dimension": 768,
            "output_dimension": 384,
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 1,
            "dim_feedforward": 128,
            "causal": True,
            "norm": "layer_norm",
            "positional_embedding": "rope",
            "max_period": 10000,
            "gating": "none",
            "layer_scale": 0.01,
            "context_duration": 4.0,
        },
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {
            "module_type": "Transformer",
            "input_dimension": 768,
            "output_dimension": 384,
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 1,
            "dim_feedforward": 128,
            "causal": True,
            "norm": "layer_norm",
            "positional_embedding": "rope",
            "max_period": 10000,
            "gating": "none",
            "layer_scale": 0.01,
            "context_duration": 8.0,
        },
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {
            "module_type": "Transformer",
            "input_dimension": 768,
            "output_dimension": 640,
            "d_model": 64,
            "num_heads": 4,
            "num_layers": 1,
            "dim_feedforward": 128,
            "causal": True,
            "norm": "layer_norm",
            "positional_embedding": "rope",
            "max_period": 10000,
            "gating": "none",
            "layer_scale": 0.01,
            "context_duration": 10.0,
        },
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {
            "module_type": "Transformer",
            "input_dimension": 1280,
            "output_dimension": 64,
            "d_model": 128,
            "num_heads": 4,
            "num_layers": 1,
            "dim_feedforward": 256,
            "causal": True,
            "norm": "layer_norm",
            "positional_embedding": "rope",
            "max_period": 10000,
            "gating": "none",
            "layer_scale": 0.01,
            "context_duration": 10.0,
        },
    ]

    # Mirror into decoder_kwargs
    dec_kwargs: List[Dict[str, Any]] = []
    for item in reversed(enc_kwargs):
        d = dict(item)
        if d["module_type"] == "Transformer":
            d["input_dimension"], d["output_dimension"] = d["output_dimension"], d["input_dimension"]
        dec_kwargs.append(d)

    # Set decoder stage 0 d_model=128 and stages 2..10 d_model=64, input_dims = [64, 640, 384, 384, 384, 384]
    # Note: reversing enc outputs [64, 640, 384, 384, 384, 384] -> dec inputs are [64, 640, 384, 384, 384, 384]
    # and dec stage 10 output_dimension is 240!
    code_dim = 64
    rvq_dim = 32
    cb_size = 32
    cb_dim = 8

    cfg = {
        "model_type": "moss-audio-tokenizer",
        "architectures": ["MossAudioTokenizerModel"],
        "sampling_rate": 48000,
        "downsample_rate": 3840,
        "number_channels": 2,
        "enable_channel_interleave": True,
        "causal_transformer_context_duration": 10.0,
        "code_dim": code_dim,
        "encoder_kwargs": enc_kwargs,
        "decoder_kwargs": dec_kwargs,
        "quantizer_type": "rlfq",
        "quantizer_kwargs": {
            "input_dim": code_dim,
            "rvq_dim": rvq_dim,
            "output_dim": code_dim,
            "num_quantizers": num_quantizers,
            "codebook_size": cb_size,
            "codebook_dim": cb_dim,
            "quantizer_type": "rlfq",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _f32(shape: Tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    shard1: Dict[str, np.ndarray] = {}
    shard2: Dict[str, np.ndarray] = {}
    expected_merged: Dict[str, np.ndarray] = {}

    def _add_tf_stack(side: str, kwargs_list: List[Dict[str, Any]], target: Dict[str, np.ndarray]) -> None:
        for mod_idx, m in enumerate(kwargs_list):
            if m["module_type"] != "Transformer":
                continue
            d_in = m["input_dimension"]
            d_out = m["output_dimension"]
            d_model = m["d_model"]
            d_ff = m["dim_feedforward"]
            target[f"{side}.{mod_idx}.input_proj.weight"] = _f32((d_model, d_in))
            target[f"{side}.{mod_idx}.output_proj.weight"] = _f32((d_out, d_model))
            for lid in range(m["num_layers"]):
                lp = f"{side}.{mod_idx}.transformer.layers.{lid}"
                target[f"{lp}.norm1.weight"] = np.ones((d_model,), dtype=np.float32)
                target[f"{lp}.norm1.bias"] = np.zeros((d_model,), dtype=np.float32)
                target[f"{lp}.norm2.weight"] = np.ones((d_model,), dtype=np.float32)
                target[f"{lp}.norm2.bias"] = np.zeros((d_model,), dtype=np.float32)
                target[f"{lp}.layer_scale_1.scale"] = np.full((d_model,), 0.01, dtype=np.float32)
                target[f"{lp}.layer_scale_2.scale"] = np.full((d_model,), 0.01, dtype=np.float32)
                if use_legacy_keys:
                    target[f"{lp}.self_attn.in_projs.0.weight"] = _f32((3 * d_model, d_model))
                    target[f"{lp}.self_attn.out_projs.0.weight"] = _f32((d_model, d_model))
                    target[f"{lp}.linear1.weight"] = _f32((d_ff, d_model))
                    target[f"{lp}.linear2.weight"] = _f32((d_model, d_ff))
                else:
                    target[f"{lp}.self_attn.in_proj.weight"] = _f32((3 * d_model, d_model))
                    target[f"{lp}.self_attn.out_proj.weight"] = _f32((d_model, d_model))
                    target[f"{lp}.ffn.0.weight"] = _f32((d_ff, d_model))
                    target[f"{lp}.ffn.2.weight"] = _f32((d_model, d_ff))

    _add_tf_stack("encoder", enc_kwargs, shard1)
    _add_tf_stack("decoder", dec_kwargs, shard2)

    def _add_wn_conv1d(prefix: str, gguf_key: str, c_out: int, c_in: int, target: Dict[str, np.ndarray]) -> None:
        g = (np.abs(rng.standard_normal((c_out, 1, 1))) + 0.25).astype(np.float32)
        v = (rng.standard_normal((c_out, c_in, 1)) * 0.5).astype(np.float32)
        b = _f32((c_out,), 0.01)
        if use_legacy_keys:
            target[f"{prefix}.weight_g"] = g
            target[f"{prefix}.weight_v"] = v
        else:
            target[f"{prefix}.parametrizations.weight.original0"] = g
            target[f"{prefix}.parametrizations.weight.original1"] = v
        target[f"{prefix}.bias"] = b

        # Reference float64 weight_norm folding
        v64 = v.astype(np.float64)
        g64 = g.astype(np.float64)
        norm = np.sqrt(np.sum(v64 * v64, axis=(1, 2), keepdims=True))
        expected_merged[gguf_key] = (g64 * v64 / norm)[:, :, 0].astype(np.float32)

    _add_wn_conv1d("quantizer.input_proj", "quantizer.in_proj.weight", rvq_dim, code_dim, shard1)
    _add_wn_conv1d("quantizer.output_proj", "quantizer.out_proj.weight", code_dim, rvq_dim, shard2)
    for q in range(num_quantizers):
        qp = f"quantizer.quantizers.{q}"
        shard2[f"{qp}.codebook.weight"] = _f32((cb_size, cb_dim), 0.5)
        _add_wn_conv1d(f"{qp}.in_proj", f"quantizer.vq.{q}.in_proj.weight", cb_dim, rvq_dim, shard1)
        _add_wn_conv1d(f"{qp}.out_proj", f"quantizer.vq.{q}.out_proj.weight", rvq_dim, cb_dim, shard2)

    common.write_safetensors(root / "model-00001-of-00002.safetensors", shard1)
    common.write_safetensors(root / "model-00002-of-00002.safetensors", shard2)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return expected_merged


def _create_mini_audio_tokenizer_nano_checkpoint(root: Path) -> None:
    """Create a synthetic 4-stage MOSS-Audio-Tokenizer-Nano (patch [240,2,2,2,4], 16 RVQ)."""
    rng = _rng(404)
    root.mkdir(parents=True, exist_ok=True)
    d = 64
    enc_kwargs = [
        {"module_type": "PatchedPretransform", "patch_size": 240},
        {"module_type": "Transformer", "input_dimension": 240, "output_dimension": 64, "d_model": d,
         "num_heads": 4, "num_layers": 1, "dim_feedforward": 128, "causal": True, "norm": "layer_norm",
         "positional_embedding": "rope", "max_period": 10000, "gating": "none", "layer_scale": 0.01,
         "context_duration": 1.0},
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {"module_type": "Transformer", "input_dimension": 128, "output_dimension": 64, "d_model": d,
         "num_heads": 4, "num_layers": 1, "dim_feedforward": 128, "causal": True, "norm": "layer_norm",
         "positional_embedding": "rope", "max_period": 10000, "gating": "none", "layer_scale": 0.01,
         "context_duration": 2.0},
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {"module_type": "Transformer", "input_dimension": 128, "output_dimension": 64, "d_model": d,
         "num_heads": 4, "num_layers": 1, "dim_feedforward": 128, "causal": True, "norm": "layer_norm",
         "positional_embedding": "rope", "max_period": 10000, "gating": "none", "layer_scale": 0.01,
         "context_duration": 4.0},
        {"module_type": "PatchedPretransform", "patch_size": 2},
        {"module_type": "PatchedPretransform", "patch_size": 4},
        {"module_type": "Transformer", "input_dimension": 256, "output_dimension": 64, "d_model": d,
         "num_heads": 4, "num_layers": 1, "dim_feedforward": 128, "causal": True, "norm": "layer_norm",
         "positional_embedding": "rope", "max_period": 10000, "gating": "none", "layer_scale": 0.01,
         "context_duration": 10.0},
    ]
    dec_kwargs = []
    for item in reversed(enc_kwargs):
        it = dict(item)
        if it["module_type"] == "Transformer":
            it["input_dimension"], it["output_dimension"] = it["output_dimension"], it["input_dimension"]
        dec_kwargs.append(it)

    cfg = {
        "model_type": "moss-audio-tokenizer",
        "sampling_rate": 48000,
        "downsample_rate": 3840,
        "number_channels": 2,
        "enable_channel_interleave": True,
        "code_dim": d,
        "encoder_kwargs": enc_kwargs,
        "decoder_kwargs": dec_kwargs,
        "quantizer_type": "rlfq",
        "quantizer_kwargs": {
            "input_dim": d,
            "rvq_dim": d,
            "output_dim": d,
            "num_quantizers": 16,
            "codebook_size": 32,
            "codebook_dim": 8,
            "quantizer_type": "rlfq",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def _f32(shape: Tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    tensors: Dict[str, np.ndarray] = {}
    for side, klist in (("encoder", enc_kwargs), ("decoder", dec_kwargs)):
        for midx, m in enumerate(klist):
            if m["module_type"] != "Transformer":
                continue
            tensors[f"{side}.{midx}.input_proj.weight"] = _f32((d, m["input_dimension"]))
            tensors[f"{side}.{midx}.output_proj.weight"] = _f32((m["output_dimension"], d))
            lp = f"{side}.{midx}.transformer.layers.0"
            tensors[f"{lp}.norm1.weight"] = np.ones((d,), np.float32)
            tensors[f"{lp}.norm1.bias"] = np.zeros((d,), np.float32)
            tensors[f"{lp}.norm2.weight"] = np.ones((d,), np.float32)
            tensors[f"{lp}.norm2.bias"] = np.zeros((d,), np.float32)
            tensors[f"{lp}.layer_scale_1.scale"] = np.full((d,), 0.01, np.float32)
            tensors[f"{lp}.layer_scale_2.scale"] = np.full((d,), 0.01, np.float32)
            tensors[f"{lp}.self_attn.in_proj.weight"] = _f32((3 * d, d))
            tensors[f"{lp}.self_attn.out_proj.weight"] = _f32((d, d))
            tensors[f"{lp}.ffn.0.weight"] = _f32((128, d))
            tensors[f"{lp}.ffn.2.weight"] = _f32((d, 128))

    for q in range(16):
        qp = f"quantizer.quantizers.{q}"
        tensors[f"{qp}.codebook.weight"] = _f32((32, 8), 0.5)
        for sub, co, ci in (("in_proj", 8, d), ("out_proj", d, 8)):
            tensors[f"{qp}.{sub}.parametrizations.weight.original0"] = np.ones((co, 1, 1), np.float32)
            tensors[f"{qp}.{sub}.parametrizations.weight.original1"] = _f32((co, ci, 1), 0.5)
            tensors[f"{qp}.{sub}.bias"] = np.zeros((co,), np.float32)

    common.write_safetensors(root / "model.safetensors", tensors)


class TestMossTtsConverter(unittest.TestCase):
    def test_v15_tied_dedup_and_local_text_head_preservation(self) -> None:
        gguf = common.ensure_gguf_importable()
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "v15"
            info = _create_mini_v15_checkpoint(model_dir)

            # 1. Dry-run first
            dry = tts_conv.convert_moss_tts(model_dir, dry_run=True, outtype="f16")
            self.assertEqual(dry["variant"], "v1.5")
            self.assertTrue(dry["tied_text_lm_head"])
            self.assertEqual(dry["tied_audio_lm_heads"], [True] * 12)
            self.assertTrue(dry["local_text_head_present"])
            self.assertTrue(dry["local_text_head_independent"])
            self.assertTrue(dry["local_kv_must_be_f16"])
            self.assertEqual(dry["dropped_tensor_count"], 13)  # 1 text_lm_head + 12 audio_lm_heads
            self.assertEqual(
                dry["unique_param_count"],
                dry["source_param_count"] - dry["dropped_param_count"],
            )

            # 2. Export under f16, f32, and bf16 and verify full GGUFReader read-back
            for outtype in ("f16", "f32", "bf16"):
                out_gguf = Path(td) / f"v15-{outtype}.gguf"
                res = tts_conv.convert_moss_tts(model_dir, out_gguf, outtype=outtype)
                self.assertEqual(res["unique_param_count"], dry["unique_param_count"])

                ver = tts_conv.verify_moss_tts_gguf(out_gguf, model_dir=model_dir)
                self.assertTrue(ver["verified"])
                self.assertEqual(ver["variant"], "v1.5")
                self.assertEqual(ver["architecture"], "qwen3")
                self.assertTrue(ver["tied_text_lm_head"])
                self.assertTrue(ver["tied_all_audio_lm_heads"])
                self.assertTrue(ver["local_text_head_independent"])
                self.assertEqual(ver["local_head_max_diff"], 0.0)

                reader = gguf.GGUFReader(str(out_gguf))
                meta = common.read_gguf_metadata(reader)
                tensors = {t.name: t for t in reader.tensors}

                # Redundant tied heads must be absent
                self.assertNotIn("output.weight", tensors)
                for i in range(12):
                    self.assertIn(f"moss_tts.audio_embd.{i}.weight", tensors)
                    self.assertNotIn(f"moss_tts.audio_lm_head.{i}.weight", tensors)

                # Independent local_text_lm_head must be present & exact (lossless!)
                self.assertIn("moss_tts.local_text_lm_head.weight", tensors)
                lth_t = tensors["moss_tts.local_text_lm_head.weight"]
                if outtype == "bf16":
                    self.assertEqual(lth_t.tensor_type, gguf.GGMLQuantizationType.BF16)
                    got_u16 = lth_t.data.view(np.uint16).reshape(info["local_text_lm_head_u16"].shape)
                    np.testing.assert_array_equal(got_u16, info["local_text_lm_head_u16"])
                else:
                    self.assertEqual(lth_t.tensor_type, gguf.GGMLQuantizationType.F32)
                    got_f32 = np.asarray(lth_t.data, dtype=np.float32).reshape(info["local_text_lm_head_f32"].shape)
                    np.testing.assert_array_equal(got_f32, info["local_text_lm_head_f32"])

                # Metadata completeness checks
                self.assertEqual(meta["moss_tts.rvq.num_codebooks"], 12)
                self.assertEqual(meta["moss_tts.local.head_dim"], 80)
                self.assertTrue(meta["moss_tts.quant_guard.local_kv_must_be_f16"])
                self.assertIn("moss_tts.local_text_lm_head.weight", meta["moss_tts.quant_guard.no_quant_tensors"])
                self.assertEqual(meta["tokenizer.ggml.model"], "gpt2")
                self.assertEqual(meta["tokenizer.ggml.pre"], "qwen2")

    def test_untied_weight_protection_never_drops_divergent_heads(self) -> None:
        gguf = common.ensure_gguf_importable()
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "v15_untied"
            _create_mini_v15_checkpoint(model_dir, untie_text_head=True, untie_audio_head_idx=3)
            out_gguf = Path(td) / "v15_untied.gguf"

            res = tts_conv.convert_moss_tts(model_dir, out_gguf, outtype="f16")
            self.assertFalse(res["tied_text_lm_head"])
            self.assertFalse(res["tied_audio_lm_heads"][3])
            self.assertEqual(sum(res["tied_audio_lm_heads"]), 11)
            self.assertEqual(res["dropped_tensor_count"], 11)

            reader = gguf.GGUFReader(str(out_gguf))
            meta = common.read_gguf_metadata(reader)
            tensors = {t.name: t for t in reader.tensors}
            self.assertIn("output.weight", tensors)
            self.assertIn("moss_tts.audio_lm_head.3.weight", tensors)
            self.assertNotIn("moss_tts.audio_lm_head.0.weight", tensors)
            self.assertFalse(meta["moss_tts.tied.text_lm_head"])
            self.assertFalse(meta["moss_tts.tied.all_audio_lm_heads"])
            self.assertFalse(meta["moss_tts.global.skip_lm_head"])

    def test_unmapped_tensor_and_nan_guards_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_unmapped = Path(td) / "unmapped"
            _create_mini_v15_checkpoint(bad_unmapped, extra_unmapped_key="mystery.tensor.weight")
            with self.assertRaisesRegex(ValueError, "unmapped tensor"):
                tts_conv.convert_moss_tts(bad_unmapped, dry_run=True)

            bad_nan = Path(td) / "nan"
            _create_mini_v15_checkpoint(bad_nan, inject_nan_in_norm=True)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                tts_conv.convert_moss_tts(bad_nan, Path(td) / "nan.gguf", outtype="f16")

    def test_nano_tts_conversion_roundtrip(self) -> None:
        gguf = common.ensure_gguf_importable()
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "nano"
            _create_mini_nano_tts_checkpoint(model_dir)
            out_gguf = Path(td) / "nano.gguf"

            res = tts_conv.convert_moss_tts(model_dir, out_gguf, outtype="f16")
            self.assertEqual(res["variant"], "nano")
            self.assertEqual(res["gguf_arch"], "moss_tts_nano")
            self.assertEqual(res["dropped_tensor_count"], 17)  # 1 text_lm_head + 16 audio_lm_heads

            ver = tts_conv.verify_moss_tts_gguf(out_gguf, model_dir=model_dir)
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["variant"], "nano")

            reader = gguf.GGUFReader(str(out_gguf))
            meta = common.read_gguf_metadata(reader)
            tensors = {t.name: t for t in reader.tensors}
            self.assertEqual(meta["moss_tts.rvq.num_codebooks"], 16)
            self.assertEqual(meta["moss_tts.global.backbone_type"], "gpt2")
            self.assertEqual(meta["moss_tts.global.activation"], "gelu_new")
            self.assertIn("blk.0.attn_qkv.weight", tensors)
            self.assertIn("moss_tts.local.blk.0.attn_qkv.weight", tensors)
            self.assertIn("moss_tts.audio_embd.15.weight", tensors)


class TestMossAudioCodecConverter(unittest.TestCase):
    def test_v2_split_weight_norm_contexts_and_alignment_guards(self) -> None:
        gguf = common.ensure_gguf_importable()
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "codec_v2"
            expected_wn = _create_mini_audio_tokenizer_v2_checkpoint(model_dir, num_quantizers=16)

            # Dry-run verifies contexts and weight_norm error
            dry = codec_conv.convert_moss_audio_codec(
                model_dir, split="both", outtype="f16", num_quantizers=12, dry_run=True
            )
            self.assertEqual(dry["encoder_block_contexts"], [400, 400, 400, 400, 250, 125])
            self.assertEqual(dry["decoder_block_contexts"], [125, 250, 400, 400, 400, 400])
            self.assertEqual(dry["sample_rate"], 48000)
            self.assertEqual(dry["num_channels"], 2)
            self.assertEqual(dry["channel_layout"], "interleaved_stereo")
            self.assertEqual(dry["exported_num_quantizers"], 12)
            self.assertLess(dry["splits"]["encoder"]["weight_norm_max_norm_err"], 1e-6)
            self.assertLess(dry["splits"]["decoder"]["weight_norm_max_norm_err"], 1e-6)

            # Convert with --split both under --outtype bf16 to verify dim=240 stays F16
            # and quantizer stays F32 even when bf16 is requested!
            out_dir = Path(td) / "out_split"
            res = codec_conv.convert_moss_audio_codec(
                model_dir, split="both", output_dir=out_dir, outtype="bf16", num_quantizers=12
            )
            enc_path = Path(res["splits"]["encoder"]["output_path"])
            dec_path = Path(res["splits"]["decoder"]["output_path"])

            enc_ver = codec_conv.verify_moss_audio_codec_gguf(enc_path)
            dec_ver = codec_conv.verify_moss_audio_codec_gguf(dec_path)
            self.assertTrue(enc_ver["verified"])
            self.assertTrue(dec_ver["verified"])
            self.assertEqual(enc_ver["encoder_block_contexts"], [400, 400, 400, 400, 250, 125])
            self.assertEqual(dec_ver["decoder_block_contexts"], [125, 250, 400, 400, 400, 400])
            self.assertEqual(enc_ver["num_quantizers"], 12)
            self.assertEqual(dec_ver["num_quantizers"], 12)

            # Inspect encoder GGUF tensors & alignment guards
            enc_reader = gguf.GGUFReader(str(enc_path))
            enc_meta = common.read_gguf_metadata(enc_reader)
            enc_tensors = {t.name: t for t in enc_reader.tensors}

            # dim=240 audio patch projection MUST be F16 (not BF16!) and in no_quant_tensors
            self.assertIn("enc.1.in_proj.weight", enc_tensors)
            self.assertEqual(enc_tensors["enc.1.in_proj.weight"].tensor_type, gguf.GGMLQuantizationType.F16)
            self.assertIn("enc.1.in_proj.weight", enc_meta["moss_audio.quant_guard.no_quant_tensors"])
            self.assertIn("enc.1.in_proj.weight", enc_meta["moss_audio.quant_guard.unaligned_32_tensors"])

            # Quantizer weights folded accurately (< 1e-6) and forced to F32
            self.assertIn("quantizer.in_proj.weight", enc_tensors)
            self.assertNotIn("quantizer.out_proj.weight", enc_tensors)  # decoder-only
            for qname, ref_w in expected_wn.items():
                if qname in enc_tensors:
                    t = enc_tensors[qname]
                    self.assertEqual(t.tensor_type, gguf.GGMLQuantizationType.F32)
                    got = np.asarray(t.data, dtype=np.float32).reshape(ref_w.shape)
                    max_diff = float(np.max(np.abs(got - ref_w)))
                    self.assertLess(max_diff, 1e-6, f"weight_norm diff too large on {qname}: {max_diff}")

            # Prefix truncation: vq.11 present, vq.12 absent
            self.assertIn("quantizer.vq.11.codebook.weight", enc_tensors)
            self.assertNotIn("quantizer.vq.12.codebook.weight", enc_tensors)

            # Inspect decoder GGUF tensors & alignment guards
            dec_reader = gguf.GGUFReader(str(dec_path))
            dec_meta = common.read_gguf_metadata(dec_reader)
            dec_tensors = {t.name: t for t in dec_reader.tensors}

            # Decoder dim=240 final PCM patch projection forced F16 & no_quant
            self.assertIn("dec.10.out_proj.weight", dec_tensors)
            self.assertEqual(dec_tensors["dec.10.out_proj.weight"].tensor_type, gguf.GGMLQuantizationType.F16)
            self.assertIn("dec.10.out_proj.weight", dec_meta["moss_audio.quant_guard.no_quant_tensors"])
            self.assertIn("dec.10.out_proj.weight", dec_meta["moss_audio.quant_guard.pcm_patch_proj_tensors"])

            # Decoder 640 / 384 non-256-aligned input projections MUST be marked no_kquant
            no_kquant = set(dec_meta["moss_audio.quant_guard.no_kquant_tensors"])
            for mod_idx in (2, 4, 6, 8, 10):
                self.assertIn(f"dec.{mod_idx}.in_proj.weight", no_kquant)

            # Quantizer codebook & out_proj forced F32 and exact weight_norm parity
            self.assertIn("quantizer.out_proj.weight", dec_tensors)
            self.assertNotIn("quantizer.in_proj.weight", dec_tensors)  # encoder-only
            for qname, ref_w in expected_wn.items():
                if qname in dec_tensors:
                    t = dec_tensors[qname]
                    self.assertEqual(t.tensor_type, gguf.GGMLQuantizationType.F32)
                    got = np.asarray(t.data, dtype=np.float32).reshape(ref_w.shape)
                    max_diff = float(np.max(np.abs(got - ref_w)))
                    self.assertLess(max_diff, 1e-6, f"weight_norm diff too large on {qname}: {max_diff}")

            # Unified export also works end-to-end
            uni_path = Path(td) / "unified.gguf"
            codec_conv.convert_moss_audio_codec(
                model_dir, split="unified", output=uni_path, outtype="f16", num_quantizers=12
            )
            uni_ver = codec_conv.verify_moss_audio_codec_gguf(uni_path)
            self.assertTrue(uni_ver["verified"])
            self.assertEqual(uni_ver["split_role"], "unified")

    def test_legacy_weight_norm_and_v1_key_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "codec_legacy"
            expected_wn = _create_mini_audio_tokenizer_v2_checkpoint(
                model_dir, use_legacy_keys=True, num_quantizers=4
            )
            out_gguf = Path(td) / "legacy_unified.gguf"
            codec_conv.convert_moss_audio_codec(
                model_dir, split="unified", output=out_gguf, outtype="f32"
            )
            ver = codec_conv.verify_moss_audio_codec_gguf(out_gguf)
            self.assertTrue(ver["verified"])

            gguf = common.ensure_gguf_importable()
            reader = gguf.GGUFReader(str(out_gguf))
            tensors = {t.name: t for t in reader.tensors}
            for qname, ref_w in expected_wn.items():
                got = np.asarray(tensors[qname].data, dtype=np.float32).reshape(ref_w.shape)
                self.assertLess(float(np.max(np.abs(got - ref_w))), 1e-6)

    def test_nano_audio_tokenizer_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "codec_nano"
            _create_mini_audio_tokenizer_nano_checkpoint(model_dir)
            out_dir = Path(td) / "nano_out"
            res = codec_conv.convert_moss_audio_codec(
                model_dir, split="both", output_dir=out_dir, outtype="f16"
            )
            self.assertEqual(res["variant"], "nano")
            self.assertEqual(res["exported_num_quantizers"], 16)
            self.assertEqual(res["sample_rate"], 48000)
            self.assertEqual(res["num_channels"], 2)
            self.assertEqual(res["encoder_block_contexts"], [400, 400, 400, 125])
            self.assertEqual(res["decoder_block_contexts"], [125, 400, 400, 400])

            for role in ("encoder", "decoder"):
                ver = codec_conv.verify_moss_audio_codec_gguf(res["splits"][role]["output_path"])
                self.assertTrue(ver["verified"])
                self.assertEqual(ver["variant"], "nano")
                self.assertEqual(ver["num_quantizers"], 16)


class TestReferenceExporter(unittest.TestCase):
    def test_pure_numpy_bundle_roundtrip_and_wav_io(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bundle"
            wav = np.sin(np.linspace(0, 2 * np.pi * 4, 480, dtype=np.float32))
            stereo = np.stack([wav * 0.5, -wav * 0.25], axis=0)[None, :, :]
            arrays = {
                "global_hidden_states": np.ones((2, 16), dtype=np.float32),
                "local_text_logits": np.array([[1.2, -0.3], [-0.5, 0.8]], dtype=np.float32),
                "generated_audio_codes": np.arange(24, dtype=np.int64).reshape(2, 12),
                "codec_decoded_waveform": stereo,
            }
            ref_exp.save_ref_bundle(
                out_dir,
                arrays,
                {"mode": "unit_test", "codec": {"sample_rate": 48000}},
                write_wav=True,
            )
            meta, loaded = ref_exp.load_and_validate_ref_bundle(out_dir)
            self.assertEqual(meta["schema_version"], ref_exp.REF_SCHEMA_VERSION)
            np.testing.assert_array_equal(loaded["generated_audio_codes"], arrays["generated_audio_codes"])

            # Verify 16-bit stereo WAV round-trip
            wav_back, sr = ref_exp.read_wav_f32(out_dir / "ref_decoded.wav")
            self.assertEqual(sr, 48000)
            self.assertEqual(wav_back.shape, (2, 480))
            self.assertLess(float(np.max(np.abs(wav_back - stereo[0]))), 1e-4)

            # Tamper detection on SHA-256
            meta_path = out_dir / "ref_meta.json"
            bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            bad_meta["tensors"]["local_text_logits"]["sha256"] = "0" * 64
            meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                ref_exp.load_and_validate_ref_bundle(out_dir)

    @unittest.skipUnless(HAS_TORCH, "torch not installed; skipping PyTorch synthetic forward export test")
    def test_synthetic_pytorch_reference_export_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dir_a = Path(td) / "ref_a"
            dir_b = Path(td) / "ref_b"
            ref_exp.export_reference_bundle(
                dir_a, synthetic=True, num_frames=2, n_vq=12, seed=77, streaming_chunk_frames=1, write_wav=True
            )
            ref_exp.export_reference_bundle(
                dir_b, synthetic=True, num_frames=2, n_vq=12, seed=77, streaming_chunk_frames=1, write_wav=False
            )

            meta_a, arr_a = ref_exp.load_and_validate_ref_bundle(dir_a)
            meta_b, arr_b = ref_exp.load_and_validate_ref_bundle(dir_b)

            self.assertEqual(arr_a["global_hidden_states"].shape, (2, 32))
            self.assertEqual(arr_a["local_hidden_steps"].shape, (2, 12, 32))
            self.assertEqual(arr_a["local_text_logits"].shape, (2, 2))
            self.assertEqual(arr_a["local_audio_logits"].shape, (2, 12, 32))
            self.assertEqual(arr_a["generated_audio_codes"].shape, (2, 12))
            self.assertEqual(arr_a["codec_decoded_waveform"].shape, (1, 2, 2 * 3840))
            self.assertIn("codec_decoded_waveform_streaming", arr_a)
            self.assertIn("codec_reencoded_codes", arr_a)
            self.assertLess(meta_a["codec"]["streaming_vs_full_max_abs_diff"], 1e-5)

            # Bitwise determinism across runs with same seed
            for key in arr_a:
                np.testing.assert_array_equal(arr_a[key], arr_b[key])
                self.assertEqual(meta_a["tensors"][key]["sha256"], meta_b["tensors"][key]["sha256"])

    def test_cli_entrypoints_dry_run_and_verify_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            v15_dir = Path(td) / "v15"
            codec_dir = Path(td) / "codec"
            _create_mini_v15_checkpoint(v15_dir)
            _create_mini_audio_tokenizer_v2_checkpoint(codec_dir, num_quantizers=4)

            tts_out = Path(td) / "v15.gguf"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(tts_conv.main(["--model-dir", str(v15_dir), "--dry-run"]), 0)
                self.assertEqual(tts_conv.main(["--model-dir", str(v15_dir), "-o", str(tts_out)]), 0)
                self.assertEqual(
                    tts_conv.main(["--verify-only", str(tts_out), "--model-dir", str(v15_dir)]),
                    0,
                )

                codec_out = Path(td) / "codec_out"
                self.assertEqual(
                    codec_conv.main(["--model-dir", str(codec_dir), "--split", "both", "--dry-run"]),
                    0,
                )
                self.assertEqual(
                    codec_conv.main(
                        ["--model-dir", str(codec_dir), "--split", "both", "--output-dir", str(codec_out)]
                    ),
                    0,
                )
                dec_gguf = codec_out / "codec-decoder-f16.gguf"
                self.assertEqual(codec_conv.main(["--verify-only", str(dec_gguf)]), 0)


if __name__ == "__main__":
    unittest.main()
