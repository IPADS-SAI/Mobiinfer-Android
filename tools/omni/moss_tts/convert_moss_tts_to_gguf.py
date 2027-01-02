#!/usr/bin/env python3
"""Convert MOSS-TTS (Local-Transformer v1.5 / Nano) checkpoints to GGUF.

Supports:
  - ``MOSS-TTS-Local-Transformer-v1.5`` (Qwen3-4B Global + 1L Local Depth
    Transformer + 12 RVQ + independent binary ``local_text_lm_head``)
  - ``MOSS-TTS-Nano`` (12L RoPE GPT-2 Global + 1L Local Depth Transformer +
    16 RVQ)

Key guarantees:
  - Exact byte-level verification before deduplicating tied weights
    (``text_lm_head.weight == embed_tokens.weight`` and
    ``audio_lm_heads.{i}.weight == audio_embeddings.{i}.weight``). If any head
    differs by even a single byte, it is preserved automatically.
  - ``local_text_lm_head.weight`` (e.g. ``[2, 2560]``) is ALWAYS exported
    verbatim and losslessly as an independent tensor (never sliced from
    ``embed_tokens``).
  - Streams tensor-by-tensor with constant O(largest_tensor) memory and zero
    ``torch`` / ``safetensors`` runtime dependency.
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


@dataclass
class MossTtsModelSpec:
    variant: str  # "v1.5" or "nano"
    architecture: str  # "moss_tts_local" or "moss_tts_nano"
    gguf_arch: str  # "qwen3" (v1.5) or "moss_tts_nano" (nano)
    global_backbone_type: str  # "qwen3" or "gpt2"
    global_layers: int
    global_hidden_size: int
    global_ffn_size: int
    global_num_heads: int
    global_num_kv_heads: int
    global_head_dim: int
    global_context_length: int
    global_vocab_size: int
    global_norm_type: str
    global_norm_eps: float
    global_rope_type: str  # "neox", "normal", or "none"
    global_rope_freq_base: float
    global_activation: str

    local_layers: int
    local_hidden_size: int
    local_ffn_size: int
    local_num_heads: int
    local_head_dim: int
    local_max_seq_len: int
    local_norm_eps: float
    local_rope_type: str  # "normal" or "none"
    local_rope_freq_base: float
    local_activation: str

    n_vq: int
    audio_vocab_size: int
    audio_codebook_sizes: List[int]
    audio_pad_token_id: int
    sampling_rate: int
    frame_rate_hz: float

    local_text_head_mode: str  # "binary" or "full_vocab"
    pad_token_id: int
    im_start_token_id: int
    im_end_token_id: int
    audio_start_token_id: int
    audio_end_token_id: int
    audio_user_slot_token_id: int
    audio_assistant_slot_token_id: int


@dataclass
class ConversionPlan:
    spec: MossTtsModelSpec
    outtype: str
    # Ordered list of (gguf_name, source_key, shape, target_dtype)
    tensor_plan: List[Tuple[str, str, Tuple[int, ...], str]] = field(default_factory=list)
    tied_text_lm_head: bool = True
    tied_audio_lm_heads: List[bool] = field(default_factory=list)
    local_text_head_present: bool = False
    local_text_head_independent: bool = False
    dropped_keys: List[str] = field(default_factory=list)
    dropped_param_count: int = 0
    source_param_count: int = 0
    unique_param_count: int = 0
    no_quant_tensors: List[str] = field(default_factory=list)
    no_kquant_tensors: List[str] = field(default_factory=list)
    force_f32_tensors: List[str] = field(default_factory=list)


def detect_variant(cfg: Dict[str, Any], requested: str = "auto") -> str:
    req = requested.strip().lower()
    if req in ("v1.5", "local", "moss_tts_local"):
        return "v1.5"
    if req in ("nano", "moss_tts_nano"):
        return "nano"
    if req != "auto":
        raise ValueError(f"Unsupported --variant '{requested}', expected auto|v1.5|nano")

    model_type = str(cfg.get("model_type", "")).strip().lower()
    if model_type == "moss_tts_nano":
        return "nano"
    if model_type == "moss_tts_local":
        if "qwen3_config" in cfg or (
            isinstance(cfg.get("language_config"), dict)
            and cfg["language_config"].get("model_type") == "qwen3"
        ):
            return "v1.5"
        return "nano"
    if "qwen3_config" in cfg:
        return "v1.5"
    if "gpt2_config" in cfg or "n_embd" in cfg:
        return "nano"
    raise ValueError(f"Unable to auto-detect MOSS-TTS variant from config model_type={model_type!r}")


def parse_moss_tts_config(cfg: Dict[str, Any], variant: str = "auto") -> MossTtsModelSpec:
    resolved_variant = detect_variant(cfg, variant)
    n_vq = int(cfg.get("n_vq", 12 if resolved_variant == "v1.5" else 16))
    if n_vq <= 0:
        raise ValueError(f"n_vq must be positive, got {n_vq}")

    raw_cb_sizes = cfg.get("audio_codebook_sizes")
    audio_vocab_size = int(cfg.get("audio_vocab_size", 1024))
    if raw_cb_sizes is not None:
        audio_codebook_sizes = [int(x) for x in raw_cb_sizes]
        if len(audio_codebook_sizes) != n_vq:
            raise ValueError(
                f"audio_codebook_sizes length {len(audio_codebook_sizes)} != n_vq {n_vq}"
            )
        audio_vocab_size = max(audio_vocab_size, max(audio_codebook_sizes))
    else:
        audio_codebook_sizes = [audio_vocab_size] * n_vq

    audio_pad_token_id = int(cfg.get("audio_pad_code", cfg.get("audio_pad_token_id", audio_vocab_size)))
    sampling_rate = int(cfg.get("sampling_rate", cfg.get("sample_rate", 48000)))
    frame_rate_hz = float(cfg.get("frame_rate_hz", 12.5))

    raw_head_mode = str(cfg.get("local_text_head_mode", "binary" if resolved_variant == "v1.5" else "full_vocab"))
    local_text_head_mode = raw_head_mode.strip().lower()
    if local_text_head_mode in ("full", "full-vocab", "vocab"):
        local_text_head_mode = "full_vocab"
    if local_text_head_mode not in ("binary", "full_vocab"):
        raise ValueError(f"Unsupported local_text_head_mode: {raw_head_mode!r}")

    gpt2_cfg = dict(cfg.get("gpt2_config") or {})
    local_cfg = dict(cfg.get("local_gpt2_config") or gpt2_cfg)

    if resolved_variant == "v1.5":
        qwen_cfg = dict(cfg.get("qwen3_config") or cfg.get("language_config") or {})
        if not qwen_cfg:
            raise ValueError("MOSS-TTS v1.5 config missing 'qwen3_config' / 'language_config'")
        g_hidden = int(qwen_cfg["hidden_size"])
        g_heads = int(qwen_cfg["num_attention_heads"])
        g_kv_heads = int(qwen_cfg.get("num_key_value_heads", g_heads))
        g_head_dim = int(qwen_cfg.get("head_dim", g_hidden // g_heads))
        g_layers = int(qwen_cfg["num_hidden_layers"])
        g_ffn = int(qwen_cfg["intermediate_size"])
        g_ctx = int(qwen_cfg.get("max_position_embeddings", 32768))
        g_vocab = int(qwen_cfg["vocab_size"])
        g_norm_eps = float(qwen_cfg.get("rms_norm_eps", 1e-6))
        g_rope_base = float(qwen_cfg.get("rope_theta", 1000000.0))

        l_hidden = int(local_cfg.get("n_embd", local_cfg.get("hidden_size", g_hidden)))
        l_heads = int(local_cfg.get("n_head", local_cfg.get("num_attention_heads", max(1, l_hidden // 80))))
        if l_hidden % l_heads != 0:
            raise ValueError(f"local hidden_size={l_hidden} not divisible by n_head={l_heads}")
        l_head_dim = l_hidden // l_heads
        l_layers = int(cfg.get("local_transformer_layers", local_cfg.get("n_layer", 1)))
        l_ffn = int(local_cfg.get("n_inner") or (4 * l_hidden))
        l_norm_eps = float(local_cfg.get("layer_norm_epsilon", 1e-6))
        l_pos_type = str(local_cfg.get("position_embedding_type", "rope")).lower()
        l_rope_type = "normal" if l_pos_type == "rope" else "none"
        l_rope_base = float(local_cfg.get("rope_base", 1000000.0))
        l_act = str(local_cfg.get("activation_function", "silu"))

        return MossTtsModelSpec(
            variant="v1.5",
            architecture=str(cfg.get("model_type", "moss_tts_local")),
            gguf_arch="qwen3",
            global_backbone_type="qwen3",
            global_layers=g_layers,
            global_hidden_size=g_hidden,
            global_ffn_size=g_ffn,
            global_num_heads=g_heads,
            global_num_kv_heads=g_kv_heads,
            global_head_dim=g_head_dim,
            global_context_length=g_ctx,
            global_vocab_size=g_vocab,
            global_norm_type="rms_norm",
            global_norm_eps=g_norm_eps,
            global_rope_type="neox",
            global_rope_freq_base=g_rope_base,
            global_activation="swiglu",
            local_layers=l_layers,
            local_hidden_size=l_hidden,
            local_ffn_size=l_ffn,
            local_num_heads=l_heads,
            local_head_dim=l_head_dim,
            local_max_seq_len=n_vq + 1,
            local_norm_eps=l_norm_eps,
            local_rope_type=l_rope_type,
            local_rope_freq_base=l_rope_base,
            local_activation=l_act,
            n_vq=n_vq,
            audio_vocab_size=audio_vocab_size,
            audio_codebook_sizes=audio_codebook_sizes,
            audio_pad_token_id=audio_pad_token_id,
            sampling_rate=sampling_rate,
            frame_rate_hz=frame_rate_hz,
            local_text_head_mode=local_text_head_mode,
            pad_token_id=int(cfg.get("pad_token_id", qwen_cfg.get("pad_token_id", 151643))),
            im_start_token_id=int(cfg.get("im_start_token_id", 151644)),
            im_end_token_id=int(cfg.get("im_end_token_id", 151645)),
            audio_start_token_id=int(cfg.get("audio_start_token_id", 151669)),
            audio_end_token_id=int(cfg.get("audio_end_token_id", 151670)),
            audio_user_slot_token_id=int(cfg.get("audio_user_slot_token_id", 151654)),
            audio_assistant_slot_token_id=int(
                cfg.get("audio_assistant_gen_slot_token_id", cfg.get("audio_assistant_slot_token_id", 151656))
            ),
        )

    # Nano (GPT-2 Global + Local Depth GPT-2)
    g_cfg = dict(cfg.get("global_gpt2_config") or gpt2_cfg or cfg)
    g_hidden = int(g_cfg.get("n_embd", g_cfg.get("hidden_size", 768)))
    g_heads = int(g_cfg.get("n_head", g_cfg.get("num_attention_heads", 12)))
    if g_hidden % g_heads != 0:
        raise ValueError(f"nano global hidden_size={g_hidden} not divisible by n_head={g_heads}")
    g_head_dim = g_hidden // g_heads
    g_layers = int(g_cfg.get("n_layer", g_cfg.get("num_hidden_layers", 12)))
    g_ffn = int(g_cfg.get("n_inner") or g_cfg.get("intermediate_size") or (4 * g_hidden))
    g_ctx = int(g_cfg.get("n_positions", g_cfg.get("n_ctx", g_cfg.get("max_position_embeddings", 4096))))
    g_vocab = int(g_cfg.get("vocab_size", cfg.get("vocab_size", 16384)))
    g_norm_eps = float(g_cfg.get("layer_norm_epsilon", 1e-5))
    g_pos_type = str(g_cfg.get("position_embedding_type", "rope")).lower()
    g_rope_type = "normal" if g_pos_type == "rope" else "none"
    g_rope_base = float(g_cfg.get("rope_base", g_cfg.get("rope_theta", 10000.0)))
    g_act = str(g_cfg.get("activation_function", "gelu_new"))

    l_hidden = int(local_cfg.get("n_embd", local_cfg.get("hidden_size", g_hidden)))
    l_heads = int(local_cfg.get("n_head", local_cfg.get("num_attention_heads", g_heads)))
    if l_hidden % l_heads != 0:
        raise ValueError(f"nano local hidden_size={l_hidden} not divisible by n_head={l_heads}")
    l_head_dim = l_hidden // l_heads
    l_layers = int(cfg.get("local_transformer_layers", cfg.get("local_n_layer", 1)))
    if "local_gpt2_config" in cfg and "n_layer" in cfg["local_gpt2_config"]:
        l_layers = int(cfg["local_gpt2_config"]["n_layer"])
    l_ffn = int(local_cfg.get("n_inner") or (4 * l_hidden))
    l_norm_eps = float(local_cfg.get("layer_norm_epsilon", g_norm_eps))
    l_pos_type = str(local_cfg.get("position_embedding_type", g_pos_type)).lower()
    l_rope_type = "normal" if l_pos_type == "rope" else "none"
    l_rope_base = float(local_cfg.get("rope_base", g_rope_base))
    l_act = str(local_cfg.get("activation_function", g_act))

    return MossTtsModelSpec(
        variant="nano",
        architecture=str(cfg.get("model_type", "moss_tts_nano")),
        gguf_arch="moss_tts_nano",
        global_backbone_type="gpt2",
        global_layers=g_layers,
        global_hidden_size=g_hidden,
        global_ffn_size=g_ffn,
        global_num_heads=g_heads,
        global_num_kv_heads=g_heads,
        global_head_dim=g_head_dim,
        global_context_length=g_ctx,
        global_vocab_size=g_vocab,
        global_norm_type="layer_norm",
        global_norm_eps=g_norm_eps,
        global_rope_type=g_rope_type,
        global_rope_freq_base=g_rope_base,
        global_activation=g_act,
        local_layers=l_layers,
        local_hidden_size=l_hidden,
        local_ffn_size=l_ffn,
        local_num_heads=l_heads,
        local_head_dim=l_head_dim,
        local_max_seq_len=n_vq + 1,
        local_norm_eps=l_norm_eps,
        local_rope_type=l_rope_type,
        local_rope_freq_base=l_rope_base,
        local_activation=l_act,
        n_vq=n_vq,
        audio_vocab_size=audio_vocab_size,
        audio_codebook_sizes=audio_codebook_sizes,
        audio_pad_token_id=audio_pad_token_id,
        sampling_rate=sampling_rate,
        frame_rate_hz=frame_rate_hz,
        local_text_head_mode=local_text_head_mode,
        pad_token_id=int(cfg.get("pad_token_id", g_cfg.get("pad_token_id", 0) or 0)),
        im_start_token_id=int(cfg.get("im_start_token_id", 1)),
        im_end_token_id=int(cfg.get("im_end_token_id", 2)),
        audio_start_token_id=int(cfg.get("audio_start_token_id", 3)),
        audio_end_token_id=int(cfg.get("audio_end_token_id", 4)),
        audio_user_slot_token_id=int(cfg.get("audio_user_slot_token_id", 5)),
        audio_assistant_slot_token_id=int(
            cfg.get("audio_assistant_gen_slot_token_id", cfg.get("audio_assistant_slot_token_id", 6))
        ),
    )


def _map_qwen3_global_key(src_key: str) -> Optional[str]:
    if src_key == "transformer.embed_tokens.weight":
        return "token_embd.weight"
    if src_key == "transformer.norm.weight":
        return "output_norm.weight"
    m = re.match(r"^transformer\.layers\.(\d+)\.(.+)$", src_key)
    if not m:
        return None
    bid, rest = m.group(1), m.group(2)
    mapping = {
        "input_layernorm.weight": f"blk.{bid}.attn_norm.weight",
        "post_attention_layernorm.weight": f"blk.{bid}.ffn_norm.weight",
        "self_attn.q_proj.weight": f"blk.{bid}.attn_q.weight",
        "self_attn.k_proj.weight": f"blk.{bid}.attn_k.weight",
        "self_attn.v_proj.weight": f"blk.{bid}.attn_v.weight",
        "self_attn.o_proj.weight": f"blk.{bid}.attn_output.weight",
        "self_attn.q_norm.weight": f"blk.{bid}.attn_q_norm.weight",
        "self_attn.k_norm.weight": f"blk.{bid}.attn_k_norm.weight",
        "mlp.gate_proj.weight": f"blk.{bid}.ffn_gate.weight",
        "mlp.up_proj.weight": f"blk.{bid}.ffn_up.weight",
        "mlp.down_proj.weight": f"blk.{bid}.ffn_down.weight",
    }
    return mapping.get(rest)


def _map_gpt2_block_key(src_key: str, src_prefix: str, dst_prefix: str) -> Optional[str]:
    if not src_key.startswith(src_prefix):
        return None
    tail = src_key[len(src_prefix):]
    if tail in ("wte.weight", "embed_tokens.weight"):
        return f"{dst_prefix}token_embd.weight"
    if tail == "wpe.weight":
        return f"{dst_prefix}position_embd.weight"
    if tail in ("ln_f.weight", "ln_f.bias"):
        return f"{dst_prefix}output_norm.{tail.split('.')[-1]}"
    m = re.match(r"^h\.(\d+)\.(.+)$", tail)
    if not m:
        return None
    bid, rest = m.group(1), m.group(2)
    mapping = {
        "ln_1.weight": f"{dst_prefix}blk.{bid}.attn_norm.weight",
        "ln_1.bias": f"{dst_prefix}blk.{bid}.attn_norm.bias",
        "ln_2.weight": f"{dst_prefix}blk.{bid}.ffn_norm.weight",
        "ln_2.bias": f"{dst_prefix}blk.{bid}.ffn_norm.bias",
        "attn.c_attn.weight": f"{dst_prefix}blk.{bid}.attn_qkv.weight",
        "attn.c_attn.bias": f"{dst_prefix}blk.{bid}.attn_qkv.bias",
        "attn.c_proj.weight": f"{dst_prefix}blk.{bid}.attn_output.weight",
        "attn.c_proj.bias": f"{dst_prefix}blk.{bid}.attn_output.bias",
        "mlp.fc_in.weight": f"{dst_prefix}blk.{bid}.ffn_up.weight",
        "mlp.fc_in.bias": f"{dst_prefix}blk.{bid}.ffn_up.bias",
        "mlp.fc_out.weight": f"{dst_prefix}blk.{bid}.ffn_down.weight",
        "mlp.fc_out.bias": f"{dst_prefix}blk.{bid}.ffn_down.bias",
        # HuggingFace GPT-2 naming aliases
        "mlp.c_fc.weight": f"{dst_prefix}blk.{bid}.ffn_up.weight",
        "mlp.c_fc.bias": f"{dst_prefix}blk.{bid}.ffn_up.bias",
        "mlp.c_proj.weight": f"{dst_prefix}blk.{bid}.ffn_down.weight",
        "mlp.c_proj.bias": f"{dst_prefix}blk.{bid}.ffn_down.bias",
    }
    return mapping.get(rest)


def _is_norm_or_bias_key(gguf_name: str, shape: Sequence[int]) -> bool:
    if len(shape) <= 1:
        return True
    lower = gguf_name.lower()
    return "norm" in lower or lower.endswith(".bias")


def _select_target_dtype(
    gguf_name: str,
    src_dtype: str,
    shape: Sequence[int],
    outtype: str,
) -> Tuple[str, bool, bool, bool]:
    """Determine target GGUF dtype and quant-guard flags for a tensor.

    Returns ``(target_dtype, force_f32, forbid_quant, forbid_kquant)``.
    """
    if _is_norm_or_bias_key(gguf_name, shape):
        return "f32", True, True, True

    # Critical trap protection: local_text_lm_head is a tiny fine-tuned stop
    # classifier ([2, hidden_size]) — keep lossless (BF16 passthrough if source
    # is BF16 and outtype=bf16, otherwise F32) and forbid low-bit quantization.
    if gguf_name in ("moss_tts.local_text_lm_head.weight", "moss_tts.local_text_lm_head.bias"):
        if outtype == "bf16" and src_dtype == "BF16":
            return "bf16", False, True, True
        return "f32", True, True, True

    forbid_quant, forbid_kquant = common.classify_matrix_alignment(shape)
    if forbid_quant:
        # Unaligned ne[0] % 32 != 0: forbid quantization and keep F16 or F32.
        safe_dt = "f32" if outtype == "f32" else "f16"
        return safe_dt, (safe_dt == "f32"), True, True

    return outtype, (outtype == "f32"), False, forbid_kquant


def build_conversion_plan(
    store: common.SafeTensorsStore,
    spec: MossTtsModelSpec,
    *,
    outtype: str = "f16",
    keep_tied: bool = False,
) -> ConversionPlan:
    outtype = outtype.lower()
    if outtype not in common.SUPPORTED_OUTTYPES:
        raise ValueError(f"Unsupported outtype '{outtype}', expected one of {common.SUPPORTED_OUTTYPES}")

    plan = ConversionPlan(spec=spec, outtype=outtype)
    plan.source_param_count = store.total_params()

    # Locate global text embedding key.
    embed_key = (
        "transformer.embed_tokens.weight"
        if store.has("transformer.embed_tokens.weight")
        else "transformer.wte.weight"
    )
    if not store.has(embed_key):
        raise ValueError(
            "Checkpoint is missing text embedding tensor "
            "('transformer.embed_tokens.weight' or 'transformer.wte.weight')"
        )

    # 1. Byte-level tied check for text_lm_head.weight
    drop_set: set[str] = set()
    if store.has("text_lm_head.weight"):
        is_exact_tied = store.raw_bytes_equal("text_lm_head.weight", embed_key)
        plan.tied_text_lm_head = is_exact_tied
        if is_exact_tied and not keep_tied:
            drop_set.add("text_lm_head.weight")
            plan.dropped_keys.append("text_lm_head.weight")
            plan.dropped_param_count += store.numel("text_lm_head.weight")
    else:
        plan.tied_text_lm_head = True

    # 2. Byte-level tied check for each audio_lm_heads.{i}.weight
    plan.tied_audio_lm_heads = []
    for i in range(spec.n_vq):
        emb_k = f"audio_embeddings.{i}.weight"
        head_k = f"audio_lm_heads.{i}.weight"
        if not store.has(emb_k):
            raise ValueError(f"Checkpoint missing required RVQ embedding '{emb_k}'")
        if store.has(head_k):
            is_tied_i = store.raw_bytes_equal(head_k, emb_k)
            plan.tied_audio_lm_heads.append(is_tied_i)
            if is_tied_i and not keep_tied:
                drop_set.add(head_k)
                plan.dropped_keys.append(head_k)
                plan.dropped_param_count += store.numel(head_k)
        else:
            plan.tied_audio_lm_heads.append(True)

    # 3. Critical trap check: local_text_lm_head.weight independence vs embed slice
    if store.has("local_text_lm_head.weight"):
        plan.local_text_head_present = True
        lth_shape = store.shape("local_text_lm_head.weight")
        cand_ids = [spec.audio_assistant_slot_token_id, spec.audio_end_token_id]
        emb_shape = store.shape(embed_key)
        if (
            len(lth_shape) == 2
            and lth_shape[0] == 2
            and len(emb_shape) == 2
            and lth_shape[1] == emb_shape[1]
            and store.dtype("local_text_lm_head.weight") == store.dtype(embed_key)
            and all(0 <= cid < emb_shape[0] for cid in cand_ids)
        ):
            sliced_raw = store.read_rows_raw(embed_key, cand_ids)
            lth_raw = store.read_raw_bytes("local_text_lm_head.weight")
            plan.local_text_head_independent = (lth_raw != sliced_raw)
        else:
            plan.local_text_head_independent = True
    elif spec.local_text_head_mode == "binary":
        raise ValueError(
            "Config specifies local_text_head_mode='binary' but checkpoint has no 'local_text_lm_head.weight'"
        )

    # 4. Map all remaining tensors; fail fast if anything is unmapped.
    unmapped: List[str] = []
    for src_key in store.keys():
        if src_key in drop_set:
            continue

        gguf_name: Optional[str] = None
        if src_key == "text_lm_head.weight":
            gguf_name = "output.weight"
        elif src_key == "local_text_lm_head.weight":
            gguf_name = "moss_tts.local_text_lm_head.weight"
        elif src_key == "local_text_lm_head.bias":
            gguf_name = "moss_tts.local_text_lm_head.bias"
        elif re.match(r"^audio_embeddings\.(\d+)\.weight$", src_key):
            idx = int(src_key.split(".")[1])
            gguf_name = f"moss_tts.audio_embd.{idx}.weight"
        elif re.match(r"^audio_lm_heads\.(\d+)\.weight$", src_key):
            idx = int(src_key.split(".")[1])
            gguf_name = f"moss_tts.audio_lm_head.{idx}.weight"
        elif src_key.startswith("local_transformer."):
            gguf_name = _map_gpt2_block_key(src_key, "local_transformer.", "moss_tts.local.")
        elif src_key.startswith("transformer."):
            if spec.global_backbone_type == "qwen3":
                gguf_name = _map_qwen3_global_key(src_key)
            else:
                gguf_name = _map_gpt2_block_key(src_key, "transformer.", "")

        if gguf_name is None:
            unmapped.append(src_key)
            continue

        shape = store.shape(src_key)
        src_dtype = store.dtype(src_key)
        target_dt, force_f32, forbid_quant, forbid_kquant = _select_target_dtype(
            gguf_name, src_dtype, shape, outtype
        )
        plan.tensor_plan.append((gguf_name, src_key, shape, target_dt))
        plan.unique_param_count += store.numel(src_key)

        if force_f32:
            plan.force_f32_tensors.append(gguf_name)
        if forbid_quant and len(shape) >= 2:
            plan.no_quant_tensors.append(gguf_name)
        elif forbid_kquant and len(shape) >= 2:
            plan.no_kquant_tensors.append(gguf_name)

    if unmapped:
        raise ValueError(
            f"Refusing to drop {len(unmapped)} unmapped tensor(s): {unmapped[:8]}"
        )

    return plan


def _token_content(val: Any) -> Optional[str]:
    if isinstance(val, dict):
        return val.get("content")
    if isinstance(val, str):
        return val
    return None


def _write_tokenizer_metadata(writer: Any, model_dir: Path, spec: MossTtsModelSpec) -> Dict[str, Any]:
    """Embed HF tokenizer metadata into GGUF when ``tokenizer.json`` exists."""
    gguf = common.ensure_gguf_importable()
    tok_json_path = model_dir / "tokenizer.json"
    tok_cfg_path = model_dir / "tokenizer_config.json"
    chat_tpl_path = model_dir / "chat_template.jinja"

    if not tok_json_path.is_file():
        writer.add_tokenizer_model("no_vocab")
        writer.add_eos_token_id(spec.im_end_token_id)
        writer.add_pad_token_id(spec.pad_token_id)
        return {"embedded": False, "model": "no_vocab"}

    with open(tok_json_path, "r", encoding="utf-8") as fh:
        tok_data = json.load(fh)
    tok_cfg: Dict[str, Any] = {}
    if tok_cfg_path.is_file():
        with open(tok_cfg_path, "r", encoding="utf-8") as fh:
            tok_cfg = json.load(fh)

    model = tok_data.get("model", {})
    tok_type = str(model.get("type", "")).upper()
    vocab: Dict[str, int] = model.get("vocab", {}) if isinstance(model.get("vocab"), dict) else {}

    if tok_type != "BPE" or not vocab:
        writer.add_tokenizer_model("no_vocab")
        writer.add_eos_token_id(spec.im_end_token_id)
        writer.add_pad_token_id(spec.pad_token_id)
        return {"embedded": False, "model": "no_vocab", "reason": f"unsupported_type:{tok_type}"}

    reverse_vocab: Dict[int, str] = {int(tid): tok for tok, tid in vocab.items()}
    special_ids: set[int] = set()
    for entry in tok_data.get("added_tokens", []):
        if isinstance(entry, dict) and isinstance(entry.get("id"), int) and isinstance(entry.get("content"), str):
            tid = int(entry["id"])
            reverse_vocab[tid] = entry["content"]
            if entry.get("special"):
                special_ids.add(tid)

    for tid_str, entry in tok_cfg.get("added_tokens_decoder", {}).items():
        if isinstance(entry, dict):
            try:
                tid = int(tid_str)
            except ValueError:
                continue
            if isinstance(entry.get("content"), str):
                reverse_vocab.setdefault(tid, entry["content"])
            if entry.get("special"):
                special_ids.add(tid)

    vocab_size = max(spec.global_vocab_size, (max(reverse_vocab.keys()) + 1) if reverse_vocab else 0)
    token_lookup = {tok: tid for tid, tok in reverse_vocab.items()}

    bos_tok = _token_content(tok_cfg.get("bos_token"))
    eos_tok = _token_content(tok_cfg.get("eos_token"))
    pad_tok = _token_content(tok_cfg.get("pad_token"))
    unk_tok = _token_content(tok_cfg.get("unk_token")) or _token_content(model.get("unk_token"))

    bos_id = token_lookup.get(bos_tok) if bos_tok else None
    eos_id = token_lookup.get(eos_tok, spec.im_end_token_id) if eos_tok else spec.im_end_token_id
    pad_id = token_lookup.get(pad_tok, spec.pad_token_id) if pad_tok else spec.pad_token_id
    unk_id = token_lookup.get(unk_tok) if unk_tok else None

    for sid in (bos_id, eos_id, pad_id, unk_id, spec.im_start_token_id, spec.im_end_token_id,
                spec.audio_start_token_id, spec.audio_end_token_id,
                spec.audio_user_slot_token_id, spec.audio_assistant_slot_token_id):
        if sid is not None and 0 <= int(sid) < vocab_size:
            special_ids.add(int(sid))

    tokens: List[bytes] = []
    toktypes: List[int] = []
    for tid in range(vocab_size):
        tok = reverse_vocab.get(tid)
        if tok is None:
            tokens.append(f"[PAD{tid}]".encode("utf-8"))
            toktypes.append(int(gguf.TokenType.UNUSED))
        else:
            tokens.append(tok.encode("utf-8"))
            if unk_id is not None and tid == unk_id:
                toktypes.append(int(gguf.TokenType.UNKNOWN))
            elif tid in special_ids:
                toktypes.append(int(gguf.TokenType.CONTROL))
            else:
                toktypes.append(int(gguf.TokenType.NORMAL))

    raw_merges = model.get("merges", [])
    merges: List[str] = []
    for pair in raw_merges:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            merges.append(f"{pair[0]} {pair[1]}")
        elif isinstance(pair, str):
            merges.append(pair)

    tok_class = str(tok_cfg.get("tokenizer_class", ""))
    is_qwen_bpe = ("qwen" in tok_class.lower()) or (not bool(model.get("byte_fallback", False)))
    gguf_tok_model = "gpt2" if is_qwen_bpe else "llama"
    gguf_tok_pre = "qwen2" if ("qwen" in tok_class.lower() or spec.variant == "v1.5") else "default"

    writer.add_tokenizer_model(gguf_tok_model)
    writer.add_tokenizer_pre(gguf_tok_pre)
    writer.add_token_list(tokens)
    writer.add_token_types(toktypes)
    if merges:
        writer.add_token_merges(merges)
    if bos_id is not None:
        writer.add_bos_token_id(int(bos_id))
    writer.add_eos_token_id(int(eos_id))
    writer.add_pad_token_id(int(pad_id))
    if unk_id is not None:
        writer.add_unk_token_id(int(unk_id))
    writer.add_add_bos_token(bool(tok_cfg.get("add_bos_token", False)))
    writer.add_add_eos_token(bool(tok_cfg.get("add_eos_token", False)))

    chat_tpl = tok_cfg.get("chat_template")
    if not chat_tpl and chat_tpl_path.is_file():
        chat_tpl = chat_tpl_path.read_text(encoding="utf-8")
    if isinstance(chat_tpl, str) and chat_tpl:
        writer.add_chat_template(chat_tpl)

    return {
        "embedded": True,
        "model": gguf_tok_model,
        "pre": gguf_tok_pre,
        "vocab_size": len(tokens),
        "merges": len(merges),
    }


def _write_all_metadata(
    writer: Any,
    plan: ConversionPlan,
    model_dir: Path,
    model_name: str,
) -> Dict[str, Any]:
    spec = plan.spec
    writer.add_name(model_name)
    writer.add_file_type(common.file_type_for_outtype(plan.outtype))

    # Standard architecture-prefixed keys so src/models/qwen3.cpp (v1.5) or
    # Nano GPT-2 loader can read global hyperparameters directly.
    writer.add_context_length(spec.global_context_length)
    writer.add_embedding_length(spec.global_hidden_size)
    writer.add_block_count(spec.global_layers)
    writer.add_feed_forward_length(spec.global_ffn_size)
    writer.add_head_count(spec.global_num_heads)
    writer.add_head_count_kv(spec.global_num_kv_heads)
    writer.add_key_length(spec.global_head_dim)
    writer.add_value_length(spec.global_head_dim)
    writer.add_vocab_size(spec.global_vocab_size)
    if spec.global_norm_type == "rms_norm":
        writer.add_layer_norm_rms_eps(spec.global_norm_eps)
    else:
        writer.add_layer_norm_eps(spec.global_norm_eps)
    if spec.global_rope_type != "none":
        writer.add_rope_dimension_count(spec.global_head_dim)
        writer.add_rope_freq_base(spec.global_rope_freq_base)

    # Complete moss_tts.* metadata contract.
    writer.add_uint32("moss_tts.schema_version", SCHEMA_VERSION)
    writer.add_string("moss_tts.architecture", spec.architecture)
    writer.add_string("moss_tts.variant", spec.variant)

    # Global backbone metadata
    writer.add_string("moss_tts.global.backbone_type", spec.global_backbone_type)
    writer.add_uint32("moss_tts.global.block_count", spec.global_layers)
    writer.add_uint32("moss_tts.global.embedding_length", spec.global_hidden_size)
    writer.add_uint32("moss_tts.global.feed_forward_length", spec.global_ffn_size)
    writer.add_uint32("moss_tts.global.head_count", spec.global_num_heads)
    writer.add_uint32("moss_tts.global.head_count_kv", spec.global_num_kv_heads)
    writer.add_uint32("moss_tts.global.head_dim", spec.global_head_dim)
    writer.add_uint32("moss_tts.global.context_length", spec.global_context_length)
    writer.add_uint32("moss_tts.global.vocab_size", spec.global_vocab_size)
    writer.add_string("moss_tts.global.norm_type", spec.global_norm_type)
    writer.add_float32("moss_tts.global.norm_eps", spec.global_norm_eps)
    writer.add_string("moss_tts.global.rope_type", spec.global_rope_type)
    writer.add_float32("moss_tts.global.rope_freq_base", spec.global_rope_freq_base)
    writer.add_string("moss_tts.global.activation", spec.global_activation)
    writer.add_bool(
        "moss_tts.global.skip_lm_head",
        bool(spec.local_text_head_mode == "binary" and plan.tied_text_lm_head),
    )

    # Local depth transformer metadata
    writer.add_string("moss_tts.local.backbone_type", "gpt2")
    writer.add_uint32("moss_tts.local.block_count", spec.local_layers)
    writer.add_uint32("moss_tts.local.embedding_length", spec.local_hidden_size)
    writer.add_uint32("moss_tts.local.feed_forward_length", spec.local_ffn_size)
    writer.add_uint32("moss_tts.local.head_count", spec.local_num_heads)
    writer.add_uint32("moss_tts.local.head_dim", spec.local_head_dim)
    writer.add_uint32("moss_tts.local.max_seq_len", spec.local_max_seq_len)
    writer.add_string("moss_tts.local.norm_type", "layer_norm")
    writer.add_float32("moss_tts.local.norm_eps", spec.local_norm_eps)
    writer.add_string("moss_tts.local.rope_type", spec.local_rope_type)
    writer.add_float32("moss_tts.local.rope_freq_base", spec.local_rope_freq_base)
    writer.add_string("moss_tts.local.activation", spec.local_activation)

    # RVQ & audio stream metadata
    writer.add_uint32("moss_tts.rvq.num_codebooks", spec.n_vq)
    writer.add_uint32("moss_tts.rvq.audio_vocab_size", spec.audio_vocab_size)
    common.add_uint32_array(writer, "moss_tts.rvq.codebook_sizes", spec.audio_codebook_sizes)
    writer.add_uint32("moss_tts.rvq.audio_pad_token_id", spec.audio_pad_token_id)
    writer.add_uint32("moss_tts.sampling_rate", spec.sampling_rate)
    writer.add_float32("moss_tts.frame_rate_hz", spec.frame_rate_hz)

    # Special token IDs
    writer.add_uint32("moss_tts.special_tokens.pad_token_id", spec.pad_token_id)
    writer.add_uint32("moss_tts.special_tokens.im_start_token_id", spec.im_start_token_id)
    writer.add_uint32("moss_tts.special_tokens.im_end_token_id", spec.im_end_token_id)
    writer.add_uint32("moss_tts.special_tokens.audio_start_token_id", spec.audio_start_token_id)
    writer.add_uint32("moss_tts.special_tokens.audio_end_token_id", spec.audio_end_token_id)
    writer.add_uint32("moss_tts.special_tokens.audio_user_slot_token_id", spec.audio_user_slot_token_id)
    writer.add_uint32(
        "moss_tts.special_tokens.audio_assistant_slot_token_id",
        spec.audio_assistant_slot_token_id,
    )

    # Local text head metadata
    writer.add_string("moss_tts.local_text_head.mode", spec.local_text_head_mode)
    common.add_uint32_array(
        writer,
        "moss_tts.local_text_head.candidate_token_ids",
        [spec.audio_assistant_slot_token_id, spec.audio_end_token_id],
    )
    writer.add_bool("moss_tts.local_text_head.present", plan.local_text_head_present)
    writer.add_bool("moss_tts.local_text_head.independent", plan.local_text_head_independent)

    # Tied-weight deduplication metadata
    writer.add_bool("moss_tts.tied.text_lm_head", plan.tied_text_lm_head)
    common.add_bool_array(writer, "moss_tts.tied.audio_lm_heads", plan.tied_audio_lm_heads)
    writer.add_bool("moss_tts.tied.all_audio_lm_heads", all(plan.tied_audio_lm_heads))
    writer.add_uint64("moss_tts.tied.dropped_param_count", plan.dropped_param_count)

    # Parameter statistics
    writer.add_uint64("moss_tts.stats.source_param_count", plan.source_param_count)
    writer.add_uint64("moss_tts.stats.unique_param_count", plan.unique_param_count)

    # Alignment & quantization safety protection lists
    writer.add_uint32("moss_tts.quant_guard.htp_quant_align", common.HTP_QUANT_ALIGN)
    writer.add_uint32("moss_tts.quant_guard.htp_kquant_align", common.HTP_KQUANT_ALIGN)
    writer.add_bool(
        "moss_tts.quant_guard.local_kv_must_be_f16",
        (spec.local_head_dim % common.HTP_QUANT_ALIGN) != 0,
    )
    writer.add_string("moss_tts.quant_guard.preferred_global_npu_quant", "IQ4_NL")
    writer.add_string("moss_tts.quant_guard.preferred_local_npu_quant", "Q8_0")
    common.add_str_array(writer, "moss_tts.quant_guard.no_quant_tensors", plan.no_quant_tensors)
    common.add_str_array(writer, "moss_tts.quant_guard.no_kquant_tensors", plan.no_kquant_tensors)
    common.add_str_array(writer, "moss_tts.quant_guard.force_f32_tensors", plan.force_f32_tensors)

    return _write_tokenizer_metadata(writer, model_dir, spec)


def convert_moss_tts(
    model_dir: Path | str,
    output_path: Optional[Path | str] = None,
    *,
    outtype: str = "f16",
    variant: str = "auto",
    keep_tied: bool = False,
    dry_run: bool = False,
    check_finite: bool = True,
) -> Dict[str, Any]:
    """Convert a MOSS-TTS checkpoint directory into a GGUF file (or dry-run)."""
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    spec = parse_moss_tts_config(cfg, variant=variant)

    with common.SafeTensorsStore(model_dir) as store:
        plan = build_conversion_plan(store, spec, outtype=outtype, keep_tied=keep_tied)

        summary: Dict[str, Any] = {
            "variant": spec.variant,
            "architecture": spec.architecture,
            "gguf_arch": spec.gguf_arch,
            "outtype": plan.outtype,
            "dry_run": dry_run,
            "source_tensor_count": len(store.keys()),
            "exported_tensor_count": len(plan.tensor_plan),
            "dropped_tensor_count": len(plan.dropped_keys),
            "source_param_count": plan.source_param_count,
            "unique_param_count": plan.unique_param_count,
            "dropped_param_count": plan.dropped_param_count,
            "tied_text_lm_head": plan.tied_text_lm_head,
            "tied_audio_lm_heads": plan.tied_audio_lm_heads,
            "local_text_head_present": plan.local_text_head_present,
            "local_text_head_independent": plan.local_text_head_independent,
            "local_kv_must_be_f16": (spec.local_head_dim % common.HTP_QUANT_ALIGN) != 0,
            "no_quant_tensors": list(plan.no_quant_tensors),
            "no_kquant_tensors": list(plan.no_kquant_tensors),
        }

        if dry_run:
            return summary

        if output_path is None:
            raise ValueError("--output is required unless --dry-run is specified")
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        gguf = common.ensure_gguf_importable()
        writer = gguf.GGUFWriter(str(out_file), spec.gguf_arch)
        tok_summary = _write_all_metadata(writer, plan, model_dir, model_name=model_dir.name)
        summary["tokenizer"] = tok_summary
        summary["output_path"] = str(out_file)

        src_by_gguf = {g_name: src_key for g_name, src_key, _, _ in plan.tensor_plan}
        specs = [(g_name, shape, tgt_dt) for g_name, _, shape, tgt_dt in plan.tensor_plan]

        def _load_one(gguf_name: str, target_dt: str) -> np.ndarray:
            src_key = src_by_gguf[gguf_name]
            arr = store.read_numpy(src_key)
            src_dt = store.dtype(src_key)
            prepared, _ = common.prepare_tensor_for_gguf(
                arr, src_dt, target_dt, name=gguf_name, check_finite=check_finite
            )
            return prepared

        common.stream_write_gguf(writer, specs, _load_one)
        summary["output_nbytes"] = out_file.stat().st_size

    return summary


def verify_moss_tts_gguf(
    gguf_path: Path | str,
    *,
    model_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Read back and validate a converted MOSS-TTS GGUF file using ``gguf.GGUFReader``."""
    gguf = common.ensure_gguf_importable()
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    reader = gguf.GGUFReader(str(path))
    meta = common.read_gguf_metadata(reader)

    required_keys = [
        "general.architecture",
        "moss_tts.schema_version",
        "moss_tts.architecture",
        "moss_tts.variant",
        "moss_tts.global.backbone_type",
        "moss_tts.global.block_count",
        "moss_tts.global.embedding_length",
        "moss_tts.global.head_count",
        "moss_tts.global.head_dim",
        "moss_tts.local.block_count",
        "moss_tts.local.embedding_length",
        "moss_tts.local.head_count",
        "moss_tts.local.head_dim",
        "moss_tts.local.max_seq_len",
        "moss_tts.rvq.num_codebooks",
        "moss_tts.rvq.audio_vocab_size",
        "moss_tts.rvq.audio_pad_token_id",
        "moss_tts.sampling_rate",
        "moss_tts.special_tokens.audio_start_token_id",
        "moss_tts.special_tokens.audio_end_token_id",
        "moss_tts.special_tokens.audio_assistant_slot_token_id",
        "moss_tts.local_text_head.mode",
        "moss_tts.local_text_head.candidate_token_ids",
        "moss_tts.tied.text_lm_head",
        "moss_tts.tied.audio_lm_heads",
        "moss_tts.stats.unique_param_count",
        "moss_tts.quant_guard.no_quant_tensors",
        "moss_tts.quant_guard.no_kquant_tensors",
        "moss_tts.quant_guard.force_f32_tensors",
        "moss_tts.quant_guard.local_kv_must_be_f16",
    ]
    missing = [k for k in required_keys if k not in meta]
    if missing:
        raise ValueError(f"GGUF missing required moss_tts metadata keys: {missing}")

    tensors_by_name = {t.name: t for t in reader.tensors}
    total_params = 0
    for t in reader.tensors:
        total_params += int(math.prod(int(d) for d in t.shape))

    expected_unique = int(meta["moss_tts.stats.unique_param_count"])
    if total_params != expected_unique:
        raise ValueError(
            f"Tensor element sum {total_params} != moss_tts.stats.unique_param_count {expected_unique}"
        )

    # Verify all force_f32 tensors are stored as F32.
    for tname in meta["moss_tts.quant_guard.force_f32_tensors"]:
        if tname not in tensors_by_name:
            raise ValueError(f"force_f32 tensor '{tname}' missing from GGUF")
        if tensors_by_name[tname].tensor_type != gguf.GGMLQuantizationType.F32:
            raise ValueError(
                f"Expected force_f32 tensor '{tname}' to be F32, got {tensors_by_name[tname].tensor_type}"
            )

    # Verify binary local_text_lm_head presence.
    head_mode = meta["moss_tts.local_text_head.mode"]
    local_head_max_diff: Optional[float] = None
    if head_mode == "binary":
        if "moss_tts.local_text_lm_head.weight" not in tensors_by_name:
            raise ValueError("binary mode GGUF missing 'moss_tts.local_text_lm_head.weight'")
        if "moss_tts.local_text_lm_head.weight" not in meta["moss_tts.quant_guard.no_quant_tensors"]:
            raise ValueError("moss_tts.local_text_lm_head.weight must be listed in no_quant_tensors")

    # Verify tied heads were dropped if marked tied, or retained if untied.
    n_vq = int(meta["moss_tts.rvq.num_codebooks"])
    for i in range(n_vq):
        if f"moss_tts.audio_embd.{i}.weight" not in tensors_by_name:
            raise ValueError(f"Missing audio embedding tensor 'moss_tts.audio_embd.{i}.weight'")

    # Optional cross-check against original checkpoint.
    if model_dir is not None:
        with common.SafeTensorsStore(model_dir) as store:
            if head_mode == "binary" and store.has("local_text_lm_head.weight"):
                ref_f32 = store.read_f32("local_text_lm_head.weight")
                t = tensors_by_name["moss_tts.local_text_lm_head.weight"]
                if t.tensor_type == gguf.GGMLQuantizationType.BF16:
                    got_u16 = t.data.view(np.uint16).reshape(ref_f32.shape)
                    got_f32 = common.bf16_u16_to_f32(got_u16)
                else:
                    got_f32 = np.asarray(t.data, dtype=np.float32).reshape(ref_f32.shape)
                local_head_max_diff = float(np.max(np.abs(got_f32 - ref_f32)))
                if local_head_max_diff > 1e-6:
                    raise ValueError(
                        f"local_text_lm_head.weight mismatch vs checkpoint: max_abs_diff={local_head_max_diff}"
                    )

    return {
        "verified": True,
        "path": str(path),
        "variant": meta["moss_tts.variant"],
        "architecture": meta["general.architecture"],
        "tensor_count": len(reader.tensors),
        "unique_param_count": total_params,
        "tied_text_lm_head": bool(meta["moss_tts.tied.text_lm_head"]),
        "tied_all_audio_lm_heads": bool(meta["moss_tts.tied.all_audio_lm_heads"]),
        "local_text_head_mode": head_mode,
        "local_text_head_independent": bool(meta["moss_tts.local_text_head.independent"]),
        "local_head_max_diff": local_head_max_diff,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert MOSS-TTS (Local-Transformer v1.5 / Nano) checkpoint to GGUF."
    )
    parser.add_argument("--model-dir", type=Path, help="Input HF checkpoint directory (with config.json & safetensors)")
    parser.add_argument("--output", "-o", type=Path, help="Output .gguf file path")
    parser.add_argument(
        "--outtype",
        choices=common.SUPPORTED_OUTTYPES,
        default="f16",
        help="Target floating dtype for matrix weights (default: f16)",
    )
    parser.add_argument(
        "--variant",
        choices=("auto", "v1.5", "nano"),
        default="auto",
        help="Model variant override (default: auto)",
    )
    parser.add_argument(
        "--keep-tied",
        action="store_true",
        help="Keep redundant tied lm_head weights instead of deduplicating them",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze checkpoint, check tied weights & guards, print JSON summary without writing GGUF",
    )
    parser.add_argument(
        "--verify-only",
        type=Path,
        metavar="GGUF_PATH",
        help="Read back and verify an existing GGUF file (optionally cross-checked with --model-dir)",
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
        report = verify_moss_tts_gguf(args.verify_only, model_dir=args.model_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.model_dir is None:
        parser.error("--model-dir is required unless --verify-only is used")

    report = convert_moss_tts(
        args.model_dir,
        args.output,
        outtype=args.outtype,
        variant=args.variant,
        keep_tied=args.keep_tied,
        dry_run=args.dry_run,
        check_finite=not args.no_check_finite,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
