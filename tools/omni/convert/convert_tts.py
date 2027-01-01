#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert MiniCPM-o TTS (Llama backbone + audio/text embeddings + head_code + projectors) to GGUF.

The emitted GGUF is simultaneously:
  1. A 100% valid `general.architecture = "llama"` GGUF loadable by
     `llama_model_load_from_file()` (with `model_params.partial_load = true`,
     proper HF Llama Q/K RoPE head permutation, standard `llama.*` KV metadata,
     and a minimal valid Llama SPM tokenizer matching `token_embd.weight`).
  2. Carrying all extra MiniCPM-TTS tensors expected by `load_tts_weights_from_gguf()`
     in `tools/omni/omni.cpp`:
       - `emb_code.0.weight`          [num_audio_tokens, hidden_size] (GGML [768, 6562])
       - `emb_text.weight`            [num_text_tokens, hidden_size]  (GGML [768, 248144])
       - `head_code.0.weight`         [num_audio_tokens, hidden_size] (GGML [768, 6562],
                                       reconstructed from weight_norm in row-major layout)
       - `projector_semantic.linear{1,2}.{weight,bias}`
       - `projector_semantic_norm.{weight,bias}` (when present)
       - `projector_spk.linear{1,2}.{weight,bias}` and `projector_spk_norm.{weight,bias}` (when present)
     plus `minicpmtts.*` KV metadata so C++ loaders read dimensions dynamically.
"""

from __future__ import annotations

import argparse
import json
import os
import re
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

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

_LAYER_TENSOR_MAP = {
    "input_layernorm.weight": "blk.{i}.attn_norm.weight",
    "post_attention_layernorm.weight": "blk.{i}.ffn_norm.weight",
    "self_attn.q_proj.weight": "blk.{i}.attn_q.weight",
    "self_attn.q_proj.bias": "blk.{i}.attn_q.bias",
    "self_attn.k_proj.weight": "blk.{i}.attn_k.weight",
    "self_attn.k_proj.bias": "blk.{i}.attn_k.bias",
    "self_attn.v_proj.weight": "blk.{i}.attn_v.weight",
    "self_attn.v_proj.bias": "blk.{i}.attn_v.bias",
    "self_attn.o_proj.weight": "blk.{i}.attn_output.weight",
    "self_attn.o_proj.bias": "blk.{i}.attn_output.bias",
    "mlp.gate_proj.weight": "blk.{i}.ffn_gate.weight",
    "mlp.up_proj.weight": "blk.{i}.ffn_up.weight",
    "mlp.down_proj.weight": "blk.{i}.ffn_down.weight",
}


def permute_llama_qk(weights: np.ndarray, n_head: int) -> np.ndarray:
    """Undo HuggingFace Llama Q/K RoPE layout permutation (matches conversion/llama.py)."""
    if weights.shape[0] % (n_head * 2) != 0:
        raise ValueError(
            f"Cannot permute Q/K tensor with shape {weights.shape} for n_head={n_head}"
        )
    return np.ascontiguousarray(
        weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
        .swapaxes(1, 2)
        .reshape(weights.shape)
    )


def _read_safetensors_header(shard_path: Path) -> dict:
    with shard_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(header_len).decode("utf-8"))


def _read_safetensors_keys_f32(
    shard_path: Path, keys: list[str]
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield `(key, float32_ndarray)` for selected keys from a safetensors file."""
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


def _discover_tts_shards(
    model_dir: Path,
) -> tuple[dict[Path, list[str]], bool]:
    """Return `(shard_path -> [raw_keys], has_tts_prefix)` for TTS tensors."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        has_prefix = any(k.startswith("tts.") for k in weight_map)
        shard_to_keys: dict[Path, list[str]] = defaultdict(list)
        for key, shard_name in weight_map.items():
            if has_prefix and not key.startswith("tts."):
                continue
            shard_to_keys[model_dir / shard_name].append(key)
        if not shard_to_keys:
            raise ValueError(f"No TTS tensors found in {index_path}")
        return dict(shard_to_keys), has_prefix

    single_st = model_dir / "model.safetensors"
    st_files = [single_st] if single_st.is_file() else sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(
            f"No model.safetensors.index.json or *.safetensors found in {model_dir}"
        )

    all_file_keys: dict[Path, list[str]] = {}
    has_prefix = False
    for st_path in st_files:
        keys = [k for k in _read_safetensors_header(st_path).keys() if k != "__metadata__"]
        all_file_keys[st_path] = keys
        if any(k.startswith("tts.") for k in keys):
            has_prefix = True

    shard_to_keys = {}
    for st_path, keys in all_file_keys.items():
        selected = [k for k in keys if (k.startswith("tts.") if has_prefix else True)]
        if selected:
            shard_to_keys[st_path] = selected

    if not shard_to_keys:
        raise ValueError(f"No TTS tensors found in {model_dir}")
    return shard_to_keys, has_prefix


def _inspect_tensor_shape(
    shard_to_keys: dict[Path, list[str]], has_prefix: bool, target_stripped: str
) -> tuple[int, ...] | None:
    target_raw = f"tts.{target_stripped}" if has_prefix else target_stripped
    for shard_path, keys in shard_to_keys.items():
        if target_raw in keys:
            header = _read_safetensors_header(shard_path)
            return tuple(int(d) for d in header[target_raw]["shape"])
    return None


def _add_minimal_llama_vocab(writer: gguf.GGUFWriter, vocab_size: int) -> None:
    """Write a minimal valid Llama SPM tokenizer matching `token_embd.weight`."""
    tokens: list[str] = []
    scores: list[float] = [0.0] * vocab_size
    toktypes: list[int] = [int(gguf.TokenType.NORMAL)] * vocab_size

    for i in range(vocab_size):
        if i == 0:
            tokens.append("<unk>")
            toktypes[i] = int(gguf.TokenType.UNKNOWN)
        elif i == 1:
            tokens.append("<s>")
            toktypes[i] = int(gguf.TokenType.CONTROL)
        elif i == 2:
            tokens.append("</s>")
            toktypes[i] = int(gguf.TokenType.CONTROL)
        elif 3 <= i < 3 + 256:
            # Emit all 256 <0x00>..<0xFF> byte fallback tokens so llama_vocab::byte_to_token never throws.
            byte_val = i - 3
            tokens.append(f"<0x{byte_val:02X}>")
            toktypes[i] = int(gguf.TokenType.BYTE)
        else:
            tokens.append(f"<tts_tok_{i}>")

    writer.add_tokenizer_model("llama")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)
    if vocab_size > 2:
        writer.add_unk_token_id(0)
        writer.add_bos_token_id(1)
        writer.add_eos_token_id(2)


def _map_tts_tensor_name(stripped: str) -> tuple[str | None, str | None]:
    """Map a stripped TTS tensor name to `(gguf_name, qk_kind)`.

    Returns `(None, None)` for weight_norm parameterization parts handled separately.
    """
    if stripped == "model.embed_tokens.weight":
        return "token_embd.weight", None
    if stripped == "model.norm.weight":
        return "output_norm.weight", None
    if stripped == "lm_head.weight":
        return "output.weight", None

    m = _LAYER_RE.match(stripped)
    if m is not None:
        layer_idx = int(m.group(1))
        suffix = m.group(2)
        if suffix not in _LAYER_TENSOR_MAP:
            raise ValueError(f"Unrecognized Llama TTS layer tensor: {stripped}")
        gguf_name = _LAYER_TENSOR_MAP[suffix].format(i=layer_idx)
        qk_kind = None
        if suffix in ("self_attn.q_proj.weight", "self_attn.q_proj.bias"):
            qk_kind = "q"
        elif suffix in ("self_attn.k_proj.weight", "self_attn.k_proj.bias"):
            qk_kind = "k"
        return gguf_name, qk_kind

    if stripped.startswith("head_code.") and ".parametrizations.weight.original" in stripped:
        return None, None

    # Extra TTS tensors kept verbatim (without `tts.` prefix) for omni.cpp:
    #   emb_code.0.weight, emb_text.weight, head_code.0.weight,
    #   projector_semantic.linear{1,2}.{weight,bias},
    #   projector_semantic_norm.{weight,bias},
    #   projector_spk.linear{1,2}.{weight,bias},
    #   projector_spk_norm.{weight,bias}
    return stripped, None


def _cast_tensor(arr: np.ndarray, gguf_name: str, outtype: str) -> np.ndarray:
    """Keep 1D norms/biases in F32; cast 2D+ tensors to F16 or F32."""
    if outtype == "f32" or arr.ndim < 2 or gguf_name.endswith((".bias", "_norm.weight")):
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float16)


def convert_tts_to_gguf(
    model_dir: Path,
    output_path: Path,
    outtype: str = "f16",
    use_temp_file: bool = False,
) -> Path:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found at {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        root_cfg = json.load(f)

    tts_cfg = root_cfg.get("tts_config", root_cfg)

    shard_to_keys, has_prefix = _discover_tts_shards(model_dir)

    hidden_size = int(tts_cfg.get("hidden_size", 768))
    intermediate_size = int(tts_cfg.get("intermediate_size", 3072))
    n_head = int(tts_cfg.get("num_attention_heads", 12))
    n_head_kv = int(tts_cfg.get("num_key_value_heads", n_head))
    n_layer = int(tts_cfg.get("num_hidden_layers", 20))
    context_length = int(tts_cfg.get("max_position_embeddings", 4096))
    # MiniCPMTTS constructs HF LlamaConfig(...) without overriding rms_norm_eps or
    # rope_theta, so HF LlamaConfig defaults apply: rms_norm_eps=1e-6, rope_theta=10000.0.
    rms_norm_eps = float(tts_cfg.get("rms_norm_eps", 1e-6))
    rope_freq_base = float(tts_cfg.get("rope_theta", 10000.0))
    rope_dim = int(tts_cfg.get("head_dim", hidden_size // n_head))

    embed_tokens_shape = _inspect_tensor_shape(
        shard_to_keys, has_prefix, "model.embed_tokens.weight"
    )
    if embed_tokens_shape is not None:
        llama_vocab_size = int(embed_tokens_shape[0])
    else:
        llama_vocab_size = int(tts_cfg.get("vocab_size", 32000))

    emb_text_shape = _inspect_tensor_shape(shard_to_keys, has_prefix, "emb_text.weight")
    emb_code_shape = _inspect_tensor_shape(shard_to_keys, has_prefix, "emb_code.0.weight")
    proj_l1_shape = _inspect_tensor_shape(
        shard_to_keys, has_prefix, "projector_semantic.linear1.weight"
    )

    llm_hidden_size = int(
        tts_cfg.get(
            "llm_hidden_size",
            tts_cfg.get(
                "llm_dim",
                proj_l1_shape[1] if proj_l1_shape is not None else root_cfg.get("hidden_size", 2048),
            ),
        )
    )
    num_text_tokens = int(
        tts_cfg.get(
            "num_text_tokens",
            emb_text_shape[0] if emb_text_shape is not None else 248144,
        )
    )
    num_audio_tokens = int(
        tts_cfg.get(
            "num_audio_tokens",
            emb_code_shape[0] if emb_code_shape is not None else 6562,
        )
    )
    audio_bos_token_id = int(tts_cfg.get("audio_bos_token_id", 248100))
    text_eos_token_id = int(tts_cfg.get("text_eos_token_id", 248101))
    normalize_projected_hidden = bool(tts_cfg.get("normalize_projected_hidden", True))
    normalize_projected_hidden_type = str(
        tts_cfg.get("normalize_projected_hidden_type", "l2_norm")
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(
        path=output_path,
        arch="llama",
        use_temp_file=use_temp_file,
    )

    # Standard Llama metadata required by llama_model_load_from_file()
    writer.add_name("MiniCPM-o-5-tts")
    writer.add_file_type(
        gguf.LlamaFileType.MOSTLY_F16 if outtype == "f16" else gguf.LlamaFileType.ALL_F32
    )
    writer.add_context_length(context_length)
    writer.add_embedding_length(hidden_size)
    writer.add_block_count(n_layer)
    writer.add_feed_forward_length(intermediate_size)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_layer_norm_rms_eps(rms_norm_eps)
    writer.add_rope_freq_base(rope_freq_base)
    writer.add_rope_dimension_count(rope_dim)
    writer.add_vocab_size(llama_vocab_size)

    _add_minimal_llama_vocab(writer, llama_vocab_size)

    # MiniCPM-TTS specific metadata for omni.cpp dynamic loading
    writer.add_uint32("minicpmtts.llm_hidden_size", llm_hidden_size)
    writer.add_uint32("minicpmtts.audio_bos_token_id", audio_bos_token_id)
    writer.add_uint32("minicpmtts.text_eos_token_id", text_eos_token_id)
    writer.add_uint32("minicpmtts.num_text_tokens", num_text_tokens)
    writer.add_uint32("minicpmtts.num_audio_tokens", num_audio_tokens)
    writer.add_bool("minicpmtts.normalize_projected_hidden", normalize_projected_hidden)
    writer.add_string(
        "minicpmtts.normalize_projected_hidden_type", normalize_projected_hidden_type
    )
    # Explicit contract: head_code.0.weight is stored in standard PyTorch
    # [num_audio_tokens, hidden_size] row-major (GGML ne=[hidden_size, num_audio_tokens]).
    writer.add_string("minicpmtts.head_code_layout", "row_major")

    # Collect weight_norm parts (keyed by head index e.g. "0") across shards.
    head_wn_parts: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    n_written = 0

    for shard_path in sorted(shard_to_keys.keys()):
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
        keys = sorted(shard_to_keys[shard_path])
        print(f"Streaming {len(keys)} TTS tensor(s) from {shard_path.name}")
        for raw_key, arr_f32 in _read_safetensors_keys_f32(shard_path, keys):
            stripped = raw_key[len("tts.") :] if has_prefix and raw_key.startswith("tts.") else raw_key

            wn_match = re.match(
                r"^head_code\.(\d+)\.parametrizations\.weight\.(original[01])$",
                stripped,
            )
            if wn_match is not None:
                head_idx, part = wn_match.group(1), wn_match.group(2)
                head_wn_parts[head_idx][part] = arr_f32
                continue

            gguf_name, qk_kind = _map_tts_tensor_name(stripped)
            if gguf_name is None:
                continue

            if qk_kind == "q":
                arr_f32 = permute_llama_qk(arr_f32, n_head)
            elif qk_kind == "k":
                arr_f32 = permute_llama_qk(arr_f32, n_head_kv)

            tensor_out = _cast_tensor(arr_f32, gguf_name, outtype)
            writer.add_tensor(gguf_name, tensor_out)
            n_written += 1

    # Reconstruct weight_norm head_code.{q}.weight in float64 -> standard [num_audio_tokens, hidden_size] row-major
    for head_idx in sorted(head_wn_parts.keys(), key=int):
        parts = head_wn_parts[head_idx]
        if "original0" not in parts or "original1" not in parts:
            raise ValueError(
                f"Incomplete weight_norm pair for head_code.{head_idx}: found {sorted(parts.keys())}"
            )
        g = parts["original0"].astype(np.float64)  # [num_audio_tokens, 1]
        v = parts["original1"].astype(np.float64)  # [num_audio_tokens, hidden_size]
        v_norm = np.linalg.norm(v, axis=1, keepdims=True)
        weight = (g * v / (v_norm + 1e-12)).astype(np.float32)
        gguf_name = f"head_code.{head_idx}.weight"
        tensor_out = _cast_tensor(weight, gguf_name, outtype)
        writer.add_tensor(gguf_name, tensor_out)
        n_written += 1
        print(
            f"Reconstructed {gguf_name} from weight_norm: shape={tensor_out.shape}, dtype={tensor_out.dtype}"
        )

    if n_written == 0:
        raise RuntimeError("No TTS tensors were written.")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mib = output_path.stat().st_size / (1024 * 1024)
    print(
        f"Done. Wrote {n_written} tensors (arch=llama, vocab={llama_vocab_size}, "
        f"layers={n_layer}, hidden={hidden_size}, llm_hidden={llm_hidden_size}, "
        f"text_vocab={num_text_tokens}, audio_vocab={num_audio_tokens}) -> "
        f"{output_path.as_posix()} ({size_mib:.1f} MiB / {size_mib / 1024:.2f} GiB)"
    )
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MiniCPM-o TTS module (Llama backbone + extra TTS weights) to GGUF."
    )
    parser.add_argument(
        "model_dir",
        type=Path,
        help="Path to HF MiniCPM-o directory (sharded or single safetensors) or standalone TTS directory.",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--outfile",
        dest="output",
        type=Path,
        default=None,
        help="Output GGUF file path or output directory (default: MiniCPM-o-5-tts-<OUTTYPE>.gguf).",
    )
    parser.add_argument(
        "--outtype",
        type=str,
        default="f16",
        choices=["f16", "f32"],
        help="Output tensor type for 2D+ weights (default: f16; 1D norms/biases stay f32).",
    )
    parser.add_argument(
        "--use-temp-file",
        action="store_true",
        help="Spool tensors through a temporary file to reduce peak RAM during conversion.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    default_name = f"MiniCPM-o-5-tts-{args.outtype.upper()}.gguf"
    if args.output is None:
        output_path = Path(default_name)
    elif args.output.is_dir() or (not args.output.exists() and args.output.suffix != ".gguf"):
        output_path = args.output / default_name
    else:
        output_path = args.output

    convert_tts_to_gguf(
        model_dir=args.model_dir,
        output_path=output_path,
        outtype=args.outtype,
        use_temp_file=args.use_temp_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
