#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert MiniCPM-o Whisper audio encoder (APM) + audio projector to GGUF.

Supports two invocation modes:
  1. Direct HuggingFace checkpoint directory mode (recommended for MiniCPM-o 5.5):
       convert_apm.py <hf_dir> [<out_dir_or_gguf>] [--outfile PATH] [--outtype f16|f32]
     Streams `apm.*` and `audio_projection_layer.*` directly from
     `model.safetensors.index.json` shards (or single `model.safetensors`).
  2. Legacy 3-argument mode (pre-extracted torch state dict):
       convert_apm.py <dir_model> <path_to_whisper> <dir_out> [--outfile PATH] [--outtype f16|f32]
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

from gguf import GGUFWriter  # noqa: E402

# fmt: off
CONV_MAP = {
    "self_attn.k_proj"              : "attn.key",
    "self_attn.q_proj"              : "attn.query",
    "self_attn.v_proj"              : "attn.value",
    "self_attn.out_proj"            : "attn.out",
    "self_attn_layer_norm"          : "attn_ln",
    "encoder_attn.q_proj"           : "cross_attn.query",
    "encoder_attn.v_proj"           : "cross_attn.value",
    "encoder_attn.out_proj"         : "cross_attn.out",
    "encoder_attn_layer_norm"       : "cross_attn_ln",
    "fc1"                           : "mlp.0",
    "fc2"                           : "mlp.2",
    "final_layer_norm"              : "mlp_ln",
    "encoder.layer_norm.bias"       : "encoder.ln_post.bias",
    "encoder.layer_norm.weight"     : "encoder.ln_post.weight",
    "encoder.embed_positions.weight": "encoder.positional_embedding",
    "decoder.layer_norm.bias"       : "decoder.ln.bias",
    "decoder.layer_norm.weight"     : "decoder.ln.weight",
    "decoder.embed_positions.weight": "decoder.positional_embedding",
    "decoder.embed_tokens.weight"   : "decoder.token_embedding.weight",
    "proj_out.weight"               : "decoder.proj.weight",
    "audio_projection_layer"        : "audio_projector",
}
# fmt: on

ALWAYS_F32_NAMES = frozenset(
    {
        "encoder.conv1.bias",
        "encoder.conv2.bias",
        "encoder.positional_embedding",
        "decoder.positional_embedding",
    }
)


def _replace_name(name: str) -> str:
    for pat, repl in CONV_MAP.items():
        name = name.replace(pat, repl)
    return name


def _slaney_mel_filters(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Compute Slaney-normalized mel filterbank matching librosa.filters.mel."""
    try:
        import librosa  # type: ignore

        return np.asarray(
            librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels),
            dtype=np.float32,
        )
    except ImportError:
        pass

    f_min = 0.0
    f_max = float(sr) / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freq: float) -> float:
        if freq >= min_log_hz:
            return float(min_log_mel + np.log(freq / min_log_hz) / logstep)
        return float((freq - f_min) / f_sp)

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        freqs = f_min + f_sp * mels
        log_mask = mels >= min_log_mel
        freqs[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
        return freqs

    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    mel_f = mel_to_hz(mel_points)
    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)

    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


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

    # Pure-Python/NumPy safetensors reader fallback (supports F32/F16/BF16/F64).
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


def _read_safetensors_header_keys(shard_path: Path) -> list[str]:
    with shard_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return [k for k in header.keys() if k != "__metadata__"]


def _is_apm_key(key: str) -> bool:
    return key.startswith("apm.") or key.startswith("audio_projection_layer.")


def _iter_hf_apm_tensors(dir_model: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Stream `apm.*` and `audio_projection_layer.*` tensors from an HF directory."""
    index_path = dir_model / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for key, shard_name in weight_map.items():
            if _is_apm_key(key):
                shard_to_keys[shard_name].append(key)
        if not shard_to_keys:
            raise ValueError(
                f"No 'apm.*' or 'audio_projection_layer.*' tensors found in {index_path}"
            )
        for shard_name in sorted(shard_to_keys.keys()):
            shard_path = dir_model / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
            keys = sorted(shard_to_keys[shard_name])
            print(f"Streaming {len(keys)} APM tensor(s) from {shard_name}")
            yield from _read_safetensors_keys_f32(shard_path, keys)
        return

    single_st = dir_model / "model.safetensors"
    if single_st.is_file():
        st_files = [single_st]
    else:
        st_files = sorted(dir_model.glob("*.safetensors"))

    if st_files:
        found = 0
        for st_path in st_files:
            keys = sorted(k for k in _read_safetensors_header_keys(st_path) if _is_apm_key(k))
            if not keys:
                continue
            found += len(keys)
            print(f"Streaming {len(keys)} APM tensor(s) from {st_path.name}")
            yield from _read_safetensors_keys_f32(st_path, keys)
        if found == 0:
            raise ValueError(
                f"No 'apm.*' or 'audio_projection_layer.*' tensors found in {dir_model}"
            )
        return

    pt_bin = dir_model / "pytorch_model.bin"
    if pt_bin.is_file():
        yield from _iter_torch_state_dict(pt_bin, filter_apm=True)
        return

    raise FileNotFoundError(
        f"No model.safetensors.index.json, *.safetensors, or pytorch_model.bin found in {dir_model}"
    )


def _iter_torch_state_dict(
    pt_path: Path, filter_apm: bool = False
) -> Iterator[tuple[str, np.ndarray]]:
    import torch

    try:
        state_dict = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(str(pt_path), map_location="cpu")

    for k, v in state_dict.items():
        if filter_apm and not _is_apm_key(k):
            continue
        if isinstance(v, torch.Tensor):
            arr = v.detach().float().cpu().numpy()
        else:
            arr = np.asarray(v, dtype=np.float32)
        yield k, arr


def convert_apm(
    dir_model: Path,
    fname_out: Path,
    path_to_whisper: Path | None = None,
    use_f16: bool = True,
) -> Path:
    config_path = dir_model / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found at {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        hparams_json = json.load(f)

    hparams = hparams_json.get("audio_config", hparams_json)

    encoder_attention_heads = int(hparams.get("encoder_attention_heads", 16))
    encoder_ffn_dim = int(hparams.get("encoder_ffn_dim", 4096))
    encoder_layers = int(
        hparams.get("encoder_layers", hparams.get("num_hidden_layers", 24))
    )
    num_hidden_layers = int(hparams.get("num_hidden_layers", encoder_layers))
    d_model = int(hparams.get("d_model", 1024))
    max_source_positions = int(hparams.get("max_source_positions", 1500))
    audio_pool_step = int(hparams_json.get("audio_pool_step", 5))
    n_mels = int(hparams.get("num_mel_bins", 80))

    sample_rate = 16000
    n_fft = 400
    filters = _slaney_mel_filters(sr=sample_rate, n_fft=n_fft, n_mels=n_mels)

    fname_out.parent.mkdir(parents=True, exist_ok=True)
    fout = GGUFWriter(path=fname_out, arch="whisper")

    ftype = 1 if use_f16 else 0  # 0 = F32, 1 = F16
    ftype_str = ["f32", "f16"]

    fout.add_file_type(ftype)
    fout.add_description("audio encoder for MiniCPM-omni")

    fout.add_uint32("encoder_attention_heads", encoder_attention_heads)
    fout.add_uint32("encoder_ffn_dim", encoder_ffn_dim)
    fout.add_uint32("encoder_layers", encoder_layers)
    fout.add_uint32("num_hidden_layers", num_hidden_layers)
    fout.add_uint32("d_model", d_model)
    fout.add_uint32("max_source_positions", max_source_positions)
    fout.add_uint32("audio_pool_step", audio_pool_step)
    fout.add_uint32("use_f16", int(use_f16))

    fout.add_uint32("n_mel", int(filters.shape[0]))
    fout.add_uint32("n_fft", int(filters.shape[1]))
    fout.add_array("filters", filters.astype(np.float32).flatten().tolist())

    tensor_iter = (
        _iter_torch_state_dict(path_to_whisper, filter_apm=False)
        if path_to_whisper is not None
        else _iter_hf_apm_tensors(dir_model)
    )

    n_written = 0
    for orig_k, data_f32 in tensor_iter:
        k = orig_k
        if k.startswith("apm."):
            k = "encoder." + k[len("apm.") :]
        k = k.replace("layers.", "blocks.")
        k = _replace_name(k)

        # Keep true float32 BEFORE any float16 cast to avoid precision truncation
        # on 1D norms/biases, conv biases, and positional embeddings.
        data = np.asarray(data_f32, dtype=np.float32)

        # Reshape conv bias from [n] to [n, 1] for ggml broadcast compatibility.
        if k in ("encoder.conv1.bias", "encoder.conv2.bias"):
            if data.ndim == 1:
                data = data.reshape(data.shape[0], 1)
                print(f"  Reshaped {k} -> {data.shape}")

        n_dims = data.ndim
        keep_f32 = (not use_f16) or (n_dims < 2) or (k in ALWAYS_F32_NAMES)
        if keep_f32:
            data = np.ascontiguousarray(data, dtype=np.float32)
            ftype_cur = 0
        else:
            data = np.ascontiguousarray(data, dtype=np.float16)
            ftype_cur = 1

        print(f"{k} - {ftype_str[ftype_cur]} - shape = {data.shape}")
        fout.add_tensor(name=k, tensor=data)
        n_written += 1

    if n_written == 0:
        raise RuntimeError("No APM tensors were written.")

    fout.write_header_to_file()
    fout.write_kv_data_to_file()
    fout.write_tensors_to_file()
    fout.close()

    size_mb = fname_out.stat().st_size / (1024 * 1024)
    print(f"Done. Wrote {n_written} tensors -> {fname_out.as_posix()} ({size_mb:.1f} MiB)")
    return fname_out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MiniCPM-o Whisper audio encoder (APM) + projector to GGUF.",
        epilog=(
            "Modes:\n"
            "  Direct HF mode: convert_apm.py <hf_dir> [<out_dir_or_gguf>] [--outfile PATH]\n"
            "  Legacy mode:    convert_apm.py <dir_model> <path_to_whisper> <dir_out>"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "positional",
        nargs="+",
        help=(
            "Direct HF mode: <hf_dir> [<out_dir_or_gguf>]. "
            "Legacy mode: <dir_model> <path_to_whisper> <dir_out>."
        ),
    )
    parser.add_argument(
        "-o",
        "--outfile",
        "--output",
        dest="outfile",
        type=Path,
        default=None,
        help="Explicit output GGUF file path (overrides positional output directory).",
    )
    parser.add_argument(
        "--outtype",
        type=str,
        default="f16",
        choices=["f16", "f32"],
        help="Output weight type for 2D+ tensors (default: f16; norms/biases/pos_emb stay f32).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pos = args.positional
    use_f16 = args.outtype == "f16"
    default_hf_name = "MiniCPM-o-5-audio-F16.gguf" if use_f16 else "MiniCPM-o-5-audio-F32.gguf"

    if len(pos) == 3:
        # Legacy 3-argument mode: dir_model path_to_whisper dir_out
        dir_model = Path(pos[0])
        path_to_whisper = Path(pos[1])
        out_arg = Path(pos[2])
        if args.outfile is not None:
            fname_out = args.outfile
        elif out_arg.suffix == ".gguf":
            fname_out = out_arg
        else:
            fname_out = out_arg / "minicpmo-apm.gguf"
    elif len(pos) == 2:
        # Direct HF directory mode: hf_dir out_dir_or_gguf
        dir_model = Path(pos[0])
        path_to_whisper = None
        out_arg = Path(pos[1])
        if args.outfile is not None:
            fname_out = args.outfile
        elif out_arg.suffix == ".gguf":
            fname_out = out_arg
        else:
            fname_out = out_arg / default_hf_name
    elif len(pos) == 1:
        dir_model = Path(pos[0])
        path_to_whisper = None
        fname_out = args.outfile if args.outfile is not None else (dir_model / default_hf_name)
    else:
        raise SystemExit(
            "Usage:\n"
            "  convert_apm.py <hf_dir> [<out_dir_or_gguf>] [--outfile PATH] [--outtype f16|f32]\n"
            "  convert_apm.py <dir_model> <path_to_whisper> <dir_out>"
        )

    convert_apm(
        dir_model=dir_model,
        fname_out=fname_out,
        path_to_whisper=path_to_whisper,
        use_f16=use_f16,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
