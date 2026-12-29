#!/usr/bin/env python3
"""Offline golden numerical reference exporter for MOSS-TTS and MOSS-Audio-Tokenizer.

Exports deterministic PyTorch reference tensors (``.npz`` + ``.json``) consumed
by downstream C++ numerical parity tests (Audio Codec streaming/full decode &
encode parity, Global Backbone hidden state ``h_g`` parity, and Local Depth
13-step logits & RVQ code parity):

  - Global fused embeddings & hidden states ``h_g`` (per generated frame)
  - Local Depth Transformer hidden states, binary stop/continue text logits,
    and per-codebook RVQ logits (all ``n_vq + 1`` heads)
  - Deterministic greedy RVQ audio codes
  - 48 kHz stereo decoded reference waveform (non-streaming & optional
    chunked streaming) + RLFQ quantizer decoded latents
  - Optional reference-audio round-trip encoder latents & RVQ codes

Supports BOTH:
  1. Real HuggingFace checkpoints (loads local ``modeling_*.py`` via
     ``transformers`` with ``local_files_only=True, trust_remote_code=True``).
  2. Self-contained mini synthetic PyTorch checkpoints (``--synthetic``), with
     zero network access and zero large weights required.

The schema validator ``load_and_validate_ref_bundle()`` uses pure Python + NumPy
and requires no ``torch`` installation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _common as common  # type: ignore
else:
    from . import _common as common

REF_SCHEMA_VERSION = 1

DEFAULT_PARITY_THRESHOLDS: Dict[str, float] = {
    "global_hidden_cosine_min": 0.999,
    "local_logits_cosine_min": 0.999,
    "codec_waveform_cosine_min": 0.9995,
    "codec_waveform_max_abs_diff_max": 1e-2,
    "codec_streaming_vs_full_max_abs_diff_max": 1e-4,
    "codec_encode_code_match_rate_min": 0.99,
}


def read_wav_f32(path: Path | str) -> Tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into float32 ``[channels, num_samples]`` in ``[-1, 1]``."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Only 16-bit PCM WAV is supported, got sampwidth={sampwidth} bytes")
        raw = wf.readframes(n_frames)
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels == 1:
        wav = pcm.reshape(1, -1)
    else:
        wav = pcm.reshape(-1, n_channels).T.copy()
    return wav, sample_rate


def write_wav_i16(path: Path | str, waveform: np.ndarray, sample_rate: int) -> None:
    """Write float32 ``[channels, samples]`` (or ``[1, channels, samples]``) to 16-bit PCM WAV."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for WAV export, got {arr.shape}")
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D/2D waveform, got shape {arr.shape}")
    n_channels, _ = arr.shape
    clipped = np.clip(arr, -1.0, 1.0)
    interleaved = (clipped.T * 32767.0).round().astype("<i2")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(interleaved.tobytes())


def _array_sha256(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr)
    return hashlib.sha256(contig.tobytes()).hexdigest()


def save_ref_bundle(
    output_dir: Path | str,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    *,
    write_wav: bool = False,
) -> Dict[str, Any]:
    """Save reference arrays to ``ref_data.npz`` and metadata to ``ref_meta.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "ref_data.npz"
    meta_path = out_dir / "ref_meta.json"

    tensor_manifest: Dict[str, Dict[str, Any]] = {}
    clean_arrays: Dict[str, np.ndarray] = {}
    for name, arr in sorted(arrays.items()):
        np_arr = np.ascontiguousarray(arr)
        if np.issubdtype(np_arr.dtype, np.floating):
            common.check_array_finite(np_arr, name=name)
        clean_arrays[name] = np_arr
        tensor_manifest[name] = {
            "shape": list(np_arr.shape),
            "dtype": str(np_arr.dtype),
            "sha256": _array_sha256(np_arr),
        }

    np.savez(str(npz_path), **clean_arrays)

    full_meta: Dict[str, Any] = {
        "schema_version": REF_SCHEMA_VERSION,
        "parity_thresholds": dict(DEFAULT_PARITY_THRESHOLDS),
        "tensors": tensor_manifest,
    }
    full_meta.update(metadata)

    if write_wav and "codec_decoded_waveform" in clean_arrays:
        sr = int(full_meta.get("codec", {}).get("sample_rate", 48000))
        wav_path = out_dir / "ref_decoded.wav"
        write_wav_i16(wav_path, clean_arrays["codec_decoded_waveform"], sample_rate=sr)
        full_meta["wav_path"] = wav_path.name

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(full_meta, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    return {
        "output_dir": str(out_dir),
        "npz_path": str(npz_path),
        "meta_path": str(meta_path),
        "tensor_count": len(clean_arrays),
        "tensors": tensor_manifest,
    }


def load_and_validate_ref_bundle(ref_dir: Path | str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Load and validate a reference bundle (pure Python + NumPy, no torch required)."""
    base = Path(ref_dir)
    meta_path = base / "ref_meta.json"
    npz_path = base / "ref_data.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"Expected ref_meta.json and ref_data.npz in {base}")

    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if int(meta.get("schema_version", 0)) != REF_SCHEMA_VERSION:
        raise ValueError(f"Unsupported ref schema_version: {meta.get('schema_version')}")

    manifest = meta.get("tensors", {})
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("ref_meta.json has empty or missing 'tensors' manifest")

    loaded: Dict[str, np.ndarray] = {}
    with np.load(str(npz_path), allow_pickle=False) as data:
        for name, info in manifest.items():
            if name not in data.files:
                raise ValueError(f"Tensor '{name}' listed in ref_meta.json missing from ref_data.npz")
            arr = np.ascontiguousarray(data[name])
            if list(arr.shape) != info["shape"]:
                raise ValueError(f"Tensor '{name}' shape {list(arr.shape)} != manifest {info['shape']}")
            if str(arr.dtype) != info["dtype"]:
                raise ValueError(f"Tensor '{name}' dtype {arr.dtype} != manifest {info['dtype']}")
            if np.issubdtype(arr.dtype, np.floating):
                common.check_array_finite(arr, name=name)
            digest = _array_sha256(arr)
            if digest != info["sha256"]:
                raise ValueError(f"SHA-256 mismatch for tensor '{name}': {digest} != {info['sha256']}")
            loaded[name] = arr

    return meta, loaded


def _require_torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to run forward-pass reference export. "
            "Install torch or use load_and_validate_ref_bundle() for offline validation."
        ) from exc


# =============================================================================
# Pure-PyTorch Mini Reference Architecture (for zero-weight offline testing)
# =============================================================================


def _build_mini_synthetic_reference(
    *,
    seed: int = 42,
    num_frames: int = 2,
    prompt_len: int = 6,
    n_vq: int = 12,
    streaming_chunk_frames: int = 1,
    roundtrip_encode: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Build deterministic mini MOSS-TTS + Audio-Codec reference activations in PyTorch."""
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    torch.manual_seed(int(seed))

    # Mini v1.5-like dims: Qwen3 global + 1L Local GPT-2 (NORMAL RoPE, SiLU MLP) + n_vq RVQ
    vocab_size = 64
    audio_vocab_size = 32
    audio_pad_id = audio_vocab_size
    hidden = 32
    g_heads = 4
    g_kv_heads = 2
    g_head_dim = 8
    g_ffn = 64
    l_heads = 4
    l_head_dim = hidden // l_heads
    l_ffn = 64
    slot_token_id = 60
    end_token_id = 61

    def _randn(*shape: int, scale: float = 0.05) -> Any:
        return torch.randn(*shape, generator=gen, dtype=torch.float32) * scale

    # --- Global Qwen3 single layer (RMSNorm + Q/K-Norm + NEOX RoPE + SwiGLU) ---
    embed_w = _randn(vocab_size, hidden)
    audio_emb_w = [_randn(audio_vocab_size, hidden) for _ in range(n_vq)]
    local_text_w = _randn(2, hidden)  # independent fine-tuned binary head

    g_in_norm = torch.ones(hidden)
    g_post_norm = torch.ones(hidden)
    g_final_norm = torch.ones(hidden)
    g_q_norm = torch.ones(g_head_dim)
    g_k_norm = torch.ones(g_head_dim)
    g_wq = _randn(g_heads * g_head_dim, hidden)
    g_wk = _randn(g_kv_heads * g_head_dim, hidden)
    g_wv = _randn(g_kv_heads * g_head_dim, hidden)
    g_wo = _randn(hidden, g_heads * g_head_dim)
    g_wgate = _randn(g_ffn, hidden)
    g_wup = _randn(g_ffn, hidden)
    g_wdown = _randn(hidden, g_ffn)

    # --- Local 1L GPT-2 (LayerNorm + NORMAL RoPE + SiLU MLP + biases) ---
    l_ln1_w, l_ln1_b = torch.ones(hidden), torch.zeros(hidden)
    l_ln2_w, l_ln2_b = torch.ones(hidden), torch.zeros(hidden)
    l_lnf_w, l_lnf_b = torch.ones(hidden), torch.zeros(hidden)
    l_c_attn_w, l_c_attn_b = _randn(3 * hidden, hidden), _randn(3 * hidden, scale=0.01)
    l_c_proj_w, l_c_proj_b = _randn(hidden, hidden), _randn(hidden, scale=0.01)
    l_fc_in_w, l_fc_in_b = _randn(l_ffn, hidden), _randn(l_ffn, scale=0.01)
    l_fc_out_w, l_fc_out_b = _randn(hidden, l_ffn), _randn(hidden, scale=0.01)

    def rms_norm(x, w, eps=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    def rope_neox(x, pos_ids, base=1000000.0):
        # x: [B, H, T, D]
        D = x.shape[-1]
        inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
        freqs = torch.einsum("bt,d->btd", pos_ids.float(), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1).unsqueeze(1)
        cos, sin = emb.cos(), emb.sin()
        x1, x2 = x[..., : D // 2], x[..., D // 2 :]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * cos + rot * sin

    def rope_normal(x, pos_ids, base=1000000.0):
        # x: [B, T, H, D]
        D = x.shape[-1]
        inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
        freqs = torch.einsum("bt,d->btd", pos_ids.float(), inv_freq)
        cos = freqs.cos().repeat_interleave(2, dim=-1).unsqueeze(2)
        sin = freqs.sin().repeat_interleave(2, dim=-1).unsqueeze(2)
        even, odd = x[..., ::2], x[..., 1::2]
        rot = torch.stack((-odd, even), dim=-1).reshape_as(x)
        return x * cos + rot * sin

    def build_inputs_embeds(ids):
        # ids: [1, T, n_vq + 1]
        out = F.embedding(ids[..., 0], embed_w)
        for ch in range(n_vq):
            c = ids[..., ch + 1]
            mask = c.ne(audio_pad_id)
            safe = c.masked_fill(~mask, 0)
            out = out + F.embedding(safe, audio_emb_w[ch]) * mask.unsqueeze(-1)
        return out

    def global_forward(emb):
        # Full causal pass for exactness on short sequence
        B, T, _ = emb.shape
        pos = torch.arange(T, dtype=torch.long).unsqueeze(0)
        h = rms_norm(emb, g_in_norm)
        q = F.linear(h, g_wq).view(B, T, g_heads, g_head_dim)
        k = F.linear(h, g_wk).view(B, T, g_kv_heads, g_head_dim)
        v = F.linear(h, g_wv).view(B, T, g_kv_heads, g_head_dim)
        q = rms_norm(q, g_q_norm).transpose(1, 2)
        k = rms_norm(k, g_k_norm).transpose(1, 2)
        v = v.transpose(1, 2)
        q = rope_neox(q, pos)
        k = rope_neox(k, pos)
        rep = g_heads // g_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(B, T, g_heads * g_head_dim)
        x = emb + F.linear(attn, g_wo)
        h2 = rms_norm(x, g_post_norm)
        mlp = F.linear(F.silu(F.linear(h2, g_wgate)) * F.linear(h2, g_wup), g_wdown)
        x = x + mlp
        return rms_norm(x, g_final_norm)

    def local_forward(seq_emb):
        B, T, _ = seq_emb.shape
        pos = torch.arange(T, dtype=torch.long).unsqueeze(0)
        h = F.layer_norm(seq_emb, (hidden,), l_ln1_w, l_ln1_b, eps=1e-6)
        qkv = F.linear(h, l_c_attn_w, l_c_attn_b)
        q, k, v = qkv.split(hidden, dim=-1)
        q = rope_normal(q.view(B, T, l_heads, l_head_dim), pos).transpose(1, 2)
        k = rope_normal(k.view(B, T, l_heads, l_head_dim), pos).transpose(1, 2)
        v = v.view(B, T, l_heads, l_head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(B, T, hidden)
        x = seq_emb + F.linear(attn, l_c_proj_w, l_c_proj_b)
        h2 = F.layer_norm(x, (hidden,), l_ln2_w, l_ln2_b, eps=1e-6)
        mlp = F.linear(F.silu(F.linear(h2, l_fc_in_w, l_fc_in_b)), l_fc_out_w, l_fc_out_b)
        x = x + mlp
        return F.layer_norm(x, (hidden,), l_lnf_w, l_lnf_b, eps=1e-6)

    # Build deterministic prompt input_ids [1, prompt_len, n_vq+1]
    prompt_ids = torch.full((1, prompt_len, n_vq + 1), audio_pad_id, dtype=torch.long)
    prompt_ids[0, :, 0] = torch.tensor([1, 5, 9, 12, 17, 59][:prompt_len], dtype=torch.long)
    if prompt_len > 6:
        prompt_ids[0, 6:, 0] = torch.arange(20, 20 + prompt_len - 6, dtype=torch.long) % 50

    cur_ids = prompt_ids.clone()
    prompt_embeds = build_inputs_embeds(prompt_ids)

    h_g_list = []
    local_h_list = []
    local_text_logits_list = []
    local_text_ids_list = []
    local_audio_logits_list = []
    gen_codes_list = []

    with torch.no_grad():
        for _ in range(num_frames):
            emb = build_inputs_embeds(cur_ids)
            g_out = global_forward(emb)
            h_g = g_out[:, -1, :]  # [1, H]
            h_g_list.append(h_g[0].numpy())

            local_seq = h_g.unsqueeze(1)  # [1, 1, H]
            h_l0 = local_forward(local_seq)[:, -1, :]
            t_logits = F.linear(h_l0, local_text_w)  # [1, 2]
            t_idx = int(torch.argmax(t_logits, dim=-1).item())
            t_tok = slot_token_id if t_idx == 0 else end_token_id
            local_text_logits_list.append(t_logits[0].numpy())
            local_text_ids_list.append(t_tok)

            frame_h_l = [h_l0[0].numpy()]
            frame_a_logits = []
            frame_codes = []

            cur_h_l = h_l0
            for ch in range(n_vq):
                a_logits = F.linear(cur_h_l, audio_emb_w[ch])  # tied audio head
                a_tok = int(torch.argmax(a_logits, dim=-1).item())
                frame_a_logits.append(a_logits[0].numpy())
                frame_codes.append(a_tok)
                if ch + 1 < n_vq:
                    next_emb = F.embedding(torch.tensor([[a_tok]], dtype=torch.long), audio_emb_w[ch])
                    local_seq = torch.cat([local_seq, next_emb], dim=1)
                    cur_h_l = local_forward(local_seq)[:, -1, :]
                    frame_h_l.append(cur_h_l[0].numpy())

            local_h_list.append(np.stack(frame_h_l, axis=0))
            local_audio_logits_list.append(np.stack(frame_a_logits, axis=0))
            gen_codes_list.append(frame_codes)

            next_row = torch.full((1, 1, n_vq + 1), audio_pad_id, dtype=torch.long)
            next_row[0, 0, 0] = slot_token_id
            next_row[0, 0, 1:] = torch.tensor(frame_codes, dtype=torch.long)
            cur_ids = torch.cat([cur_ids, next_row], dim=1)

    # --- Mini 48 kHz Stereo Audio Codec (RLFQ + 2-stage Patched Causal Transformer) ---
    # 2 channels interleaved -> 96 kHz; patches [240, 16] => 240*16 = 3840*2 = 7680 => 12.5 Hz!
    sample_rate = 48000
    num_channels = 2
    downsample_rate = 3840
    code_dim = 32
    rvq_dim = 16
    cb_dim = 8
    d_model = 32
    c_heads = 4
    c_head_dim = d_model // c_heads

    # RLFQ weights (F32, L2-norm eps=1e-12)
    q_in_w = _randn(rvq_dim, code_dim)
    q_in_b = _randn(rvq_dim, scale=0.01)
    q_out_w = _randn(code_dim, rvq_dim)
    q_out_b = _randn(code_dim, scale=0.01)
    q_cb = [_randn(audio_vocab_size, cb_dim, scale=0.5) for _ in range(n_vq)]
    q_vq_in_w = [_randn(cb_dim, rvq_dim) for _ in range(n_vq)]
    q_vq_in_b = [_randn(cb_dim, scale=0.01) for _ in range(n_vq)]
    q_vq_out_w = [_randn(rvq_dim, cb_dim) for _ in range(n_vq)]
    q_vq_out_b = [_randn(rvq_dim, scale=0.01) for _ in range(n_vq)]

    # Decoder projection + 1-layer causal Transformer -> 240-dim PCM patch
    # 12.5 Hz -> (patch 16) -> 200 Hz -> (patch 2) -> 400 Hz -> (patch 240) -> 96 kHz
    # Use a compact 1-stage decode: 12.5 Hz -> upsample 32 -> 400 Hz -> Transformer -> 240 -> 96 kHz
    dec_upsample = 32
    dec_patch = 240
    dec_in_proj = _randn(d_model, code_dim // dec_upsample if code_dim % dec_upsample == 0 else code_dim)
    dec_expand = _randn(code_dim * dec_upsample, code_dim)  # [1024, 32] -> reshape (32, 32)
    dec_norm1_w, dec_norm1_b = torch.ones(d_model), torch.zeros(d_model)
    dec_norm2_w, dec_norm2_b = torch.ones(d_model), torch.zeros(d_model)
    dec_qkv_w = _randn(3 * d_model, d_model)
    dec_out_attn_w = _randn(d_model, d_model)
    dec_ffn0_w = _randn(2 * d_model, d_model)
    dec_ffn2_w = _randn(d_model, 2 * d_model)
    dec_ls1 = torch.full((d_model,), 0.01)
    dec_ls2 = torch.full((d_model,), 0.01)
    dec_out_proj = _randn(dec_patch, d_model)
    codec_context = 400

    def codec_decode_latents(codes_nq_b_t):
        nq_c, B, T = codes_nq_b_t.shape
        emb = torch.zeros((B, rvq_dim, T), dtype=torch.float32)
        for i in range(nq_c):
            z_q = F.embedding(codes_nq_b_t[i], q_cb[i]).transpose(1, 2)  # [B, cb_dim, T]
            z_q = F.conv1d(z_q, q_vq_out_w[i].unsqueeze(-1), q_vq_out_b[i])
            emb = emb + z_q
        return F.conv1d(emb, q_out_w.unsqueeze(-1), q_out_b)  # [B, code_dim, T]

    def codec_decode_from_latents(latents, *, chunk_frames: Optional[int] = None):
        # latents: [1, code_dim, T_frames]
        # Upsample factor 32 via linear + patch unpack -> [1, code_dim, T_frames * 32]
        B, C, T_frames = latents.shape
        expanded = F.linear(latents.transpose(1, 2), dec_expand)  # [B, T, C*32]
        seq = expanded.reshape(B, T_frames, C, dec_upsample).permute(0, 1, 3, 2).reshape(B, T_frames * dec_upsample, C)

        def run_tf_window(x_full):
            B_, T_, _ = x_full.shape
            pos = torch.arange(T_, dtype=torch.long).unsqueeze(0)
            h = F.layer_norm(x_full, (d_model,), dec_norm1_w, dec_norm1_b, eps=1e-5)
            qkv = F.linear(h, dec_qkv_w).view(B_, T_, 3, c_heads, c_head_dim)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q = rope_normal(q, pos, base=10000.0).transpose(1, 2)
            k = rope_normal(k, pos, base=10000.0).transpose(1, 2)
            v = v.transpose(1, 2)
            p = torch.arange(T_)
            delta = p[:, None] - p[None, :]
            mask = (delta >= 0) & (delta < codec_context)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(0).unsqueeze(0))
            attn = attn.transpose(1, 2).reshape(B_, T_, d_model)
            x = x_full + dec_ls1 * F.linear(attn, dec_out_attn_w)
            h2 = F.layer_norm(x, (d_model,), dec_norm2_w, dec_norm2_b, eps=1e-5)
            ffn = F.linear(F.gelu(F.linear(h2, dec_ffn0_w), approximate="none"), dec_ffn2_w)
            return x + dec_ls2 * ffn

        if chunk_frames is None or chunk_frames <= 0:
            y = run_tf_window(seq)
        else:
            # Causal streaming with sliding KV window == exact full causal attention
            B_, T_total, _ = seq.shape
            step = chunk_frames * dec_upsample
            k_cache = torch.empty((B_, c_heads, 0, c_head_dim))
            v_cache = torch.empty((B_, c_heads, 0, c_head_dim))
            pos_cache = torch.empty((0,), dtype=torch.long)
            outs = []
            for start in range(0, T_total, step):
                end = min(start + step, T_total)
                x_chunk = seq[:, start:end, :]
                t_c = end - start
                pos_q = torch.arange(start, end, dtype=torch.long)
                h = F.layer_norm(x_chunk, (d_model,), dec_norm1_w, dec_norm1_b, eps=1e-5)
                qkv = F.linear(h, dec_qkv_w).view(B_, t_c, 3, c_heads, c_head_dim)
                q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                q = rope_normal(q, pos_q.unsqueeze(0), base=10000.0).transpose(1, 2)
                k = rope_normal(k, pos_q.unsqueeze(0), base=10000.0).transpose(1, 2)
                v = v.transpose(1, 2)
                k_all = torch.cat([k_cache, k], dim=2)
                v_all = torch.cat([v_cache, v], dim=2)
                pos_k = torch.cat([pos_cache, pos_q], dim=0)
                delta = pos_q[:, None] - pos_k[None, :]
                mask = (delta >= 0) & (delta < codec_context)
                attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask.unsqueeze(0).unsqueeze(0))
                attn = attn.transpose(1, 2).reshape(B_, t_c, d_model)
                x_out = x_chunk + dec_ls1 * F.linear(attn, dec_out_attn_w)
                h2 = F.layer_norm(x_out, (d_model,), dec_norm2_w, dec_norm2_b, eps=1e-5)
                ffn = F.linear(F.gelu(F.linear(h2, dec_ffn0_w), approximate="none"), dec_ffn2_w)
                outs.append(x_out + dec_ls2 * ffn)
                k_cache = k_all[:, :, -codec_context:, :]
                v_cache = v_all[:, :, -codec_context:, :]
                pos_cache = pos_k[-codec_context:]
            y = torch.cat(outs, dim=1)

        # Output patch projection -> 96 kHz interleaved -> de-interleave stereo [1, 2, T*3840]
        patches = F.linear(y, dec_out_proj)  # [B, T*32, 240]
        interleaved = patches.reshape(B, 1, -1)  # [B, 1, T*7680]
        stereo = interleaved.squeeze(1).reshape(B, -1, num_channels).transpose(1, 2).contiguous()
        return stereo

    def codec_encode_rlfq(latents_b_d_t):
        z = F.conv1d(latents_b_d_t.float(), q_in_w.unsqueeze(-1), q_in_b)
        residual = z.clone()
        codes = []
        for i in range(n_vq):
            z_e = F.conv1d(residual, q_vq_in_w[i].unsqueeze(-1), q_vq_in_b[i])  # [B, cb_dim, T]
            enc = F.normalize(z_e.transpose(1, 2).reshape(-1, cb_dim), dim=-1, eps=1e-12)
            cb = F.normalize(q_cb[i], dim=-1, eps=1e-12)
            dist = enc.pow(2).sum(1, keepdim=True) - 2 * enc @ cb.t() + cb.pow(2).sum(1, keepdim=True).t()
            idx = (-dist).max(1)[1].reshape(latents_b_d_t.shape[0], -1)
            z_q = F.embedding(idx, q_cb[i]).transpose(1, 2)
            z_q_proj = F.conv1d(z_q, q_vq_out_w[i].unsqueeze(-1), q_vq_out_b[i])
            residual = residual - z_q_proj
            codes.append(idx)
        return torch.stack(codes, dim=0)

    gen_codes_np = np.asarray(gen_codes_list, dtype=np.int64)  # [num_frames, n_vq]
    codec_codes_t = torch.from_numpy(gen_codes_np.T[:, None, :].copy())  # [n_vq, 1, num_frames]
    with torch.no_grad():
        q_latents = codec_decode_latents(codec_codes_t)
        wav_full = codec_decode_from_latents(q_latents, chunk_frames=None)
        arrays: Dict[str, np.ndarray] = {
            "prompt_input_ids": prompt_ids[0].numpy().astype(np.int64),
            "global_inputs_embeds": prompt_embeds.numpy().astype(np.float32),
            "global_hidden_states": np.stack(h_g_list, axis=0).astype(np.float32),
            "local_hidden_steps": np.stack(local_h_list, axis=0).astype(np.float32),
            "local_text_logits": np.stack(local_text_logits_list, axis=0).astype(np.float32),
            "local_text_token_ids": np.asarray(local_text_ids_list, dtype=np.int64),
            "local_audio_logits": np.stack(local_audio_logits_list, axis=0).astype(np.float32),
            "generated_audio_codes": gen_codes_np,
            "codec_input_codes": codec_codes_t.numpy().astype(np.int64),
            "codec_quantizer_latents": q_latents.numpy().astype(np.float32),
            "codec_decoded_waveform": wav_full.numpy().astype(np.float32),
        }

        stream_diff = 0.0
        if streaming_chunk_frames > 0:
            wav_stream = codec_decode_from_latents(q_latents, chunk_frames=streaming_chunk_frames)
            stream_diff = float(torch.max(torch.abs(wav_full - wav_stream)).item())
            arrays["codec_decoded_waveform_streaming"] = wav_stream.numpy().astype(np.float32)

        if roundtrip_encode:
            re_codes = codec_encode_rlfq(q_latents)
            arrays["codec_reencoded_codes"] = re_codes.numpy().astype(np.int64)

    meta: Dict[str, Any] = {
        "mode": "synthetic",
        "seed": int(seed),
        "tts": {
            "variant": "synthetic_v1.5",
            "n_vq": n_vq,
            "hidden_size": hidden,
            "audio_vocab_size": audio_vocab_size,
            "prompt_len": prompt_len,
            "num_frames": num_frames,
            "local_text_head_mode": "binary",
            "local_text_candidate_ids": [slot_token_id, end_token_id],
        },
        "codec": {
            "variant": "synthetic_v2",
            "sample_rate": sample_rate,
            "num_channels": num_channels,
            "downsample_rate": downsample_rate,
            "channel_layout": "interleaved_stereo",
            "num_quantizers": n_vq,
            "streaming_chunk_frames": streaming_chunk_frames,
            "streaming_vs_full_max_abs_diff": stream_diff,
        },
    }
    return arrays, meta


def _export_from_hf_checkpoints(
    *,
    tts_model_dir: Optional[Path],
    codec_model_dir: Optional[Path],
    text: str,
    language: str,
    ref_wav: Optional[Path],
    num_frames: int,
    seed: int,
    device: str,
    streaming_chunk_frames: int,
    roundtrip_encode: bool,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Run deterministic PyTorch forward passes on real local HF checkpoints."""
    torch = _require_torch()
    from transformers import AutoModel, AutoProcessor  # type: ignore

    torch.manual_seed(int(seed))
    dev = torch.device(device)
    arrays: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {
        "mode": "checkpoint",
        "seed": int(seed),
        "device": device,
        "text": text,
        "language": language,
    }

    n_vq = 12
    generated_codes_np: Optional[np.ndarray] = None

    if tts_model_dir is not None:
        tts_dir = Path(tts_model_dir)
        attn_impl = "sdpa"
        tts_model = AutoModel.from_pretrained(
            str(tts_dir),
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation=attn_impl,
            local_transformer_attn_implementation=attn_impl,
        ).to(dev)
        tts_model.eval()
        n_vq = int(tts_model.config.n_vq)

        # Build prompt via official processor when available (falls back to simple token IDs).
        prompt_ids_t = None
        if (tts_dir / "tokenizer.json").is_file() and (tts_dir / "processing_moss_tts.py").is_file():
            try:
                from transformers import AutoTokenizer  # type: ignore

                tok = AutoTokenizer.from_pretrained(str(tts_dir), trust_remote_code=True, local_files_only=True)
                prompt_text = (
                    f"<|im_start|>user\n<user_inst>\n- Reference(s):\nNone\n"
                    f"- Language:\n{language}\n- Text:\n{text}\n</user_inst><|im_end|>\n"
                    f"<|im_start|>assistant\n<|audio_start|>"
                )
                tok_ids = tok.encode(prompt_text, add_special_tokens=False)
                prompt_ids_t = torch.full(
                    (1, len(tok_ids), n_vq + 1),
                    int(tts_model.config.audio_pad_token_id),
                    dtype=torch.long,
                    device=dev,
                )
                prompt_ids_t[0, :, 0] = torch.tensor(tok_ids, dtype=torch.long, device=dev)
            except Exception:
                prompt_ids_t = None

        if prompt_ids_t is None:
            fallback_ids = [
                int(tts_model.config.im_start_token_id),
                int(tts_model.config.audio_start_token_id),
            ]
            prompt_ids_t = torch.full(
                (1, len(fallback_ids), n_vq + 1),
                int(tts_model.config.audio_pad_token_id),
                dtype=torch.long,
                device=dev,
            )
            prompt_ids_t[0, :, 0] = torch.tensor(fallback_ids, dtype=torch.long, device=dev)

        arrays["prompt_input_ids"] = prompt_ids_t[0].detach().cpu().numpy().astype(np.int64)

        h_g_list = []
        local_h_list = []
        local_text_logits_list = []
        local_text_ids_list = []
        local_audio_logits_list = []
        gen_codes_list = []

        with torch.inference_mode():
            cur_ids = prompt_ids_t
            cur_mask = torch.ones(cur_ids.shape[:2], dtype=torch.bool, device=dev)
            past_kv = None
            local_dtype = tts_model.local_transformer.ln_f.weight.dtype

            prompt_embeds = tts_model._build_inputs_embeds(prompt_ids_t)
            arrays["global_inputs_embeds"] = prompt_embeds.float().detach().cpu().numpy()

            cur_model_ids = cur_ids
            for _ in range(num_frames):
                g_emb = tts_model._build_inputs_embeds(cur_model_ids)
                g_out = tts_model.transformer(
                    input_ids=None,
                    past_key_values=past_kv,
                    attention_mask=cur_mask,
                    position_ids=None,
                    inputs_embeds=g_emb,
                    use_cache=True,
                    return_dict=True,
                )
                h_g = g_out.last_hidden_state[:, -1, :]
                h_g_list.append(h_g[0].float().detach().cpu().numpy())

                local_in = tts_model._global_hidden_to_local(h_g).to(dtype=local_dtype)
                local_pref_h, local_kv = tts_model._decode_local_hidden_states_with_cache(local_in.unsqueeze(1))
                cur_h_l = local_pref_h[:, -1, :]

                if tts_model._use_binary_local_text_head() and tts_model.local_text_lm_head is not None:
                    t_logits = tts_model.local_text_lm_head(cur_h_l)
                else:
                    cand = tts_model._local_text_candidate_ids(cur_h_l.device)
                    t_logits = tts_model.text_lm_head(cur_h_l).index_select(dim=-1, index=cand)
                cand_ids = tts_model._local_text_candidate_ids(t_logits.device)
                t_idx = int(torch.argmax(t_logits.float(), dim=-1).item())
                t_tok = int(cand_ids[t_idx].item())
                local_text_logits_list.append(t_logits[0].float().detach().cpu().numpy())
                local_text_ids_list.append(t_tok)

                frame_h_l = [cur_h_l[0].float().detach().cpu().numpy()]
                frame_a_logits = []
                frame_codes = []
                for ch in range(n_vq):
                    a_logits = tts_model.audio_lm_heads[ch](cur_h_l)
                    a_tok = int(torch.argmax(a_logits.float(), dim=-1).item())
                    frame_a_logits.append(a_logits[0].float().detach().cpu().numpy())
                    frame_codes.append(a_tok)
                    if ch + 1 < n_vq:
                        next_l_in = tts_model.audio_embeddings[ch](
                            torch.tensor([a_tok], dtype=torch.long, device=dev)
                        ).to(dtype=local_dtype)
                        next_l_h, local_kv = tts_model._decode_local_hidden_states_with_cache(
                            next_l_in.unsqueeze(1),
                            past_key_values=local_kv,
                        )
                        cur_h_l = next_l_h[:, -1, :]
                        frame_h_l.append(cur_h_l[0].float().detach().cpu().numpy())

                local_h_list.append(np.stack(frame_h_l, axis=0))
                local_audio_logits_list.append(np.stack(frame_a_logits, axis=0))
                gen_codes_list.append(frame_codes)

                next_row = tts_model._build_generation_row(
                    batch_size=1,
                    device=dev,
                    audio_token_ids=torch.tensor([frame_codes], dtype=torch.long, device=dev),
                )
                cur_ids = torch.cat([cur_ids, next_row], dim=1)
                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=torch.bool, device=dev)], dim=1)
                cur_model_ids = next_row
                past_kv = g_out.past_key_values

        generated_codes_np = np.asarray(gen_codes_list, dtype=np.int64)
        arrays["global_hidden_states"] = np.stack(h_g_list, axis=0).astype(np.float32)
        arrays["local_hidden_steps"] = np.stack(local_h_list, axis=0).astype(np.float32)
        arrays["local_text_logits"] = np.stack(local_text_logits_list, axis=0).astype(np.float32)
        arrays["local_text_token_ids"] = np.asarray(local_text_ids_list, dtype=np.int64)
        arrays["local_audio_logits"] = np.stack(local_audio_logits_list, axis=0).astype(np.float32)
        arrays["generated_audio_codes"] = generated_codes_np

        meta["tts"] = {
            "model_name": tts_dir.name,
            "n_vq": n_vq,
            "hidden_size": int(tts_model.config.hidden_size),
            "audio_vocab_size": int(tts_model.config.audio_vocab_size),
            "prompt_len": int(prompt_ids_t.shape[1]),
            "num_frames": num_frames,
            "local_text_head_mode": str(getattr(tts_model.config, "local_text_head_mode", "binary")),
        }

    if codec_model_dir is not None:
        codec_dir = Path(codec_model_dir)
        codec_model = AutoModel.from_pretrained(
            str(codec_dir),
            trust_remote_code=True,
            local_files_only=True,
        ).to(dev)
        codec_model.eval()
        if hasattr(codec_model, "set_attention_implementation"):
            codec_model.set_attention_implementation("sdpa")
        if dev.type == "cpu" and hasattr(codec_model, "set_compute_dtype"):
            codec_model.set_compute_dtype("fp32")

        if generated_codes_np is None:
            gen_rng = np.random.default_rng(int(seed))
            cb_sz = int(codec_model.config.codebook_size)
            generated_codes_np = gen_rng.integers(0, cb_sz, size=(num_frames, n_vq), dtype=np.int64)

        codes_nq_b_t = torch.from_numpy(generated_codes_np.T[:, None, :].copy()).to(dev)
        arrays["codec_input_codes"] = codes_nq_b_t.detach().cpu().numpy().astype(np.int64)

        with torch.inference_mode():
            q_latents = codec_model.quantizer.decode_codes(codes_nq_b_t).float()
            arrays["codec_quantizer_latents"] = q_latents.detach().cpu().numpy().astype(np.float32)

            dec_full = codec_model.decode(codes_nq_b_t, chunk_duration=None)
            wav_full = dec_full.audio.float()
            arrays["codec_decoded_waveform"] = wav_full.detach().cpu().numpy().astype(np.float32)

            stream_diff = 0.0
            if streaming_chunk_frames > 0:
                chunk_dur = float(streaming_chunk_frames) / float(codec_model.config.frame_rate)
                dec_stream = codec_model.decode(codes_nq_b_t, chunk_duration=chunk_dur)
                wav_stream = dec_stream.audio.float()
                stream_diff = float(torch.max(torch.abs(wav_full - wav_stream)).item())
                arrays["codec_decoded_waveform_streaming"] = wav_stream.detach().cpu().numpy().astype(np.float32)

            if ref_wav is not None:
                wav_np, sr = read_wav_f32(ref_wav)
                if wav_np.shape[0] == 1 and int(codec_model.config.number_channels) == 2:
                    wav_np = np.repeat(wav_np, 2, axis=0)
                wav_in = torch.from_numpy(wav_np).unsqueeze(0).to(dev)
                enc_out = codec_model.encode(wav_in, num_quantizers=n_vq)
                arrays["codec_ref_waveform"] = wav_np.astype(np.float32)
                arrays["codec_encoded_codes"] = enc_out.audio_codes.detach().cpu().numpy().astype(np.int64)
                if enc_out.encoder_hidden_states is not None:
                    arrays["codec_encoded_hidden"] = enc_out.encoder_hidden_states.float().detach().cpu().numpy()
            elif roundtrip_encode:
                enc_out = codec_model.encode(wav_full, num_quantizers=n_vq)
                arrays["codec_reencoded_codes"] = enc_out.audio_codes.detach().cpu().numpy().astype(np.int64)

        meta["codec"] = {
            "model_name": codec_dir.name,
            "sample_rate": int(codec_model.config.sampling_rate),
            "num_channels": int(codec_model.config.number_channels),
            "downsample_rate": int(codec_model.config.downsample_rate),
            "num_quantizers": n_vq,
            "streaming_chunk_frames": streaming_chunk_frames,
            "streaming_vs_full_max_abs_diff": stream_diff,
        }

    return arrays, meta


def export_reference_bundle(
    output_dir: Path | str,
    *,
    tts_model_dir: Optional[Path | str] = None,
    codec_model_dir: Optional[Path | str] = None,
    synthetic: bool = False,
    text: str = "Hello from MobiInfer MOSS-TTS reference exporter.",
    language: str = "en",
    ref_wav: Optional[Path | str] = None,
    num_frames: int = 2,
    n_vq: int = 12,
    seed: int = 42,
    device: str = "cpu",
    streaming_chunk_frames: int = 1,
    roundtrip_encode: bool = True,
    write_wav: bool = False,
) -> Dict[str, Any]:
    """Export a deterministic numerical parity bundle (``ref_data.npz`` + ``ref_meta.json``)."""
    if synthetic:
        arrays, meta = _build_mini_synthetic_reference(
            seed=seed,
            num_frames=num_frames,
            n_vq=n_vq,
            streaming_chunk_frames=streaming_chunk_frames,
            roundtrip_encode=roundtrip_encode,
        )
    else:
        if tts_model_dir is None and codec_model_dir is None:
            raise ValueError("Provide --tts-model-dir and/or --codec-model-dir, or pass --synthetic")
        arrays, meta = _export_from_hf_checkpoints(
            tts_model_dir=Path(tts_model_dir) if tts_model_dir is not None else None,
            codec_model_dir=Path(codec_model_dir) if codec_model_dir is not None else None,
            text=text,
            language=language,
            ref_wav=Path(ref_wav) if ref_wav is not None else None,
            num_frames=num_frames,
            seed=seed,
            device=device,
            streaming_chunk_frames=streaming_chunk_frames,
            roundtrip_encode=roundtrip_encode,
        )

    return save_ref_bundle(output_dir, arrays, meta, write_wav=write_wav)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export deterministic PyTorch golden reference tensors for MOSS-TTS / Audio-Tokenizer."
    )
    parser.add_argument("--output-dir", "-o", type=Path, help="Output directory for ref_data.npz and ref_meta.json")
    parser.add_argument("--tts-model-dir", type=Path, help="Local MOSS-TTS checkpoint directory")
    parser.add_argument("--codec-model-dir", type=Path, help="Local MOSS-Audio-Tokenizer checkpoint directory")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic offline mini synthetic reference (no large weights needed)",
    )
    parser.add_argument("--text", default="Hello from MobiInfer MOSS-TTS reference exporter.", help="Input text")
    parser.add_argument("--language", default="en", help="Language tag (e.g. en, zh)")
    parser.add_argument("--ref-wav", type=Path, help="Optional 16-bit PCM reference WAV for encoder parity")
    parser.add_argument("--num-frames", type=int, default=2, help="Number of 12.5 Hz frames to trace (default: 2)")
    parser.add_argument("--n-vq", type=int, default=12, help="RVQ codebook depth in --synthetic mode (default: 12)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--device", default="cpu", help="PyTorch execution device (default: cpu)")
    parser.add_argument(
        "--streaming-chunk-frames",
        type=int,
        default=1,
        help="Chunk size in frames for streaming decode reference (0 disables; default: 1)",
    )
    parser.add_argument(
        "--no-roundtrip-encode",
        action="store_true",
        help="Skip encoder round-trip code export",
    )
    parser.add_argument(
        "--write-wav",
        action="store_true",
        help="Also write 16-bit PCM ref_decoded.wav alongside ref_data.npz",
    )
    parser.add_argument(
        "--validate",
        type=Path,
        metavar="REF_DIR",
        help="Validate an existing reference bundle (pure NumPy, no PyTorch needed)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.validate is not None:
        meta, loaded = load_and_validate_ref_bundle(args.validate)
        print(
            json.dumps(
                {
                    "validated": True,
                    "ref_dir": str(args.validate),
                    "schema_version": meta["schema_version"],
                    "mode": meta.get("mode"),
                    "tensor_count": len(loaded),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.output_dir is None:
        parser.error("--output-dir is required unless --validate is used")

    result = export_reference_bundle(
        args.output_dir,
        tts_model_dir=args.tts_model_dir,
        codec_model_dir=args.codec_model_dir,
        synthetic=args.synthetic,
        text=args.text,
        language=args.language,
        ref_wav=args.ref_wav,
        num_frames=args.num_frames,
        n_vq=args.n_vq,
        seed=args.seed,
        device=args.device,
        streaming_chunk_frames=args.streaming_chunk_frames,
        roundtrip_encode=not args.no_roundtrip_encode,
        write_wav=args.write_wav,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
