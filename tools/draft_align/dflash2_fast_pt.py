"""Accelerated PyTorch implementation of DFlash2 with cached Q4_0/Q8_0 STE QAT.

Lossless optimizations (mathematically equivalent to the reference forward/backward):
  1. Cached per-step QAT weight buffers refreshed once per optimizer step via
     fused Triton GGML Q4_0/Q8_0 quantization (eliminating redundant per-step
     quantization across micro-batches / grad-accum steps).
  2. Split-KV shared-context GQA attention via torch.nn.functional.scaled_dot_product_attention
     with enable_gqa=True (no k_ctx/v_ctx expansion across K_blk blocks and no
     repeat_interleave across GQA heads).
  3. Shared single-layer torch.compile(dynamic=True) kernel compiled once and
     reused across all 5 transformer layers.
  4. Native packed-batch forward_batched(h_pad, blk_tokens, anc_pad, ...) over
     M sequences simultaneously.
"""

import math
import os
import shutil
import struct
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from triton_q4_0 import fake_q4_0_triton, fake_q8_0_triton, ste_from_cached

N_LAYERS = 5
N_HEAD = 16
N_KV_HEAD = 2
HEAD_DIM = 256
ROPE_DIM = 64
ROPE_BASE = 10000000.0
RMS_EPS = 1e-6
MASK_TOKEN_ID = 248070


def _import_gguf():
    try:
        import gguf
        return gguf
    except ImportError as exc:
        raise ImportError(
            "Python package 'gguf' is required for loading/exporting DFlash2 GGUF files. "
            "Install it from this repository with: pip install -e ./gguf-py"
        ) from exc


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w.to(x.dtype)


def apply_rope_neox_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int = ROPE_DIM) -> torch.Tensor:
    """Partial NeoX RoPE on the leading rope_dim channels of [..., H, D]."""
    x_r = x[..., :rope_dim].float()
    half = rope_dim // 2
    x1, x2 = x_r[..., :half], x_r[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat([y1.to(x.dtype), y2.to(x.dtype), x[..., rope_dim:]], dim=-1)


def _dflash2_layer_body(
    h_ctx: torch.Tensor,        # [M, L, D] bf16
    x: torch.Tensor,            # [M, K_blk, B, D] bf16
    cos_ctx: torch.Tensor,      # [L, 1, 32] fp32
    sin_ctx: torch.Tensor,      # [L, 1, 32] fp32
    cos_blk: torch.Tensor,      # [M, K_blk, B, 1, 32] fp32
    sin_blk: torch.Tensor,      # [M, K_blk, B, 1, 32] fp32
    attn_mask: torch.Tensor,    # [M, 1, K_blk*B, L + K_blk*B] or [M, K_blk, 1, B, L+B] bool
    in_norm: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    post_norm: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Pure-tensor single DFlash2 layer forward pass (friendly to torch.compile)."""
    M, L, D = h_ctx.shape
    _, K_blk, B, _ = x.shape

    h = rms_norm(x, in_norm)  # [M, K_blk, B, D]

    q = F.linear(h, wq).view(M, K_blk, B, N_HEAD, HEAD_DIM)
    k_blk = F.linear(h, wk).view(M, K_blk, B, N_KV_HEAD, HEAD_DIM)
    v_blk = F.linear(h, wv).view(M, K_blk, B, N_KV_HEAD, HEAD_DIM)
    k_ctx = F.linear(h_ctx, wk).view(M, L, N_KV_HEAD, HEAD_DIM)
    v_ctx = F.linear(h_ctx, wv).view(M, L, N_KV_HEAD, HEAD_DIM)

    q = apply_rope_neox_partial(rms_norm(q, q_norm), cos_blk, sin_blk)
    k_blk = apply_rope_neox_partial(rms_norm(k_blk, k_norm), cos_blk, sin_blk)
    k_ctx = apply_rope_neox_partial(rms_norm(k_ctx, k_norm), cos_ctx.unsqueeze(0), sin_ctx.unsqueeze(0))

    # Concatenate context + all blocks along the sequence axis once per sequence
    # and attend with enable_gqa=True (zero k_ctx expansion across K_blk).
    KB = K_blk * B
    q_sdpa = q.reshape(M, KB, N_HEAD, HEAD_DIM).transpose(1, 2)             # [M, 16, KB, 256]
    k_all = torch.cat([k_ctx, k_blk.reshape(M, KB, N_KV_HEAD, HEAD_DIM)], dim=1).transpose(1, 2)
    v_all = torch.cat([v_ctx, v_blk.reshape(M, KB, N_KV_HEAD, HEAD_DIM)], dim=1).transpose(1, 2)

    attn_out = F.scaled_dot_product_attention(
        q_sdpa, k_all, v_all, attn_mask=attn_mask, enable_gqa=True,
    )  # [M, 16, KB, 256]
    attn_out = attn_out.transpose(1, 2).contiguous().view(M, K_blk, B, N_HEAD * HEAD_DIM)
    x = x + F.linear(attn_out, wo)

    h2 = rms_norm(x, post_norm)
    x = x + F.linear(F.silu(F.linear(h2, w_gate)) * F.linear(h2, w_up), w_down)
    return x


class DFlash2LayerFast(nn.Module):
    def __init__(self, tensors: dict, idx: int):
        super().__init__()
        p = f"blk.{idx}."

        def P(name, fp32=False):
            t = tensors[p + name]
            if t.tensor_type.name not in ("F16", "F32"):
                raise ValueError(f"--init-f16 tensor {t.name} must be F16/F32, got {t.tensor_type.name}")
            arr = np.array(t.data, dtype=np.float32)
            return nn.Parameter(torch.from_numpy(arr) if fp32 else torch.from_numpy(arr).to(torch.bfloat16))

        self.in_norm = P("attn_norm.weight", fp32=True)
        self.wq = P("attn_q.weight")
        self.wk = P("attn_k.weight")
        self.wv = P("attn_v.weight")
        self.wo = P("attn_output.weight")
        self.q_norm = P("attn_q_norm.weight", fp32=True)
        self.k_norm = P("attn_k_norm.weight", fp32=True)
        self.post_norm = P("ffn_norm.weight", fp32=True)
        self.w_gate = P("ffn_gate.weight")
        self.w_up = P("ffn_up.weight")
        self.w_down = P("ffn_down.weight")
        self._qbufs = {}

    def init_qat_buffers(self):
        for name in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
            param = getattr(self, name)
            self._qbufs[name] = torch.empty(param.shape, device=param.device, dtype=torch.bfloat16)

    @torch.no_grad()
    def refresh_qat_cache(self, qat_trunk: bool):
        for name in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
            param = getattr(self, name)
            buf = self._qbufs[name]
            if qat_trunk:
                fake_q4_0_triton(param.data, out_bf16=True, out=buf)
            else:
                buf.copy_(param.data)

    def get_weights(self, use_grad: bool):
        if use_grad:
            return tuple(
                ste_from_cached(getattr(self, n), self._qbufs[n])
                for n in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")
            )
        return tuple(self._qbufs[n] for n in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"))


class DFlash2FullModelFast(nn.Module):
    def __init__(self, gguf_path: str):
        super().__init__()
        gguf = _import_gguf()
        self.gguf_path = gguf_path
        reader = gguf.GGUFReader(gguf_path)
        tensors = {t.name: t for t in reader.tensors}

        def P(name, fp32=False):
            t = tensors[name]
            if t.tensor_type.name not in ("F16", "F32"):
                raise ValueError(f"--init-f16 tensor {t.name} must be F16/F32, got {t.tensor_type.name}")
            arr = np.array(t.data, dtype=np.float32)
            return nn.Parameter(torch.from_numpy(arr) if fp32 else torch.from_numpy(arr).to(torch.bfloat16))

        self.fc = P("fc.weight")
        self.enc_norm = P("enc.output_norm.weight", fp32=True)
        self.layers = nn.ModuleList([DFlash2LayerFast(tensors, i) for i in range(N_LAYERS)])
        self.output_norm = P("output_norm.weight", fp32=True)
        self.selector_hidden = P("selector_hidden.weight")
        self.selector_predecessor = P("selector_predecessor.weight")
        self.selector_successor = P("selector_successor.weight")

        inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32) / ROPE_DIM))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("pos_arange", torch.arange(8192, dtype=torch.long), persistent=False)
        self._fc_qbuf = None
        self._sel_hid_qbuf = None
        self._layer_fn = _dflash2_layer_body
        self._rope_cache = {}
        self._tri_cache = {}

    def init_qat_buffers(self):
        self._fc_qbuf = torch.empty(self.fc.shape, device=self.fc.device, dtype=torch.bfloat16)
        self._sel_hid_qbuf = torch.empty(self.selector_hidden.shape, device=self.selector_hidden.device, dtype=torch.bfloat16)
        for layer in self.layers:
            layer.init_qat_buffers()

    def enable_compile(self, mode: str = "default"):
        """Compile the shared single-layer body once (reused across all 5 layers)."""
        self._layer_fn = torch.compile(_dflash2_layer_body, dynamic=True, mode=mode)

    @torch.no_grad()
    def refresh_qat_cache(self, qat_trunk: bool = True, qat_sel_mode: str = "q4_0"):
        if self._fc_qbuf is None:
            self.init_qat_buffers()
        if qat_trunk:
            fake_q4_0_triton(self.fc.data, out_bf16=True, out=self._fc_qbuf)
        else:
            self._fc_qbuf.copy_(self.fc.data)
        if qat_sel_mode == "q4_0":
            fake_q4_0_triton(self.selector_hidden.data, out_bf16=True, out=self._sel_hid_qbuf)
        elif qat_sel_mode == "q8_0":
            fake_q8_0_triton(self.selector_hidden.data, out_bf16=True, out=self._sel_hid_qbuf)
        else:
            self._sel_hid_qbuf.copy_(self.selector_hidden.data)
        for layer in self.layers:
            layer.refresh_qat_cache(qat_trunk=qat_trunk)

    def get_sel_hidden_w(self, use_grad: bool = True) -> torch.Tensor:
        if self._sel_hid_qbuf is None:
            return self.selector_hidden
        return ste_from_cached(self.selector_hidden, self._sel_hid_qbuf) if use_grad else self._sel_hid_qbuf

    def _get_rope_table(self, max_pos: int):
        dev = self.inv_freq.device
        cached = self._rope_cache.get(dev)
        if cached is None or cached[0].shape[0] < max_pos:
            sz = max(4096, ((max_pos + 511) // 512) * 512)
            pos = torch.arange(sz, device=dev, dtype=torch.float32)
            ang = torch.outer(pos, self.inv_freq)
            cached = (torch.cos(ang), torch.sin(ang))
            self._rope_cache[dev] = cached
        return cached

    def _get_pos_arange(self, min_len: int) -> torch.Tensor:
        if self.pos_arange.numel() < min_len:
            sz = max(8192, ((min_len + 511) // 512) * 512)
            self.pos_arange = torch.arange(sz, device=self.pos_arange.device, dtype=torch.long)
        return self.pos_arange

    def _build_split_mask(self, anc_pad: torch.Tensor, L: int, B: int, causal: bool) -> torch.Tensor:
        """Build [M, 1, K_blk*B, L + K_blk*B] boolean attention mask for SDPA."""
        M, K_blk = anc_pad.shape
        dev = anc_pad.device
        KB = K_blk * B

        # Context half: token (m, k, b) attends to context j < anc_pad[m, k]
        j_ctx = self._get_pos_arange(L)[:L].view(1, 1, L)             # [1, 1, L]
        ctx_ok = j_ctx < anc_pad.unsqueeze(-1)                        # [M, K_blk, L]
        ctx_mask = ctx_ok.unsqueeze(2).expand(M, K_blk, B, L).reshape(M, KB, L)

        # Intra-block half: block-diagonal across K_blk blocks (causal or bidirectional within each block)
        key = (dev, K_blk, B, causal)
        blk_mask = self._tri_cache.get(key)
        if blk_mask is None:
            blk_id = torch.arange(K_blk, device=dev).repeat_interleave(B)  # [KB]
            same_blk = blk_id.unsqueeze(1) == blk_id.unsqueeze(0)          # [KB, KB]
            if causal:
                in_pos = torch.arange(B, device=dev).repeat(K_blk)         # [KB]
                same_blk = same_blk & (in_pos.unsqueeze(0) <= in_pos.unsqueeze(1))
            blk_mask = same_blk.unsqueeze(0)                               # [1, KB, KB]
            self._tri_cache[key] = blk_mask

        full_mask = torch.cat([ctx_mask, blk_mask.expand(M, KB, KB)], dim=-1)  # [M, KB, L+KB]
        return full_mask.unsqueeze(1)                                          # [M, 1, KB, L+KB]

    def forward_batched(
        self,
        h_pad: torch.Tensor,       # [M, L, 10240] bf16
        blk_tokens: torch.Tensor,  # [M, K_blk, B] long
        anc_pad: torch.Tensor,     # [M, K_blk] long
        tok_embd: torch.Tensor,    # [V, 2048] bf16
        block_size: int = 6,
        causal: bool = True,
    ) -> torch.Tensor:
        """Packed multi-sequence forward pass returning [M, K_blk, B, 2048] post-norm hidden states."""
        M, L, _ = h_pad.shape
        _, K_blk, B = blk_tokens.shape
        assert B == block_size
        use_grad = torch.is_grad_enabled()

        if self._fc_qbuf is None:
            w_fc = self.fc
        else:
            w_fc = ste_from_cached(self.fc, self._fc_qbuf) if use_grad else self._fc_qbuf
        h_ctx = rms_norm(F.linear(h_pad, w_fc), self.enc_norm)  # [M, L, 2048]
        x = F.embedding(blk_tokens, tok_embd)                   # [M, K_blk, B, 2048]

        max_pos = max(L, int(anc_pad.max().item()) + B) + 4
        cos_tbl, sin_tbl = self._get_rope_table(max_pos)
        cos_ctx = cos_tbl[:L].unsqueeze(1)                      # [L, 1, 32]
        sin_ctx = sin_tbl[:L].unsqueeze(1)
        pos_blk = anc_pad.unsqueeze(-1) + self._get_pos_arange(B)[:B].view(1, 1, B)  # [M, K_blk, B]
        cos_blk = cos_tbl[pos_blk].unsqueeze(-2)                # [M, K_blk, B, 1, 32]
        sin_blk = sin_tbl[pos_blk].unsqueeze(-2)

        attn_mask = self._build_split_mask(anc_pad, L, B, causal)

        for layer in self.layers:
            wq, wk, wv, wo, w_gate, w_up, w_down = layer.get_weights(use_grad)
            x = self._layer_fn(
                h_ctx, x, cos_ctx, sin_ctx, cos_blk, sin_blk, attn_mask,
                layer.in_norm, wq, wk, wv, wo, layer.q_norm, layer.k_norm,
                layer.post_norm, w_gate, w_up, w_down,
            )

        return rms_norm(x, self.output_norm)

    def forward_blocks(self, h_target, blk_tokens, anchors, tok_embd, block_size=6, causal=True):
        """Single-sequence compatibility wrapper around forward_batched."""
        out = self.forward_batched(
            h_target.unsqueeze(0),
            blk_tokens.unsqueeze(0),
            anchors.unsqueeze(0),
            tok_embd,
            block_size=block_size,
            causal=causal,
        )
        return out.squeeze(0)

    def export_to_gguf(self, out_path: str, causal: bool = True):
        gguf = _import_gguf()
        shutil.copy2(self.gguf_path, out_path)
        reader = gguf.GGUFReader(out_path)
        t_map = {t.name: t for t in reader.tensors}

        def write_t(name, tensor):
            t = t_map[name]
            dt = np.float16 if t.tensor_type.name == "F16" else np.float32
            arr = tensor.detach().cpu().float().numpy().astype(dt)
            if arr.shape != tuple(t.data.shape):
                arr = arr.reshape(tuple(t.data.shape))
            raw = arr.tobytes()
            assert len(raw) == t.n_bytes, f"{name}: {len(raw)} vs {t.n_bytes}"
            f.seek(t.data_offset)
            f.write(raw)

        with open(out_path, "r+b") as f:
            write_t("fc.weight", self.fc)
            write_t("enc.output_norm.weight", self.enc_norm)
            write_t("output_norm.weight", self.output_norm)
            write_t("selector_hidden.weight", self.selector_hidden)
            write_t("selector_predecessor.weight", self.selector_predecessor)
            write_t("selector_successor.weight", self.selector_successor)
            for i, layer in enumerate(self.layers):
                p = f"blk.{i}."
                write_t(p + "attn_norm.weight", layer.in_norm)
                write_t(p + "attn_q.weight", layer.wq)
                write_t(p + "attn_k.weight", layer.wk)
                write_t(p + "attn_v.weight", layer.wv)
                write_t(p + "attn_output.weight", layer.wo)
                write_t(p + "attn_q_norm.weight", layer.q_norm)
                write_t(p + "attn_k_norm.weight", layer.k_norm)
                write_t(p + "ffn_norm.weight", layer.post_norm)
                write_t(p + "ffn_gate.weight", layer.w_gate)
                write_t(p + "ffn_up.weight", layer.w_up)
                write_t(p + "ffn_down.weight", layer.w_down)
            # Patch dflash.attention.causal (or legacy dflash.causal) BOOL flag in-place when present
            for causal_key in ("dflash.attention.causal", "dflash.causal"):
                if causal_key in reader.fields:
                    fld = reader.fields[causal_key]
                    if fld.types != [gguf.GGUFValueType.BOOL]:
                        raise ValueError(
                            f"Expected GGUF BOOL for {causal_key!r}, got {fld.types!r}"
                        )
                    base_addr = reader.data.__array_interface__["data"][0]
                    val_addr = fld.parts[fld.data[0]].__array_interface__["data"][0]
                    f.seek(val_addr - base_addr)
                    f.write(struct.pack("<B", 1 if causal else 0))
                    break
