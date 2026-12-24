"""Fused Triton GGML Q4_0 / Q8_0 fake quantization with pure-PyTorch fallback.

Implements the GGML Q4_0 (QK4_0=32, FP16 scale, signed max-abs convention) and
Q8_0 (QK8_0=32, FP16 scale, round-to-nearest-even) block quantization schemes.
The fused Triton kernels match the PyTorch reference implementations bit-for-bit.

When Triton and CUDA are available, executes in a single fused GPU kernel
(~90x faster than Python reshape/argmax loops). On CPU-only hosts or systems
without Triton, transparently falls back to the PyTorch reference kernels.
"""

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def fake_q4_0_ref(w: torch.Tensor, out_bf16: bool = True, out: torch.Tensor = None) -> torch.Tensor:
    """Bit-exact PyTorch reference matching GGML quantize_row_q4_0_ref (QK4_0=32)."""
    assert w.shape[-1] % 32 == 0, f"Last dim must be a multiple of 32, got {w.shape}"
    orig_shape = w.shape
    x = w.detach().float().reshape(-1, 32)
    idx = x.abs().argmax(dim=-1, keepdim=True)
    max_val = x.gather(-1, idx)
    d = (max_val / -8.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    q = torch.trunc(x * inv_d + 8.5).clamp_(0.0, 15.0)
    y = ((q - 8.0) * d).reshape(orig_shape)
    dst_dtype = torch.bfloat16 if out_bf16 else w.dtype
    if out is not None:
        out.copy_(y.to(dst_dtype))
        return out
    return y.to(dst_dtype)


def fake_q8_0_ref(w: torch.Tensor, out_bf16: bool = True, out: torch.Tensor = None) -> torch.Tensor:
    """Bit-exact PyTorch reference matching GGML quantize_row_q8_0_ref (QK8_0=32)."""
    assert w.shape[-1] % 32 == 0, f"Last dim must be a multiple of 32, got {w.shape}"
    orig_shape = w.shape
    x = w.detach().float().reshape(-1, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    d = (amax / 127.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(x * inv_d).clamp_(-127.0, 127.0)
    y = (q * d).reshape(orig_shape)
    dst_dtype = torch.bfloat16 if out_bf16 else w.dtype
    if out is not None:
        out.copy_(y.to(dst_dtype))
        return out
    return y.to(dst_dtype)


if HAS_TRITON:
    @triton.jit
    def _fake_q4_0_kernel(x_ptr, y_ptr, n_blocks, BLOCK_ROWS: tl.constexpr):
        pid = tl.program_id(0)
        row_offsets = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        col_offsets = tl.arange(0, 32)
        mask = row_offsets[:, None] < n_blocks
        ptrs = row_offsets[:, None] * 32 + col_offsets[None, :]

        x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        max_ax = tl.max(ax, axis=1)  # [BLOCK_ROWS]

        # GGML tie-breaking: first index achieving max(|x|) sets the sign of max_val.
        is_max = ax == max_ax[:, None]
        first_idx = tl.min(tl.where(is_max, col_offsets[None, :], 32), axis=1)
        max_val = tl.sum(tl.where(col_offsets[None, :] == first_idx[:, None], x, 0.0), axis=1)

        d = (max_val / -8.0).to(tl.float16).to(tl.float32)
        inv_d = tl.where(d != 0.0, 1.0 / d, 0.0)

        v = x * inv_d[:, None] + 8.5
        q = tl.where(v >= 0.0, tl.floor(v), tl.ceil(v))
        q = tl.minimum(tl.maximum(q, 0.0), 15.0)
        y = (q - 8.0) * d[:, None]

        tl.store(y_ptr + ptrs, y, mask=mask)

    @triton.jit
    def _fake_q8_0_kernel(x_ptr, y_ptr, n_blocks, BLOCK_ROWS: tl.constexpr):
        pid = tl.program_id(0)
        row_offsets = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        col_offsets = tl.arange(0, 32)
        mask = row_offsets[:, None] < n_blocks
        ptrs = row_offsets[:, None] * 32 + col_offsets[None, :]

        x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        d = (amax / 127.0).to(tl.float16).to(tl.float32)
        inv_d = tl.where(d != 0.0, 1.0 / d, 0.0)

        v = x * inv_d[:, None]
        # Match PyTorch torch.round (round-to-nearest-even) via PTX rint.rn.f32
        q = tl.extra.cuda.libdevice.rint(v)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        y = q * d[:, None]

        tl.store(y_ptr + ptrs, y, mask=mask)


def fake_q4_0_triton(w: torch.Tensor, out_bf16: bool = True, out: torch.Tensor = None) -> torch.Tensor:
    """Fused Triton Q4_0 fake-quantization (falls back to bit-exact CPU/PyTorch ref)."""
    assert w.shape[-1] % 32 == 0, f"Last dim must be a multiple of 32, got {w.shape}"
    if not HAS_TRITON or not w.is_cuda:
        return fake_q4_0_ref(w, out_bf16=out_bf16, out=out)

    x = w.detach().contiguous()
    n_blocks = x.numel() // 32
    dst_dtype = torch.bfloat16 if out_bf16 else x.dtype
    if out is None:
        y = torch.empty_like(x, dtype=dst_dtype)
    else:
        y = out
        assert y.is_contiguous() and y.shape == x.shape
    BLOCK_ROWS = 32
    grid = ((n_blocks + BLOCK_ROWS - 1) // BLOCK_ROWS,)
    _fake_q4_0_kernel[grid](x, y, n_blocks, BLOCK_ROWS=BLOCK_ROWS, num_warps=4)
    return y


def fake_q8_0_triton(w: torch.Tensor, out_bf16: bool = True, out: torch.Tensor = None) -> torch.Tensor:
    """Fused Triton Q8_0 fake-quantization (falls back to bit-exact CPU/PyTorch ref)."""
    assert w.shape[-1] % 32 == 0, f"Last dim must be a multiple of 32, got {w.shape}"
    if not HAS_TRITON or not w.is_cuda:
        return fake_q8_0_ref(w, out_bf16=out_bf16, out=out)

    x = w.detach().contiguous()
    n_blocks = x.numel() // 32
    dst_dtype = torch.bfloat16 if out_bf16 else x.dtype
    if out is None:
        y = torch.empty_like(x, dtype=dst_dtype)
    else:
        y = out
        assert y.is_contiguous() and y.shape == x.shape
    BLOCK_ROWS = 32
    grid = ((n_blocks + BLOCK_ROWS - 1) // BLOCK_ROWS,)
    _fake_q8_0_kernel[grid](x, y, n_blocks, BLOCK_ROWS=BLOCK_ROWS, num_warps=4)
    return y


class _CachedSTE(torch.autograd.Function):
    """Straight-through estimator using a precomputed quantized weight buffer.

    Zero allocations in forward (returns cached_q directly) and zero extra math
    in backward (passes grad_output straight through to full-precision master w).
    """

    @staticmethod
    def forward(ctx, w: torch.Tensor, cached_q: torch.Tensor) -> torch.Tensor:
        return cached_q

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def ste_from_cached(w: torch.Tensor, cached_q: torch.Tensor) -> torch.Tensor:
    return _CachedSTE.apply(w, cached_q)


class _OnTheFlyQ4STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, out_bf16: bool) -> torch.Tensor:
        return fake_q4_0_triton(w, out_bf16=out_bf16)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class _OnTheFlyQ8STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, out_bf16: bool) -> torch.Tensor:
        return fake_q8_0_triton(w, out_bf16=out_bf16)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def ste_q4_0_fast(w: torch.Tensor, enabled: bool = True, out_bf16: bool = False) -> torch.Tensor:
    if not enabled:
        return w
    return _OnTheFlyQ4STE.apply(w, out_bf16)


def ste_q8_0_fast(w: torch.Tensor, enabled: bool = True, out_bf16: bool = False) -> torch.Tensor:
    if not enabled:
        return w
    return _OnTheFlyQ8STE.apply(w, out_bf16)
