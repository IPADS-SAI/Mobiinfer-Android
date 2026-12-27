"""Exact bit-level packers, unpackers, and dequantizers for Hexagon NPU-native nonlinear formats:
  - IQ3_NL_G16 (UE5M3, g=16, 7 bytes/block = 3.50 bpw)
  - IQ2_NL     (FP16,  g=32, 10 bytes/block = 2.50 bpw)
  - IQ2_NL_G16 (UE5M3, g=16, 5 bytes/block = 2.50 bpw)

NumPy helpers work on CPU without PyTorch. Optional PyTorch GPU packers are
defined when ``torch`` is available and match the NumPy packers bit-for-bit.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only environments without PyTorch
    torch = None  # type: ignore[assignment]

KVALUES_IQ3NL = np.array([-107, -67, -38, -12, 12, 38, 67, 107], dtype=np.float32)
KVALUES_IQ2NL = np.array([-99, -30, 30, 99], dtype=np.float32)

UE5M3_MAX_CODE = 0xF7
UE5M3_MAX_VAL = 61440.0


def build_ue5m3_lut_np() -> np.ndarray:
    """Build the 248-entry UE5M3 -> FP32 lookup table matching ggml_ue5m3_to_fp32()."""
    u16 = np.arange(UE5M3_MAX_CODE + 1, dtype=np.uint16) << np.uint16(7)
    return u16.view(np.float16).astype(np.float32)


UE5M3_LUT_NP = build_ue5m3_lut_np()


def fp32_to_ue5m3_np(d: np.ndarray) -> np.ndarray:
    """Exact NumPy match to ggml_fp32_to_ue5m3(float d)."""
    d_arr = np.asarray(d, dtype=np.float32)
    pos = d_arr > 0.0
    d_pos = np.where(pos, d_arr, np.float32(0.0))
    # Clamp before float16 cast so huge values map cleanly to 0xF7 instead of inf.
    d_clamped = np.minimum(d_pos, np.float32(UE5M3_MAX_VAL))
    h = d_clamped.astype(np.float16).view(np.uint16).astype(np.int32)
    q = (h + 0x3F + ((h >> 7) & 1)) >> 7
    q = np.where(pos, q, 0)
    q = np.where((d_arr >= UE5M3_MAX_VAL) | (h >= 0x7B80), UE5M3_MAX_CODE, q)
    return np.clip(q, 0, UE5M3_MAX_CODE).astype(np.uint8)


def pack_iq3_nl_g16(d_u8: np.ndarray, idx_u8: np.ndarray) -> np.ndarray:
    """Pack block_iq3_nl_g16 (7 B/block): 1 B UE5M3 scale + 4 B lo2 + 2 B hi1."""
    assert d_u8.dtype == np.uint8 and idx_u8.dtype == np.uint8
    assert idx_u8.shape[:-1] == d_u8.shape and idx_u8.shape[-1] == 16
    out = np.empty(d_u8.shape + (7,), dtype=np.uint8)
    out[..., 0] = d_u8
    lo2 = idx_u8 & np.uint8(3)
    for g in range(4):
        out[..., 1 + g] = (
            lo2[..., 4 * g + 0]
            | (lo2[..., 4 * g + 1] << np.uint8(2))
            | (lo2[..., 4 * g + 2] << np.uint8(4))
            | (lo2[..., 4 * g + 3] << np.uint8(6))
        )
    hi1 = (idx_u8 >> np.uint8(2)) & np.uint8(1)
    for b in range(2):
        h = np.zeros(d_u8.shape, dtype=np.uint8)
        for bit in range(8):
            h |= hi1[..., 8 * b + bit] << np.uint8(bit)
        out[..., 5 + b] = h
    return out


def unpack_iq3_nl_g16(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack block_iq3_nl_g16 raw bytes [..., 7] -> (d_u8 [...], idx_u8 [..., 16])."""
    assert packed.dtype == np.uint8 and packed.shape[-1] == 7
    base_shape = packed.shape[:-1]
    d_u8 = packed[..., 0].copy()
    idx_u8 = np.empty(base_shape + (16,), dtype=np.uint8)
    for g in range(4):
        byte_v = packed[..., 1 + g]
        for sub in range(4):
            idx_u8[..., 4 * g + sub] = (byte_v >> np.uint8(2 * sub)) & np.uint8(3)
    for b in range(2):
        hi_byte = packed[..., 5 + b]
        for bit in range(8):
            idx_u8[..., 8 * b + bit] |= ((hi_byte >> np.uint8(bit)) & np.uint8(1)) << np.uint8(2)
    return d_u8, idx_u8


def dequant_iq3_nl_g16_np(d_u8: np.ndarray, idx_u8: np.ndarray) -> np.ndarray:
    return UE5M3_LUT_NP[d_u8][..., None] * KVALUES_IQ3NL[idx_u8]


def dequant_iq3_nl_g16_bytes(packed: np.ndarray) -> np.ndarray:
    d_u8, idx_u8 = unpack_iq3_nl_g16(packed)
    return dequant_iq3_nl_g16_np(d_u8, idx_u8)


def pack_iq2_nl(d_f16: np.ndarray, idx_u8: np.ndarray) -> np.ndarray:
    """Pack block_iq2_nl (10 B/block): 2 B FP16 scale + 8 B packed 2-bit indices."""
    assert d_f16.dtype == np.float16 and idx_u8.dtype == np.uint8
    assert idx_u8.shape[:-1] == d_f16.shape and idx_u8.shape[-1] == 32
    out = np.empty(d_f16.shape + (10,), dtype=np.uint8)
    out[..., 0:2] = np.ascontiguousarray(d_f16).view(np.uint8).reshape(d_f16.shape + (2,))
    for g in range(8):
        out[..., 2 + g] = (
            (idx_u8[..., 4 * g + 0] & np.uint8(3))
            | ((idx_u8[..., 4 * g + 1] & np.uint8(3)) << np.uint8(2))
            | ((idx_u8[..., 4 * g + 2] & np.uint8(3)) << np.uint8(4))
            | ((idx_u8[..., 4 * g + 3] & np.uint8(3)) << np.uint8(6))
        )
    return out


def unpack_iq2_nl(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack block_iq2_nl raw bytes [..., 10] -> (d_f16 [...], idx_u8 [..., 32])."""
    assert packed.dtype == np.uint8 and packed.shape[-1] == 10
    base_shape = packed.shape[:-1]
    d_f16 = np.ascontiguousarray(packed[..., 0:2]).view(np.float16).reshape(base_shape)
    idx_u8 = np.empty(base_shape + (32,), dtype=np.uint8)
    for g in range(8):
        byte_v = packed[..., 2 + g]
        for sub in range(4):
            idx_u8[..., 4 * g + sub] = (byte_v >> np.uint8(2 * sub)) & np.uint8(3)
    return d_f16, idx_u8


def dequant_iq2_nl_np(d_f16: np.ndarray, idx_u8: np.ndarray) -> np.ndarray:
    return d_f16.astype(np.float32)[..., None] * KVALUES_IQ2NL[idx_u8]


def dequant_iq2_nl_bytes(packed: np.ndarray) -> np.ndarray:
    d_f16, idx_u8 = unpack_iq2_nl(packed)
    return dequant_iq2_nl_np(d_f16, idx_u8)


def pack_iq2_nl_g16(d_u8: np.ndarray, idx_u8: np.ndarray) -> np.ndarray:
    """Pack block_iq2_nl_g16 (5 B/block): 1 B UE5M3 scale + 4 B packed 2-bit indices."""
    assert d_u8.dtype == np.uint8 and idx_u8.dtype == np.uint8
    assert idx_u8.shape[:-1] == d_u8.shape and idx_u8.shape[-1] == 16
    out = np.empty(d_u8.shape + (5,), dtype=np.uint8)
    out[..., 0] = d_u8
    for g in range(4):
        out[..., 1 + g] = (
            (idx_u8[..., 4 * g + 0] & np.uint8(3))
            | ((idx_u8[..., 4 * g + 1] & np.uint8(3)) << np.uint8(2))
            | ((idx_u8[..., 4 * g + 2] & np.uint8(3)) << np.uint8(4))
            | ((idx_u8[..., 4 * g + 3] & np.uint8(3)) << np.uint8(6))
        )
    return out


def unpack_iq2_nl_g16(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack block_iq2_nl_g16 raw bytes [..., 5] -> (d_u8 [...], idx_u8 [..., 16])."""
    assert packed.dtype == np.uint8 and packed.shape[-1] == 5
    base_shape = packed.shape[:-1]
    d_u8 = packed[..., 0].copy()
    idx_u8 = np.empty(base_shape + (16,), dtype=np.uint8)
    for g in range(4):
        byte_v = packed[..., 1 + g]
        for sub in range(4):
            idx_u8[..., 4 * g + sub] = (byte_v >> np.uint8(2 * sub)) & np.uint8(3)
    return d_u8, idx_u8


def dequant_iq2_nl_g16_np(d_u8: np.ndarray, idx_u8: np.ndarray) -> np.ndarray:
    return UE5M3_LUT_NP[d_u8][..., None] * KVALUES_IQ2NL[idx_u8]


def dequant_iq2_nl_g16_bytes(packed: np.ndarray) -> np.ndarray:
    d_u8, idx_u8 = unpack_iq2_nl_g16(packed)
    return dequant_iq2_nl_g16_np(d_u8, idx_u8)


# ---------------------------------------------------------------------------
# GPU-native vectorized Torch bit packers (bit-exact to NumPy packers above,
# also cuts PCIe D2H bandwidth by 2.4x-3.4x when packing directly on CUDA).
# ---------------------------------------------------------------------------
def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for Torch packer functions")


def fp32_to_ue5m3_torch(d):
    """Exact match to ggml_fp32_to_ue5m3(float d)."""
    _require_torch()
    with torch.no_grad():
        d_pos = torch.where(d > 0.0, d, torch.zeros_like(d))
        h = d_pos.to(torch.float16).view(torch.uint16).to(torch.int32)
        q = (h + 0x3F + ((h >> 7) & 1)) >> 7
        q = torch.where(d > 0.0, q, torch.zeros_like(q))
        q = torch.where((d >= UE5M3_MAX_VAL) | (h >= 0x7B80), torch.full_like(q, UE5M3_MAX_CODE), q)
        return q.clamp(0, UE5M3_MAX_CODE).to(torch.uint8)


def pack_iq3_nl_g16_torch(d_u8, idx_u8):
    _require_torch()
    with torch.no_grad():
        assert d_u8.dtype == torch.uint8 and idx_u8.dtype == torch.uint8
        assert idx_u8.shape[:-1] == d_u8.shape and idx_u8.shape[-1] == 16
        base_shape = d_u8.shape
        out = torch.empty(base_shape + (7,), dtype=torch.uint8, device=d_u8.device)
        out[..., 0] = d_u8
        lo2 = (idx_u8 & 3).reshape(*base_shape, 4, 4)
        out[..., 1:5] = (
            lo2[..., 0]
            | (lo2[..., 1] << 2)
            | (lo2[..., 2] << 4)
            | (lo2[..., 3] << 6)
        )
        hi1 = ((idx_u8 >> 2) & 1).reshape(*base_shape, 2, 8)
        out[..., 5:7] = (
            hi1[..., 0]
            | (hi1[..., 1] << 1)
            | (hi1[..., 2] << 2)
            | (hi1[..., 3] << 3)
            | (hi1[..., 4] << 4)
            | (hi1[..., 5] << 5)
            | (hi1[..., 6] << 6)
            | (hi1[..., 7] << 7)
        )
        return out


def pack_iq2_nl_torch(d_f16, idx_u8):
    _require_torch()
    with torch.no_grad():
        assert d_f16.dtype == torch.float16 and idx_u8.dtype == torch.uint8
        assert idx_u8.shape[:-1] == d_f16.shape and idx_u8.shape[-1] == 32
        base_shape = d_f16.shape
        out = torch.empty(base_shape + (10,), dtype=torch.uint8, device=d_f16.device)
        out[..., 0:2] = d_f16.contiguous().view(torch.uint8).reshape(*base_shape, 2)
        idx4 = (idx_u8 & 3).reshape(*base_shape, 8, 4)
        out[..., 2:10] = (
            idx4[..., 0]
            | (idx4[..., 1] << 2)
            | (idx4[..., 2] << 4)
            | (idx4[..., 3] << 6)
        )
        return out


def pack_iq2_nl_g16_torch(d_u8, idx_u8):
    _require_torch()
    with torch.no_grad():
        assert d_u8.dtype == torch.uint8 and idx_u8.dtype == torch.uint8
        assert idx_u8.shape[:-1] == d_u8.shape and idx_u8.shape[-1] == 16
        base_shape = d_u8.shape
        out = torch.empty(base_shape + (5,), dtype=torch.uint8, device=d_u8.device)
        out[..., 0] = d_u8
        idx4 = (idx_u8 & 3).reshape(*base_shape, 4, 4)
        out[..., 1:5] = (
            idx4[..., 0]
            | (idx4[..., 1] << 2)
            | (idx4[..., 2] << 4)
            | (idx4[..., 3] << 6)
        )
        return out


KVALUES_IQ4NL = np.array([
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
], dtype=np.float32)
KVALUES_IQ5NL = np.array([
    -127, -105, -90, -79, -70, -62, -54, -47, -41, -35, -29, -24, -18, -13, -8, -3,
    3, 8, 13, 18, 24, 29, 35, 41, 47, 54, 62, 70, 79, 90, 105, 127,
], dtype=np.float32)


def pack_iq4_nl_torch(d, idx):
    _require_torch()
    assert d.dtype == torch.float16 and idx.dtype == torch.uint8
    assert idx.shape == d.shape + (32,)
    scale = d.contiguous().view(torch.uint8).reshape(*d.shape, 2)
    return torch.cat((scale, idx[..., :16] | (idx[..., 16:] << 4)), -1)


def pack_iq5_nl_g16_torch(d, idx):
    _require_torch()
    assert d.dtype == idx.dtype == torch.uint8
    assert idx.shape == d.shape + (16,)
    lo = (idx[..., ::2] & 15) | (idx[..., 1::2] << 4)
    shifts = torch.arange(8, device=d.device, dtype=torch.uint8)
    hi = ((idx.reshape(*d.shape, 2, 8) >> 4) << shifts).sum(-1).byte()
    return torch.cat((d[..., None], lo, hi), -1)
