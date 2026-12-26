#!/usr/bin/env python3
"""CPU-only unit tests for tools/moe/ptq/nl_packers.py and tools/moe/ptq/gguf_io.py."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PTQ_DIR = Path(__file__).resolve().parent
if str(PTQ_DIR) not in sys.path:
    sys.path.insert(0, str(PTQ_DIR))

import gguf_io  # noqa: E402
import nl_packers  # noqa: E402


def _write_gguf_string(buf: bytearray, text: str) -> None:
    raw = text.encode("utf-8")
    buf.extend(struct.pack("<Q", len(raw)))
    buf.extend(raw)


def _write_synthetic_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], int]],
    *,
    alignment: int = 64,
    version: int = 3,
    magic: bytes = b"GGUF",
) -> int:
    """Write a minimal valid GGUF v2/v3 header + zero-filled tensor payloads."""
    buf = bytearray()
    buf.extend(magic)
    buf.extend(struct.pack("<I", version))
    buf.extend(struct.pack("<Q", len(tensors)))
    # 3 KV entries: alignment (u32), arch (str), dummy array (u32[3])
    buf.extend(struct.pack("<Q", 3))

    _write_gguf_string(buf, "general.alignment")
    buf.extend(struct.pack("<II", 4, alignment))

    _write_gguf_string(buf, "general.architecture")
    buf.extend(struct.pack("<I", 8))
    _write_gguf_string(buf, "qwen4exp")

    _write_gguf_string(buf, "test.u32_array")
    buf.extend(struct.pack("<IIQ", 9, 4, 3))
    buf.extend(struct.pack("<III", 11, 22, 33))

    rel_offset = 0
    tensor_sizes: list[int] = []
    for name, dims, gtype in tensors:
        _write_gguf_string(buf, name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, rel_offset))
        bs, ts = gguf_io.GGML_TYPE_SIZES[gtype]
        ne = 1
        for d in dims:
            ne *= d
        nbytes = (ne // bs) * ts
        tensor_sizes.append(nbytes)
        rel_offset = ((rel_offset + nbytes) + alignment - 1) // alignment * alignment

    data_offset = (len(buf) + alignment - 1) // alignment * alignment
    buf.extend(b"\x00" * (data_offset - len(buf)))
    buf.extend(b"\x00" * rel_offset)
    path.write_bytes(bytes(buf))
    return data_offset


class TestUE5M3(unittest.TestCase):
    def test_ue5m3_lut_properties(self) -> None:
        lut = nl_packers.UE5M3_LUT_NP
        self.assertEqual(lut.shape, (248,))
        self.assertEqual(lut.dtype, np.float32)
        self.assertEqual(float(lut[0]), 0.0)
        self.assertEqual(float(lut[0xF7]), 61440.0)
        self.assertTrue(np.all(np.isfinite(lut)))
        self.assertTrue(np.all(np.diff(lut) > 0.0))

    def test_fp32_to_ue5m3_roundtrip_and_edges(self) -> None:
        codes = np.arange(248, dtype=np.uint8)
        decoded = nl_packers.UE5M3_LUT_NP[codes]
        reencoded = nl_packers.fp32_to_ue5m3_np(decoded)
        np.testing.assert_array_equal(reencoded, codes)

        edge_vals = np.array([-10.0, -1e-6, 0.0, np.nan, 61440.0, 1e9, np.inf], dtype=np.float32)
        edge_codes = nl_packers.fp32_to_ue5m3_np(edge_vals)
        np.testing.assert_array_equal(
            edge_codes,
            np.array([0, 0, 0, 0, 0xF7, 0xF7, 0xF7], dtype=np.uint8),
        )


class TestNLPackers(unittest.TestCase):
    def test_iq2_nl_block_size_layout_and_roundtrip(self) -> None:
        rng = np.random.default_rng(101)
        shape = (3, 5, 7)
        d_f16 = rng.uniform(0.0, 0.5, size=shape).astype(np.float16)
        idx = rng.integers(0, 4, size=shape + (32,), dtype=np.uint8)

        packed = nl_packers.pack_iq2_nl(d_f16, idx)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed.shape, shape + (10,))

        # Verify bit-level layout of a single block
        d_one = np.array([0.25], dtype=np.float16)
        idx_one = np.arange(32, dtype=np.uint8).reshape(1, 32) % np.uint8(4)
        p_one = nl_packers.pack_iq2_nl(d_one, idx_one)
        np.testing.assert_array_equal(p_one[0, 0:2], d_one.view(np.uint8))
        # Each byte packs [0, 1, 2, 3] as 0 | (1<<2) | (2<<4) | (3<<6) = 0xE4
        np.testing.assert_array_equal(p_one[0, 2:10], np.full(8, 0xE4, dtype=np.uint8))

        d_out, idx_out = nl_packers.unpack_iq2_nl(packed)
        np.testing.assert_array_equal(d_out, d_f16)
        np.testing.assert_array_equal(idx_out, idx)

        dq_ref = nl_packers.dequant_iq2_nl_np(d_f16, idx)
        dq_bytes = nl_packers.dequant_iq2_nl_bytes(packed)
        np.testing.assert_array_equal(dq_bytes, dq_ref)

    def test_iq2_nl_g16_block_size_layout_and_roundtrip(self) -> None:
        rng = np.random.default_rng(202)
        shape = (4, 6, 8)
        d_u8 = rng.integers(0, 248, size=shape, dtype=np.uint8)
        idx = rng.integers(0, 4, size=shape + (16,), dtype=np.uint8)

        packed = nl_packers.pack_iq2_nl_g16(d_u8, idx)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed.shape, shape + (5,))

        # Edge scales: 0 and 0xF7
        d_edge = np.array([0, 0xF7], dtype=np.uint8)
        idx_edge = np.tile(np.arange(16, dtype=np.uint8) % np.uint8(4), (2, 1))
        p_edge = nl_packers.pack_iq2_nl_g16(d_edge, idx_edge)
        self.assertEqual(int(p_edge[0, 0]), 0)
        self.assertEqual(int(p_edge[1, 0]), 0xF7)
        np.testing.assert_array_equal(p_edge[1, 1:5], np.full(4, 0xE4, dtype=np.uint8))

        d_out, idx_out = nl_packers.unpack_iq2_nl_g16(packed)
        np.testing.assert_array_equal(d_out, d_u8)
        np.testing.assert_array_equal(idx_out, idx)

        dq_ref = nl_packers.dequant_iq2_nl_g16_np(d_u8, idx)
        dq_bytes = nl_packers.dequant_iq2_nl_g16_bytes(packed)
        np.testing.assert_array_equal(dq_bytes, dq_ref)
        # Zero scale must dequantize to exact zeros
        np.testing.assert_array_equal(nl_packers.dequant_iq2_nl_g16_bytes(p_edge[0:1]), np.zeros((1, 16), dtype=np.float32))

    def test_iq3_nl_g16_block_size_layout_and_roundtrip(self) -> None:
        rng = np.random.default_rng(303)
        shape = (2, 5, 9)
        d_u8 = rng.integers(0, 248, size=shape, dtype=np.uint8)
        idx = rng.integers(0, 8, size=shape + (16,), dtype=np.uint8)

        packed = nl_packers.pack_iq3_nl_g16(d_u8, idx)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed.shape, shape + (7,))

        # Verify bit-level layout on indices [0..7, 7..0]
        d_one = np.array([0x5A], dtype=np.uint8)
        idx_one = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0]], dtype=np.uint8)
        p_one = nl_packers.pack_iq3_nl_g16(d_one, idx_one)
        self.assertEqual(int(p_one[0, 0]), 0x5A)
        # lo2 bytes: [0,1,2,3]=0xE4, [0,1,2,3]=0xE4, [3,2,1,0]=0x1B, [3,2,1,0]=0x1B
        np.testing.assert_array_equal(p_one[0, 1:5], np.array([0xE4, 0xE4, 0x1B, 0x1B], dtype=np.uint8))
        # hi1 bytes: bits [0,0,0,0,1,1,1,1] = 0xF0, bits [1,1,1,1,0,0,0,0] = 0x0F
        np.testing.assert_array_equal(p_one[0, 5:7], np.array([0xF0, 0x0F], dtype=np.uint8))

        d_out, idx_out = nl_packers.unpack_iq3_nl_g16(packed)
        np.testing.assert_array_equal(d_out, d_u8)
        np.testing.assert_array_equal(idx_out, idx)

        dq_ref = nl_packers.dequant_iq3_nl_g16_np(d_u8, idx)
        dq_bytes = nl_packers.dequant_iq3_nl_g16_bytes(packed)
        np.testing.assert_array_equal(dq_bytes, dq_ref)

    @unittest.skipIf(nl_packers.torch is None, "PyTorch not installed")
    def test_torch_packers_match_numpy_bit_exact(self) -> None:
        torch = nl_packers.torch
        rng = np.random.default_rng(404)
        d_u8 = rng.integers(0, 248, size=(3, 4), dtype=np.uint8)
        idx2_g16 = rng.integers(0, 4, size=(3, 4, 16), dtype=np.uint8)
        idx3_g16 = rng.integers(0, 8, size=(3, 4, 16), dtype=np.uint8)
        d_f16 = rng.uniform(0.0, 1.0, size=(3, 4)).astype(np.float16)
        idx2 = rng.integers(0, 4, size=(3, 4, 32), dtype=np.uint8)

        np.testing.assert_array_equal(
            nl_packers.pack_iq2_nl_g16_torch(torch.from_numpy(d_u8), torch.from_numpy(idx2_g16)).numpy(),
            nl_packers.pack_iq2_nl_g16(d_u8, idx2_g16),
        )
        np.testing.assert_array_equal(
            nl_packers.pack_iq3_nl_g16_torch(torch.from_numpy(d_u8), torch.from_numpy(idx3_g16)).numpy(),
            nl_packers.pack_iq3_nl_g16(d_u8, idx3_g16),
        )
        np.testing.assert_array_equal(
            nl_packers.pack_iq2_nl_torch(torch.from_numpy(d_f16), torch.from_numpy(idx2)).numpy(),
            nl_packers.pack_iq2_nl(d_f16, idx2),
        )
        vals = np.array([-1.0, 0.0, 1e-4, 0.1234, 12.5, 61440.0, 1e6], dtype=np.float32)
        np.testing.assert_array_equal(
            nl_packers.fp32_to_ue5m3_torch(torch.from_numpy(vals)).numpy(),
            nl_packers.fp32_to_ue5m3_np(vals),
        )


class TestGGUFIO(unittest.TestCase):
    def test_parse_gguf_and_npu_type_byte_sizes(self) -> None:
        # Mirrors ggml/include/ggml.h enum IDs and exact block sizes
        tensor_specs = [
            ("token_embd.weight", (64, 16), 20),          # IQ4_NL     (32, 18) -> 576 B
            ("output.weight", (64, 16), 47),              # IQ5_NL_G16 (16, 11) -> 704 B
            ("blk.0.ffn_gate_exps.weight", (64, 8, 2), 45),  # IQ2_NL_G16 (16, 5)  -> 320 B
            ("blk.0.ffn_up_exps.weight", (64, 8, 2), 46),    # IQ3_NL_G16 (16, 7)  -> 448 B
            ("blk.0.ffn_down_exps.weight", (64, 8, 2), 43),  # IQ2_NL     (32, 10) -> 320 B
            ("blk.1.ffn_gate_exps.weight", (64, 8, 2), 44),  # IQ3_NL     (32, 14) -> 448 B
            ("blk.0.attn_norm.weight", (64,), 1),            # F16        (1, 2)   -> 128 B
        ]
        expected_bytes = {
            "token_embd.weight": 576,
            "output.weight": 704,
            "blk.0.ffn_gate_exps.weight": 320,
            "blk.0.ffn_up_exps.weight": 448,
            "blk.0.ffn_down_exps.weight": 320,
            "blk.1.ffn_gate_exps.weight": 448,
            "blk.0.attn_norm.weight": 128,
        }
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "synthetic.gguf"
            expected_doff = _write_synthetic_gguf(gguf_path, tensor_specs, alignment=64)
            doff, tensors = gguf_io.parse_gguf(gguf_path)

            self.assertEqual(doff, expected_doff)
            self.assertEqual(doff % 64, 0)
            self.assertEqual(len(tensors), len(tensor_specs))

            for name, dims, gtype in tensor_specs:
                ti = tensors[name]
                self.assertEqual(ti.dims, dims)
                self.assertEqual(ti.ggml_type, gtype)
                self.assertEqual(ti.n_bytes(), expected_bytes[name])
                self.assertEqual(ti.abs_offset, doff + ti.rel_offset)

    def test_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_magic = Path(td) / "bad_magic.gguf"
            _write_synthetic_gguf(bad_magic, [("t", (16,), 0)], magic=b"NOPE")
            with self.assertRaises(ValueError):
                gguf_io.parse_gguf(bad_magic)

            bad_ver = Path(td) / "bad_ver.gguf"
            _write_synthetic_gguf(bad_ver, [("t", (16,), 0)], version=99)
            with self.assertRaises(ValueError):
                gguf_io.parse_gguf(bad_ver)

        bad_type = gguf_io.TensorInfo("x", (64,), 999, 0, 0)
        with self.assertRaises(KeyError):
            bad_type.n_bytes()

        bad_align = gguf_io.TensorInfo("x", (24,), 46, 0, 0)  # IQ3_NL_G16 requires ne[0] % 16 == 0
        with self.assertRaises(ValueError):
            bad_align.n_bytes()


if __name__ == "__main__":
    unittest.main()
