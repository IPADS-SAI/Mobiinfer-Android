#!/usr/bin/env python3
"""Unit tests for pack_hexagon.py (--compact-q3k + IEEE CRC32 + Q2_0) and convert_gguf_hexagon.py."""
from __future__ import annotations

import ctypes as C
import json
import os
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

TOOLS_MOE_DIR = Path(__file__).resolve().parent
LLAMA_ROOT = TOOLS_MOE_DIR.parents[1]
sys.path.insert(0, str(TOOLS_MOE_DIR))
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import convert_gguf_hexagon  # noqa: E402
import experts as experts_tool  # noqa: E402
import pack_hexagon  # noqa: E402
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES, GGUFReader, GGUFWriter  # noqa: E402


def _find_host_pack_lib_dir() -> Path | None:
    env_dir = os.environ.get("MOBI_HOST_PACK_LIB_DIR")
    if env_dir:
        p = Path(env_dir)
        if (p / "libggml-hexagon.so").is_file() and (p / "libggml-base.so").is_file():
            return p
    for cand in (
        LLAMA_ROOT / "build" / "bin",
        LLAMA_ROOT / "build-host" / "bin",
    ):
        if (cand / "libggml-hexagon.so").is_file() and (cand / "libggml-base.so").is_file():
            return cand
    return None


def _make_raw_tensor_bytes(qtype: GGMLQuantizationType, ne0: int, ne1: int, ne2: int, seed: int) -> np.ndarray:
    block, block_bytes = GGML_QUANT_SIZES[qtype]
    assert ne0 % block == 0
    row_bytes = (ne0 // block) * block_bytes
    total = row_bytes * ne1 * ne2
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=total, dtype=np.uint8)
    # Shape expected by GGUFWriter.add_tensor(raw_shape=...): (ne2, ne1, row_bytes)
    return raw.reshape((ne2, ne1, row_bytes))


def _write_synthetic_moe_gguf(
    out_path: Path,
    *,
    expert_count: int = 4,
    include_mtp_layer: bool = False,
    split_count: int = 1,
    split_no: int = 0,
) -> None:
    arch = "qwen4exp"
    n_main = 2
    n_total = n_main + (1 if include_mtp_layer else 0)
    w = GGUFWriter(out_path, arch)
    w.add_uint32(f"{arch}.block_count", n_total)
    w.add_uint32(f"{arch}.expert_count", expert_count)
    w.add_uint32(f"{arch}.expert_used_count", 2)
    if include_mtp_layer:
        w.add_uint32(f"{arch}.nextn_predict_layers", 1)
    if split_count > 1:
        w.add_uint16("split.no", split_no)
        w.add_uint16("split.count", split_count)
        w.add_int32("split.tensors.count", 10)

    # Dense resident tensor
    embd = np.arange(32 * 64, dtype=np.float32).reshape((64, 32))
    w.add_tensor("token_embd.weight", embd)

    # Layer 0: mixed Q2_0 (gate/up) + Q3_K (down) — mirrors GSQ-RCO-Q3_K blk.0
    for idx, (fam, qt) in enumerate([
        ("ffn_gate_exps", GGMLQuantizationType.Q2_0),
        ("ffn_up_exps", GGMLQuantizationType.Q2_0),
        ("ffn_down_exps", GGMLQuantizationType.Q3_K),
    ]):
        arr = _make_raw_tensor_bytes(qt, 256, 32, expert_count, seed=10 + idx)
        w.add_tensor(f"blk.0.{fam}.weight", arr, raw_shape=arr.shape, raw_dtype=qt)

    # Layer 1: mixed Q2_K (gate) + Q3_K (up/down)
    for idx, (fam, qt) in enumerate([
        ("ffn_gate_exps", GGMLQuantizationType.Q2_K),
        ("ffn_up_exps", GGMLQuantizationType.Q3_K),
        ("ffn_down_exps", GGMLQuantizationType.Q3_K),
    ]):
        arr = _make_raw_tensor_bytes(qt, 256, 32, expert_count, seed=20 + idx)
        w.add_tensor(f"blk.1.{fam}.weight", arr, raw_shape=arr.shape, raw_dtype=qt)

    # Optional MTP layer (blk.2): should stay resident in base GGUF when auto-converting
    if include_mtp_layer:
        for idx, fam in enumerate(("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
            arr = _make_raw_tensor_bytes(GGMLQuantizationType.Q4_K, 256, 32, expert_count, seed=30 + idx)
            w.add_tensor(f"blk.2.{fam}.weight", arr, raw_shape=arr.shape, raw_dtype=GGMLQuantizationType.Q4_K)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_synthetic_ple_gguf(out_path: Path) -> bytes:
    w = GGUFWriter(out_path, "qwen4exp")
    w.add_uint16("split.no", 1)
    w.add_uint16("split.count", 2)
    arr = _make_raw_tensor_bytes(GGMLQuantizationType.Q4_0, 128, 16, 1, seed=99).reshape((16, 72))
    w.add_tensor("per_layer_token_embd.weight", arr, raw_shape=arr.shape, raw_dtype=GGMLQuantizationType.Q4_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return arr.tobytes()


class PackHexagonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.lib_dir = _find_host_pack_lib_dir()
        if self.lib_dir is None:
            self.skipTest("host_pack libggml-hexagon.so not found; set MOBI_HOST_PACK_LIB_DIR")

    def test_pack_compact_q3k_and_standard_tiled_with_q2_0_and_crc32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "tiny-gsq.gguf"
            _write_synthetic_moe_gguf(model, expert_count=4)

            raw_dir = root / "experts-raw"
            experts_tool.main(["extract", "--model", str(model), "--out-dir", str(raw_dir)])
            experts_tool.main(["verify", "--model", str(model), "--experts", str(raw_dir)])

            # 1. Standard hexagon-tiled-v1
            tiled_dir = root / "experts-tiled"
            pack_hexagon.main([
                "--experts", str(raw_dir),
                "--out-dir", str(tiled_dir),
                "--lib-dir", str(self.lib_dir),
                "--workers", "2",
            ])
            m_tiled = json.loads((tiled_dir / "manifest.json").read_text())
            self.assertEqual(m_tiled["backend_layout"], "hexagon-tiled-v1")
            self.assertIn("expert_checksums", m_tiled["hexagon_conversion"])
            self.assertEqual(len(m_tiled["hexagon_conversion"]["expert_checksums"]), 2)

            # 2. Compact hexagon-tiled-q3k-compact-v1 (mixed Q2_0 + Q2_K + Q3_K)
            compact_dir = root / "experts-compact"
            pack_hexagon.main([
                "--experts", str(raw_dir),
                "--out-dir", str(compact_dir),
                "--lib-dir", str(self.lib_dir),
                "--compact-q3k",
                "--workers", "2",
            ])
            m_compact = json.loads((compact_dir / "manifest.json").read_text())
            self.assertEqual(m_compact["backend_layout"], "hexagon-tiled-q3k-compact-v1")

            # Compact must be strictly smaller than standard tiled on Q3_K layers
            l0_tiled = (tiled_dir / "layer_000.bin").stat().st_size
            l0_compact = (compact_dir / "layer_000.bin").stat().st_size
            l1_tiled = (tiled_dir / "layer_001.bin").stat().st_size
            l1_compact = (compact_dir / "layer_001.bin").stat().st_size
            self.assertLess(l0_compact, l0_tiled)
            self.assertLess(l1_compact, l1_tiled)

            # Verify every per-expert IEEE CRC32 matches actual bytes on disk
            ec = m_compact["hexagon_conversion"]["expert_checksums"]
            for fname in ("layer_000.bin", "layer_001.bin"):
                data = (compact_dir / fname).read_bytes()
                stride = ec[fname]["stride"]
                crcs = ec[fname]["crc32"]
                self.assertEqual(len(crcs), 4)
                self.assertEqual(len(data), stride * 4)
                for e in range(4):
                    chunk = data[e * stride : (e + 1) * stride]
                    self.assertEqual(zlib.crc32(chunk) & 0xFFFFFFFF, crcs[e])

            # Bit-exact unpack roundtrip on Q3_K compact tensor in layer_000 (down_exps, 3rd family)
            hex_lib = C.CDLL(str(self.lib_dir / "libggml-hexagon.so"))
            unpack_fn = hex_lib.ggml_host_unpack_q3k_compact
            unpack_fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int64, C.c_int64]
            unpack_fn.restype = C.c_size_t

            raw_l0 = (raw_dir / "layer_000.bin").read_bytes()
            cmp_l0 = (compact_dir / "layer_000.bin").read_bytes()
            l0_entries = [e for e in m_compact["entries"] if e["layer"] == 0]
            down = next(e for e in l0_entries if e["tensor_family"] == "ffn_down_exps")
            q2_0_size = 4 * 18 * 32  # 256/64 * 18 * 32 = 2304 B (0-inflation)
            q3_k_raw = 1 * 110 * 32  # 3520 B raw
            q3_k_compact = ((q3_k_raw + 127) // 128) * 128  # 3584 B (128B HVX slab align; 0 pad for ne0>=512)
            self.assertEqual(ec["layer_000.bin"]["stride"], 2 * q2_0_size + q3_k_compact)
            for e in range(4):
                packed_slice = cmp_l0[e * ec["layer_000.bin"]["stride"] + 2 * q2_0_size : (e + 1) * ec["layer_000.bin"]["stride"]]
                raw_slice = raw_l0[e * down["expert_stride"] + down["repacked_offset"] : e * down["expert_stride"] + down["repacked_offset"] + down["bytes_per_expert"]]
                out_buf = C.create_string_buffer(q3_k_raw)
                n = unpack_fn(out_buf, C.create_string_buffer(packed_slice, len(packed_slice)), 256, 32)
                self.assertEqual(n, q3_k_raw)
                self.assertEqual(out_buf.raw, raw_slice)

    def test_convert_one_command_with_mtp_and_extra_ple_shard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shard1 = root / "qwen4-gsq-00001-of-00002.gguf"
            ple_file = root / "ngram-q4_0.gguf"
            _write_synthetic_moe_gguf(shard1, expert_count=4, include_mtp_layer=True, split_count=2)
            expected_ple = _write_synthetic_ple_gguf(ple_file)

            # Reject split GGUF when --extra-ple-gguf is omitted
            with self.assertRaises(SystemExit):
                convert_gguf_hexagon.main([
                    "--model", str(shard1),
                    "--out-dir", str(root / "bad-out"),
                    "--lib-dir", str(self.lib_dir),
                    "--compact-q3k",
                ])

            # Succeed when --extra-ple-gguf is provided
            out_dir = root / "bundle"
            rc = convert_gguf_hexagon.main([
                "--model", str(shard1),
                "--out-dir", str(out_dir),
                "--lib-dir", str(self.lib_dir),
                "--extra-ple-gguf", str(ple_file),
                "--compact-q3k",
                "--workers", "2",
            ])
            self.assertEqual(rc, 0)
            self.assertFalse((out_dir / "experts-raw").exists())

            les_gguf = out_dir / "models" / "qwen4-gsq-les.gguf"
            self.assertTrue(les_gguf.is_file())
            r = GGUFReader(str(les_gguf), "r")
            names = {t.name for t in r.tensors}
            # Trunk routed experts (blk.0, blk.1) stripped
            self.assertNotIn("blk.0.ffn_gate_exps.weight", names)
            self.assertNotIn("blk.1.ffn_down_exps.weight", names)
            # MTP layer (blk.2) preserved in base GGUF
            self.assertIn("blk.2.ffn_gate_exps.weight", names)
            # PLE embedded verbatim and split metadata stripped
            self.assertIn("per_layer_token_embd.weight", names)
            ple_t = next(t for t in r.tensors if t.name == "per_layer_token_embd.weight")
            self.assertEqual(bytes(ple_t.data.tobytes()), expected_ple)
            self.assertIsNone(r.get_field("split.count"))
            self.assertIsNone(r.get_field("split.no"))

            manifest = json.loads((out_dir / "experts-htp-compact" / "manifest.json").read_text())
            self.assertEqual(manifest["backend_layout"], "hexagon-tiled-q3k-compact-v1")
            self.assertEqual(sorted({e["layer"] for e in manifest["entries"]}), [0, 1])

    def test_convert_rejects_multi_shard_bad_split_no_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ple_file = root / "ngram-q4_0.gguf"
            _write_synthetic_ple_gguf(ple_file)

            # 1. split.count == 3 must be rejected even with --extra-ple-gguf
            shard3 = root / "model-00001-of-00003.gguf"
            _write_synthetic_moe_gguf(shard3, expert_count=4, split_count=3, split_no=0)
            with self.assertRaises(SystemExit) as cm3:
                convert_gguf_hexagon.main([
                    "--model", str(shard3),
                    "--out-dir", str(root / "out3"),
                    "--lib-dir", str(self.lib_dir),
                    "--extra-ple-gguf", str(ple_file),
                    "--compact-q3k",
                ])
            self.assertIn("llama-gguf-split --merge", str(cm3.exception))

            # 2. split.count == 2 with split.no == 1 must be rejected
            shard2_nonprimary = root / "model-00002-of-00002.gguf"
            _write_synthetic_moe_gguf(shard2_nonprimary, expert_count=4, split_count=2, split_no=1)
            with self.assertRaises(SystemExit) as cm_no:
                convert_gguf_hexagon.main([
                    "--model", str(shard2_nonprimary),
                    "--out-dir", str(root / "out_no"),
                    "--lib-dir", str(self.lib_dir),
                    "--extra-ple-gguf", str(ple_file),
                    "--compact-q3k",
                ])
            self.assertIn("split.no=1", str(cm_no.exception))

            # 3. --out-gguf-name with path traversal must be rejected
            single = root / "single.gguf"
            _write_synthetic_moe_gguf(single, expert_count=4, split_count=1)
            for bad_name in ("../escape.gguf", "sub/file.gguf", "..", "a\\b.gguf"):
                with self.assertRaises(SystemExit):
                    convert_gguf_hexagon.main([
                        "--model", str(single),
                        "--out-dir", str(root / "out_badname"),
                        "--lib-dir", str(self.lib_dir),
                        "--out-gguf-name", bad_name,
                        "--compact-q3k",
                    ])

    def test_pack_npu_native_iq_nl_types_tile_sizes_and_crc32(self) -> None:
        """Verify pack_hexagon.py supports all 6 NPU-native IQ_NL types with exact zero-inflation tile sizes."""
        # Expected 32x64 (or 2x 32x32 for IQ4_NL) tile sizes for shape [ne0=256, ne1=64, experts=2]:
        #   IQ4_NL:     (256/32)*18 * 64 =  9,216 B  (576 B / 32x32 tile)
        #   IQ2_NL:     (256/32)*10 * 64 =  5,120 B  (640 B / 32x64 tile)
        #   IQ3_NL:     (256/32)*14 * 64 =  7,168 B  (896 B / 32x64 tile)
        #   IQ2_NL_G16: (256/16)*5  * 64 =  5,120 B  (640 B / 32x64 tile)
        #   IQ3_NL_G16: (256/16)*7  * 64 =  7,168 B  (896 B / 32x64 tile)
        #   IQ5_NL_G16: (256/16)*11 * 64 = 11,264 B (1408 B / 32x64 tile)
        npu_types = [
            (GGMLQuantizationType.IQ4_NL,      9216),
            (GGMLQuantizationType.IQ2_NL,      5120),
            (GGMLQuantizationType.IQ3_NL,      7168),
            (GGMLQuantizationType.IQ2_NL_G16,  5120),
            (GGMLQuantizationType.IQ3_NL_G16,  7168),
            (GGMLQuantizationType.IQ5_NL_G16, 11264),
        ]
        expert_count = 2
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "tiny-npu-iqnl.gguf"
            arch = "qwen4exp"
            w = GGUFWriter(model, arch)
            w.add_uint32(f"{arch}.block_count", len(npu_types))
            w.add_uint32(f"{arch}.expert_count", expert_count)
            w.add_uint32(f"{arch}.expert_used_count", 2)
            embd = np.arange(32 * 64, dtype=np.float32).reshape((64, 32))
            w.add_tensor("token_embd.weight", embd)

            for layer, (qt, expected_bytes) in enumerate(npu_types):
                for idx, fam in enumerate(("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
                    arr = _make_raw_tensor_bytes(qt, 256, 64, expert_count, seed=100 + layer * 10 + idx)
                    self.assertEqual(arr.nbytes // expert_count, expected_bytes)
                    w.add_tensor(f"blk.{layer}.{fam}.weight", arr, raw_shape=arr.shape, raw_dtype=qt)

            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            raw_dir = root / "experts-raw"
            experts_tool.main(["extract", "--model", str(model), "--out-dir", str(raw_dir)])
            experts_tool.main(["verify", "--model", str(model), "--experts", str(raw_dir)])

            tiled_dir = root / "experts-tiled"
            pack_hexagon.main([
                "--experts", str(raw_dir),
                "--out-dir", str(tiled_dir),
                "--lib-dir", str(self.lib_dir),
                "--workers", "2",
            ])
            manifest = json.loads((tiled_dir / "manifest.json").read_text())
            self.assertEqual(manifest["backend_layout"], "hexagon-tiled-v1")
            ec = manifest["hexagon_conversion"]["expert_checksums"]
            for layer, (qt, expected_bytes) in enumerate(npu_types):
                fname = f"layer_{layer:03d}.bin"
                expected_stride = 3 * expected_bytes
                self.assertEqual(ec[fname]["stride"], expected_stride, f"stride mismatch for {qt.name}")
                raw_size = (raw_dir / fname).stat().st_size
                tiled_size = (tiled_dir / fname).stat().st_size
                self.assertEqual(tiled_size, expected_stride * expert_count, f"file size mismatch for {qt.name}")
                self.assertEqual(tiled_size, raw_size, f"expected zero inflation for {qt.name}")
                data = (tiled_dir / fname).read_bytes()
                for e in range(expert_count):
                    chunk = data[e * expected_stride : (e + 1) * expected_stride]
                    self.assertEqual(zlib.crc32(chunk) & 0xFFFFFFFF, ec[fname]["crc32"][e])


if __name__ == "__main__":
    unittest.main()
