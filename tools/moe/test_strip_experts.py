#!/usr/bin/env python3
"""Deterministic unit tests for tools/moe/strip_experts.py and pack_hexagon source-path sanitization."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS_MOE_DIR = Path(__file__).resolve().parent
LLAMA_ROOT = TOOLS_MOE_DIR.parents[1]
sys.path.insert(0, str(TOOLS_MOE_DIR))
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import pack_hexagon  # noqa: E402
import strip_experts  # noqa: E402
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES, GGUFReader, GGUFWriter  # noqa: E402


def _make_raw_quant(qtype: GGMLQuantizationType, ne0: int, ne1: int, ne2: int | None, seed: int) -> np.ndarray:
    block, block_bytes = GGML_QUANT_SIZES[qtype]
    assert ne0 % block == 0
    row_bytes = (ne0 // block) * block_bytes
    rng = np.random.default_rng(seed)
    if ne2 is None:
        raw = rng.integers(0, 256, size=row_bytes * ne1, dtype=np.uint8)
        return raw.reshape((ne1, row_bytes))
    raw = rng.integers(0, 256, size=row_bytes * ne1 * ne2, dtype=np.uint8)
    return raw.reshape((ne2, ne1, row_bytes))


def _write_synthetic_gguf(
    out_path: Path,
    *,
    alignment: int | None = None,
    split_meta: bool = False,
) -> dict[str, bytes]:
    """Write a synthetic MoE GGUF (resident + routed expert tensors) and return expected resident bytes."""
    arch = "qwen4exp"
    w = GGUFWriter(out_path, arch)
    if alignment is not None:
        w.add_custom_alignment(alignment)
    w.add_uint32(f"{arch}.block_count", 2)
    w.add_uint32(f"{arch}.expert_count", 4)
    w.add_uint32(f"{arch}.expert_used_count", 2)
    if split_meta:
        w.add_uint16("split.no", 0)
        w.add_uint16("split.count", 2)
        w.add_int32("split.tensors.count", 6)

    # Resident tensors with sizes intentionally NOT multiples of 4096 to stress alignment padding.
    embd = np.arange(32 * 17, dtype=np.float32).reshape((17, 32))
    norm = np.linspace(-1.5, 2.25, 37, dtype=np.float32)
    q4_w = _make_raw_quant(GGMLQuantizationType.Q4_0, 64, 19, None, seed=7)
    iq4_w = _make_raw_quant(GGMLQuantizationType.IQ4_NL, 64, 13, None, seed=11)

    w.add_tensor("token_embd.weight", embd)
    w.add_tensor("output_norm.weight", norm)
    w.add_tensor("blk.0.attn_q.weight", q4_w, raw_shape=q4_w.shape, raw_dtype=GGMLQuantizationType.Q4_0)
    w.add_tensor("blk.0.ffn_gate_shexp.weight", iq4_w, raw_shape=iq4_w.shape, raw_dtype=GGMLQuantizationType.IQ4_NL)

    # Routed expert tensors to be stripped.
    for idx, fam in enumerate(("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")):
        arr = _make_raw_quant(GGMLQuantizationType.Q4_0, 64, 8, 4, seed=100 + idx)
        w.add_tensor(f"blk.0.{fam}.weight", arr, raw_shape=arr.shape, raw_dtype=GGMLQuantizationType.Q4_0)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    return {
        "token_embd.weight": embd.tobytes(),
        "output_norm.weight": norm.tobytes(),
        "blk.0.attn_q.weight": q4_w.tobytes(),
        "blk.0.ffn_gate_shexp.weight": iq4_w.tobytes(),
    }


def _write_manifest(experts_dir: Path) -> None:
    experts_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "entries": [
            {"original_gguf_tensor_name": "blk.0.ffn_gate_exps.weight"},
            {"original_gguf_tensor_name": "blk.0.ffn_up_exps.weight"},
            {"original_gguf_tensor_name": "blk.0.ffn_down_exps.weight"},
        ],
    }
    (experts_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class StripExpertsAlignmentTests(unittest.TestCase):
    def test_strip_4096_aligned_gguf_preserves_alignment_and_exact_tensor_bytes(self) -> None:
        """Regression test: 4096-aligned PTQ GGUFs must not suffer data_offset shift after stripping."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "ptq-4096.gguf"
            out = root / "ptq-4096-les.gguf"
            experts_dir = root / "experts"

            expected = _write_synthetic_gguf(src, alignment=4096)
            _write_manifest(experts_dir)

            rc = strip_experts.main([
                "--model", str(src),
                "--experts", str(experts_dir),
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)

            reader = GGUFReader(str(out), "r")
            self.assertEqual(int(reader.alignment), 4096)
            align_field = reader.get_field("general.alignment")
            self.assertIsNotNone(align_field)
            self.assertEqual(int(align_field.contents()), 4096)
            self.assertEqual(reader.data_offset % 4096, 0)

            got = {t.name: t for t in reader.tensors}
            self.assertEqual(set(got.keys()), set(expected.keys()))
            for name, exp_bytes in expected.items():
                t = got[name]
                self.assertEqual(t.data_offset % 4096, 0, f"{name} data_offset not 4096-aligned")
                self.assertEqual(t.data.tobytes(), exp_bytes, f"{name} byte payload corrupted")

    def test_strip_default_32_aligned_gguf_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "default-32.gguf"
            out = root / "default-32-les.gguf"
            experts_dir = root / "experts"

            expected = _write_synthetic_gguf(src, alignment=None)
            _write_manifest(experts_dir)

            rc = strip_experts.main([
                "--model", str(src),
                "--experts", str(experts_dir),
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)

            reader = GGUFReader(str(out), "r")
            self.assertEqual(int(reader.alignment), 32)
            self.assertIsNone(reader.get_field("general.alignment"))
            got = {t.name: t.data.tobytes() for t in reader.tensors}
            self.assertEqual(got, expected)

    def test_strip_4096_aligned_gguf_with_extra_ple_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "ptq-4096-split.gguf"
            ple = root / "ple-32.gguf"
            out = root / "ptq-4096-merged-les.gguf"
            experts_dir = root / "experts"

            expected = _write_synthetic_gguf(src, alignment=4096, split_meta=True)
            _write_manifest(experts_dir)

            # Build a default 32-aligned PLE shard and merge it into the 4096-aligned output.
            w_ple = GGUFWriter(ple, "qwen4exp")
            ple_arr = _make_raw_quant(GGMLQuantizationType.Q4_0, 64, 23, None, seed=77)
            w_ple.add_tensor(
                "per_layer_token_embd.weight",
                ple_arr,
                raw_shape=ple_arr.shape,
                raw_dtype=GGMLQuantizationType.Q4_0,
            )
            w_ple.write_header_to_file()
            w_ple.write_kv_data_to_file()
            w_ple.write_tensors_to_file()
            w_ple.close()
            expected["per_layer_token_embd.weight"] = ple_arr.tobytes()

            rc = strip_experts.main([
                "--model", str(src),
                "--experts", str(experts_dir),
                "--extra-ple-gguf", str(ple),
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)

            reader = GGUFReader(str(out), "r")
            self.assertEqual(int(reader.alignment), 4096)
            self.assertIsNone(reader.get_field("split.count"))
            self.assertIsNone(reader.get_field("split.no"))
            got = {t.name: t for t in reader.tensors}
            self.assertEqual(set(got.keys()), set(expected.keys()))
            for name, exp_bytes in expected.items():
                self.assertEqual(got[name].data_offset % 4096, 0)
                self.assertEqual(got[name].data.tobytes(), exp_bytes)


class PackHexagonSanitizeSourcePathsTests(unittest.TestCase):
    def test_sanitize_manifest_source_paths_strips_directories(self) -> None:
        manifest = {
            "schema_version": 1,
            "source": {
                "model_files": [
                    "/data/models/run1/qwen4-ptq-00001-of-00002.gguf",
                    r"C:\builds\models\qwen4-ptq-00002-of-00002.gguf",
                ]
            },
            "entries": [
                {
                    "layer": 0,
                    "tensor_name": "blk.0.ffn_gate_exps.weight",
                    "source_shard": "/data/models/run1/qwen4-ptq-00001-of-00002.gguf",
                },
                {
                    "layer": 1,
                    "tensor_name": "blk.1.ffn_gate_exps.weight",
                    "source_shard": "already-basename.gguf",
                },
            ],
        }
        pack_hexagon.sanitize_manifest_source_paths(manifest)
        self.assertEqual(
            manifest["source"]["model_files"],
            ["qwen4-ptq-00001-of-00002.gguf", "qwen4-ptq-00002-of-00002.gguf"],
        )
        self.assertEqual(manifest["entries"][0]["source_shard"], "qwen4-ptq-00001-of-00002.gguf")
        self.assertEqual(manifest["entries"][1]["source_shard"], "already-basename.gguf")


if __name__ == "__main__":
    unittest.main()
