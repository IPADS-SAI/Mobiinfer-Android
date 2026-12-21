#!/usr/bin/env python3
"""Unit tests for tools/moe/sdcpp_experts.py using synthetic GGUF files."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import sdcpp_experts  # noqa: E402
from gguf import GGUFWriter  # noqa: E402


def write_synthetic_gguf(path: Path, tensors: dict[str, np.ndarray]) -> None:
    writer = GGUFWriter(str(path), "test-moe")
    for name, arr in tensors.items():
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class TestSdCppExperts(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test-sdcpp-experts-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_llada2_inspect_and_extract_with_order(self) -> None:
        H, F, E = 32, 64, 8
        rng = np.random.default_rng(7)
        gate = rng.standard_normal((E, F, H), dtype=np.float32)
        up = rng.standard_normal((E, F, H), dtype=np.float32)
        down = rng.standard_normal((E, H, F), dtype=np.float32)
        gguf_path = self.tmp / "llada2.gguf"
        write_synthetic_gguf(gguf_path, {
            "model.layers.0.mlp.experts.gate_proj.weight": gate,
            "model.layers.0.mlp.experts.up_proj.weight": up,
            "model.layers.0.mlp.experts.down_proj.weight": down,
        })

        report = sdcpp_experts.inspect_gguf(gguf_path)
        self.assertTrue(report["v1_ready"])
        self.assertEqual(report["layer_count"], 1)

        order_path = self.tmp / "order.json"
        order = list(reversed(range(E)))
        order_path.write_text(json.dumps({"orders": {"0": order}}), encoding="utf-8")

        out_dir = self.tmp / "pack"
        manifest = sdcpp_experts.extract_gguf(
            gguf_path, out_dir, top_k=2, pack_id="llada-test", expert_order_path=order_path
        )
        self.assertEqual(manifest["pack_id"], "llada-test")
        self.assertEqual(manifest["expert_order"]["orders"]["0"], order)
        shard = (out_dir / "layer_000.bin").read_bytes()
        gate_bpe = H * F * 4
        up_bpe = H * F * 4
        down_bpe = F * H * 4
        stride = gate_bpe + up_bpe + down_bpe
        self.assertEqual(len(shard), stride * E)

        # Position 0 holds logical expert E-1.
        pos0_gate = shard[0:gate_bpe]
        self.assertEqual(pos0_gate, gate[E - 1].tobytes())
        expected_crc = zlib.crc32(pos0_gate) & 0xFFFFFFFF
        self.assertEqual(manifest["entry_checksums"]["model.layers.0.mlp.experts.gate_proj.weight"][0], expected_crc)

    def test_lingbot_inspect(self) -> None:
        H, F, E = 32, 64, 4
        rng = np.random.default_rng(1)
        gguf_path = self.tmp / "lingbot.gguf"
        write_synthetic_gguf(gguf_path, {
            "blocks.3.ffn.experts.w1": rng.standard_normal((E, F, H), dtype=np.float32),
            "blocks.3.ffn.experts.w2": rng.standard_normal((E, H, F), dtype=np.float32),
            "blocks.3.ffn.experts.w3": rng.standard_normal((E, F, H), dtype=np.float32),
        })
        report = sdcpp_experts.inspect_gguf(gguf_path, component="diffusion")
        self.assertTrue(report["v1_ready"])
        self.assertEqual(report["layers"][0]["layer"], 3)

    def test_fused_and_biased_rejected_for_v1(self) -> None:
        H, F, E = 32, 64, 4
        rng = np.random.default_rng(2)
        fused_path = self.tmp / "fused.gguf"
        write_synthetic_gguf(fused_path, {
            "model.layers.0.mlp.experts.gate_up_proj.weight": rng.standard_normal((E, 2 * F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.down_proj.weight": rng.standard_normal((E, H, F), dtype=np.float32),
        })
        report = sdcpp_experts.inspect_gguf(fused_path)
        self.assertFalse(report["v1_ready"])
        with self.assertRaises(ValueError):
            sdcpp_experts.extract_gguf(fused_path, self.tmp / "out-fused")

        biased_path = self.tmp / "biased.gguf"
        write_synthetic_gguf(biased_path, {
            "model.layers.0.mlp.experts.gate_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.up_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.down_proj.weight": rng.standard_normal((E, H, F), dtype=np.float32),
            "model.layers.0.mlp.experts.down_proj.bias": rng.standard_normal((E, H), dtype=np.float32),
        })
        self.assertFalse(sdcpp_experts.inspect_gguf(biased_path)["v1_ready"])


if __name__ == "__main__":
    unittest.main()
