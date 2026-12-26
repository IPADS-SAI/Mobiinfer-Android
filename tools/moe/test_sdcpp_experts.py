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


def write_synthetic_gguf(
    path: Path,
    tensors: dict[str, np.ndarray],
    *,
    expert_used_count: int | None = None,
) -> None:
    writer = GGUFWriter(str(path), "test-moe")
    if expert_used_count is not None:
        writer.add_expert_used_count(expert_used_count)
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
        }, expert_used_count=3)

        report = sdcpp_experts.inspect_gguf(gguf_path)
        self.assertTrue(report["v1_ready"])
        self.assertEqual(report["layer_count"], 1)
        self.assertEqual(report["expert_used_count"], 3)

        order_path = self.tmp / "order.json"
        order = list(reversed(range(E)))
        order_path.write_text(json.dumps({"orders": {"0": order}}), encoding="utf-8")

        out_dir = self.tmp / "pack"
        manifest = sdcpp_experts.extract_gguf(
            gguf_path, out_dir, pack_id="llada-test", expert_order_path=order_path
        )
        self.assertEqual(manifest["pack_id"], "llada-test")
        self.assertEqual(manifest["model"]["expert_used_count"], 3)
        self.assertEqual(manifest["expert_order"]["orders"]["0"], order)
        shard = (out_dir / "layer_000.bin").read_bytes()
        gate_bpe = H * F * 4
        up_bpe = H * F * 4
        down_bpe = F * H * 4
        stride = gate_bpe + up_bpe + down_bpe
        self.assertEqual(len(shard), stride * E)

        # Verify every position matches the memoryview-extracted logical expert slice.
        for pos in range(E):
            logical = order[pos]
            base = pos * stride
            self.assertEqual(shard[base : base + gate_bpe], gate[logical].tobytes())
            self.assertEqual(shard[base + gate_bpe : base + gate_bpe + up_bpe], up[logical].tobytes())
            self.assertEqual(shard[base + gate_bpe + up_bpe : base + stride], down[logical].tobytes())
            expected_crc = zlib.crc32(gate[logical].tobytes()) & 0xFFFFFFFF
            self.assertEqual(manifest["entry_checksums"]["model.layers.0.mlp.experts.gate_proj.weight"][pos], expected_crc)

        # Explicit top_k override works.
        out_override = self.tmp / "pack-override"
        m2 = sdcpp_experts.extract_gguf(gguf_path, out_override, top_k=2)
        self.assertEqual(m2["model"]["expert_used_count"], 2)

    def test_missing_top_k_metadata_requires_override(self) -> None:
        H, F, E = 32, 64, 4
        rng = np.random.default_rng(11)
        gguf_path = self.tmp / "no-topk.gguf"
        write_synthetic_gguf(gguf_path, {
            "model.layers.0.mlp.experts.gate_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.up_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.down_proj.weight": rng.standard_normal((E, H, F), dtype=np.float32),
        })
        with self.assertRaisesRegex(ValueError, "expert_used_count"):
            sdcpp_experts.extract_gguf(gguf_path, self.tmp / "out-no-topk")

        manifest = sdcpp_experts.extract_gguf(gguf_path, self.tmp / "out-with-topk", top_k=2)
        self.assertEqual(manifest["model"]["expert_used_count"], 2)

    def test_layer_path_prefix_normalization(self) -> None:
        H, F, E = 32, 64, 4
        rng = np.random.default_rng(12)
        gguf_path = self.tmp / "prefix.gguf"
        write_synthetic_gguf(gguf_path, {
            "model.layers.1.mlp.experts.gate_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.1.mlp.experts.up_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.1.mlp.experts.down_proj.weight": rng.standard_normal((E, H, F), dtype=np.float32),
        }, expert_used_count=2)

        manifest = sdcpp_experts.extract_gguf(
            gguf_path, self.tmp / "out-prefix", layer_path_prefix="text_encoders.llm."
        )
        for entry in manifest["entries"]:
            self.assertEqual(entry["sdcpp_layer_path"], "text_encoders.llm.model.layers.1.mlp")
            self.assertTrue(entry["source_tensor_name"].startswith("model.layers.1.mlp.experts."))

        # Idempotent when prefix already present.
        self.assertEqual(
            sdcpp_experts.normalize_layer_path("text_encoders.llm.model.layers.1.mlp", "text_encoders.llm"),
            "text_encoders.llm.model.layers.1.mlp",
        )

    def test_2d_flattened_experts_rejected_loudly(self) -> None:
        H, F, E = 32, 64, 4
        rng = np.random.default_rng(13)
        gguf_path = self.tmp / "flat2d.gguf"
        write_synthetic_gguf(gguf_path, {
            "model.layers.0.mlp.experts.gate_proj.weight": rng.standard_normal((E * F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.up_proj.weight": rng.standard_normal((E * F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.down_proj.weight": rng.standard_normal((E * H, F), dtype=np.float32),
        }, expert_used_count=2)
        report = sdcpp_experts.inspect_gguf(gguf_path)
        self.assertFalse(report["v1_ready"])
        self.assertTrue(any("2D-flattened" in e and "config" in e for e in report["layout_errors"]))
        with self.assertRaisesRegex(ValueError, "2D-flattened.*config"):
            sdcpp_experts.extract_gguf(gguf_path, self.tmp / "out-2d")

    def test_mismatched_gate_up_down_shapes_rejected_at_inspect(self) -> None:
        rng = np.random.default_rng(15)
        gguf_path = self.tmp / "bad-shapes.gguf"
        # GGUF shape order: gate=[32,32,2], up=[64,32,2], down=[32,32,2] (numpy is reversed).
        write_synthetic_gguf(gguf_path, {
            "model.layers.0.mlp.experts.gate_proj.weight": rng.standard_normal((2, 32, 32), dtype=np.float32),
            "model.layers.0.mlp.experts.up_proj.weight": rng.standard_normal((2, 32, 64), dtype=np.float32),
            "model.layers.0.mlp.experts.down_proj.weight": rng.standard_normal((2, 32, 32), dtype=np.float32),
        }, expert_used_count=1)
        report = sdcpp_experts.inspect_gguf(gguf_path)
        self.assertFalse(report["v1_ready"])
        self.assertTrue(any("mismatched gate/up/down shapes" in e for e in report["layout_errors"]))
        out_dir = self.tmp / "out-bad-shapes"
        with self.assertRaisesRegex(ValueError, "mismatched gate/up/down shapes"):
            sdcpp_experts.extract_gguf(gguf_path, out_dir)
        self.assertFalse((out_dir / "layer_000.bin").exists())

    def test_duplicate_layer_path_and_role_rejected(self) -> None:
        H, F, E = 32, 64, 4
        rng = np.random.default_rng(14)
        dup_role_path = self.tmp / "dup-role.gguf"
        write_synthetic_gguf(dup_role_path, {
            "a.layers.0.mlp.experts.gate_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "b.layers.0.mlp.experts.gate_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "a.layers.0.mlp.experts.up_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "a.layers.0.mlp.experts.down_proj.weight": rng.standard_normal((E, H, F), dtype=np.float32),
        }, expert_used_count=2)
        report = sdcpp_experts.inspect_gguf(dup_role_path)
        self.assertFalse(report["v1_ready"])
        self.assertTrue(any("duplicate role" in e for e in report["duplicate_errors"]))
        with self.assertRaisesRegex(ValueError, "duplicate role"):
            sdcpp_experts.extract_gguf(dup_role_path, self.tmp / "out-dup-role")

        # Duplicate sdcpp_layer_path across two distinct layers via prefix collision check:
        # simulate with extract_gguf using a monkeypatched inspect_gguf returning duplicate path.
        good_path = self.tmp / "good.gguf"
        write_synthetic_gguf(good_path, {
            "model.layers.0.mlp.experts.gate_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.up_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.0.mlp.experts.down_proj.weight": rng.standard_normal((E, H, F), dtype=np.float32),
            "model.layers.1.mlp.experts.gate_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.1.mlp.experts.up_proj.weight": rng.standard_normal((E, F, H), dtype=np.float32),
            "model.layers.1.mlp.experts.down_proj.weight": rng.standard_normal((E, H, F), dtype=np.float32),
        }, expert_used_count=2)
        orig_inspect = sdcpp_experts.inspect_gguf
        try:
            def fake_inspect(*args, **kwargs):
                cat = orig_inspect(*args, **kwargs)
                cat["layers"][1]["sdcpp_layer_path"] = cat["layers"][0]["sdcpp_layer_path"]
                return cat
            sdcpp_experts.inspect_gguf = fake_inspect
            with self.assertRaisesRegex(ValueError, "duplicate sdcpp_layer_path"):
                sdcpp_experts.extract_gguf(good_path, self.tmp / "out-dup-path")
        finally:
            sdcpp_experts.inspect_gguf = orig_inspect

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
