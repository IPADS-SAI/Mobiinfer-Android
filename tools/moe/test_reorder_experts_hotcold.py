#!/usr/bin/env python3
"""Unit tests for tools/moe/reorder_experts_hotcold.py."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reorder_experts_hotcold as mod  # noqa: E402


def _make_synthetic_pack(
    root: Path,
    n_layer: int = 3,
    n_expert: int = 16,
    stride: int = 64,
    with_materialized: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    files_sha = {}
    expert_checksums = {}
    for layer in range(n_layer):
        fname = f"layer_{layer:03d}.bin"
        blob = bytearray()
        crcs = []
        for expert in range(n_expert):
            # Distinct deterministic payload per (layer, expert)
            seed = f"L{layer}-E{expert}".encode("ascii")
            chunk = hashlib.sha512(seed).digest()[:stride]
            assert len(chunk) == stride
            blob.extend(chunk)
            crcs.append(mod.crc32_u32(chunk))
        (root / fname).write_bytes(bytes(blob))
        files_sha[fname] = hashlib.sha256(blob).hexdigest()
        shard = {"stride": stride, "crc32": crcs}
        if with_materialized:
            shard["materialized_experts"] = [0, 3, 7, 12]
        expert_checksums[fname] = shard
        entries.append(
            {
                "layer": layer,
                "tensor_family": "ffn_gate_exps",
                "tensor_name": f"blk.{layer}.ffn_gate_exps.weight",
                "repacked_file": fname,
                "repacked_offset": 0,
                "bytes_per_expert": stride,
                "expert_stride": stride,
            }
        )
    manifest = {
        "schema_version": 1,
        "experts_kind": "omni_moe_gguf",
        "layout": "layer_major_expert",
        "backend_layout": "hexagon-tiled-v1",
        "model": {"arch": "qwen4exp", "expert_count": n_expert, "expert_used_count": 4},
        "entries": entries,
        "hexagon_conversion": {
            "files_sha256": files_sha,
            "expert_checksums": expert_checksums,
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return root


class ReorderExpertsHotColdTest(unittest.TestCase):
    def test_plan_hot_head_and_coactivation_clustering(self) -> None:
        # Layer 0: experts 0..7 are hot (descending freq); in cold tail 8..15,
        # pairs (8, 15), (9, 14), (10, 13), (11, 12) strongly co-activate.
        n_expert = 16
        freq = [[float(100 - e) / 1000.0 for e in range(n_expert)]]
        coact = [[[0.0] * n_expert for _ in range(n_expert)]]
        strong_pairs = [(8, 15), (9, 14), (10, 13), (11, 12)]
        for a, b in strong_pairs:
            coact[0][a][b] = 0.9
            coact[0][b][a] = 0.9

        orders = mod.compute_hotcold_orders(freq, coact, hot_head=8, metric="raw", use_2opt=True)
        order0 = orders[0]
        # Hot head strictly ordered by descending frequency
        self.assertEqual(order0[:8], list(range(8)))
        # Cold tail is a valid bijection of 8..15 and places every strong pair adjacent
        tail = order0[8:]
        self.assertEqual(sorted(tail), list(range(8, 16)))
        pos = {e: i for i, e in enumerate(tail)}
        for a, b in strong_pairs:
            self.assertEqual(abs(pos[a] - pos[b]), 1, f"pair ({a},{b}) not adjacent in {tail}")

    def test_plan_banded_preserves_progressive_boot_prefixes(self) -> None:
        n_expert = 16
        freq = [[float(100 - e) for e in range(n_expert)]]
        coact = [[[0.01 if i != j else 0.0 for j in range(n_expert)] for i in range(n_expert)]]
        orders = mod.compute_hotcold_orders(freq, coact, bands=[4, 8, 12], metric="raw", use_2opt=True)
        o = orders[0]
        self.assertEqual(o[:4], [0, 1, 2, 3])
        self.assertEqual(set(o[:8]), set(range(8)))
        self.assertEqual(set(o[:12]), set(range(12)))
        self.assertEqual(set(o), set(range(16)))

    def test_repack_out_of_place_verify_and_inverse_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_synthetic_pack(base / "src", n_layer=3, n_expert=16, stride=64, with_materialized=True)
            dst = base / "dst"
            restored = base / "restored"

            orders = {
                0: list(reversed(range(16))),
                1: [(i * 5 + 3) % 16 for i in range(16)],
                2: list(range(8, 16)) + list(range(8)),
            }
            order_path = base / "order.json"
            order_path.write_text(json.dumps(mod.build_order_document(orders), indent=2), encoding="utf-8")

            # Forward repack out-of-place
            rc = mod.main([
                "repack", "--in-dir", str(src), "--out-dir", str(dst),
                "--order", str(order_path), "--workers", "2",
            ])
            self.assertEqual(rc, 0)

            # Verify SHA-256, CRC32, and logical byte equality against identity src
            rc = mod.main(["verify", "--dir", str(dst), "--reference-dir", str(src), "--workers", "2"])
            self.assertEqual(rc, 0)

            # Check materialized_experts remapped correctly for layer 0 (reversed)
            dst_manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(dst_manifest["expert_order"]["format"], "dpsk-pack-order-v1")
            mat0 = dst_manifest["hexagon_conversion"]["expert_checksums"]["layer_000.bin"]["materialized_experts"]
            self.assertEqual(mat0, sorted(15 - x for x in [0, 3, 7, 12]))

            # Inverse repack restores exact identity files byte-for-byte
            rc = mod.main(["repack", "--in-dir", str(dst), "--out-dir", str(restored), "--inverse"])
            self.assertEqual(rc, 0)
            restored_manifest = json.loads((restored / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("expert_order", restored_manifest)
            for layer in range(3):
                fname = f"layer_{layer:03d}.bin"
                self.assertEqual((src / fname).read_bytes(), (restored / fname).read_bytes())

    def test_repack_in_place_and_corruption_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ref = _make_synthetic_pack(base / "ref", n_layer=2, n_expert=16, stride=64)
            work = _make_synthetic_pack(base / "work", n_layer=2, n_expert=16, stride=64)

            orders = {
                0: [(i * 7 + 1) % 16 for i in range(16)],
                1: [(i * 3 + 9) % 16 for i in range(16)],
            }
            order_path = base / "order.json"
            order_path.write_text(json.dumps(mod.build_order_document(orders), indent=2), encoding="utf-8")

            rc = mod.main(["repack", "--in-dir", str(work), "--in-place", "--order", str(order_path)])
            self.assertEqual(rc, 0)
            self.assertEqual(mod.main(["verify", "--dir", str(work), "--reference-dir", str(ref)]), 0)

            # Corrupt 1 byte in layer_000.bin -> verify must fail (exit 1)
            blob_path = work / "layer_000.bin"
            raw = bytearray(blob_path.read_bytes())
            raw[100] ^= 0xFF
            blob_path.write_bytes(bytes(raw))
            self.assertEqual(mod.main(["verify", "--dir", str(work), "--reference-dir", str(ref)]), 1)


if __name__ == "__main__":
    unittest.main()
