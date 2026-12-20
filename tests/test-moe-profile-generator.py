#!/usr/bin/env python3
"""Unit and cross-validation tests for tools/moe/generate_profile.py.

Verifies:
  1. Byte-exact parity with Android `MoePackageVerify.computePackageRevision()`
     using the golden SHA-256 vector from `MoePackageVerifyTest.kt`.
  2. Strict `valid_shard_path()` / `normalize_manifest_path()` hygiene parity
     with native `llama_moe::valid_shard_path()`.
  3. On-disk bundle inspection (auto-discovery, deduplication, non-routed entry
     ignoring, missing / 0-byte / directory / symlink-escape rejection).
  4. `SHA256SUMS` parsing, conflict rejection, deterministic canonical JSON,
     explicit `0` / `false` preservation, `--merge-runtime-json`, and `--verify`.
  5. End-to-end native C++ cross-validation via `test-moe-profile --verify-file`
     when `LLAMA_TEST_MOE_PROFILE_BIN` is set (wired in CTest).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "moe"))

import generate_profile as gp  # noqa: E402


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MoeProfileGeneratorTest(unittest.TestCase):
    def _make_sample_bundle(self, root: Path, experts_dir: str = "experts-htp-tiled") -> dict:
        manifest = {
            "entries": [
                {"layer": 0, "tensor_family": "ffn_gate_exps", "repacked_file": "layer_000.bin"},
                {"layer": 0, "tensor_family": "ffn_up_exps", "repacked_file": "layer_000.bin"},
                {"layer": 1, "tensor_family": "ffn_down_exps", "repacked_file": "shards/layer_001.bin"},
                {"layer": 2, "tensor_family": "ffn_gate_up_exps", "repacked_file": "layer_002.bin"},
                {"layer": 2, "tensor_family": "ffn_norm", "repacked_file": "../ignored_non_routed.bin"},
            ]
        }
        manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
        files = {
            "models/main.gguf": b"GGUF-main-model-payload",
            f"{experts_dir}/manifest.json": manifest_bytes,
            f"{experts_dir}/layer_000.bin": b"expert-shard-0",
            f"{experts_dir}/shards/layer_001.bin": b"expert-shard-1",
            f"{experts_dir}/layer_002.bin": b"expert-shard-2",
        }
        for rel, payload in files.items():
            write_bytes(root / rel, payload)
        return files

    def _base_cli_args(self, rev_args: list[str]) -> list[str]:
        return [
            *rev_args,
            "--profile-id", "reviewed-qwen4-16g",
            "--device", "device-a",
            "--soc", "sm8750",
            "--backend", "hexagon",
            "--model-id", "qwen4-35b-a3b-q2k",
            "--quant", "Q2_K",
            "--runtime-compat", "v1",
            "--mode", "text",
            "--ram-tier-gib", "16",
            "--htp-sessions", "2",
            "--context-size", "4096",
            "--budget-mb", "10200",
            "--prefetch", "0",
            "--lookahead-horizon", "2",
            "--cache-slots", "156",
            "--io-threads", "4",
            "--draft-n-max", "3",
            "--spec-io-adaptive", "false",
        ]

    def test_golden_kotlin_package_revision_vector(self) -> None:
        # Exact test vector from Android MoePackageVerifyTest.kt
        entries = [
            ("1" * 64, "./models/main.gguf"),
            ("A" * 64, "experts/layer_000.bin"),
            ("a" * 64, "experts/layer_000.bin"),
        ]
        self.assertEqual(
            gp.compute_package_revision(entries),
            "fa1e7d24c66c2d2814722d8ce45a93fdb15e17a0ffd4c8ec2cf143563b5982d0",
        )
        # Order independence
        self.assertEqual(
            gp.compute_package_revision(list(reversed(entries))),
            "fa1e7d24c66c2d2814722d8ce45a93fdb15e17a0ffd4c8ec2cf143563b5982d0",
        )
        # Reject empty, conflict, invalid digest, traversal, backslash
        with self.assertRaises(ValueError):
            gp.compute_package_revision([])
        with self.assertRaises(ValueError):
            gp.compute_package_revision(entries + [("b" * 64, "experts/layer_000.bin")])
        with self.assertRaises(ValueError):
            gp.compute_package_revision([("z" * 64, "models/main.gguf")])
        with self.assertRaises(ValueError):
            gp.compute_package_revision([("a" * 64, "../main.gguf")])
        with self.assertRaises(ValueError):
            gp.compute_package_revision([("a" * 64, "models\\main.gguf")])

    def test_shard_path_and_manifest_path_validation(self) -> None:
        self.assertTrue(gp.valid_shard_path("layer_000.bin"))
        self.assertTrue(gp.valid_shard_path("shards/layer_000.bin"))
        self.assertEqual(gp.normalize_manifest_path("./models/main.gguf"), "models/main.gguf")
        self.assertIsNone(gp.normalize_manifest_path("././models/main.gguf"))

        unsafe = [
            "",
            ".",
            "..",
            "../outside.bin",
            "/etc/passwd",
            "a\\b.bin",
            "..\\..\\etc\\passwd",
            "a//b.bin",
            "shards/",
            "./layer_000.bin",
            "a/./b.bin",
            "layer_000.bin\x00x",
        ]
        for bad in unsafe:
            self.assertFalse(gp.valid_shard_path(bad), f"expected rejection for {bad!r}")

    def test_bundle_inspection_and_security_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            files = self._make_sample_bundle(bundle)
            rev, hashed, max_layer = gp.inspect_bundle(bundle)
            self.assertEqual(max_layer, 2)
            self.assertEqual(len(hashed), len(files))

            expected_entries = [(sha256_bytes(data), rel) for rel, data in files.items()]
            self.assertEqual(rev, gp.compute_package_revision(expected_entries))

            # Empty 0-byte shard rejected
            write_bytes(bundle / "experts-htp-tiled/layer_002.bin", b"")
            with self.assertRaises(ValueError):
                gp.inspect_bundle(bundle)

            # Directory in place of shard rejected
            (bundle / "experts-htp-tiled/layer_002.bin").unlink()
            (bundle / "experts-htp-tiled/layer_002.bin").mkdir()
            with self.assertRaises(ValueError):
                gp.inspect_bundle(bundle)

            # Missing shard rejected
            (bundle / "experts-htp-tiled/layer_002.bin").rmdir()
            with self.assertRaises(ValueError):
                gp.inspect_bundle(bundle)

            # Symlink escaping into prefix-matching sibling dir ("bundle_outside") rejected
            if hasattr(os, "symlink"):
                outside = Path(tmp) / "bundle_outside"
                write_bytes(outside / "secret.bin", b"outside")
                os.symlink(outside / "secret.bin", bundle / "experts-htp-tiled/layer_002.bin")
                with self.assertRaises(ValueError):
                    gp.inspect_bundle(bundle)

    def test_bundle_unsafe_manifest_repacked_file_rejected(self) -> None:
        for bad_path in ("../escape.bin", "shards\\layer_000.bin", "a//b.bin", "./layer_000.bin", "a\x00b.bin"):
            with tempfile.TemporaryDirectory() as tmp:
                bundle = Path(tmp) / "bundle"
                write_bytes(bundle / "models/main.gguf", b"gguf")
                manifest = {
                    "entries": [
                        {"layer": 0, "tensor_family": "ffn_gate_exps", "repacked_file": bad_path}
                    ]
                }
                write_bytes(bundle / "experts/manifest.json", json.dumps(manifest).encode("utf-8"))
                with self.assertRaises(ValueError):
                    gp.inspect_bundle(bundle)

    def test_cli_generate_deterministic_verify_and_merge_runtime_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            files = self._make_sample_bundle(bundle)

            # 1. Generate from bundle dir -> deterministic sorted-key canonical JSON
            out1 = root / "profile1.json"
            out2 = root / "profile2.json"
            self.assertEqual(gp.main(self._base_cli_args(["--bundle-dir", str(bundle)]) + ["-o", str(out1)]), 0)
            self.assertEqual(gp.main(self._base_cli_args(["--bundle-dir", str(bundle)]) + ["-o", str(out2)]), 0)
            text1 = out1.read_text(encoding="utf-8")
            self.assertEqual(text1, out2.read_text(encoding="utf-8"))

            doc = json.loads(text1)
            prof = doc["moe_profile"]
            self.assertEqual(prof["version"], 1)
            self.assertEqual(prof["profile_id"], "reviewed-qwen4-16g")
            # Explicit 0 and false must be preserved verbatim
            self.assertIs(prof["settings"]["prefetch"], 0)
            self.assertIs(prof["settings"]["spec_io_adaptive"], False)
            self.assertEqual(prof["settings"]["cache_slots"], 156)

            # 2. Generate from equivalent SHA256SUMS -> identical package_revision and output
            sums_path = root / "SHA256SUMS"
            sums_lines = [f"{sha256_bytes(data)}  ./{rel}" for rel, data in sorted(files.items(), reverse=True)]
            sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
            out_sums = root / "profile_sums.json"
            self.assertEqual(gp.main(self._base_cli_args(["--sha256sums", str(sums_path)]) + ["-o", str(out_sums)]), 0)
            self.assertEqual(text1, out_sums.read_text(encoding="utf-8"))

            # 3. Verify mode succeeds against matching bundle & SHA256SUMS
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(gp.main(["--verify", str(out1), "--bundle-dir", str(bundle)]), 0)
                self.assertEqual(gp.main(["--verify", str(out1), "--sha256sums", str(sums_path)]), 0)

            # 4. Verify fails if a shard changes on disk
            write_bytes(bundle / "experts-htp-tiled/layer_002.bin", b"mutated-shard")
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertNotEqual(gp.main(["--verify", str(out1), "--bundle-dir", str(bundle)]), 0)
            self.assertIn("package_revision mismatch", err.getvalue())

            # 5. Merge into existing runtime.json preserves unrelated keys
            runtime_json = root / "runtime.json"
            runtime_json.write_text(json.dumps({"existing_key": "keep_me", "n_ctx": 4096}), encoding="utf-8")
            self.assertEqual(
                gp.main(
                    self._base_cli_args(["--sha256sums", str(sums_path)])
                    + ["--merge-runtime-json", str(runtime_json)]
                ),
                0,
            )
            merged = json.loads(runtime_json.read_text(encoding="utf-8"))
            self.assertEqual(merged["existing_key"], "keep_me")
            self.assertEqual(merged["n_ctx"], 4096)
            self.assertEqual(merged["moe_profile"], prof)

    def test_schema_validation_rejects_invalid_values(self) -> None:
        valid_match = {
            "device": "device-a",
            "soc": "sm8750",
            "backend": "hexagon",
            "model_id": "qwen4-35b-a3b-q2k",
            "quant": "Q2_K",
            "package_revision": "a" * 64,
            "runtime_compat": "v1",
            "mode": "text",
            "ram_tier_gib": 16,
            "htp_sessions": 2,
            "context_size": 4096,
            "budget_mb": 10200,
        }
        valid_settings = {"prefetch": 0, "spec_io_adaptive": False}
        doc = gp.build_profile_document("p1", valid_match, valid_settings)
        gp.validate_profile_document(doc)

        # Reject bool-as-int, float, out-of-range, uppercase hex, empty settings, extra keys
        bad_mutations = [
            lambda d: d["moe_profile"].update({"version": True}),
            lambda d: d["moe_profile"].update({"version": 2}),
            lambda d: d["moe_profile"].update({"profile_id": "bad\nid"}),
            lambda d: d["moe_profile"].update({"extra": 1}),
            lambda d: d["moe_profile"]["match"].update({"backend": "vulkan"}),
            lambda d: d["moe_profile"]["match"].update({"mode": "audio"}),
            lambda d: d["moe_profile"]["match"].update({"package_revision": "A" * 64}),
            lambda d: d["moe_profile"]["match"].update({"htp_sessions": 3}),
            lambda d: d["moe_profile"]["match"].update({"ram_tier_gib": 16.0}),
            lambda d: d["moe_profile"]["match"].update({"ram_tier_gib": True}),
            lambda d: d["moe_profile"]["match"].update({"extra_target": "x"}),
            lambda d: d["moe_profile"].update({"settings": {}}),
            lambda d: d["moe_profile"]["settings"].update({"unknown": 1}),
            lambda d: d["moe_profile"]["settings"].update({"prefetch": 17}),
            lambda d: d["moe_profile"]["settings"].update({"cache_slots": 7}),
            lambda d: d["moe_profile"]["settings"].update({"spec_io_adaptive": 1}),
        ]
        for mutate in bad_mutations:
            copy_doc = json.loads(json.dumps(doc))
            mutate(copy_doc)
            with self.assertRaises(ValueError):
                gp.validate_profile_document(copy_doc)

    def test_native_cpp_cross_validation(self) -> None:
        native_bin = os.environ.get("LLAMA_TEST_MOE_PROFILE_BIN")
        if not native_bin:
            self.skipTest("LLAMA_TEST_MOE_PROFILE_BIN not set")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            self._make_sample_bundle(bundle)
            out = root / "profile.json"
            self.assertEqual(
                gp.main(self._base_cli_args(["--bundle-dir", str(bundle)]) + ["-o", str(out)]),
                0,
            )

            # Generated profile MUST parse and match cleanly in native C++ llama_moe::parse_moe_profile_text()
            proc = subprocess.run(
                [native_bin, "--verify-file", str(out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("verify-file: OK profile_id=reviewed-qwen4-16g", proc.stdout)

            # Merged runtime.json with sibling keys MUST also parse cleanly in native C++
            runtime_json = root / "runtime.json"
            runtime_json.write_text(json.dumps({"other_runtime_field": 123}), encoding="utf-8")
            self.assertEqual(
                gp.main(
                    self._base_cli_args(["--bundle-dir", str(bundle)])
                    + ["--merge-runtime-json", str(runtime_json)]
                ),
                0,
            )
            proc_merged = subprocess.run(
                [native_bin, "--verify-file", str(runtime_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_merged.returncode, 0, msg=f"stderr={proc_merged.stderr}")

            # Mismatched actual target MUST be rejected by native C++
            actual_diff = json.loads(out.read_text(encoding="utf-8"))["moe_profile"]["match"]
            actual_diff["budget_mb"] = 8000
            actual_path = root / "actual_diff.json"
            actual_path.write_text(json.dumps(actual_diff), encoding="utf-8")
            proc_diff = subprocess.run(
                [native_bin, "--verify-file", str(out), str(actual_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_diff.returncode, 0)
            self.assertIn("match mismatch: budget_mb", proc_diff.stderr)

    def test_android_envelope_cross_validation(self) -> None:
        plan_bin = os.environ.get("LLAMA_TEST_MOE_PROFILE_PLAN_BIN")
        if not plan_bin:
            self.skipTest("LLAMA_TEST_MOE_PROFILE_PLAN_BIN not set")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            self._make_sample_bundle(bundle)
            out = root / "profile.json"
            args = [
                "--bundle-dir", str(bundle),
                "--profile-id", "android-qwen4-16g-contract",
                "--device", "test-phone",
                "--soc", "sm8850",
                "--ram-tier-gib", "16",
                "--model-id", "qwen4-35b-a3b-q2k",
                "--quant", "Q2_K",
                "--runtime-compat", "moe-v1",
                "--mode", "text",
                "--htp-sessions", "1",
                "--context-size", "4096",
                "--budget-mb", "10200",
                "--prefetch", "4",
                "--cache-slots", "156",
                "--io-threads", "4",
                "--draft-n-max", "3",
                "--spec-io-adaptive", "false",
                "-o", str(out),
            ]
            self.assertEqual(gp.main(args), 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            match_fields = doc["moe_profile"]["match"]
            kotlin_target = {
                "device": match_fields["device"],
                "soc": match_fields["soc"],
                "ram_tier_gib": match_fields["ram_tier_gib"],
                "model_id": match_fields["model_id"],
                "quant": match_fields["quant"],
                "package_revision": match_fields["package_revision"],
            }

            # 1. Canonical MoeProfile.kt envelope ("document" parsed JSON object) MUST pass match_moe_load + resolve_moe_profile.
            req_doc = root / "request_document.json"
            req_doc.write_text(
                json.dumps({"target": kotlin_target, "draft_file": "draft.gguf", "document": doc}),
                encoding="utf-8",
            )
            proc = subprocess.run([plan_bin, "--verify-envelope", str(req_doc)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn(
                "verify-envelope: OK profile_id=android-qwen4-16g-contract cache=156 prefetch=4 io_threads=4 draft_n_max=3",
                proc.stdout,
            )

            # 2. Backward-compatible "document_text" envelope MUST also pass.
            req_text = root / "request_document_text.json"
            req_text.write_text(
                json.dumps({"target": kotlin_target, "draft_file": "draft.gguf", "document_text": out.read_text(encoding="utf-8")}),
                encoding="utf-8",
            )
            proc_text = subprocess.run([plan_bin, "--verify-envelope", str(req_text)], capture_output=True, text=True, check=False)
            self.assertEqual(proc_text.returncode, 0, msg=f"stdout={proc_text.stdout}\nstderr={proc_text.stderr}")

            # 3. Ambiguous envelope ("document" + "document_text") MUST be rejected.
            req_ambig = root / "request_ambig.json"
            req_ambig.write_text(
                json.dumps({"target": kotlin_target, "draft_file": "draft.gguf", "document": doc, "document_text": out.read_text(encoding="utf-8")}),
                encoding="utf-8",
            )
            proc_ambig = subprocess.run([plan_bin, "--verify-envelope", str(req_ambig)], capture_output=True, text=True, check=False)
            self.assertNotEqual(proc_ambig.returncode, 0)
            self.assertIn("ambiguous profile document", proc_ambig.stderr)


if __name__ == "__main__":
    unittest.main()
