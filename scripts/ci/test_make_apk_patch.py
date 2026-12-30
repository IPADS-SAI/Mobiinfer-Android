#!/usr/bin/env python3
"""Unit tests for scripts/make-apk-patch.py."""

import hashlib
import os
import random
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import importlib.util

spec = importlib.util.spec_from_file_location("make_apk_patch", SCRIPTS_DIR / "make-apk-patch.py")
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)


class MakeApkPatchTest(unittest.TestCase):
    def test_roundtrip_shifted_large_blocks(self):
        rng = random.Random(42)
        blob_a = rng.randbytes(128 * 1024)
        blob_b = rng.randbytes(128 * 1024)
        old_bytes = b"OLD_DEX" * 500 + blob_a + b"OLD_JNI" * 400 + blob_b + b"OLD_SIG" * 64
        new_bytes = b"NEW_DEX_LONGER" * 550 + blob_a + b"NEW_JNI_FIX" * 380 + blob_b + b"NEW_SIG" * 70

        with tempfile.TemporaryDirectory() as td:
            old_p = os.path.join(td, "old.apk")
            new_p = os.path.join(td, "new.apk")
            patch_p = os.path.join(td, "delta.mpatch")
            out_p = os.path.join(td, "rebuilt.apk")
            with open(old_p, "wb") as f:
                f.write(old_bytes)
            with open(new_p, "wb") as f:
                f.write(new_bytes)

            stats = mod.write_patch(old_p, new_p, patch_p, block_size=2048)
            self.assertGreater(stats["copy_bytes"], 240 * 1024)
            self.assertLess(stats["patch_size"], len(new_bytes) // 8)

            got_sha = mod.apply_patch(old_p, patch_p, out_p)
            self.assertEqual(got_sha, hashlib.sha256(new_bytes).hexdigest())
            with open(out_p, "rb") as f:
                self.assertEqual(f.read(), new_bytes)

    def test_roundtrip_zip_apk_layout(self):
        rng = random.Random(7)
        unchanged_so = rng.randbytes(256 * 1024)
        with tempfile.TemporaryDirectory() as td:
            old_p = os.path.join(td, "old.apk")
            new_p = os.path.join(td, "new.apk")
            patch_p = os.path.join(td, "delta.mpatch")
            out_p = os.path.join(td, "rebuilt.apk")

            with zipfile.ZipFile(old_p, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("classes.dex", b"DEX_V1" * 1000)
                zf.writestr("lib/arm64-v8a/libggml-vulkan.so", unchanged_so)
            with zipfile.ZipFile(new_p, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("classes.dex", b"DEX_V2_PATCHED" * 1100)
                zf.writestr("lib/arm64-v8a/libggml-vulkan.so", unchanged_so)

            stats = mod.write_patch(old_p, new_p, patch_p)
            self.assertGreater(stats["copy_bytes"], 250 * 1024)
            self.assertLess(stats["patch_size"], 4096)

            got_sha = mod.apply_patch(old_p, patch_p, out_p)
            self.assertEqual(got_sha, stats["new_sha256"])

    def test_small_files_fallback_to_literal(self):
        with tempfile.TemporaryDirectory() as td:
            old_p = os.path.join(td, "old.bin")
            new_p = os.path.join(td, "new.bin")
            patch_p = os.path.join(td, "delta.mpatch")
            out_p = os.path.join(td, "out.bin")
            with open(old_p, "wb") as f:
                f.write(b"abc")
            with open(new_p, "wb") as f:
                f.write(b"abcdefg")

            stats = mod.write_patch(old_p, new_p, patch_p, block_size=2048)
            got_sha = mod.apply_patch(old_p, patch_p, out_p)
            self.assertEqual(got_sha, stats["new_sha256"])


if __name__ == "__main__":
    unittest.main()
