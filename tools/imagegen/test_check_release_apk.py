"""Offline APK fixtures for the full-release gate. No Android tools required."""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_release_apk import check_release_apk  # noqa: E402


def elf(isa: int = 0, pt_load_align: int = 0x4000) -> bytes:
    data = bytearray(128)
    data[:7] = b"\x7fELF\x01\x01\x01" if isa else b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HH", data, 16, 3, 164 if isa else 183)
    if isa:
        struct.pack_into("<I", data, 28, 52)
        data[36] = isa
        struct.pack_into("<HH", data, 42, 32, 1)
        struct.pack_into("<IIIIIIII", data, 52, 1, 0, 0, 0, 64, 64, 5, 4096)
    else:
        struct.pack_into("<Q", data, 32, 64)
        struct.pack_into("<HH", data, 54, 56, 1)
        struct.pack_into("<IIQQQQQQ", data, 64, 1, 5, 0, 0, 0, 64, 64, pt_load_align)
    return bytes(data)


class ReleaseApkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.apk = Path(tmp.name) / "release.apk"
        self.libs = {f"lib{name}.so": elf() for name in (
            "mobiinfer", "mobi_cpu_probe", "ggml-hexagon", "imagegen", "stable-diffusion", "ggml", "ggml-base",
            "ggml-cpu", "ggml-cpu-v86", "ggml-vulkan", "kleidiai", "llama", "llama-common",
            "mtmd", "omni", "omp",
        )}
        for version in ("73", "75", "79", "81", "85"):
            for prefix in ("", "img-"):
                self.libs[f"libggml-htp-{prefix}v{version}.so"] = elf(int(version, 16))

    def write(self, entries):
        with zipfile.ZipFile(self.apk, "w") as zf:
            for name, data in entries:
                zf.writestr("lib/arm64-v8a/" + name, data)
            zf.writestr("lib/x86_64/libimagegen.so", b"not the right ABI")

    def test_complete_and_each_missing(self):
        self.write(self.libs.items())
        self.assertEqual([], check_release_apk(self.apk))
        for omitted in self.libs:
            with self.subTest(omitted=omitted):
                self.write((k, v) for k, v in self.libs.items() if k != omitted)
                self.assertIn("missing required library: lib/arm64-v8a/" + omitted, check_release_apk(self.apk))

    def test_duplicate_and_invalid_libs(self):
        self.libs["libimagegen.so"] = b""
        self.libs["libggml-htp-img-v81.so"] = elf(0x73)
        self.libs["libggml-htp-v79.so"] = elf()
        self.libs["libggml-hexagon.so"] = elf()[:64]
        self.libs["libggml-cpu-v86.so"] = elf(pt_load_align=0x1000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.write([*self.libs.items(), ("libmobiinfer.so", elf())])
        errors = check_release_apk(self.apk)
        self.assertEqual(6, len(errors))
        for name in ("libimagegen", "img-v81", "htp-v79", "ggml-hexagon", "libggml-cpu-v86", "libmobiinfer"):
            self.assertTrue(any(name in error for error in errors), f"expected error mentioning {name}: {errors}")

    def test_cli_rejects_cpu_only_release(self):
        self.write([("libmobiinfer.so", elf())])
        result = subprocess.run([sys.executable, str(HERE / "check_release_apk.py"), str(self.apk)],
                                capture_output=True, text=True)
        self.assertEqual(1, result.returncode)
        self.assertIn("lib/arm64-v8a/libimagegen.so", result.stderr)


if __name__ == "__main__":
    unittest.main()
