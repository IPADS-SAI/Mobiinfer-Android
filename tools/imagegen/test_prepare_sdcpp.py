#!/usr/bin/env python3
"""Host-side unit tests for prepare-sdcpp and unified APK imagegen packaging checks."""
from __future__ import annotations

import importlib.util
import json
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PREPARE = HERE / "prepare-sdcpp"

_APK_PACKAGING_PATH = REPO_ROOT / "scripts/ci/check-apk-packaging.py"
_APK_SPEC = importlib.util.spec_from_file_location("check_apk_packaging_unified", _APK_PACKAGING_PATH)
assert _APK_SPEC is not None and _APK_SPEC.loader is not None
apk_packaging = importlib.util.module_from_spec(_APK_SPEC)
sys.modules["check_apk_packaging_unified"] = apk_packaging
_APK_SPEC.loader.exec_module(apk_packaging)


def make_elf64_stub(machine: int, pt_load_align: int = 0x4000) -> bytes:
    header = bytearray(128)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # ELFCLASS64
    header[5] = 1  # ELFDATA2LSB
    struct.pack_into("<HH", header, 16, 3, machine)  # ET_DYN
    struct.pack_into("<Q", header, 32, 64)  # e_phoff
    struct.pack_into("<HH", header, 54, 56, 1)  # e_phentsize, e_phnum
    struct.pack_into("<IIQQQQQQ", header, 64, 1, 5, 0, 0, 0, 64, 64, pt_load_align)
    return bytes(header)


def make_elf32_skel_stub(isa: int) -> bytes:
    header = bytearray(128)
    header[0:4] = b"\x7fELF"
    header[4] = 1  # ELFCLASS32
    header[5] = 1  # ELFDATA2LSB
    struct.pack_into("<HH", header, 16, 3, apk_packaging.EM_QDSP6)
    struct.pack_into("<I", header, 28, 52)
    header[36] = isa
    struct.pack_into("<HH", header, 42, 32, 1)
    struct.pack_into("<IIIIIIII", header, 52, 1, 0, 0, 0, 64, 64, 5, 4096)
    return bytes(header)


def make_apk(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


class TestCheckApkImageLibs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test-apk-libs-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _valid_entries(self) -> dict[str, bytes]:
        entries = {
            "lib/arm64-v8a/libmobiinfer.so": make_elf64_stub(apk_packaging.EM_AARCH64),
            "lib/arm64-v8a/libmobi_cpu_probe.so": make_elf64_stub(apk_packaging.EM_AARCH64),
            "lib/arm64-v8a/libllama.so": make_elf64_stub(apk_packaging.EM_AARCH64),
            "lib/arm64-v8a/libimagegen.so": make_elf64_stub(apk_packaging.EM_AARCH64),
            "lib/arm64-v8a/libstable-diffusion.so": make_elf64_stub(apk_packaging.EM_AARCH64),
            "lib/arm64-v8a/libggml-htp-v79.so": make_elf32_skel_stub(0x79),
            "lib/arm64-v8a/libomp.so": make_elf64_stub(apk_packaging.EM_AARCH64),
        }
        for v in apk_packaging.SKEL_VERSIONS:
            entries[f"lib/arm64-v8a/libggml-htp-img-v{v}.so"] = make_elf32_skel_stub(int(str(v), 16))
        return entries

    def test_valid_apk(self) -> None:
        apk = self.tmp / "valid.apk"
        make_apk(apk, self._valid_entries())
        errs, _ = apk_packaging.validate_apk_packaging(apk, require_imagegen_skels=True)
        self.assertEqual(errs, [])

    def test_missing_skel_rejected(self) -> None:
        entries = self._valid_entries()
        del entries["lib/arm64-v8a/libggml-htp-img-v85.so"]
        apk = self.tmp / "missing.apk"
        make_apk(apk, entries)
        errs, _ = apk_packaging.validate_apk_packaging(apk, require_imagegen_skels=True)
        self.assertTrue(any("libggml-htp-img-v85.so" in e for e in errs))

    def test_wrong_skel_arch_rejected(self) -> None:
        entries = self._valid_entries()
        entries["lib/arm64-v8a/libggml-htp-img-v81.so"] = make_elf64_stub(apk_packaging.EM_AARCH64)
        apk = self.tmp / "wrong-arch.apk"
        make_apk(apk, entries)
        errs, _ = apk_packaging.validate_apk_packaging(apk, require_imagegen_skels=True)
        self.assertTrue(any("Hexagon DSP skel" in e for e in errs))

    def test_empty_lib_rejected(self) -> None:
        entries = self._valid_entries()
        entries["lib/arm64-v8a/libimagegen.so"] = b""
        apk = self.tmp / "empty.apk"
        make_apk(apk, entries)
        errs, _ = apk_packaging.validate_apk_packaging(apk, require_imagegen_skels=True)
        self.assertTrue(any("empty" in e for e in errs))

    def test_expect_absent(self) -> None:
        apk_clean = self.tmp / "clean.apk"
        make_apk(
            apk_clean,
            {
                "lib/arm64-v8a/libmobiinfer.so": make_elf64_stub(apk_packaging.EM_AARCH64),
                "lib/arm64-v8a/libmobi_cpu_probe.so": make_elf64_stub(apk_packaging.EM_AARCH64),
                "lib/arm64-v8a/libllama.so": make_elf64_stub(apk_packaging.EM_AARCH64),
                "lib/arm64-v8a/libggml-htp-v79.so": make_elf32_skel_stub(0x79),
            },
        )
        errs_clean, _ = apk_packaging.validate_apk_packaging(apk_clean, expect_no_imagegen=True)
        self.assertEqual(errs_clean, [])

        apk_dirty = self.tmp / "dirty.apk"
        make_apk(apk_dirty, self._valid_entries())
        errs_dirty, _ = apk_packaging.validate_apk_packaging(apk_dirty, expect_no_imagegen=True)
        self.assertTrue(errs_dirty)


class TestPrepareSdCpp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test-prepare-sdcpp-"))
        self.sd_dir = REPO_ROOT / "third_party/stable-diffusion.cpp"
        self.lock_path = REPO_ROOT / "patches/sdcpp/source.lock"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(PREPARE), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

    def _copy_patches(self, dst: Path) -> Path:
        shutil.copytree(REPO_ROOT / "patches/sdcpp", dst)
        return dst / "source.lock"

    def test_corrupted_patch_rejected(self) -> None:
        pdir = self.tmp / "patches"
        lock = self._copy_patches(pdir)
        (pdir / "10-ggml-core.patch").write_text("tampered\n", encoding="utf-8")
        res = self._run("--lock", str(lock), "--out-dir", str(self.tmp / "out"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("digest mismatch", res.stderr)

    def test_missing_series_entry_rejected(self) -> None:
        pdir = self.tmp / "patches"
        lock = self._copy_patches(pdir)
        series = pdir / "series"
        lines = series.read_text(encoding="utf-8").splitlines()[:-1]
        series.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = self._run("--lock", str(lock), "--out-dir", str(self.tmp / "out"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("series digest mismatch", res.stderr)

    def test_undeclared_patch_rejected(self) -> None:
        pdir = self.tmp / "patches"
        lock = self._copy_patches(pdir)
        (pdir / "99-extra.patch").write_text("extra\n", encoding="utf-8")
        res = self._run("--lock", str(lock), "--out-dir", str(self.tmp / "out"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("undeclared", res.stderr)

    def test_path_traversal_series_rejected(self) -> None:
        pdir = self.tmp / "patches"
        lock = self._copy_patches(pdir)
        data = json.loads(lock.read_text(encoding="utf-8"))
        data["series_file"] = "../escape"
        lock.write_text(json.dumps(data), encoding="utf-8")
        res = self._run("--lock", str(lock), "--out-dir", str(self.tmp / "out"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("invalid series_file", res.stderr)

    def test_missing_submodule_rejected(self) -> None:
        res = self._run(
            "--sd-dir", str(self.tmp / "missing-sd"),
            "--out-dir", str(self.tmp / "out"),
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("missing", res.stderr)
        self.assertIn("git submodule update", res.stderr)

    def test_subdirectory_not_checkout_root_rejected(self) -> None:
        # Source archives and remote build workspaces do not include the parent .git.
        checkout = self.tmp / "checkout"
        subdir = checkout / "nested"
        subdir.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        res = self._run(
            "--sd-dir", str(subdir),
            "--out-dir", str(self.tmp / "out"),
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("subdirectory", res.stderr)

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "requires CMake and Ninja")
    def test_cmake_verifies_export_and_rechecks_patch_changes(self) -> None:
        # A minimal locked export exercises the offline build without any Git checkout.
        prepare = runpy.run_path(str(PREPARE))
        project = self.tmp / "tools/imagegen"
        project.mkdir(parents=True)
        for name in ("CMakeLists.txt", "prepare-sdcpp", "imagegen.cpp", "imagegen.h"):
            shutil.copy2(HERE / name, project)
        lock_path = self._copy_patches(self.tmp / "patches/sdcpp")
        src = self.tmp / "export/src"
        (src / "ggml").mkdir(parents=True)
        (src / "ggml/CMakeLists.txt").touch()
        (src / "CMakeLists.txt").write_text("add_library(stable-diffusion INTERFACE)\n")
        lock = json.loads(lock_path.read_text())
        lock["source_tree"] = prepare["compute_git_tree_id"](src)
        lock_path.write_text(json.dumps(lock))
        ready = src.parent / "READY"
        ready.write_text(json.dumps(dict(lock, source_key=prepare["compute_source_key"](lock))))

        build = self.tmp / "build"
        configure = ["cmake", "-G", "Ninja", "-S", str(project), "-B", str(build),
                     f"-DSDCPP_SOURCE_DIR={src}"]
        subprocess.run(configure, check=True, capture_output=True, text=True)
        patch = lock_path.parent / "10-ggml-core.patch"
        original = patch.read_bytes()
        patch.write_bytes(b"changed\n")
        result = subprocess.run(["cmake", "--build", str(build), "--target", "help"],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("digest mismatch", result.stdout + result.stderr)

        patch.write_bytes(original)
        (src / "unlocked.cpp").touch()
        result = subprocess.run(configure, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("integrity/tree verification", result.stderr)

    def test_full_replay_cache_determinism_and_concurrency(self) -> None:
        if not (self.sd_dir / "CMakeLists.txt").is_file() or not (self.sd_dir / "ggml/CMakeLists.txt").is_file():
            self.skipTest("third_party/stable-diffusion.cpp submodule not initialized")

        out1 = self.tmp / "out1"
        out2 = self.tmp / "out2"
        r1 = self._run("--out-dir", str(out1), "--format", "json")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        j1 = json.loads(r1.stdout)
        self.assertFalse(j1["cached"])

        # Second invocation hits READY cache.
        r1_cached = self._run("--out-dir", str(out1), "--format", "json")
        self.assertEqual(r1_cached.returncode, 0, r1_cached.stderr)
        j1_cached = json.loads(r1_cached.stdout)
        self.assertTrue(j1_cached["cached"])
        self.assertEqual(j1["source_tree"], j1_cached["source_tree"])

        # Offline verify-export succeeds.
        export_dir = Path(j1["source_dir"]).parent
        r_ver = self._run("--verify-export", str(export_dir), "--format", "json")
        self.assertEqual(r_ver.returncode, 0, r_ver.stderr)

        # Output inside submodule is rejected.
        r_in = self._run("--out-dir", str(self.sd_dir / "nested-out"))
        self.assertNotEqual(r_in.returncode, 0)
        self.assertIn("outside both submodule checkouts", r_in.stderr)

        # Concurrent replay into a fresh output directory produces identical result.
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(self._run, "--out-dir", str(out2), "--format", "json") for _ in range(3)]
            results = [f.result() for f in futs]
        for r in results:
            self.assertEqual(r.returncode, 0, r.stderr)
            j = json.loads(r.stdout)
            self.assertEqual(j["source_tree"], j1["source_tree"])
            self.assertEqual(j["source_key"], j1["source_key"])

        # Verify ARCH-03 ABI v2 + image-specific SONAME target landed in the exported tree.
        src = Path(j1["source_dir"])
        htp_ops = (src / "ggml/src/ggml-hexagon/htp/htp-ops.h").read_text(encoding="utf-8")
        self.assertIn("#define HTP_IMG_IFACE_ABI_VERSION 2u", htp_ops)
        htp_cmake = (src / "ggml/src/ggml-hexagon/htp/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("set(HTP_LIB ggml-htp-img-${DSP_VERSION})", htp_cmake)

    def test_arch03_patch_scoped_to_non_duplicate_build_abi_dsp_files(self) -> None:
        patch_path = REPO_ROOT / "patches/sdcpp/111-hexagon-abi-v2-soname-and-xqf.patch"
        self.assertTrue(patch_path.is_file(), f"missing {patch_path}")
        touched = [
            line.split(" b/", 1)[1].strip()
            for line in patch_path.read_text(encoding="utf-8").splitlines()
            if line.startswith("diff --git ")
        ]
        self.assertEqual(
            touched,
            [
                "ggml/src/ggml-hexagon/CMakeLists.txt",
                "ggml/src/ggml-hexagon/htp/CMakeLists.txt",
                "ggml/src/ggml-hexagon/htp/cmake-toolchain.cmake",
                "ggml/src/ggml-hexagon/htp/htp-ops.h",
                "ggml/src/ggml-hexagon/htp/ssm-conv.c",
            ],
        )


if __name__ == "__main__":
    unittest.main()
