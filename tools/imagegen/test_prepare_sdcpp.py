#!/usr/bin/env python3
"""Host-side unit tests for prepare-sdcpp (v1 + v2) and unified APK imagegen packaging checks."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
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

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PREPARE = HERE / "prepare-sdcpp"

_APK_PACKAGING_PATH = REPO_ROOT / "scripts/ci/check-apk-packaging.py"
_APK_SPEC = importlib.util.spec_from_file_location("check_apk_packaging_unified", _APK_PACKAGING_PATH)
assert _APK_SPEC is not None and _APK_SPEC.loader is not None
apk_packaging = importlib.util.module_from_spec(_APK_SPEC)
sys.modules["check_apk_packaging_unified"] = apk_packaging
_APK_SPEC.loader.exec_module(apk_packaging)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _git(cwd: Path, *args: str) -> str:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY"):
        env.pop(k, None)
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _make_synthetic_submodules(root: Path) -> tuple[Path, Path, str, str, str]:
    """Create minimal real Git checkouts for sdcpp + nested ggml for fast offline tests."""
    gg_src = root / "upstream-ggml"
    gg_src.mkdir(parents=True)
    _git(gg_src, "init", "-q", "--object-format=sha1")
    _git(gg_src, "config", "user.name", "Test")
    _git(gg_src, "config", "user.email", "test@example.com")
    _git(gg_src, "config", "commit.gpgsign", "false")
    (gg_src / "CMakeLists.txt").write_text("# ggml\n", encoding="utf-8")
    (gg_src / "src/ggml-hexagon").mkdir(parents=True)
    (gg_src / "src/ggml-hexagon/ggml-hexagon.cpp").write_text("int hex_ver = 1;\n", encoding="utf-8")
    _git(gg_src, "add", ".")
    _git(gg_src, "commit", "-q", "-m", "ggml base")
    gg_commit = _git(gg_src, "rev-parse", "HEAD")

    sd_dir = root / "sd"
    sd_dir.mkdir(parents=True)
    _git(sd_dir, "init", "-q", "--object-format=sha1")
    _git(sd_dir, "config", "user.name", "Test")
    _git(sd_dir, "config", "user.email", "test@example.com")
    _git(sd_dir, "config", "commit.gpgsign", "false")
    (sd_dir / "CMakeLists.txt").write_text("add_library(stable-diffusion INTERFACE)\n", encoding="utf-8")
    (sd_dir / "src/core").mkdir(parents=True)
    (sd_dir / "src/core/util.cpp").write_text("int util_v = 1;\n", encoding="utf-8")
    (sd_dir / "src/pipeline").mkdir(parents=True)
    (sd_dir / "src/pipeline/diffusion_engine.cpp").write_text("int pipe_v = 1;\n", encoding="utf-8")
    (sd_dir / "src/model/diffusion").mkdir(parents=True)
    (sd_dir / "src/model/diffusion/moss_image.hpp").write_text("int moss_v = 1;\n", encoding="utf-8")
    (sd_dir / "src/model/diffusion/krea2.hpp").write_text("int krea_v = 1;\n", encoding="utf-8")
    _git(sd_dir, "add", ".")
    # Add nested ggml gitlink without needing network/file protocol flags.
    gg_dir = sd_dir / "ggml"
    shutil.copytree(gg_src, gg_dir)
    _git(sd_dir, "update-index", "--add", "--cacheinfo", f"160000,{gg_commit},ggml")
    _git(sd_dir, "commit", "-q", "-m", "sd base")
    sd_commit = _git(sd_dir, "rev-parse", "HEAD")

    # Compute base_tree exactly as prepare-sdcpp does.
    prepare = runpy.run_path(str(PREPARE))
    asm = root / "tmp-base-asm"
    _git(root, "init", "-q", "--object-format=sha1", str(asm))
    sd_obj = _git(sd_dir, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    gg_obj = _git(gg_dir, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    env = prepare["clean_git_env"]({"GIT_ALTERNATE_OBJECT_DIRECTORIES": f"{sd_obj}:{gg_obj}"})
    subprocess.run(["git", "read-tree", f"{sd_commit}^{{tree}}"], cwd=asm, env=env, check=True)
    subprocess.run(["git", "update-index", "--force-remove", "--", "ggml"], cwd=asm, env=env, check=True)
    subprocess.run(["git", "read-tree", "--prefix=ggml/", f"{gg_commit}^{{tree}}"], cwd=asm, env=env, check=True)
    base_tree = subprocess.check_output(["git", "write-tree"], cwd=asm, env=env, text=True).strip()
    shutil.rmtree(asm)
    return sd_dir, gg_dir, sd_commit, gg_commit, base_tree


def _make_synthetic_v2_patches(
    pdir: Path,
    sd_commit: str,
    gg_commit: str,
    base_tree: str,
    *,
    mode: str = "derived",
    pinned_tree: str | None = None,
) -> Path:
    pdir.mkdir(parents=True, exist_ok=True)
    series_toml = (
        "schema_version = 2\n"
        "\n"
        "[[layers]]\n"
        'id = "upstream-fixes"\n'
        'path = "upstream-fixes"\n'
        'mode = "explicit"\n'
        "\n"
        "[[layers]]\n"
        'id = "htp-core"\n'
        'path = "htp-core"\n'
        'mode = "explicit"\n'
        "\n"
        "[[layers]]\n"
        'id = "sdcpp-pipeline"\n'
        'path = "sdcpp-pipeline"\n'
        'mode = "explicit"\n'
        "\n"
        "[models]\n"
        'root = "models"\n'
        'discovery = "lexicographic_disjoint"\n'
    )
    (pdir / "series.toml").write_text(series_toml, encoding="utf-8")

    # upstream-fixes
    l0 = pdir / "upstream-fixes"
    (l0 / "overlays/src/core").mkdir(parents=True)
    (l0 / "layer.toml").write_text(
        'layer_id = "upstream-fixes"\nowned_prefixes = ["src/core/util.cpp", "src/core/physical_cores.h"]\n',
        encoding="utf-8",
    )
    (l0 / "series").write_text("util-fix.patch\n", encoding="utf-8")
    (l0 / "util-fix.patch").write_text(
        "diff --git a/src/core/util.cpp b/src/core/util.cpp\n"
        "--- a/src/core/util.cpp\n"
        "+++ b/src/core/util.cpp\n"
        "@@ -1 +1 @@\n"
        "-int util_v = 1;\n"
        "+int util_v = 2;\n",
        encoding="utf-8",
    )
    (l0 / "overlays/src/core/physical_cores.h").write_text("#pragma once\n", encoding="utf-8")

    # htp-core (includes required sentinel overlay ggml-hexagon-image-skel.h)
    l1 = pdir / "htp-core"
    (l1 / "overlays/ggml/src/ggml-hexagon").mkdir(parents=True)
    (l1 / "layer.toml").write_text(
        'layer_id = "htp-core"\nowned_prefixes = ["ggml/src/ggml-hexagon/"]\n',
        encoding="utf-8",
    )
    (l1 / "series").write_text("hex-driver.patch\n", encoding="utf-8")
    (l1 / "hex-driver.patch").write_text(
        "diff --git a/ggml/src/ggml-hexagon/ggml-hexagon.cpp b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
        "--- a/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
        "+++ b/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
        "@@ -1 +1 @@\n"
        "-int hex_ver = 1;\n"
        "+int hex_ver = 2;\n",
        encoding="utf-8",
    )
    (l1 / "overlays/ggml/src/ggml-hexagon/ggml-hexagon-image-skel.h").write_text(
        "#pragma once\n", encoding="utf-8"
    )

    # sdcpp-pipeline
    l2 = pdir / "sdcpp-pipeline"
    l2.mkdir(parents=True)
    (l2 / "layer.toml").write_text(
        'layer_id = "sdcpp-pipeline"\nowned_prefixes = ["src/pipeline/"]\n',
        encoding="utf-8",
    )
    (l2 / "series").write_text("pipe-fix.patch\n", encoding="utf-8")
    (l2 / "pipe-fix.patch").write_text(
        "diff --git a/src/pipeline/diffusion_engine.cpp b/src/pipeline/diffusion_engine.cpp\n"
        "--- a/src/pipeline/diffusion_engine.cpp\n"
        "+++ b/src/pipeline/diffusion_engine.cpp\n"
        "@@ -1 +1 @@\n"
        "-int pipe_v = 1;\n"
        "+int pipe_v = 2;\n",
        encoding="utf-8",
    )

    # models/moss
    m_moss = pdir / "models/moss"
    m_moss.mkdir(parents=True)
    (m_moss / "layer.toml").write_text(
        'layer_id = "models/moss"\nowned_prefixes = ["src/model/diffusion/moss_"]\n',
        encoding="utf-8",
    )
    (m_moss / "series").write_text("moss-dit.patch\n", encoding="utf-8")
    (m_moss / "moss-dit.patch").write_text(
        "diff --git a/src/model/diffusion/moss_image.hpp b/src/model/diffusion/moss_image.hpp\n"
        "--- a/src/model/diffusion/moss_image.hpp\n"
        "+++ b/src/model/diffusion/moss_image.hpp\n"
        "@@ -1 +1 @@\n"
        "-int moss_v = 1;\n"
        "+int moss_v = 2;\n",
        encoding="utf-8",
    )

    # models/krea2 (empty reserved shell)
    m_krea = pdir / "models/krea2"
    m_krea.mkdir(parents=True)
    (m_krea / "layer.toml").write_text(
        'layer_id = "models/krea2"\nowned_prefixes = ["src/model/diffusion/krea2"]\n',
        encoding="utf-8",
    )
    (m_krea / "series").write_text("# reserved\n", encoding="utf-8")

    root_lock: dict[str, object] = {
        "prepare_version": 2,
        "sd_commit": sd_commit,
        "ggml_commit": gg_commit,
        "base_tree": base_tree,
        "series_toml_file": "series.toml",
        "series_toml_sha256": _sha256(series_toml.encode("utf-8")),
        "source_tree_mode": mode,
        "features": {"build_server": False, "moe_bridge": True, "webm": False, "webp": False},
    }
    if mode == "pinned":
        root_lock["source_tree"] = pinned_tree or ("0" * 40)
    lock_path = pdir / "source.lock"
    lock_path.write_text(json.dumps(root_lock, indent=2) + "\n", encoding="utf-8")
    return lock_path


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

    def test_v2_corrupted_patch_rejected(self) -> None:
        pdir = self.tmp / "patches"
        lock = self._copy_patches(pdir)
        (pdir / "upstream-fixes/ggml-core-ops-and-sched.patch").write_text("tampered\n", encoding="utf-8")
        res = self._run("--lock", str(lock), "--out-dir", str(self.tmp / "out"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("patch digest mismatch", res.stderr)

    def test_v2_corrupted_overlay_rejected(self) -> None:
        pdir = self.tmp / "patches"
        lock = self._copy_patches(pdir)
        (pdir / "upstream-fixes/overlays/src/core/physical_cores.h").write_text("tampered\n", encoding="utf-8")
        res = self._run("--lock", str(lock), "--out-dir", str(self.tmp / "out"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("overlay digest mismatch", res.stderr)

    def test_v2_missing_series_entry_rejected(self) -> None:
        pdir = self.tmp / "patches"
        lock = self._copy_patches(pdir)
        series = pdir / "upstream-fixes/series"
        lines = series.read_text(encoding="utf-8").splitlines()[:-1]
        series.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = self._run("--lock", str(lock), "--out-dir", str(self.tmp / "out"))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("undeclared file", res.stderr)

    def test_v2_undeclared_files_dirs_and_symlinks_rejected(self) -> None:
        # 1. Undeclared patch in layer
        pdir1 = self.tmp / "p1"
        lock1 = self._copy_patches(pdir1)
        (pdir1 / "htp-core/extra-stray.patch").write_text("extra\n", encoding="utf-8")
        r1 = self._run("--lock", str(lock1), "--out-dir", str(self.tmp / "out1"))
        self.assertNotEqual(r1.returncode, 0)
        self.assertIn("undeclared file", r1.stderr)

        # 2. Undeclared file inside overlays/
        pdir2 = self.tmp / "p2"
        lock2 = self._copy_patches(pdir2)
        (pdir2 / "htp-core/overlays/ggml/src/ggml-hexagon/stray.h").write_text("#pragma once\n", encoding="utf-8")
        r2 = self._run("--lock", str(lock2), "--out-dir", str(self.tmp / "out2"))
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("overlay directory mismatch", r2.stderr)

        # 3. Undeclared file at root patches/sdcpp/
        pdir3 = self.tmp / "p3"
        lock3 = self._copy_patches(pdir3)
        (pdir3 / "series").write_text("legacy\n", encoding="utf-8")
        r3 = self._run("--lock", str(lock3), "--out-dir", str(self.tmp / "out3"))
        self.assertNotEqual(r3.returncode, 0)
        self.assertIn("undeclared file", r3.stderr)

        # 4. Undeclared subdirectory at root patches/sdcpp/
        pdir4 = self.tmp / "p4"
        lock4 = self._copy_patches(pdir4)
        (pdir4 / "stray-dir").mkdir()
        r4 = self._run("--lock", str(lock4), "--out-dir", str(self.tmp / "out4"))
        self.assertNotEqual(r4.returncode, 0)
        self.assertIn("undeclared subdirectory", r4.stderr)

        # 5. Symlink inside overlays/
        pdir5 = self.tmp / "p5"
        lock5 = self._copy_patches(pdir5)
        os.symlink("/etc/passwd", pdir5 / "models/krea2/evil-link")
        r5 = self._run("--lock", str(lock5), "--out-dir", str(self.tmp / "out5"))
        self.assertNotEqual(r5.returncode, 0)
        self.assertIn("symlink forbidden", r5.stderr)

        # 6. Empty overlays/ directory
        pdir6 = self.tmp / "p6"
        lock6 = self._copy_patches(pdir6)
        (pdir6 / "models/krea2/overlays").mkdir()
        r6 = self._run("--lock", str(lock6), "--out-dir", str(self.tmp / "out6"))
        self.assertNotEqual(r6.returncode, 0)
        self.assertIn("empty overlays directory", r6.stderr)

    def test_v2_path_traversal_and_numeric_prefix_rejected(self) -> None:
        # 1. Path traversal in series_toml_file
        pdir1 = self.tmp / "t1"
        lock1 = self._copy_patches(pdir1)
        data = json.loads(lock1.read_text(encoding="utf-8"))
        data["series_toml_file"] = "../escape.toml"
        lock1.write_text(json.dumps(data), encoding="utf-8")
        r1 = self._run("--lock", str(lock1), "--out-dir", str(self.tmp / "o1"))
        self.assertNotEqual(r1.returncode, 0)
        self.assertIn("invalid series_toml_file", r1.stderr)

        # 2. Numeric prefix patch rejected
        pdir2 = self.tmp / "t2"
        lock2 = self._copy_patches(pdir2)
        (pdir2 / "models/krea2/series").write_text("001-krea.patch\n", encoding="utf-8")
        (pdir2 / "models/krea2/001-krea.patch").write_text(
            "diff --git a/src/model/diffusion/krea2.hpp b/src/model/diffusion/krea2.hpp\n", encoding="utf-8"
        )
        r2 = self._run("--lock", str(lock2), "--update-lock")
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("numeric prefix forbidden", r2.stderr)

        # 3. Numeric prefix model directory rejected
        pdir3 = self.tmp / "t3"
        lock3 = self._copy_patches(pdir3)
        (pdir3 / "models/10-bad").mkdir()
        r3 = self._run("--lock", str(lock3), "--out-dir", str(self.tmp / "o3"))
        self.assertNotEqual(r3.returncode, 0)
        self.assertIn("numeric prefix forbidden", r3.stderr)

    def test_v2_synthetic_assembly_shadow_overlap_prefixes_update_lock_and_expect_tree(self) -> None:
        sd_dir, gg_dir, sd_commit, gg_commit, base_tree = _make_synthetic_submodules(self.tmp / "repos")
        pdir = self.tmp / "patches-v2"
        lock_path = _make_synthetic_v2_patches(pdir, sd_commit, gg_commit, base_tree, mode="derived")

        # 1. --update-lock populates all per-layer lock.json files and is strictly idempotent.
        r_upd1 = self._run("--lock", str(lock_path), "--update-lock", "--format", "json")
        self.assertEqual(r_upd1.returncode, 0, r_upd1.stderr)
        j_upd1 = json.loads(r_upd1.stdout)
        self.assertEqual(len(j_upd1["updated_files"]), 5)

        r_upd2 = self._run("--lock", str(lock_path), "--update-lock", "--format", "json")
        self.assertEqual(r_upd2.returncode, 0, r_upd2.stderr)
        self.assertEqual(json.loads(r_upd2.stdout)["updated_files"], [])

        # 2. Normal v2 assembly succeeds and returns source_tree.
        out = self.tmp / "out-v2"
        r_ok = self._run(
            "--lock", str(lock_path),
            "--sd-dir", str(sd_dir),
            "--ggml-dir", str(gg_dir),
            "--out-dir", str(out),
            "--format", "json",
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        j_ok = json.loads(r_ok.stdout)
        expected_tree = j_ok["source_tree"]
        self.assertFalse(j_ok["cached"])
        self.assertEqual(j_ok["source_tree_mode"], "derived")

        # 3. --expect-tree positive & negative (fresh, cached, and --verify-export).
        r_exp_ok = self._run(
            "--lock", str(lock_path),
            "--sd-dir", str(sd_dir),
            "--ggml-dir", str(gg_dir),
            "--out-dir", str(out),
            "--expect-tree", expected_tree,
            "--format", "json",
        )
        self.assertEqual(r_exp_ok.returncode, 0, r_exp_ok.stderr)
        self.assertTrue(json.loads(r_exp_ok.stdout)["cached"])

        wrong_tree = "f" * 40 if expected_tree != "f" * 40 else "0" * 40
        r_exp_bad_cache = self._run(
            "--lock", str(lock_path),
            "--sd-dir", str(sd_dir),
            "--ggml-dir", str(gg_dir),
            "--out-dir", str(out),
            "--expect-tree", wrong_tree,
        )
        self.assertNotEqual(r_exp_bad_cache.returncode, 0)
        self.assertIn("source tree mismatch", r_exp_bad_cache.stderr)

        export_dir = Path(j_ok["source_dir"]).parent
        r_ver_ok = self._run("--lock", str(lock_path), "--verify-export", str(export_dir), "--expect-tree", expected_tree)
        self.assertEqual(r_ver_ok.returncode, 0, r_ver_ok.stderr)
        r_ver_bad = self._run("--lock", str(lock_path), "--verify-export", str(export_dir), "--expect-tree", wrong_tree)
        self.assertNotEqual(r_ver_bad.returncode, 0)

        # 4. Per-layer lock isolation: editing models/moss and running --update-lock --layer models/moss
        #    updates ONLY models/moss/lock.json, leaving root source.lock and series.toml untouched.
        root_lock_before = lock_path.read_bytes()
        series_toml_before = (pdir / "series.toml").read_bytes()
        l1_lock_before = (pdir / "htp-core/lock.json").read_bytes()
        (pdir / "models/moss/overlays/src/model/diffusion").mkdir(parents=True)
        (pdir / "models/moss/overlays/src/model/diffusion/moss_extra.hpp").write_text("#pragma once\n", encoding="utf-8")
        r_layer_upd = self._run("--lock", str(lock_path), "--update-lock", "--layer", "models/moss", "--format", "json")
        self.assertEqual(r_layer_upd.returncode, 0, r_layer_upd.stderr)
        self.assertEqual(json.loads(r_layer_upd.stdout)["updated_files"], [str(pdir / "models/moss/lock.json")])
        self.assertEqual(lock_path.read_bytes(), root_lock_before)
        self.assertEqual((pdir / "series.toml").read_bytes(), series_toml_before)
        self.assertEqual((pdir / "htp-core/lock.json").read_bytes(), l1_lock_before)

        # 5. Overlay shadowing an upstream file -> OverlayShadowError.
        pdir_shadow = self.tmp / "patches-shadow"
        shutil.copytree(pdir, pdir_shadow)
        (pdir_shadow / "upstream-fixes/overlays/src/core/util.cpp").write_text("int shadow = 1;\n", encoding="utf-8")
        r_sh_upd = self._run("--lock", str(pdir_shadow / "source.lock"), "--update-lock")
        self.assertEqual(r_sh_upd.returncode, 0, r_sh_upd.stderr)
        r_sh = self._run(
            "--lock", str(pdir_shadow / "source.lock"),
            "--sd-dir", str(sd_dir),
            "--ggml-dir", str(gg_dir),
            "--out-dir", str(self.tmp / "out-shadow"),
        )
        self.assertNotEqual(r_sh.returncode, 0)
        self.assertIn("OverlayShadowError", r_sh.stderr)

        # 6. Cross-layer duplicate overlay across non-model layers rejected upfront in --update-lock & verify.
        pdir_shadow2 = self.tmp / "patches-shadow2"
        shutil.copytree(pdir, pdir_shadow2)
        pipe_lock_before = (pdir_shadow2 / "sdcpp-pipeline/lock.json").read_bytes()
        (pdir_shadow2 / "sdcpp-pipeline/layer.toml").write_text(
            'layer_id = "sdcpp-pipeline"\nowned_prefixes = ["src/pipeline/", "src/core/physical_cores.h"]\n',
            encoding="utf-8",
        )
        (pdir_shadow2 / "sdcpp-pipeline/overlays/src/core").mkdir(parents=True)
        (pdir_shadow2 / "sdcpp-pipeline/overlays/src/core/physical_cores.h").write_text("#pragma once\n", encoding="utf-8")
        r_sh2_upd = self._run("--lock", str(pdir_shadow2 / "source.lock"), "--update-lock")
        self.assertNotEqual(r_sh2_upd.returncode, 0)
        self.assertIn("OverlayShadowError", r_sh2_upd.stderr)
        # Transaction boundary: failed --update-lock leaves sdcpp-pipeline/lock.json untouched.
        self.assertEqual((pdir_shadow2 / "sdcpp-pipeline/lock.json").read_bytes(), pipe_lock_before)
        # Even with a hand-crafted matching lock.json, load_and_verify_lock still rejects cross-layer duplicate overlay.
        manual_lt_sha = _sha256((pdir_shadow2 / "sdcpp-pipeline/layer.toml").read_bytes())
        manual_lk = json.loads(pipe_lock_before.decode("utf-8"))
        manual_lk["layer_toml_sha256"] = manual_lt_sha
        manual_lk["overlays"] = [{
            "path": "src/core/physical_cores.h",
            "mode": "100644",
            "sha256": _sha256(b"#pragma once\n"),
        }]
        (pdir_shadow2 / "sdcpp-pipeline/lock.json").write_text(json.dumps(manual_lk, indent=2) + "\n", encoding="utf-8")
        r_sh2 = self._run(
            "--lock", str(pdir_shadow2 / "source.lock"),
            "--sd-dir", str(sd_dir),
            "--ggml-dir", str(gg_dir),
            "--out-dir", str(self.tmp / "out-shadow2"),
        )
        self.assertNotEqual(r_sh2.returncode, 0)
        self.assertIn("OverlayShadowError", r_sh2.stderr)

        # 7. Cross-model overlap -> CrossModelOverlapError (and --update-lock refuses to write!).
        pdir_xmodel = self.tmp / "patches-xmodel"
        shutil.copytree(pdir, pdir_xmodel)
        krea_lock_before = (pdir_xmodel / "models/krea2/lock.json").read_bytes()
        (pdir_xmodel / "models/krea2/layer.toml").write_text(
            'layer_id = "models/krea2"\nowned_prefixes = ["src/model/diffusion/krea2", "src/model/diffusion/moss_"]\n',
            encoding="utf-8",
        )
        (pdir_xmodel / "models/krea2/overlays/src/model/diffusion").mkdir(parents=True)
        (pdir_xmodel / "models/krea2/overlays/src/model/diffusion/moss_extra.hpp").write_text("#pragma once\n", encoding="utf-8")
        r_xm = self._run("--lock", str(pdir_xmodel / "source.lock"), "--update-lock")
        self.assertNotEqual(r_xm.returncode, 0)
        self.assertIn("CrossModelOverlapError", r_xm.stderr)
        # Transaction boundary: failed --update-lock must not mutate lock.json on disk.
        self.assertEqual((pdir_xmodel / "models/krea2/lock.json").read_bytes(), krea_lock_before)

        # 8. Out-of-bounds owned_prefixes & model touching ggml/ or src/pipeline/ rejected.
        pdir_oob = self.tmp / "patches-oob"
        shutil.copytree(pdir, pdir_oob)
        (pdir_oob / "models/krea2/series").write_text("bad.patch\n", encoding="utf-8")
        (pdir_oob / "models/krea2/bad.patch").write_text(
            "diff --git a/src/model/diffusion/moss_image.hpp b/src/model/diffusion/moss_image.hpp\n"
            "--- a/src/model/diffusion/moss_image.hpp\n"
            "+++ b/src/model/diffusion/moss_image.hpp\n"
            "@@ -1 +1 @@\n"
            "-int moss_v = 1;\n"
            "+int moss_v = 3;\n",
            encoding="utf-8",
        )
        r_oob = self._run("--lock", str(pdir_oob / "source.lock"), "--update-lock")
        self.assertNotEqual(r_oob.returncode, 0)
        self.assertIn("outside owned_prefixes", r_oob.stderr)

        pdir_forbid = self.tmp / "patches-forbid"
        shutil.copytree(pdir, pdir_forbid)
        (pdir_forbid / "models/krea2/layer.toml").write_text(
            'layer_id = "models/krea2"\nowned_prefixes = ["ggml/src/"]\n',
            encoding="utf-8",
        )
        r_forb = self._run("--lock", str(pdir_forbid / "source.lock"), "--update-lock")
        self.assertNotEqual(r_forb.returncode, 0)
        self.assertIn("forbidden owned_prefix", r_forb.stderr)

        # 9. Pinned mode updates and enforces source_tree; derived mode rejects stray source_tree.
        pdir_pin = self.tmp / "patches-pin"
        pin_lock = _make_synthetic_v2_patches(pdir_pin, sd_commit, gg_commit, base_tree, mode="pinned")
        r_pin_upd = self._run(
            "--lock", str(pin_lock),
            "--sd-dir", str(sd_dir),
            "--ggml-dir", str(gg_dir),
            "--update-lock",
            "--format", "json",
        )
        self.assertEqual(r_pin_upd.returncode, 0, r_pin_upd.stderr)
        self.assertEqual(json.loads(pin_lock.read_text())["source_tree"], expected_tree)

        bad_derived = json.loads(lock_path.read_text())
        bad_derived["source_tree"] = expected_tree
        (self.tmp / "bad-derived").mkdir()
        pdir_bd = self.tmp / "bad-derived/patches"
        shutil.copytree(pdir, pdir_bd)
        (pdir_bd / "source.lock").write_text(json.dumps(bad_derived, indent=2) + "\n", encoding="utf-8")
        r_bd = self._run("--lock", str(pdir_bd / "source.lock"), "--out-dir", str(self.tmp / "out-bd"))
        self.assertNotEqual(r_bd.returncode, 0)
        self.assertIn("must not be present", r_bd.stderr)

        # Even explicit `"source_tree": null` is rejected uniformly in derived mode (load + --update-lock).
        bad_derived_null = json.loads(lock_path.read_text())
        bad_derived_null["source_tree"] = None
        (pdir_bd / "source.lock").write_text(json.dumps(bad_derived_null, indent=2) + "\n", encoding="utf-8")
        r_bd_null = self._run("--lock", str(pdir_bd / "source.lock"), "--out-dir", str(self.tmp / "out-bd-null"))
        self.assertNotEqual(r_bd_null.returncode, 0)
        self.assertIn("must not be present", r_bd_null.stderr)
        r_bd_upd = self._run("--lock", str(pdir_bd / "source.lock"), "--update-lock")
        self.assertNotEqual(r_bd_upd.returncode, 0)
        self.assertIn("must not be present", r_bd_upd.stderr)

        # 10. Non-standard -p1 path prefixes (bypassing literal a/ b/) rejected by --update-lock and assembly.
        pdir_nonab = self.tmp / "patches-nonab"
        shutil.copytree(pdir, pdir_nonab)
        (pdir_nonab / "models/krea2/layer.toml").write_text(
            'layer_id = "models/krea2"\nowned_prefixes = ["krea2_dummy/"]\n',
            encoding="utf-8",
        )
        (pdir_nonab / "models/krea2/series").write_text("sneaky.patch\n", encoding="utf-8")
        (pdir_nonab / "models/krea2/sneaky.patch").write_text(
            "--- krea2_dummy/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
            "+++ krea2_dummy/ggml/src/ggml-hexagon/ggml-hexagon.cpp\n"
            "@@ -1 +1 @@\n"
            "-int hex_ver = 1;\n"
            "+int hex_ver = 99;\n",
            encoding="utf-8",
        )
        r_nonab = self._run("--lock", str(pdir_nonab / "source.lock"), "--update-lock")
        self.assertNotEqual(r_nonab.returncode, 0)
        self.assertIn("non-standard patch path prefix", r_nonab.stderr)

    def test_v2_empty_context_line_spaces_header_and_numstat_parser(self) -> None:
        prepare = runpy.run_path(str(PREPARE))

        # 1. Empty context line ("") inside hunk followed by `++ x;` (i.e. `+++ x;` on last hunk line)
        #    must NOT exit hunk early or misparse `x;` as a target path.
        patch_empty_ctx = self.tmp / "empty-ctx.patch"
        patch_empty_ctx.write_text(
            "diff --git a/src/model/diffusion/moss_image.hpp b/src/model/diffusion/moss_image.hpp\n"
            "--- a/src/model/diffusion/moss_image.hpp\n"
            "+++ b/src/model/diffusion/moss_image.hpp\n"
            "@@ -1,3 +1,5 @@\n"
            " void f(int & x) {\n"
            "\n"
            "+    int y = x;\n"
            "+++ x;\n"
            " }\n",
            encoding="utf-8",
        )
        # Also test `+++ x;` as the VERY LAST line of a hunk.
        patch_last_plus = self.tmp / "last-plus.patch"
        patch_last_plus.write_text(
            "diff --git a/src/model/diffusion/moss_image.hpp b/src/model/diffusion/moss_image.hpp\n"
            "--- a/src/model/diffusion/moss_image.hpp\n"
            "+++ b/src/model/diffusion/moss_image.hpp\n"
            "@@ -1,2 +1,3 @@\n"
            " void f(int & x) {\n"
            "\n"
            "+++ x;\n",
            encoding="utf-8",
        )
        self.assertEqual(
            prepare["extract_patch_targets_static"](patch_empty_ctx),
            frozenset({"src/model/diffusion/moss_image.hpp"}),
        )
        self.assertEqual(
            prepare["extract_patch_targets_static"](patch_last_plus),
            frozenset({"src/model/diffusion/moss_image.hpp"}),
        )

        # 2. Unquoted diff --git header with spaces in filename parses cleanly; non-a/ prefix fails.
        self.assertEqual(
            prepare["_parse_diff_git_header"]("a/assets/a lovely cat.png b/assets/a lovely cat.png", "test"),
            ("assets/a lovely cat.png", "assets/a lovely cat.png"),
        )
        with self.assertRaises(prepare["PrepareError"]):
            prepare["_parse_diff_git_header"]("x/foo.c y/foo.c", "test")

        # 3. _parse_numstat_z parses standard, space-containing, and rename records and rejects empty/corrupt output.
        parsed = prepare["_parse_numstat_z"](
            b"1\t1\tassets/a lovely cat.png\x000\t0\t\x00src/old.cpp\x00src/new.cpp\x00",
            "test",
        )
        self.assertEqual(parsed, {"assets/a lovely cat.png", "src/old.cpp", "src/new.cpp"})
        with self.assertRaises(prepare["PrepareError"]):
            prepare["_parse_numstat_z"](b"", "test")

    def test_v1_backward_compatibility(self) -> None:
        sd_dir, gg_dir, sd_commit, gg_commit, base_tree = _make_synthetic_submodules(self.tmp / "repos-v1")
        pdir = self.tmp / "patches-v1"
        pdir.mkdir(parents=True)
        patch_text = (
            "diff --git a/ggml/src/ggml-hexagon/ggml-hexagon-image-skel.h "
            "b/ggml/src/ggml-hexagon/ggml-hexagon-image-skel.h\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/ggml/src/ggml-hexagon/ggml-hexagon-image-skel.h\n"
            "@@ -0,0 +1 @@\n"
            "+#pragma once\n"
        )
        (pdir / "10-skel.patch").write_text(patch_text, encoding="utf-8")
        (pdir / "series").write_text("10-skel.patch\n", encoding="utf-8")

        # Compute expected v1 source_tree via git index.
        prepare = runpy.run_path(str(PREPARE))
        asm = self.tmp / "v1-asm"
        _git(self.tmp, "init", "-q", "--object-format=sha1", str(asm))
        sd_obj = _git(sd_dir, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        gg_obj = _git(gg_dir, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        env = prepare["clean_git_env"]({"GIT_ALTERNATE_OBJECT_DIRECTORIES": f"{sd_obj}:{gg_obj}"})
        subprocess.run(["git", "read-tree", f"{sd_commit}^{{tree}}"], cwd=asm, env=env, check=True)
        subprocess.run(["git", "update-index", "--force-remove", "--", "ggml"], cwd=asm, env=env, check=True)
        subprocess.run(["git", "read-tree", "--prefix=ggml/", f"{gg_commit}^{{tree}}"], cwd=asm, env=env, check=True)
        subprocess.run(["git", "apply", "--cached", str(pdir / "10-skel.patch")], cwd=asm, env=env, check=True)
        v1_tree = subprocess.check_output(["git", "write-tree"], cwd=asm, env=env, text=True).strip()
        shutil.rmtree(asm)

        lock_data = {
            "prepare_version": 1,
            "sd_commit": sd_commit,
            "ggml_commit": gg_commit,
            "base_tree": base_tree,
            "compat_patch_count": 1,
            "compat_tree": v1_tree,
            "source_tree": v1_tree,
            "series_file": "series",
            "series_sha256": _sha256(b"10-skel.patch\n"),
            "patches": [{"name": "10-skel.patch", "sha256": _sha256(patch_text.encode("utf-8"))}],
            "features": {},
        }
        lock_path = pdir / "source.lock"
        lock_path.write_text(json.dumps(lock_data, indent=2) + "\n", encoding="utf-8")

        r_ok = self._run(
            "--lock", str(lock_path),
            "--sd-dir", str(sd_dir),
            "--ggml-dir", str(gg_dir),
            "--out-dir", str(self.tmp / "out-v1"),
            "--format", "json",
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        self.assertEqual(json.loads(r_ok.stdout)["source_tree"], v1_tree)

        # Path traversal in v1 series_file rejected.
        bad_lock = dict(lock_data, series_file="../escape")
        lock_path.write_text(json.dumps(bad_lock), encoding="utf-8")
        r_bad = self._run("--lock", str(lock_path), "--out-dir", str(self.tmp / "out-v1-bad"))
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertIn("invalid series_file", r_bad.stderr)

    def test_minimal_toml_parser_matches_tomllib_on_repo_configs(self) -> None:
        prepare = runpy.run_path(str(PREPARE))
        minimal = prepare["_parse_toml_minimal"]
        toml_files = [REPO_ROOT / "patches/sdcpp/series.toml", *sorted((REPO_ROOT / "patches/sdcpp").glob("**/layer.toml"))]
        self.assertGreaterEqual(len(toml_files), 10)
        for tf in toml_files:
            text = tf.read_text(encoding="utf-8")
            parsed_min = minimal(text)
            if tomllib is not None:
                self.assertEqual(parsed_min, tomllib.loads(text), f"TOML mismatch on {tf}")
        with self.assertRaises(prepare["PrepareError"]):
            minimal('broken = ["unterminated\n')

    def test_missing_submodule_rejected(self) -> None:
        res = self._run(
            "--sd-dir", str(self.tmp / "missing-sd"),
            "--out-dir", str(self.tmp / "out"),
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("missing", res.stderr)
        self.assertIn("git submodule update", res.stderr)

    def test_subdirectory_not_checkout_root_rejected(self) -> None:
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
    def test_cmake_verifies_export_and_rechecks_patch_and_overlay_changes(self) -> None:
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
        lock, layers = prepare["load_and_verify_lock"](lock_path)
        source_key = prepare["compute_source_key"](lock, layers)
        src_tree = prepare["compute_git_tree_id"](src)
        ready = src.parent / "READY"
        ready.write_text(
            json.dumps(
                {
                    "prepare_version": 2,
                    "source_key": source_key,
                    "sd_commit": lock["sd_commit"],
                    "ggml_commit": lock["ggml_commit"],
                    "base_tree": lock["base_tree"],
                    "series_toml_sha256": lock["series_toml_sha256"],
                    "source_tree_mode": lock["source_tree_mode"],
                    "layer_locks": {layer.layer_id: layer.lock_sha256 for layer in layers},
                    "features": lock.get("features", {}),
                    "source_tree": src_tree,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        build = self.tmp / "build"
        configure = [
            "cmake", "-G", "Ninja", "-S", str(project), "-B", str(build),
            f"-DSDCPP_SOURCE_DIR={src}",
        ]
        subprocess.run(configure, check=True, capture_output=True, text=True)

        # 1. Nested .patch edit triggers CMake GLOB_RECURSE reconfigure and fails digest check.
        patch = lock_path.parent / "upstream-fixes/ggml-core-ops-and-sched.patch"
        orig_patch = patch.read_bytes()
        patch.write_bytes(b"changed\n")
        result = subprocess.run(["cmake", "--build", str(build), "--target", "help"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("patch digest mismatch", result.stdout + result.stderr)
        patch.write_bytes(orig_patch)

        # 2. Nested overlay edit also triggers CMake GLOB_RECURSE reconfigure and fails digest check.
        overlay = lock_path.parent / "upstream-fixes/overlays/src/core/physical_cores.h"
        orig_overlay = overlay.read_bytes()
        overlay.write_bytes(b"// changed\n")
        result_ov = subprocess.run(["cmake", "--build", str(build), "--target", "help"], capture_output=True, text=True)
        self.assertNotEqual(result_ov.returncode, 0)
        self.assertIn("overlay digest mismatch", result_ov.stdout + result_ov.stderr)
        overlay.write_bytes(orig_overlay)

        # 3. Unlocked file added into export/src fails offline tree verification.
        (src / "unlocked.cpp").touch()
        result_src = subprocess.run(configure, capture_output=True, text=True)
        self.assertNotEqual(result_src.returncode, 0)
        self.assertIn("integrity/tree verification", result_src.stderr)

    def test_full_replay_cache_determinism_and_concurrency(self) -> None:
        if not (self.sd_dir / "CMakeLists.txt").is_file() or not (self.sd_dir / "ggml/CMakeLists.txt").is_file():
            self.skipTest("third_party/stable-diffusion.cpp submodule not initialized")

        out1 = self.tmp / "out1"
        out2 = self.tmp / "out2"
        r1 = self._run("--out-dir", str(out1), "--format", "json")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        j1 = json.loads(r1.stdout)
        self.assertFalse(j1["cached"])
        self.assertEqual(j1["prepare_version"], 2)

        # Second invocation hits READY cache and honors --expect-tree.
        r1_cached = self._run("--out-dir", str(out1), "--expect-tree", j1["source_tree"], "--format", "json")
        self.assertEqual(r1_cached.returncode, 0, r1_cached.stderr)
        j1_cached = json.loads(r1_cached.stdout)
        self.assertTrue(j1_cached["cached"])
        self.assertEqual(j1["source_tree"], j1_cached["source_tree"])

        # Offline verify-export succeeds.
        export_dir = Path(j1["source_dir"]).parent
        r_ver = self._run("--verify-export", str(export_dir), "--expect-tree", j1["source_tree"], "--format", "json")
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

        # Verify HTP image ABI v2+ and dedicated image-specific SONAME target landed.
        src = Path(j1["source_dir"])
        htp_ops = (src / "ggml/src/ggml-hexagon/htp/htp-ops.h").read_text(encoding="utf-8")
        m_abi = re.search(r"^\s*#\s*define\s+HTP_IMG_IFACE_ABI_VERSION\s+(\d+)u\b", htp_ops, re.MULTILINE)
        self.assertIsNotNone(m_abi, "missing HTP_IMG_IFACE_ABI_VERSION definition")
        assert m_abi is not None
        self.assertGreaterEqual(int(m_abi.group(1)), 2)
        htp_cmake = (src / "ggml/src/ggml-hexagon/htp/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("set(HTP_LIB ggml-htp-img-${DSP_VERSION})", htp_cmake)

    def test_htp_abi_soname_xqf_patch_scoped_to_expected_files(self) -> None:
        patch_path = REPO_ROOT / "patches/sdcpp/htp-core/hexagon-abi-v2-soname-and-xqf.patch"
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
