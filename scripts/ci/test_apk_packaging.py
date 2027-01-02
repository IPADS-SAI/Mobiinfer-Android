#!/usr/bin/env python3
"""Unit tests for scripts/ci/check-apk-packaging.py."""
from __future__ import annotations

import importlib.util
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "check-apk-packaging.py"
SPEC = importlib.util.spec_from_file_location("check_apk_packaging", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
apk_check = importlib.util.module_from_spec(SPEC)
sys.modules["check_apk_packaging"] = apk_check
SPEC.loader.exec_module(apk_check)


def _make_elf64_aarch64(pt_load_aligns: list[int], *, machine: int = apk_check.EM_AARCH64) -> bytes:
    """Build a minimal valid little-endian ELF64 binary with given PT_LOAD p_align values."""
    ehdr_size = 64
    phentsize = 56
    phnum = len(pt_load_aligns)
    e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), 2, 1, 1, 0]) + b"\x00" * 8
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        3,          # e_type = ET_DYN
        machine,    # e_machine
        1,          # e_version
        0,          # e_entry
        ehdr_size,  # e_phoff
        0,          # e_shoff
        0,          # e_flags
        ehdr_size,  # e_ehsize
        phentsize,  # e_phentsize
        phnum,      # e_phnum
        0,          # e_shentsize
        0,          # e_shnum
        0,          # e_shstrndx
    )
    phdrs = bytearray()
    for align in pt_load_aligns:
        # Elf64_Phdr: p_type(I), p_flags(I), p_offset(Q), p_vaddr(Q), p_paddr(Q),
        #             p_filesz(Q), p_memsz(Q), p_align(Q)
        phdrs.extend(struct.pack("<IIQQQQQQ", apk_check.PT_LOAD, 5, 0, 0, 0, 64, 64, align))
    return ehdr + bytes(phdrs)


def _make_elf32_qdsp6(isa: int = 0x85) -> bytes:
    """Build a minimal valid little-endian ELF32 Hexagon DSP skel with ISA e_flags."""
    ehdr_size = 52
    phentsize = 32
    e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), 1, 1, 1, 0]) + b"\x00" * 8
    ehdr = e_ident + struct.pack(
        "<HHIIIIIHHHHHH",
        3,                   # e_type = ET_DYN
        apk_check.EM_QDSP6,  # e_machine = EM_QDSP6 (164)
        1,                   # e_version
        0,                   # e_entry
        ehdr_size,           # e_phoff
        0,                   # e_shoff
        isa,                 # e_flags (low byte = Hexagon ISA version)
        ehdr_size,           # e_ehsize
        phentsize,           # e_phentsize
        1,                   # e_phnum
        0,                   # e_shentsize
        0,                   # e_shnum
        0,                   # e_shstrndx
    )
    # Elf32_Phdr: p_type, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_flags, p_align
    phdr = struct.pack("<IIIIIIII", apk_check.PT_LOAD, 0, 0, 0, 64, 64, 5, 4096)
    return ehdr + phdr


def _make_elf32_qdsp6_with_soname(isa: int, soname: str | None) -> bytes:
    """Build an ELF32 Hexagon DSP skel with SHT_DYNAMIC + SHT_STRTAB and optional DT_SONAME."""
    ehdr_size = 52
    phentsize = 32
    shentsize = 40
    strtab = b"\x00" + (soname.encode("utf-8") + b"\x00" if soname is not None else b"unused\x00")
    dyn_entries = []
    if soname is not None:
        dyn_entries.append(struct.pack("<II", apk_check.DT_SONAME, 1))
    dyn_entries.append(struct.pack("<II", apk_check.DT_NULL, 0))
    dyn = b"".join(dyn_entries)

    ph_off = ehdr_size
    str_off = ph_off + phentsize
    dyn_off = str_off + len(strtab)
    pad = (-dyn_off) % 4
    dyn_off += pad
    sh_off = dyn_off + len(dyn)

    e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), 1, 1, 1, 0]) + b"\x00" * 8
    ehdr = e_ident + struct.pack(
        "<HHIIIIIHHHHHH",
        3,                   # e_type = ET_DYN
        apk_check.EM_QDSP6,  # e_machine = EM_QDSP6 (164)
        1,                   # e_version
        0,                   # e_entry
        ph_off,              # e_phoff
        sh_off,              # e_shoff
        isa,                 # e_flags
        ehdr_size,           # e_ehsize
        phentsize,           # e_phentsize
        1,                   # e_phnum
        shentsize,           # e_shentsize
        3,                   # e_shnum (NULL, STRTAB, DYNAMIC)
        0,                   # e_shstrndx
    )
    phdr = struct.pack("<IIIIIIII", apk_check.PT_LOAD, 0, 0, 0, sh_off, sh_off, 5, 4096)
    sh_null = b"\x00" * shentsize
    sh_strtab = struct.pack(
        "<IIIIIIIIII", 0, apk_check.SHT_STRTAB, 0, 0, str_off, len(strtab), 0, 0, 1, 0
    )
    sh_dyn = struct.pack(
        "<IIIIIIIIII", 0, apk_check.SHT_DYNAMIC, 0, 0, dyn_off, len(dyn), 1, 0, 4, 8
    )
    return ehdr + phdr + strtab + (b"\x00" * pad) + dyn + sh_null + sh_strtab + sh_dyn


def _build_full_release_entries() -> dict[str, bytes]:
    entries = {
        f"lib/arm64-v8a/{name}": _make_elf64_aarch64([0x4000, 0x4000])
        for name in apk_check.RELEASE_HOST_LIBS
    }
    for name, isa in apk_check.SKEL_ISA.items():
        entries[f"lib/arm64-v8a/{name}"] = _make_elf32_qdsp6(isa)
    return entries


def _build_apk(apk_path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(apk_path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return apk_path


class ApkPackagingTests(unittest.TestCase):
    def test_valid_cpu_apk_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            apk = _build_apk(
                Path(td) / "app-debug.apk",
                {
                    "lib/arm64-v8a/libmobiinfer.so": _make_elf64_aarch64([0x4000, 0x4000]),
                    "lib/arm64-v8a/libmobi_cpu_probe.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libllama.so": _make_elf64_aarch64([0x4000, 0x10000]),
                    "lib/arm64-v8a/libggml-htp-v85.so": _make_elf32_qdsp6(0x85),
                },
            )
            errors, stats = apk_check.validate_apk_packaging(apk)
            self.assertEqual(errors, [])
            self.assertEqual(stats["arm64_so_count"], 3)
            self.assertEqual(stats["dsp_skel_count"], 1)
            self.assertEqual(apk_check.main([str(apk)]), 0)

    def test_standalone_cpu_probe_required_in_all_builds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            entries = _build_full_release_entries()
            del entries["lib/arm64-v8a/libmobi_cpu_probe.so"]
            apk = _build_apk(Path(td) / "missing-probe.apk", entries)
            for full in (False, True):
                errors, _ = apk_check.validate_apk_packaging(apk, full_release=full)
                self.assertEqual(len(errors), 1)
                self.assertIn("libmobi_cpu_probe.so", errors[0])

    def test_full_release_enforces_all_libs_skel_eflags_and_16kb_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            apk = _build_apk(Path(td) / "release.apk", _build_full_release_entries())
            errors, stats = apk_check.validate_apk_packaging(apk, full_release=True)
            self.assertEqual(errors, [])
            self.assertEqual(stats["arm64_so_count"], len(apk_check.RELEASE_HOST_LIBS))
            self.assertEqual(stats["dsp_skel_count"], len(apk_check.SKEL_ISA))
            self.assertEqual(apk_check.main(["--full-release", str(apk)]), 0)

            # 4 KB alignment on any release library must fail --full-release!
            bad_align = _build_full_release_entries()
            bad_align["lib/arm64-v8a/libggml-cpu-v86.so"] = _make_elf64_aarch64([0x1000])
            apk_4k = _build_apk(Path(td) / "release-4k.apk", bad_align)
            errs_4k, _ = apk_check.validate_apk_packaging(apk_4k, full_release=True)
            self.assertEqual(len(errs_4k), 1)
            self.assertIn("libggml-cpu-v86.so", errs_4k[0])
            self.assertIn("0x1000", errs_4k[0])

            # Mismatched Hexagon e_flags ISA must fail!
            bad_isa = _build_full_release_entries()
            bad_isa["lib/arm64-v8a/libggml-htp-img-v81.so"] = _make_elf32_qdsp6(0x73)
            apk_isa = _build_apk(Path(td) / "release-bad-isa.apk", bad_isa)
            errs_isa, _ = apk_check.validate_apk_packaging(apk_isa, full_release=True)
            self.assertEqual(len(errs_isa), 1)
            self.assertIn("libggml-htp-img-v81.so", errs_isa[0])
            self.assertIn("0x73", errs_isa[0])

    def test_expect_no_imagegen_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean = _build_apk(
                Path(td) / "clean.apk",
                {
                    "lib/arm64-v8a/libmobi_cpu_probe.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libmobiinfer.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libllama.so": _make_elf64_aarch64([0x4000]),
                },
            )
            errs_clean, _ = apk_check.validate_apk_packaging(clean, expect_no_imagegen=True)
            self.assertEqual(errs_clean, [])

            dirty = _build_apk(
                Path(td) / "dirty.apk",
                {
                    "lib/arm64-v8a/libmobi_cpu_probe.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libmobiinfer.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libllama.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libimagegen.so": _make_elf64_aarch64([0x4000]),
                },
            )
            errs_dirty, _ = apk_check.validate_apk_packaging(dirty, expect_no_imagegen=True)
            self.assertTrue(any("unexpected imagegen" in e for e in errs_dirty))

    def test_missing_required_libs_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            apk = _build_apk(
                Path(td) / "missing.apk",
                {
                    "lib/arm64-v8a/libmobi_cpu_probe.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libllama.so": _make_elf64_aarch64([0x4000]),
                },
            )
            errors, _ = apk_check.validate_apk_packaging(apk)
            self.assertEqual(len(errors), 1)
            self.assertIn("libmobiinfer.so", errors[0])

    def test_require_imagegen_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_entries = {
                "lib/arm64-v8a/libmobi_cpu_probe.so": _make_elf64_aarch64([0x4000]),
                "lib/arm64-v8a/libmobiinfer.so": _make_elf64_aarch64([0x4000]),
                "lib/arm64-v8a/libllama.so": _make_elf64_aarch64([0x4000]),
            }
            apk_no_img = _build_apk(Path(td) / "no-img.apk", base_entries)
            errors, _ = apk_check.validate_apk_packaging(apk_no_img, require_imagegen=True)
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("libimagegen.so" in e for e in errors))
            self.assertTrue(any("libstable-diffusion.so" in e for e in errors))

            full_entries = dict(base_entries)
            full_entries["lib/arm64-v8a/libimagegen.so"] = _make_elf64_aarch64([0x4000])
            full_entries["lib/arm64-v8a/libstable-diffusion.so"] = _make_elf64_aarch64([0x4000])
            apk_with_img = _build_apk(Path(td) / "with-img.apk", full_entries)
            errors2, _ = apk_check.validate_apk_packaging(apk_with_img, require_imagegen=True)
            self.assertEqual(errors2, [])

    def test_4kb_pt_load_alignment_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            apk = _build_apk(
                Path(td) / "unaligned.apk",
                {
                    "lib/arm64-v8a/libmobi_cpu_probe.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libmobiinfer.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libllama.so": _make_elf64_aarch64([0x4000, 0x1000]),
                },
            )
            errors, _ = apk_check.validate_apk_packaging(apk)
            self.assertEqual(len(errors), 1)
            self.assertIn("libllama.so", errors[0])
            self.assertIn("0x1000", errors[0])

    def test_corrupt_and_wrong_machine_elf_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            apk = _build_apk(
                Path(td) / "bad-elf.apk",
                {
                    "lib/arm64-v8a/libmobi_cpu_probe.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libmobiinfer.so": b"not-an-elf",
                    "lib/arm64-v8a/libllama.so": _make_elf64_aarch64([0x4000], machine=62),
                    "lib/arm64-v8a/libggml-htp-v81.so": _make_elf64_aarch64([0x4000]),
                    "lib/arm64-v8a/libggml-htp-v85.so": _make_elf64_aarch64(
                        [0x4000], machine=apk_check.EM_QDSP6
                    ),
                },
            )
            errors, _ = apk_check.validate_apk_packaging(apk)
            self.assertEqual(len(errors), 4)
            self.assertTrue(any("libggml-htp-v85.so" in e and "ELF32" in e for e in errors))

    def test_htp_skel_dt_soname_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Matching DT_SONAME passes for both main and imagegen skels.
            good_entries = _build_full_release_entries()
            good_entries["lib/arm64-v8a/libggml-htp-v81.so"] = _make_elf32_qdsp6_with_soname(
                0x81, "libggml-htp-v81.so"
            )
            good_entries["lib/arm64-v8a/libggml-htp-img-v81.so"] = _make_elf32_qdsp6_with_soname(
                0x81, "libggml-htp-img-v81.so"
            )
            apk_good = _build_apk(Path(td) / "good-soname.apk", good_entries)
            errs_good, _ = apk_check.validate_apk_packaging(apk_good, full_release=True)
            self.assertEqual(errs_good, [])

            # Renamed libggml-htp-v81.so packaged as libggml-htp-img-v81.so must FAIL!
            bad_soname = dict(good_entries)
            bad_soname["lib/arm64-v8a/libggml-htp-img-v81.so"] = _make_elf32_qdsp6_with_soname(
                0x81, "libggml-htp-v81.so"
            )
            apk_bad = _build_apk(Path(td) / "bad-soname.apk", bad_soname)
            errs_bad, _ = apk_check.validate_apk_packaging(apk_bad, full_release=True)
            self.assertEqual(len(errs_bad), 1)
            self.assertIn("libggml-htp-img-v81.so", errs_bad[0])
            self.assertIn("DT_SONAME mismatch", errs_bad[0])
            self.assertIn("libggml-htp-v81.so", errs_bad[0])

            # SHT_DYNAMIC without DT_SONAME must FAIL!
            missing_soname = dict(good_entries)
            missing_soname["lib/arm64-v8a/libggml-htp-img-v79.so"] = _make_elf32_qdsp6_with_soname(
                0x79, None
            )
            apk_missing = _build_apk(Path(td) / "missing-soname.apk", missing_soname)
            errs_missing, _ = apk_check.validate_apk_packaging(apk_missing, full_release=True)
            self.assertEqual(len(errs_missing), 1)
            self.assertIn("libggml-htp-img-v79.so", errs_missing[0])
            self.assertIn("missing DT_SONAME", errs_missing[0])

    def test_corrupt_zip_entry_handled_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            apk = Path(td) / "corrupt-crc.apk"
            with zipfile.ZipFile(apk, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("lib/arm64-v8a/libmobiinfer.so", _make_elf64_aarch64([0x4000]))
                zf.writestr("lib/arm64-v8a/libllama.so", _make_elf64_aarch64([0x4000]))
                zf.writestr("lib/arm64-v8a/libmobi_cpu_probe.so", _make_elf64_aarch64([0x4000]))
            # Flip a byte inside the compressed payload of the first entry to trigger CRC/zlib error.
            raw = bytearray(apk.read_bytes())
            # Local file header is 30 bytes + filename len (29 bytes for lib/arm64-v8a/libmobiinfer.so).
            raw[60] ^= 0xFF
            apk.write_bytes(bytes(raw))
            errors, _ = apk_check.validate_apk_packaging(apk)
            self.assertTrue(any("failed to read/decompress" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
