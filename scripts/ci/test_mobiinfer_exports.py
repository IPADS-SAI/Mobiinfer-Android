#!/usr/bin/env python3
"""Unit and host compiler integration tests for scripts/ci/check-mobiinfer-exports.py."""
from __future__ import annotations

import ctypes
import importlib.util
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Sequence, Tuple

SCRIPT_PATH = Path(__file__).resolve().parent / "check-mobiinfer-exports.py"
REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("check_mobiinfer_exports", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
exports_check = importlib.util.module_from_spec(SPEC)
sys.modules["check_mobiinfer_exports"] = exports_check
SPEC.loader.exec_module(exports_check)


def _make_elf64_so(
    symbols: Sequence[Tuple[str, int, int, int, int]],
    *,
    endian: str = "<",
    e_type: int = exports_check.ET_DYN,
    e_machine: int = exports_check.EM_AARCH64,
    ei_class: int = exports_check.ELFCLASS64,
    include_dynsym: bool = True,
) -> bytes:
    """Build a minimal ELF64 shared library with explicit .dynsym and .dynstr sections.

    Each tuple in *symbols* is (name, bind, sym_type, vis, shndx).
    """
    ei_data = exports_check.ELFDATA2LSB if endian == "<" else exports_check.ELFDATA2MSB
    e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), ei_class, ei_data, 1, 0]) + b"\x00" * 8

    dynstr = bytearray(b"\x00")
    sym_entries = bytearray(struct.pack(endian + "IBBHQQ", 0, 0, 0, 0, 0, 0))  # STN_UNDEF
    for name, bind, sym_type, vis, shndx in symbols:
        name_off = len(dynstr)
        dynstr.extend(name.encode("utf-8") + b"\x00")
        st_info = ((bind & 0xF) << 4) | (sym_type & 0xF)
        st_other = vis & 0x3
        sym_entries.extend(struct.pack(endian + "IBBHQQ", name_off, st_info, st_other, shndx, 0x1000, 16))

    ehdr_size = 64
    shentsize = 64
    dynstr_off = ehdr_size
    dynsym_off = dynstr_off + len(dynstr)
    pad1 = (-dynsym_off) % 8
    dynsym_off += pad1
    shoff = dynsym_off + len(sym_entries)
    pad2 = (-shoff) % 8
    shoff += pad2

    # Section 0: NULL, Section 1: .dynstr, Section 2: .dynsym (optional)
    shdrs = bytearray()
    shdrs.extend(struct.pack(endian + "IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    shdrs.extend(
        struct.pack(
            endian + "IIQQQQIIQQ",
            0,
            exports_check.SHT_STRTAB,
            2,  # SHF_ALLOC
            0,
            dynstr_off,
            len(dynstr),
            0,
            0,
            1,
            0,
        )
    )
    shnum = 2
    if include_dynsym:
        shdrs.extend(
            struct.pack(
                endian + "IIQQQQIIQQ",
                0,
                exports_check.SHT_DYNSYM,
                2,  # SHF_ALLOC
                0,
                dynsym_off,
                len(sym_entries),
                1,  # sh_link -> .dynstr
                1,  # sh_info
                8,
                24,
            )
        )
        shnum = 3

    ehdr = e_ident + struct.pack(
        endian + "HHIQQQIHHHHHH",
        e_type,
        e_machine,
        1,          # e_version
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        ehdr_size,  # e_ehsize
        0,          # e_phentsize
        0,          # e_phnum
        shentsize,  # e_shentsize
        shnum,      # e_shnum
        0,          # e_shstrndx
    )
    return ehdr + bytes(dynstr) + (b"\x00" * pad1) + bytes(sym_entries) + (b"\x00" * pad2) + bytes(shdrs)


class MobiinferExportsUnitTests(unittest.TestCase):
    def test_cmake_source_paths_expand_variables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo_root = Path(td).resolve() / "repo with spaces"
            cpp_dir = repo_root / exports_check.APP_CPP_REL
            cpp_dir.mkdir(parents=True)
            cmake = """
set(LLAMA_SRC ${CMAKE_CURRENT_LIST_DIR}/../../../../../../)
set(PORTABLE_SRC "${LLAMA_SRC}/src/llama-moe-portable")
set(PROBE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/cpu features.cc")
add_library(mobiinfer SHARED local.cpp ${LLAMA_SRC}/src/engine.cpp "${PORTABLE_SRC}/provider.cpp")
add_library(mobi_cpu_probe SHARED "${PROBE_SRC}")
"""
            cmake_vars = exports_check._extract_cmake_vars(cmake, cpp_dir)
            for target, expected in (
                ("mobiinfer", [
                    cpp_dir / "local.cpp",
                    repo_root / "src/engine.cpp",
                    repo_root / "src/llama-moe-portable/provider.cpp",
                ]),
                ("mobi_cpu_probe", [cpp_dir / "cpu features.cc"]),
            ):
                with self.subTest(target=target):
                    sources = exports_check._extract_cmake_target_sources(cmake, target, cmake_vars)
                    self.assertEqual([(cpp_dir / src).resolve() for src in sources], expected)

    def test_repo_static_config_and_contracts_pass(self) -> None:
        contracts, errors = exports_check.derive_repo_export_contracts(REPO_ROOT)
        self.assertEqual(errors, [])
        self.assertIn("mobiinfer", contracts)
        self.assertIn("mobi_cpu_probe", contracts)

        mobi = contracts["mobiinfer"]
        probe = contracts["mobi_cpu_probe"]
        # Avoid hardcoding exact repo-wide JNI totals so sibling PRs that add
        # legitimate Kotlin external fun + C++ JNIEXPORT pairs stay green.
        self.assertGreaterEqual(len(mobi), 60)
        self.assertGreaterEqual(len(probe), 2)
        for required in (
            "Java_com_mobiinfer_demo_LlamaEngine_init",
            "Java_com_mobiinfer_demo_LlamaEngineKt_nativeSetFilesDir",
            "Java_com_mobiinfer_demo_TtsEngine_nativeInitOmni",
            "Java_com_mobiinfer_demo_DeviceCapabilityProbeNative_probeJson",
            "mobi_sd_moe_create_session_v1",
            "mobi_sd_moe_get_provider_v1",
            "mobi_sd_moe_reported_bytes_v1",
            "mobi_sd_moe_destroy_session_v1",
        ):
            self.assertIn(required, mobi)
        for required_probe in (
            "Java_com_mobiinfer_demo_CpuFeatures_nativeArm64FeatureMask",
            "Java_com_mobiinfer_demo_DeviceCapabilityProbeNative_nativeRestrictBackends",
        ):
            self.assertIn(required_probe, probe)
        self.assertEqual(exports_check.main(["--repo-root", str(REPO_ROOT), "--check-config"]), 0)

    def test_static_config_handles_legitimate_new_jni_and_rejects_bypasses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_repo = Path(td)
            cpp_dst = fake_repo / exports_check.APP_CPP_REL
            java_dst = fake_repo / exports_check.APP_JAVA_REL
            shutil.copytree(REPO_ROOT / exports_check.APP_CPP_REL, cpp_dst)
            shutil.copytree(REPO_ROOT / exports_check.APP_JAVA_REL, java_dst)
            portable_provider = Path("src/llama-moe-portable/provider.cpp")
            (fake_repo / portable_provider).parent.mkdir(parents=True)
            shutil.copyfile(REPO_ROOT / portable_provider, fake_repo / portable_provider)

            base_contracts, base_errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertEqual(base_errs, [])
            base_count = len(base_contracts["mobiinfer"])

            # 0. Legitimately adding a new Kotlin external fun + matching C++ JNIEXPORT passes
            #    and increments the derived contract by exactly 1.
            kt_extra = java_dst / "com/mobiinfer/demo/DeviceCapabilityProbeNative.kt"
            orig_kt = kt_extra.read_text(encoding="utf-8")
            cap_cpp = cpp_dst / "capability_probe_jni.cpp"
            orig_cap = cap_cpp.read_text(encoding="utf-8")
            kt_extra.write_text(
                orig_kt.replace(
                    "external fun probeJson(",
                    "external fun syntheticExtraProbe(): Int\n    external fun probeJson(",
                    1,
                ),
                encoding="utf-8",
            )
            cap_cpp.write_text(
                orig_cap
                + '\nextern "C" JNIEXPORT jint JNICALL\n'
                + "Java_com_mobiinfer_demo_DeviceCapabilityProbeNative_syntheticExtraProbe(JNIEnv *, jclass) { return 0; }\n",
                encoding="utf-8",
            )
            added_contracts, added_errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertEqual(added_errs, [])
            self.assertEqual(len(added_contracts["mobiinfer"]), base_count + 1)
            self.assertIn(
                "Java_com_mobiinfer_demo_DeviceCapabilityProbeNative_syntheticExtraProbe",
                added_contracts["mobiinfer"],
            )
            kt_extra.write_text(orig_kt, encoding="utf-8")
            cap_cpp.write_text(orig_cap, encoding="utf-8")

            # 1. Removing CXX_VISIBILITY_PRESET hidden or --exclude-libs,ALL is caught.
            cmake_path = cpp_dst / "CMakeLists.txt"
            orig_cmake = cmake_path.read_text(encoding="utf-8")
            cmake_path.write_text(
                orig_cmake.replace("CXX_VISIBILITY_PRESET hidden", "CXX_VISIBILITY_PRESET default", 1),
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("CXX_VISIBILITY_PRESET hidden" in e for e in errs))

            cmake_path.write_text(orig_cmake.replace("-Wl,--exclude-libs,ALL", ""), encoding="utf-8")
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("--exclude-libs,ALL" in e for e in errs))

            # 2. Binding ${CMAKE_PROJECT_NAME} to the wrong version script or LINK_DEPENDS is caught.
            cmake_path.write_text(
                orig_cmake.replace(
                    '"-Wl,--version-script=${_mobiinfer_map}"',
                    '"-Wl,--version-script=${_mobi_cpu_probe_map}"',
                ),
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("version-script binds" in e and "mobiinfer.map" in e for e in errs))

            cmake_path.write_text(
                orig_cmake.replace(
                    'LINK_DEPENDS "${_mobiinfer_map}"',
                    'LINK_DEPENDS "${_mobi_cpu_probe_map}"',
                ),
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("LINK_DEPENDS" in e and "mobiinfer.map" in e for e in errs))
            cmake_path.write_text(orig_cmake, encoding="utf-8")

            # 3. Version script bypasses: removing `local: *;`, inserting `*;` or `llama_*;` in `global:`,
            #    or placing a required pattern in `local:` are all caught.
            map_path = cpp_dst / "mobiinfer.map"
            orig_map = map_path.read_text(encoding="utf-8")
            for bad_map, needle in (
                (orig_map.replace("local:\n        *;", ""), "local"),
                (orig_map.replace("global:\n", "global:\n        *;\n"), "disallowed pattern `*;`"),
                (orig_map.replace("global:\n", "global:\n        llama_*;\n"), "disallowed pattern `llama_*;`"),
                ("{\n    global:\n        Java_com_mobiinfer_demo_*;\n        JNI_On*;\n    local:\n        mobi_sd_moe_*_v1;\n        *;\n};\n", "missing required pattern `mobi_sd_moe_*_v1;`"),
            ):
                map_path.write_text(bad_map, encoding="utf-8")
                _, errs = exports_check.derive_repo_export_contracts(fake_repo)
                self.assertTrue(any(needle in e for e in errs), f"expected `{needle}` in {errs}")
            map_path.write_text(orig_map, encoding="utf-8")

            # 4. Adding an unexported dlsym symbol in image_jni.cpp is caught.
            img_path = cpp_dst / "image_jni.cpp"
            orig_img = img_path.read_text(encoding="utf-8")
            img_path.write_text(
                orig_img + '\n// test\nstatic void * _x = dlsym(nullptr, "mobi_sd_moe_missing_v1");\n',
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("mobi_sd_moe_missing_v1" in e for e in errs))
            img_path.write_text(orig_img, encoding="utf-8")

            # 5. Dropping MOBI_SD_MOE_EXPORT from moe_sd_provider.cpp is caught.
            prov_path = cpp_dst / "moe_sd_provider.cpp"
            orig_prov = prov_path.read_text(encoding="utf-8")
            prov_path.write_text(
                orig_prov.replace(
                    "MOBI_SD_MOE_EXPORT uint64_t mobi_sd_moe_reported_bytes_v1",
                    "uint64_t mobi_sd_moe_reported_bytes_v1",
                ),
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("mobi_sd_moe_reported_bytes_v1" in e and "visibility" in e for e in errs))
            prov_path.write_text(orig_prov, encoding="utf-8")

            # 6. Dropping JNIEXPORT from an adjacent JNI function is caught.
            cpu_path = cpp_dst / "cpu_features_jni.cpp"
            orig_cpu = cpu_path.read_text(encoding="utf-8")
            cpu_path.write_text(
                orig_cpu.replace('extern "C" JNIEXPORT jint JNICALL', 'extern "C" jint JNICALL'),
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("nativeRestrictBackends" in e and "JNIEXPORT" in e for e in errs))
            cpu_path.write_text(orig_cpu, encoding="utf-8")

            # 7. Lexical edge cases for `extern "C"` tracking:
            #    (a) A `"}"` string literal inside `extern "C" { ... }` must NOT break brace tracking.
            omni_path = cpp_dst / "omni_jni.cpp"
            orig_omni = omni_path.read_text(encoding="utf-8")
            omni_path.write_text(
                orig_omni.replace('extern "C" {', 'extern "C" {\nstatic const char * kJsonClose = "}";\n', 1),
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertEqual(errs, [])
            omni_path.write_text(orig_omni, encoding="utf-8")

            #    (b) A raw string literal `R"(extern "C" {)"` must NOT fake an enclosing extern "C" block.
            cpu_path.write_text(
                orig_cpu.replace(
                    'extern "C" JNIEXPORT jint JNICALL',
                    'static const char * kRawFake = R"(extern "C" {)";\nJNIEXPORT jint JNICALL',
                ),
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertTrue(any("nativeRestrictBackends" in e and 'extern "C"' in e for e in errs))
            cpu_path.write_text(orig_cpu, encoding="utf-8")

            #    (c) Forward declarations without a `{` body are ignored (not counted as exports).
            cap_cpp.write_text(
                'extern "C" JNIEXPORT void JNICALL Java_com_mobiinfer_demo_Ghost_onlyDecl(JNIEnv *, jclass);\n'
                + orig_cap,
                encoding="utf-8",
            )
            _, errs = exports_check.derive_repo_export_contracts(fake_repo)
            self.assertEqual(errs, [])

    def test_synthetic_elf64_valid_and_failure_cases(self) -> None:
        expected = {
            "Java_com_mobiinfer_demo_LlamaEngine_init",
            "mobi_sd_moe_create_session_v1",
        }
        good_syms = [
            ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
            ("mobi_sd_moe_create_session_v1", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
            ("llama_decode", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, exports_check.SHN_UNDEF),
        ]
        for endian in ("<", ">"):
            so = _make_elf64_so(good_syms, endian=endian)
            errs, stats = exports_check.validate_so_exports(
                so, expected, expected_machine=exports_check.EM_AARCH64
            )
            self.assertEqual(errs, [])
            self.assertEqual(stats["defined_count"], 2)
            self.assertEqual(stats["undefined_count"], 1)
            self.assertEqual(stats["unexpected_count"], 0)

        # Missing required symbol -> fail.
        missing_so = _make_elf64_so([good_syms[0]])
        errs, _ = exports_check.validate_so_exports(missing_so, expected)
        self.assertEqual(len(errs), 1)
        self.assertIn("mobi_sd_moe_create_session_v1", errs[0])

        # Wrong bind/vis/type on contract symbol -> fail.
        for bad_entry in (
            ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_WEAK, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
            ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_LOCAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
            ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_HIDDEN, 14),
            ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_PROTECTED, 14),
            ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_OBJECT, exports_check.STV_DEFAULT, 14),
            ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, exports_check.SHN_UNDEF),
        ):
            so = _make_elf64_so([bad_entry, good_syms[1]])
            errs, _ = exports_check.validate_so_exports(so, expected)
            self.assertTrue(errs, f"expected error for {bad_entry}")

        # Leaked internal symbols -> fail.
        for leak in (
            "llama_decode",
            "ggml_init",
            "voxcpm2_snake",
            "mtmd_init_from_file",
            "_ZN8nlohmann16json_abi_v3_12_010basic_jsonEv",
            "_ZTINSt6__ndk110__function6__baseIFvvEEE",
        ):
            leaked_so = _make_elf64_so(
                good_syms + [(leak, exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14)]
            )
            errs, stats = exports_check.validate_so_exports(leaked_so, expected)
            self.assertTrue(any(leak in e for e in errs))
            self.assertEqual(stats["unexpected_count"], 1)

    def test_malformed_elf_and_apk_errors_fail_cleanly(self) -> None:
        expected = {"Java_com_mobiinfer_demo_LlamaEngine_init"}
        for raw in (
            b"",
            b"not-an-elf",
            _make_elf64_so([], ei_class=1),
            _make_elf64_so([], e_type=2),
            _make_elf64_so([], include_dynsym=False),
            _make_elf64_so([])[:80],
        ):
            errs, _ = exports_check.validate_so_exports(raw, expected)
            self.assertEqual(len(errs), 1)

        with tempfile.TemporaryDirectory() as td:
            contracts = {
                "mobiinfer": {"Java_com_mobiinfer_demo_LlamaEngine_init", "mobi_sd_moe_create_session_v1"},
                "mobi_cpu_probe": {"Java_com_mobiinfer_demo_CpuFeatures_nativeArm64FeatureMask"},
            }
            mobi_so = _make_elf64_so([
                ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
                ("mobi_sd_moe_create_session_v1", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
            ])
            probe_so = _make_elf64_so([
                ("Java_com_mobiinfer_demo_CpuFeatures_nativeArm64FeatureMask", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
            ])

            apk_ok = Path(td) / "ok.apk"
            with zipfile.ZipFile(apk_ok, "w") as zf:
                zf.writestr("lib/arm64-v8a/libmobiinfer.so", mobi_so)
                zf.writestr("lib/arm64-v8a/libmobi_cpu_probe.so", probe_so)
            errs, stats = exports_check.validate_apk_exports(apk_ok, contracts)
            self.assertEqual(errs, [])
            self.assertEqual(stats["mobiinfer"]["defined_count"], 2)
            self.assertEqual(stats["mobi_cpu_probe"]["defined_count"], 1)

            # Wrong architecture (EM_X86_64=62) in lib/arm64-v8a/ -> rejected!
            x86_mobi = _make_elf64_so(
                [
                    ("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
                    ("mobi_sd_moe_create_session_v1", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
                ],
                e_machine=62,
            )
            x86_probe = _make_elf64_so(
                [
                    ("Java_com_mobiinfer_demo_CpuFeatures_nativeArm64FeatureMask", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14),
                ],
                e_machine=62,
            )
            apk_wrong_arch = Path(td) / "wrong-arch.apk"
            with zipfile.ZipFile(apk_wrong_arch, "w") as zf:
                zf.writestr("lib/arm64-v8a/libmobiinfer.so", x86_mobi)
                zf.writestr("lib/arm64-v8a/libmobi_cpu_probe.so", x86_probe)
            errs, _ = exports_check.validate_apk_exports(apk_wrong_arch, contracts)
            self.assertEqual(len(errs), 2)
            self.assertTrue(all("e_machine=62" in e for e in errs))

            # Missing libmobi_cpu_probe.so -> fail.
            apk_missing = Path(td) / "missing.apk"
            with zipfile.ZipFile(apk_missing, "w") as zf:
                zf.writestr("lib/arm64-v8a/libmobiinfer.so", mobi_so)
            errs, _ = exports_check.validate_apk_exports(apk_missing, contracts)
            self.assertTrue(any("libmobi_cpu_probe.so" in e for e in errs))

            # Corrupt ZIP -> fail cleanly.
            bad_apk = Path(td) / "bad.apk"
            bad_apk.write_bytes(b"corrupt")
            errs, _ = exports_check.validate_apk_exports(bad_apk, contracts)
            self.assertTrue(any("invalid APK/ZIP" in e for e in errs))

            # Corrupt compressed ZIP CRC -> fail cleanly.
            bad_crc_apk = Path(td) / "bad-crc.apk"
            with zipfile.ZipFile(bad_crc_apk, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("lib/arm64-v8a/libmobiinfer.so", mobi_so)
                zf.writestr("lib/arm64-v8a/libmobi_cpu_probe.so", probe_so)
            raw_zip = bytearray(bad_crc_apk.read_bytes())
            raw_zip[62] ^= 0xFF
            bad_crc_apk.write_bytes(bytes(raw_zip))
            errs, _ = exports_check.validate_apk_exports(bad_crc_apk, contracts)
            self.assertTrue(any("failed to read/decompress" in e for e in errs))

            # CLI must exit non-zero on invalid SO/APK.
            self.assertNotEqual(exports_check.main(["--repo-root", str(REPO_ROOT), "--apk", str(bad_apk)]), 0)
            missing_so_path = Path(td) / "does-not-exist.so"
            self.assertNotEqual(exports_check.main(["--repo-root", str(REPO_ROOT), "--so", str(missing_so_path)]), 0)

        # Boundary ELF64 corruption: bad sh_link, non-STRTAB, missing NUL, out-of-range st_name.
        base_so = bytearray(
            _make_elf64_so([("Java_com_mobiinfer_demo_LlamaEngine_init", exports_check.STB_GLOBAL, exports_check.STT_FUNC, exports_check.STV_DEFAULT, 14)])
        )
        e_shoff = struct.unpack_from("<Q", base_so, 40)[0]
        bad_link = bytearray(base_so)
        struct.pack_into("<I", bad_link, e_shoff + 2 * 64 + 40, 99)
        errs, _ = exports_check.validate_so_exports(bytes(bad_link), expected)
        self.assertTrue(any("sh_link" in e for e in errs))

        bad_strtab_type = bytearray(base_so)
        struct.pack_into("<I", bad_strtab_type, e_shoff + 2 * 64 + 40, 0)
        errs, _ = exports_check.validate_so_exports(bytes(bad_strtab_type), expected)
        self.assertTrue(any("SHT_STRTAB" in e for e in errs))

        dynstr_off, dynstr_sz = struct.unpack_from("<QQ", base_so, e_shoff + 1 * 64 + 24)
        no_nul = bytearray(base_so)
        no_nul[dynstr_off + dynstr_sz - 1] = ord("X")
        errs, _ = exports_check.validate_so_exports(bytes(no_nul), expected)
        self.assertTrue(any("NUL-terminated" in e for e in errs))

        dynsym_off = struct.unpack_from("<Q", base_so, e_shoff + 2 * 64 + 24)[0]
        bad_stname = bytearray(base_so)
        struct.pack_into("<I", bad_stname, dynsym_off + 24, dynstr_sz + 10)
        errs, _ = exports_check.validate_so_exports(bytes(bad_stname), expected)
        self.assertTrue(any("st_name" in e for e in errs))

    @unittest.skipUnless(platform.system() == "Linux", "ELF linker integration test requires Linux")
    def test_host_linker_red_to_green_with_real_version_script_and_dlopen(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        ar = shutil.which("ar")
        if not cxx or not ar:
            self.skipTest("host C++ compiler or ar not available")

        cpp_dir = REPO_ROOT / exports_check.APP_CPP_REL
        vendor_dir = REPO_ROOT / "vendor"
        map_file = cpp_dir / "mobiinfer.map"
        self.assertTrue(map_file.is_file())
        self.assertTrue((cpp_dir / "cross_dso_json_error.h").is_file())

        expected = {
            "Java_com_mobiinfer_demo_LlamaEngine_init",
            "mobi_sd_moe_create_session_v1",
        }

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            # Shared dependency DSO mimicking libllama-common.so throwing real nlohmann::json
            # exceptions as well as std:: and unknown exceptions across the DSO boundary.
            (work / "shared_dep.cpp").write_text(
                """
#include <nlohmann/json.hpp>
#include <new>
#include <stdexcept>
#include <string>

struct UnknownForeignError {};

extern "C" __attribute__((visibility("default"))) int shared_dep_throw_mode(int mode) {
    if (mode == 2) throw std::runtime_error("dep runtime error");
    if (mode == 3) throw std::invalid_argument("dep invalid arg");
    if (mode == 4) throw std::bad_alloc();
    if (mode == 5) throw UnknownForeignError{};
    if (mode == 10) { auto j = nlohmann::json::parse("{bad"); return j.empty() ? 0 : 1; }
    if (mode == 11) { nlohmann::json j = 123; return static_cast<int>(j.get<std::string>().size()); }
    if (mode == 12) { nlohmann::json j = nlohmann::json::object(); return j.at("missing").get<int>(); }
    if (mode == 13) { nlohmann::json j = {1, 2}; nlohmann::json other = {3}; j.erase(other.begin()); return 0; }
    if (mode == 14) { throw nlohmann::json::other_error::create(501, "other", nullptr); }
    if (mode == 15) { throw std::runtime_error("[json.exception.parse_error.101] spoofed"); }
    return 7;
}
""",
                encoding="utf-8",
            )
            # Static archive simulating moe_server_core + llama/ggml/voxcpm2/mtmd + std::function RTTI
            # and exercising the production cross_dso_json_error.h classifier directly.
            (work / "static_dep.cpp").write_text(
                """
#include "cross_dso_json_error.h"

#include <functional>
#include <new>
#include <stdexcept>
#include <string>

extern "C" int shared_dep_throw_mode(int mode);

struct BaseResult { virtual ~BaseResult() = default; virtual int code() const { return 1; } };
struct DerivedResult : BaseResult { int code() const override { return 42; } };

extern "C" int llama_internal_leak(int x) { return x + 1; }
extern "C" int ggml_internal_leak(int x) { return x + 2; }
extern "C" int voxcpm2_internal_leak(int x) { return x + 3; }
extern "C" int mtmd_internal_leak(int x) { return x + 4; }

int internal_server_dispatch(int mode) {
    std::function<int(int)> fn = [](int v) { return v * 2; };
    BaseResult * res = new DerivedResult();
    int out = 0;
    try {
        if (mode == 1) {
            throw std::runtime_error("simulated internal error");
        }
        if (mode >= 2) {
            out = shared_dep_throw_mode(mode);
        } else {
            auto * derived = dynamic_cast<DerivedResult *>(res);
            out = derived ? fn(derived->code()) : -1;
        }
    } catch (const std::bad_alloc &) {
        out = -103;
    } catch (const std::invalid_argument &) {
        out = -102;
    } catch (const std::exception & e) {
        // Test the exact production helper directly (bypassing catch(nlohmann::json::exception)
        // to simulate Android libc++abi pointer-only type_info non-matching across DSOs).
        out = mobiinfer::is_nlohmann_json_exception(e) ? 400 : -99;
    } catch (...) {
        out = -104;
    }
    delete res;
    return out;
}
""",
                encoding="utf-8",
            )
            (work / "jni_entry.cpp").write_text(
                """
extern "C" int llama_internal_leak(int x);
int internal_server_dispatch(int mode);

#define EXPORT __attribute__((visibility("default")))

int unexported_internal_helper(int x) { return llama_internal_leak(x); }

extern "C" EXPORT int Java_com_mobiinfer_demo_LlamaEngine_init(int mode) {
    return internal_server_dispatch(mode);
}

extern "C" EXPORT int mobi_sd_moe_create_session_v1(int x) {
    return unexported_internal_helper(x);
}
""",
                encoding="utf-8",
            )
            (work / "missing_export.cpp").write_text(
                """
extern "C" int Java_com_mobiinfer_demo_LlamaEngine_init(int x) { return x; }
extern "C" __attribute__((visibility("default"))) int mobi_sd_moe_create_session_v1(int x) { return x; }
""",
                encoding="utf-8",
            )

            # Build shared dep + static archive WITHOUT hidden visibility (like prebuilt static deps).
            shared_dep_so = work / "libshared_dep.so"
            subprocess.run(
                [cxx, "-std=c++17", "-fPIC", "-O2", f"-I{vendor_dir}", "-shared", str(work / "shared_dep.cpp"), "-o", str(shared_dep_so)],
                check=True,
            )
            subprocess.run(
                [cxx, "-std=c++17", "-fPIC", "-O2", f"-I{vendor_dir}", f"-I{cpp_dir}", "-c", str(work / "static_dep.cpp"), "-o", str(work / "static_dep.o")],
                check=True,
            )
            subprocess.run([ar, "rcs", str(work / "libstatic_dep.a"), str(work / "static_dep.o")], check=True)

            # RED 1: Unhardened shared lib leaks static archive + C++ + RTTI symbols.
            unhardened_so = work / "libunhardened.so"
            subprocess.run(
                [cxx, "-std=c++17", "-fPIC", "-O2", "-shared", str(work / "jni_entry.cpp"), str(work / "libstatic_dep.a"), str(shared_dep_so), f"-Wl,-rpath,{work}", "-o", str(unhardened_so)],
                check=True,
            )
            red_errs, red_stats = exports_check.validate_so_exports(unhardened_so.read_bytes(), expected, label=unhardened_so.name)
            self.assertTrue(red_errs, "unhardened shared library must fail export audit")
            self.assertGreater(red_stats["unexpected_count"], 0)
            self.assertIn("llama_internal_leak", red_stats["defined_symbols"])

            # GREEN: Hardened with hidden visibility + --exclude-libs,ALL + real mobiinfer.map.
            hardened_so = work / "libhardened.so"
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-fPIC",
                    "-O2",
                    "-fvisibility=hidden",
                    "-fvisibility-inlines-hidden",
                    "-shared",
                    str(work / "jni_entry.cpp"),
                    str(work / "libstatic_dep.a"),
                    str(shared_dep_so),
                    f"-Wl,-rpath,{work}",
                    "-Wl,--exclude-libs,ALL",
                    f"-Wl,--version-script={map_file}",
                    "-o",
                    str(hardened_so),
                ],
                check=True,
            )
            green_errs, green_stats = exports_check.validate_so_exports(hardened_so.read_bytes(), expected, label=hardened_so.name)
            self.assertEqual(green_errs, [])
            self.assertEqual(green_stats["defined_count"], 2)
            self.assertEqual(green_stats["unexpected_count"], 0)

            # Real dlopen + dlsym verification: exported symbols work (incl. internal RTTI,
            # cross-DSO std::exception / bad_alloc / invalid_argument / unknown catch, and
            # all 5 nlohmann::json exception subclasses via cross_dso_json_error.h without
            # false positives on spoofed std::runtime_error messages).
            lib = ctypes.CDLL(str(hardened_so))
            init_fn = lib.Java_com_mobiinfer_demo_LlamaEngine_init
            init_fn.argtypes = [ctypes.c_int]
            init_fn.restype = ctypes.c_int
            self.assertEqual(init_fn(0), 84)    # dynamic_cast + std::function path
            self.assertEqual(init_fn(1), -99)   # internal std::runtime_error
            self.assertEqual(init_fn(2), -99)   # cross-DSO std::runtime_error
            self.assertEqual(init_fn(3), -102)  # cross-DSO std::invalid_argument
            self.assertEqual(init_fn(4), -103)  # cross-DSO std::bad_alloc
            self.assertEqual(init_fn(5), -104)  # cross-DSO unknown exception catch(...)
            self.assertEqual(init_fn(6), 7)     # cross-DSO normal return
            self.assertEqual(init_fn(10), 400)  # cross-DSO nlohmann::json::parse_error
            self.assertEqual(init_fn(11), 400)  # cross-DSO nlohmann::json::type_error
            self.assertEqual(init_fn(12), 400)  # cross-DSO nlohmann::json::out_of_range
            self.assertEqual(init_fn(13), 400)  # cross-DSO nlohmann::json::invalid_iterator
            self.assertEqual(init_fn(14), 400)  # cross-DSO nlohmann::json::other_error
            self.assertEqual(init_fn(15), -99)  # spoofed std::runtime_error must NOT map to 400

            sd_fn = lib.mobi_sd_moe_create_session_v1
            sd_fn.argtypes = [ctypes.c_int]
            sd_fn.restype = ctypes.c_int
            self.assertEqual(sd_fn(10), 11)

            for hidden_sym in ("llama_internal_leak", "ggml_internal_leak", "voxcpm2_internal_leak", "mtmd_internal_leak"):
                with self.assertRaises(AttributeError):
                    getattr(lib, hidden_sym)

            # RED 2: Forgetting JNIEXPORT fails even with mobiinfer.map because -fvisibility=hidden hides it.
            missing_so = work / "libmissing_export.so"
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-fPIC",
                    "-O2",
                    "-fvisibility=hidden",
                    "-fvisibility-inlines-hidden",
                    "-shared",
                    str(work / "missing_export.cpp"),
                    "-Wl,--exclude-libs,ALL",
                    f"-Wl,--version-script={map_file}",
                    "-o",
                    str(missing_so),
                ],
                check=True,
            )
            miss_errs, _ = exports_check.validate_so_exports(missing_so.read_bytes(), expected, label=missing_so.name)
            self.assertTrue(any("Java_com_mobiinfer_demo_LlamaEngine_init" in e for e in miss_errs))


if __name__ == "__main__":
    unittest.main()
