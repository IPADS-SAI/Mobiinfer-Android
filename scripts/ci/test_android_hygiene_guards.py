#!/usr/bin/env python3
"""Unit tests for scripts/ci/check-android-hygiene-guards.py."""
from __future__ import annotations

import importlib.util
import io
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = Path(__file__).with_name("check-android-hygiene-guards.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("check_android_hygiene_guards", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_android_hygiene_guards"] = module
    spec.loader.exec_module(module)
    return module


MOD = _load_module()


def _make_elf64(
    *,
    e_type: int = MOD.ET_DYN,
    e_machine: int = MOD.EM_AARCH64,
    ei_data: int = MOD.ELFDATA2LSB,
    pt_loads: Sequence[Tuple[int, int, int]] = ((0x0, 0x0, 16384),),
) -> bytes:
    """Build a minimal synthetic ELF64 binary with specified (p_offset, p_vaddr, p_align) PT_LOADs."""
    endian = "<" if ei_data == MOD.ELFDATA2LSB else ">"
    e_phoff = 64
    e_phentsize = 56
    e_phnum = len(pt_loads)

    e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), MOD.ELFCLASS64, ei_data, 1]) + b"\x00" * 9
    ehdr = e_ident + struct.pack(
        endian + "HHIQQQIHHHHHH",
        e_type,
        e_machine,
        1,  # e_version
        0,  # e_entry
        e_phoff,
        0,  # e_shoff
        0,  # e_flags
        64,  # e_ehsize
        e_phentsize,
        e_phnum,
        0,  # e_shentsize
        0,  # e_shnum
        0,  # e_shstrndx
    )
    phdrs = bytearray()
    for p_offset, p_vaddr, p_align in pt_loads:
        phdrs.extend(
            struct.pack(
                endian + "IIQQQQQQ",
                MOD.PT_LOAD,
                5,  # PF_R | PF_X
                p_offset,
                p_vaddr,
                p_vaddr,
                0x100,
                0x100,
                p_align,
            )
        )
    return ehdr + bytes(phdrs) + b"\x00" * 64


def _make_elf32_dsp_skel(
    *,
    e_type: int = MOD.ET_DYN,
    e_machine: int = MOD.EM_QDSP6,
    ei_data: int = MOD.ELFDATA2LSB,
) -> bytes:
    endian = "<" if ei_data == MOD.ELFDATA2LSB else ">"
    e_phoff = 52
    e_phentsize = 32
    e_ident = bytes([0x7F, ord("E"), ord("L"), ord("F"), MOD.ELFCLASS32, ei_data, 1]) + b"\x00" * 9
    ehdr = e_ident + struct.pack(
        endian + "HHIIIIIHHHHHH",
        e_type,
        e_machine,
        1,
        0,
        e_phoff,
        0,
        0x81,
        52,
        e_phentsize,
        1,
        0,
        0,
        0,
    )
    phdr = struct.pack(endian + "IIIIIIII", MOD.PT_LOAD, 0, 0, 0, 0x100, 0x100, 5, 4096)
    return ehdr + phdr + b"\x00" * 64


def _write_file(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _write_minimal_android_repo(root: Path) -> None:
    _write_file(
        root,
        "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
    <application
        android:allowBackup="true"
        android:dataExtractionRules="@xml/data_extraction_rules"
        android:fullBackupContent="@xml/backup_rules" />
</manifest>
""",
    )
    _write_file(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/xml/backup_rules.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<full-backup-content>
    <exclude domain="sharedpref" path="." />
    <exclude domain="file" path="models/" />
    <exclude domain="file" path="conversations/" />
    <exclude domain="file" path="pipeline.log" />
</full-backup-content>
""",
    )
    _write_file(
        root,
        "Android-App/MobiInfer-Android/app/src/main/res/xml/data_extraction_rules.xml",
        """<?xml version="1.0" encoding="utf-8"?>
<data-extraction-rules>
    <cloud-backup>
        <exclude domain="sharedpref" path="." />
        <exclude domain="file" path="models/" />
        <exclude domain="file" path="conversations/" />
        <exclude domain="file" path="pipeline.log" />
    </cloud-backup>
    <device-transfer>
        <exclude domain="sharedpref" path="." />
        <exclude domain="file" path="models/" />
        <exclude domain="file" path="conversations/" />
        <exclude domain="file" path="pipeline.log" />
    </device-transfer>
</data-extraction-rules>
""",
    )
    _write_file(
        root,
        "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Storage.kt",
        """package com.mobiinfer.demo

import android.content.Context
import java.io.File

object Storage {
    private const val CONV_DIR = "conversations"
    const val LOG_NAME = "pipeline.log"

    fun models(context: Context): File = File(context.filesDir, "models")
    fun conv(context: Context): File = File(context.filesDir.canonicalFile, CONV_DIR)
    fun log(context: Context): File = context.filesDir.resolve(LOG_NAME)
    fun secretNoBackup(context: Context): File = File(context.noBackupFilesDir, "linux-shell")
}
""",
    )
    for locale, hello, shell_msg in (
        ("values", "Hello %1$s (%2$d%%)", "Shell %1$s on %2$d"),
        ("values-zh", "你好 %2$d%% %1$s", "终端 %2$d 上的 %1$s"),
        ("values-de", "Hallo %1$s (%2$d%%)", "Shell %1$s auf %2$d"),
    ):
        _write_file(
            root,
            f"Android-App/MobiInfer-Android/app/src/main/res/{locale}/strings.xml",
            f"""<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="hello">{hello}</string>
    <string name="brand" translatable="false">MobiInfer</string>
    <string name="raw_fmt" formatted="false">%1$s %s</string>
</resources>
""",
        )
        _write_file(
            root,
            f"Android-App/MobiInfer-Android/app/src/main/res/{locale}/strings_linux_shell.xml",
            f"""<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="shell_banner">{shell_msg}</string>
</resources>
""",
        )
    _write_file(
        root,
        "Android-App/MobiInfer-Android/tools/linux-shell/prepare.py",
        """common = ["-Wl,-z,max-page-size=16384,-z,noexecstack"]
LIBS = ("libmobitalloc.so", "libmobilinux-loader.so", "libmobishell.so", "libmobilinux-start.so")
""",
    )
    _write_file(
        root,
        "Android-App/MobiInfer-Android/app/build.gradle.kts",
        """packaging {
    jniLibs {
        keepDebugSymbols.addAll(listOf("**/libmobishell.so", "**/libmobilinux-*.so"))
    }
}
abstract class PrepareLinuxShell : Exec()
val script = "prepare.py"
""",
    )


def _write_apk(apk_path: Path, entries: Iterable[Tuple[str, bytes]]) -> Path:
    with zipfile.ZipFile(apk_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return apk_path


class StringsXmlParityTests(unittest.TestCase):
    def test_live_repository_passes(self) -> None:
        self.assertEqual(MOD.check_all_strings_xml_parity(REPO_ROOT), [])

    def test_synthetic_split_strings_passes_with_reordered_indexed_specs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            self.assertEqual(MOD.check_all_strings_xml_parity(root), [])

    def test_missing_split_file_in_locale_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            (root / "Android-App/MobiInfer-Android/app/src/main/res/values-de/strings_linux_shell.xml").unlink()
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(
                any("missing translation file" in v.message and "strings_linux_shell.xml" in v.location for v in violations),
                violations,
            )

    def test_non_translatable_only_split_file_does_not_require_locale_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings_constants.xml",
                '<resources><string name="const_only" translatable="false">42</string></resources>\n',
            )
            self.assertEqual(MOD.check_all_strings_xml_parity(root), [])

    def test_extra_orphan_strings_file_in_locale_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-zh/strings_orphan.xml",
                '<resources><string name="extra_only">x</string></resources>\n',
            )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(
                any("extra translation file" in v.message and "strings_orphan.xml" in v.location for v in violations),
                violations,
            )

    def test_missing_and_extra_keys_in_split_file_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-zh/strings_linux_shell.xml",
                '<resources><string name="wrong_key">x</string></resources>\n',
            )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(any("missing 1 <string> key" in v.message for v in violations), violations)
            self.assertTrue(any("extra 1 <string> key" in v.message for v in violations), violations)

    def test_printf_specifier_mismatch_cases_fail(self) -> None:
        bad_translations = (
            ("type_swap", "Shell %1$d on %2$s"),
            ("missing_arg", "Shell %1$s"),
            ("extra_arg", "Shell %1$s on %2$d (%3$s)"),
            ("zero_index", "Shell %0$s on %2$d"),
            ("unescaped_percent_in_formatted", "Hallo %1$s (%2$d%)"),
            ("invalid_conversion_z", "Shell %1$s on %3$z"),
            ("invalid_space_after_dollar", "Shell %1$ s on %2$d"),
        )
        for label, bad_text in bad_translations:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_minimal_android_repo(root)
                _write_file(
                    root,
                    "Android-App/MobiInfer-Android/app/src/main/res/values-de/strings_linux_shell.xml",
                    f'<resources><string name="shell_banner">{bad_text}</string></resources>\n',
                )
                violations = MOD.check_all_strings_xml_parity(root)
                self.assertTrue(violations, f"expected violation for {label}")

    def test_unilateral_formatted_false_and_array_plural_zero_index_fail(self) -> None:
        # Unilateral formatted="false" in locale must fail (cannot bypass placeholder check)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-de/strings_linux_shell.xml",
                '<resources><string name="shell_banner" formatted="false">Broken %1$z</string></resources>\n',
            )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(
                any('unilaterally sets formatted="false"' in v.message for v in violations),
                violations,
            )

        # %0$s / %0$d and dangling % in <string-array> and <plurals> must fail,
        # while plain non-formatted prose with "~75%" still passes.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            for locale, arr_item, plural_item in (
                ("values", "Item %0$s", "%0$d items"),
                ("values-zh", "项 %0$s", "%0$d 项"),
                ("values-de", "Element %0$s", "%0$d Elemente"),
            ):
                _write_file(
                    root,
                    f"Android-App/MobiInfer-Android/app/src/main/res/{locale}/strings_linux_shell.xml",
                    f"""<resources>
    <string name="shell_banner">Shell %1$s on %2$d</string>
    <string name="prose_percent">Uses ~75% less RAM</string>
    <string-array name="bad_arr"><item>{arr_item}</item></string-array>
    <plurals name="bad_plu"><item quantity="other">{plural_item}</item></plurals>
</resources>
""",
                )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(
                any("0-indexed" in v.message and "bad_arr" in v.message for v in violations),
                violations,
            )
            self.assertTrue(
                any("0-indexed" in v.message and "bad_plu" in v.message for v in violations),
                violations,
            )
            self.assertFalse(any("prose_percent" in v.message for v in violations), violations)

    def test_unindexed_printf_order_swap_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings_linux_shell.xml",
                '<resources><string name="shell_banner">User %s code %d</string></resources>\n',
            )
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-zh/strings_linux_shell.xml",
                '<resources><string name="shell_banner">用户 %s 代码 %d</string></resources>\n',
            )
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-de/strings_linux_shell.xml",
                '<resources><string name="shell_banner">Code %d Benutzer %s</string></resources>\n',
            )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(
                any("format specifier mismatch" in v.message and "values-de" in v.location for v in violations),
                violations,
            )

    def test_cross_file_duplicate_key_and_plurals_and_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            # Duplicate key across strings.xml and strings_linux_shell.xml
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values/strings_linux_shell.xml",
                """<resources>
    <string name="shell_banner">Shell %1$s on %2$d</string>
    <string name="hello">dup</string>
</resources>
""",
            )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(
                any("duplicate <string> key `hello` also defined in" in v.message for v in violations),
                violations,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            for locale, arr_count, plural_spec in (
                ("values", 2, "%1$d items"),
                ("values-zh", 2, "%1$d 项"),
                ("values-de", 1, "%1$s Elemente"),
            ):
                items = "".join(f"<item>v{i}</item>" for i in range(arr_count))
                _write_file(
                    root,
                    f"Android-App/MobiInfer-Android/app/src/main/res/{locale}/strings_linux_shell.xml",
                    f"""<resources>
    <string name="shell_banner">Shell %1$s on %2$d</string>
    <string-array name="modes">{items}</string-array>
    <plurals name="count_items"><item quantity="other">{plural_spec}</item></plurals>
</resources>
""",
                )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(any("item count mismatch" in v.message for v in violations), violations)
            self.assertTrue(any("<plurals name=\"count_items\">" in v.message for v in violations), violations)

    def test_malformed_xml_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/res/values-zh/strings_linux_shell.xml",
                "<resources><string name=\"broken\">unclosed",
            )
            violations = MOD.check_all_strings_xml_parity(root)
            self.assertTrue(any("invalid XML" in v.message for v in violations), violations)


class BackupRulesClosureTests(unittest.TestCase):
    def test_live_repository_passes_with_ratchet_and_catches_pending_without_ratchet(self) -> None:
        self.assertEqual(MOD.check_backup_rules_closure(REPO_ROOT), [])
        without_ratchet = MOD.check_backup_rules_closure(REPO_ROOT, pending_ratchet={})
        joined = "\n".join(f"{v.location}: {v.message}" for v in without_ratchet)
        self.assertNotIn("h3_videos", joined)
        self.assertIn("debug-logs", joined)

    def test_synthetic_repo_enforces_h3_videos_exclusion_and_supports_explicit_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/H3.kt",
                'package com.mobiinfer.demo\nimport java.io.File\nfun f(filesDir: File) = File(filesDir, "h3_videos")\n',
            )
            # Before XML adds h3_videos/: fails with default ratchet (no longer grandfathered) and empty ratchet,
            # passes only if explicitly listed in pending_ratchet.
            self.assertTrue(MOD.check_backup_rules_closure(root))
            self.assertTrue(MOD.check_backup_rules_closure(root, pending_ratchet={}))
            self.assertEqual(
                MOD.check_backup_rules_closure(root, pending_ratchet={"h3_videos": "temporary ratchet"}),
                [],
            )

            # After XML adds h3_videos/ to all 3 sections: passes with default ratchet AND empty ratchet.
            for rel in (
                "Android-App/MobiInfer-Android/app/src/main/res/xml/backup_rules.xml",
                "Android-App/MobiInfer-Android/app/src/main/res/xml/data_extraction_rules.xml",
            ):
                p = root / rel
                p.write_text(
                    p.read_text(encoding="utf-8").replace(
                        '<exclude domain="file" path="pipeline.log" />',
                        '<exclude domain="file" path="h3_videos/" />\n        <exclude domain="file" path="pipeline.log" />',
                    ),
                    encoding="utf-8",
                )
            self.assertEqual(MOD.check_backup_rules_closure(root), [])
            self.assertEqual(MOD.check_backup_rules_closure(root, pending_ratchet={}), [])

    def test_xml_asymmetry_across_backup_cloud_and_transfer_fails(self) -> None:
        for target_section in ("cloud-backup", "device-transfer", "backup_rules"):
            with self.subTest(section=target_section), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_minimal_android_repo(root)
                if target_section == "backup_rules":
                    p = root / "Android-App/MobiInfer-Android/app/src/main/res/xml/backup_rules.xml"
                    p.write_text(
                        p.read_text(encoding="utf-8").replace('    <exclude domain="file" path="models/" />\n', ""),
                        encoding="utf-8",
                    )
                else:
                    p = root / "Android-App/MobiInfer-Android/app/src/main/res/xml/data_extraction_rules.xml"
                    text = p.read_text(encoding="utf-8")
                    marker = f"<{target_section}>"
                    idx = text.index(marker)
                    before, after = text[:idx], text[idx:]
                    after = after.replace('        <exclude domain="file" path="models/" />\n', "", 1)
                    p.write_text(before + after, encoding="utf-8")
                violations = MOD.check_backup_rules_closure(root)
                self.assertTrue(
                    any(v.rule == "backup_rules_symmetry" for v in violations),
                    violations,
                )

    def test_manifest_missing_backup_wiring_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml",
                '<manifest xmlns:android="http://schemas.android.com/apk/res/android"><application android:allowBackup="true" /></manifest>\n',
            )
            violations = MOD.check_backup_rules_closure(root)
            self.assertEqual(len([v for v in violations if v.rule == "backup_rules_symmetry"]), 2)

    def test_new_unexcluded_filesdir_patterns_fail(self) -> None:
        cases: Dict[str, str] = {
            "direct_literal": 'fun x(c: Context) = File(c.filesDir, "voice_recordings")',
            "resolve_call": 'fun x(c: Context) = c.filesDir.resolve("voice_recordings")',
            "to_path_resolve": 'fun x(c: Context) = c.filesDir.toPath().resolve("voice_recordings")',
            "paths_get": 'fun x(c: Context) = Paths.get(c.filesDir.absolutePath, "voice_recordings")',
            "open_file_output": 'fun x(c: Context) = c.openFileOutput("secret.token", 0)',
            "local_const": 'private const val NEW_DIR = "voice_recordings"\nfun x(c: Context) = File(c.filesDir, NEW_DIR)',
            "template_const": 'private const val NEW_DIR = "voice_recordings"\nfun x(c: Context) = File(c.filesDir, "$NEW_DIR/a.wav")',
            "unresolved_dynamic": 'fun x(c: Context, name: String) = File(c.filesDir, name)',
            "named_args": 'fun x(c: Context) = File(parent = c.filesDir, child = "voice_recordings")',
            "named_args_reversed": 'fun x(c: Context) = File(child = "voice_recordings", parent = c.filesDir)',
            "single_arg_template": 'fun x(c: Context) = File("${c.filesDir}/voice_recordings")',
            "single_arg_template_concat": 'fun x(c: Context, n: String) = File("${c.filesDir}/voice_recordings/" + n)',
            "single_arg_concat": 'fun x(c: Context) = File(c.filesDir.absolutePath + "/voice_recordings")',
            "single_arg_concat_dynamic": 'fun x(c: Context, n: String) = File(c.filesDir.absolutePath + "/" + n)',
        }
        for label, snippet in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_minimal_android_repo(root)
                _write_file(
                    root,
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/NewFeature.kt",
                    f"package com.mobiinfer.demo\nimport java.io.File\n{snippet}\n",
                )
                violations = MOD.check_backup_rules_closure(root)
                self.assertTrue(
                    any(v.rule == "backup_filesdir_closure" for v in violations),
                    f"expected backup_filesdir_closure failure for {label}, got {violations}",
                )

    def test_cross_file_const_and_collision_and_field_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ConstA.kt",
                'package com.mobiinfer.demo\nobject SharedDirs {\n    const val TARGET = "models"\n}\n',
            )
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ConstB.kt",
                'package com.mobiinfer.demo\nobject SharedDirs {\n    const val TARGET = "leaked_blobs"\n}\n',
            )
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/User.kt",
                'package com.mobiinfer.demo\nimport java.io.File\nfun use(c: Context) = File(c.filesDir, SharedDirs.TARGET)\n',
            )
            violations = MOD.check_backup_rules_closure(root)
            self.assertTrue(any("leaked_blobs" in v.message for v in violations), violations)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Adapters.kt",
                """package com.mobiinfer.demo
import java.io.File
object Adapters {
    data class Spec(val relativeDir: String)
    val GOOD = Spec(relativeDir = "models/shared/ok")
    val BAD = Spec(relativeDir = "leaked_adapters/bad")
    fun file(filesDir: File, spec: Spec) = File(filesDir, spec.relativeDir)
}
""",
            )
            violations = MOD.check_backup_rules_closure(root)
            self.assertTrue(any("leaked_adapters/bad" in v.message for v in violations), violations)

    def test_taint_and_scope_adversarial_cases(self) -> None:
        # 1. Unrelated val dir = "models" must NOT hijack dynamic req.dir
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Hijack.kt",
                """package com.mobiinfer.demo
import java.io.File
class Req(val dir: String)
class Service {
    private val dir = "models"
    fun leak(ctx: Context, req: Req) = File(ctx.filesDir, req.dir)
}
""",
            )
            violations = MOD.check_backup_rules_closure(root)
            self.assertTrue(any("unresolved dynamic filesDir path `req.dir`" in v.message for v in violations), violations)

        # 2. Function parameter shadowing file-level val subdir = "models" must fail closed
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/Shadow.kt",
                """package com.mobiinfer.demo
import java.io.File
object Shadow {
    private val subdir = "models"
    fun leak(ctx: Context, subdir: String) = File(ctx.filesDir, subdir)
}
""",
            )
            violations = MOD.check_backup_rules_closure(root)
            self.assertTrue(any("unresolved dynamic filesDir path `subdir`" in v.message for v in violations), violations)

        # 3. Dynamic constructor argument Spec(relativeDir = userDir) alongside static Spec must fail closed
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MixedSpecs.kt",
                """package com.mobiinfer.demo
import java.io.File
object MixedSpecs {
    data class Spec(val relativeDir: String)
    val GOOD = Spec(relativeDir = "models/shared/ok")
    fun makeDynamic(userDir: String) = Spec(relativeDir = userDir)
    fun file(filesDir: File, spec: Spec) = File(filesDir, spec.relativeDir)
}
""",
            )
            violations = MOD.check_backup_rules_closure(root)
            self.assertTrue(any("unresolved dynamic filesDir path `spec.relativeDir`" in v.message for v in violations), violations)

        # 4. Primary constructor private val and "{{{" / "}}}" string literals must NOT break Owner.SUBDIR
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RepoOwner.kt",
                """package com.mobiinfer.demo
import java.io.File
class PrimaryCtorRepo(
    private val context: Context,
) {
    companion object {
        const val SUBDIR = "models"
    }
}
object BracesRepo {
    val open = "{{{"
    val close = "}}}"
    const val SUBDIR = "conversations"
}
fun ok(ctx: Context) {
    File(ctx.filesDir, PrimaryCtorRepo.SUBDIR)
    File(ctx.filesDir, BracesRepo.SUBDIR)
}
""",
            )
            self.assertEqual(MOD.check_backup_rules_closure(root), [])

    def test_comments_and_nobackupfilesdir_do_not_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/SafeOnly.kt",
                """package com.mobiinfer.demo
import java.io.File
// File(context.filesDir, "commented_out_dir")
/*
 * /* nested */ File(context.filesDir, "also_commented")
 */
fun safe(c: Context) {
    val a = File(c.noBackupFilesDir, "unlisted_private_dir")
    val b = c.noBackupFilesDir.toPath().resolve("linux-shell")
    val c2 = File(c.filesDir, "models/nested/adapter.safetensors")
}
""",
            )
            self.assertEqual(MOD.check_backup_rules_closure(root), [])

    def test_include_override_cancels_exclude_and_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            for rel in (
                "Android-App/MobiInfer-Android/app/src/main/res/xml/backup_rules.xml",
                "Android-App/MobiInfer-Android/app/src/main/res/xml/data_extraction_rules.xml",
            ):
                p = root / rel
                p.write_text(
                    p.read_text(encoding="utf-8").replace(
                        '<exclude domain="file" path="models/" />',
                        '<exclude domain="file" path="models/" />\n        <include domain="file" path="models/" />',
                    ),
                    encoding="utf-8",
                )
            violations = MOD.check_backup_rules_closure(root)
            self.assertTrue(any(v.rule == "backup_filesdir_closure" and "models" in v.message for v in violations), violations)


class Proot16KbAlignmentTests(unittest.TestCase):
    def test_live_repository_build_flags_pass(self) -> None:
        self.assertEqual(MOD.check_proot_16kb_build_flags(REPO_ROOT), [])

    def test_commented_out_16kb_flag_in_prepare_py_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/tools/linux-shell/prepare.py",
                """# -Wl,-z,max-page-size=16384
common = ["-Wl,-z,max-page-size=4096"]
LIBS = ("libmobitalloc.so", "libmobilinux-loader.so", "libmobishell.so", "libmobilinux-start.so")
""",
            )
            violations = MOD.check_proot_16kb_build_flags(root)
            self.assertTrue(any("max-page-size=16384" in v.message for v in violations), violations)

    def test_tokenize_error_in_prepare_py_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/tools/linux-shell/prepare.py",
                """# -Wl,-z,max-page-size=16384
broken = "unterminated string literal
LIBS = ("libmobitalloc.so", "libmobilinux-loader.so", "libmobishell.so", "libmobilinux-start.so")
""",
            )
            violations = MOD.check_proot_16kb_build_flags(root)
            self.assertTrue(any("fail-closed" in v.message for v in violations), violations)

    def _valid_apk_entries(self) -> List[Tuple[str, bytes]]:
        elf_16k = _make_elf64(pt_loads=((0x0, 0x0, 16384), (0x4000, 0x4000, 16384)))
        elf_64k = _make_elf64(pt_loads=((0x0, 0x0, 65536),))
        return [
            ("lib/arm64-v8a/libmobiinfer.so", elf_64k),
            ("lib/arm64-v8a/libllama.so", elf_16k),
            ("lib/arm64-v8a/libmobishell.so", elf_16k),
            ("lib/arm64-v8a/libmobilinux-start.so", elf_16k),
            ("lib/arm64-v8a/libmobilinux-loader.so", elf_16k),
            ("lib/arm64-v8a/libmobitalloc.so", elf_16k),
            ("lib/arm64-v8a/libggml-htp-v81.so", _make_elf32_dsp_skel()),
        ]

    def test_valid_16kb_apk_with_proot_binaries_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            apk = _write_apk(Path(tmp) / "app-debug.apk", self._valid_apk_entries())
            violations, stats = MOD.check_apk_16kb_alignment(apk)
            self.assertEqual(violations, [])
            self.assertEqual(stats["arm64_so_count"], 6)
            self.assertEqual(stats["proot_so_count"], 4)
            self.assertEqual(stats["dsp_skel_count"], 1)

    def test_4kb_proot_binary_fails(self) -> None:
        for bad_lib in MOD.PROOT_REQUIRED_LIBS:
            with self.subTest(lib=bad_lib), tempfile.TemporaryDirectory() as tmp:
                entries = [
                    (name, _make_elf64(pt_loads=((0x0, 0x0, 4096),)) if name.endswith("/" + bad_lib) else data)
                    for name, data in self._valid_apk_entries()
                ]
                apk = _write_apk(Path(tmp) / "bad-4k.apk", entries)
                violations, _ = MOD.check_apk_16kb_alignment(apk)
                self.assertTrue(
                    any(v.location == bad_lib and "0x1000" in v.message for v in violations),
                    violations,
                )

    def test_mixed_pt_load_and_non_power_of_two_and_congruence_and_et_exec_fail(self) -> None:
        bad_elves = {
            "mixed_segments": _make_elf64(pt_loads=((0x0, 0x0, 16384), (0x4000, 0x4000, 4096))),
            "non_power_of_two": _make_elf64(pt_loads=((0x0, 0x0, 24576),)),
            "zero_align": _make_elf64(pt_loads=((0x0, 0x0, 0),)),
            "bad_congruence": _make_elf64(pt_loads=((0x1000, 0x2000, 16384),)),
            "et_exec_non_pie": _make_elf64(e_type=2, pt_loads=((0x0, 0x0, 16384),)),
            "wrong_arch_x86_64": _make_elf64(e_machine=62, pt_loads=((0x0, 0x0, 16384),)),
            "big_endian": _make_elf64(ei_data=MOD.ELFDATA2MSB, pt_loads=((0x0, 0x0, 16384),)),
            "zero_pt_load": _make_elf64(pt_loads=()),
            "garbage": b"not-an-elf-binary-at-all" * 4,
            "empty": b"",
        }
        for label, bad_bytes in bad_elves.items():
            with self.subTest(case=label):
                violations, kind = MOD.validate_arm64_elf_16kb("libmobishell.so", bad_bytes)
                self.assertEqual(kind, "error")
                self.assertTrue(violations, f"expected failure for {label}")

    def test_missing_proot_binary_fails_unless_explicitly_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            entries = [e for e in self._valid_apk_entries() if not e[0].endswith("/libmobilinux-loader.so")]
            apk = _write_apk(Path(tmp) / "missing-loader.apk", entries)
            violations, _ = MOD.check_apk_16kb_alignment(apk, require_proot=True)
            self.assertTrue(any("libmobilinux-loader.so" in v.location for v in violations), violations)
            violations_opt, _ = MOD.check_apk_16kb_alignment(apk, require_proot=False)
            self.assertEqual(violations_opt, [])

    def test_corrupt_zip_and_duplicate_entry_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_apk = Path(tmp) / "corrupt.apk"
            bad_apk.write_bytes(b"not a zip")
            violations, _ = MOD.check_apk_16kb_alignment(bad_apk)
            self.assertTrue(any("invalid APK/ZIP" in v.message for v in violations), violations)

            dup_apk = Path(tmp) / "dup.apk"
            entries = self._valid_apk_entries() + [
                ("lib/arm64-v8a/libmobishell.so", _make_elf64(pt_loads=((0x0, 0x0, 16384),)))
            ]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _write_apk(dup_apk, entries)
            violations_dup, _ = MOD.check_apk_16kb_alignment(dup_apk)
            self.assertTrue(any("duplicate ZIP entry" in v.message for v in violations_dup), violations_dup)

            # Corrupt compressed payload bytes inside a ZIP entry -> CRC failure handled cleanly
            crc_apk = _write_apk(Path(tmp) / "bad-crc.apk", self._valid_apk_entries())
            raw_zip = bytearray(crc_apk.read_bytes())
            with zipfile.ZipFile(crc_apk, "r") as zf:
                info = zf.getinfo("lib/arm64-v8a/libmobishell.so")
                data_start = info.header_offset + 30 + len(info.filename) + len(info.extra)
            raw_zip[data_start] ^= 0xFF
            crc_apk.write_bytes(bytes(raw_zip))
            violations_crc, _ = MOD.check_apk_16kb_alignment(crc_apk)
            self.assertTrue(
                any(v.location == "libmobishell.so" and "failed to read/decompress" in v.message for v in violations_crc),
                violations_crc,
            )

    def test_elf_dir_mode_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good_dir = Path(tmp) / "good"
            bad_dir = Path(tmp) / "bad"
            good_dir.mkdir()
            bad_dir.mkdir()
            elf_16k = _make_elf64(pt_loads=((0x0, 0x0, 16384),))
            elf_4k = _make_elf64(pt_loads=((0x0, 0x0, 4096),))
            for name in MOD.PROOT_REQUIRED_LIBS:
                (good_dir / name).write_bytes(elf_16k)
                (bad_dir / name).write_bytes(elf_4k if name == "libmobishell.so" else elf_16k)

            ok_proc = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--elf-dir", str(good_dir), "--require-proot"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
            self.assertIn("ANDROID HYGIENE GUARDS PASS", ok_proc.stdout)

            bad_proc = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--elf-dir", str(bad_dir), "--require-proot"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_proc.returncode, 1)
            self.assertIn("libmobishell.so", bad_proc.stderr)

            bad_arg = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--min-align", "12288"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_arg.returncode, 2)

            # End-to-end CLI checks for --apk mode (16 KB pass, 4 KB fail, --allow-missing-proot)
            good_apk = _write_apk(Path(tmp) / "good.apk", self._valid_apk_entries())
            apk_ok = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--apk", str(good_apk)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(apk_ok.returncode, 0, apk_ok.stderr)
            self.assertIn("proot_so=4", apk_ok.stdout)

            bad_entries = [
                (name, elf_4k if name.endswith("/libmobilinux-start.so") else data)
                for name, data in self._valid_apk_entries()
            ]
            bad_apk = _write_apk(Path(tmp) / "bad.apk", bad_entries)
            apk_bad = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--apk", str(bad_apk)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(apk_bad.returncode, 1)
            self.assertIn("libmobilinux-start.so", apk_bad.stderr)

            no_proot_entries = [
                e for e in self._valid_apk_entries() if Path(e[0]).name not in MOD.PROOT_REQUIRED_LIBS
            ]
            no_proot_apk = _write_apk(Path(tmp) / "no-proot.apk", no_proot_entries)
            apk_missing = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--apk", str(no_proot_apk)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(apk_missing.returncode, 1)
            apk_allowed = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--apk", str(no_proot_apk), "--allow-missing-proot"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(apk_allowed.returncode, 0, apk_allowed.stderr)


class KotlinOsEnvMutationRatchetTests(unittest.TestCase):
    def test_live_repository_passes_and_empty_baseline_catches_all_existing_sites(self) -> None:
        self.assertEqual(MOD.check_kotlin_os_env_mutation_ratchet(REPO_ROOT), [])
        without_baseline = MOD.check_kotlin_os_env_mutation_ratchet(REPO_ROOT, baseline_counts={})
        by_file = {Path(v.location.split(":")[0]).name: v.message for v in without_baseline}
        self.assertEqual(set(by_file.keys()), {"LlamaEngine.kt", "MiniCPMApplication.kt", "OmniEngine.kt"})
        self.assertIn("found 1 ", by_file["LlamaEngine.kt"])
        self.assertIn("found 2 ", by_file["MiniCPMApplication.kt"])
        self.assertIn("found 3 ", by_file["OmniEngine.kt"])

    def test_new_os_setenv_and_unsetenv_variants_are_blocked(self) -> None:
        cases: Dict[str, str] = {
            "imported_setenv": "import android.system.Os\nfun f() = Os.setenv(\"K\", \"V\", true)\n",
            "imported_unsetenv": "import android.system.Os\nfun f() = Os.unsetenv(\"K\")\n",
            "fqcn_setenv": "fun f() = android.system.Os.setenv(\"K\", \"V\", true)\n",
            "fqcn_multiline": "fun f() = android.system.Os\n    .unsetenv(\"K\")\n",
            "wildcard_import": "import android.system.*\nfun f() = Os.setenv(\"K\", \"V\", false)\n",
            "aliased_os": "import android.system.Os as SysOs\nfun f() = SysOs.setenv(\"K\", \"V\", true)\n",
            "static_import_fn": "import android.system.Os.setenv\nfun f() = setenv(\"K\", \"V\", true)\n",
            "aliased_static_fn": "import android.system.Os.unsetenv as dropEnv\nfun f() = dropEnv(\"K\")\n",
            "method_ref": "import android.system.Os\nval r = Os::setenv\n",
            "aliased_method_ref": "import android.system.Os.setenv as putEnv\nval r = ::putEnv\n",
            "semicolon_single_line": 'import android.system.Os; fun f() = Os.setenv("K", "V", true)\n',
        }
        for label, snippet in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_minimal_android_repo(root)
                _write_file(
                    root,
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/NewEnv.kt",
                    f"package com.mobiinfer.demo\n{snippet}",
                )
                violations = MOD.check_kotlin_os_env_mutation_ratchet(root, baseline_counts={})
                self.assertEqual(len(violations), 1, f"{label}: {violations}")
                self.assertEqual(violations[0].rule, "kotlin_os_env_mutation")

    def test_java_static_import_is_blocked_and_comments_strings_getenv_and_custom_os_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/EnvHelper.java",
                """package com.mobiinfer.demo;
import static android.system.Os.setenv;
class EnvHelper {
    void f() throws Exception { setenv("K", "V", true); }
}
""",
            )
            violations = MOD.check_kotlin_os_env_mutation_ratchet(root, baseline_counts={})
            self.assertEqual(len(violations), 1, violations)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/SafeOs.kt",
                """package com.mobiinfer.demo
import android.system.Os
// Os.setenv("COMMENTED", "1", true)
/* android.system.Os.unsetenv("BLOCK") */
fun safe(): String? {
    val s = "android.system.Os.setenv(\\"IN_STRING\\", \\"1\\", true)"
    return Os.getenv("PATH") ?: s
}
""",
            )
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/CustomOs.kt",
                """package com.mobiinfer.demo
object Os { fun setenv(k: String, v: String, o: Boolean) {} }
fun ok() = Os.setenv("LOCAL", "1", true)
""",
            )
            self.assertEqual(MOD.check_kotlin_os_env_mutation_ratchet(root, baseline_counts={}), [])

    def test_exceeding_existing_ratchet_fails_while_reducing_passes(self) -> None:
        rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LegacyEnv.kt"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            # 1 call with baseline 1 -> pass (and 1 call with baseline 2 -> pass)
            _write_file(
                root,
                rel,
                'package com.mobiinfer.demo\nimport android.system.Os\nfun f() { Os.setenv("A", "1", false) }\n',
            )
            self.assertEqual(MOD.check_kotlin_os_env_mutation_ratchet(root, baseline_counts={rel: 1}), [])
            self.assertEqual(MOD.check_kotlin_os_env_mutation_ratchet(root, baseline_counts={rel: 2}), [])
            # Adding a 2nd call with baseline 1 -> fail
            _write_file(
                root,
                rel,
                'package com.mobiinfer.demo\nimport android.system.Os\nfun f() { Os.setenv("A", "1", false); android.system.Os.unsetenv("A") }\n',
            )
            violations = MOD.check_kotlin_os_env_mutation_ratchet(root, baseline_counts={rel: 1})
            self.assertEqual(len(violations), 1, violations)
            self.assertIn("found 2 ", violations[0].message)


class KotlinHostlessCoroutineScopeRatchetTests(unittest.TestCase):
    def test_live_repository_passes_and_empty_baseline_catches_all_existing_sites(self) -> None:
        self.assertEqual(MOD.check_kotlin_hostless_coroutine_scope_ratchet(REPO_ROOT), [])
        without_baseline = MOD.check_kotlin_hostless_coroutine_scope_ratchet(REPO_ROOT, baseline_counts={})
        by_file = {Path(v.location.split(":")[0]).name: v.message for v in without_baseline}
        self.assertEqual(
            set(by_file.keys()),
            {"LocalApiForegroundService.kt", "MiniCPMApplication.kt", "OmniVoiceSession.kt"},
        )
        for name, msg in by_file.items():
            self.assertIn("found 1 ", msg, name)

    def test_new_hostless_scope_variants_are_blocked(self) -> None:
        cases: Dict[str, str] = {
            "fire_and_forget_io": "import kotlinx.coroutines.*\nfun f() { CoroutineScope(Dispatchers.IO).launch { } }\n",
            "fire_and_forget_supervised": "import kotlinx.coroutines.*\nfun f() { CoroutineScope(SupervisorJob() + Dispatchers.IO).launch { } }\n",
            "fire_and_forget_async": "import kotlinx.coroutines.*\nfun f() = CoroutineScope(Dispatchers.IO).async { 1 }\n",
            "bare_io_stored": "import kotlinx.coroutines.*\nval s = CoroutineScope(Dispatchers.IO)\n",
            "io_plus_name_only": 'import kotlinx.coroutines.*\nval s = CoroutineScope(Dispatchers.IO + CoroutineName("bgJob"))\n',
            "io_plus_noncancellable": "import kotlinx.coroutines.*\nval s = CoroutineScope(Dispatchers.IO + NonCancellable)\n",
            "io_plus_exception_handler_lambda": "import kotlinx.coroutines.*\nval s = CoroutineScope(Dispatchers.IO + CoroutineExceptionHandler { _, _ -> cancelJob() })\n",
            "fqcn_no_import": "val s = kotlinx.coroutines.CoroutineScope(kotlinx.coroutines.Dispatchers.IO)\n",
            "aliased_scope_and_disp": "import kotlinx.coroutines.CoroutineScope as Bg\nimport kotlinx.coroutines.Dispatchers as D\nval s = Bg(D.IO)\n",
            "static_import_io": "import kotlinx.coroutines.CoroutineScope\nimport kotlinx.coroutines.Dispatchers.IO as ioDisp\nval s = CoroutineScope(ioDisp)\n",
            "global_scope_launch": "import kotlinx.coroutines.GlobalScope\nfun f() { GlobalScope.launch { } }\n",
            "global_scope_launch_in": "import kotlinx.coroutines.GlobalScope\nfun f(flow: Any) = launchIn(GlobalScope)\n",
            "aliased_global_scope": "import kotlinx.coroutines.GlobalScope as GS\nfun f() { GS.launch { } }\n",
            "fqcn_global_scope": "fun f() { kotlinx.coroutines.GlobalScope.async { 1 } }\n",
            "semicolon_single_line": "import kotlinx.coroutines.*; fun f() { CoroutineScope(Dispatchers.IO).launch { } }\n",
        }
        for label, snippet in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_minimal_android_repo(root)
                _write_file(
                    root,
                    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/NewScope.kt",
                    f"package com.mobiinfer.demo\n{snippet}",
                )
                violations = MOD.check_kotlin_hostless_coroutine_scope_ratchet(root, baseline_counts={})
                self.assertEqual(len(violations), 1, f"{label}: {violations}")
                self.assertEqual(violations[0].rule, "kotlin_hostless_coroutine_scope")

    def test_owned_supervised_scopes_and_comments_strings_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/OwnedScopes.kt",
                """package com.mobiinfer.demo
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob

// CoroutineScope(Dispatchers.IO).launch { }
/* GlobalScope.launch { } */
class Worker {
    private val toolSupervisor = SupervisorJob()
    private val job = SupervisorJob()
    private val ownedA = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val ownedB = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val ownedC = CoroutineScope(Dispatchers.IO + toolSupervisor)
    private val ownedD = CoroutineScope(Dispatchers.IO + job)
    fun helper(block: suspend CoroutineScope.() -> Unit): String = "CoroutineScope(Dispatchers.IO).launch {}"
}
""",
            )
            _write_file(
                root,
                "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/CustomScope.kt",
                """package com.mobiinfer.demo
object Dispatchers { val IO = "io" }
class CoroutineScope(val ctx: String) { fun launch(block: () -> Unit) = block() }
object GlobalScope { fun launch(block: () -> Unit) = block() }
fun ok() {
    CoroutineScope(Dispatchers.IO).launch { }
    GlobalScope.launch { }
}
""",
            )
            self.assertEqual(MOD.check_kotlin_hostless_coroutine_scope_ratchet(root, baseline_counts={}), [])

    def test_exceeding_hostless_scope_ratchet_fails_while_reducing_passes(self) -> None:
        rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LegacyScope.kt"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_android_repo(root)
            _write_file(
                root,
                rel,
                "package com.mobiinfer.demo\nimport kotlinx.coroutines.*\nfun f() { CoroutineScope(Dispatchers.IO).launch {} }\n",
            )
            self.assertEqual(MOD.check_kotlin_hostless_coroutine_scope_ratchet(root, baseline_counts={rel: 1}), [])
            self.assertEqual(MOD.check_kotlin_hostless_coroutine_scope_ratchet(root, baseline_counts={rel: 2}), [])
            _write_file(
                root,
                rel,
                "package com.mobiinfer.demo\nimport kotlinx.coroutines.*\n"
                "fun f() { CoroutineScope(Dispatchers.IO).launch {}; GlobalScope.async { 1 } }\n",
            )
            violations = MOD.check_kotlin_hostless_coroutine_scope_ratchet(root, baseline_counts={rel: 1})
            self.assertEqual(len(violations), 1, violations)
            self.assertIn("found 2 ", violations[0].message)


if __name__ == "__main__":
    unittest.main()
