#!/usr/bin/env python3
"""Android resource, backup-closure, and 16 KB ELF alignment hygiene guards.

Pure-Python, zero-external-dependency validator covering four Android
engineering invariants:

1. Full ``values*/strings*.xml`` internationalization parity:
   - Scans every Android resource source set containing ``values/strings*.xml``
     (including split files such as ``strings_linux_shell.xml``,
     ``strings_local_api_key.xml``, ``strings_models.xml``,
     ``strings_tools.xml``, and any future ``strings_*.xml`` files).
   - Verifies file-set parity, per-file and cross-file duplicate-free keys,
     and printf format specifier parity (indexed multiset and unindexed
     ordered sequence) across all ``values-*/`` locale overlays.
2. ``backup_rules.xml`` <-> ``data_extraction_rules.xml`` <-> ``filesDir`` closure:
   - Verifies ``AndroidManifest.xml`` wires both backup rule XML files.
   - Verifies exact rule parity across ``backup_rules.xml``
     (``<full-backup-content>``), ``data_extraction_rules.xml``
     ``<cloud-backup>``, and ``<device-transfer>``.
   - Statically scans Android Kotlin/Java sources for ``filesDir`` child
     paths (``File(filesDir, ...)``, ``filesDir.resolve(...)``,
     ``filesDir.toPath().resolve(...)``, ``openFileOutput(...)``) and requires
     every persistent entry to be excluded in all three backup sections (or
     explicitly tracked in the documented pending-exclusion ratchet / tiny
     allowlist).
3. PRoot and arm64-v8a 16 KB ELF ``PT_LOAD`` alignment:
   - Static build-flag invariant verifying ``tools/linux-shell/prepare.py``
     and ``app/build.gradle.kts`` build and preserve 16 KB-aligned PRoot
     binaries (``libmobishell.so``, ``libmobilinux-start.so``,
     ``libmobilinux-loader.so``, ``libmobitalloc.so``).
   - Offline binary verifier (``--apk <path>`` / ``--elf-dir <dir>``) parsing
     ELF64 program headers for every ``lib/arm64-v8a/*.so`` (explicitly
     checking the PRoot binaries alongside JNI shared libraries) to enforce
     ``ET_DYN``, ``EM_AARCH64``, ``p_align >= 16384`` (power of 2), and
     ``p_offset % p_align == p_vaddr % p_align``.
4. Kotlin ``android.system.Os.setenv``/``Os.unsetenv`` & hostless
   ``CoroutineScope`` ratchets:
   - Blocks any newly introduced process-global ``Os.setenv`` / ``Os.unsetenv``
     mutation in production Android Kotlin/Java sources while tracking
     pre-existing sites via a per-file count ratchet.
   - Blocks any newly introduced hostless/unmanaged ``CoroutineScope`` or
     ``GlobalScope`` launch in production Android Kotlin sources while tracking
     pre-existing sites via a per-file count ratchet.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import re
import struct
import sys
import tokenize
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


ANDROID_APP_SRC = Path("Android-App/MobiInfer-Android/app/src")
ANDROID_MAIN_RES = ANDROID_APP_SRC / "main" / "res"
ANDROID_MANIFEST = ANDROID_APP_SRC / "main" / "AndroidManifest.xml"
BACKUP_RULES_REL = ANDROID_MAIN_RES / "xml" / "backup_rules.xml"
DATA_EXTRACTION_RULES_REL = ANDROID_MAIN_RES / "xml" / "data_extraction_rules.xml"
LINUX_SHELL_PREPARE_REL = Path("Android-App/MobiInfer-Android/tools/linux-shell/prepare.py")
APP_BUILD_GRADLE_REL = Path("Android-App/MobiInfer-Android/app/build.gradle.kts")

ANDROID_NS = "{http://schemas.android.com/apk/res/android}"
PRINTF_FMT_RE = re.compile(
    r"%%|%(?:(\d+)\$)?[-#+0,(]*\d*(?:\.\d+)?[sdfoxXeEgGcCbBhHaA]"
)
BROKEN_POSITIONAL_FMT_RE = re.compile(r"%\d+\$")
VALID_PLURAL_QUANTITIES = frozenset({"zero", "one", "two", "few", "many", "other"})

# Pre-existing filesDir subdirectories whose backup XML exclusion is tracked
# separately so this guard can land without merge conflicts on backup_rules.xml.
# Once a directory is excluded in both backup_rules.xml and
# data_extraction_rules.xml, the XML exclusion covers it automatically and the
# entry can be pruned here without breaking CI during transition.
PENDING_BACKUP_EXCLUSION_RATCHET: Dict[str, str] = {
    "h3_videos": (
        "TODO: remove once h3_videos/ is excluded in both backup_rules.xml and "
        "data_extraction_rules.xml"
    ),
    "debug-logs": (
        "TODO: debug-only log dir in app/src/debug; remove once excluded or "
        "migrated to noBackupFilesDir"
    ),
}

# Small, intentionally empty allowlist for filesDir paths that are explicitly
# meant to participate in Android Auto Backup.
SAFE_FILES_DIR_BACKUP_ALLOWLIST: Dict[str, str] = {}

# Pre-existing production Kotlin/Java call counts for android.system.Os.setenv /
# Os.unsetenv. Any newly added mutation site (in these files or any other
# production file) fails CI immediately; removing legacy sites continues to pass.
KOTLIN_OS_ENV_MUTATION_RATCHET: Dict[str, int] = {
    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt": 1,
    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MiniCPMApplication.kt": 2,
    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/OmniEngine.kt": 3,
}

# Pre-existing production Kotlin call counts for hostless / fire-and-forget
# CoroutineScope(Dispatchers.IO) (or other unmanaged CoroutineScope launches).
# Any newly added hostless scope fails CI; removing legacy sites continues to pass.
KOTLIN_HOSTLESS_IO_SCOPE_RATCHET: Dict[str, int] = {
    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LocalApiForegroundService.kt": 1,
    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MiniCPMApplication.kt": 1,
    "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/OmniVoiceSession.kt": 1,
}

ABI_PREFIX = "lib/arm64-v8a/"
PROOT_REQUIRED_LIBS: Tuple[str, ...] = (
    "libmobishell.so",
    "libmobilinux-start.so",
    "libmobilinux-loader.so",
    "libmobitalloc.so",
)

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
ET_DYN = 3
EM_QDSP6 = 164
EM_AARCH64 = 183
PT_LOAD = 1
DEFAULT_MIN_ALIGN = 16384  # 0x4000 (16 KB)


@dataclasses.dataclass(frozen=True)
class Violation:
    rule: str
    location: str
    message: str


@dataclasses.dataclass(frozen=True)
class PtLoadSegment:
    p_offset: int
    p_vaddr: int
    p_filesz: int
    p_memsz: int
    p_align: int


@dataclasses.dataclass(frozen=True)
class ElfSummary:
    ei_class: int
    ei_data: int
    e_type: int
    e_machine: int
    pt_loads: Tuple[PtLoadSegment, ...]


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# 1. Full values*/strings*.xml localization parity
# ---------------------------------------------------------------------------


def _extract_printf_specs(text: str) -> List[str]:
    return [m.group(0) for m in PRINTF_FMT_RE.finditer(text) if m.group(0) != "%%"]


def _format_signature(specs: Sequence[str]) -> Tuple[str, Tuple[str, ...]]:
    has_unindexed = any("$" not in s for s in specs)
    if has_unindexed and len(specs) >= 2:
        return ("ordered", tuple(specs))
    return ("multiset", tuple(sorted(specs)))


def _is_false_attr(value: Optional[str]) -> bool:
    return value is not None and value.strip().lower() == "false"


def _is_formatted_false(element: ET.Element) -> bool:
    return _is_false_attr(element.attrib.get("formatted")) or _is_false_attr(
        element.attrib.get(f"{ANDROID_NS}formatted")
    )


def _is_translatable_false(element: ET.Element) -> bool:
    return _is_false_attr(element.attrib.get("translatable"))


@dataclasses.dataclass(frozen=True)
class _ParsedFormatText:
    formatted_false: bool
    specs: Tuple[str, ...]
    has_stray_percent: bool


@dataclasses.dataclass
class _ParsedStringsFile:
    strings: Dict[str, _ParsedFormatText]
    non_translatable_strings: Set[str]
    string_arrays: Dict[str, List[_ParsedFormatText]]
    non_translatable_arrays: Set[str]
    plurals: Dict[str, Dict[str, _ParsedFormatText]]
    non_translatable_plurals: Set[str]


def _parse_format_text(
    text: str,
    *,
    formatted_false: bool,
    rel: str,
    label: str,
) -> Tuple[_ParsedFormatText, List[Violation]]:
    """Extract printf specs and detect 0-indexed or invalid/unescaped % placeholders."""
    if formatted_false:
        return _ParsedFormatText(formatted_false=True, specs=(), has_stray_percent=False), []

    specs = tuple(_extract_printf_specs(text))
    violations: List[Violation] = []
    for spec in specs:
        if spec.startswith("%0$"):
            violations.append(
                Violation(
                    "strings_xml_parity",
                    rel,
                    f"invalid 0-indexed format specifier `{spec}` in {label}",
                )
            )
    remainder = PRINTF_FMT_RE.sub("", text)
    has_stray_percent = "%" in remainder
    if BROKEN_POSITIONAL_FMT_RE.search(remainder):
        violations.append(
            Violation(
                "strings_xml_parity",
                rel,
                f"invalid positional format specifier in {label}",
            )
        )
    elif specs and has_stray_percent:
        violations.append(
            Violation(
                "strings_xml_parity",
                rel,
                f"unescaped '%' or invalid format conversion in formatted {label}",
            )
        )
    return _ParsedFormatText(
        formatted_false=False,
        specs=specs,
        has_stray_percent=has_stray_percent,
    ), violations


def _compare_format_entries(
    base_entry: _ParsedFormatText,
    loc_entry: _ParsedFormatText,
    *,
    rel: str,
    loc_name: str,
    label: str,
) -> List[Violation]:
    """Compare base vs locale format specifiers, rejecting unilateral formatted='false'."""
    if base_entry.formatted_false:
        return []
    violations: List[Violation] = []
    if loc_entry.formatted_false:
        violations.append(
            Violation(
                "strings_xml_parity",
                rel,
                f"{loc_name} unilaterally sets formatted=\"false\" on {label}",
            )
        )
        return violations
    # If either side is a format string, stray unescaped '%' on the other side is also unsafe.
    if base_entry.specs and loc_entry.has_stray_percent and not loc_entry.specs:
        violations.append(
            Violation(
                "strings_xml_parity",
                rel,
                f"unescaped '%' or invalid format conversion in {loc_name} for formatted {label}",
            )
        )
    elif loc_entry.specs and base_entry.has_stray_percent and not base_entry.specs:
        violations.append(
            Violation(
                "strings_xml_parity",
                rel,
                f"unescaped '%' or invalid format conversion in values for formatted {label}",
            )
        )
    if _format_signature(base_entry.specs) != _format_signature(loc_entry.specs):
        violations.append(
            Violation(
                "strings_xml_parity",
                rel,
                f"format specifier mismatch for {label}: values={list(base_entry.specs)} vs {loc_name}={list(loc_entry.specs)}",
            )
        )
    return violations


def _parse_strings_file(
    path: Path,
    repo_root: Path,
    *,
    is_base: bool,
) -> Tuple[Optional[_ParsedStringsFile], List[Violation]]:
    rel = _rel(path, repo_root)
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return None, [Violation("strings_xml_parity", rel, f"invalid XML: {exc}")]

    if root.tag.rsplit("}", 1)[-1] != "resources":
        return None, [
            Violation(
                "strings_xml_parity",
                rel,
                f"expected <resources> root element, got <{root.tag}>",
            )
        ]

    violations: List[Violation] = []
    strings: Dict[str, _ParsedFormatText] = {}
    non_trans_strings: Set[str] = set()
    arrays: Dict[str, List[_ParsedFormatText]] = {}
    non_trans_arrays: Set[str] = set()
    plurals: Dict[str, Dict[str, _ParsedFormatText]] = {}
    non_trans_plurals: Set[str] = set()

    for el in root:
        tag = el.tag.rsplit("}", 1)[-1]
        if tag not in {"string", "string-array", "plurals"}:
            continue
        name = el.attrib.get("name", "").strip()
        if not name:
            violations.append(
                Violation("strings_xml_parity", rel, f"<{tag}> missing non-empty name attribute")
            )
            continue

        if tag == "string":
            if name in strings or name in non_trans_strings:
                violations.append(
                    Violation("strings_xml_parity", rel, f"duplicate <string> key `{name}`")
                )
                continue
            if is_base and _is_translatable_false(el):
                non_trans_strings.add(name)
                continue
            parsed_text, text_viol = _parse_format_text(
                "".join(el.itertext()),
                formatted_false=_is_formatted_false(el),
                rel=rel,
                label=f"`{name}`",
            )
            violations.extend(text_viol)
            strings[name] = parsed_text
        elif tag == "string-array":
            if name in arrays or name in non_trans_arrays:
                violations.append(
                    Violation("strings_xml_parity", rel, f"duplicate <string-array> key `{name}`")
                )
                continue
            if is_base and _is_translatable_false(el):
                non_trans_arrays.add(name)
                continue
            items: List[_ParsedFormatText] = []
            for idx, item in enumerate(el.findall("item")):
                parsed_item, item_viol = _parse_format_text(
                    "".join(item.itertext()),
                    formatted_false=_is_formatted_false(el) or _is_formatted_false(item),
                    rel=rel,
                    label=f"<string-array name=\"{name}\">[{idx}]",
                )
                violations.extend(item_viol)
                items.append(parsed_item)
            arrays[name] = items
        elif tag == "plurals":
            if name in plurals or name in non_trans_plurals:
                violations.append(
                    Violation("strings_xml_parity", rel, f"duplicate <plurals> key `{name}`")
                )
                continue
            if is_base and _is_translatable_false(el):
                non_trans_plurals.add(name)
                continue
            qty_map: Dict[str, _ParsedFormatText] = {}
            for item in el.findall("item"):
                qty = item.attrib.get("quantity", "").strip()
                if qty not in VALID_PLURAL_QUANTITIES:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"<plurals name=\"{name}\"> has invalid quantity `{qty}`",
                        )
                    )
                    continue
                if qty in qty_map:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"<plurals name=\"{name}\"> has duplicate quantity `{qty}`",
                        )
                    )
                    continue
                parsed_item, item_viol = _parse_format_text(
                    "".join(item.itertext()),
                    formatted_false=_is_formatted_false(el) or _is_formatted_false(item),
                    rel=rel,
                    label=f"<plurals name=\"{name}\">[{qty}]",
                )
                violations.extend(item_viol)
                qty_map[qty] = parsed_item
            if not qty_map:
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        rel,
                        f"<plurals name=\"{name}\"> defines zero <item> elements",
                    )
                )
            plurals[name] = qty_map

    return (
        _ParsedStringsFile(
            strings=strings,
            non_translatable_strings=non_trans_strings,
            string_arrays=arrays,
            non_translatable_arrays=non_trans_arrays,
            plurals=plurals,
            non_translatable_plurals=non_trans_plurals,
        ),
        violations,
    )


def _format_key_sample(keys: Sequence[str], limit: int = 10) -> str:
    sample = ", ".join(keys[:limit])
    if len(keys) > limit:
        sample += f" (+{len(keys) - limit} more)"
    return sample


def _check_cross_file_duplicates(
    locale_dir: Path,
    parsed_by_file: Mapping[str, _ParsedStringsFile],
    repo_root: Path,
) -> List[Violation]:
    violations: List[Violation] = []
    seen_strings: Dict[str, str] = {}
    seen_arrays: Dict[str, str] = {}
    seen_plurals: Dict[str, str] = {}
    for fname in sorted(parsed_by_file):
        parsed = parsed_by_file[fname]
        rel = _rel(locale_dir / fname, repo_root)
        for key in sorted(parsed.strings.keys() | parsed.non_translatable_strings):
            prev = seen_strings.get(key)
            if prev is not None:
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        rel,
                        f"duplicate <string> key `{key}` also defined in `{prev}`",
                    )
                )
            else:
                seen_strings[key] = fname
        for key in sorted(parsed.string_arrays.keys() | parsed.non_translatable_arrays):
            prev = seen_arrays.get(key)
            if prev is not None:
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        rel,
                        f"duplicate <string-array> key `{key}` also defined in `{prev}`",
                    )
                )
            else:
                seen_arrays[key] = fname
        for key in sorted(parsed.plurals.keys() | parsed.non_translatable_plurals):
            prev = seen_plurals.get(key)
            if prev is not None:
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        rel,
                        f"duplicate <plurals> key `{key}` also defined in `{prev}`",
                    )
                )
            else:
                seen_plurals[key] = fname
    return violations


def check_all_strings_xml_parity(repo_root: Path) -> List[Violation]:
    """Validate key and printf-specifier parity across all values*/strings*.xml files."""
    src_root = repo_root / ANDROID_APP_SRC
    main_res = repo_root / ANDROID_MAIN_RES
    if not main_res.is_dir():
        return [
            Violation(
                "strings_xml_parity",
                ANDROID_MAIN_RES.as_posix(),
                "Android main resource directory not found",
            )
        ]

    res_dirs = sorted(
        p for p in src_root.glob("*/res")
        if p.is_dir() and not p.parent.name.startswith("test") and "Test" not in p.parent.name
    )
    if main_res not in res_dirs:
        res_dirs.insert(0, main_res)

    violations: List[Violation] = []
    for res_dir in res_dirs:
        base_dir = res_dir / "values"
        base_files = sorted(p.name for p in base_dir.glob("strings*.xml") if p.is_file()) if base_dir.is_dir() else []
        locale_dirs = sorted(
            p for p in res_dir.glob("values-*")
            if p.is_dir() and any(f.is_file() for f in p.glob("strings*.xml"))
        )

        if res_dir == main_res:
            if not base_files:
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        _rel(base_dir, repo_root),
                        "no values/strings*.xml files found in main resource set",
                    )
                )
                continue
            if not locale_dirs:
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        _rel(res_dir, repo_root),
                        "no locale overlay values-*/strings*.xml files found in main resource set",
                    )
                )
                continue
        elif not base_files and not locale_dirs:
            continue
        elif not base_files and locale_dirs:
            violations.append(
                Violation(
                    "strings_xml_parity",
                    _rel(res_dir, repo_root),
                    "locale overlay strings*.xml files exist without base values/strings*.xml",
                )
            )
            continue

        base_parsed: Dict[str, _ParsedStringsFile] = {}
        for fname in base_files:
            parsed, file_violations = _parse_strings_file(base_dir / fname, repo_root, is_base=True)
            violations.extend(file_violations)
            if parsed is not None:
                base_parsed[fname] = parsed
        violations.extend(_check_cross_file_duplicates(base_dir, base_parsed, repo_root))

        base_file_set = set(base_files)
        for locale_dir in locale_dirs:
            loc_name = locale_dir.name
            loc_files = sorted(p.name for p in locale_dir.glob("strings*.xml") if p.is_file())
            loc_file_set = set(loc_files)

            for missing_file in sorted(base_file_set - loc_file_set):
                base_entry = base_parsed.get(missing_file)
                if base_entry is not None and not (
                    base_entry.strings or base_entry.string_arrays or base_entry.plurals
                ):
                    continue
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        _rel(locale_dir / missing_file, repo_root),
                        f"missing translation file matching values/{missing_file}",
                    )
                )
            for extra_file in sorted(loc_file_set - base_file_set):
                violations.append(
                    Violation(
                        "strings_xml_parity",
                        _rel(locale_dir / extra_file, repo_root),
                        f"extra translation file without matching values/{extra_file}",
                    )
                )

            loc_parsed: Dict[str, _ParsedStringsFile] = {}
            for fname in loc_files:
                parsed, file_violations = _parse_strings_file(locale_dir / fname, repo_root, is_base=False)
                violations.extend(file_violations)
                if parsed is not None:
                    loc_parsed[fname] = parsed
            violations.extend(_check_cross_file_duplicates(locale_dir, loc_parsed, repo_root))

            for fname in sorted(base_file_set & loc_file_set):
                if fname not in base_parsed or fname not in loc_parsed:
                    continue
                b = base_parsed[fname]
                l = loc_parsed[fname]
                rel = _rel(locale_dir / fname, repo_root)

                # <string> parity
                base_keys = set(b.strings.keys())
                loc_keys = set(l.strings.keys()) - b.non_translatable_strings
                missing = sorted(base_keys - loc_keys)
                extra = sorted(loc_keys - base_keys)
                if missing:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"missing {len(missing)} <string> key(s) from values/{fname}: {_format_key_sample(missing)}",
                        )
                    )
                if extra:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"extra {len(extra)} <string> key(s) absent from values/{fname}: {_format_key_sample(extra)}",
                        )
                    )
                for key in sorted(base_keys & loc_keys):
                    violations.extend(
                        _compare_format_entries(
                            b.strings[key],
                            l.strings[key],
                            rel=rel,
                            loc_name=loc_name,
                            label=f"`{key}`",
                        )
                    )

                # <string-array> parity
                b_arr_keys = set(b.string_arrays.keys())
                l_arr_keys = set(l.string_arrays.keys()) - b.non_translatable_arrays
                missing_arr = sorted(b_arr_keys - l_arr_keys)
                extra_arr = sorted(l_arr_keys - b_arr_keys)
                if missing_arr:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"missing {len(missing_arr)} <string-array> key(s) from values/{fname}: {_format_key_sample(missing_arr)}",
                        )
                    )
                if extra_arr:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"extra {len(extra_arr)} <string-array> key(s) absent from values/{fname}: {_format_key_sample(extra_arr)}",
                        )
                    )
                for key in sorted(b_arr_keys & l_arr_keys):
                    b_items = b.string_arrays[key]
                    l_items = l.string_arrays[key]
                    if len(b_items) != len(l_items):
                        violations.append(
                            Violation(
                                "strings_xml_parity",
                                rel,
                                f"<string-array name=\"{key}\"> item count mismatch: values={len(b_items)} vs {loc_name}={len(l_items)}",
                            )
                        )
                        continue
                    for idx, (bi, li) in enumerate(zip(b_items, l_items)):
                        violations.extend(
                            _compare_format_entries(
                                bi,
                                li,
                                rel=rel,
                                loc_name=loc_name,
                                label=f"<string-array name=\"{key}\">[{idx}]",
                            )
                        )

                # <plurals> parity
                b_plu_keys = set(b.plurals.keys())
                l_plu_keys = set(l.plurals.keys()) - b.non_translatable_plurals
                missing_plu = sorted(b_plu_keys - l_plu_keys)
                extra_plu = sorted(l_plu_keys - b_plu_keys)
                if missing_plu:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"missing {len(missing_plu)} <plurals> key(s) from values/{fname}: {_format_key_sample(missing_plu)}",
                        )
                    )
                if extra_plu:
                    violations.append(
                        Violation(
                            "strings_xml_parity",
                            rel,
                            f"extra {len(extra_plu)} <plurals> key(s) absent from values/{fname}: {_format_key_sample(extra_plu)}",
                        )
                    )
                for key in sorted(b_plu_keys & l_plu_keys):
                    b_qty = b.plurals[key]
                    l_qty = l.plurals[key]
                    fallback_entry = b_qty.get("other")
                    for qty, l_entry in sorted(l_qty.items()):
                        ref_entry = b_qty.get(qty, fallback_entry)
                        if ref_entry is None:
                            continue
                        violations.extend(
                            _compare_format_entries(
                                ref_entry,
                                l_entry,
                                rel=rel,
                                loc_name=loc_name,
                                label=f"<plurals name=\"{key}\">[{qty}]",
                            )
                        )

    return violations


# ---------------------------------------------------------------------------
# 2. backup_rules.xml <-> data_extraction_rules.xml <-> filesDir closure
# ---------------------------------------------------------------------------


def _parse_backup_rule_elements(
    section: ET.Element,
    location: str,
) -> Tuple[Set[Tuple[str, str, str]], List[Violation]]:
    rules: Set[Tuple[str, str, str]] = set()
    violations: List[Violation] = []
    for child in section:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag not in {"exclude", "include"}:
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    location,
                    f"unexpected rule element <{tag}> (expected <exclude> or <include>)",
                )
            )
            continue
        domain = child.attrib.get("domain", "").strip()
        path = child.attrib.get("path", "").strip()
        if not domain or not path:
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    location,
                    f"<{tag}> must declare non-empty domain and path attributes",
                )
            )
            continue
        norm_check = path.replace("\\", "/")
        if norm_check.startswith("/") or ".." in norm_check.split("/"):
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    location,
                    f"<{tag} domain=\"{domain}\" path=\"{path}\"> uses invalid absolute or traversal path",
                )
            )
            continue
        entry = (tag, domain, path)
        if entry in rules:
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    location,
                    f"duplicate rule <{tag} domain=\"{domain}\" path=\"{path}\" />",
                )
            )
            continue
        rules.add(entry)
    return rules, violations


def _strip_kotlin_java_comments(text: str) -> str:
    """Replace // and /* ... */ comments with spaces while keeping line numbers and strings."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Kotlin triple-quoted raw string
        if text.startswith('"""', i):
            end = text.find('"""', i + 3)
            if end < 0:
                out.append(text[i:])
                break
            out.append(text[i : end + 3])
            i = end + 3
            continue
        # Double-quoted string literal
        if ch == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # Character literal
        if ch == "'":
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "'" or text[j] == "\n":
                    j += 1
                    break
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i + 2)
            if j < 0:
                out.append(" " * (n - i))
                break
            out.append(" " * (j - i))
            i = j
            continue
        # Block comment (supports nested Kotlin /* ... /* ... */ ... */)
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if text[j] == "/" and j + 1 < n and text[j + 1] == "*":
                    depth += 1
                    out.append("  ")
                    j += 2
                elif text[j] == "*" and j + 1 < n and text[j + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    j += 2
                else:
                    out.append("\n" if text[j] == "\n" else " ")
                    j += 1
            out.append("  ")
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_balanced_arg(text: str, start: int, stop_chars: str = ",)") -> Optional[Tuple[str, int]]:
    """Extract a single call argument starting at *start*, honoring nesting and quotes."""
    depth_paren = 0
    depth_brace = 0
    depth_bracket = 0
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if text.startswith('"""', i):
            end = text.find('"""', i + 3)
            if end < 0:
                return None
            i = end + 3
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'":
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "'":
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            if depth_paren == 0 and depth_brace == 0 and depth_bracket == 0 and ")" in stop_chars:
                return text[start:i].strip(), i
            depth_paren = max(0, depth_paren - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif (
            depth_paren == 0
            and depth_brace == 0
            and depth_bracket == 0
            and ch in stop_chars
        ):
            return text[start:i].strip(), i
        i += 1
    return None


def _mask_strings_preserve_layout(stripped_text: str) -> str:
    """Replace characters inside string/char literals with spaces while preserving length and newlines."""
    out: List[str] = []
    i = 0
    n = len(stripped_text)
    while i < n:
        ch = stripped_text[i]
        if stripped_text.startswith('"""', i):
            out.append('"""')
            i += 3
            while i < n and not stripped_text.startswith('"""', i):
                out.append("\n" if stripped_text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append('"""')
                i += 3
            continue
        if ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if stripped_text[i] == "\\" and i + 1 < n:
                    out.append("\n" if stripped_text[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                if stripped_text[i] == '"':
                    out.append('"')
                    i += 1
                    break
                out.append("\n" if stripped_text[i] == "\n" else " ")
                i += 1
            continue
        if ch == "'":
            out.append("'")
            i += 1
            while i < n:
                if stripped_text[i] == "\\" and i + 1 < n:
                    out.append("\n" if stripped_text[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                if stripped_text[i] == "'" or stripped_text[i] == "\n":
                    out.append(stripped_text[i])
                    i += 1
                    break
                out.append(" ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_call_args(text: str, open_paren_after: int) -> Optional[Tuple[List[str], int]]:
    """Extract all top-level comma-separated arguments starting right after '('."""
    args: List[str] = []
    pos = open_paren_after
    n = len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos < n and text[pos] == ")":
            return args, pos
        extracted = _extract_balanced_arg(text, pos, stop_chars=",)")
        if extracted is None:
            return None
        arg, end_pos = extracted
        args.append(arg)
        if text[end_pos] == ")":
            return args, end_pos
        pos = end_pos + 1
    return None


CONST_DECL_RE = re.compile(
    r"""(?<![A-Za-z0-9_])
    (?:
        (?:const\s+)?val\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*String\s*)?
        |
        (?:(?:public|private|protected)\s+)?(?:static\s+final|final\s+static)\s+String\s+([A-Za-z_][A-Za-z0-9_]*)
    )
    \s*=\s*"((?:[^"\\]|\\.)*)"
    """,
    re.VERBOSE,
)

VAL_DECL_RE = re.compile(r"""(?<![A-Za-z0-9_])(?:const\s+)?val\s+([A-Za-z_][A-Za-z0-9_]*)\b""")
VAR_DECL_RE = re.compile(r"""(?<![A-Za-z0-9_])var\s+([A-Za-z_][A-Za-z0-9_]*)\b""")
KOTLIN_TYPED_PARAM_RE = re.compile(
    r"""(?<=[(,])\s*(?:(?:val|var|vararg|noinline|crossinline|private|internal|public|protected|override)\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_<>.?]*)"""
)
KOTLIN_LOCAL_TYPED_VAR_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:val|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Z][A-Za-z0-9_]*)"""
)
JAVA_TYPED_PARAM_RE = re.compile(
    r"""(?<=[(,])\s*(?:final\s+)?([A-Za-z_][A-Za-z0-9_<>\[\].?]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?=[,)])"""
)
LAMBDA_PARAM_RE = re.compile(
    r"""\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*->"""
)
FOR_LOOP_VAR_RE = re.compile(r"""(?<![A-Za-z0-9_])for\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+in\b""")
NON_PARAM_KEYWORDS = frozenset({"return", "throw", "new", "else", "case", "package", "import"})
NON_CTOR_KEYWORDS = frozenset(
    {"class", "interface", "object", "enum", "annotation", "fun", "constructor", "extends", "implements"}
)

FILES_DIR_EXPR_RE = re.compile(
    r"""^\s*
    (?:[A-Za-z_][A-Za-z0-9_?()!]*\s*\.\s*)*
    (?:filesDir|getFilesDir\s*\(\s*\))
    (?:\s*!!)?
    (?:\s*\.\s*(?:canonicalFile|absoluteFile|canonicalPath|absolutePath|path|toString\s*\(\s*\)))*
    \s*$""",
    re.VERBOSE,
)

FILE_CALL_RE = re.compile(r"""(?<![A-Za-z0-9_])File\s*\(""")

FILES_DIR_RESOLVE_RE = re.compile(
    r"""(?<![A-Za-z0-9_])
    (?:filesDir|getFilesDir\s*\(\s*\))
    (?:\s*!!)?
    (?:\s*\.\s*(?:canonicalFile|absoluteFile|toPath\s*\(\s*\)))*
    \s*\.\s*resolve\s*\(\s*""",
    re.VERBOSE,
)

FILES_DIR_PATHS_GET_RE = re.compile(
    r"""(?<![A-Za-z0-9_])(?:Paths\.get|Path\.of)\s*\(\s*
    (?:[A-Za-z_][A-Za-z0-9_?()]*\s*\.\s*)*
    (?:filesDir|getFilesDir\s*\(\s*\))
    (?:\s*!!)?
    (?:\s*\.\s*(?:canonicalFile|absoluteFile|canonicalPath|absolutePath|path|toString\s*\(\s*\)))*
    \s*,\s*""",
    re.VERBOSE,
)

OPEN_FILE_OUTPUT_RE = re.compile(r"""(?<![A-Za-z0-9_])openFileOutput\s*\(\s*""")
UPPER_CALL_RE = re.compile(r"""(?<![A-Za-z0-9_.])([A-Z][A-Za-z0-9_]*)\s*\(""")
NAMED_ARG_PREFIX_RE = re.compile(r"""^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?!=)(.+)$""", re.DOTALL)


@dataclasses.dataclass
class _FileSymbolInfo:
    stripped: str
    masked: str
    local_consts: Dict[str, Set[str]]
    tainted_locals: Set[str]
    qualified_consts: Dict[str, Set[str]]
    tainted_qualified: Set[str]
    var_types: Dict[str, List[Tuple[int, str]]]
    ctor_calls: Dict[str, List[List[str]]]


def _scan_type_spans_and_depths(
    masked_text: str,
) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int, str]], List[int]]:
    """Scan string-masked text for enclosing type body spans, primary-ctor spans, and paren depths."""
    n = len(masked_text)
    paren_depths = [0] * (n + 1)
    type_spans: List[Tuple[int, int, str]] = []
    ctor_spans: List[Tuple[int, int, str]] = []
    type_stack: List[Tuple[str, int, int]] = []
    brace_depth = 0
    paren_depth = 0
    pending_type: Optional[str] = None
    active_ctor: Optional[Tuple[str, int, int]] = None

    i = 0
    while i < n:
        paren_depths[i] = paren_depth
        ch = masked_text[i]
        if ch == "(":
            paren_depth += 1
            if paren_depth == 1 and pending_type is not None and active_ctor is None:
                active_ctor = (pending_type, i, paren_depth)
            i += 1
            continue
        if ch == ")":
            if active_ctor is not None and paren_depth == active_ctor[2]:
                ctor_spans.append((active_ctor[1], i, active_ctor[0]))
                active_ctor = None
            paren_depth = max(0, paren_depth - 1)
            i += 1
            continue
        if ch == "{":
            brace_depth += 1
            if paren_depth == 0 and pending_type is not None:
                type_stack.append((pending_type, i, brace_depth))
                pending_type = None
            i += 1
            continue
        if ch == "}":
            while type_stack and type_stack[-1][2] == brace_depth:
                owner, start_pos, _ = type_stack.pop()
                type_spans.append((start_pos, i, owner))
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if ch == ";" and paren_depth == 0:
            pending_type = None
            i += 1
            continue
        if paren_depth == 0 and (ch.isalpha() or ch == "_"):
            j = i + 1
            while j < n and (masked_text[j].isalnum() or masked_text[j] == "_"):
                paren_depths[j] = paren_depth
                j += 1
            word = masked_text[i:j]
            if word == "companion":
                # Keep companion objects bound to their enclosing class/object.
                k = j
                while k < n and masked_text[k].isspace():
                    paren_depths[k] = paren_depth
                    k += 1
                if masked_text[k : k + 6] == "object" and (
                    k + 6 >= n or not (masked_text[k + 6].isalnum() or masked_text[k + 6] == "_")
                ):
                    for p in range(k, k + 6):
                        paren_depths[p] = paren_depth
                    i = k + 6
                    continue
            elif word in ("object", "class", "interface"):
                k = j
                while k < n and masked_text[k].isspace():
                    paren_depths[k] = paren_depth
                    k += 1
                if k < n and (masked_text[k].isalpha() or masked_text[k] == "_"):
                    m_end = k + 1
                    while m_end < n and (masked_text[m_end].isalnum() or masked_text[m_end] == "_"):
                        paren_depths[m_end] = paren_depth
                        m_end += 1
                    pending_type = masked_text[k:m_end]
                    i = m_end
                    continue
            elif word in ("fun", "val", "var", "typealias"):
                pending_type = None
            i = j
            continue
        i += 1

    paren_depths[n] = paren_depth
    while type_stack:
        owner, start_pos, _ = type_stack.pop()
        type_spans.append((start_pos, n, owner))
    return type_spans, ctor_spans, paren_depths


def _enclosing_owner(pos: int, type_spans: Sequence[Tuple[int, int, str]]) -> Optional[str]:
    best_owner: Optional[str] = None
    best_start = -1
    for start, end, owner in type_spans:
        if start <= pos <= end and start > best_start:
            best_start = start
            best_owner = owner
    return best_owner


def _collect_file_symbols(stripped_text: str, *, is_java: bool = False) -> _FileSymbolInfo:
    """Collect constants, taint sets, variable types, and constructor calls with real scope tracking."""
    masked = _mask_strings_preserve_layout(stripped_text)
    type_spans, ctor_spans, paren_depths = _scan_type_spans_and_depths(masked)

    local_consts: Dict[str, Set[str]] = collections.defaultdict(set)
    tainted_locals: Set[str] = set()
    qualified_consts: Dict[str, Set[str]] = collections.defaultdict(set)
    tainted_qualified: Set[str] = set()
    var_types: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
    ctor_calls: Dict[str, List[List[str]]] = collections.defaultdict(list)

    static_val_positions: Set[int] = set()
    for m in CONST_DECL_RE.finditer(stripped_text):
        pos = m.start()
        name = m.group(1) or m.group(2)
        value = m.group(3)
        owner = _enclosing_owner(pos, type_spans) or _enclosing_owner(pos, ctor_spans)
        # Constructor defaults (paren_depth > 0) and string templates with '$' are NOT static constants.
        if paren_depths[pos] > 0 or "$" in value:
            tainted_locals.add(name)
            if owner:
                tainted_qualified.add(f"{owner}.{name}")
            continue
        static_val_positions.add(pos)
        local_consts[name].add(value)
        if owner:
            qualified_consts[f"{owner}.{name}"].add(value)

    # Any var declaration or non-static val declaration taints the symbol.
    for m in VAR_DECL_RE.finditer(masked):
        name = m.group(1)
        tainted_locals.add(name)
        owner = _enclosing_owner(m.start(), type_spans) or _enclosing_owner(m.start(), ctor_spans)
        if owner:
            tainted_qualified.add(f"{owner}.{name}")

    for m in VAL_DECL_RE.finditer(masked):
        pos = m.start()
        name = m.group(1)
        if pos not in static_val_positions:
            tainted_locals.add(name)
            owner = _enclosing_owner(pos, type_spans)
            if owner:
                tainted_qualified.add(f"{owner}.{name}")

    # Function/constructor/lambda parameters taint local names and record declared receiver types.
    for m in KOTLIN_TYPED_PARAM_RE.finditer(masked):
        if paren_depths[m.start()] == 0:
            continue
        param_name = m.group(1)
        raw_type = m.group(2).split("<", 1)[0].rstrip("?").rsplit(".", 1)[-1]
        tainted_locals.add(param_name)
        if raw_type and raw_type[0].isupper():
            var_types[param_name].append((m.start(), raw_type))

    for m in KOTLIN_LOCAL_TYPED_VAR_RE.finditer(masked):
        var_types[m.group(1)].append((m.start(), m.group(2)))

    if is_java:
        for m in JAVA_TYPED_PARAM_RE.finditer(masked):
            if paren_depths[m.start()] == 0:
                continue
            type_tok = m.group(1)
            param_name = m.group(2)
            if type_tok in NON_PARAM_KEYWORDS or param_name in NON_PARAM_KEYWORDS:
                continue
            tainted_locals.add(param_name)
            clean_type = type_tok.split("<", 1)[0].rstrip("[]").rsplit(".", 1)[-1]
            if clean_type and clean_type[0].isupper():
                var_types[param_name].append((m.start(), clean_type))

    for m in LAMBDA_PARAM_RE.finditer(masked):
        for raw_param in m.group(1).split(","):
            p = raw_param.strip()
            if p and p != "_":
                tainted_locals.add(p)

    for m in FOR_LOOP_VAR_RE.finditer(masked):
        tainted_locals.add(m.group(1))

    # Collect uppercase constructor/factory calls (skipping class/interface declarations and File()).
    for m in UPPER_CALL_RE.finditer(masked):
        type_name = m.group(1)
        if type_name in {"File", "String", "Intent", "Uri"}:
            continue
        prefix = masked[max(0, m.start() - 32) : m.start()].rstrip()
        if prefix.endswith(":"):
            continue
        prev_word_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", prefix)
        if prev_word_match and prev_word_match.group(1) in NON_CTOR_KEYWORDS:
            continue
        extracted = _extract_call_args(stripped_text, m.end())
        if extracted is not None:
            args, _ = extracted
            ctor_calls[type_name].append(args)

    return _FileSymbolInfo(
        stripped=stripped_text,
        masked=masked,
        local_consts=local_consts,
        tainted_locals=tainted_locals,
        qualified_consts=qualified_consts,
        tainted_qualified=tainted_qualified,
        var_types=var_types,
        ctor_calls=ctor_calls,
    )


def _expand_kotlin_template(
    raw: str,
    local_consts: Mapping[str, Set[str]],
    tainted_locals: Set[str],
    qualified_consts: Mapping[str, Set[str]],
    tainted_qualified: Set[str],
) -> Optional[List[str]]:
    """Expand leading Kotlin $IDENT / ${IDENT} template references (fail-closed on tainted/unknown)."""
    candidates: List[str] = [raw]

    for pattern, lookup_qual in (
        (re.compile(r"\$\{([^}]+)\}"), True),
        (re.compile(r"(?<!\\)\$([A-Za-z_][A-Za-z0-9_]*)"), False),
    ):
        next_candidates: List[str] = []
        for text in candidates:
            matches = list(pattern.finditer(text))
            if not matches:
                next_candidates.append(text)
                continue
            expanded_list = [text]
            for match in matches:
                expr = match.group(1).strip()
                if expr == "File.separator" or expr == "File.separatorChar":
                    expanded_list = [cur.replace(match.group(0), "/", 1) for cur in expanded_list]
                    continue
                vals: Set[str] = set()
                if expr in local_consts and expr not in tainted_locals:
                    vals.update(local_consts[expr])
                if lookup_qual and expr in qualified_consts and expr not in tainted_qualified:
                    vals.update(qualified_consts[expr])
                if not vals:
                    continue
                updated: List[str] = []
                for cur in expanded_list:
                    for val in sorted(vals):
                        updated.append(cur.replace(match.group(0), val, 1))
                expanded_list = updated
            next_candidates.extend(expanded_list)
        candidates = next_candidates

    results: List[str] = []
    for expanded in candidates:
        leading = expanded.lstrip("./").split("/", 1)[0]
        if "$" in leading or not leading:
            return None
        results.append(expanded)
    return sorted(set(results))


def _split_top_level_plus(expr: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str = False
    i = 0
    while i < len(expr):
        ch = expr[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(expr):
                cur.append(expr[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "+" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _strip_outer_parens(expr: str) -> str:
    expr = expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        depth = 0
        balanced_whole = True
        for idx, ch in enumerate(expr):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(expr) - 1:
                    balanced_whole = False
                    break
        if balanced_whole and depth == 0:
            expr = expr[1:-1].strip()
        else:
            break
    return expr


def _is_files_dir_expr(expr: str) -> bool:
    return bool(FILES_DIR_EXPR_RE.match(_strip_outer_parens(expr)))


def _resolve_type_property_from_ctors(
    type_name: str,
    attr: str,
    ctor_calls_global: Mapping[str, Sequence[Tuple[_FileSymbolInfo, List[str]]]],
    qualified_consts: Mapping[str, Set[str]],
    tainted_qualified: Set[str],
) -> Optional[List[str]]:
    """Resolve receiver.attr ONLY if every constructor call to type_name passes static attr=..."""
    if f"{type_name}.{attr}" in tainted_qualified:
        return None
    calls = ctor_calls_global.get(type_name)
    if not calls:
        return None

    resolved_values: Set[str] = set()
    for call_file, args in calls:
        matched_rhs: Optional[str] = None
        for arg in args:
            m = NAMED_ARG_PREFIX_RE.match(arg.strip())
            if m and m.group(1) == attr:
                matched_rhs = m.group(2).strip()
                break
        if matched_rhs is None:
            # Positional call or omitted named arg: cannot statically prove closed value set.
            return None
        vals = _resolve_child_expr(
            matched_rhs,
            call_file,
            -1,
            qualified_consts,
            tainted_qualified,
            ctor_calls_global=None,
        )
        if not vals:
            return None
        resolved_values.update(vals)

    return sorted(resolved_values) if resolved_values else None


def _resolve_child_expr(
    expr: str,
    file_info: _FileSymbolInfo,
    call_offset: int,
    qualified_consts: Mapping[str, Set[str]],
    tainted_qualified: Set[str],
    *,
    ctor_calls_global: Optional[Mapping[str, Sequence[Tuple[_FileSymbolInfo, List[str]]]]] = None,
) -> Optional[List[str]]:
    expr = _strip_outer_parens(expr)
    if not expr:
        return None
    if expr in {"File.separator", "File.separatorChar", "'/'"}:
        return ["/"]

    # Concatenation (e.g. DIR + "/sub" or "prefix/" + dynamicName)
    plus_parts = _split_top_level_plus(expr)
    if len(plus_parts) > 1:
        first_resolved = _resolve_child_expr(
            plus_parts[0],
            file_info,
            call_offset,
            qualified_consts,
            tainted_qualified,
            ctor_calls_global=ctor_calls_global,
        )
        if not first_resolved:
            return None
        rest_resolved = [
            _resolve_child_expr(
                p,
                file_info,
                call_offset,
                qualified_consts,
                tainted_qualified,
                ctor_calls_global=ctor_calls_global,
            )
            for p in plus_parts[1:]
        ]
        if all(r is not None and len(r) == 1 for r in rest_resolved):
            suffix = "".join(r[0] for r in rest_resolved if r is not None)
            return sorted({base + suffix for base in first_resolved})
        # If the first segment already ends at a directory boundary (or the second segment starts with "/"),
        # the top-level directory under filesDir is uniquely determined.
        second = rest_resolved[0]
        if second and all(s.startswith("/") for s in second):
            # Ignore a bare leading "/" segment (e.g. "/" + dynamicName)
            non_empty = [b for b in first_resolved if b.strip("/")]
            if non_empty:
                return sorted({base.rstrip("/") + "/" for base in non_empty})
            return None
        if all(base.endswith("/") and base.strip("/") for base in first_resolved):
            return sorted(set(first_resolved))
        return None

    # Double-quoted string literal (including Kotlin string templates)
    if len(expr) >= 2 and expr[0] == '"' and expr[-1] == '"' and not expr.startswith('"""'):
        inner = expr[1:-1]
        if "$" in inner:
            return _expand_kotlin_template(
                inner,
                file_info.local_consts,
                file_info.tainted_locals,
                qualified_consts,
                tainted_qualified,
            )
        return [inner]

    # Simple constant identifier (fail-closed if shadowed by param/var/non-literal val)
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", expr):
        if expr in file_info.tainted_locals:
            return None
        if expr in file_info.local_consts:
            return sorted(file_info.local_consts[expr])
        return None

    # Qualified Owner.CONST or typed receiver.attr (e.g. MoeProfile.TRUST_DIR or spec.relativeDir)
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*", expr):
        if expr in tainted_qualified:
            return None
        if expr in qualified_consts:
            return sorted(qualified_consts[expr])
        if ctor_calls_global is None:
            return None
        receiver, attr = expr.split(".", 1)
        decls = file_info.var_types.get(receiver, [])
        if not decls:
            return None
        # Check all candidate declared types for receiver so cross-function shadowing cannot slip through.
        candidate_types = sorted({t for _, t in decls})
        combined: Set[str] = set()
        for type_name in candidate_types:
            vals = _resolve_type_property_from_ctors(
                type_name,
                attr,
                ctor_calls_global,
                qualified_consts,
                tainted_qualified,
            )
            if not vals:
                return None
            combined.update(vals)
        return sorted(combined) if combined else None

    return None


def _extract_single_arg_filesdir_child(
    arg: str,
    file_info: _FileSymbolInfo,
    call_offset: int,
    qualified_consts: Mapping[str, Set[str]],
    tainted_qualified: Set[str],
    ctor_calls_global: Mapping[str, Sequence[Tuple[_FileSymbolInfo, List[str]]]],
) -> Optional[Tuple[str, Optional[List[str]]]]:
    """Detect File("${ctx.filesDir}/...") or File(ctx.filesDir.absolutePath + "/...").

    Returns None if *arg* does not reference filesDir as base, otherwise (display_expr, resolved_or_None).
    """
    m_named = NAMED_ARG_PREFIX_RE.match(arg.strip())
    expr = m_named.group(2).strip() if (m_named and m_named.group(1) in {"pathname", "path"}) else arg.strip()
    expr = _strip_outer_parens(expr)

    # Case 1: String template "${ctx.filesDir}/..." or "$filesDir/..."
    if len(expr) >= 2 and expr[0] == '"' and expr[-1] == '"' and not expr.startswith('"""'):
        inner = expr[1:-1]
        m_braced = re.match(r"^\$\{\s*([^}]+)\s*\}(.*)$", inner)
        m_simple = re.match(r"^\$(filesDir)(?![A-Za-z0-9_])(.*)$", inner)
        tail: Optional[str] = None
        if m_braced and _is_files_dir_expr(m_braced.group(1)):
            tail = m_braced.group(2)
        elif m_simple:
            tail = m_simple.group(2)
        if tail is None:
            return None
        if not tail:
            return None  # Bare File("${ctx.filesDir}") without child path
        if tail.startswith("${File.separator}"):
            tail = "/" + tail[len("${File.separator}") :]
        if not tail.startswith("/"):
            return (expr, None)
        child_tpl = tail.lstrip("/")
        if not child_tpl:
            return None
        resolved = _resolve_child_expr(
            f'"{child_tpl}"',
            file_info,
            call_offset,
            qualified_consts,
            tainted_qualified,
            ctor_calls_global=ctor_calls_global,
        )
        return (expr, resolved)

    # Case 2: Concatenation ctx.filesDir.absolutePath + "/..." OR "${ctx.filesDir}/..." + ...
    parts = _split_top_level_plus(expr)
    if len(parts) > 1 and _is_files_dir_expr(parts[0]):
        rest_expr = " + ".join(parts[1:])
        resolved_rest = _resolve_child_expr(
            rest_expr,
            file_info,
            call_offset,
            qualified_consts,
            tainted_qualified,
            ctor_calls_global=ctor_calls_global,
        )
        if not resolved_rest:
            # Handle leading "/" + childExpr (e.g. filesDir.absolutePath + "/" + "secret" or "/" + dynamic)
            if len(parts) >= 3:
                sep = _resolve_child_expr(
                    parts[1],
                    file_info,
                    call_offset,
                    qualified_consts,
                    tainted_qualified,
                    ctor_calls_global=ctor_calls_global,
                )
                if sep == ["/"]:
                    tail_resolved = _resolve_child_expr(
                        " + ".join(parts[2:]),
                        file_info,
                        call_offset,
                        qualified_consts,
                        tainted_qualified,
                        ctor_calls_global=ctor_calls_global,
                    )
                    if tail_resolved:
                        cleaned = [r.lstrip("/") for r in tail_resolved if r.lstrip("/")]
                        return (expr, cleaned if cleaned else None)
            return (expr, None)
        cleaned = [r.lstrip("/") for r in resolved_rest if r.lstrip("/")]
        return (expr, cleaned if cleaned else None)

    if len(parts) > 1:
        p0 = _strip_outer_parens(parts[0])
        if len(p0) >= 2 and p0[0] == '"' and p0[-1] == '"' and not p0.startswith('"""'):
            inner0 = p0[1:-1]
            m_b0 = re.match(r"^\$\{\s*([^}]+)\s*\}(.*)$", inner0)
            m_s0 = re.match(r"^\$(filesDir)(?![A-Za-z0-9_])(.*)$", inner0)
            tail0: Optional[str] = None
            if m_b0 and _is_files_dir_expr(m_b0.group(1)):
                tail0 = m_b0.group(2)
            elif m_s0:
                tail0 = m_s0.group(2)
            if tail0 is not None:
                if tail0.startswith("${File.separator}"):
                    tail0 = "/" + tail0[len("${File.separator}") :]
                if tail0 == "/":
                    tail_resolved = _resolve_child_expr(
                        " + ".join(parts[1:]),
                        file_info,
                        call_offset,
                        qualified_consts,
                        tainted_qualified,
                        ctor_calls_global=ctor_calls_global,
                    )
                    if tail_resolved:
                        cleaned = [r.lstrip("/") for r in tail_resolved if r.lstrip("/")]
                        return (expr, cleaned if cleaned else None)
                    return (expr, None)
                if tail0.startswith("/"):
                    child_prefix = tail0.lstrip("/")
                    combined_expr = f'"{child_prefix}" + ' + " + ".join(parts[1:])
                    resolved_comb = _resolve_child_expr(
                        combined_expr,
                        file_info,
                        call_offset,
                        qualified_consts,
                        tainted_qualified,
                        ctor_calls_global=ctor_calls_global,
                    )
                    return (expr, resolved_comb)
                return (expr, None)

    return None


def _normalize_relative_path(raw: str) -> Optional[str]:
    norm = raw.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    while "//" in norm:
        norm = norm.replace("//", "/")
    norm = norm.rstrip("/")
    if not norm or norm.startswith("/") or ".." in norm.split("/"):
        return None
    return norm


def _is_path_excluded(rel_path: str, rules: Set[Tuple[str, str, str]]) -> bool:
    """Return True if *rel_path* is excluded under domain='file' and not re-included."""
    excluded = False
    for tag, domain, rule_path in rules:
        if tag != "exclude" or domain != "file":
            continue
        p = rule_path.replace("\\", "/").strip()
        while p.startswith("./"):
            p = p[2:]
        p = p.rstrip("/")
        if p in ("", ".") or rel_path == p or rel_path.startswith(p + "/"):
            excluded = True
            break
    if not excluded:
        return False
    # Reject if an <include domain="file"> re-includes this path or any descendant.
    for tag, domain, rule_path in rules:
        if tag != "include" or domain != "file":
            continue
        p = rule_path.replace("\\", "/").strip()
        while p.startswith("./"):
            p = p[2:]
        p = p.rstrip("/")
        if p in ("", ".") or rel_path == p or rel_path.startswith(p + "/") or p.startswith(rel_path + "/"):
            return False
    return True


def check_backup_rules_closure(
    repo_root: Path,
    *,
    pending_ratchet: Mapping[str, str] = PENDING_BACKUP_EXCLUSION_RATCHET,
    safe_allowlist: Mapping[str, str] = SAFE_FILES_DIR_BACKUP_ALLOWLIST,
) -> List[Violation]:
    """Verify backup XML 3-way parity, manifest wiring, and filesDir exclusion closure."""
    violations: List[Violation] = []

    # 1. AndroidManifest wiring check
    manifest_path = repo_root / ANDROID_MANIFEST
    if not manifest_path.is_file():
        violations.append(
            Violation("backup_rules_symmetry", ANDROID_MANIFEST.as_posix(), "AndroidManifest.xml not found")
        )
    else:
        try:
            m_root = ET.parse(manifest_path).getroot()
            app_el = m_root.find("application")
            if app_el is None:
                violations.append(
                    Violation("backup_rules_symmetry", ANDROID_MANIFEST.as_posix(), "missing <application> element")
                )
            else:
                full_backup = app_el.attrib.get(f"{ANDROID_NS}fullBackupContent", "").strip()
                data_extract = app_el.attrib.get(f"{ANDROID_NS}dataExtractionRules", "").strip()
                if full_backup != "@xml/backup_rules":
                    violations.append(
                        Violation(
                            "backup_rules_symmetry",
                            ANDROID_MANIFEST.as_posix(),
                            f"expected android:fullBackupContent=\"@xml/backup_rules\", got `{full_backup or '<missing>'}`",
                        )
                    )
                if data_extract != "@xml/data_extraction_rules":
                    violations.append(
                        Violation(
                            "backup_rules_symmetry",
                            ANDROID_MANIFEST.as_posix(),
                            f"expected android:dataExtractionRules=\"@xml/data_extraction_rules\", got `{data_extract or '<missing>'}`",
                        )
                    )
        except (ET.ParseError, OSError) as exc:
            violations.append(
                Violation("backup_rules_symmetry", ANDROID_MANIFEST.as_posix(), f"invalid XML: {exc}")
            )

    # 2. Parse backup_rules.xml and data_extraction_rules.xml
    backup_path = repo_root / BACKUP_RULES_REL
    extract_path = repo_root / DATA_EXTRACTION_RULES_REL

    backup_rules: Optional[Set[Tuple[str, str, str]]] = None
    cloud_rules: Optional[Set[Tuple[str, str, str]]] = None
    transfer_rules: Optional[Set[Tuple[str, str, str]]] = None

    if not backup_path.is_file():
        violations.append(
            Violation("backup_rules_symmetry", BACKUP_RULES_REL.as_posix(), "backup_rules.xml not found")
        )
    else:
        try:
            b_root = ET.parse(backup_path).getroot()
            if b_root.tag.rsplit("}", 1)[-1] != "full-backup-content":
                violations.append(
                    Violation(
                        "backup_rules_symmetry",
                        BACKUP_RULES_REL.as_posix(),
                        f"expected <full-backup-content> root, got <{b_root.tag}>",
                    )
                )
            else:
                backup_rules, b_viol = _parse_backup_rule_elements(b_root, BACKUP_RULES_REL.as_posix())
                violations.extend(b_viol)
        except (ET.ParseError, OSError) as exc:
            violations.append(
                Violation("backup_rules_symmetry", BACKUP_RULES_REL.as_posix(), f"invalid XML: {exc}")
            )

    if not extract_path.is_file():
        violations.append(
            Violation(
                "backup_rules_symmetry",
                DATA_EXTRACTION_RULES_REL.as_posix(),
                "data_extraction_rules.xml not found",
            )
        )
    else:
        try:
            e_root = ET.parse(extract_path).getroot()
            if e_root.tag.rsplit("}", 1)[-1] != "data-extraction-rules":
                violations.append(
                    Violation(
                        "backup_rules_symmetry",
                        DATA_EXTRACTION_RULES_REL.as_posix(),
                        f"expected <data-extraction-rules> root, got <{e_root.tag}>",
                    )
                )
            else:
                for child in e_root:
                    child_tag = child.tag.rsplit("}", 1)[-1]
                    if child_tag not in {"cloud-backup", "device-transfer"}:
                        violations.append(
                            Violation(
                                "backup_rules_symmetry",
                                DATA_EXTRACTION_RULES_REL.as_posix(),
                                f"unexpected top-level element <{child_tag}> in data_extraction_rules.xml",
                            )
                        )
                cloud_els = [c for c in e_root if c.tag.rsplit("}", 1)[-1] == "cloud-backup"]
                transfer_els = [c for c in e_root if c.tag.rsplit("}", 1)[-1] == "device-transfer"]
                if len(cloud_els) != 1:
                    violations.append(
                        Violation(
                            "backup_rules_symmetry",
                            DATA_EXTRACTION_RULES_REL.as_posix(),
                            f"expected exactly 1 <cloud-backup> section, found {len(cloud_els)}",
                        )
                    )
                else:
                    cloud_rules, c_viol = _parse_backup_rule_elements(
                        cloud_els[0], f"{DATA_EXTRACTION_RULES_REL.as_posix()} (<cloud-backup>)"
                    )
                    violations.extend(c_viol)
                if len(transfer_els) != 1:
                    violations.append(
                        Violation(
                            "backup_rules_symmetry",
                            DATA_EXTRACTION_RULES_REL.as_posix(),
                            f"expected exactly 1 <device-transfer> section, found {len(transfer_els)}",
                        )
                    )
                else:
                    transfer_rules, t_viol = _parse_backup_rule_elements(
                        transfer_els[0], f"{DATA_EXTRACTION_RULES_REL.as_posix()} (<device-transfer>)"
                    )
                    violations.extend(t_viol)
        except (ET.ParseError, OSError) as exc:
            violations.append(
                Violation("backup_rules_symmetry", DATA_EXTRACTION_RULES_REL.as_posix(), f"invalid XML: {exc}")
            )

    # 3. Three-way XML rule parity check
    if backup_rules is not None and cloud_rules is not None:
        missing_in_cloud = sorted(backup_rules - cloud_rules)
        extra_in_cloud = sorted(cloud_rules - backup_rules)
        for tag, dom, p in missing_in_cloud:
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    DATA_EXTRACTION_RULES_REL.as_posix(),
                    f"<cloud-backup> is missing <{tag} domain=\"{dom}\" path=\"{p}\" /> present in backup_rules.xml",
                )
            )
        for tag, dom, p in extra_in_cloud:
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    BACKUP_RULES_REL.as_posix(),
                    f"backup_rules.xml is missing <{tag} domain=\"{dom}\" path=\"{p}\" /> present in <cloud-backup>",
                )
            )

    if backup_rules is not None and transfer_rules is not None:
        missing_in_transfer = sorted(backup_rules - transfer_rules)
        extra_in_transfer = sorted(transfer_rules - backup_rules)
        for tag, dom, p in missing_in_transfer:
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    DATA_EXTRACTION_RULES_REL.as_posix(),
                    f"<device-transfer> is missing <{tag} domain=\"{dom}\" path=\"{p}\" /> present in backup_rules.xml",
                )
            )
        for tag, dom, p in extra_in_transfer:
            violations.append(
                Violation(
                    "backup_rules_symmetry",
                    BACKUP_RULES_REL.as_posix(),
                    f"backup_rules.xml is missing <{tag} domain=\"{dom}\" path=\"{p}\" /> present in <device-transfer>",
                )
            )

    if backup_rules is None or cloud_rules is None or transfer_rules is None:
        return violations

    # 4. Scan Android Kotlin/Java sources for filesDir child paths
    src_root = repo_root / ANDROID_APP_SRC
    source_files: List[Path] = []
    if src_root.is_dir():
        for src_set in sorted(src_root.iterdir()):
            if not src_set.is_dir():
                continue
            if src_set.name.startswith("test") or "Test" in src_set.name:
                continue
            for code_dir_name in ("java", "kotlin"):
                code_dir = src_set / code_dir_name
                if not code_dir.is_dir():
                    continue
                for path in sorted(code_dir.rglob("*")):
                    if path.is_file() and path.suffix in (".kt", ".java"):
                        source_files.append(path)

    if not source_files:
        violations.append(
            Violation(
                "backup_filesdir_closure",
                ANDROID_APP_SRC.as_posix(),
                "no Android Kotlin/Java source files found to audit filesDir closure",
            )
        )
        return violations

    # Pass 1: strip comments and collect scope-accurate symbols & constructor calls
    symbols_by_file: Dict[Path, _FileSymbolInfo] = {}
    qualified_consts: Dict[str, Set[str]] = collections.defaultdict(set)
    tainted_qualified: Set[str] = set()
    ctor_calls_global: Dict[str, List[Tuple[_FileSymbolInfo, List[str]]]] = collections.defaultdict(list)

    for path in source_files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        stripped = _strip_kotlin_java_comments(raw)
        info = _collect_file_symbols(stripped, is_java=(path.suffix == ".java"))
        symbols_by_file[path] = info
        for k, vals in info.qualified_consts.items():
            qualified_consts[k].update(vals)
        tainted_qualified.update(info.tainted_qualified)
        for type_name, calls in info.ctor_calls.items():
            for args in calls:
                ctor_calls_global[type_name].append((info, args))

    def _record_resolved_paths(
        rel_file: str,
        line_no: int,
        kind: str,
        arg_expr: str,
        resolved: Optional[List[str]],
    ) -> None:
        if not resolved:
            violations.append(
                Violation(
                    "backup_filesdir_closure",
                    f"{rel_file}:{line_no}",
                    f"unresolved dynamic filesDir path `{arg_expr}` in `{kind}`; "
                    "use a string literal/constant or move private artifacts to noBackupFilesDir",
                )
            )
            return
        for raw_child in resolved:
            norm = _normalize_relative_path(raw_child)
            if norm is None:
                violations.append(
                    Violation(
                        "backup_filesdir_closure",
                        f"{rel_file}:{line_no}",
                        f"invalid filesDir relative path `{raw_child}` from `{arg_expr}`",
                    )
                )
                continue
            top_segment = norm.split("/", 1)[0]
            in_all_three = (
                _is_path_excluded(norm, backup_rules)
                and _is_path_excluded(norm, cloud_rules)
                and _is_path_excluded(norm, transfer_rules)
            )
            if in_all_three:
                continue
            if top_segment in pending_ratchet or norm in pending_ratchet:
                continue
            if top_segment in safe_allowlist or norm in safe_allowlist:
                continue
            violations.append(
                Violation(
                    "backup_filesdir_closure",
                    f"{rel_file}:{line_no}",
                    f"filesDir path `{norm}` (from `{arg_expr}`) is not excluded in "
                    "backup_rules.xml and data_extraction_rules.xml (<cloud-backup> & <device-transfer>); "
                    "exclude it in both XML files or store it under noBackupFilesDir",
                )
            )

    # Pass 2: extract every filesDir child path and verify backup closure
    direct_patterns = (
        ("filesDir.resolve(...)", FILES_DIR_RESOLVE_RE, ")", {"relative", "other"}),
        ("Paths.get(filesDir, ...)", FILES_DIR_PATHS_GET_RE, ",)", {"more"}),
        ("openFileOutput(...)", OPEN_FILE_OUTPUT_RE, ",)", {"name"}),
    )
    for path in source_files:
        info = symbols_by_file[path]
        stripped = info.stripped
        if "filesDir" not in stripped and "getFilesDir" not in stripped and "openFileOutput" not in stripped:
            continue
        rel_file = _rel(path, repo_root)

        # 2a. All File(...) constructions: positional, Kotlin named args, and single-arg template/concat
        for match in FILE_CALL_RE.finditer(info.masked):
            extracted_args = _extract_call_args(stripped, match.end())
            if extracted_args is None:
                continue
            call_args, _ = extracted_args
            line_no = stripped.count("\n", 0, match.start()) + 1
            if len(call_args) == 2:
                parent_expr: Optional[str] = None
                child_expr: Optional[str] = None
                a0, a1 = call_args[0].strip(), call_args[1].strip()
                m0 = NAMED_ARG_PREFIX_RE.match(a0)
                m1 = NAMED_ARG_PREFIX_RE.match(a1)
                if m0 or m1:
                    named = {}
                    pos_list = []
                    for raw_a, m_a in ((a0, m0), (a1, m1)):
                        if m_a and m_a.group(1) in {"parent", "child"}:
                            named[m_a.group(1)] = m_a.group(2).strip()
                        else:
                            pos_list.append(raw_a)
                    parent_expr = named.get("parent") or (pos_list[0] if pos_list else None)
                    child_expr = named.get("child") or (pos_list[-1] if pos_list else None)
                else:
                    parent_expr, child_expr = a0, a1

                if parent_expr and child_expr and _is_files_dir_expr(parent_expr):
                    resolved = _resolve_child_expr(
                        child_expr,
                        info,
                        match.start(),
                        qualified_consts,
                        tainted_qualified,
                        ctor_calls_global=ctor_calls_global,
                    )
                    _record_resolved_paths(rel_file, line_no, "File(filesDir, ...)", child_expr, resolved)
            elif len(call_args) == 1:
                single = _extract_single_arg_filesdir_child(
                    call_args[0],
                    info,
                    match.start(),
                    qualified_consts,
                    tainted_qualified,
                    ctor_calls_global,
                )
                if single is not None:
                    display_expr, resolved = single
                    _record_resolved_paths(rel_file, line_no, "File(filesDir/...)", display_expr, resolved)

        # 2b. filesDir.resolve(...), Paths.get(filesDir, ...), openFileOutput(...)
        for kind, regex, stop_chars, allowed_named in direct_patterns:
            for match in regex.finditer(info.masked):
                line_no = stripped.count("\n", 0, match.start()) + 1
                extracted = _extract_balanced_arg(stripped, match.end(), stop_chars=stop_chars)
                if extracted is None:
                    violations.append(
                        Violation(
                            "backup_filesdir_closure",
                            f"{rel_file}:{line_no}",
                            f"cannot parse child path argument in `{kind}`",
                        )
                    )
                    continue
                arg_expr, _end_idx = extracted
                m_named = NAMED_ARG_PREFIX_RE.match(arg_expr.strip())
                if m_named and m_named.group(1) in allowed_named:
                    arg_expr = m_named.group(2).strip()
                resolved = _resolve_child_expr(
                    arg_expr,
                    info,
                    match.start(),
                    qualified_consts,
                    tainted_qualified,
                    ctor_calls_global=ctor_calls_global,
                )
                _record_resolved_paths(rel_file, line_no, kind, arg_expr, resolved)

    return violations


# ---------------------------------------------------------------------------
# 3. PRoot & arm64-v8a 16 KB ELF PT_LOAD alignment guard
# ---------------------------------------------------------------------------


def _python_code_without_comments(path: Path) -> Tuple[Optional[str], Optional[str]]:
    """Return Python source text with # comments stripped (fail-closed on lex errors)."""
    try:
        with path.open("rb") as fh:
            pieces = [
                tok.string
                for tok in tokenize.tokenize(fh.readline)
                if tok.type not in (tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER)
            ]
        return " ".join(pieces), None
    except (tokenize.TokenError, IndentationError, SyntaxError, OSError) as exc:
        return None, f"cannot tokenize Python source (fail-closed): {exc}"


def check_proot_16kb_build_flags(repo_root: Path) -> List[Violation]:
    """Static source invariant ensuring PRoot native builds keep 16 KB alignment flags."""
    violations: List[Violation] = []
    prep_path = repo_root / LINUX_SHELL_PREPARE_REL
    gradle_path = repo_root / APP_BUILD_GRADLE_REL

    if not prep_path.is_file():
        violations.append(
            Violation(
                "proot_16kb_build_flags",
                LINUX_SHELL_PREPARE_REL.as_posix(),
                "linux-shell prepare.py not found",
            )
        )
    else:
        code, lex_err = _python_code_without_comments(prep_path)
        if lex_err is not None or code is None:
            violations.append(
                Violation(
                    "proot_16kb_build_flags",
                    LINUX_SHELL_PREPARE_REL.as_posix(),
                    lex_err or "cannot tokenize prepare.py",
                )
            )
        else:
            if "max-page-size=16384" not in code:
                violations.append(
                    Violation(
                        "proot_16kb_build_flags",
                        LINUX_SHELL_PREPARE_REL.as_posix(),
                        "missing `-Wl,-z,max-page-size=16384` linker flag for Android 15+ 16 KB page alignment",
                    )
                )
            for lib_name in PROOT_REQUIRED_LIBS:
                if lib_name not in code:
                    violations.append(
                        Violation(
                            "proot_16kb_build_flags",
                            LINUX_SHELL_PREPARE_REL.as_posix(),
                            f"expected PRoot binary `{lib_name}` not built by prepare.py",
                        )
                    )

    if not gradle_path.is_file():
        violations.append(
            Violation(
                "proot_16kb_build_flags",
                APP_BUILD_GRADLE_REL.as_posix(),
                "app/build.gradle.kts not found",
            )
        )
    else:
        g_text = _strip_kotlin_java_comments(gradle_path.read_text(encoding="utf-8", errors="replace"))
        if "libmobishell.so" not in g_text or "libmobilinux-*.so" not in g_text:
            violations.append(
                Violation(
                    "proot_16kb_build_flags",
                    APP_BUILD_GRADLE_REL.as_posix(),
                    "missing keepDebugSymbols protection for libmobishell.so / libmobilinux-*.so",
                )
            )
        if "PrepareLinuxShell" not in g_text or "prepare.py" not in g_text:
            violations.append(
                Violation(
                    "proot_16kb_build_flags",
                    APP_BUILD_GRADLE_REL.as_posix(),
                    "missing PrepareLinuxShell Gradle task wiring for PRoot native binaries",
                )
            )

    return violations


def parse_elf_pt_load(data: bytes) -> Tuple[Optional[ElfSummary], Optional[str]]:
    """Parse ELF header and PT_LOAD program headers from raw ELF bytes."""
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        return None, "not a valid ELF binary"

    ei_class = data[4]
    ei_data = data[5]
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        return None, f"invalid ELF endianness byte: {ei_data}"

    e_type, e_machine = struct.unpack_from(endian + "HH", data, 16)

    if ei_class == ELFCLASS32:
        e_phoff = struct.unpack_from(endian + "I", data, 28)[0]
        e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 42)
        min_phoff = 52
        min_phentsize = 32
    elif ei_class == ELFCLASS64:
        if len(data) < 64:
            return None, "truncated ELF64 header"
        e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
        e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 54)
        min_phoff = 64
        min_phentsize = 56
    else:
        return None, f"unsupported ELF class: {ei_class}"

    if e_phnum == 0 or e_phoff < min_phoff:
        return None, "ELF has no valid program header table"
    if e_phentsize < min_phentsize:
        return None, f"unexpected e_phentsize={e_phentsize} (< {min_phentsize})"

    ph_end = e_phoff + e_phnum * e_phentsize
    if ph_end > len(data):
        return None, f"program header table extends past EOF ({ph_end} > {len(data)})"

    pt_loads: List[PtLoadSegment] = []
    for idx in range(e_phnum):
        off = e_phoff + idx * e_phentsize
        p_type = struct.unpack_from(endian + "I", data, off)[0]
        if p_type != PT_LOAD:
            continue
        if ei_class == ELFCLASS64:
            p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from(
                endian + "QQQQQQ", data, off + 8
            )
        else:
            p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_flags, p_align = struct.unpack_from(
                endian + "IIIIIII", data, off + 4
            )
        pt_loads.append(PtLoadSegment(p_offset, p_vaddr, p_filesz, p_memsz, p_align))

    return (
        ElfSummary(
            ei_class=ei_class,
            ei_data=ei_data,
            e_type=e_type,
            e_machine=e_machine,
            pt_loads=tuple(pt_loads),
        ),
        None,
    )


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def validate_arm64_elf_16kb(
    name: str,
    data: bytes,
    *,
    min_align: int = DEFAULT_MIN_ALIGN,
) -> Tuple[List[Violation], str]:
    """Validate one lib/arm64-v8a/*.so entry.

    Returns (violations, kind) where kind is ``arm64``, ``dsp_skel``, or ``error``.
    """
    if not data:
        return [Violation("elf_16kb_alignment", name, "empty binary (0 bytes)")], "error"

    summary, err = parse_elf_pt_load(data)
    if err is not None or summary is None:
        return [Violation("elf_16kb_alignment", name, err or "ELF parse failed")], "error"

    if summary.e_type != ET_DYN:
        return [
            Violation(
                "elf_16kb_alignment",
                name,
                f"expected ET_DYN shared/PIE binary (e_type={ET_DYN}), got e_type={summary.e_type}",
            )
        ], "error"

    if name.startswith("libggml-htp-"):
        if (
            summary.ei_class != ELFCLASS32
            or summary.ei_data != ELFDATA2LSB
            or summary.e_machine != EM_QDSP6
        ):
            return [
                Violation(
                    "elf_16kb_alignment",
                    name,
                    f"expected little-endian ELF32 Hexagon skel (class={ELFCLASS32}, machine={EM_QDSP6}), "
                    f"got class={summary.ei_class}, data={summary.ei_data}, machine={summary.e_machine}",
                )
            ], "error"
        return [], "dsp_skel"

    if (
        summary.ei_class != ELFCLASS64
        or summary.ei_data != ELFDATA2LSB
        or summary.e_machine != EM_AARCH64
    ):
        return [
            Violation(
                "elf_16kb_alignment",
                name,
                f"expected little-endian ELF64 AArch64 (class={ELFCLASS64}, data={ELFDATA2LSB}, "
                f"machine={EM_AARCH64}), got class={summary.ei_class}, data={summary.ei_data}, "
                f"machine={summary.e_machine}",
            )
        ], "error"

    if not summary.pt_loads:
        return [Violation("elf_16kb_alignment", name, "ELF64 binary has zero PT_LOAD segments")], "error"

    violations: List[Violation] = []
    for idx, seg in enumerate(summary.pt_loads):
        if seg.p_align < min_align or not _is_power_of_two(seg.p_align):
            violations.append(
                Violation(
                    "elf_16kb_alignment",
                    name,
                    f"PT_LOAD[{idx}] p_align={hex(seg.p_align)} is below {min_align} ({hex(min_align)}) "
                    "or not a power of 2",
                )
            )
        elif (seg.p_offset % seg.p_align) != (seg.p_vaddr % seg.p_align):
            violations.append(
                Violation(
                    "elf_16kb_alignment",
                    name,
                    f"PT_LOAD[{idx}] violates ELF congruence: "
                    f"p_offset={hex(seg.p_offset)} % {hex(seg.p_align)} != "
                    f"p_vaddr={hex(seg.p_vaddr)} % {hex(seg.p_align)}",
                )
            )

    return violations, ("error" if violations else "arm64")


def check_apk_16kb_alignment(
    apk_path: Path,
    *,
    require_proot: bool = True,
    min_align: int = DEFAULT_MIN_ALIGN,
) -> Tuple[List[Violation], Dict[str, int]]:
    """Scan all lib/arm64-v8a/*.so entries in *apk_path* for 16 KB ELF alignment."""
    stats = {
        "arm64_so_count": 0,
        "proot_so_count": 0,
        "dsp_skel_count": 0,
        "total_so_count": 0,
    }
    if not _is_power_of_two(min_align):
        return [
            Violation("elf_16kb_alignment", str(apk_path), f"invalid --min-align={min_align} (must be power of 2)")
        ], stats
    if not apk_path.is_file():
        return [Violation("elf_16kb_alignment", str(apk_path), "APK file not found")], stats

    try:
        zf = zipfile.ZipFile(apk_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        return [Violation("elf_16kb_alignment", str(apk_path), f"invalid APK/ZIP archive: {exc}")], stats

    violations: List[Violation] = []
    found: collections.Counter[str] = collections.Counter()
    proot_set = set(PROOT_REQUIRED_LIBS)

    with zf:
        for item in zf.infolist():
            if not item.filename.startswith(ABI_PREFIX) or not item.filename.endswith(".so"):
                continue
            name = item.filename[len(ABI_PREFIX) :]
            if "/" in name:
                continue
            found[name] += 1
            stats["total_so_count"] += 1

            if item.file_size == 0:
                violations.append(Violation("elf_16kb_alignment", name, "empty shared library (0 bytes)"))
                continue
            try:
                raw = zf.read(item)
            except (zipfile.BadZipFile, zlib.error, OSError) as exc:
                violations.append(
                    Violation("elf_16kb_alignment", name, f"failed to read/decompress entry from APK: {exc}")
                )
                continue

            entry_violations, kind = validate_arm64_elf_16kb(name, raw, min_align=min_align)
            violations.extend(entry_violations)
            if kind == "arm64":
                stats["arm64_so_count"] += 1
                if name in proot_set:
                    stats["proot_so_count"] += 1
            elif kind == "dsp_skel":
                stats["dsp_skel_count"] += 1

    if stats["total_so_count"] == 0:
        violations.append(
            Violation("elf_16kb_alignment", str(apk_path), f"APK contains zero {ABI_PREFIX}*.so binaries")
        )

    for name, count in sorted(found.items()):
        if count > 1:
            violations.append(
                Violation("elf_16kb_alignment", f"{ABI_PREFIX}{name}", f"duplicate ZIP entry ({count}x)")
            )

    if require_proot:
        for req in PROOT_REQUIRED_LIBS:
            if found[req] == 0:
                violations.append(
                    Violation(
                        "elf_16kb_alignment",
                        f"{ABI_PREFIX}{req}",
                        "missing required PRoot/Linux-shell arm64 binary",
                    )
                )

    return violations, stats


def check_elf_dir_16kb_alignment(
    elf_dir: Path,
    *,
    require_proot: bool = False,
    min_align: int = DEFAULT_MIN_ALIGN,
) -> Tuple[List[Violation], Dict[str, int]]:
    """Scan all *.so binaries inside *elf_dir* for 16 KB ELF alignment."""
    stats = {
        "arm64_so_count": 0,
        "proot_so_count": 0,
        "dsp_skel_count": 0,
        "total_so_count": 0,
    }
    if not _is_power_of_two(min_align):
        return [
            Violation("elf_16kb_alignment", str(elf_dir), f"invalid --min-align={min_align} (must be power of 2)")
        ], stats
    if not elf_dir.is_dir():
        return [Violation("elf_16kb_alignment", str(elf_dir), "ELF directory not found")], stats

    so_files = sorted(p for p in elf_dir.glob("*.so") if p.is_file())
    if not so_files:
        return [Violation("elf_16kb_alignment", str(elf_dir), "directory contains zero *.so files")], stats

    violations: List[Violation] = []
    proot_set = set(PROOT_REQUIRED_LIBS)
    found: Set[str] = set()
    for path in so_files:
        name = path.name
        found.add(name)
        stats["total_so_count"] += 1
        try:
            raw = path.read_bytes()
        except OSError as exc:
            violations.append(Violation("elf_16kb_alignment", name, f"cannot read binary: {exc}"))
            continue
        entry_violations, kind = validate_arm64_elf_16kb(name, raw, min_align=min_align)
        violations.extend(entry_violations)
        if kind == "arm64":
            stats["arm64_so_count"] += 1
            if name in proot_set:
                stats["proot_so_count"] += 1
        elif kind == "dsp_skel":
            stats["dsp_skel_count"] += 1

    if require_proot:
        for req in PROOT_REQUIRED_LIBS:
            if req not in found:
                violations.append(
                    Violation(
                        "elf_16kb_alignment",
                        str(elf_dir / req),
                        "missing required PRoot/Linux-shell arm64 binary",
                    )
                )

    return violations, stats


# ---------------------------------------------------------------------------
# 4. Kotlin android.system.Os.setenv/unsetenv & hostless CoroutineScope ratchets
# ---------------------------------------------------------------------------


def _production_android_source_files(
    repo_root: Path,
    *,
    suffixes: Sequence[str] = (".kt", ".java"),
) -> List[Path]:
    src_root = repo_root / ANDROID_APP_SRC
    if not src_root.is_dir():
        return []
    files: List[Path] = []
    for src_set in sorted(src_root.iterdir()):
        if not src_set.is_dir():
            continue
        if src_set.name.startswith("test") or "Test" in src_set.name:
            continue
        for code_dir_name in ("java", "kotlin"):
            code_dir = src_set / code_dir_name
            if not code_dir.is_dir():
                continue
            for path in sorted(code_dir.rglob("*")):
                if path.is_file() and path.suffix in suffixes:
                    files.append(path)
    return files


def _iter_import_and_package_clauses(masked_text: str) -> Iterable[str]:
    """Yield trimmed package/import statements, supporting semicolon-separated lines."""
    for line in masked_text.splitlines():
        for segment in line.split(";"):
            s = segment.strip()
            if re.match(r"^(?:import|package)\b", s):
                yield s


def _strip_import_and_package_lines(masked_text: str) -> str:
    """Replace import/package statements with spaces while preserving line numbers and offsets."""
    out: List[str] = []
    for line in masked_text.splitlines(keepends=True):
        nl = "\n" if line.endswith("\n") else ""
        content = line[: len(line) - len(nl)]
        parts = content.split(";")
        rebuilt: List[str] = []
        for idx, part in enumerate(parts):
            has_semi = idx < len(parts) - 1
            if re.match(r"^\s*(?:import|package)\b", part):
                rebuilt.append(" " * (len(part) + (1 if has_semi else 0)))
            else:
                rebuilt.append(part + (";" if has_semi else ""))
        out.append("".join(rebuilt) + nl)
    return "".join(out)


def _find_os_env_mutation_lines(stripped_text: str, masked_text: str) -> List[int]:
    """Return 1-based line numbers of android.system.Os.setenv / Os.unsetenv usages."""
    os_aliases: Set[str] = set()
    direct_fn_names: Set[str] = set()

    for s in _iter_import_and_package_clauses(masked_text):
        if re.match(r"^package\s+android\s*\.\s*system\s*$", s):
            os_aliases.add("Os")
            continue
        if not re.match(r"^import\b", s):
            continue
        m_os_alias = re.match(
            r"^import\s+android\s*\.\s*system\s*\.\s*Os\s+as\s+([A-Za-z_][A-Za-z0-9_]*)$",
            s,
        )
        if m_os_alias:
            os_aliases.add(m_os_alias.group(1))
            continue
        if re.match(r"^import\s+android\s*\.\s*system\s*\.\s*(?:Os|\*)$", s):
            os_aliases.add("Os")
            continue
        m_fn_alias = re.match(
            r"^import\s+(?:static\s+)?android\s*\.\s*system\s*\.\s*Os\s*\.\s*"
            r"(setenv|unsetenv)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?$",
            s,
        )
        if m_fn_alias:
            direct_fn_names.add(m_fn_alias.group(2) or m_fn_alias.group(1))
            continue
        if re.match(r"^import\s+(?:static\s+)?android\s*\.\s*system\s*\.\s*Os\s*\.\s*\*$", s):
            direct_fn_names.update({"setenv", "unsetenv"})

    body = _strip_import_and_package_lines(masked_text)
    seen_end_offsets: Set[int] = set()
    hit_lines: List[int] = []

    def _record(end_offset: int, start_offset: int) -> None:
        if end_offset in seen_end_offsets:
            return
        seen_end_offsets.add(end_offset)
        hit_lines.append(stripped_text.count("\n", 0, start_offset) + 1)

    for m in re.finditer(
        r"(?<![A-Za-z0-9_.])android\s*\.\s*system\s*\.\s*Os\s*(?:\.|::)\s*(?:setenv|unsetenv)\b",
        body,
    ):
        _record(m.end(), m.start())

    for alias in sorted(os_aliases):
        for m in re.finditer(
            rf"(?<![A-Za-z0-9_.]){re.escape(alias)}\s*(?:\.|::)\s*(?:setenv|unsetenv)\b",
            body,
        ):
            _record(m.end(), m.start())

    for fn_name in sorted(direct_fn_names):
        escaped = re.escape(fn_name)
        for m in re.finditer(
            rf"(?<![A-Za-z0-9_.]){escaped}\s*\(|::\s*{escaped}\b",
            body,
        ):
            if not m.group(0).startswith("::"):
                prefix = body[max(0, m.start() - 24) : m.start()].rstrip()
                if re.search(r"\bfun$", prefix):
                    continue
            _record(m.end(), m.start())

    return sorted(hit_lines)


def check_kotlin_os_env_mutation_ratchet(
    repo_root: Path,
    *,
    baseline_counts: Mapping[str, int] = KOTLIN_OS_ENV_MUTATION_RATCHET,
) -> List[Violation]:
    """Block any new android.system.Os.setenv / Os.unsetenv calls in production Android sources."""
    source_files = _production_android_source_files(repo_root, suffixes=(".kt", ".java"))
    if not source_files:
        return [
            Violation(
                "kotlin_os_env_mutation",
                ANDROID_APP_SRC.as_posix(),
                "no Android Kotlin/Java source files found to audit Os.setenv/Os.unsetenv usage",
            )
        ]

    violations: List[Violation] = []
    for path in source_files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        if "setenv" not in raw and "unsetenv" not in raw and "android.system" not in raw:
            continue
        stripped = _strip_kotlin_java_comments(raw)
        masked = _mask_strings_preserve_layout(stripped)
        hit_lines = _find_os_env_mutation_lines(stripped, masked)
        rel_file = _rel(path, repo_root)
        allowed = baseline_counts.get(rel_file, 0)
        if len(hit_lines) > allowed:
            first_excess = hit_lines[allowed]
            lines_preview = ", ".join(str(ln) for ln in hit_lines)
            violations.append(
                Violation(
                    "kotlin_os_env_mutation",
                    f"{rel_file}:{first_excess}",
                    f"found {len(hit_lines)} android.system.Os.setenv/unsetenv call(s) "
                    f"(ratchet baseline={allowed}, lines=[{lines_preview}]); "
                    "pass configuration via explicit JNI parameters instead of mutating process env",
                )
            )
    return violations


def _find_hostless_coroutine_scope_lines(stripped_text: str, masked_text: str) -> List[int]:
    """Return 1-based line numbers of hostless/unmanaged CoroutineScope or GlobalScope usages."""
    scope_aliases: Set[str] = set()
    global_aliases: Set[str] = set()
    dispatcher_aliases: Set[str] = set()
    direct_dispatchers: Set[str] = set()

    for s in _iter_import_and_package_clauses(masked_text):
        if re.match(r"^package\s+kotlinx\s*\.\s*coroutines\s*$", s):
            scope_aliases.add("CoroutineScope")
            global_aliases.add("GlobalScope")
            dispatcher_aliases.add("Dispatchers")
            continue
        if not re.match(r"^import\b", s):
            continue
        if re.match(r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*\*$", s):
            scope_aliases.add("CoroutineScope")
            global_aliases.add("GlobalScope")
            dispatcher_aliases.add("Dispatchers")
            continue
        if re.match(r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*CoroutineScope$", s):
            scope_aliases.add("CoroutineScope")
            continue
        m_cs = re.match(
            r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*CoroutineScope\s+as\s+([A-Za-z_][A-Za-z0-9_]*)$",
            s,
        )
        if m_cs:
            scope_aliases.add(m_cs.group(1))
            continue
        if re.match(r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*GlobalScope$", s):
            global_aliases.add("GlobalScope")
            continue
        m_gs = re.match(
            r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*GlobalScope\s+as\s+([A-Za-z_][A-Za-z0-9_]*)$",
            s,
        )
        if m_gs:
            global_aliases.add(m_gs.group(1))
            continue
        if re.match(r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*Dispatchers$", s):
            dispatcher_aliases.add("Dispatchers")
            continue
        m_dp = re.match(
            r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*Dispatchers\s+as\s+([A-Za-z_][A-Za-z0-9_]*)$",
            s,
        )
        if m_dp:
            dispatcher_aliases.add(m_dp.group(1))
            continue
        m_dp_member = re.match(
            r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*Dispatchers\s*\.\s*"
            r"(IO|Default|Main|Unconfined)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?$",
            s,
        )
        if m_dp_member:
            direct_dispatchers.add(m_dp_member.group(2) or m_dp_member.group(1))
            continue
        if re.match(r"^import\s+kotlinx\s*\.\s*coroutines\s*\.\s*Dispatchers\s*\.\s*\*$", s):
            direct_dispatchers.update({"IO", "Default", "Main", "Unconfined"})

    body = _strip_import_and_package_lines(masked_text)
    seen_end_offsets: Set[int] = set()
    hit_lines: List[int] = []

    def _record(end_offset: int, start_offset: int) -> None:
        if end_offset in seen_end_offsets:
            return
        seen_end_offsets.add(end_offset)
        hit_lines.append(stripped_text.count("\n", 0, start_offset) + 1)

    # 1. GlobalScope references (always hostless: GlobalScope.launch, launchIn(GlobalScope), etc.)
    global_patterns = [r"(?<![A-Za-z0-9_.])kotlinx\s*\.\s*coroutines\s*\.\s*GlobalScope\b"]
    if global_aliases:
        gs_names = "|".join(re.escape(a) for a in sorted(global_aliases))
        global_patterns.append(rf"(?<![A-Za-z0-9_.])(?:{gs_names})\b")
    for pat in global_patterns:
        for m in re.finditer(pat, body):
            prefix = body[max(0, m.start() - 24) : m.start()].rstrip()
            if re.search(r"\b(?:fun|class|object|interface|typealias)$", prefix):
                continue
            _record(m.end(), m.start())

    # 2. CoroutineScope(...) calls: fire-and-forget .launch/.async OR dispatcher-only without Job/Supervisor
    disp_parts = [
        r"(?<![A-Za-z0-9_.])kotlinx\s*\.\s*coroutines\s*\.\s*Dispatchers\s*\.\s*(?:IO|Default|Main|Unconfined)\b"
    ]
    if dispatcher_aliases:
        disp_names = "|".join(re.escape(a) for a in sorted(dispatcher_aliases))
        disp_parts.append(rf"(?<![A-Za-z0-9_.])(?:{disp_names})\s*\.\s*(?:IO|Default|Main|Unconfined)\b")
    if direct_dispatchers:
        direct_names = "|".join(re.escape(a) for a in sorted(direct_dispatchers))
        disp_parts.append(rf"(?<![A-Za-z0-9_.])(?:{direct_names})\b")
    dispatcher_re = re.compile("|".join(disp_parts))
    job_owner_re = re.compile(
        r"\b(?:SupervisorJob|Job|CompletableJob|job|supervisor|[A-Za-z_][A-Za-z0-9_]*(?:Job|Supervisor))\b"
    )

    cs_patterns = [r"(?<![A-Za-z0-9_.])kotlinx\s*\.\s*coroutines\s*\.\s*CoroutineScope\s*\("]
    if scope_aliases:
        cs_names = "|".join(re.escape(a) for a in sorted(scope_aliases))
        cs_patterns.append(rf"(?<![A-Za-z0-9_.])(?:{cs_names})\s*\(")
    for pat in cs_patterns:
        for m in re.finditer(pat, body):
            prefix = body[max(0, m.start() - 24) : m.start()].rstrip()
            if re.search(r"\b(?:fun|class|interface)$", prefix):
                continue
            extracted = _extract_call_args(body, m.end())
            if extracted is None:
                continue
            args, close_paren = extracted
            ctx_arg = " ".join(args)
            # Ignore lambda bodies (e.g. CoroutineExceptionHandler { _, _ -> cancelJob() })
            # when checking whether an explicit Job/SupervisorJob owner is composed in context.
            top_level_chars: List[str] = []
            brace_depth = 0
            for ch in ctx_arg:
                if ch == "{":
                    brace_depth += 1
                    top_level_chars.append(" ")
                elif ch == "}":
                    brace_depth = max(0, brace_depth - 1)
                    top_level_chars.append(" ")
                else:
                    top_level_chars.append(ch if brace_depth == 0 else " ")
            ctx_top = "".join(top_level_chars)
            after = body[close_paren + 1 :]
            chained_fire_and_forget = bool(re.match(r"^\s*(?:\?\.|\.)\s*(?:launch|async|produce|actor)\b", after))
            bare_dispatcher_without_job = bool(dispatcher_re.search(ctx_top)) and not bool(job_owner_re.search(ctx_top))
            if chained_fire_and_forget or bare_dispatcher_without_job:
                _record(close_paren + 1, m.start())

    return sorted(hit_lines)


def check_kotlin_hostless_coroutine_scope_ratchet(
    repo_root: Path,
    *,
    baseline_counts: Mapping[str, int] = KOTLIN_HOSTLESS_IO_SCOPE_RATCHET,
) -> List[Violation]:
    """Block any new hostless/unmanaged CoroutineScope(Dispatchers.IO) or fire-and-forget launches."""
    source_files = _production_android_source_files(repo_root, suffixes=(".kt",))
    if not source_files:
        return [
            Violation(
                "kotlin_hostless_coroutine_scope",
                ANDROID_APP_SRC.as_posix(),
                "no Android Kotlin source files found to audit CoroutineScope ownership",
            )
        ]

    violations: List[Violation] = []
    for path in source_files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        if "CoroutineScope" not in raw and "GlobalScope" not in raw:
            continue
        stripped = _strip_kotlin_java_comments(raw)
        masked = _mask_strings_preserve_layout(stripped)
        hit_lines = _find_hostless_coroutine_scope_lines(stripped, masked)
        rel_file = _rel(path, repo_root)
        allowed = baseline_counts.get(rel_file, 0)
        if len(hit_lines) > allowed:
            first_excess = hit_lines[allowed]
            lines_preview = ", ".join(str(ln) for ln in hit_lines)
            violations.append(
                Violation(
                    "kotlin_hostless_coroutine_scope",
                    f"{rel_file}:{first_excess}",
                    f"found {len(hit_lines)} hostless CoroutineScope/GlobalScope site(s) "
                    f"(ratchet baseline={allowed}, lines=[{lines_preview}]); "
                    "bind background work to a lifecycle-owned supervised CoroutineScope cancelled on teardown",
                )
            )
    return violations


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_repo_checks(repo_root: Path) -> List[Violation]:
    violations: List[Violation] = []
    violations.extend(check_all_strings_xml_parity(repo_root))
    violations.extend(check_backup_rules_closure(repo_root))
    violations.extend(check_proot_16kb_build_flags(repo_root))
    violations.extend(check_kotlin_os_env_mutation_ratchet(repo_root))
    violations.extend(check_kotlin_hostless_coroutine_scope_ratchet(repo_root))
    return violations


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root directory",
    )
    parser.add_argument(
        "--apk",
        type=Path,
        help="verify 16 KB ELF alignment and PRoot binary packaging inside an APK",
    )
    parser.add_argument(
        "--elf-dir",
        type=Path,
        help="verify 16 KB ELF alignment for all *.so binaries in a directory",
    )
    parser.add_argument(
        "--with-repo-checks",
        action="store_true",
        help="also run repository-wide strings/backup/build-flag invariants when --apk or --elf-dir is passed",
    )
    parser.add_argument(
        "--allow-missing-proot",
        action="store_true",
        help="do not require libmobishell/libmobilinux-* in --apk mode",
    )
    parser.add_argument(
        "--require-proot",
        action="store_true",
        help="require all PRoot binaries in --elf-dir mode",
    )
    parser.add_argument(
        "--min-align",
        type=int,
        default=DEFAULT_MIN_ALIGN,
        help=f"minimum PT_LOAD p_align in bytes (power of 2, default: {DEFAULT_MIN_ALIGN})",
    )
    args = parser.parse_args(argv)

    if not _is_power_of_two(args.min_align):
        print(
            f"ERROR: --min-align must be a positive power of 2, got {args.min_align}",
            file=sys.stderr,
        )
        return 2

    repo_root = args.repo_root.resolve()
    violations: List[Violation] = []
    summaries: List[str] = []

    run_repo = args.with_repo_checks or (args.apk is None and args.elf_dir is None)
    if run_repo:
        violations.extend(run_repo_checks(repo_root))
        summaries.append("repo-hygiene=checked")

    if args.apk is not None:
        apk_v, stats = check_apk_16kb_alignment(
            args.apk,
            require_proot=not args.allow_missing_proot,
            min_align=args.min_align,
        )
        violations.extend(apk_v)
        summaries.append(
            f"apk={args.apk.name}(arm64_so={stats['arm64_so_count']},"
            f"proot_so={stats['proot_so_count']},dsp_skels={stats['dsp_skel_count']},"
            f"min_align={hex(args.min_align)})"
        )

    if args.elf_dir is not None:
        dir_v, stats = check_elf_dir_16kb_alignment(
            args.elf_dir,
            require_proot=args.require_proot,
            min_align=args.min_align,
        )
        violations.extend(dir_v)
        summaries.append(
            f"elf-dir={args.elf_dir.name}(arm64_so={stats['arm64_so_count']},"
            f"proot_so={stats['proot_so_count']},min_align={hex(args.min_align)})"
        )

    if violations:
        print(f"ANDROID HYGIENE GUARDS FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  [{v.rule}] {v.location}: {v.message}", file=sys.stderr)
        return 1

    print(f"ANDROID HYGIENE GUARDS PASS: {', '.join(summaries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
