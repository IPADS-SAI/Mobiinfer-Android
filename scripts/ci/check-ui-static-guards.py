#!/usr/bin/env python3
"""Static quality guards for the XML resources of the Android application.

``--all`` audits the current resource tree.  ``--base`` is a ratchet mode.  It
only evaluates resource files touched by ``git diff <base>...HEAD`` while the
checks that need a merged resource view, such as locale parity, still inspect
the affected source set as a whole.  This keeps existing UI debt visible to an
explicit baseline audit without blocking unrelated changes.

The checker is deliberately dependency-free.  It covers four resource-level
contracts:

* WCAG AA contrast for the explicit pairs in ``ui_contrast_pairs.json``
* 48dp touch-target protection for changed clickable XML controls
* hard-coded black/white literals and missing image descriptions in changed
  layouts and drawables
* exact string-resource key parity after merging every ``strings*.xml`` file
  in each Android resource source set
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


ANDROID_APP_RES = Path("Android-App/MobiInfer-Android/app/src")
MAIN_RES = ANDROID_APP_RES / "main" / "res"
CONTRAST_PAIRS_FILE = Path("scripts/ci/ui_contrast_pairs.json")
ANDROID_NS = "{http://schemas.android.com/apk/res/android}"
CONTRAST_THRESHOLD = 4.5

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
PURE_LITERAL_RE = re.compile(r"(?i)#(?:[0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})\b")
DP_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)dp$")
ATTRIBUTE_RE = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_.:-]*)\s*=\s*\"(?P<value>[^\"]*)\""
)

CLICKABLE_CLASS_NAMES = frozenset(
    {
        "Button",
        "CheckBox",
        "CompoundButton",
        "FloatingActionButton",
        "ImageButton",
        "MaterialButton",
        "RadioButton",
        "Switch",
        "SwitchCompat",
        "ToggleButton",
    }
)


@dataclasses.dataclass(frozen=True)
class Violation:
    rule: str
    location: str
    message: str


@dataclasses.dataclass(frozen=True)
class DiffLine:
    path: str
    line_no: int
    text: str
    # For deletions, line_no is the line just before the gap in the new file.
    deleted: bool = False


@dataclasses.dataclass(frozen=True)
class XmlStartTag:
    name: str
    attrs: Dict[str, str]
    start_line: int
    end_line: int


@dataclasses.dataclass(frozen=True)
class Rgba:
    red: float
    green: float
    blue: float
    alpha: float = 1.0


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _resource_dirs(repo_root: Path) -> List[Path]:
    src_root = repo_root / ANDROID_APP_RES
    if not src_root.is_dir():
        return []
    return sorted(path for path in src_root.glob("*/res") if path.is_dir())


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _parse_xml_start_tags(text: str) -> List[XmlStartTag]:
    """Read start tags without requiring a complete XML document.

    A diff can contain an intentionally incomplete fixture, and the resource
    checks only need start-tag attributes.  The small scanner also avoids
    making a changed layout fail because a separate pre-existing tag is
    malformed.
    """

    tags: List[XmlStartTag] = []
    index = 0
    length = len(text)
    while index < length:
        start = text.find("<", index)
        if start < 0:
            break
        if text.startswith("<!--", start):
            end_comment = text.find("-->", start + 4)
            index = length if end_comment < 0 else end_comment + 3
            continue
        if start + 1 >= length or text[start + 1] in "!?/":
            index = start + 1
            continue

        quote: Optional[str] = None
        end = start + 1
        while end < length:
            char = text[end]
            if quote:
                if char == quote:
                    quote = None
            elif char in "\"'":
                quote = char
            elif char == ">":
                break
            end += 1
        if end >= length:
            break

        body = text[start + 1 : end].strip()
        if not body:
            index = end + 1
            continue
        name_match = re.match(r"([A-Za-z_][A-Za-z0-9_.:-]*)", body)
        if not name_match:
            index = end + 1
            continue
        name = name_match.group(1)
        attr_text = body[name_match.end() :].rstrip().rstrip("/").strip()
        attrs = {match.group("name"): match.group("value") for match in ATTRIBUTE_RE.finditer(attr_text)}
        tags.append(
            XmlStartTag(
                name=name,
                attrs=attrs,
                start_line=_line_number(text, start),
                end_line=_line_number(text, end),
            )
        )
        index = end + 1
    return tags


def parse_added_diff_lines(diff_text: str) -> List[DiffLine]:
    """Return added lines and deletion boundaries in new-file coordinates."""

    result: List[DiffLine] = []
    old_path: Optional[str] = None
    current_path: Optional[str] = None
    new_line = 0
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            old_path = current_path = None
            continue
        if line.startswith("--- "):
            old_path = line[6:].split("\t", 1)[0] if line.startswith("--- a/") else None
            current_path = None
            continue
        if line.startswith("+++ "):
            current_path = line[6:].split("\t", 1)[0] if line.startswith("+++ b/") else old_path
            continue
        hunk = HUNK_RE.match(line)
        if hunk:
            # A zero-length hunk names the line preceding the deletion.
            new_line = int(hunk.group(1)) + int(hunk.group(2) == "0")
            continue
        if current_path is None or not line:
            continue
        prefix = line[0]
        if prefix == "+":
            result.append(DiffLine(current_path, new_line, line[1:]))
            new_line += 1
        elif prefix == "-":
            result.append(DiffLine(current_path, new_line - 1, line[1:], deleted=True))
        elif prefix == " ":
            new_line += 1
    return result


def changed_paths(diff_lines: Iterable[DiffLine]) -> Set[str]:
    return {line.path for line in diff_lines}


def _tag_is_touched(tag: XmlStartTag, added: Set[int], deleted_after: Optional[Set[int]]) -> bool:
    # A gap only touches a start tag if it falls strictly between its lines.
    return any(tag.start_line <= line <= tag.end_line for line in added) or any(
        tag.start_line <= line < tag.end_line for line in deleted_after or ()
    )


def _android_attr(attrs: Dict[str, str], name: str) -> Optional[str]:
    return attrs.get(f"android:{name}") or attrs.get(name)


def _is_true(value: Optional[str]) -> bool:
    return value is not None and value.strip().lower() == "true"


def _local_tag_name(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _is_clickable(name: str, attrs: Dict[str, str]) -> bool:
    local_name = _local_tag_name(name)
    return (
        local_name in CLICKABLE_CLASS_NAMES
        or _is_true(_android_attr(attrs, "clickable"))
        or bool(_android_attr(attrs, "onClick"))
    )


def _dp_value(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    match = DP_RE.fullmatch(value.strip())
    return float(match.group(1)) if match else None


def check_touch_targets_in_text(
    repo_root: Path,
    rel_path: str,
    text: str,
    touched_lines: Set[int],
    deleted_after: Optional[Set[int]] = None,
) -> List[Violation]:
    violations: List[Violation] = []
    for tag in _parse_xml_start_tags(text):
        if not _tag_is_touched(tag, touched_lines, deleted_after):
            continue
        if not _is_clickable(tag.name, tag.attrs):
            continue

        width = _dp_value(_android_attr(tag.attrs, "layout_width"))
        height = _dp_value(_android_attr(tag.attrs, "layout_height"))
        min_width = _dp_value(_android_attr(tag.attrs, "minWidth"))
        min_height = _dp_value(_android_attr(tag.attrs, "minHeight"))
        weight = _android_attr(tag.attrs, "layout_weight") or ""
        weighted = bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", weight) and float(weight) > 0)
        # A weighted 0dp dimension is assigned by the parent at layout time.
        if weighted and width == 0:
            width = None
        if weighted and height == 0:
            height = None
        missing_protection: List[str] = []
        if width is not None and width < 48 and (min_width is None or min_width < 48):
            missing_protection.append(f"width={width:g}dp")
        if height is not None and height < 48 and (min_height is None or min_height < 48):
            missing_protection.append(f"height={height:g}dp")
        if missing_protection:
            violations.append(
                Violation(
                    "touch_target_min_48dp",
                    f"{rel_path}:{tag.start_line}",
                    f"clickable <{tag.name}> has {', '.join(missing_protection)} without matching 48dp minWidth/minHeight protection",
                )
            )
    return violations


def _pure_black_or_white_literal(value: str) -> Optional[str]:
    digits = value[1:]
    if len(digits) in (3, 4):
        alpha = int(digits[0] * 2, 16) if len(digits) == 4 else 255
        rgb = digits[1:] if len(digits) == 4 else digits
        rgb = "".join(char * 2 for char in rgb)
    else:
        alpha = int(digits[:2], 16) if len(digits) == 8 else 255
        rgb = digits[2:] if len(digits) == 8 else digits
    if alpha == 0:
        return None
    if rgb.lower() == "000000":
        return "black"
    if rgb.lower() == "ffffff":
        return "white"
    return None


def _non_comment_text(line: str) -> str:
    if "<!--" in line:
        return line.split("<!--", 1)[0]
    return line


def check_literals_and_descriptions(
    repo_root: Path,
    rel_path: str,
    text: str,
    touched_lines: Set[int],
    deleted_after: Optional[Set[int]] = None,
) -> List[Violation]:
    violations: List[Violation] = []
    path_kind = "layout" if _ui_resource_path(rel_path, "layout") else "drawable"
    for line_no, line in enumerate(text.splitlines(), 1):
        if line_no not in touched_lines:
            continue
        code = _non_comment_text(line)
        for match in PURE_LITERAL_RE.finditer(code):
            kind = _pure_black_or_white_literal(match.group(0))
            if kind:
                violations.append(
                    Violation(
                        "hardcoded_black_white_literal",
                        f"{rel_path}:{line_no}",
                        f"new pure {kind} literal {match.group(0)} in {path_kind} resource, use a color resource or theme role",
                    )
                )

    for tag in _parse_xml_start_tags(text):
        if not _tag_is_touched(tag, touched_lines, deleted_after):
            continue
        local_name = _local_tag_name(tag.name)
        image_needs_description = local_name == "ImageButton" or (
            local_name == "ImageView"
            and (_is_true(_android_attr(tag.attrs, "clickable")) or bool(_android_attr(tag.attrs, "onClick")))
        )
        if not image_needs_description:
            continue
        description = _android_attr(tag.attrs, "contentDescription")
        if description is None or not description.strip() or description.strip() == "@null":
            violations.append(
                Violation(
                    "image_content_description",
                    f"{rel_path}:{tag.start_line}",
                    f"clickable <{tag.name}> must define a non-empty android:contentDescription",
                )
            )
    return violations


def _parse_hex_color(value: str) -> Optional[Rgba]:
    value = value.strip()
    if not value.startswith("#") or len(value) not in (4, 5, 7, 9):
        return None
    digits = value[1:]
    if len(digits) == 3:
        red, green, blue = (int(char * 2, 16) for char in digits)
        alpha = 255
    elif len(digits) == 4:
        alpha, red, green, blue = (int(char * 2, 16) for char in digits)
    elif len(digits) == 6:
        red, green, blue = (int(digits[index : index + 2], 16) for index in (0, 2, 4))
        alpha = 255
    else:
        alpha, red, green, blue = (int(digits[index : index + 2], 16) for index in (0, 2, 4, 6))
    return Rgba(red / 255.0, green / 255.0, blue / 255.0, alpha / 255.0)


def _parse_color_file(path: Path) -> Tuple[Dict[str, str], List[Violation]]:
    relative = path.as_posix()
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        return {}, [Violation("contrast_colors_xml", relative, f"cannot parse colors XML: {exc}")]

    values: Dict[str, str] = {}
    violations: List[Violation] = []
    for element in root:
        kind = element.tag.rsplit("}", 1)[-1]
        if kind not in {"color", "item"}:
            continue
        name = element.attrib.get("name", "").strip()
        if not name or (kind == "item" and element.attrib.get("type") != "color"):
            continue
        if name in values:
            violations.append(Violation("contrast_colors_xml", relative, f"duplicate color key `{name}`"))
            continue
        values[name] = "".join(element.itertext()).strip()
    return values, violations


def _resolve_color(name: str, values: Dict[str, str], stack: Optional[Set[str]] = None) -> Optional[Rgba]:
    stack = set() if stack is None else stack
    if name in stack:
        return None
    raw = values.get(name, name).strip()
    if raw.startswith("@color/"):
        target = raw[len("@color/") :]
        if target not in values:
            return None
        return _resolve_color(target, values, stack | {name})
    return _parse_hex_color(raw)


def _srgb_to_linear(value: float) -> float:
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _composite(foreground: Rgba, background: Rgba) -> Rgba:
    alpha = foreground.alpha + background.alpha * (1 - foreground.alpha)
    if alpha == 0:
        return Rgba(0, 0, 0, 0)
    return Rgba(
        (foreground.red * foreground.alpha + background.red * background.alpha * (1 - foreground.alpha)) / alpha,
        (foreground.green * foreground.alpha + background.green * background.alpha * (1 - foreground.alpha)) / alpha,
        (foreground.blue * foreground.alpha + background.blue * background.alpha * (1 - foreground.alpha)) / alpha,
        alpha,
    )


def _relative_luminance(color: Rgba) -> float:
    return (
        0.2126 * _srgb_to_linear(color.red)
        + 0.7152 * _srgb_to_linear(color.green)
        + 0.0722 * _srgb_to_linear(color.blue)
    )


def _contrast_ratio(foreground: Rgba, background: Rgba) -> float:
    # Opaque pair entries are preferred.  Alpha values are still handled so a
    # future pair does not silently receive a mathematically meaningless ratio.
    opaque_background = _composite(background, Rgba(1, 1, 1, 1)) if background.alpha < 1 else background
    visible_foreground = _composite(foreground, opaque_background) if foreground.alpha < 1 else foreground
    first = _relative_luminance(visible_foreground)
    second = _relative_luminance(opaque_background)
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def _load_contrast_pairs(repo_root: Path) -> Tuple[List[Dict[str, str]], List[Violation]]:
    path = repo_root / CONTRAST_PAIRS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [], [Violation("contrast_pair_table", _relative_path(path, repo_root), f"cannot read pair table: {exc}")]
    if not isinstance(data, list):
        return [], [Violation("contrast_pair_table", _relative_path(path, repo_root), "pair table must be a JSON list")]
    pairs: List[Dict[str, str]] = []
    violations: List[Violation] = []
    for index, pair in enumerate(data):
        if not isinstance(pair, dict) or not isinstance(pair.get("foreground"), str) or not isinstance(pair.get("background"), str):
            violations.append(
                Violation("contrast_pair_table", _relative_path(path, repo_root), f"entry {index} needs foreground and background names")
            )
            continue
        pairs.append(pair)
    return pairs, violations


def check_contrast(repo_root: Path) -> List[Violation]:
    pairs, violations = _load_contrast_pairs(repo_root)
    if not pairs:
        return violations
    color_files = sorted(
        path
        for source_res in _resource_dirs(repo_root)
        for path in (source_res / "values" / "colors.xml", source_res / "values-night" / "colors.xml")
        if path.is_file()
    )
    if not color_files:
        return violations + [Violation("contrast_colors_xml", str(MAIN_RES), "no values/colors.xml or values-night/colors.xml found")]

    for path in color_files:
        values, parse_violations = _parse_color_file(path)
        violations.extend(
            Violation(v.rule, _relative_path(path, repo_root), v.message) for v in parse_violations
        )
        mode = "night" if "/values-night/" in f"/{path.as_posix()}" else "light"
        for pair in pairs:
            foreground_name = pair["foreground"]
            background_name = pair["background"]
            foreground = _resolve_color(foreground_name, values)
            background = _resolve_color(background_name, values)
            location = f"{_relative_path(path, repo_root)} ({mode})"
            if foreground is None or background is None:
                missing = foreground_name if foreground is None else background_name
                violations.append(
                    Violation("contrast_pair_table", location, f"pair references missing or unsupported color `{missing}`")
                )
                continue
            ratio = _contrast_ratio(foreground, background)
            if ratio < CONTRAST_THRESHOLD:
                violations.append(
                    Violation(
                        "contrast_wcag_aa",
                        location,
                        f"{foreground_name} on {background_name} has contrast {ratio:.2f}:1, below {CONTRAST_THRESHOLD:.1f}:1",
                    )
                )
    return violations


def _string_files(directory: Path) -> List[Path]:
    return sorted(path for path in directory.glob("strings*.xml") if path.is_file())


def _parse_string_directory(directory: Path, repo_root: Path) -> Tuple[Set[str], List[Violation]]:
    keys: Set[str] = set()
    violations: List[Violation] = []
    files = _string_files(directory)
    for path in files:
        relative = _relative_path(path, repo_root)
        try:
            root = ET.parse(path).getroot()
        except (ET.ParseError, OSError) as exc:
            violations.append(Violation("strings_key_parity", relative, f"cannot parse strings XML: {exc}"))
            continue
        for element in root:
            kind = element.tag.rsplit("}", 1)[-1]
            if kind not in {"string", "string-array", "plurals"}:
                continue
            name = element.attrib.get("name", "").strip()
            if not name:
                violations.append(Violation("strings_key_parity", relative, f"<{kind}> missing name attribute"))
                continue
            if name in keys:
                violations.append(Violation("strings_key_parity", relative, f"duplicate string key `{name}` after merge"))
            keys.add(name)
    return keys, violations


def _default_covers_removed_locale(repo_root: Path, locale: Path, diff: Sequence[DiffLine]) -> bool:
    """Only waive an absent locale whose removed keys now have that explicit default language."""
    if _string_files(locale):
        return False
    language = locale.name[len("values-"):]
    removed: Dict[str, List[str]] = {}
    for line in diff:
        path = repo_root / line.path
        if line.deleted and path.parent == locale and path.match("strings*.xml"):
            removed.setdefault(line.path, []).append(line.text)

    def keys(resources: ET.Element) -> Set[str]:
        return {e.get("name", "") for e in resources if e.tag in {"string", "string-array", "plurals"}}

    try:
        required = {key for lines in removed.values() for key in keys(ET.fromstring("\n".join(lines)))}
        provided: Set[str] = set()
        for file in _string_files(locale.parent / "values"):
            resources = ET.parse(file).getroot()
            if resources.get("{http://schemas.android.com/tools}locale") == language:
                provided.update(keys(resources))
        return bool(required) and "" not in required and required <= provided
    except (ET.ParseError, OSError):
        return False


def check_string_key_parity(
    repo_root: Path,
    only_source_sets: Optional[Set[Path]] = None,
    changed_locales: Optional[Set[Path]] = None,
) -> List[Violation]:
    violations: List[Violation] = []
    resource_dirs = _resource_dirs(repo_root)
    if only_source_sets is not None:
        resource_dirs = [path for path in resource_dirs if path in only_source_sets]
    for res_dir in resource_dirs:
        base_dir = res_dir / "values"
        base_files = _string_files(base_dir)
        locale_dirs = {path for path in res_dir.glob("values-*") if path.is_dir() and _string_files(path)}
        # A deleted last translation file no longer appears in the directory scan.
        if base_files and changed_locales:
            locale_dirs.update(path for path in changed_locales if path.parent == res_dir)
        if not base_files and locale_dirs:
            violations.append(
                Violation("strings_key_parity", _relative_path(res_dir, repo_root), "locale strings exist without values/ strings")
            )
            continue
        if not base_files:
            continue
        base_keys, base_violations = _parse_string_directory(base_dir, repo_root)
        violations.extend(base_violations)
        for locale_dir in sorted(locale_dirs):
            locale_keys, locale_violations = _parse_string_directory(locale_dir, repo_root)
            violations.extend(locale_violations)
            missing = sorted(base_keys - locale_keys)
            extra = sorted(locale_keys - base_keys)
            relative = _relative_path(locale_dir, repo_root)
            if missing:
                violations.append(
                    Violation("strings_key_parity", relative, f"missing {len(missing)} key(s): {', '.join(missing[:10])}")
                )
            if extra:
                violations.append(
                    Violation("strings_key_parity", relative, f"extra {len(extra)} key(s): {', '.join(extra[:10])}")
                )
    return violations


def _read_file(repo_root: Path, rel_path: str) -> Optional[str]:
    try:
        return (repo_root / rel_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _ui_resource_path(path: str, kind: str) -> bool:
    directory = Path(path).parent
    return directory.parent.name == "res" and directory.name.split("-", 1)[0] == kind and path.endswith(".xml")


def run_diff_ratchet(repo_root: Path, diff_lines: Sequence[DiffLine]) -> List[Violation]:
    violations: List[Violation] = []
    paths = changed_paths(diff_lines)
    touched_by_path: Dict[str, Set[int]] = {}
    deleted_by_path: Dict[str, Set[int]] = {}
    for line in diff_lines:
        target = deleted_by_path if line.deleted else touched_by_path
        target.setdefault(line.path, set()).add(line.line_no)

    affected_source_sets: Set[Path] = set()
    contrast_changed = False
    for path in paths:
        if "/res/" not in f"/{path}":
            if path == CONTRAST_PAIRS_FILE.as_posix():
                contrast_changed = True
            continue
        path_obj = repo_root / path
        for res_dir in _resource_dirs(repo_root):
            try:
                path_obj.relative_to(res_dir)
            except ValueError:
                continue
            affected_source_sets.add(res_dir)
            break
        if path.endswith("/values/colors.xml") or path.endswith("/values-night/colors.xml"):
            contrast_changed = True

        text = _read_file(repo_root, path)
        if text is None:
            continue
        touched = touched_by_path.get(path, set())
        deleted = deleted_by_path.get(path)
        if _ui_resource_path(path, "layout"):
            violations.extend(check_touch_targets_in_text(repo_root, path, text, touched, deleted))
            violations.extend(check_literals_and_descriptions(repo_root, path, text, touched, deleted))
        elif _ui_resource_path(path, "drawable"):
            violations.extend(check_literals_and_descriptions(repo_root, path, text, touched, deleted))

    if contrast_changed:
        violations.extend(check_contrast(repo_root))
    string_dirs = {
        (repo_root / path).parent for path in paths
        if _ui_resource_path(path, "values") and Path(path).name.startswith("strings")
    }
    if string_dirs:
        locales = {
            path for path in string_dirs
            if path.name.startswith("values-") and not _default_covers_removed_locale(repo_root, path, diff_lines)
        }
        violations.extend(check_string_key_parity(repo_root, affected_source_sets, locales))
    return violations


def git_diff_against_base(repo_root: Path, base_ref: str) -> str:
    env = dict(os.environ)
    env["LC_ALL"] = "C.UTF-8"
    process = subprocess.run(
        ["git", "-C", str(repo_root), "-c", "core.quotepath=false", "diff", "-U0", "--no-color", f"{base_ref}...HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
    )
    if process.returncode != 0:
        raise RuntimeError(f"git diff {base_ref}...HEAD failed (rc={process.returncode}): {process.stderr.strip()}")
    return process.stdout


def run_all(repo_root: Path) -> List[Violation]:
    violations = check_contrast(repo_root)
    violations.extend(check_string_key_parity(repo_root))
    for res_dir in _resource_dirs(repo_root):
        for kind in ("layout", "drawable"):
            for path in sorted(res_dir.glob(f"{kind}*/*.xml")):
                if not _ui_resource_path(str(path), kind):
                    continue
                relative = _relative_path(path, repo_root)
                text = path.read_text(encoding="utf-8", errors="replace")
                touched = set(range(1, len(text.splitlines()) + 1))
                if kind == "layout":
                    violations.extend(check_touch_targets_in_text(repo_root, relative, text, touched))
                violations.extend(check_literals_and_descriptions(repo_root, relative, text, touched))
    return violations


def _print_result(violations: Sequence[Violation], mode: str) -> int:
    if violations:
        print(f"UI STATIC GUARDS FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for violation in violations:
            print(f"  [{violation.rule}] {violation.location}: {violation.message}", file=sys.stderr)
        return 1
    print(f"UI STATIC GUARDS PASS: {mode}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root directory",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="audit the complete Android resource tree")
    mode.add_argument("--base", help="git base ref for changed-resource ratchet mode")
    parser.add_argument("--diff-file", type=Path, help="read a unified diff instead of invoking git")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    if args.all:
        return _print_result(run_all(repo_root), "all")

    try:
        diff_text = (
            args.diff_file.read_text(encoding="utf-8", errors="replace")
            if args.diff_file is not None
            else git_diff_against_base(repo_root, args.base)
        )
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return _print_result(run_diff_ratchet(repo_root, parse_added_diff_lines(diff_text)), f"base={args.base}")


if __name__ == "__main__":
    raise SystemExit(main())
