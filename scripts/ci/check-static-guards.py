#!/usr/bin/env python3
"""Static reliability and invariant guards for MobiInfer-Android.

Runs two categories of fast, deterministic checks (pure Python, zero external deps):

1. Repo-wide invariants (always enforced on full files):
   - build.gradle.kts preserves `useLegacyPackaging = true` (required for FastRPC DSP skels)
   - AndroidManifest.xml: every <service> with android:foregroundServiceType has
     android:exported="false"
   - strings.xml 3-locale parity across values/, values-en/, values-de/: valid XML,
     no duplicate keys, exact key-set parity, and matching printf format specifiers
   - Kotlin JNI visibility (`app/src/main/java/**/*.kt`): zero `internal external fun`
     declarations (prevents Kotlin JNI name mangling)
   - Layout XMLs: forbid RecyclerView inside ScrollView / NestedScrollView unless
     using ExpandedRecyclerView or an explicit fixed dp android:layout_height
   - imagegen ABI freeze: tools/imagegen/test_image_policy.cpp enforces static_assert
     and offsetof layout checks for imagegen_gen_params
   - Env parsers: zero std::atoi/atol/atoll (and unqualified atoi/atol/atoll) in
     src/llama-moe-env.{h,cpp}, android_env_guard.h, and moe_runtime.cpp
   - Kotlin coroutine safety (`app/src/main/java/**/*.kt`): zero bare runCatching
     calls inside suspend functions or coroutine blocks (use runCatchingNonCancellation)
   - Sampling defaults parity: exact constant match across C++ `moe_config.h` and
     Kotlin `SamplingTemperature.kt` / `ServerFirstChatBridge.kt` (temperature bounds,
     greedy/interactive top_k, top_p, repeat_penalty, greedy seed, and no divergent min_p)
   - Workflow YAML integrity (G1): reject multi-line folded non-block `run:` scalars
     (missing `|` / `>`) and `|| true <cmd>` silent command swallowing in
     `.github/workflows/*.{yml,yaml}`
   - Gradle `buildGgmlCpu_v86` hygiene (G10): verify `buildGgmlCpu_v86` stages output
     under `build/` (not `src/main/jniLibs/`), declares C++/CMake source inputs, and
     forwards `KLEIDIAI_SRC` for offline builds

2. Diff-ratchet checks (when --base <ref> or --diff-file <path> is provided; inspects
   ONLY newly added '+' lines so existing code stays green while regressions fail):
   - No new bare setenv()/unsetenv() in Android-App/.../cpp/ or ggml/src/ggml-hexagon/
     (require ScopedEnvGuard or explicit `// ci-allow-env` justification)
   - No new GGML_ABORT() or bare abort() in ggml/src/ggml-hexagon/, tools/server/, or
     Android-App/.../cpp/ (except inside tests/)
   - No new io_uring_setup / liburing in Android-reachable paths and no unguarded
     mallopt() without __ANDROID_API__ >= 26 or dlsym("mallopt")
   - No new this->synchronize() / synchronize() inside llama_context::process_ubatch
     (src/llama-context.cpp)
   - No new unchecked ggml_backend_sched_reserve() calls and no ggml_backend_sched_reserve()
     added without ggml_backend_sched_reset() in the surrounding context
   - No new 32-bit `int nb = ... / qk` (or `QK*`) quant loop index in ggml/src/ggml-quants.c
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ANDROID_NS = "{http://schemas.android.com/apk/res/android}"

CPP_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
FIXED_DP_RE = re.compile(r"^\d+(?:\.\d+)?dp$")
PRINTF_FMT_RE = re.compile(r"%%|%(?:(\d+)\$)?[-#+0,(]*\d*(?:\.\d+)?[sdfoxXeEgGcCbBhHaA]")

LEGACY_PACKAGING_TRUE_RE = re.compile(
    r"\b(?:isUseLegacyPackaging|useLegacyPackaging)\s*(?:=\s*true|\.set\s*\(\s*true\s*\))"
)
LEGACY_PACKAGING_FALSE_RE = re.compile(
    r"\b(?:isUseLegacyPackaging|useLegacyPackaging)\s*(?:=\s*false|\.set\s*\(\s*false\s*\))"
)

INTERNAL_EXTERNAL_FUN_RE = re.compile(
    r"\b(?:internal\s+external|external\s+internal)\s+fun\b"
    r"|\binternal\s+fun\s+\w*FromNative\b"
)

ENV_PARSER_NO_ATOI_FILES = (
    "src/llama-moe-env.cpp",
    "src/llama-moe-env.h",
    "Android-App/MobiInfer-Android/app/src/main/cpp/android_env_guard.h",
    "Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp",
)
ATOI_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.>])(?:std::|::)?ato(?:i|l|ll)\s*\(")

KOTLIN_FUN_DECL_RE = re.compile(
    r"^\s*(?:(?:private|internal|public|protected|override|inline|operator|tailrec|"
    r"external|actual|expect|infix|open|final|abstract)\s+)*(suspend\s+)?fun\b"
)
KOTLIN_CORO_BUILDER_RE = re.compile(
    r"\b(?:launch|async|withContext|coroutineScope|supervisorScope|runBlocking|"
    r"onCompletion|flow|channelFlow|callbackFlow|produce)\s*(?:<[^>]*>)?\s*(?:\(|(?=\{))"
)
KOTLIN_BARE_RUN_CATCHING_RE = re.compile(
    r"(?<![A-Za-z0-9_@])runCatching\s*(?:<[^>]*>)?\s*[\(\{]"
)

BARE_SETENV_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])(?:std::|::)?(?:setenv|unsetenv)\s*\("
)
ALLOW_ENV_COMMENT_RE = re.compile(r"//[^\n]*\bci-allow-env\b")

NEW_ABORT_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])(?:GGML_ABORT|(?:std::|::)?abort)\s*\("
)

IO_URING_RE = re.compile(
    r"\b(?:io_uring_setup|io_uring_queue_init)\s*\("
    r"|#\s*include\s*<(?:liburing|linux/io_uring)\.h>"
)
NON_ANDROID_GUARD_RE = re.compile(
    r"#\s*(?:if\s+[^/\n]*!\s*defined\s*\(\s*__ANDROID__\s*\)|ifndef\s+__ANDROID__\b)"
)

MALLOPT_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.>])(?:std::|::)?mallopt\s*\(")
ANDROID_API26_GUARD_RE = re.compile(r"__ANDROID_API__\s*>=\s*26\b")
DLSYM_MALLOPT_RE = re.compile(r"\bdlsym\s*\([^;\n]*[\"']mallopt[\"']")

CONTEXT_METHOD_HDR_RE = re.compile(
    r"^[^\s#/{}][^\n]*\bllama_context::([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
CONTEXT_SYNC_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_.>])(?:this\s*->\s*)?synchronize\s*\(\s*\)\s*;"
)

SCHED_RESERVE_RE = re.compile(r"\bggml_backend_sched_reserve\s*\(")
SCHED_RESET_RE = re.compile(r"\bggml_backend_sched_reset\s*\(")
ALLOW_SCHED_RESERVE_RE = re.compile(r"//[^\n]*\bci-allow-sched-reserve\b")
UNCHECKED_SCHED_RESERVE_LINE_RE = re.compile(
    r"^\s*(?:\(\s*void\s*\)\s*)?ggml_backend_sched_reserve\s*\("
)
CHECKED_PREV_LINE_END_RE = re.compile(
    r"(?:=|!|&&|\|\||\?|\breturn|\bif\s*\(|\bwhile\s*\(|\()\s*$"
)

QUANT_INT32_NB_RE = re.compile(
    r"\b(?:const\s+)?(?:(?:unsigned|signed)\s+)?(?:int|int32_t|uint32_t)\s+nb\s*=\s*[^;\n]*/\s*(?:qk|QK[A-Z0-9_]*)\b"
)

YAML_RUN_KEY_RE = re.compile(r"^(\s*)(?:-\s+)?run\s*:(.*)$")
YAML_BLOCK_SCALAR_RE = re.compile(r"^[|>][-+]?\d*(?:\s+#.*)?$")
YAML_OR_TRUE_SWALLOW_RE = re.compile(r"\|\|\s*true\s+(?![#;|&)\n])[^\s#;|&)]")

SCHED_RESERVE_EXEMPT_FILES = {
    "ggml/include/ggml-backend.h",
    "ggml/src/ggml-backend.cpp",
}

C_STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')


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


def strip_c_like_comments_full(text: str) -> str:
    """Remove /* ... */ and // ... comments while preserving line counts."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_str: Optional[str] = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_line_comments(line: str) -> str:
    """Fallback single-line comment stripper when the full file is unavailable."""
    stripped = line.lstrip()
    if stripped.startswith("/*") and "*/" not in stripped:
        return ""
    s = re.sub(r"/\*.*?\*/", "", line)
    # Strip // outside double quotes.
    in_dq = False
    escaped = False
    for idx, ch in enumerate(s):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_dq:
            escaped = True
            continue
        if ch == '"':
            in_dq = not in_dq
            continue
        if not in_dq and ch == "/" and idx + 1 < len(s) and s[idx + 1] == "/":
            return s[:idx]
    return s


def strip_string_literals(line: str) -> str:
    return C_STRING_LIT_RE.sub('""', line)


def is_cpp_file(rel_path: str) -> bool:
    return Path(rel_path).suffix.lower() in CPP_EXTS


def is_test_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    name = parts[-1] if parts else ""
    if "tests" in parts or "test" in parts:
        return True
    if name.startswith("test-") or name.startswith("test_"):
        return True
    return False


# ---------------------------------------------------------------------------
# Repo-wide invariant checks
# ---------------------------------------------------------------------------

def check_build_gradle_legacy_packaging(repo_root: Path) -> List[Violation]:
    rel = "Android-App/MobiInfer-Android/app/build.gradle.kts"
    path = repo_root / rel
    if not path.is_file():
        return [Violation("build_gradle_legacy_packaging", rel, "file not found")]

    text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
    violations: List[Violation] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if LEGACY_PACKAGING_FALSE_RE.search(line):
            violations.append(
                Violation(
                    "build_gradle_legacy_packaging",
                    f"{rel}:{lineno}",
                    "useLegacyPackaging must stay true (false breaks FastRPC DSP skel loading)",
                )
            )
    if not LEGACY_PACKAGING_TRUE_RE.search(text):
        violations.append(
            Violation(
                "build_gradle_legacy_packaging",
                rel,
                "missing `useLegacyPackaging = true` in packaging.jniLibs",
            )
        )
    return violations


def check_manifest_fgs_exported(repo_root: Path) -> List[Violation]:
    rel = "Android-App/MobiInfer-Android/app/src/main/AndroidManifest.xml"
    path = repo_root / rel
    if not path.is_file():
        return [Violation("manifest_fgs_not_exported", rel, "file not found")]

    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        return [Violation("manifest_fgs_not_exported", rel, f"invalid XML: {exc}")]

    violations: List[Violation] = []
    fgs_attr = f"{ANDROID_NS}foregroundServiceType"
    exported_attr = f"{ANDROID_NS}exported"
    name_attr = f"{ANDROID_NS}name"

    for service in tree.getroot().findall(".//service"):
        if fgs_attr not in service.attrib:
            continue
        exported = service.attrib.get(exported_attr)
        svc_name = service.attrib.get(name_attr, "<unnamed>")
        if exported != "false":
            violations.append(
                Violation(
                    "manifest_fgs_not_exported",
                    rel,
                    f"foreground service `{svc_name}` must declare android:exported=\"false\" (found {exported!r})",
                )
            )
    return violations


def _extract_printf_specs(text: str) -> List[str]:
    return [m.group(0) for m in PRINTF_FMT_RE.finditer(text) if m.group(0) != "%%"]


def _format_signature(specs: List[str]) -> Tuple[str, Tuple[str, ...]]:
    has_unindexed = any("$" not in s for s in specs)
    if has_unindexed and len(specs) >= 2:
        return ("ordered", tuple(specs))
    return ("multiset", tuple(sorted(specs)))


def check_strings_xml_parity(repo_root: Path) -> List[Violation]:
    res_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/res"
    overlay_locales = sorted(p.parent.name for p in res_dir.glob("values-*/strings.xml"))
    if not overlay_locales:
        return [
            Violation(
                "strings_xml_locale_parity",
                "Android-App/MobiInfer-Android/app/src/main/res",
                "no locale overlay values-*/strings.xml files found",
            )
        ]
    locales = ("values", *overlay_locales)
    violations: List[Violation] = []
    parsed: Dict[str, Dict[str, List[str]]] = {}
    non_translatable: set[str] = set()

    for loc in locales:
        rel = f"Android-App/MobiInfer-Android/app/src/main/res/{loc}/strings.xml"
        path = res_dir / loc / "strings.xml"
        if not path.is_file():
            violations.append(Violation("strings_xml_locale_parity", rel, "file not found"))
            continue
        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            violations.append(Violation("strings_xml_locale_parity", rel, f"invalid XML: {exc}"))
            continue

        root = tree.getroot()
        seen: Dict[str, List[str]] = {}
        for el in root.findall("string"):
            name = el.attrib.get("name", "").strip()
            if not name:
                violations.append(
                    Violation("strings_xml_locale_parity", rel, "<string> missing name attribute")
                )
                continue
            if name in seen:
                violations.append(
                    Violation("strings_xml_locale_parity", rel, f"duplicate string key `{name}`")
                )
                continue
            if loc == "values" and el.attrib.get("translatable") == "false":
                non_translatable.add(name)
                continue
            text = "".join(el.itertext())
            seen[name] = _extract_printf_specs(text)
        parsed[loc] = seen

    if len(parsed) != len(locales):
        return violations

    base_keys = set(parsed["values"].keys())
    for loc in overlay_locales:
        rel = f"Android-App/MobiInfer-Android/app/src/main/res/{loc}/strings.xml"
        loc_keys = set(parsed[loc].keys()) - non_translatable
        missing = sorted(base_keys - loc_keys)
        extra = sorted(loc_keys - base_keys)
        if missing:
            sample = ", ".join(missing[:10])
            suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            violations.append(
                Violation(
                    "strings_xml_locale_parity",
                    rel,
                    f"missing {len(missing)} key(s) present in values/strings.xml: {sample}{suffix}",
                )
            )
        if extra:
            sample = ", ".join(extra[:10])
            suffix = f" (+{len(extra) - 10} more)" if len(extra) > 10 else ""
            violations.append(
                Violation(
                    "strings_xml_locale_parity",
                    rel,
                    f"extra {len(extra)} key(s) absent from values/strings.xml: {sample}{suffix}",
                )
            )
        for key in sorted(base_keys & loc_keys):
            base_specs = parsed["values"][key]
            loc_specs = parsed[loc][key]
            if _format_signature(base_specs) != _format_signature(loc_specs):
                violations.append(
                    Violation(
                        "strings_xml_locale_parity",
                        rel,
                        f"format specifier mismatch for `{key}`: values={base_specs} vs {loc}={loc_specs}",
                    )
                )

    return violations


def check_kotlin_jni_visibility(repo_root: Path) -> List[Violation]:
    java_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/java"
    if not java_dir.is_dir():
        return [
            Violation(
                "kotlin_jni_visibility",
                "Android-App/MobiInfer-Android/app/src/main/java",
                "directory not found",
            )
        ]

    kt_files = sorted(java_dir.rglob("*.kt"))
    if not kt_files:
        return [
            Violation(
                "kotlin_jni_visibility",
                "Android-App/MobiInfer-Android/app/src/main/java",
                "no Kotlin source files found",
            )
        ]

    violations: List[Violation] = []
    for path in kt_files:
        rel = path.relative_to(repo_root).as_posix()
        text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(text.splitlines(), 1):
            if INTERNAL_EXTERNAL_FUN_RE.search(line):
                violations.append(
                    Violation(
                        "kotlin_jni_visibility",
                        f"{rel}:{lineno}",
                        "forbidden `internal external fun` (Kotlin mangles internal JNI symbol names)",
                    )
                )
    return violations


# Backward-compatible alias for callers/tests referencing the previous name.
check_llama_engine_jni_visibility = check_kotlin_jni_visibility


def _is_scrollview_tag(tag: str) -> bool:
    short = tag.rsplit(".", 1)[-1]
    return short in ("ScrollView", "NestedScrollView")


def _is_disallowed_recyclerview_tag(tag: str) -> bool:
    short = tag.rsplit(".", 1)[-1]
    if short == "ExpandedRecyclerView":
        return False
    return short == "RecyclerView"


def check_layout_recyclerview_in_scrollview(repo_root: Path) -> List[Violation]:
    res_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/res"
    if not res_dir.is_dir():
        return []

    violations: List[Violation] = []
    height_attr = f"{ANDROID_NS}layout_height"
    id_attr = f"{ANDROID_NS}id"

    layout_files = sorted(
        p
        for d in res_dir.iterdir()
        if d.is_dir() and (d.name == "layout" or d.name.startswith("layout-"))
        for p in d.glob("*.xml")
    )

    for path in layout_files:
        rel = path.relative_to(repo_root).as_posix()
        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            violations.append(
                Violation("layout_recyclerview_in_scrollview", rel, f"invalid XML: {exc}")
            )
            continue

        def walk(elem: ET.Element, inside_scroll: bool) -> None:
            if inside_scroll and _is_disallowed_recyclerview_tag(elem.tag):
                height = elem.attrib.get(height_attr, "")
                if not FIXED_DP_RE.match(height) or height == "0dp":
                    view_id = elem.attrib.get(id_attr, "<no-id>")
                    violations.append(
                        Violation(
                            "layout_recyclerview_in_scrollview",
                            rel,
                            f"RecyclerView `{view_id}` inside ScrollView has non-fixed height `{height}` "
                            "(use ExpandedRecyclerView or a fixed non-zero dp height)",
                        )
                    )
            next_inside = inside_scroll or _is_scrollview_tag(elem.tag)
            for child in elem:
                walk(child, next_inside)

        walk(tree.getroot(), False)

    return violations


def check_imagegen_abi_test_present(repo_root: Path) -> List[Violation]:
    rel = "tools/imagegen/test_image_policy.cpp"
    path = repo_root / rel
    if not path.is_file():
        return [Violation("imagegen_abi_layout", rel, "file not found")]
    text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
    if "imagegen_gen_params" not in text or "static_assert" not in text or "offsetof" not in text:
        return [
            Violation(
                "imagegen_abi_layout",
                rel,
                "missing static_assert/offsetof ABI layout guards for imagegen_gen_params",
            )
        ]
    return []


def check_env_parser_no_atoi(repo_root: Path) -> List[Violation]:
    violations: List[Violation] = []
    for rel in ENV_PARSER_NO_ATOI_FILES:
        path = repo_root / rel
        if not path.is_file():
            continue
        text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
        for lineno, line in enumerate(text.splitlines(), 1):
            code = strip_string_literals(line)
            if ATOI_CALL_RE.search(code):
                violations.append(
                    Violation(
                        "env_parser_no_atoi",
                        f"{rel}:{lineno}",
                        "forbidden atoi/atol/atoll in env parser (use checked strtol/strtoll helper)",
                    )
                )
    return violations


def _strip_kotlin_comments_and_strings(text: str) -> str:
    """Strip Kotlin comments and string/char literals while preserving line numbers."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        # Block comment (supports Kotlin nesting)
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                    continue
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                    continue
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        # Triple-quoted raw string
        if text[i : i + 3] == '"""':
            i += 3
            while i < n:
                if text[i : i + 3] == '"""':
                    i += 3
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            out.append('""')
            continue
        # Normal double-quoted string or char literal
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    if text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if c == "\n":
                    out.append("\n")
                    i += 1
                    break
                if c == quote:
                    i += 1
                    break
                i += 1
            out.append('""' if quote == '"' else "''")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_kotlin_suspend_run_catching(text: str) -> List[int]:
    """Return 1-based line numbers of bare runCatching inside suspend/coroutine blocks."""
    cleaned = _strip_kotlin_comments_and_strings(text)
    bad_lines: List[int] = []
    depth = 0
    # Stack entries: (brace_depth, is_coro_scope: Optional[bool])
    # True = suspend fun / coroutine builder; False = non-suspend fun; None = neutral block
    stack: List[Tuple[int, Optional[bool]]] = []
    pending_scope: Optional[bool] = None

    for lineno, line in enumerate(cleaned.splitlines(), 1):
        m_fun = KOTLIN_FUN_DECL_RE.match(line)
        if m_fun:
            pending_scope = bool(m_fun.group(1))
        elif KOTLIN_CORO_BUILDER_RE.search(line):
            pending_scope = True

        if KOTLIN_BARE_RUN_CATCHING_RE.search(line):
            in_coro = False
            if m_fun:
                in_coro = bool(m_fun.group(1))
            else:
                for _, is_coro in reversed(stack):
                    if is_coro is True:
                        in_coro = True
                        break
                    if is_coro is False:
                        in_coro = False
                        break
            if in_coro:
                bad_lines.append(lineno)

        for ch in line:
            if ch == "{":
                depth += 1
                stack.append((depth, pending_scope))
                pending_scope = None
            elif ch == "}":
                while stack and stack[-1][0] >= depth:
                    stack.pop()
                depth = max(0, depth - 1)

        if pending_scope is not None and "=" in line and "{" not in line and m_fun:
            pending_scope = None

    return bad_lines


def check_kotlin_suspend_run_catching(repo_root: Path) -> List[Violation]:
    java_dir = repo_root / "Android-App/MobiInfer-Android/app/src/main/java"
    if not java_dir.is_dir():
        return []

    violations: List[Violation] = []
    for path in sorted(java_dir.rglob("*.kt")):
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno in _find_kotlin_suspend_run_catching(text):
            violations.append(
                Violation(
                    "kotlin_suspend_run_catching",
                    f"{rel}:{lineno}",
                    "bare runCatching inside suspend/coroutine block swallows CancellationException; "
                    "use runCatchingNonCancellation",
                )
            )
    return violations


def check_sampling_defaults_parity(repo_root: Path) -> List[Violation]:
    """Verify sampling defaults stay single-sourced across C++ moe_config.h and Kotlin."""
    cpp_rel = "Android-App/MobiInfer-Android/app/src/main/cpp/moe_config.h"
    temp_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/SamplingTemperature.kt"
    bridge_rel = "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ServerFirstChatBridge.kt"

    cpp_path = repo_root / cpp_rel
    temp_path = repo_root / temp_rel
    bridge_path = repo_root / bridge_rel
    if not (cpp_path.is_file() and temp_path.is_file() and bridge_path.is_file()):
        return []

    cpp_text = strip_c_like_comments_full(cpp_path.read_text(encoding="utf-8", errors="replace"))
    temp_text = strip_c_like_comments_full(temp_path.read_text(encoding="utf-8", errors="replace"))
    bridge_text = strip_c_like_comments_full(bridge_path.read_text(encoding="utf-8", errors="replace"))

    violations: List[Violation] = []

    def parse_num(text: str, pattern: str, rel: str, label: str) -> Optional[float]:
        m = re.search(pattern, text)
        if not m:
            violations.append(
                Violation("sampling_defaults_parity", rel, f"missing expected constant `{label}`")
            )
            return None
        return float(m.group(1))

    cpp_vals = {
        "temp_default": parse_num(cpp_text, r"\bkSamplingTempDefault\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingTempDefault"),
        "temp_min": parse_num(cpp_text, r"\bkSamplingTempMin\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingTempMin"),
        "temp_max": parse_num(cpp_text, r"\bkSamplingTempMax\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingTempMax"),
        "interactive_top_k": parse_num(cpp_text, r"\bkSamplingInteractiveTopK\s*=\s*([0-9]+)\b", cpp_rel, "kSamplingInteractiveTopK"),
        "interactive_top_p": parse_num(cpp_text, r"\bkSamplingInteractiveTopP\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingInteractiveTopP"),
        "interactive_repeat_penalty": parse_num(cpp_text, r"\bkSamplingInteractiveRepeatPenalty\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "kSamplingInteractiveRepeatPenalty"),
        "greedy_seed": parse_num(cpp_text, r"\bkSamplingGreedySeed\s*=\s*([0-9]+)u?\b", cpp_rel, "kSamplingGreedySeed"),
    }

    # Verify resolve_effective_sampling() greedy branch constants as well.
    m_greedy = re.search(
        r"resolve_effective_sampling\s*\([^)]*\)\s*\{.*?if\s*\(\s*eff_temp\s*<=\s*0\.0f\s*\)\s*\{([^}]*)\}",
        cpp_text,
        re.S,
    )
    if not m_greedy:
        violations.append(
            Violation("sampling_defaults_parity", cpp_rel, "could not locate greedy branch in resolve_effective_sampling()")
        )
    else:
        gbody = m_greedy.group(1)
        cpp_vals["greedy_top_k"] = parse_num(gbody, r"\bout\.top_k\s*=\s*([0-9]+)\b", cpp_rel, "greedy out.top_k")
        cpp_vals["greedy_top_p"] = parse_num(gbody, r"\bout\.top_p\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "greedy out.top_p")
        cpp_vals["greedy_repeat_penalty"] = parse_num(gbody, r"\bout\.penalty_repeat\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", cpp_rel, "greedy out.penalty_repeat")

    kt_vals = {
        "temp_default": parse_num(temp_text, r"\bconst\s+val\s+DEFAULT\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", temp_rel, "SamplingTemperature.DEFAULT"),
        "temp_min": parse_num(temp_text, r"\bconst\s+val\s+MIN\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", temp_rel, "SamplingTemperature.MIN"),
        "temp_max": parse_num(temp_text, r"\bconst\s+val\s+MAX\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", temp_rel, "SamplingTemperature.MAX"),
        "greedy_top_k": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_GREEDY_TOP_K\s*=\s*([0-9]+)\b", bridge_rel, "SAMPLING_GREEDY_TOP_K"),
        "greedy_top_p": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_GREEDY_TOP_P\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_GREEDY_TOP_P"),
        "greedy_repeat_penalty": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_GREEDY_REPEAT_PENALTY\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_GREEDY_REPEAT_PENALTY"),
        "interactive_top_k": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_INTERACTIVE_TOP_K\s*=\s*([0-9]+)\b", bridge_rel, "SAMPLING_INTERACTIVE_TOP_K"),
        "interactive_top_p": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_INTERACTIVE_TOP_P\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_INTERACTIVE_TOP_P"),
        "interactive_repeat_penalty": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_INTERACTIVE_REPEAT_PENALTY\s*=\s*([0-9]+(?:\.[0-9]+)?)f?\b", bridge_rel, "SAMPLING_INTERACTIVE_REPEAT_PENALTY"),
        "greedy_seed": parse_num(bridge_text, r"\bconst\s+val\s+SAMPLING_DEFAULT_SEED\s*=\s*([0-9]+)L?\b", bridge_rel, "SAMPLING_DEFAULT_SEED"),
    }

    for key, cval in cpp_vals.items():
        kval = kt_vals.get(key)
        if cval is not None and kval is not None and abs(cval - kval) > 1e-6:
            violations.append(
                Violation(
                    "sampling_defaults_parity",
                    bridge_rel,
                    f"sampling default `{key}` drifted: moe_config.h={cval} vs Kotlin={kval}",
                )
            )

    return violations


def check_workflow_yaml_integrity(repo_root: Path) -> List[Violation]:
    """G1: reject folded multi-line `run:` scalars (missing `|`) and `|| true <cmd>`."""
    wf_dir = repo_root / ".github/workflows"
    if not wf_dir.is_dir():
        return []

    violations: List[Violation] = []
    wf_files = sorted(
        list(wf_dir.glob("*.yml")) + list(wf_dir.glob("*.yaml"))
    )
    for path in wf_files:
        rel = path.relative_to(repo_root).as_posix()
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        n = len(lines)
        i = 0
        while i < n:
            raw = lines[i]
            # Reject leading tabs in YAML indentation.
            if raw.startswith("\t") or re.match(r"^ +\t", raw):
                violations.append(
                    Violation(
                        "workflow_yaml_integrity",
                        f"{rel}:{i + 1}",
                        "tab character in YAML indentation is invalid",
                    )
                )
            m = YAML_RUN_KEY_RE.match(raw)
            if not m:
                i += 1
                continue

            indent = len(m.group(1))
            # If the line starts with `- run:`, effective key indent includes `- `.
            stripped_lead = raw.lstrip(" ")
            if stripped_lead.startswith("- "):
                key_indent = indent + 2
            else:
                key_indent = indent
            val = m.group(2).strip()

            if not val:
                # Empty value on `run:` line -> distinguish `defaults:\n  run:\n    working-directory: ...`
                # (a valid GitHub Actions mapping) from an indented shell command missing `|`.
                j = i + 1
                while j < n and (not lines[j].strip() or lines[j].lstrip().startswith("#")):
                    j += 1
                if j < n:
                    next_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                    if next_indent > key_indent and not re.match(
                        r"^\s*(?:shell|working-directory)\s*:", lines[j]
                    ):
                        violations.append(
                            Violation(
                                "workflow_yaml_integrity",
                                f"{rel}:{i + 1}",
                                "`run:` spans indented lines without block scalar indicator (`|` or `>`)",
                            )
                        )
                i += 1
                continue

            if YAML_BLOCK_SCALAR_RE.match(val):
                # Inside a proper block scalar: scan its indented body for `|| true <cmd>`.
                j = i + 1
                while j < n:
                    if not lines[j].strip():
                        j += 1
                        continue
                    cur_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                    if cur_indent <= key_indent:
                        break
                    line_no_comment = re.sub(r"(^|\s)#.*$", "", lines[j])
                    if YAML_OR_TRUE_SWALLOW_RE.search(line_no_comment):
                        violations.append(
                            Violation(
                                "workflow_yaml_integrity",
                                f"{rel}:{j + 1}",
                                "suspicious `|| true <cmd>` silently swallows command after `true`",
                            )
                        )
                    j += 1
                i = j
                continue

            # Single-line plain/quoted scalar `run: <cmd>`:
            if YAML_OR_TRUE_SWALLOW_RE.search(val):
                violations.append(
                    Violation(
                        "workflow_yaml_integrity",
                        f"{rel}:{i + 1}",
                        "suspicious `|| true <cmd>` silently swallows command after `true`",
                    )
                )

            # Check whether a more-indented line immediately follows a non-block `run:`:
            # YAML silently folds that line onto the same command with a space!
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and not lines[j].lstrip().startswith("#"):
                next_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                if next_indent > key_indent:
                    violations.append(
                        Violation(
                            "workflow_yaml_integrity",
                            f"{rel}:{i + 1}",
                            "`run:` uses a non-block scalar folded across multiple lines (missing `|`); "
                            f"line {j + 1} is silently appended to line {i + 1}",
                        )
                    )
            i += 1

    return violations


def check_gradle_v86_inputs_and_kleidiai(repo_root: Path) -> List[Violation]:
    """G10: verify buildGgmlCpu_v86 stages into build/, declares source inputs, and forwards KLEIDIAI_SRC."""
    rel = "Android-App/MobiInfer-Android/app/build.gradle.kts"
    path = repo_root / rel
    if not path.is_file():
        return []

    text = strip_c_like_comments_full(path.read_text(encoding="utf-8", errors="replace"))
    m = re.search(r'tasks\.register\s*\(\s*"buildGgmlCpu_v86"\s*\)\s*\{', text)
    if not m:
        return []

    # Extract balanced task block starting at `{`.
    start_idx = m.end() - 1
    depth = 0
    end_idx = len(text)
    for pos in range(start_idx, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = pos + 1
                break
    block = text[start_idx:end_idx]
    task_line = text[: m.start()].count("\n") + 1

    violations: List[Violation] = []
    if re.search(r'src/main/jniLibs/[^\n"]*libggml-cpu-v86\.so', block):
        violations.append(
            Violation(
                "gradle_v86_task_hygiene",
                f"{rel}:{task_line}",
                "buildGgmlCpu_v86 must stage output under build/ (not src/main/jniLibs/) "
                "so `./gradlew clean` removes stale artifacts",
            )
        )
    if not re.search(r"\binputs\.(?:dir|file|files)\s*\(", block):
        violations.append(
            Violation(
                "gradle_v86_task_hygiene",
                f"{rel}:{task_line}",
                "buildGgmlCpu_v86 must declare C++/CMake source inputs (`inputs.dir`/`inputs.files`) "
                "to prevent permanent UP-TO-DATE stale libggml-cpu-v86.so",
            )
        )
    if "KLEIDIAI_SRC" not in block or "FETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD" not in block:
        violations.append(
            Violation(
                "gradle_v86_task_hygiene",
                f"{rel}:{task_line}",
                "buildGgmlCpu_v86 must forward `KLEIDIAI_SRC` via "
                "`-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD=` for offline builds",
            )
        )
    return violations


def run_repo_invariants(repo_root: Path) -> List[Violation]:
    violations: List[Violation] = []
    violations.extend(check_build_gradle_legacy_packaging(repo_root))
    violations.extend(check_manifest_fgs_exported(repo_root))
    violations.extend(check_strings_xml_parity(repo_root))
    violations.extend(check_kotlin_jni_visibility(repo_root))
    violations.extend(check_layout_recyclerview_in_scrollview(repo_root))
    violations.extend(check_imagegen_abi_test_present(repo_root))
    violations.extend(check_env_parser_no_atoi(repo_root))
    violations.extend(check_kotlin_suspend_run_catching(repo_root))
    violations.extend(check_sampling_defaults_parity(repo_root))
    violations.extend(check_workflow_yaml_integrity(repo_root))
    violations.extend(check_gradle_v86_inputs_and_kleidiai(repo_root))
    return violations


# ---------------------------------------------------------------------------
# Diff-ratchet checks (newly added '+' lines only)
# ---------------------------------------------------------------------------

def parse_added_diff_lines(diff_text: str) -> List[DiffLine]:
    added: List[DiffLine] = []
    cur_file = ""
    new_line = 0
    in_hunk = False
    old_rem = 0
    new_rem = 0

    for raw in diff_text.splitlines():
        if not in_hunk:
            if raw.startswith("diff --git "):
                cur_file = ""
                continue
            if raw.startswith("+++ "):
                path = raw[4:].strip()
                if path.startswith("b/"):
                    path = path[2:]
                if path != "/dev/null":
                    cur_file = path
                continue
            if raw.startswith("@@ "):
                m = HUNK_HEADER_RE.match(raw)
                if m:
                    old_rem = int(m.group(2)) if m.group(2) is not None else 1
                    new_line = int(m.group(3))
                    new_rem = int(m.group(4)) if m.group(4) is not None else 1
                    in_hunk = (old_rem > 0 or new_rem > 0)
                continue
            continue

        if raw.startswith("+"):
            if cur_file:
                added.append(DiffLine(cur_file, new_line, raw[1:]))
            new_line += 1
            new_rem -= 1
        elif raw.startswith("-"):
            old_rem -= 1
        elif raw.startswith(" "):
            new_line += 1
            old_rem -= 1
            new_rem -= 1
        elif raw.startswith("\\"):
            # "\ No newline at end of file" does not consume hunk line counts.
            continue
        else:
            # Unexpected header line ends hunk gracefully.
            in_hunk = False
            if raw.startswith("diff --git "):
                cur_file = ""
            continue

        if old_rem <= 0 and new_rem <= 0:
            in_hunk = False

    return added


def _load_file_lines(repo_root: Path, rel_path: str, cache: Dict[str, List[str]]) -> List[str]:
    if rel_path not in cache:
        path = repo_root / rel_path
        if path.is_file():
            cache[rel_path] = path.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            cache[rel_path] = []
    return cache[rel_path]


def _load_stripped_file_lines(
    flines: Sequence[str], rel_path: str, stripped_cache: Dict[str, List[str]]
) -> List[str]:
    if rel_path not in stripped_cache:
        if flines:
            stripped_cache[rel_path] = strip_c_like_comments_full("\n".join(flines)).split("\n")
        else:
            stripped_cache[rel_path] = []
    return stripped_cache[rel_path]


def _context_window(flines: Sequence[str], line_no: int, before: int = 40, after: int = 10) -> str:
    if not flines:
        return ""
    idx = max(0, min(len(flines) - 1, line_no - 1))
    lo = max(0, idx - before)
    hi = min(len(flines), idx + after + 1)
    return "\n".join(flines[lo:hi])


def _enclosing_llama_context_method(flines: Sequence[str], line_no: int) -> Optional[str]:
    if not flines:
        return None
    idx = max(0, min(len(flines) - 1, line_no - 1))
    for k in range(idx, -1, -1):
        raw = flines[k]
        m = CONTEXT_METHOD_HDR_RE.match(raw)
        if m:
            return m.group(1)
        if raw.startswith("}") and k < idx:
            return None
    return None


def _is_unchecked_sched_reserve(code_line: str, stripped_flines: Sequence[str], line_no: int) -> bool:
    if not UNCHECKED_SCHED_RESERVE_LINE_RE.match(code_line):
        return False
    # Check whether the previous non-empty, non-comment line continues a condition/assignment.
    if stripped_flines:
        idx = max(0, min(len(stripped_flines) - 1, line_no - 1))
        for k in range(idx - 1, max(-1, idx - 6), -1):
            prev = stripped_flines[k].strip()
            if not prev:
                continue
            if CHECKED_PREV_LINE_END_RE.search(prev):
                return False
            break
    return True


def _has_line_or_prev_comment(
    raw_line: str, flines: Sequence[str], line_no: int, pattern: re.Pattern[str]
) -> bool:
    if pattern.search(raw_line):
        return True
    if flines and line_no >= 2:
        prev_idx = min(len(flines) - 1, line_no - 2)
        if pattern.search(flines[prev_idx]):
            return True
    return False


def run_diff_ratchet(
    repo_root: Path,
    added_lines: Sequence[DiffLine],
    file_cache: Optional[Dict[str, List[str]]] = None,
) -> List[Violation]:
    violations: List[Violation] = []
    cache: Dict[str, List[str]] = file_cache if file_cache is not None else {}
    stripped_cache: Dict[str, List[str]] = {}

    setenv_prefixes = (
        "Android-App/MobiInfer-Android/app/src/main/cpp/",
        "ggml/src/ggml-hexagon/",
    )
    abort_prefixes = (
        "ggml/src/ggml-hexagon/",
        "tools/server/",
        "Android-App/MobiInfer-Android/app/src/main/cpp/",
    )
    android_reachable_prefixes = (
        "Android-App/",
        "src/",
        "ggml/",
        "common/",
        "tools/",
    )

    for dl in added_lines:
        path = dl.path.replace("\\", "/")
        if not is_cpp_file(path):
            continue

        flines = _load_file_lines(repo_root, path, cache)
        stripped_flines = _load_stripped_file_lines(flines, path, stripped_cache)
        if 1 <= dl.line_no <= len(stripped_flines):
            raw_code_line = stripped_flines[dl.line_no - 1]
        else:
            raw_code_line = strip_line_comments(dl.text)

        code = strip_string_literals(raw_code_line)
        if not code.strip():
            continue

        loc = f"{path}:{dl.line_no}"
        in_tests = is_test_path(path)

        # 1. No new bare setenv()/unsetenv() in Android cpp or ggml-hexagon
        if (
            not in_tests
            and path.startswith(setenv_prefixes)
            and not path.endswith("/android_env_guard.h")
            and BARE_SETENV_RE.search(code)
            and not _has_line_or_prev_comment(dl.text, flines, dl.line_no, ALLOW_ENV_COMMENT_RE)
        ):
            violations.append(
                Violation(
                    "diff_no_bare_setenv",
                    loc,
                    "new bare setenv()/unsetenv() forbidden (use ScopedEnvGuard or add `// ci-allow-env` justification)",
                )
            )

        # 2. No new GGML_ABORT() or bare abort() in runtime paths
        if not in_tests and path.startswith(abort_prefixes) and NEW_ABORT_RE.search(code):
            violations.append(
                Violation(
                    "diff_no_new_abort",
                    loc,
                    "new GGML_ABORT()/abort() forbidden in runtime path (propagate error status instead)",
                )
            )

        # 3a. No new io_uring_setup / liburing in Android-reachable paths
        if not in_tests and path.startswith(android_reachable_prefixes) and IO_URING_RE.search(code):
            ctx_before = _context_window(stripped_flines, dl.line_no, before=40, after=0)
            if path.startswith("Android-App/") or not NON_ANDROID_GUARD_RE.search(ctx_before):
                violations.append(
                    Violation(
                        "diff_no_android_io_uring",
                        loc,
                        "io_uring is blocked by Android seccomp (EACCES); do not use in Android-reachable paths",
                    )
                )

        # 3b. No new unguarded mallopt() without __ANDROID_API__ >= 26 or dlsym
        if not in_tests and path.startswith(android_reachable_prefixes) and MALLOPT_CALL_RE.search(code):
            ctx = _context_window(stripped_flines, dl.line_no, before=40, after=5)
            guarded = bool(
                ANDROID_API26_GUARD_RE.search(ctx)
                or DLSYM_MALLOPT_RE.search(ctx)
                or NON_ANDROID_GUARD_RE.search(ctx)
            )
            if not guarded:
                violations.append(
                    Violation(
                        "diff_no_unguarded_mallopt",
                        loc,
                        "mallopt() requires `__ANDROID_API__ >= 26` guard or `dlsym(..., \"mallopt\")` (minSdk is 24)",
                    )
                )

        # 4. No new this->synchronize() / synchronize() inside llama_context::process_ubatch
        if path == "src/llama-context.cpp" and CONTEXT_SYNC_CALL_RE.search(code):
            enclosing = _enclosing_llama_context_method(flines, dl.line_no)
            if enclosing == "process_ubatch":
                violations.append(
                    Violation(
                        "diff_no_sync_in_process_ubatch",
                        loc,
                        "synchronize() inside llama_context::process_ubatch corrupts prefill timing counters",
                    )
                )

        # 5. No new unchecked ggml_backend_sched_reserve() or reserve without reset
        if not in_tests and path not in SCHED_RESERVE_EXEMPT_FILES and SCHED_RESERVE_RE.search(code):
            if _is_unchecked_sched_reserve(code, stripped_flines, dl.line_no):
                violations.append(
                    Violation(
                        "diff_checked_sched_reserve",
                        loc,
                        "ggml_backend_sched_reserve() return value must be checked or assigned",
                    )
                )
            ctx_before = _context_window(stripped_flines, dl.line_no, before=40, after=0)
            if not SCHED_RESET_RE.search(ctx_before) and not _has_line_or_prev_comment(
                dl.text, flines, dl.line_no, ALLOW_SCHED_RESERVE_RE
            ):
                violations.append(
                    Violation(
                        "diff_sched_reserve_needs_reset",
                        loc,
                        "ggml_backend_sched_reserve() added without ggml_backend_sched_reset() in surrounding context",
                    )
                )

        # 6. No new 32-bit `int nb = ... / qk` (or `QK*`) in ggml/src/ggml-quants.c
        if path == "ggml/src/ggml-quants.c" and QUANT_INT32_NB_RE.search(code):
            violations.append(
                Violation(
                    "diff_no_int32_quant_nb",
                    loc,
                    "32-bit `int nb = ... / qk` overflows on large tensors (>2^31 elements); use int64_t or size_t",
                )
            )

    return violations


def git_diff_against_base(repo_root: Path, base_ref: str) -> str:
    env = dict(os.environ)
    env["LC_ALL"] = "C.UTF-8"
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "-c",
            "core.quotepath=false",
            "diff",
            "-U0",
            "--no-color",
            f"{base_ref}...HEAD",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git diff {base_ref}...HEAD failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory (defaults to git root relative to this script)",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help="Git base ref/SHA for diff-ratchet checks (`git diff <base>...HEAD`)",
    )
    parser.add_argument(
        "--diff-file",
        type=Path,
        default=None,
        help="Read unified diff from a file instead of running git diff (for testing)",
    )
    parser.add_argument(
        "--skip-repo-invariants",
        action="store_true",
        help="Skip full-file repo invariant checks and run diff-ratchet checks only",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    violations: List[Violation] = []

    if not args.skip_repo_invariants:
        violations.extend(run_repo_invariants(repo_root))

    diff_text: Optional[str] = None
    if args.diff_file is not None:
        diff_text = args.diff_file.read_text(encoding="utf-8", errors="replace")
    elif args.base:
        try:
            diff_text = git_diff_against_base(repo_root, args.base)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    added_count = 0
    if diff_text is not None:
        added_lines = parse_added_diff_lines(diff_text)
        added_count = len(added_lines)
        violations.extend(run_diff_ratchet(repo_root, added_lines))

    if violations:
        print(f"STATIC GUARDS FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  [{v.rule}] {v.location}: {v.message}", file=sys.stderr)
        return 1

    mode_parts = []
    if not args.skip_repo_invariants:
        mode_parts.append("repo-invariants=OK")
    if diff_text is not None:
        mode_parts.append(f"diff-ratchet=OK ({added_count} added lines scanned)")
    print("STATIC GUARDS PASS: " + ", ".join(mode_parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
