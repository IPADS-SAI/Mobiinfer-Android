#!/usr/bin/env python3
"""Verify ELF dynamic export tables and visibility config for libmobiinfer.so.

Pure-Python validator with zero external binary dependencies:
  - Static config check (--check-config): verifies CMake hidden-visibility
    presets, -Wl,--exclude-libs,ALL, exact per-target linker version script
    bindings (mobiinfer.map / mobi_cpu_probe.map) with strict global/local
    block allowlists, Kotlin-to-C++ JNI symbol parity & JNIEXPORT/extern "C"
    annotations, and image_jni.cpp dlsym() vs moe_sd_provider.cpp C ABI parity.
  - Shared library check (--so <path> [--target mobiinfer|mobi_cpu_probe]):
    parses ELF64 .dynsym/.dynstr directly and asserts:
      * 100% of required contract symbols (Java_com_mobiinfer_demo_*,
        JNI_OnLoad/JNI_OnUnload if defined, and mobi_sd_moe_*_v1 for
        libmobiinfer.so) are defined FUNC GLOBAL DEFAULT.
      * Zero non-contract symbols (llama_*, ggml_*, voxcpm2_*, mtmd_*,
        nlohmann, C++ template/RTTI instantiations, etc.) are exported.
  - APK check (--apk <path>): extracts lib/arm64-v8a/libmobiinfer.so and
    lib/arm64-v8a/libmobi_cpu_probe.so from the APK, enforces EM_AARCH64 (183),
    and validates both export tables.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import re
import struct
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
ET_DYN = 3
EM_AARCH64 = 183

SHT_STRTAB = 3
SHT_DYNSYM = 11
SHT_GNU_HASH = 0x6FFFFFF6
SHN_UNDEF = 0

STB_LOCAL = 0
STB_GLOBAL = 1
STB_WEAK = 2

STT_NOTYPE = 0
STT_OBJECT = 1
STT_FUNC = 2

STV_DEFAULT = 0
STV_INTERNAL = 1
STV_HIDDEN = 2
STV_PROTECTED = 3

BIND_NAMES = {STB_LOCAL: "LOCAL", STB_GLOBAL: "GLOBAL", STB_WEAK: "WEAK"}
VIS_NAMES = {
    STV_DEFAULT: "DEFAULT",
    STV_INTERNAL: "INTERNAL",
    STV_HIDDEN: "HIDDEN",
    STV_PROTECTED: "PROTECTED",
}
TYPE_NAMES = {STT_NOTYPE: "NOTYPE", STT_OBJECT: "OBJECT", STT_FUNC: "FUNC"}

ABI_PREFIX = "lib/arm64-v8a/"
APP_CPP_REL = "Android-App/MobiInfer-Android/app/src/main/cpp"
APP_JAVA_REL = "Android-App/MobiInfer-Android/app/src/main/java"

TARGET_SO_NAMES = {
    "mobiinfer": "libmobiinfer.so",
    "mobi_cpu_probe": "libmobi_cpu_probe.so",
}

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_JAVA_SYM_DEF_RE = re.compile(r"\b(Java_com_mobiinfer_demo_[A-Za-z0-9_]+)\s*\(")
_JNI_LIFECYCLE_DEF_RE = re.compile(r"\b(JNI_On(?:Load|Unload))\s*\(")
_SD_MOE_DLSYM_RE = re.compile(r'\bdlsym\s*\([^,]+,\s*"(mobi_sd_moe_[A-Za-z0-9_]+)"\s*\)')
_SD_MOE_DEF_RE = re.compile(r"\b(mobi_sd_moe_[A-Za-z0-9_]+)\s*\(")
_RAW_STR_START_RE = re.compile(r'R"([^\s()\\]{0,16})\(')


@dataclasses.dataclass(frozen=True)
class ElfSymbol:
    name: str
    bind: int
    sym_type: int
    vis: int
    shndx: int
    value: int
    size: int

    @property
    def bind_name(self) -> str:
        return BIND_NAMES.get(self.bind, str(self.bind))

    @property
    def vis_name(self) -> str:
        return VIS_NAMES.get(self.vis, str(self.vis))

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.sym_type, str(self.sym_type))


@dataclasses.dataclass
class ElfDynSymReport:
    e_machine: int
    dynsym_bytes: int
    dynstr_bytes: int
    gnu_hash_bytes: int
    defined: List[ElfSymbol]
    undefined: List[ElfSymbol]


def parse_elf64_dynsym(data: bytes) -> Tuple[Optional[ElfDynSymReport], Optional[str]]:
    """Parse ELF64 ET_DYN .dynsym and .dynstr directly from raw bytes."""
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        return None, "not a valid ELF64 binary"

    ei_class = data[4]
    ei_data = data[5]
    if ei_class != ELFCLASS64:
        return None, f"expected ELF64 (class={ELFCLASS64}), got class={ei_class}"
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        return None, f"invalid ELF endianness byte: {ei_data}"

    e_type, e_machine = struct.unpack_from(endian + "HH", data, 16)
    if e_type != ET_DYN:
        return None, f"expected ET_DYN shared object (e_type={ET_DYN}), got e_type={e_type}"

    e_shoff = struct.unpack_from(endian + "Q", data, 40)[0]
    e_shentsize, e_shnum, _e_shstrndx = struct.unpack_from(endian + "HHH", data, 58)
    if e_shoff == 0 or e_shnum == 0:
        return None, "ELF has no section header table"
    if e_shentsize < 64:
        return None, f"unexpected e_shentsize={e_shentsize} (< 64)"
    sh_table_end = e_shoff + e_shnum * e_shentsize
    if sh_table_end > len(data):
        return None, f"section header table extends past EOF ({sh_table_end} > {len(data)})"

    sections = []
    dynsym_sec = None
    gnu_hash_bytes = 0
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        # Elf64_Shdr: sh_name(I), sh_type(I), sh_flags(Q), sh_addr(Q),
        # sh_offset(Q), sh_size(Q), sh_link(I), sh_info(I), sh_addralign(Q), sh_entsize(Q)
        sh = struct.unpack_from(endian + "IIQQQQIIQQ", data, off)
        sections.append(sh)
        sh_type = sh[1]
        if sh_type == SHT_DYNSYM:
            if dynsym_sec is not None:
                return None, "ELF contains multiple SHT_DYNSYM sections"
            dynsym_sec = sh
        elif sh_type == SHT_GNU_HASH:
            gnu_hash_bytes = sh[5]

    if dynsym_sec is None:
        return None, "ELF has no SHT_DYNSYM (.dynsym) section"

    dynsym_off = dynsym_sec[4]
    dynsym_size = dynsym_sec[5]
    dynsym_link = dynsym_sec[6]
    dynsym_entsize = dynsym_sec[9]

    if dynsym_entsize < 24:
        return None, f"invalid .dynsym sh_entsize={dynsym_entsize} (< 24)"
    if dynsym_size < dynsym_entsize or (dynsym_size % dynsym_entsize) != 0:
        return None, f"invalid .dynsym size={dynsym_size} for entsize={dynsym_entsize}"
    if dynsym_off + dynsym_size > len(data):
        return None, f".dynsym extends past EOF ({dynsym_off + dynsym_size} > {len(data)})"

    if dynsym_link >= e_shnum:
        return None, f".dynsym sh_link={dynsym_link} out of range (e_shnum={e_shnum})"
    dynstr_sec = sections[dynsym_link]
    if dynstr_sec[1] != SHT_STRTAB:
        return None, f".dynsym linked section {dynsym_link} is not SHT_STRTAB (type={dynstr_sec[1]})"
    dynstr_off = dynstr_sec[4]
    dynstr_size = dynstr_sec[5]
    if dynstr_off + dynstr_size > len(data):
        return None, f".dynstr extends past EOF ({dynstr_off + dynstr_size} > {len(data)})"
    dynstr = data[dynstr_off : dynstr_off + dynstr_size]

    defined: List[ElfSymbol] = []
    undefined: List[ElfSymbol] = []
    count = dynsym_size // dynsym_entsize
    for idx in range(1, count):
        entry_off = dynsym_off + idx * dynsym_entsize
        # Elf64_Sym: st_name(I), st_info(B), st_other(B), st_shndx(H), st_value(Q), st_size(Q)
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
            endian + "IBBHQQ", data, entry_off
        )
        if st_name >= len(dynstr):
            return None, f".dynsym[{idx}] st_name={st_name} past .dynstr end ({len(dynstr)})"
        nul = dynstr.find(b"\x00", st_name)
        if nul < 0:
            return None, f".dynsym[{idx}] name at offset {st_name} is not NUL-terminated"
        try:
            name = dynstr[st_name:nul].decode("utf-8")
        except UnicodeDecodeError as exc:
            return None, f".dynsym[{idx}] invalid UTF-8 symbol name: {exc}"

        sym = ElfSymbol(
            name=name,
            bind=st_info >> 4,
            sym_type=st_info & 0xF,
            vis=st_other & 0x3,
            shndx=st_shndx,
            value=st_value,
            size=st_size,
        )
        if st_shndx == SHN_UNDEF:
            undefined.append(sym)
        else:
            defined.append(sym)

    return (
        ElfDynSymReport(
            e_machine=e_machine,
            dynsym_bytes=dynsym_size,
            dynstr_bytes=dynstr_size,
            gnu_hash_bytes=gnu_hash_bytes,
            defined=defined,
            undefined=undefined,
        ),
        None,
    )


def _strip_cmake_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def _is_raw_string_prefix_ok(text: str, r_pos: int) -> bool:
    """Return True if `R` at *r_pos* starts a C++ raw string literal (with optional encoding prefix)."""
    if r_pos == 0:
        return True
    prev = text[r_pos - 1]
    if not (prev.isalnum() or prev == "_"):
        return True
    for enc in ("u8", "u", "U", "L"):
        start = r_pos - len(enc)
        if start >= 0 and text[start:r_pos] == enc:
            if start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_"):
                return True
    return False


def _strip_c_comments(text: str) -> str:
    """Strip C/C++ line and block comments while respecting string, char, and raw string literals."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "R" and nxt == '"' and _is_raw_string_prefix_ok(text, i):
            m = _RAW_STR_START_RE.match(text, i)
            if m:
                delim = m.group(1)
                close_seq = f"){delim}\""
                end = text.find(close_seq, m.end())
                stop = (end + len(close_seq)) if end != -1 else n
                out.append(text[i:stop])
                i = stop
                continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _preceded_by_extern_keyword(out_chars: List[str]) -> bool:
    """Return True if the emitted non-string buffer ends with the keyword `extern` + whitespace."""
    j = len(out_chars) - 1
    saw_ws = False
    while j >= 0 and out_chars[j].isspace():
        saw_ws = True
        j -= 1
    if not saw_ws or j < 5:
        return False
    start = j - 5
    if "".join(out_chars[start : j + 1]) != "extern":
        return False
    if start > 0 and (out_chars[start - 1].isalnum() or out_chars[start - 1] == "_"):
        return False
    return True


def _strip_c_string_literals(text: str, *, preserve_extern_c: bool = False) -> str:
    """Blank C/C++ string, char, and raw string literals with spaces while preserving offsets.

    When *preserve_extern_c* is True, an unquoted `extern "C"` keeps `"C"` intact so
    brace-depth scanning and extern-"C" checks cannot be spoofed or confused by braces
    or fake `extern "C"` inside string/raw-string literals.
    """
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "R" and nxt == '"' and _is_raw_string_prefix_ok(text, i):
            m = _RAW_STR_START_RE.match(text, i)
            if m:
                delim = m.group(1)
                close_seq = f"){delim}\""
                end = text.find(close_seq, m.end())
                stop = (end + len(close_seq)) if end != -1 else n
                for k in range(i, stop):
                    out.append("\n" if text[k] == "\n" else " ")
                i = stop
                continue
        if ch == '"' and preserve_extern_c and text[i : i + 3] == '"C"' and _preceded_by_extern_keyword(out):
            out.extend(('"', "C", '"'))
            i += 3
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == quote:
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_kotlin_comments_and_strings(text: str) -> str:
    out: List[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        if text[i : i + 3] == '"""':
            out.append(" ")
            i += 3
            while i < n and text[i : i + 3] != '"""':
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 3)
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _jni_encode_name(name: str) -> str:
    encoded: List[str] = []
    for ch in name:
        if ch == ".":
            encoded.append("_")
        elif ch == "_":
            encoded.append("_1")
        elif ch == ";":
            encoded.append("_2")
        elif ch == "[":
            encoded.append("_3")
        elif ch == "$":
            encoded.append("_00024")
        elif ch.isascii() and ch.isalnum():
            encoded.append(ch)
        else:
            encoded.append(f"_0{ord(ch):04x}")
    return "".join(encoded)


def _extract_kotlin_jni_symbols(java_dir: Path) -> Set[str]:
    symbols: Set[str] = set()
    token_re = re.compile(r"->|<=|>=|[A-Za-z_][A-Za-z0-9_]*|[{}()\[\]<>;=]")
    for path in sorted(java_dir.rglob("*.kt")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        pkg_match = re.search(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_.]*)", raw, re.MULTILINE)
        package = pkg_match.group(1) if pkg_match else ""
        cleaned = _strip_kotlin_comments_and_strings(raw)
        tokens = token_re.findall(cleaned)

        class_opens: Dict[int, str] = {}
        for idx, tok in enumerate(tokens):
            if tok not in ("class", "interface", "object"):
                continue
            name: Optional[str] = None
            depth = 0
            for probe in range(idx + 1, len(tokens)):
                pt = tokens[probe]
                if pt in ("(", "[", "<"):
                    depth += 1
                elif pt in (")", "]", ">"):
                    depth = max(0, depth - 1)
                elif pt == "{" and depth == 0:
                    if name is not None:
                        class_opens[probe] = name
                    break
                elif depth == 0 and _IDENT_RE.match(pt) and name is None:
                    if tok == "object" and pt == "companion":
                        continue
                    name = pt
                elif depth == 0 and pt in (";", "="):
                    break

        scopes: List[Optional[str]] = []
        for idx, tok in enumerate(tokens):
            if tok == "{":
                scopes.append(class_opens.get(idx))
            elif tok == "}":
                if scopes:
                    scopes.pop()
            elif tok == "external" and idx + 2 < len(tokens) and tokens[idx + 1] == "fun":
                method = tokens[idx + 2]
                if not _IDENT_RE.match(method):
                    continue
                class_names = [s for s in scopes if s]
                if not class_names:
                    class_names = [path.stem + "Kt"]
                binary_name = "$".join(class_names)
                qualified = f"{package}.{binary_name}" if package else binary_name
                symbols.add(f"Java_{_jni_encode_name(qualified)}_{_jni_encode_name(method)}")
    return symbols


def _extract_cmake_vars(cmake_clean: str, cmake_dir: Path) -> Dict[str, str]:
    # The Android CMakeLists.txt is read in its own source directory.
    vars_map = {
        "CMAKE_CURRENT_LIST_DIR": str(cmake_dir),
        "CMAKE_CURRENT_SOURCE_DIR": str(cmake_dir),
    }
    for match in re.finditer(r"\bset\s*\(\s*([A-Za-z0-9_]+)\s+(\"[^\"]*\"|[^\s)]+)\s*\)", cmake_clean):
        vars_map[match.group(1)] = match.group(2).strip('"')
    return vars_map


def _resolve_cmake_arg(arg: str, cmake_vars: Dict[str, str]) -> str:
    resolved = arg.strip().strip('"')
    for _ in range(4):
        updated = re.sub(
            r"\$\{([A-Za-z0-9_]+)\}",
            lambda m: cmake_vars.get(m.group(1), m.group(0)),
            resolved,
        )
        if updated == resolved:
            break
        resolved = updated
    return resolved


def _extract_cmake_target_sources(
    cmake_clean: str, target_token: str, cmake_vars: Dict[str, str],
) -> List[str]:
    pattern = re.compile(
        r"\badd_library\s*\(\s*" + re.escape(target_token) + r"\s+(?:SHARED|STATIC)\b([^)]*)\)",
        re.DOTALL,
    )
    match = pattern.search(cmake_clean)
    if not match:
        return []
    args = re.findall(r'"[^"]*"|[^\s"]+', match.group(1))
    sources = [_resolve_cmake_arg(arg, cmake_vars) for arg in args]
    return [src for src in sources if src.endswith((".c", ".cc", ".cpp", ".cxx"))]


def _extract_cmake_properties_block(cmake_clean: str, target_token: str) -> str:
    pattern = re.compile(
        r"\bset_target_properties\s*\(\s*" + re.escape(target_token) + r"\s+PROPERTIES\b([^)]*)\)",
        re.DOTALL,
    )
    return "\n".join(m.group(1) for m in pattern.finditer(cmake_clean))


def _extract_cmake_link_options(cmake_clean: str, target_token: str) -> str:
    pattern = re.compile(
        r"\btarget_link_options\s*\(\s*" + re.escape(target_token) + r"\s+([^)]*)\)",
        re.DOTALL,
    )
    return "\n".join(m.group(1) for m in pattern.finditer(cmake_clean))


def _extract_cmake_link_depends(cmake_clean: str, target_token: str) -> List[str]:
    deps: List[str] = []
    pattern = re.compile(
        r"\bset_property\s*\(\s*TARGET\s+"
        + re.escape(target_token)
        + r"\s+(?:APPEND\s+)?PROPERTY\s+LINK_DEPENDS\s+([^)]*)\)",
        re.DOTALL,
    )
    for match in pattern.finditer(cmake_clean):
        deps.extend(tok.strip('"') for tok in match.group(1).split() if tok.strip('"'))
    return deps


def _decl_header_before(safe_code: str, offset: int) -> str:
    """Return the declaration prefix preceding *offset*, bounded by the prior `}` / `;` / `{`."""
    segment = safe_code[max(0, offset - 300) : offset]
    cut = max(segment.rfind("}"), segment.rfind(";"), segment.rfind("{"))
    if cut != -1:
        segment = segment[cut + 1 :]
    return segment


def _has_enclosing_extern_c(safe_code: str, offset: int) -> bool:
    """Return True if *offset* is inside an `extern "C" { ... }` block or preceded by `extern "C"`.

    *safe_code* MUST already have comments and all non-`extern "C"` string/raw-string literals
    stripped so braces or fake `extern "C"` text inside literals cannot affect tracking.
    """
    prefix = _decl_header_before(safe_code, offset)
    if re.search(r'\bextern\s+"C"', prefix):
        return True
    extern_depths: List[int] = []
    depth = 0
    i = 0
    ext_re = re.compile(r'\bextern\s+"C"\s*\{')
    while i < offset:
        ch = safe_code[i]
        if ch == "{":
            depth += 1
            i += 1
        elif ch == "}":
            if extern_depths and extern_depths[-1] == depth:
                extern_depths.pop()
            depth = max(0, depth - 1)
            i += 1
        elif ch == "e" and (i == 0 or not (safe_code[i - 1].isalnum() or safe_code[i - 1] == "_")):
            m = ext_re.match(safe_code, i)
            if m and m.end() <= offset:
                depth += 1
                extern_depths.append(depth)
                i = m.end()
            else:
                i += 1
        else:
            i += 1
    return bool(extern_depths)


def _is_function_definition(code: str, open_paren_end: int) -> bool:
    """Return True if the call/signature starting at *open_paren_end* is followed by a function body `{`."""
    n = len(code)
    limit = min(n, open_paren_end + 2000)
    paren_depth = 1
    pos = open_paren_end
    while pos < limit and paren_depth > 0:
        if code[pos] == "(":
            paren_depth += 1
        elif code[pos] == ")":
            paren_depth -= 1
        pos += 1
    if paren_depth != 0:
        return False
    after_sig = code[pos : min(n, pos + 160)].lstrip()
    # Allow optional trailing specifiers (`noexcept`, `const`, `try`) before `{`.
    after_sig = re.sub(r"^(?:(?:const|noexcept(?:\s*\([^)]*\))?|try)\s+)+", "", after_sig)
    return after_sig.startswith("{")


def _scan_cpp_exports(
    cpp_path: Path,
) -> Tuple[Set[str], Set[str], Set[str], List[str]]:
    """Extract JNI, JNI_On*, and mobi_sd_moe_* definitions and check visibility annotations."""
    raw = cpp_path.read_text(encoding="utf-8", errors="replace")
    no_comments = _strip_c_comments(raw)
    code = _strip_c_string_literals(no_comments, preserve_extern_c=False)
    extern_safe = _strip_c_string_literals(no_comments, preserve_extern_c=True)

    jni_syms: Set[str] = set()
    lifecycle_syms: Set[str] = set()
    sd_moe_syms: Set[str] = set()
    errors: List[str] = []

    has_sd_moe_export_macro = bool(
        re.search(
            r'#\s*define\s+MOBI_SD_MOE_EXPORT\s+__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)',
            no_comments,
        )
    )

    for match in _JAVA_SYM_DEF_RE.finditer(code):
        if not _is_function_definition(code, match.end()):
            continue
        sym = match.group(1)
        jni_syms.add(sym)
        ctx = _decl_header_before(extern_safe, match.start())
        if "JNIEXPORT" not in ctx:
            errors.append(f"{cpp_path.name}: `{sym}` is missing JNIEXPORT")
        if not _has_enclosing_extern_c(extern_safe, match.start()):
            errors.append(f"{cpp_path.name}: `{sym}` is missing extern \"C\"")

    for match in _JNI_LIFECYCLE_DEF_RE.finditer(code):
        if not _is_function_definition(code, match.end()):
            continue
        sym = match.group(1)
        lifecycle_syms.add(sym)
        ctx = _decl_header_before(extern_safe, match.start())
        if "JNIEXPORT" not in ctx:
            errors.append(f"{cpp_path.name}: `{sym}` is missing JNIEXPORT")
        if not _has_enclosing_extern_c(extern_safe, match.start()):
            errors.append(f"{cpp_path.name}: `{sym}` is missing extern \"C\"")

    if cpp_path.name == "moe_sd_provider.cpp":
        for match in _SD_MOE_DEF_RE.finditer(code):
            if not _is_function_definition(code, match.end()):
                continue
            sym = match.group(1)
            sd_moe_syms.add(sym)
            ctx_raw = _decl_header_before(no_comments, match.start())
            ctx_safe = _decl_header_before(extern_safe, match.start())
            has_vis = bool(
                re.search(r'__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)', ctx_raw)
            ) or (has_sd_moe_export_macro and "MOBI_SD_MOE_EXPORT" in ctx_safe)
            if not has_vis:
                errors.append(f"{cpp_path.name}: `{sym}` is missing default visibility export attribute")
            if not _has_enclosing_extern_c(extern_safe, match.start()):
                errors.append(f"{cpp_path.name}: `{sym}` is missing extern \"C\"")

    return jni_syms, lifecycle_syms, sd_moe_syms, errors


def _validate_version_script(map_path: Path, required_patterns: Sequence[str]) -> List[str]:
    """Parse an ELF version script and enforce strict global allowlist + local `*` catch-all."""
    if not map_path.is_file():
        return [f"missing linker version script: {map_path.name}"]
    text = _strip_c_comments(map_path.read_text(encoding="utf-8", errors="replace")).strip()
    outer = re.fullmatch(r"(?:[A-Za-z0-9_.]+\s*)?\{(.*)\}\s*;", text, re.DOTALL)
    if not outer:
        return [f"{map_path.name}: expected a single `{{ global: ... local: *; }};` version script block"]

    body = outer.group(1)
    sections: Dict[str, List[str]] = {}
    errors: List[str] = []
    current_label: Optional[str] = None
    pos = 0
    token_re = re.compile(r"\s*(?:([A-Za-z_][A-Za-z0-9_]*)\s*:|([^;{}\s]+)\s*;)")
    while pos < len(body):
        if body[pos].isspace():
            pos += 1
            continue
        m = token_re.match(body, pos)
        if not m:
            snippet = body[pos : pos + 32].strip()
            errors.append(f"{map_path.name}: unsupported syntax near `{snippet}`")
            break
        label, entry = m.group(1), m.group(2)
        if label is not None:
            if label not in ("global", "local"):
                errors.append(f"{map_path.name}: unexpected section label `{label}:`")
            elif label in sections:
                errors.append(f"{map_path.name}: duplicate `{label}:` section")
            else:
                sections[label] = []
            current_label = label
        else:
            if current_label not in ("global", "local"):
                errors.append(f"{map_path.name}: symbol entry `{entry};` outside `global:`/`local:` section")
            else:
                sections[current_label].append(entry)
        pos = m.end()

    if "global" not in sections:
        errors.append(f"{map_path.name}: missing `global:` section")
    if "local" not in sections:
        errors.append(f"{map_path.name}: missing `local:` section")

    global_entries = sections.get("global", [])
    local_entries = sections.get("local", [])
    allowed_set = set(required_patterns)

    for entry in global_entries:
        if entry not in allowed_set:
            errors.append(
                f"{map_path.name}: disallowed pattern `{entry};` in `global:` section "
                f"(allowed: {sorted(allowed_set)})"
            )
    for pat in required_patterns:
        if pat not in global_entries:
            errors.append(f"{map_path.name}: missing required pattern `{pat};` in `global:` section")
    if "*" not in local_entries:
        errors.append(f"{map_path.name}: missing `local: *;` catch-all to hide non-contract symbols")

    return errors


def derive_repo_export_contracts(
    repo_root: Path,
) -> Tuple[Dict[str, Set[str]], List[str]]:
    """Verify static CMake/visibility/contract config and derive expected export sets."""
    errors: List[str] = []
    cpp_dir = repo_root.resolve() / APP_CPP_REL
    java_dir = repo_root / APP_JAVA_REL
    cmake_path = cpp_dir / "CMakeLists.txt"

    if not cmake_path.is_file():
        return {}, [f"missing {APP_CPP_REL}/CMakeLists.txt"]
    if not java_dir.is_dir():
        return {}, [f"missing {APP_JAVA_REL}"]

    cmake_clean = _strip_cmake_comments(cmake_path.read_text(encoding="utf-8", errors="replace"))
    cmake_vars = _extract_cmake_vars(cmake_clean, cpp_dir)

    # 1. Verify CMake hidden-visibility, --exclude-libs,ALL, and exact version script bindings.
    for target_tok, label, map_name, req_map_pats in (
        ("moe_server_core", "moe_server_core", None, ()),
        ("mobi_cpu_probe", "mobi_cpu_probe", "mobi_cpu_probe.map", ("Java_com_mobiinfer_demo_*", "JNI_On*")),
        (
            "${CMAKE_PROJECT_NAME}",
            "mobiinfer",
            "mobiinfer.map",
            ("Java_com_mobiinfer_demo_*", "JNI_On*", "mobi_sd_moe_*_v1"),
        ),
    ):
        props = _extract_cmake_properties_block(cmake_clean, target_tok)
        for prop, val in (
            ("C_VISIBILITY_PRESET", "hidden"),
            ("CXX_VISIBILITY_PRESET", "hidden"),
            ("VISIBILITY_INLINES_HIDDEN", "ON"),
        ):
            if not re.search(rf"\b{prop}\s+{val}\b", props):
                errors.append(f"CMakeLists.txt: target `{label}` missing `{prop} {val}`")
        if map_name is not None:
            link_opts = _extract_cmake_link_options(cmake_clean, target_tok)
            if "-Wl,--exclude-libs,ALL" not in link_opts:
                errors.append(f"CMakeLists.txt: target `{label}` missing `-Wl,--exclude-libs,ALL`")

            vs_matches = re.findall(r"-Wl,--version-script=([^\s\"')]+)", link_opts)
            if not vs_matches:
                errors.append(f"CMakeLists.txt: target `{label}` missing `-Wl,--version-script=...`")
            else:
                resolved_maps = [Path(_resolve_cmake_arg(arg, cmake_vars)).name for arg in vs_matches]
                if map_name not in resolved_maps or any(name != map_name for name in resolved_maps):
                    errors.append(
                        f"CMakeLists.txt: target `{label}` version-script binds {resolved_maps}, "
                        f"expected `{map_name}`"
                    )

            link_deps = [Path(_resolve_cmake_arg(arg, cmake_vars)).name for arg in _extract_cmake_link_depends(cmake_clean, target_tok)]
            if map_name not in link_deps:
                errors.append(
                    f"CMakeLists.txt: target `{label}` LINK_DEPENDS {link_deps} does not bind `{map_name}`"
                )
            errors.extend(_validate_version_script(cpp_dir / map_name, req_map_pats))

    # 2. Derive JNI + C-ABI expected exports per target from CMake source lists.
    mobiinfer_srcs = _extract_cmake_target_sources(cmake_clean, "${CMAKE_PROJECT_NAME}", cmake_vars)
    probe_srcs = _extract_cmake_target_sources(cmake_clean, "mobi_cpu_probe", cmake_vars)
    if not mobiinfer_srcs:
        errors.append("CMakeLists.txt: could not parse source list for ${CMAKE_PROJECT_NAME}")
    if not probe_srcs:
        errors.append("CMakeLists.txt: could not parse source list for mobi_cpu_probe")

    mobiinfer_jni: Set[str] = set()
    mobiinfer_life: Set[str] = set()
    mobiinfer_sd_moe: Set[str] = set()
    for src in mobiinfer_srcs:
        src_path = cpp_dir / src
        if not src_path.is_file():
            errors.append(f"CMakeLists.txt: missing source file {src}")
            continue
        j, lf, sd, errs = _scan_cpp_exports(src_path)
        mobiinfer_jni.update(j)
        mobiinfer_life.update(lf)
        mobiinfer_sd_moe.update(sd)
        errors.extend(errs)

    probe_jni: Set[str] = set()
    probe_life: Set[str] = set()
    for src in probe_srcs:
        src_path = cpp_dir / src
        if not src_path.is_file():
            errors.append(f"CMakeLists.txt: missing source file {src}")
            continue
        j, lf, _sd, errs = _scan_cpp_exports(src_path)
        probe_jni.update(j)
        probe_life.update(lf)
        errors.extend(errs)

    image_jni_path = cpp_dir / "image_jni.cpp"
    image_jni: Set[str] = set()
    consumer_sd_moe: Set[str] = set()
    if image_jni_path.is_file():
        image_raw = _strip_c_comments(image_jni_path.read_text(encoding="utf-8", errors="replace"))
        consumer_sd_moe.update(_SD_MOE_DLSYM_RE.findall(image_raw))
        j, _lf, _sd, errs = _scan_cpp_exports(image_jni_path)
        image_jni.update(j)
        errors.extend(errs)
    else:
        errors.append(f"missing {APP_CPP_REL}/image_jni.cpp")

    # 3. Cross-check the full set of Kotlin external fun declarations vs C++ JNI exports.
    kotlin_jni = _extract_kotlin_jni_symbols(java_dir)
    overlap_mp = mobiinfer_jni & probe_jni
    if overlap_mp:
        errors.append(f"duplicate JNI symbols across mobiinfer and mobi_cpu_probe: {sorted(overlap_mp)}")
    overlap_mi = mobiinfer_jni & image_jni
    if overlap_mi:
        errors.append(f"duplicate JNI symbols across mobiinfer and imagegen: {sorted(overlap_mi)}")

    all_cpp_jni = mobiinfer_jni | probe_jni | image_jni
    for missing in sorted(kotlin_jni - all_cpp_jni):
        errors.append(f"Kotlin external fun has no C++ JNI export: `{missing}`")
    for extra in sorted(all_cpp_jni - kotlin_jni):
        errors.append(f"C++ JNI export has no Kotlin external fun: `{extra}`")

    # 4. Cross-check libimagegen.so dlsym() consumer set vs moe_sd_provider.cpp producer set.
    if not consumer_sd_moe:
        errors.append("no `mobi_sd_moe_*` dlsym() calls found in image_jni.cpp")
    for missing in sorted(consumer_sd_moe - mobiinfer_sd_moe):
        errors.append(f"image_jni.cpp dlsym(`{missing}`) has no exported definition in moe_sd_provider.cpp")
    for extra in sorted(mobiinfer_sd_moe - consumer_sd_moe):
        errors.append(f"moe_sd_provider.cpp defines `{extra}` not resolved by image_jni.cpp")

    contracts = {
        "mobiinfer": mobiinfer_jni | mobiinfer_life | mobiinfer_sd_moe,
        "mobi_cpu_probe": probe_jni | probe_life,
    }
    return contracts, errors


def validate_so_exports(
    data: bytes,
    expected_symbols: Set[str],
    *,
    label: str = "libmobiinfer.so",
    expected_machine: Optional[int] = None,
) -> Tuple[List[str], dict]:
    """Validate an ELF64 shared library's defined .dynsym table against *expected_symbols*."""
    report, parse_err = parse_elf64_dynsym(data)
    if parse_err is not None or report is None:
        return [f"{label}: {parse_err}"], {}

    errors: List[str] = []
    if expected_machine is not None and report.e_machine != expected_machine:
        errors.append(
            f"{label}: expected ELF machine {expected_machine}, got e_machine={report.e_machine}"
        )

    by_name: Dict[str, List[ElfSymbol]] = collections.defaultdict(list)
    for sym in report.defined:
        by_name[sym.name].append(sym)

    for name in sorted(expected_symbols):
        entries = by_name.get(name)
        if not entries:
            errors.append(f"{label}: missing required export `{name}`")
            continue
        if len(entries) > 1:
            errors.append(f"{label}: duplicate defined dynamic symbol `{name}` ({len(entries)}x)")
        sym = entries[0]
        if sym.bind != STB_GLOBAL or sym.vis != STV_DEFAULT or sym.sym_type != STT_FUNC:
            errors.append(
                f"{label}: contract export `{name}` must be FUNC GLOBAL DEFAULT, "
                f"got {sym.type_name} {sym.bind_name} {sym.vis_name}"
            )

    unexpected = sorted(set(by_name.keys()) - expected_symbols)
    if unexpected:
        preview = ", ".join(unexpected[:10])
        suffix = f" (+{len(unexpected) - 10} more)" if len(unexpected) > 10 else ""
        errors.append(
            f"{label}: {len(unexpected)} unexpected non-contract dynamic symbol(s) exported: "
            f"{preview}{suffix}"
        )

    stats = {
        "label": label,
        "e_machine": report.e_machine,
        "file_bytes": len(data),
        "dynsym_bytes": report.dynsym_bytes,
        "dynstr_bytes": report.dynstr_bytes,
        "gnu_hash_bytes": report.gnu_hash_bytes,
        "defined_count": len(report.defined),
        "undefined_count": len(report.undefined),
        "expected_count": len(expected_symbols),
        "unexpected_count": len(unexpected),
        "defined_symbols": sorted(by_name.keys()),
    }
    return errors, stats


def validate_apk_exports(
    apk_path: Path,
    contracts: Dict[str, Set[str]],
) -> Tuple[List[str], Dict[str, dict]]:
    """Validate arm64-v8a libmobiinfer.so and libmobi_cpu_probe.so inside an APK archive."""
    if not apk_path.is_file():
        return [f"APK not found: {apk_path}"], {}

    errors: List[str] = []
    stats_by_target: Dict[str, dict] = {}
    try:
        zf = zipfile.ZipFile(apk_path, "r")
    except zipfile.BadZipFile as exc:
        return [f"invalid APK/ZIP archive {apk_path}: {exc}"], {}

    with zf:
        entries = {item.filename: item for item in zf.infolist()}
        for target, so_name in TARGET_SO_NAMES.items():
            expected = contracts.get(target)
            if expected is None:
                continue
            zip_member = ABI_PREFIX + so_name
            item = entries.get(zip_member)
            if item is None:
                errors.append(f"APK missing required library: {zip_member}")
                continue
            try:
                raw = zf.read(item)
            except (zipfile.BadZipFile, zlib.error) as exc:
                errors.append(f"{so_name}: failed to read/decompress entry from APK: {exc}")
                continue
            so_errs, so_stats = validate_so_exports(
                raw,
                expected,
                label=so_name,
                expected_machine=EM_AARCH64,
            )
            errors.extend(so_errs)
            stats_by_target[target] = so_stats

    return errors, stats_by_target


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_default = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=repo_default, help="Repository root path")
    parser.add_argument("--check-config", action="store_true", help="Verify static CMake/map/JNI/dlsym config")
    parser.add_argument("--so", type=Path, help="Path to an ELF64 .so file to verify")
    parser.add_argument(
        "--target",
        choices=sorted(TARGET_SO_NAMES.keys()),
        default="mobiinfer",
        help="Contract target when using --so (default: mobiinfer)",
    )
    parser.add_argument(
        "--machine",
        type=int,
        default=None,
        help="Optional required ELF e_machine value when using --so (e.g. 183 for EM_AARCH64)",
    )
    parser.add_argument("--apk", type=Path, help="Path to an Android APK to verify")
    parser.add_argument("--json", action="store_true", help="Print structured JSON summary")
    args = parser.parse_args(argv)

    if not args.check_config and args.so is None and args.apk is None:
        args.check_config = True

    contracts, errors = derive_repo_export_contracts(args.repo_root.resolve())
    summary: dict = {
        "expected_counts": {k: len(v) for k, v in sorted(contracts.items())},
        "targets": {},
    }

    if args.so is not None:
        if not args.so.is_file():
            errors.append(f"shared library not found: {args.so}")
        else:
            so_errs, so_stats = validate_so_exports(
                args.so.read_bytes(),
                contracts.get(args.target, set()),
                label=args.so.name,
                expected_machine=args.machine,
            )
            errors.extend(so_errs)
            summary["targets"][args.target] = so_stats

    if args.apk is not None:
        apk_errs, apk_stats = validate_apk_exports(args.apk, contracts)
        errors.extend(apk_errs)
        summary["targets"].update(apk_stats)

    if args.json:
        summary["ok"] = not errors
        summary["errors"] = errors
        print(json.dumps(summary, indent=2, sort_keys=True))

    if errors:
        print(f"MOBIINFER EXPORTS CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if not args.json:
        parts = [f"{k}={len(v)}" for k, v in sorted(contracts.items())]
        if summary["targets"]:
            tinfo = ", ".join(
                f"{st['label']}({st['defined_count']}/{st['expected_count']}, "
                f"dynsym={st['dynsym_bytes']}B, dynstr={st['dynstr_bytes']}B)"
                for st in summary["targets"].values()
                if st
            )
            print(f"MOBIINFER EXPORTS CHECK PASS: {tinfo}")
        else:
            print(f"MOBIINFER EXPORTS CONFIG PASS: contracts({', '.join(parts)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
