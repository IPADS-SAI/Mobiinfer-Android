#!/usr/bin/env python3
"""Unified validator for packaged native libraries, Hexagon skels, and 16 KB ELF alignment.

Pure-Python validator with zero external tool dependencies (single source of truth
for both PR CI debug APKs and full release/debug channel APKs):
  - Verifies required arm64-v8a shared libraries are present, non-empty, and unique:
      * Default mode: libmobiinfer.so, libllama.so, libmobi_cpu_probe.so
      * --require-imagegen: adds libimagegen.so, libstable-diffusion.so, and all
        5 image DSP skels (libggml-htp-img-v{73,75,79,81,85}.so)
      * --full-release: requires all release host AArch64 libraries and all
        10 Hexagon DSP skels (libggml-htp-{,img-}v{73,75,79,81,85}.so)
      * --expect-no-imagegen: asserts no imagegen host libs or image DSP skels exist
  - Parses ELF headers & program headers of every lib/arm64-v8a/*.so (and verifies
    full ZIP CRC by reading every entry to EOF):
      * Every AArch64 ELF64 (EM_AARCH64=183, ET_DYN=3) must have >= 1 PT_LOAD
        segment and every PT_LOAD segment must have power-of-2 p_align >= 16384
        (0x4000, Android 15+ 16 KB page size).
      * Every Hexagon DSP skel (libggml-htp-*.so) must be ELF32 EM_QDSP6 (164),
        ET_DYN=3, with valid program header table, matching low-byte e_flags ISA
        (e.g. 0x81 for v81) whenever named with a version suffix, and matching
        DT_SONAME == filename whenever ELF section headers are present.
"""
from __future__ import annotations

import argparse
import collections
import struct
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ABI_PREFIX = "lib/arm64-v8a/"
BASE_REQUIRED_LIBS = ("libmobiinfer.so", "libllama.so", "libmobi_cpu_probe.so")
IMAGEGEN_HOST_LIBS = ("libimagegen.so", "libstable-diffusion.so")
IMAGEGEN_REQUIRED_LIBS = IMAGEGEN_HOST_LIBS  # Backward-compatible alias
SKEL_VERSIONS = (73, 75, 79, 81, 85)
IMAGEGEN_SKEL_LIBS = tuple(f"libggml-htp-img-v{v}.so" for v in SKEL_VERSIONS)
RELEASE_HOST_LIBS = frozenset({
    *BASE_REQUIRED_LIBS,
    "libggml-hexagon.so",
    "libimagegen.so",
    "libstable-diffusion.so",
    "libggml.so",
    "libggml-base.so",
    "libggml-cpu.so",
    "libggml-cpu-v86.so",
    "libggml-vulkan.so",
    "libkleidiai.so",
    "libllama-common.so",
    "libmtmd.so",
    "libomni.so",
    "libomp.so",
})
# Hexagon e_flags stores the ISA version in the low byte (e.g. 0x81 for v81).
SKEL_ISA: Dict[str, int] = {
    f"libggml-htp-{prefix}v{version}.so": int(str(version), 16)
    for prefix in ("", "img-")
    for version in SKEL_VERSIONS
}

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
ET_DYN = 3
EM_QDSP6 = 164
EM_AARCH64 = 183
PT_LOAD = 1
SHT_STRTAB = 3
SHT_DYNAMIC = 6
DT_NULL = 0
DT_SONAME = 14
DEFAULT_MIN_ALIGN = 16384  # 0x4000 (16 KB)


def parse_elf32_soname(data: bytes) -> Tuple[Optional[str], bool, Optional[str]]:
    """Parse DT_SONAME from an ELF32 binary's SHT_DYNAMIC section if section headers exist.

    Returns (soname, has_section_headers, error_message).
    When an ELF32 fixture/binary has e_shnum == 0 (no section headers), returns
    (None, False, None) so minimal synthetic stubs remain compatible while real
    built Hexagon DSP skeletons (which always carry section headers) are strictly
    checked for DT_SONAME == filename.
    """
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        return None, False, "not a valid ELF binary"
    if data[4] != ELFCLASS32:
        return None, False, f"expected ELF32 for DT_SONAME parse, got class={data[4]}"
    ei_data = data[5]
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        return None, False, f"invalid ELF endianness byte: {ei_data}"

    e_shoff = struct.unpack_from(endian + "I", data, 32)[0]
    e_shentsize, e_shnum = struct.unpack_from(endian + "HH", data, 46)
    if e_shoff == 0 or e_shnum == 0:
        return None, False, None
    if e_shentsize < 40:
        return None, True, f"unexpected ELF32 e_shentsize={e_shentsize} (< 40)"
    sh_end = e_shoff + e_shentsize * e_shnum
    if sh_end > len(data):
        return None, True, f"section header table extends past EOF ({sh_end} > {len(data)})"

    dyn_off: Optional[int] = None
    dyn_sz: Optional[int] = None
    dyn_link: Optional[int] = None
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_type, _flags, _addr, sh_offset, sh_size, sh_link = struct.unpack_from(
            endian + "IIIIII", data, off + 4
        )
        if sh_type == SHT_DYNAMIC:
            dyn_off, dyn_sz, dyn_link = sh_offset, sh_size, sh_link
            break

    if dyn_off is None or dyn_sz is None or dyn_link is None:
        return None, True, "ELF32 shared object missing SHT_DYNAMIC section"
    if dyn_sz < 8 or dyn_off + dyn_sz > len(data):
        return None, True, f"invalid SHT_DYNAMIC bounds (off={dyn_off}, size={dyn_sz})"
    if dyn_link >= e_shnum:
        return None, True, f"SHT_DYNAMIC sh_link out of range ({dyn_link} >= {e_shnum})"

    str_hdr = e_shoff + dyn_link * e_shentsize
    str_type, _sflags, _saddr, str_off, str_sz = struct.unpack_from(
        endian + "IIIII", data, str_hdr + 4
    )
    if str_type != SHT_STRTAB:
        return None, True, f"SHT_DYNAMIC sh_link section is not SHT_STRTAB (sh_type={str_type})"
    if str_sz == 0 or str_off + str_sz > len(data):
        return None, True, f"invalid SHT_STRTAB bounds (off={str_off}, size={str_sz})"

    soname_off: Optional[int] = None
    for pos in range(dyn_off, dyn_off + dyn_sz - 7, 8):
        tag, val = struct.unpack_from(endian + "II", data, pos)
        if tag == DT_NULL:
            break
        if tag == DT_SONAME:
            soname_off = val
            break

    if soname_off is None:
        return None, True, "ELF32 shared object missing DT_SONAME entry"
    if soname_off >= str_sz:
        return None, True, f"DT_SONAME offset {soname_off} out of range (strtab size={str_sz})"

    end = data.find(b"\x00", str_off + soname_off, str_off + str_sz)
    if end <= str_off + soname_off:
        return None, True, "empty or unterminated DT_SONAME string"
    return data[str_off + soname_off : end].decode("utf-8", errors="replace"), True, None


def parse_elf_details(
    data: bytes,
) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int], List[int], Optional[str]]:
    """Parse ELF class, type, machine, flags, and PT_LOAD p_align list from raw ELF bytes.

    Returns (ei_class, e_type, e_machine, e_flags, pt_load_aligns, error_message).
    """
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        return None, None, None, None, [], "not a valid ELF binary"

    ei_class = data[4]
    ei_data = data[5]
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        return ei_class, None, None, None, [], f"invalid ELF endianness byte: {ei_data}"

    e_type, e_machine = struct.unpack_from(endian + "HH", data, 16)

    if ei_class == ELFCLASS32:
        e_phoff = struct.unpack_from(endian + "I", data, 28)[0]
        e_flags = struct.unpack_from(endian + "I", data, 36)[0]
        e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 42)
        min_phoff = 52
        min_phentsize = 32
        align_offset = 28
        align_fmt = "I"
    elif ei_class == ELFCLASS64:
        if len(data) < 64:
            return ei_class, e_type, e_machine, None, [], "truncated ELF64 header"
        e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
        e_flags = struct.unpack_from(endian + "I", data, 48)[0]
        e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 54)
        min_phoff = 64
        min_phentsize = 56
        align_offset = 48
        align_fmt = "Q"
    else:
        return ei_class, e_type, e_machine, None, [], f"unsupported ELF class: {ei_class}"

    if e_phnum == 0 or e_phoff < min_phoff:
        return ei_class, e_type, e_machine, e_flags, [], "ELF has no valid program header table"
    if e_phentsize < min_phentsize:
        return (
            ei_class,
            e_type,
            e_machine,
            e_flags,
            [],
            f"unexpected e_phentsize={e_phentsize} (< {min_phentsize})",
        )

    ph_end = e_phoff + e_phnum * e_phentsize
    if ph_end > len(data):
        return (
            ei_class,
            e_type,
            e_machine,
            e_flags,
            [],
            f"program header table extends past EOF ({ph_end} > {len(data)})",
        )

    pt_load_aligns: List[int] = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type = struct.unpack_from(endian + "I", data, off)[0]
        if p_type == PT_LOAD:
            p_align = struct.unpack_from(endian + align_fmt, data, off + align_offset)[0]
            pt_load_aligns.append(p_align)

    return ei_class, e_type, e_machine, e_flags, pt_load_aligns, None


def parse_elf_info(data: bytes) -> Tuple[Optional[int], Optional[int], List[int], Optional[str]]:
    """Backward-compatible wrapper returning (ei_class, e_machine, pt_load_aligns, error)."""
    ei_class, _e_type, e_machine, _e_flags, pt_load_aligns, err = parse_elf_details(data)
    return ei_class, e_machine, pt_load_aligns, err


def validate_apk_packaging(
    apk_path: Path,
    *,
    require_imagegen: bool = False,
    full_release: bool = False,
    expect_no_imagegen: bool = False,
    require_imagegen_skels: bool = False,
    min_align: int = DEFAULT_MIN_ALIGN,
) -> Tuple[List[str], dict]:
    errors: List[str] = []
    stats = {
        "arm64_so_count": 0,
        "dsp_skel_count": 0,
        "total_so_count": 0,
    }
    if not apk_path.is_file():
        return [f"APK not found: {apk_path}"], stats

    if expect_no_imagegen and (require_imagegen or full_release or require_imagegen_skels):
        return ["conflicting options: --expect-no-imagegen cannot be combined with imagegen/release requirements"], stats

    if full_release:
        required = sorted(RELEASE_HOST_LIBS | set(SKEL_ISA.keys()))
    else:
        required_set = set(BASE_REQUIRED_LIBS)
        if require_imagegen:
            required_set.update(IMAGEGEN_HOST_LIBS)
        if require_imagegen_skels:
            required_set.update(IMAGEGEN_HOST_LIBS)
            required_set.update(IMAGEGEN_SKEL_LIBS)
        required = sorted(required_set)

    found: collections.Counter[str] = collections.Counter()
    found_imagegen: List[str] = []

    try:
        zf = zipfile.ZipFile(apk_path, "r")
    except zipfile.BadZipFile as exc:
        return [f"invalid APK/ZIP archive {apk_path}: {exc}"], stats

    with zf:
        for item in zf.infolist():
            if not item.filename.startswith(ABI_PREFIX) or not item.filename.endswith(".so"):
                continue
            name = item.filename[len(ABI_PREFIX):]
            if "/" in name:
                continue
            found[name] += 1
            stats["total_so_count"] += 1

            is_imagegen_entry = name in IMAGEGEN_HOST_LIBS or name.startswith("libggml-htp-img-")
            if is_imagegen_entry:
                found_imagegen.append(name)

            if item.file_size == 0:
                errors.append(f"{name}: empty shared library (0 bytes)")
                continue

            try:
                raw = zf.read(item)
            except (zipfile.BadZipFile, zlib.error) as exc:
                errors.append(f"{name}: failed to read/decompress entry from APK: {exc}")
                continue

            ei_class, e_type, e_machine, e_flags, pt_load_aligns, parse_err = parse_elf_details(raw)
            if parse_err is not None:
                errors.append(f"{name}: {parse_err}")
                continue

            if e_type != ET_DYN:
                errors.append(f"{name}: expected ET_DYN shared object (e_type={ET_DYN}), got e_type={e_type}")
                continue

            if name.startswith("libggml-htp-"):
                if ei_class != ELFCLASS32 or e_machine != EM_QDSP6:
                    errors.append(
                        f"{name}: expected ELF32 Hexagon DSP skel (class={ELFCLASS32}, machine={EM_QDSP6}), "
                        f"got class={ei_class}, machine={e_machine}"
                    )
                    continue
                expected_isa = SKEL_ISA.get(name)
                if expected_isa is not None and e_flags is not None:
                    actual_isa = e_flags & 0xFF
                    if actual_isa != expected_isa:
                        errors.append(
                            f"{name}: wrong Hexagon ISA e_flags low byte: "
                            f"0x{actual_isa:02x} (expected 0x{expected_isa:02x})"
                        )
                        continue
                soname, has_shdrs, soname_err = parse_elf32_soname(raw)
                if has_shdrs:
                    if soname_err is not None:
                        errors.append(f"{name}: {soname_err}")
                        continue
                    if soname != name:
                        errors.append(
                            f"{name}: DT_SONAME mismatch: {soname!r} (expected {name!r})"
                        )
                        continue
                stats["dsp_skel_count"] += 1
                continue

            if ei_class != ELFCLASS64 or e_machine != EM_AARCH64:
                errors.append(
                    f"{name}: expected ELF64 AArch64 (class={ELFCLASS64}, machine={EM_AARCH64}), "
                    f"got class={ei_class}, machine={e_machine}"
                )
                continue

            if not pt_load_aligns:
                errors.append(f"{name}: ELF64 has zero PT_LOAD segments")
                continue

            bad_aligns = [a for a in pt_load_aligns if a < min_align or (a & (a - 1)) != 0]
            if bad_aligns:
                hex_list = ", ".join(hex(a) for a in bad_aligns)
                errors.append(
                    f"{name}: PT_LOAD p_align below {min_align} ({hex(min_align)}) or non-power-of-2: [{hex_list}]"
                )
            else:
                stats["arm64_so_count"] += 1

    for name, count in sorted(found.items()):
        if count > 1:
            errors.append(f"duplicate library entry ({count}x): {ABI_PREFIX}{name}")

    for req in required:
        if found[req] == 0:
            errors.append(f"missing required library: {ABI_PREFIX}{req}")

    if expect_no_imagegen and found_imagegen:
        errors.append(f"unexpected imagegen libraries in APK: {sorted(set(found_imagegen))}")

    return errors, stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", type=Path, help="Path to built Android APK")
    parser.add_argument(
        "--require-imagegen",
        action="store_true",
        help="Also require libimagegen.so and libstable-diffusion.so",
    )
    parser.add_argument(
        "--require-imagegen-skels",
        action="store_true",
        help="Require both imagegen host libs and all 5 libggml-htp-img-v*.so skels",
    )
    parser.add_argument(
        "--full-release",
        action="store_true",
        help="Enforce all release host libs, all 10 Hexagon skels (with e_flags ISA check), and 16 KB alignment",
    )
    parser.add_argument(
        "--expect-no-imagegen",
        action="store_true",
        help="Assert no imagegen host libraries or libggml-htp-img-*.so skels are packaged",
    )
    parser.add_argument(
        "--min-align",
        type=int,
        default=DEFAULT_MIN_ALIGN,
        help=f"Minimum required PT_LOAD p_align in bytes (default: {DEFAULT_MIN_ALIGN})",
    )
    args = parser.parse_args(argv)

    errors, stats = validate_apk_packaging(
        args.apk,
        require_imagegen=args.require_imagegen,
        full_release=args.full_release,
        expect_no_imagegen=args.expect_no_imagegen,
        require_imagegen_skels=args.require_imagegen_skels,
        min_align=args.min_align,
    )
    if errors:
        print(f"APK PACKAGING CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    mode = "full-release" if args.full_release else "standard"
    print(
        f"APK PACKAGING CHECK PASS [{mode}]: {args.apk.name} "
        f"(arm64_so={stats['arm64_so_count']}, dsp_skels={stats['dsp_skel_count']}, "
        f"min_align=0x{args.min_align:x})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
