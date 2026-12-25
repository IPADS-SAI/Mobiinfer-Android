#!/usr/bin/env python3
"""Validate packaged native libraries and 16 KB ELF page alignment in an Android APK.

Pure-Python validator with zero external tool dependencies:
  - Verifies required arm64-v8a shared libraries are present and non-empty:
      * lib/arm64-v8a/libmobiinfer.so
      * lib/arm64-v8a/libllama.so
      * When --require-imagegen is set: libimagegen.so & libstable-diffusion.so
  - Parses ELF headers & program headers of every lib/arm64-v8a/*.so:
      * Every AArch64 ELF64 (EM_AARCH64=183) must have >= 1 PT_LOAD segment and
        every PT_LOAD segment must have p_align >= 16384 (0x4000, 16 KB page size).
      * Hexagon DSP skels (libggml-htp-*.so) are validated as ELF32 EM_QDSP6 (164).
"""
from __future__ import annotations

import argparse
import collections
import struct
import sys
import zipfile
import zlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ABI_PREFIX = "lib/arm64-v8a/"
BASE_REQUIRED_LIBS = ("libmobiinfer.so", "libllama.so")
IMAGEGEN_REQUIRED_LIBS = ("libimagegen.so", "libstable-diffusion.so")

ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFCLASS64 = 2
ELFDATA2LSB = 1
ELFDATA2MSB = 2
EM_QDSP6 = 164
EM_AARCH64 = 183
PT_LOAD = 1
DEFAULT_MIN_ALIGN = 16384  # 0x4000 (16 KB)


def parse_elf_info(data: bytes) -> Tuple[Optional[int], Optional[int], List[int], Optional[str]]:
    """Parse ELF class, machine, and PT_LOAD p_align list from raw ELF bytes.

    Returns (ei_class, e_machine, pt_load_aligns, error_message).
    """
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        return None, None, [], "not a valid ELF binary"

    ei_class = data[4]
    ei_data = data[5]
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        return ei_class, None, [], f"invalid ELF endianness byte: {ei_data}"

    e_machine = struct.unpack_from(endian + "H", data, 18)[0]

    if ei_class == ELFCLASS32:
        e_phoff = struct.unpack_from(endian + "I", data, 28)[0]
        e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 42)
        min_phentsize = 32
        align_offset = 28
        align_fmt = "I"
    elif ei_class == ELFCLASS64:
        if len(data) < 64:
            return ei_class, e_machine, [], "truncated ELF64 header"
        e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
        e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 54)
        min_phentsize = 56
        align_offset = 48
        align_fmt = "Q"
    else:
        return ei_class, e_machine, [], f"unsupported ELF class: {ei_class}"

    if e_phnum == 0 or e_phoff == 0:
        return ei_class, e_machine, [], "ELF has no program header table"
    if e_phentsize < min_phentsize:
        return ei_class, e_machine, [], f"unexpected e_phentsize={e_phentsize} (< {min_phentsize})"

    ph_end = e_phoff + e_phnum * e_phentsize
    if ph_end > len(data):
        return ei_class, e_machine, [], f"program header table extends past EOF ({ph_end} > {len(data)})"

    pt_load_aligns: List[int] = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type = struct.unpack_from(endian + "I", data, off)[0]
        if p_type == PT_LOAD:
            p_align = struct.unpack_from(endian + align_fmt, data, off + align_offset)[0]
            pt_load_aligns.append(p_align)

    return ei_class, e_machine, pt_load_aligns, None


def validate_apk_packaging(
    apk_path: Path,
    *,
    require_imagegen: bool = False,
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

    required = list(BASE_REQUIRED_LIBS)
    if require_imagegen:
        required.extend(IMAGEGEN_REQUIRED_LIBS)

    found: collections.Counter[str] = collections.Counter()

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

            if item.file_size == 0:
                errors.append(f"{name}: empty shared library (0 bytes)")
                continue

            try:
                raw = zf.read(item)
            except (zipfile.BadZipFile, zlib.error) as exc:
                errors.append(f"{name}: failed to read/decompress entry from APK: {exc}")
                continue
            ei_class, e_machine, pt_load_aligns, parse_err = parse_elf_info(raw)
            if parse_err is not None:
                errors.append(f"{name}: {parse_err}")
                continue

            if name.startswith("libggml-htp-"):
                if ei_class != ELFCLASS32 or e_machine != EM_QDSP6:
                    errors.append(
                        f"{name}: expected ELF32 Hexagon DSP skel (class={ELFCLASS32}, machine={EM_QDSP6}), "
                        f"got class={ei_class}, machine={e_machine}"
                    )
                else:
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

    for req in required:
        if found[req] == 0:
            errors.append(f"missing required library: {ABI_PREFIX}{req}")
        elif found[req] > 1:
            errors.append(f"duplicate library entry ({found[req]}x): {ABI_PREFIX}{req}")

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
        "--min-align",
        type=int,
        default=DEFAULT_MIN_ALIGN,
        help=f"Minimum required PT_LOAD p_align in bytes (default: {DEFAULT_MIN_ALIGN})",
    )
    args = parser.parse_args(argv)

    errors, stats = validate_apk_packaging(
        args.apk,
        require_imagegen=args.require_imagegen,
        min_align=args.min_align,
    )
    if errors:
        print(f"APK PACKAGING CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"APK PACKAGING CHECK PASS: {args.apk.name} "
        f"(arm64_so={stats['arm64_so_count']}, dsp_skels={stats['dsp_skel_count']}, "
        f"min_align=0x{args.min_align:x})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
