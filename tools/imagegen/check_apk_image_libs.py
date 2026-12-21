#!/usr/bin/env python3
"""Validate imagegen shared libraries inside a built Android APK.

Checks that lib/arm64-v8a/ contains either:
  - all 7 expected imagegen entries (exactly once, non-empty):
      libimagegen.so, libstable-diffusion.so,
      libggml-htp-img-v{73,75,79,81,85}.so
  - or, when --expect-absent is passed, none of those entries.

Also optionally validates ELF magic/machine type (AArch64=183 for host libs,
Hexagon QDSP6=164 for image skels) and non-zero size.
"""
from __future__ import annotations

import argparse
import collections
import struct
import sys
import zipfile
from pathlib import Path

ABI_PREFIX = "lib/arm64-v8a/"
HOST_LIBS = {"libimagegen.so", "libstable-diffusion.so"}
SKEL_VERSIONS = (73, 75, 79, 81, 85)
SKEL_LIBS = {f"libggml-htp-img-v{v}.so" for v in SKEL_VERSIONS}
EXPECTED_LIBS = HOST_LIBS | SKEL_LIBS

ELF_MAGIC = b"\x7fELF"
EM_AARCH64 = 183
EM_QDSP6 = 164


def parse_elf_machine(data: bytes) -> int | None:
    if len(data) < 20 or data[:4] != ELF_MAGIC:
        return None
    ei_data = data[5]
    if ei_data == 1:
        return struct.unpack_from("<H", data, 18)[0]
    if ei_data == 2:
        return struct.unpack_from(">H", data, 18)[0]
    return None


def check_apk(apk_path: Path, *, expect_absent: bool = False, check_elf: bool = True) -> list[str]:
    errors: list[str] = []
    if not apk_path.is_file():
        return [f"APK not found: {apk_path}"]

    found: collections.Counter[str] = collections.Counter()
    with zipfile.ZipFile(apk_path, "r") as zf:
        for item in zf.infolist():
            if not item.filename.startswith(ABI_PREFIX):
                continue
            name = item.filename[len(ABI_PREFIX):]
            if name not in HOST_LIBS and not name.startswith("libggml-htp-img-"):
                continue
            found[name] += 1
            if item.file_size == 0:
                errors.append(f"empty entry: {name}")
                continue
            if check_elf:
                header = zf.read(item)[:64]
                machine = parse_elf_machine(header)
                if machine is None:
                    errors.append(f"not a valid ELF: {name}")
                elif name in HOST_LIBS and machine != EM_AARCH64:
                    errors.append(f"unexpected ELF machine for host lib {name}: {machine} (expected {EM_AARCH64})")
                elif name.startswith("libggml-htp-img-") and machine != EM_QDSP6:
                    errors.append(f"unexpected ELF machine for image skel {name}: {machine} (expected {EM_QDSP6})")

    if expect_absent:
        if found:
            errors.append(f"unexpected image libraries in skipped APK: {dict(found)}")
    else:
        expected_counter = collections.Counter(EXPECTED_LIBS)
        if found != expected_counter:
            errors.append(f"unexpected image libraries: {dict(found)} (expected {sorted(EXPECTED_LIBS)})")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", type=Path, help="Path to APK file")
    parser.add_argument("--expect-absent", action="store_true", help="Assert no imagegen libraries are packaged")
    parser.add_argument("--no-elf-check", action="store_true", help="Skip ELF header/machine verification")
    args = parser.parse_args(argv)

    errors = check_apk(args.apk, expect_absent=args.expect_absent, check_elf=not args.no_elf_check)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if args.expect_absent:
        print("OK: no image libraries packaged")
    else:
        print("OK: two host libraries and five image skels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
