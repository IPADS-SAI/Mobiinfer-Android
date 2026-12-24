#!/usr/bin/env python3
"""Check the native libraries of the full Android release, independent of build SDKs."""
from __future__ import annotations

import argparse
import struct
import sys
import zipfile
from pathlib import Path

from check_apk_image_libs import (
    ABI_PREFIX, EM_AARCH64, EM_QDSP6, HOST_LIBS, SKEL_VERSIONS, parse_elf_machine,
)

# Full-release runtime, including the shared dependencies of both JNI libraries.
RELEASE_HOST_LIBS = HOST_LIBS | {
    "libmobiinfer.so", "libggml-hexagon.so", "libggml.so", "libggml-base.so",
    "libggml-cpu.so", "libggml-cpu-v86.so", "libggml-vulkan.so", "libkleidiai.so",
    "libllama.so", "libllama-common.so", "libmtmd.so", "libomni.so", "libomp.so",
}
# Hexagon e_flags stores the ISA in the low byte, e.g. 0x81 for v81.
SKEL_ISA = {
    f"libggml-htp-{prefix}v{version}.so": int(str(version), 16)
    for prefix in ("", "img-") for version in SKEL_VERSIONS
}


def check_release_apk(path: Path) -> list[str]:
    errors = []
    missing = RELEASE_HOST_LIBS.union(SKEL_ISA)
    with zipfile.ZipFile(path) as apk:
        for entry in apk.infolist():
            if not entry.filename.startswith(ABI_PREFIX):
                continue
            name = entry.filename[len(ABI_PREFIX):]
            if name not in RELEASE_HOST_LIBS and name not in SKEL_ISA:
                continue
            if name not in missing:
                errors.append(f"duplicate library: {name}")
                continue
            missing.remove(name)
            with apk.open(entry) as src:
                header = src.read(64)
                while src.read(1024 * 1024):  # Read through EOF to verify ZIP CRC.
                    pass
            dsp = name in SKEL_ISA
            elf_class, machine = (1, EM_QDSP6) if dsp else (2, EM_AARCH64)
            if (len(header) < 64 or header[4] != elf_class or header[5] != 1
                    or parse_elf_machine(header) != machine
                    or struct.unpack_from("<H", header, 16)[0] != 3):  # ET_DYN
                errors.append(f"invalid shared library or wrong ABI: {name}")
                continue
            if dsp and header[36] != SKEL_ISA[name]:
                errors.append(f"wrong Hexagon ISA for {name}: 0x{header[36]:02x}")
            # The program header table must fit in the actual packaged file.
            offset = struct.unpack_from("<I" if dsp else "<Q", header, 28 if dsp else 32)[0]
            size, count = struct.unpack_from("<HH", header, 42 if dsp else 54)
            if (offset < (52 if dsp else 64) or size != (32 if dsp else 56)
                    or not count or offset + size * count > entry.file_size):
                errors.append(f"invalid or truncated program header table: {name}")
    return errors + [f"missing {ABI_PREFIX}{name}" for name in sorted(missing)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", type=Path)
    args = parser.parse_args()
    try:
        errors = check_release_apk(args.apk)
    except (OSError, zipfile.BadZipFile) as exc:
        errors = [str(exc)]
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print("OK: full release contains image and chat libraries for all supported Hexagon ISAs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
