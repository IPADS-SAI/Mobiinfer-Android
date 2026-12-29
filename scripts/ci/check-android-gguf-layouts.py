#!/usr/bin/env python3
"""Compare Android's GGUF import layouts with the matching native host build.

Run from the repository root with
    python3 scripts/ci/check-android-gguf-layouts.py build-host/bin/libggml-base.so
"""

import argparse
import ctypes
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="libggml-base built from this checkout")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = root / "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/GgufMetadataReader.kt"
    layouts = {
        int(index): (int(width), int(size))
        for index, width, size in re.findall(r"(\d+)L to Block\((\d+), (\d+)\)", source.read_text(encoding="utf-8"))
    }
    header = (root / "ggml/include/ggml.h").read_text(encoding="utf-8")
    count = int(re.search(r"GGML_TYPE_COUNT\s*=\s*(\d+)", header).group(1))
    lib = ctypes.CDLL(str(args.library.resolve()))
    lib.ggml_blck_size.argtypes = lib.ggml_type_size.argtypes = [ctypes.c_int]
    lib.ggml_blck_size.restype = ctypes.c_int64
    lib.ggml_type_size.restype = ctypes.c_size_t
    expected = {}
    for index in range(count):
        width = lib.ggml_blck_size(index)
        size = lib.ggml_type_size(index)
        if width and size:
            expected[index] = (width, size)
    if layouts != expected:
        for index in sorted(layouts.keys() | expected.keys()):
            if layouts.get(index) != expected.get(index):
                print(f"type {index}: Android {layouts.get(index)}, GGML {expected.get(index)}")
        raise SystemExit("Android GGUF type layouts do not match this GGML build")
    print(f"Android GGUF layouts match GGML ({len(layouts)} supported types, {count - len(layouts)} reserved)")


if __name__ == "__main__":
    main()
