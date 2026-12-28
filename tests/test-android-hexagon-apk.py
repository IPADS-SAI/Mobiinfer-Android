"""Check the arm64 APK after switching HEXAGON_SDK_ROOT on or off.

Build with the SDK first, then unset HEXAGON_SDK_ROOT and rebuild in the
same checkout without deleting staged JNI libraries. Run this check after
each build with the corresponding mode.
"""

import argparse
import zipfile
from pathlib import PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk")
    parser.add_argument("--hexagon", required=True, choices=("on", "off"))
    parser.add_argument("--require-vulkan", action="store_true")
    args = parser.parse_args()
    with zipfile.ZipFile(args.apk) as apk:
        libs = {PurePosixPath(p).name for p in apk.namelist() if p.startswith("lib/arm64-v8a/")}

    required = {"libggml-cpu.so"}
    if args.require_vulkan:
        required.add("libggml-vulkan.so")
    if args.hexagon == "on":
        required.add("libggml-hexagon.so")
        if not any(name.startswith("libggml-htp-v") for name in libs):
            parser.error("Hexagon backend packaged without its DSP skeleton")
    else:
        stale = libs & {"libggml-hexagon.so", "libimagegen.so", "libstable-diffusion.so"}
        stale.update(name for name in libs if name.startswith("libggml-htp-"))
        if stale:
            parser.error(f"unexpected Hexagon artifacts: {sorted(stale)}")
    if required - libs:
        parser.error(f"missing libraries: {sorted(required - libs)}")


if __name__ == "__main__":
    main()
