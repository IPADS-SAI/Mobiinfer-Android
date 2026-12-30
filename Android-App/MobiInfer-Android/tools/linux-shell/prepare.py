#!/usr/bin/env python3
"""Build the native launcher and index the optional arm64 Alpine image."""

import argparse
import posixpath
import re
import shutil
import struct
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

from dependencies import ALPINE, ARCHIVES, PROOT, TALLOC, fetch, mirrors


def valid_path(name):
    if any(p in ("", ".", "..") for p in name.split("/")) or "\\" in name:
        raise ValueError(f"Invalid package path {name!r}")
    return name


def source_manifest(archive):
    """Keep package licenses and the exact aports recipes with the APK."""
    with tarfile.open(archive, "r:gz") as src:
        database = src.extractfile("./lib/apk/db/installed").read().decode()
    lines = [
        f"Termux PRoot {PROOT} (GPL-2.0-or-later), see PRoot-COPYING.txt",
        f"Samba talloc {TALLOC} (LGPL-3.0-or-later), see talloc-LICENSE.txt",
        "https://www.gnu.org/licenses/gpl-3.0.txt",
        "",
        "Build inputs (SHA-256 and URL)",
        *(f"{digest}  {url}" for url, digest in ARCHIVES.values()),
        "",
        f"Alpine Linux {ALPINE} aarch64 packages, licenses and build recipes",
    ]
    for package in database.strip().split("\n\n"):
        fields = dict(
            line.split(":", 1) for line in package.splitlines() if line[:1] in "PVLoc"
        )
        recipe = (
            "https://gitlab.alpinelinux.org/alpine/aports/-/tree/"
            f"{fields['c']}/main/{fields['o']}"
        )
        lines.append(f"{fields['P']} {fields['V']} ({fields['L']}) {recipe}")
    return "\n".join(lines) + "\n"


def write_index(archive, output):
    """Index the authenticated original tar at build time. Android only inflates known byte ranges."""
    seen, links, rows = {}, [], []
    with tarfile.open(archive, "r:gz") as src:
        for item in src:
            if item.name == ".":
                continue
            path = valid_path(item.name.removeprefix("./"))
            if path in seen:
                raise ValueError(f"Duplicate path {path}")
            if item.isdir():
                rows.append(f"dir\t{path}")
                seen[path] = "dir"
            elif item.isfile():
                mode = "bin" if item.mode & 0o111 else "file"
                rows.append(f"{mode}\t{path}\t{item.offset_data}\t{item.size}")
                seen[path] = mode
            elif item.issym():
                base = posixpath.dirname(path)
                target = item.linkname
                if target.startswith("/"):
                    target = posixpath.relpath(target[1:], base or ".")
                valid_path(posixpath.normpath(posixpath.join(base, target)))
                links.append(f"link\t{path}\t{target}")
                seen[path] = "link:" + target
            else:
                raise ValueError(f"Unsupported file in Alpine rootfs: {path}")
    if seen["bin/sh"] != "link:busybox" or seen["bin/busybox"] != "bin":
        raise ValueError("Alpine shell unavailable")
    if "workspace" in seen:
        raise ValueError("The image already has a workspace")
    # Backslashes, embedded tabs and newlines must not change the APK's index structure.
    if any(
        any(c in text for c in "\\\r\n\t") for text in [*seen.keys(), *seen.values()]
    ):
        raise ValueError("Invalid character in Linux package")
    rows.append("dir\tworkspace")
    output.write_bytes(("\n".join(rows + links) + "\n").encode())


def write_metadata(archive, assets):
    origin, digest = ARCHIVES["alpine"]
    first, second = mirrors("alpine")
    properties = (
        f"version=alpine-{ALPINE}-1\n"
        f"bytes={archive.stat().st_size}\n"
        f"sha256={digest}\n"
        f"mirror1={first}\nmirror2={second}\norigin={origin}\n"
    )
    (assets / "image.properties").write_text(properties, encoding="ascii")
    write_index(archive, assets / "image.tsv")
    (assets / "sources.txt").write_text(source_manifest(archive), encoding="utf-8")


def native(ndk, scratch, archives, assets, output):
    (bin_dir,) = (ndk / "toolchains/llvm/prebuilt").glob("*/bin")
    sources = scratch / "src"
    with zipfile.ZipFile(archives["proot"]) as src:
        prefix = f"proot-{PROOT}/"
        for name in src.namelist():
            if name.startswith(prefix + "src/") and not name.endswith("/"):
                dest = scratch / valid_path(name[len(prefix) :])
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(src.read(name))
        (assets / "PRoot-COPYING.txt").write_bytes(src.read(prefix + "COPYING"))
    with tarfile.open(archives["talloc"], "r:gz") as src:
        for name in ("talloc.c", "talloc.h", "LICENSE"):
            dest = (
                assets / "talloc-LICENSE.txt" if name == "LICENSE" else scratch / name
            )
            dest.write_bytes(src.extractfile(f"talloc-{TALLOC}/{name}").read())
    (scratch / "build.h").write_text(
        f'#define VERSION "{PROOT}"\n#define HAVE_PROCESS_VM 1\n#define HAVE_SECCOMP_FILTER 1\n'
    )
    shutil.copyfile(Path(__file__).with_name("replace.h"), scratch / "replace.h")
    repo_root = Path(__file__).resolve().parents[4]
    common = [
        str(bin_dir / "clang"),
        "--target=aarch64-linux-android26",
        "-O2",
        "-D_GNU_SOURCE",
        "-D_FILE_OFFSET_BITS=64",
        "-fdebug-compilation-dir=.",
        f"-ffile-prefix-map={repo_root}=.",
        f"-ffile-prefix-map={scratch.resolve()}=.",
        f"-ffile-prefix-map={ndk.resolve()}=.",
        "-I.",
        "-Isrc",
        "-Wl,-z,max-page-size=16384,-z,noexecstack",
    ]

    def compile_elf(name, *args, build_id="sha1"):
        subprocess.run(
            [*common, f"-Wl,--build-id={build_id}", *args, "-o", name],
            cwd=scratch,
            check=True,
        )
        if not 1024 < (scratch / name).stat().st_size < 4 * 1024 * 1024:
            raise ValueError(f"Invalid ELF size for {name}")

    compile_elf(
        "libmobitalloc.so",
        "-shared",
        "-fPIC",
        "talloc.c",
        "-Wl,-soname,libmobitalloc.so",
    )
    # The kernel starts this loader directly. A static PIE needs no Android
    # interpreter and can be placed independently of the guest mappings.
    loader = "libmobilinux-loader.so"
    compile_elf(
        loader,
        "-fPIE",
        "-ffreestanding",
        "-fno-stack-protector",
        "-nostdlib",
        "-static-pie",
        "-Wl,-e,_start",
        "src/loader/loader.c",
        "src/loader/assembly.S",
        build_id="none",
    )
    lines = subprocess.check_output(
        [str(bin_dir / "llvm-nm"), loader], cwd=scratch, text=True
    )
    symbols = {
        k: int(i, 16)
        for i, _, k in (s.split() for s in lines.splitlines() if len(s.split()) == 3)
    }
    # PRoot adds this offset to the live entry PC, so check the ELF entry
    # against the symbol rather than relying on a fixed load address.
    elf = (scratch / loader).read_bytes()
    if struct.unpack_from("<HHIQ", elf, 16) != (3, 183, 1, symbols["_start"]):
        raise ValueError("Expected an arm64 ET_DYN loader entering at _start")
    headers = subprocess.check_output(
        [str(bin_dir / "llvm-readelf"), "-lrd", loader], cwd=scratch, text=True
    )
    if re.search(r"\b(?:INTERP|NEEDED|R_AARCH64_\w+)\b", headers):
        raise ValueError("The guest loader must run without a dynamic linker")
    # Equivalent to loader/loader-info.awk, without a host gawk dependency.
    offset = symbols["pokedata_workaround"] - symbols["_start"]
    (scratch / "loader-info.c").write_text(
        f"#include <unistd.h>\nconst ssize_t offset_to_pokedata_workaround = {offset};\n"
    )
    objects = (
        (sources / "GNUmakefile")
        .read_text()
        .split("OBJECTS +=", 1)[1]
        .split("\n\n", 1)[0]
    )
    files = [
        "src/" + valid_path(n) + ".c" for n in re.findall(r"([\w./-]+)\.o\b", objects)
    ]
    compile_elf(
        "libmobishell.so",
        "-DARG_MAX=131072",
        '-DPROOT_UNBUNDLE_LOADER="/nonexistent"',
        "-fPIE",
        "-pie",
        *files,
        "loader-info.c",
        "-Wl,-rpath,$ORIGIN",
        "-L.",
        "-lmobitalloc",
    )
    compile_elf(
        "libmobilinux-start.so",
        "-fPIE",
        "-pie",
        str(Path(__file__).with_name("launch.c").resolve()),
    )
    for name in (
        loader,
        "libmobitalloc.so",
        "libmobishell.so",
        "libmobilinux-start.so",
    ):
        shutil.copyfile(scratch / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ndk", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--libs", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Prime the cache for offline Gradle builds.",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--test-assets",
        type=Path,
        help="Only the instrumentation APK gets an offline test fixture.",
    )
    args = parser.parse_args()
    if not (args.fetch_only or args.test_assets) and (
        not args.ndk or not args.assets or not args.libs
    ):
        parser.error("--ndk, --assets and --libs are required to build the shell")
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.test_assets:
        args.test_assets.mkdir(parents=True, exist_ok=True)
        image = fetch("alpine", args.cache, args.offline)
        # Android's asset merger expands .gz files, which changes the verified bytes.
        (args.test_assets / "test-alpine.tar.gz").unlink(missing_ok=True)
        shutil.copyfile(image, args.test_assets / "test-alpine.bin")
        return
    archives = {name: fetch(name, args.cache, args.offline) for name in ARCHIVES}
    if args.fetch_only:
        return
    assets = args.assets / "linux-shell"
    (args.assets / "test-alpine.bin").unlink(missing_ok=True)
    libs = args.libs / "arm64-v8a"
    for dest in (assets, libs):
        dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        native(args.ndk.resolve(), Path(tmp), archives, assets, libs)
    # The signed APK only carries the index and checksums. Remove stale outputs on upgrade.
    for name in ("rootfs.zip", "version.txt"):
        (assets / name).unlink(missing_ok=True)
    write_metadata(archives["alpine"], assets)


if __name__ == "__main__":
    main()
