#!/usr/bin/env python3
"""Generate and verify MOBIPATCH1 binary delta patches between two signed APKs.

Pure Python 3 stdlib (gzip + hashlib + struct) — matches Android's pure-Kotlin
ApkDeltaPatcher (GZIPInputStream + RandomAccessFile).

Format (inside standard GZIP):
  - 10-byte magic: b"MOBIPATCH1"
  - uint64 big-endian target_size
  - opcode stream terminated by OP_EOF (0x00):
      0x01 (OP_COPY):    uint64 src_offset + uint32 length
      0x02 (OP_LITERAL): uint32 length + <length raw bytes>
"""

import argparse
import gzip
import hashlib
import os
import re
import struct
import sys
import tempfile

MAGIC = b"MOBIPATCH1"
OP_EOF = 0x00
OP_COPY = 0x01
OP_LITERAL = 0x02
MAX_CHUNK = 0x7FFFFFFF
KEY_LEN = 32
# Shift-invariant content-defined anchor (~1 hit per 1 KiB on binary/compressed data
# plus every ZIP local file header, executed in CPython's C regex engine at >500 MB/s).
ANCHOR_RE = re.compile(rb"PK\x03\x04|[\x00-\x1f]\x5a|[\x60-\x7f]\xa5")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def build_index(old_data: bytes, key_len: int = KEY_LEN) -> dict[bytes, list[int]]:
    index: dict[bytes, list[int]] = {}
    limit = len(old_data) - key_len
    if limit < 0:
        return index
    for m in ANCHOR_RE.finditer(old_data):
        off = m.start()
        if off > limit:
            break
        key = old_data[off : off + key_len]
        bucket = index.get(key)
        if bucket is None:
            index[key] = [off]
        elif len(bucket) < 4:
            bucket.append(off)
    return index


def _extend_match(old_mv: memoryview, new_mv: memoryview, old_pos: int, new_pos: int, min_new: int) -> tuple[int, int, int]:
    """Extend a match at (old_pos, new_pos) backward (down to min_new) and forward."""
    old_len = len(old_mv)
    new_len = len(new_mv)

    # Extend backward in 4 KiB chunks first, then byte-by-byte (bounded by min_new and 0).
    o_start = old_pos
    n_start = new_pos
    step = 4096
    while o_start >= step and n_start - step >= min_new and old_mv[o_start - step : o_start] == new_mv[n_start - step : n_start]:
        o_start -= step
        n_start -= step
    while o_start > 0 and n_start > min_new and old_mv[o_start - 1] == new_mv[n_start - 1]:
        o_start -= 1
        n_start -= 1

    # Extend forward in 4 KiB chunks first, then byte-by-byte for speed on large .so files.
    o_end = old_pos
    n_end = new_pos
    while o_end + step <= old_len and n_end + step <= new_len and old_mv[o_end : o_end + step] == new_mv[n_end : n_end + step]:
        o_end += step
        n_end += step
    while o_end < old_len and n_end < new_len and old_mv[o_end] == new_mv[n_end]:
        o_end += 1
        n_end += 1

    return o_start, n_start, n_end - n_start


def generate_ops(old_data: bytes, new_data: bytes, block_size: int = 256) -> list[tuple[int, int, int]]:
    """Return list of (op, arg1, arg2):
    - (OP_COPY, old_offset, length)
    - (OP_LITERAL, new_offset, length)
    """
    old_len = len(old_data)
    new_len = len(new_data)
    min_match = max(KEY_LEN, block_size)
    if old_len < KEY_LEN or new_len < KEY_LEN:
        return [(OP_LITERAL, 0, new_len)] if new_len > 0 else []

    index = build_index(old_data, KEY_LEN)
    if not index:
        return [(OP_LITERAL, 0, new_len)]

    old_mv = memoryview(old_data)
    new_mv = memoryview(new_data)
    limit = new_len - KEY_LEN

    ops: list[tuple[int, int, int]] = []
    lit_start = 0
    pos = 0

    while pos <= limit:
        m = ANCHOR_RE.search(new_data, pos)
        if m is None:
            break
        anchor_pos = m.start()
        if anchor_pos > limit:
            break
        bucket = index.get(new_data[anchor_pos : anchor_pos + KEY_LEN])
        if bucket is None:
            pos = anchor_pos + 1
            continue

        best_o = -1
        best_n = -1
        best_len = 0
        for cand_o in bucket:
            o_s, n_s, m_len = _extend_match(old_mv, new_mv, cand_o, anchor_pos, lit_start)
            if m_len > best_len:
                best_o, best_n, best_len = o_s, n_s, m_len

        if best_len >= min_match:
            if best_n > lit_start:
                ops.append((OP_LITERAL, lit_start, best_n - lit_start))
            ops.append((OP_COPY, best_o, best_len))
            pos = best_n + best_len
            lit_start = pos
        else:
            pos = anchor_pos + 1

    if lit_start < new_len:
        ops.append((OP_LITERAL, lit_start, new_len - lit_start))
    return ops


def write_patch(old_path: str, new_path: str, out_path: str, block_size: int = 256, compresslevel: int = 9) -> dict:
    with open(old_path, "rb") as f:
        old_data = f.read()
    with open(new_path, "rb") as f:
        new_data = f.read()

    ops = generate_ops(old_data, new_data, block_size=block_size)
    copy_bytes = 0
    lit_bytes = 0

    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as raw_out:
            # mtime=0 makes patch output deterministic across builds.
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=compresslevel, mtime=0) as gz:
                gz.write(MAGIC)
                gz.write(struct.pack(">Q", len(new_data)))
                for op, off, length in ops:
                    if op == OP_COPY:
                        copy_bytes += length
                        rem = length
                        cur = off
                        while rem > 0:
                            chunk = min(rem, MAX_CHUNK)
                            gz.write(struct.pack(">BQI", OP_COPY, cur, chunk))
                            cur += chunk
                            rem -= chunk
                    elif op == OP_LITERAL:
                        lit_bytes += length
                        rem = length
                        cur = off
                        while rem > 0:
                            chunk = min(rem, MAX_CHUNK)
                            gz.write(struct.pack(">BI", OP_LITERAL, chunk))
                            gz.write(new_data[cur : cur + chunk])
                            cur += chunk
                            rem -= chunk
                gz.write(struct.pack(">B", OP_EOF))
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {
        "old_size": len(old_data),
        "new_size": len(new_data),
        "patch_size": os.path.getsize(out_path),
        "copy_bytes": copy_bytes,
        "literal_bytes": lit_bytes,
        "old_sha256": hashlib.sha256(old_data).hexdigest(),
        "new_sha256": hashlib.sha256(new_data).hexdigest(),
        "patch_sha256": sha256_file(out_path),
    }


def apply_patch(old_path: str, patch_path: str, out_path: str) -> str:
    h = hashlib.sha256()
    with open(old_path, "rb") as base, gzip.open(patch_path, "rb") as gz, open(out_path, "wb") as out:
        magic = gz.read(len(MAGIC))
        if magic != MAGIC:
            raise ValueError("Invalid patch magic")
        hdr = gz.read(8)
        if len(hdr) != 8:
            raise ValueError("Truncated target size")
        (target_size,) = struct.unpack(">Q", hdr)
        written = 0
        while True:
            b = gz.read(1)
            if not b:
                raise ValueError("Unexpected EOF before OP_EOF")
            op = b[0]
            if op == OP_EOF:
                break
            elif op == OP_COPY:
                raw = gz.read(12)
                if len(raw) != 12:
                    raise ValueError("Truncated OP_COPY")
                src_off, length = struct.unpack(">QI", raw)
                base.seek(src_off)
                data = base.read(length)
                if len(data) != length:
                    raise ValueError("Short read on base APK")
                out.write(data)
                h.update(data)
                written += length
            elif op == OP_LITERAL:
                raw = gz.read(4)
                if len(raw) != 4:
                    raise ValueError("Truncated OP_LITERAL")
                (length,) = struct.unpack(">I", raw)
                data = gz.read(length)
                if len(data) != length:
                    raise ValueError("Short read on patch literal")
                out.write(data)
                h.update(data)
                written += length
            else:
                raise ValueError(f"Unknown opcode {op}")
        if written != target_size:
            raise ValueError(f"Size mismatch: {written} != {target_size}")
        if gz.read(1):
            raise ValueError("Trailing data after OP_EOF")
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description="Create/verify MOBIPATCH1 binary delta patches for OTA APKs")
    p.add_argument("old_apk", help="Path to previous signed APK")
    p.add_argument("new_apk", help="Path to new signed APK")
    p.add_argument("out_patch", help="Output .mpatch file path")
    p.add_argument("--block-size", type=int, default=256, help="Minimum match length in bytes (default: 256)")
    p.add_argument("--verify", action="store_true", help="Reconstruct new APK and verify exact SHA-256")
    args = p.parse_args()

    stats = write_patch(args.old_apk, args.new_apk, args.out_patch, block_size=args.block_size)
    if args.verify:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_out = tmp.name
        try:
            got_sha = apply_patch(args.old_apk, args.out_patch, tmp_out)
            if got_sha != stats["new_sha256"]:
                raise SystemExit(f"VERIFY FAILED: {got_sha} != {stats['new_sha256']}")
        finally:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)

    ratio = (stats["patch_size"] * 100.0 / stats["new_size"]) if stats["new_size"] > 0 else 0.0
    print(
        f"patch ok: {stats['patch_size']} B ({ratio:.2f}% of {stats['new_size']} B; "
        f"copied={stats['copy_bytes']} B, literal={stats['literal_bytes']} B) "
        f"patch_sha256={stats['patch_sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
