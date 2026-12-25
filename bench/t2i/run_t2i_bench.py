#!/usr/bin/env python3
"""Reproducible Text-to-Image (T2I) performance benchmark for MobiInfer Android.

Benchmarks on-device text-to-image generation (default: 256x256 and 1024x1024)
either by driving the installed MobiInfer Android app over ADB (`--mode app`)
or by calling an OpenAI-compatible `/v1/images/generations` endpoint
(`--mode http`).

Collects:
  - End-to-end wall time
  - Stage breakdown parsed from native/app logs (load, text encoder, DiT
    diffusion total & ms/step, steady-state ms/step, VAE decode)
  - System memory (`MemAvailable` before/after, delta, and in-flight peak delta)
  - Battery temperature before/after
  - Output image integrity (valid PNG/JPEG, exact WxH dimensions, non-blank
    pixel variance check, SHA-256)
  - App crash & Qualcomm CDSP SSR detection from `logcat`

Emits structured JSON (`report.json`) and Markdown (`report.md`) summaries.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
DEFAULT_PACKAGE = "com.mobiinfer.demo"
DEFAULT_MODEL = "sd-moss-image-q4"
DEFAULT_SIZES = "256x256,1024x1024"
DEFAULT_STEPS = 8
DEFAULT_CFG = 1.0
DEFAULT_SEED = 42
DEFAULT_PROMPT = (
    "A sunlit ceramic teapot on a wooden desk beside an open notebook, "
    "natural studio photography"
)
UI_DUMP_DEVICE_PATH = "/sdcard/ui_t2i_bench.xml"
TMP_PUSH_DEVICE_PATH = "/data/local/tmp/t2i_bench_prefs_tmp.xml"


# ---------------------------------------------------------------------------
# Resolution & CLI helpers
# ---------------------------------------------------------------------------

def parse_sizes(spec: str) -> List[Tuple[int, int]]:
    """Parse a comma-separated list of `WxH` resolutions (e.g. `256x256,1024x1024`)."""
    if not spec or not spec.strip():
        raise ValueError("Resolution list (--sizes) must not be empty.")
    sizes: List[Tuple[int, int]] = []
    seen = set()
    for raw in spec.split(","):
        token = raw.strip().lower()
        if not token:
            continue
        m = re.fullmatch(r"(\d+)x(\d+)", token)
        if not m:
            raise ValueError(
                f"Invalid resolution '{raw.strip()}': expected WxH (e.g. 256x256)."
            )
        w, h = int(m.group(1)), int(m.group(2))
        if w <= 0 or h <= 0:
            raise ValueError(f"Resolution must have positive dimensions: {w}x{h}")
        if w % 8 != 0 or h % 8 != 0:
            raise ValueError(
                f"Resolution {w}x{h} dimensions must be multiples of 8."
            )
        pair = (w, h)
        if pair not in seen:
            seen.add(pair)
            sizes.append(pair)
    if not sizes:
        raise ValueError("No valid resolutions parsed from --sizes.")
    return sizes


def size_label(width: int, height: int) -> str:
    return f"{width}x{height}"


# ---------------------------------------------------------------------------
# SharedPreferences XML patching (preserves existing keys)
# ---------------------------------------------------------------------------

def _set_xml_pref(root: ET.Element, tag: str, name: str, value: Any) -> None:
    """Update or append a SharedPreferences `<map>` entry."""
    for child in list(root):
        if child.attrib.get("name") == name:
            root.remove(child)
    if tag == "string":
        el = ET.SubElement(root, "string", {"name": name})
        el.text = str(value)
    else:
        el = ET.SubElement(root, tag, {"name": name, "value": str(value)})


def patch_model_prefs_xml(
    existing_xml: str,
    model_id: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    negative_prompt: str = "",
) -> str:
    """Merge T2I benchmark settings into `model_prefs.xml` without dropping existing keys."""
    if existing_xml and existing_xml.strip().startswith("<"):
        try:
            root = ET.fromstring(existing_xml)
            if root.tag != "map":
                root = ET.Element("map")
        except ET.ParseError:
            root = ET.Element("map")
    else:
        root = ET.Element("map")

    _set_xml_pref(root, "string", "selected_model_id", model_id)
    _set_xml_pref(root, "string", "default_model_applied_id", model_id)
    _set_xml_pref(root, "int", "image_gen_width", int(width))
    _set_xml_pref(root, "int", "image_gen_height", int(height))
    _set_xml_pref(root, "int", "image_gen_steps", int(steps))
    _set_xml_pref(root, "int", f"image_gen_steps.{model_id}", int(steps))
    _set_xml_pref(root, "boolean", f"image_gen_steps.{model_id}.custom", "true")
    cfg_str = f"{float(cfg):.1f}"
    _set_xml_pref(root, "float", "image_gen_cfg", cfg_str)
    _set_xml_pref(root, "float", f"image_gen_cfg.{model_id}", cfg_str)
    _set_xml_pref(root, "boolean", f"image_gen_cfg.{model_id}.custom", "true")
    seed_val = -1 if int(seed) < 0 else (int(seed) & 0xFFFFFFFF)
    _set_xml_pref(root, "long", "image_gen_seed", seed_val)
    _set_xml_pref(root, "string", "image_gen_negative_prompt", negative_prompt)
    # Suppress one-time informational dialogs so unattended UI runs stay deterministic.
    _set_xml_pref(root, "boolean", "legacy_snapdragon_compat_notice_shown", "true")
    _set_xml_pref(root, "boolean", "xiaomi_npu_mmap_notice_shown", "true")

    lines = ["<?xml version='1.0' encoding='utf-8' standalone='yes' ?>", "<map>"]
    for child in root:
        serialized = ET.tostring(child, encoding="unicode")
        lines.append(f"    {serialized}")
    lines.append("</map>")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Pure-stdlib PNG & JPEG verification (format, dimensions, pixel variance, SHA-256)
# ---------------------------------------------------------------------------

def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_png_scanlines(
    raw: bytes,
    width: int,
    height: int,
    bpp: int,
    stride: int,
) -> bytearray:
    """Reconstruct raw PNG pixel bytes from filtered scanlines (filters 0..4)."""
    expected_len = height * (1 + stride)
    if len(raw) < expected_len:
        raise ValueError(
            f"Truncated PNG IDAT stream: got {len(raw)} bytes, need {expected_len}"
        )
    out = bytearray(height * stride)
    prev_row = bytes(stride)
    pos = 0
    for y in range(height):
        flt = raw[pos]
        pos += 1
        row_in = raw[pos : pos + stride]
        pos += stride
        row = bytearray(stride)
        if flt == 0:  # None
            row[:] = row_in
        elif flt == 1:  # Sub
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row_in[i] + left) & 0xFF
        elif flt == 2:  # Up
            for i in range(stride):
                row[i] = (row_in[i] + prev_row[i]) & 0xFF
        elif flt == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                row[i] = (row_in[i] + ((left + up) >> 1)) & 0xFF
        elif flt == 4:  # Paeth
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                row[i] = (row_in[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {flt} at row {y}")
        dst_off = y * stride
        out[dst_off : dst_off + stride] = row
        prev_row = bytes(row)
    return out


def _compute_rgb_stats_from_samples(
    r_vals: Sequence[int],
    g_vals: Sequence[int],
    b_vals: Sequence[int],
) -> Dict[str, Any]:
    """Compute luma mean/std/variance and dynamic range from sampled RGB values."""
    n = len(r_vals)
    if n == 0:
        return {
            "samples": 0,
            "luma_mean": 0.0,
            "luma_std": 0.0,
            "pixel_variance": 0.0,
            "luma_min": 0.0,
            "luma_max": 0.0,
            "dynamic_range": 0.0,
            "channel_means": [0.0, 0.0, 0.0],
            "channel_stds": [0.0, 0.0, 0.0],
        }
    sum_l = 0.0
    sum_l2 = 0.0
    min_l = 255.0
    max_l = 0.0
    sum_c = [0.0, 0.0, 0.0]
    sum_c2 = [0.0, 0.0, 0.0]
    for r, g, b in zip(r_vals, g_vals, b_vals):
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        sum_l += luma
        sum_l2 += luma * luma
        if luma < min_l:
            min_l = luma
        if luma > max_l:
            max_l = luma
        sum_c[0] += r
        sum_c[1] += g
        sum_c[2] += b
        sum_c2[0] += r * r
        sum_c2[1] += g * g
        sum_c2[2] += b * b

    mean_l = sum_l / n
    var_l = max(0.0, (sum_l2 / n) - (mean_l * mean_l))
    std_l = math.sqrt(var_l)
    c_means = [s / n for s in sum_c]
    c_stds = [
        math.sqrt(max(0.0, (s2 / n) - (m * m))) for s2, m in zip(sum_c2, c_means)
    ]
    return {
        "samples": n,
        "luma_mean": round(mean_l, 3),
        "luma_std": round(std_l, 3),
        "pixel_variance": round(var_l, 3),
        "luma_min": round(min_l, 3),
        "luma_max": round(max_l, 3),
        "dynamic_range": round(max_l - min_l, 3),
        "channel_means": [round(m, 3) for m in c_means],
        "channel_stds": [round(s, 3) for s in c_stds],
    }


def _decode_png_stdlib(data: bytes) -> Dict[str, Any]:
    """Validate PNG structure/CRCs and decode pixels using pure Python stdlib."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = interlace = -1
    idat_parts: List[bytes] = []
    palette: Optional[bytes] = None
    saw_ihdr = False
    saw_iend = False

    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_start = pos + 8
        chunk_end = chunk_start + length
        if chunk_end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {chunk_type!r}")
        payload = data[chunk_start:chunk_end]
        expected_crc = struct.unpack(">I", data[chunk_end : chunk_end + 4])[0]
        actual_crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"PNG CRC mismatch in chunk {chunk_type!r}: "
                f"expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )
        pos = chunk_end + 4

        if chunk_type == b"IHDR":
            if length != 13:
                raise ValueError(f"Invalid IHDR length: {length}")
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if comp != 0 or flt != 0:
                raise ValueError(f"Unsupported PNG compression/filter: {comp}/{flt}")
            saw_ihdr = True
        elif chunk_type == b"PLTE":
            palette = payload
        elif chunk_type == b"IDAT":
            idat_parts.append(payload)
        elif chunk_type == b"IEND":
            saw_iend = True
            break

    if not saw_ihdr or not saw_iend or not idat_parts:
        raise ValueError("PNG missing required IHDR, IDAT, or IEND chunks")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions: {width}x{height}")

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map or bit_depth not in (8, 16) or interlace != 0:
        raise ValueError(
            f"Unsupported PNG mode: bit_depth={bit_depth} color_type={color_type} interlace={interlace}"
        )

    channels = channels_map[color_type]
    bytes_per_sample = bit_depth // 8
    bpp = max(1, channels * bytes_per_sample)
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    pixels = _unfilter_png_scanlines(raw, width, height, bpp, stride)

    # Sample up to ~65,536 pixels across a uniform grid for fast, exact-range stats.
    step_y = max(1, height // 256)
    step_x = max(1, width // 256)
    r_vals: List[int] = []
    g_vals: List[int] = []
    b_vals: List[int] = []

    for y in range(0, height, step_y):
        row_off = y * stride
        for x in range(0, width, step_x):
            off = row_off + x * bpp
            if color_type in (2, 6):  # RGB / RGBA
                r = pixels[off]
                g = pixels[off + bytes_per_sample]
                b = pixels[off + 2 * bytes_per_sample]
            elif color_type in (0, 4):  # Gray / Gray+Alpha
                r = g = b = pixels[off]
            elif color_type == 3 and palette is not None:  # Indexed
                idx = pixels[off] * 3
                r = palette[idx] if idx + 2 < len(palette) else 0
                g = palette[idx + 1] if idx + 2 < len(palette) else 0
                b = palette[idx + 2] if idx + 2 < len(palette) else 0
            else:
                r = g = b = 0
            r_vals.append(r)
            g_vals.append(g)
            b_vals.append(b)

    stats = _compute_rgb_stats_from_samples(r_vals, g_vals, b_vals)
    return {
        "format": "PNG",
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "pixel_stats_source": "stdlib_png",
        **stats,
    }


def _parse_jpeg_header(data: bytes) -> Tuple[int, int, int]:
    """Validate JPEG SOI/EOI markers and parse (width, height, components) from SOF."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError("Invalid JPEG SOI marker")
    if b"\xff\xd9" not in data[-64:]:
        raise ValueError("Missing JPEG EOI marker")
    pos = 2
    n = len(data)
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3,
        0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB,
        0xCD, 0xCE, 0xCF,
    }
    while pos < n - 1:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9:  # EOI
            break
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
            continue
        if pos + 2 > n:
            break
        seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
        if seg_len < 2 or pos + seg_len > n:
            raise ValueError("Truncated JPEG segment")
        if marker in sof_markers:
            if seg_len < 8:
                raise ValueError("Invalid JPEG SOF segment")
            height, width, comps = struct.unpack(">HHB", data[pos + 3 : pos + 8])
            return width, height, comps
        pos += seg_len
    raise ValueError("JPEG SOF marker not found")


def _try_decode_pil_stats(data: bytes) -> Optional[Dict[str, Any]]:
    """Fast optional Pillow pixel stats decoder (returns None if Pillow is absent)."""
    try:
        import io
        from PIL import Image  # type: ignore
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            fmt = (im.format or "").upper()
            width, height = im.size
            rgb = im.convert("RGB")
            if max(width, height) > 256:
                rgb = rgb.resize((min(width, 256), min(height, 256)))
            raw = rgb.tobytes()
            r_vals = raw[0::3]
            g_vals = raw[1::3]
            b_vals = raw[2::3]
            stats = _compute_rgb_stats_from_samples(r_vals, g_vals, b_vals)
            return {
                "format": fmt or "UNKNOWN",
                "width": width,
                "height": height,
                "pixel_stats_source": "pillow",
                **stats,
            }
    except Exception:
        return None


def verify_image_bytes(
    data: bytes,
    expected_width: int,
    expected_height: int,
    *,
    allow_pil: bool = True,
    min_luma_std: float = 1.0,
    min_dynamic_range: float = 4.0,
) -> Dict[str, Any]:
    """Verify output PNG/JPEG integrity, exact dimensions, non-blank variance, and SHA-256."""
    sha256_hex = hashlib.sha256(data).hexdigest()
    result: Dict[str, Any] = {
        "valid_format": False,
        "format": "UNKNOWN",
        "width": 0,
        "height": 0,
        "expected_width": expected_width,
        "expected_height": expected_height,
        "dimensions_match": False,
        "non_blank": False,
        "file_size_bytes": len(data),
        "sha256": sha256_hex,
        "luma_mean": 0.0,
        "luma_std": 0.0,
        "pixel_variance": 0.0,
        "luma_min": 0.0,
        "luma_max": 0.0,
        "dynamic_range": 0.0,
        "passed": False,
        "error": None,
    }
    if not data:
        result["error"] = "empty image file"
        return result

    try:
        is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
        is_jpeg = data.startswith(b"\xff\xd8")
        if not is_png and not is_jpeg:
            result["error"] = "unrecognized image magic bytes (expected PNG or JPEG)"
            return result

        info: Optional[Dict[str, Any]] = None
        if is_png:
            # Always validate PNG header/chunk CRCs via stdlib first when small or if Pillow absent.
            if allow_pil:
                # Validate chunk CRCs quickly without full Python unfilter when Pillow is available.
                _validate_png_chunks_only(data)
                info = _try_decode_pil_stats(data)
            if info is None:
                info = _decode_png_stdlib(data)
        else:
            w, h, comps = _parse_jpeg_header(data)
            info = _try_decode_pil_stats(data) if allow_pil else None
            if info is None:
                # Pure-stdlib JPEG fallback: header verified, byte-variance proxy for non-blank check.
                sample = data[max(0, len(data) // 4) : min(len(data), (3 * len(data)) // 4)]
                if sample:
                    mean_b = sum(sample) / len(sample)
                    var_b = sum((b - mean_b) ** 2 for b in sample) / len(sample)
                    std_b = math.sqrt(var_b)
                    dyn_b = float(max(sample) - min(sample))
                else:
                    mean_b = var_b = std_b = dyn_b = 0.0
                info = {
                    "format": "JPEG",
                    "width": w,
                    "height": h,
                    "components": comps,
                    "pixel_stats_source": "stdlib_jpeg_header",
                    "samples": len(sample),
                    "luma_mean": round(mean_b, 3),
                    "luma_std": round(std_b, 3),
                    "pixel_variance": round(var_b, 3),
                    "luma_min": float(min(sample)) if sample else 0.0,
                    "luma_max": float(max(sample)) if sample else 0.0,
                    "dynamic_range": round(dyn_b, 3),
                }

        result.update(info)
        result["valid_format"] = True
        result["dimensions_match"] = (
            int(result["width"]) == int(expected_width)
            and int(result["height"]) == int(expected_height)
        )
        result["non_blank"] = (
            float(result["luma_std"]) > min_luma_std
            and float(result["dynamic_range"]) > min_dynamic_range
        )
        result["passed"] = bool(
            result["valid_format"]
            and result["dimensions_match"]
            and result["non_blank"]
        )
        if not result["passed"]:
            reasons = []
            if not result["dimensions_match"]:
                reasons.append(
                    f"dimension mismatch {result['width']}x{result['height']} != "
                    f"{expected_width}x{expected_height}"
                )
            if not result["non_blank"]:
                reasons.append(
                    f"blank/low-variance image (luma_std={result['luma_std']}, "
                    f"dynamic_range={result['dynamic_range']})"
                )
            result["error"] = "; ".join(reasons)
    except Exception as exc:
        result["error"] = str(exc)
    return result


def _validate_png_chunks_only(data: bytes) -> None:
    """Fast chunk framing + CRC32 validation for PNG files."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    pos = 8
    saw_ihdr = False
    saw_idat = False
    saw_iend = False
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_end = pos + 8 + length
        if chunk_end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {chunk_type!r}")
        payload = data[pos + 8 : chunk_end]
        expected_crc = struct.unpack(">I", data[chunk_end : chunk_end + 4])[0]
        actual_crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"PNG CRC mismatch in {chunk_type!r}")
        if chunk_type == b"IHDR":
            saw_ihdr = True
        elif chunk_type == b"IDAT":
            saw_idat = True
        elif chunk_type == b"IEND":
            saw_iend = True
            break
        pos = chunk_end + 4
    if not (saw_ihdr and saw_idat and saw_iend):
        raise ValueError("PNG missing required IHDR/IDAT/IEND chunks")


def verify_image_file(
    path: Path,
    expected_width: int,
    expected_height: int,
    *,
    allow_pil: bool = True,
) -> Dict[str, Any]:
    if not path.is_file():
        return {
            "valid_format": False,
            "dimensions_match": False,
            "non_blank": False,
            "passed": False,
            "error": f"file not found: {path}",
        }
    return verify_image_bytes(
        path.read_bytes(),
        expected_width=expected_width,
        expected_height=expected_height,
        allow_pil=allow_pil,
    )


# ---------------------------------------------------------------------------
# Pipeline log parser & logcat crash/SSR scanner
# ---------------------------------------------------------------------------

_RE_LOAD_OK = re.compile(r"\[image\]\s+load\s+(OK|FAILED)\s+in\s+(\d+)\s*ms(?:.*?error=(.+))?")
_RE_MODEL_VER = re.compile(r"\[imagegen\]\s+new_sd_ctx\s+done:\s*([^\s@]+)")
_RE_GEN_START = re.compile(
    r"generate start\s+(\d+)x(\d+)\s+steps=(\d+)\s+cfg=([0-9.]+)\s+seed=(-?\d+)"
)
_RE_GEN_CALL = re.compile(
    r"\[imagegen\]\s+generate\((\d+)x(\d+)\s+steps=(\d+)\s+cfg=([0-9.]+)\s+seed=(-?\d+)\)"
)
_RE_COND_DONE_S = re.compile(r"get_learned_condition completed,\s+taking\s+([0-9.]+)s")
_RE_COND_GRAPH_MS = re.compile(r"computing condition graph completed,\s+taking\s+([0-9.]+)\s*ms")
_RE_COND_CACHE_HIT = re.compile(r"conditioning cache hit", re.IGNORECASE)
_RE_SAMPLING_DONE_S = re.compile(r"sampling completed,\s+taking\s+([0-9.]+)s")
_RE_VAE_DONE_S = re.compile(
    r"(?:decode_first_stage|computing vae decode graph)\s+completed,\s+taking\s+([0-9.]+)s"
)
_RE_GEN_TOTAL_S = re.compile(r"generate_image completed in\s+([0-9.]+)s")
_RE_SEG = re.compile(
    r"\[seg\]\s+(\S+)\s+exec=([0-9.]+)ms\s+segs=(\d+)\s+wstart=([0-9.]+)\s+sched=([0-9.]+)"
    r"(?:.*?free=(\d+)MB\s+total=(\d+)MB\s+resident=(\d+)MB)?"
)
_RE_COMPUTE_BUF = re.compile(
    r"(\S+)\s+compute buffer size:\s+([0-9.]+)\s*MB"
)
_RE_GEN_DONE_SEED = re.compile(r"generate done seed=(-?\d+)")
_RE_GEN_FINISHED = re.compile(r"\[imagegen\]\s+generate finished ->\s*(.+?)(?:\s+@\S+)?$")
_RE_HEAP_START = re.compile(r"\[image\]\s+generate start:\s+native heap\s+(\d+)\s*MB")
_RE_HEAP_END = re.compile(r"\[image\]\s+generate end:\s+seed=(-?\d+|null),\s+native heap\s+(\d+)\s*MB")
_RE_JNI_PHASE = re.compile(r"\[image_jni\]\s+(\d+)\s+PHASE\s+(\w+)")
_RE_JNI_GEN_DONE_TS = re.compile(r"\[image_jni\]\s+(\d+)\s+generate done seed=(-?\d+)")


def extract_run_log_slice(full_log: str, marker: str, pid: str = "") -> str:
    """Extract log lines belonging to the current benchmark run.

    Handles `CriticalLog.kt`'s 256 KB / 2000-line rotation:
    1. If `marker` is present in `full_log`, return everything after the last occurrence.
    2. If `marker` was rotated out mid-run, fall back to the last `[image] loading ` or
       `generate start ` block (optionally matching `pid`).
    """
    idx = full_log.rfind(marker)
    if idx != -1:
        nl = full_log.find("\n", idx)
        return full_log[nl + 1 :] if nl != -1 else ""

    # Fallback when CriticalLog rotated away the marker during a very verbose run.
    lines = full_log.splitlines()
    start_idx: Optional[int] = None
    for i, line in enumerate(lines):
        if pid and f" {pid} [image] loading " in line:
            start_idx = i
        elif not pid and "[image] loading " in line:
            start_idx = i
        elif start_idx is None and "generate start " in line:
            start_idx = i
    if start_idx is not None:
        return "\n".join(lines[start_idx:]) + "\n"
    return ""


def parse_pipeline_log(log_text: str) -> Dict[str, Any]:
    """Parse MobiInfer Android `pipeline.log` slice for T2I stage timings & status."""
    out: Dict[str, Any] = {
        "status": "incomplete",
        "error": None,
        "model_version": None,
        "load_ok": None,
        "load_ms": None,
        "config_width": None,
        "config_height": None,
        "config_steps": None,
        "config_cfg": None,
        "config_seed": None,
        "seed_used": None,
        "conditioning_cache_hit": False,
        "text_encode_ms": None,
        "text_encode_wstart_ms": None,
        "text_encode_sched_ms": None,
        "text_encode_segments": None,
        "diffusion_total_ms": None,
        "diffusion_steps": 0,
        "diffusion_ms_per_step": None,
        "diffusion_step1_ms": None,
        "diffusion_step1_wstart_ms": None,
        "diffusion_steady_ms_per_step": None,
        "diffusion_step_exec_ms": [],
        "diffusion_step_sched_ms": [],
        "diffusion_step_wstart_ms": [],
        "diffusion_resident_mb": None,
        "diffusion_compute_buf_mb": None,
        "vae_decode_ms": None,
        "vae_wstart_ms": None,
        "vae_sched_ms": None,
        "vae_tiles": 0,
        "vae_compute_buf_mb": None,
        "native_total_ms": None,
        "native_heap_start_mb": None,
        "native_heap_end_mb": None,
    }

    te_segs_exec: List[float] = []
    dit_exec: List[float] = []
    dit_sched: List[float] = []
    dit_wstart: List[float] = []
    vae_exec: List[float] = []
    vae_wstart: List[float] = []
    vae_sched: List[float] = []
    phase_ts: Dict[str, int] = {}
    done_ts: Optional[int] = None
    in_sampling = False
    in_decoding = False

    for line in log_text.splitlines():
        s = line.strip()
        if not s:
            continue

        m = _RE_LOAD_OK.search(s)
        if m:
            out["load_ok"] = m.group(1) == "OK"
            out["load_ms"] = float(m.group(2))
            if not out["load_ok"]:
                out["status"] = "error"
                out["error"] = (m.group(3) or "model load failed").strip()
            continue

        m = _RE_MODEL_VER.search(s)
        if m:
            out["model_version"] = m.group(1)
            continue

        m = _RE_GEN_START.search(s) or _RE_GEN_CALL.search(s)
        if m:
            out["config_width"] = int(m.group(1))
            out["config_height"] = int(m.group(2))
            out["config_steps"] = int(m.group(3))
            out["config_cfg"] = float(m.group(4))
            out["config_seed"] = int(m.group(5))
            continue

        m = _RE_HEAP_START.search(s)
        if m:
            out["native_heap_start_mb"] = int(m.group(1))
            continue

        m = _RE_HEAP_END.search(s)
        if m:
            if m.group(1) != "null":
                out["seed_used"] = int(m.group(1))
            out["native_heap_end_mb"] = int(m.group(2))
            continue

        m = _RE_JNI_PHASE.search(s)
        if m:
            ts_ms = int(m.group(1))
            phase = m.group(2).lower()
            phase_ts.setdefault(phase, ts_ms)
            if phase == "sampling":
                in_sampling = True
                in_decoding = False
            elif phase == "decoding":
                in_sampling = False
                in_decoding = True
            continue

        if _RE_COND_CACHE_HIT.search(s):
            out["conditioning_cache_hit"] = True
            continue

        m = _RE_COND_DONE_S.search(s)
        if m:
            out["text_encode_ms"] = round(float(m.group(1)) * 1000.0, 2)
            continue

        m = _RE_COND_GRAPH_MS.search(s)
        if m and out["text_encode_ms"] is None:
            out["text_encode_ms"] = round(float(m.group(1)), 2)
            continue

        m = _RE_SAMPLING_DONE_S.search(s)
        if m:
            out["diffusion_total_ms"] = round(float(m.group(1)) * 1000.0, 2)
            in_sampling = False
            continue

        m = _RE_VAE_DONE_S.search(s)
        if m:
            out["vae_decode_ms"] = round(float(m.group(1)) * 1000.0, 2)
            continue

        m = _RE_GEN_TOTAL_S.search(s)
        if m:
            out["native_total_ms"] = round(float(m.group(1)) * 1000.0, 2)
            continue

        m = _RE_COMPUTE_BUF.search(s)
        if m:
            comp_name = m.group(1).lower()
            mb = float(m.group(2))
            if comp_name == "vae":
                out["vae_compute_buf_mb"] = mb
            elif comp_name not in ("qwen3.5", "clip", "t5", "llm"):
                out["diffusion_compute_buf_mb"] = mb
            continue

        m = _RE_SEG.search(s)
        if m:
            mod = m.group(1)
            mod_l = mod.lower()
            exec_ms = float(m.group(2))
            segs = int(m.group(3))
            wstart_ms = float(m.group(4))
            sched_ms = float(m.group(5))
            resident_mb = int(m.group(8)) if m.group(8) is not None else None

            if mod_l == "vae" or in_decoding:
                vae_exec.append(exec_ms)
                vae_wstart.append(wstart_ms)
                vae_sched.append(sched_ms)
            elif mod_l in ("qwen3.5", "clip", "t5", "llm", "conditioner") or (
                not in_sampling and out["text_encode_ms"] is None and not dit_exec
                and ("qwen" in mod_l or "clip" in mod_l or "t5" in mod_l)
            ):
                te_segs_exec.append(exec_ms)
                out["text_encode_wstart_ms"] = round(wstart_ms, 2)
                out["text_encode_sched_ms"] = round(sched_ms, 2)
                out["text_encode_segments"] = segs
            else:
                dit_exec.append(exec_ms)
                dit_sched.append(sched_ms)
                dit_wstart.append(wstart_ms)
                if resident_mb is not None:
                    out["diffusion_resident_mb"] = resident_mb
            continue

        m = _RE_JNI_GEN_DONE_TS.search(s)
        if m:
            done_ts = int(m.group(1))
            out["seed_used"] = int(m.group(2))
            if out["status"] == "incomplete":
                out["status"] = "ok"
            continue

        m = _RE_GEN_DONE_SEED.search(s)
        if m:
            out["seed_used"] = int(m.group(1))
            if out["status"] == "incomplete":
                out["status"] = "ok"
            continue

        m = _RE_GEN_FINISHED.search(s)
        if m:
            outcome = m.group(1).strip()
            if outcome.startswith("ok"):
                out["status"] = "ok"
                ms = re.search(r"seed=(-?\d+)", outcome)
                if ms:
                    out["seed_used"] = int(ms.group(1))
            else:
                out["status"] = "error"
                out["error"] = outcome

    # Finalize derived metrics
    if out["text_encode_ms"] is None:
        if te_segs_exec:
            out["text_encode_ms"] = round(sum(te_segs_exec), 2)
        elif "encoding" in phase_ts and "sampling" in phase_ts:
            out["text_encode_ms"] = float(max(0, phase_ts["sampling"] - phase_ts["encoding"]))

    if dit_exec:
        out["diffusion_step_exec_ms"] = [round(v, 2) for v in dit_exec]
        out["diffusion_step_sched_ms"] = [round(v, 2) for v in dit_sched]
        out["diffusion_step_wstart_ms"] = [round(v, 2) for v in dit_wstart]
        out["diffusion_steps"] = len(dit_exec)
        out["diffusion_step1_ms"] = round(dit_exec[0], 2)
        out["diffusion_step1_wstart_ms"] = round(dit_wstart[0], 2)
        if len(dit_exec) > 1:
            out["diffusion_steady_ms_per_step"] = round(
                statistics.mean(dit_exec[1:]), 2
            )
        else:
            out["diffusion_steady_ms_per_step"] = round(dit_exec[0], 2)
        if out["diffusion_total_ms"] is None:
            out["diffusion_total_ms"] = round(sum(dit_exec), 2)
    elif out["config_steps"]:
        out["diffusion_steps"] = int(out["config_steps"])

    if out["diffusion_total_ms"] is not None and out["diffusion_steps"] > 0:
        out["diffusion_ms_per_step"] = round(
            out["diffusion_total_ms"] / out["diffusion_steps"], 2
        )

    if vae_exec:
        out["vae_tiles"] = len(vae_exec)
        out["vae_wstart_ms"] = round(sum(vae_wstart), 2)
        out["vae_sched_ms"] = round(sum(vae_sched), 2)
        if out["vae_decode_ms"] is None:
            out["vae_decode_ms"] = round(sum(vae_exec), 2)
    elif out["vae_decode_ms"] is None and "decoding" in phase_ts and done_ts is not None:
        out["vae_decode_ms"] = float(max(0, done_ts - phase_ts["decoding"]))

    return out


_CRASH_PATTERNS = (
    re.compile(r"\bFATAL EXCEPTION\b"),
    re.compile(r"\bFatal signal\s+\d+\s+\(SIG(?:SEGV|ABRT|BUS|ILL|FPE)\b"),
    re.compile(r"\bANR in\s+"),
)

_SSR_PATTERNS = (
    re.compile(r"\b(?:cdsp|adsp)_ssr\b", re.IGNORECASE),
    re.compile(r"\bsubsys[-_]restart\b", re.IGNORECASE),
    re.compile(r"\bTLBMISS\b"),
    re.compile(r"\bAEE_ECONNRESET\b"),
    re.compile(r"fastrpc.*(?:crash|ssr|session\s+died|restart)", re.IGNORECASE),
    re.compile(r"\bCDSP\s+(?:SSR|crash|restart)\b", re.IGNORECASE),
)


def scan_logcat_for_errors(
    logcat_text: str,
    package: str = DEFAULT_PACKAGE,
) -> Dict[str, Any]:
    """Scan a logcat window for app crashes and Qualcomm CDSP SSR events."""
    crash_lines: List[str] = []
    ssr_lines: List[str] = []
    for raw in logcat_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if any(p.search(line) for p in _SSR_PATTERNS):
            ssr_lines.append(line[:240])
        if any(p.search(line) for p in _CRASH_PATTERNS):
            # Keep FATAL EXCEPTION / Fatal signal lines (filter ANR to our package if named).
            if "ANR in " in line and package not in line:
                continue
            crash_lines.append(line[:240])
    return {
        "crash_detected": bool(crash_lines),
        "ssr_detected": bool(ssr_lines),
        "crash_lines": crash_lines[:20],
        "ssr_lines": ssr_lines[:20],
    }


# ---------------------------------------------------------------------------
# System metric parsers
# ---------------------------------------------------------------------------

def parse_meminfo_kb(meminfo_text: str) -> Dict[str, Optional[float]]:
    """Parse MemTotal and MemAvailable in MiB from `/proc/meminfo`."""
    total_kb: Optional[int] = None
    avail_kb: Optional[int] = None
    for line in meminfo_text.splitlines():
        m_tot = re.match(r"^MemTotal:\s*(\d+)\s*kB", line)
        if m_tot:
            total_kb = int(m_tot.group(1))
        m_av = re.match(r"^MemAvailable:\s*(\d+)\s*kB", line)
        if m_av:
            avail_kb = int(m_av.group(1))
    return {
        "mem_total_mib": round(total_kb / 1024.0, 2) if total_kb is not None else None,
        "mem_available_mib": round(avail_kb / 1024.0, 2) if avail_kb is not None else None,
    }


def parse_battery_info(dumpsys_text: str) -> Dict[str, Optional[float]]:
    """Parse battery temperature (C) and level (%) from `dumpsys battery`."""
    temp_c: Optional[float] = None
    level: Optional[int] = None
    m_t = re.search(r"temperature:\s*(-?\d+)", dumpsys_text)
    if m_t:
        temp_c = round(int(m_t.group(1)) / 10.0, 1)
    m_l = re.search(r"^\s*level:\s*(\d+)", dumpsys_text, re.MULTILINE)
    if m_l:
        level = int(m_l.group(1))
    return {"temp_c": temp_c, "level_pct": level}


def parse_bounds_center(bounds: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds or "")
    if not m:
        return None
    return (int(m.group(1)) + int(m.group(3))) // 2, (int(m.group(2)) + int(m.group(4))) // 2


def find_ui_node_center(
    xml_text: str,
    *,
    resource_id: Optional[str] = None,
    text_contains: Optional[str] = None,
) -> Optional[Tuple[int, int]]:
    """Find the tap center (x, y) of a matching UI node in uiautomator XML."""
    stripped = xml_text.strip()
    if not stripped.startswith("<?xml") and not stripped.startswith("<hierarchy"):
        return None
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError:
        return None
    for node in root.iter("node"):
        rid = node.attrib.get("resource-id", "")
        txt = node.attrib.get("text", "")
        if resource_id and rid == resource_id:
            return parse_bounds_center(node.attrib.get("bounds", ""))
        if text_contains and text_contains in txt:
            return parse_bounds_center(node.attrib.get("bounds", ""))
    return None


_DISMISS_DIALOG_LABELS: Tuple[str, ...] = (
    "Later",
    "稍后",
    "以后再说",
    "Remind me later",
    "知道了",
    "Got it",
    "Not now",
    "OK",
    "确定",
)


def find_dismiss_dialog_center(xml_text: str, send_id: str) -> Optional[Tuple[int, int]]:
    """Return tap coords for a blocking modal dialog (e.g. OTA update prompt) when btn_send is hidden."""
    if find_ui_node_center(xml_text, resource_id=send_id) is not None:
        return None
    for label in _DISMISS_DIALOG_LABELS:
        pt = find_ui_node_center(xml_text, text_contains=label)
        if pt is not None:
            return pt
    return None


def find_ui_node_text(xml_text: str, resource_id: str) -> Optional[str]:
    stripped = xml_text.strip()
    if not stripped.startswith("<?xml") and not stripped.startswith("<hierarchy"):
        return None
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError:
        return None
    for node in root.iter("node"):
        if node.attrib.get("resource-id", "") == resource_id:
            return node.attrib.get("text", "")
    return None


# ---------------------------------------------------------------------------
# ADB Android App Driver
# ---------------------------------------------------------------------------

class AndroidAppDriver:
    """Drives the installed MobiInfer Android app via ADB (never uninstalls or kills adb server)."""

    def __init__(
        self,
        *,
        adb_port: str = "5037",
        serial: str = "",
        package: str = DEFAULT_PACKAGE,
        transport: str = "auto",
    ) -> None:
        self.adb_port = str(adb_port)
        self.serial = serial
        self.package = package
        self.transport = transport

    def _base_cmd(self) -> List[str]:
        cmd = ["adb", "-P", self.adb_port]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def adb(
        self,
        *args: str,
        check: bool = True,
        timeout: int = 120,
        stdin_text: Optional[str] = None,
    ) -> str:
        res = subprocess.run(
            [*self._base_cmd(), *args],
            input=stdin_text,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        if check and res.returncode != 0:
            msg = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"adb {' '.join(args)} failed (rc={res.returncode}): {msg}")
        return res.stdout

    def adb_bytes(self, *args: str, timeout: int = 120) -> bytes:
        res = subprocess.run(
            [*self._base_cmd(), *args],
            capture_output=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"adb {' '.join(args)} failed (rc={res.returncode}): {err}")
        return res.stdout

    def resolve_transport(self) -> str:
        if self.transport in ("run-as", "su"):
            return self.transport
        # Prefer run-as (rootless debug APK), fall back to su when run-as is unavailable.
        out = self.adb(
            "shell",
            f"run-as {self.package} id >/dev/null 2>&1 && echo RUN_AS_OK || echo NO",
            check=False,
            timeout=15,
        )
        if "RUN_AS_OK" in out:
            self.transport = "run-as"
            return self.transport
        su_out = self.adb(
            "shell",
            "su -c id >/dev/null 2>&1 && echo SU_OK || echo NO",
            check=False,
            timeout=15,
        )
        if "SU_OK" in su_out:
            self.transport = "su"
            return self.transport
        raise RuntimeError(
            f"Neither `run-as {self.package}` nor `su` is available on the target device. "
            "Install a debuggable build or pass --transport su on a rooted device."
        )

    def _app_shell(self, inner_cmd: str, *, check: bool = True, timeout: int = 60, stdin_text: Optional[str] = None) -> str:
        mode = self.resolve_transport()
        if mode == "run-as":
            return self.adb(
                "shell",
                f"run-as {self.package} sh -c {shlex.quote(inner_cmd)}",
                check=check,
                timeout=timeout,
                stdin_text=stdin_text,
            )
        app_root = f"/data/user/0/{self.package}"
        return self.adb(
            "shell",
            f"su -c {shlex.quote(f'cd {app_root} && {inner_cmd}')}",
            check=check,
            timeout=timeout,
            stdin_text=stdin_text,
        )

    def read_app_file(self, rel_path: str) -> str:
        return self._app_shell(f"cat {shlex.quote(rel_path)} 2>/dev/null || true", check=False)

    def write_app_file(self, rel_path: str, content: str) -> None:
        mode = self.resolve_transport()
        if mode == "run-as":
            self._app_shell(
                f"cat > {shlex.quote(rel_path)}",
                check=True,
                timeout=60,
                stdin_text=content,
            )
            return
        full = f"/data/user/0/{self.package}/{rel_path}"
        self.adb("shell", f"cat > {TMP_PUSH_DEVICE_PATH}", stdin_text=content, timeout=60)
        self.adb(
            "shell",
            "su -c "
            + shlex.quote(
                f"UG=$(stat -c %u:%g /data/user/0/{self.package}); "
                f"cp {TMP_PUSH_DEVICE_PATH} {shlex.quote(full)} && "
                f"chown \"$UG\" {shlex.quote(full)} && "
                f"chmod 660 {shlex.quote(full)} && "
                f"rm -f {TMP_PUSH_DEVICE_PATH}"
            ),
            check=True,
            timeout=60,
        )

    def read_app_file_bytes(self, rel_path: str) -> bytes:
        mode = self.resolve_transport()
        if mode == "run-as":
            return self.adb_bytes(
                "exec-out",
                f"run-as {self.package} cat {shlex.quote(rel_path)}",
                timeout=120,
            )
        full = f"/data/user/0/{self.package}/{rel_path}"
        return self.adb_bytes(
            "exec-out",
            f"su -c {shlex.quote(f'cat {shlex.quote(full)}')}",
            timeout=120,
        )

    def list_generated_images(self) -> List[str]:
        out = self._app_shell("ls -1 files/generated_images 2>/dev/null || true", check=False)
        return sorted(line.strip() for line in out.splitlines() if line.strip().endswith((".png", ".jpg", ".jpeg")))

    def prepare_pipeline_log_marker(self, marker: str) -> None:
        """Trim stale pipeline.log entries (>200 lines) to avoid 256 KB rotation mid-run, then append marker."""
        self._app_shell(
            f"mkdir -p files; "
            f"if [ -f files/pipeline.log ]; then "
            f"  tail -n 20 files/pipeline.log > files/pipeline.log.tmp && mv files/pipeline.log.tmp files/pipeline.log; "
            f"fi; "
            f"printf '%s\\n' {shlex.quote(marker)} >> files/pipeline.log",
            check=False,
            timeout=30,
        )

    def read_pipeline_log_full(self) -> str:
        return self._app_shell(
            "cat files/pipeline.log 2>/dev/null || true",
            check=False,
            timeout=60,
        )

    def get_meminfo(self) -> Dict[str, Optional[float]]:
        out = self.adb("shell", "grep -E '^(MemTotal|MemAvailable):' /proc/meminfo", check=False, timeout=15)
        return parse_meminfo_kb(out)

    def get_battery(self) -> Dict[str, Optional[float]]:
        out = self.adb("shell", "dumpsys battery", check=False, timeout=15)
        return parse_battery_info(out)

    def pidof_app(self) -> str:
        return self.adb("shell", f"pidof {self.package} || true", check=False, timeout=15).strip()

    def is_app_resumed(self) -> bool:
        out = self.adb(
            "shell",
            "dumpsys activity activities | grep -E 'topResumedActivity|mResumedActivity' || true",
            check=False,
            timeout=15,
        )
        return self.package in out

    def ensure_screen_awake(self) -> None:
        out = self.adb(
            "shell",
            "dumpsys power | grep -E 'mWakefulness=|Display Power: state=' || true",
            check=False,
            timeout=15,
        )
        if "Awake" not in out or "state=OFF" in out:
            self.adb("shell", "input keyevent KEYCODE_WAKEUP", check=False, timeout=15)
            time.sleep(0.5)
            self.adb("shell", "wm dismiss-keyguard", check=False, timeout=15)
            time.sleep(0.3)

    def graceful_stop_app(self, wait_s: float = 5.0) -> None:
        """Prefer KEYCODE_BACK so Activity.onDestroy() releases native/DMA-BUF cleanly."""
        if not self.pidof_app():
            return
        if not self.is_app_resumed():
            self.adb("shell", f"am start -W -n {self.package}/.MainActivity", check=False, timeout=20)
            time.sleep(0.5)
        if self.is_app_resumed():
            self.adb("shell", "input keyevent KEYCODE_BACK", check=False, timeout=15)
        deadline = time.time() + wait_s
        sent_second = False
        while time.time() < deadline:
            time.sleep(0.4)
            if not self.pidof_app():
                return
            if not self.is_app_resumed():
                time.sleep(1.0)
                break
            if not sent_second and (deadline - time.time()) < (wait_s * 0.6):
                self.adb("shell", "input keyevent KEYCODE_BACK", check=False, timeout=15)
                sent_second = True
        if self.pidof_app():
            self.adb("shell", f"am force-stop {self.package}", check=False, timeout=20)
            time.sleep(0.5)

    def collect_device_info(self) -> Dict[str, Any]:
        props = self.adb(
            "shell",
            "echo MODEL=$(getprop ro.product.model); "
            "echo SOC=$(getprop ro.soc.model); "
            "echo RELEASE=$(getprop ro.build.version.release); "
            "echo SDK=$(getprop ro.build.version.sdk); "
            f"dumpsys package {self.package} | grep -E 'versionName=|versionCode=' | head -n 4",
            check=False,
            timeout=20,
        )
        info: Dict[str, Any] = {
            "transport": self.resolve_transport(),
            "package": self.package,
        }
        for line in props.splitlines():
            s = line.strip()
            if s.startswith("MODEL="):
                info["device_model"] = s.split("=", 1)[1].strip()
            elif s.startswith("SOC="):
                info["soc_model"] = s.split("=", 1)[1].strip()
            elif s.startswith("RELEASE="):
                info["android_release"] = s.split("=", 1)[1].strip()
            elif s.startswith("SDK="):
                info["sdk_int"] = s.split("=", 1)[1].strip()
            elif "versionName=" in s:
                info["app_version_name"] = s.split("versionName=", 1)[1].strip().split()[0]
            elif "versionCode=" in s:
                info["app_version_code"] = s.split("versionCode=", 1)[1].strip().split()[0]
        mem = self.get_meminfo()
        info["mem_total_mib"] = mem["mem_total_mib"]
        return info

    def preflight_check(self, model_id: str) -> None:
        apk_path = self.adb("shell", f"pm path {self.package}", check=False, timeout=15).strip()
        if not apk_path:
            raise RuntimeError(f"Package '{self.package}' is not installed on target device.")
        # Extract base APK directory to confirm libimagegen.so is packaged.
        first_line = apk_path.splitlines()[0].replace("package:", "").strip()
        base_dir = os.path.dirname(first_line)
        libs_out = self.adb(
            "shell",
            f"ls {shlex.quote(base_dir)}/lib/arm64/ 2>/dev/null || true",
            check=False,
            timeout=15,
        )
        if "libimagegen.so" not in libs_out:
            raise RuntimeError(
                f"Installed APK for '{self.package}' does not include libimagegen.so "
                "(likely built with -PskipImageGen=1). Install an imagegen-enabled APK first."
            )
        model_ls = self._app_shell(f"ls -1 files/models/{shlex.quote(model_id)} 2>/dev/null || true", check=False)
        if ".gguf" not in model_ls:
            raise RuntimeError(
                f"Model '{model_id}' not found under files/models/{model_id} on target device."
            )

    def dump_ui_xml(self) -> str:
        self.adb("shell", f"uiautomator dump {UI_DUMP_DEVICE_PATH} >/dev/null 2>&1 || true", check=False, timeout=20)
        return self.adb("shell", f"cat {UI_DUMP_DEVICE_PATH} 2>/dev/null || true", check=False, timeout=15)

    def device_logcat_timestamp(self) -> str:
        return self.adb("shell", 'date "+%m-%d %H:%M:%S.000"', check=False, timeout=15).strip()

    def read_logcat_since(self, since_ts: str) -> str:
        if since_ts:
            return self.adb("logcat", "-d", "-T", since_ts, check=False, timeout=30)
        return self.adb("logcat", "-d", "-t", "500", check=False, timeout=30)

    def launch_with_prompt_and_send(self, prompt: str, launch_timeout_s: float = 25.0) -> Tuple[float, str]:
        """Launch MainActivity with ACTION_SEND plain text and tap btn_send.

        Returns `(wall_start_monotonic, pid_after_launch)`.
        """
        self.ensure_screen_awake()
        cmd = (
            f"am start -W -n {self.package}/.MainActivity "
            f"-a android.intent.action.SEND -t text/plain "
            f"--es android.intent.extra.TEXT {shlex.quote(prompt)}"
        )
        self.adb("shell", cmd, check=True, timeout=30)

        deadline = time.time() + launch_timeout_s
        send_coords: Optional[Tuple[int, int]] = None
        input_has_text = False
        send_id = f"{self.package}:id/btn_send"
        input_id = f"{self.package}:id/et_input"

        while time.time() < deadline:
            xml_text = self.dump_ui_xml()
            if xml_text:
                # Dismiss any unexpected modal dialog (e.g. OTA update / compatibility notice).
                dismiss_pt = find_dismiss_dialog_center(xml_text, send_id)
                if dismiss_pt is not None:
                    self.adb("shell", f"input tap {dismiss_pt[0]} {dismiss_pt[1]}", check=False, timeout=15)
                    time.sleep(0.5)
                    continue
                send_coords = find_ui_node_center(xml_text, resource_id=send_id)
                cur_text = find_ui_node_text(xml_text, input_id) or ""
                if send_coords and (prompt[:16] in cur_text or len(cur_text.strip()) >= min(8, len(prompt))):
                    input_has_text = True
                    break
                if send_coords and not input_has_text:
                    # Fallback: tap input and send ASCII text if ACTION_SEND wasn't applied yet.
                    time.sleep(0.6)
                    xml2 = self.dump_ui_xml()
                    cur2 = find_ui_node_text(xml2, input_id) or ""
                    if prompt[:16] in cur2 or len(cur2.strip()) >= min(8, len(prompt)):
                        input_has_text = True
                        send_coords = find_ui_node_center(xml2, resource_id=send_id) or send_coords
                        break
            time.sleep(0.5)

        if not send_coords:
            raise RuntimeError(f"Could not locate {send_id} in MainActivity UI within {launch_timeout_s}s.")
        if not input_has_text:
            raise RuntimeError(
                f"Prompt text was not populated in {input_id} via ACTION_SEND intent."
            )

        pid = self.pidof_app()
        wall_start = time.monotonic()
        self.adb("shell", f"input tap {send_coords[0]} {send_coords[1]}", check=True, timeout=15)
        return wall_start, pid


# ---------------------------------------------------------------------------
# OpenAI HTTP `/v1/images/generations` runner (optional `--mode http`)
# ---------------------------------------------------------------------------

def run_http_generation(
    *,
    base_url: str,
    model: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    timeout: float,
    out_image_path: Path,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/images/generations"
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "size": f"{width}x{height}",
        "n": 1,
        "response_format": "b64_json",
        "steps": steps,
        "cfg_scale": cfg,
        "seed": seed,
    }
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.monotonic() - t0) * 1000.0

    items = body.get("data") or []
    if not items or not items[0].get("b64_json"):
        raise RuntimeError(f"HTTP /images/generations returned no b64_json data: {body}")
    img_bytes = base64.b64decode(items[0]["b64_json"])
    out_image_path.parent.mkdir(parents=True, exist_ok=True)
    out_image_path.write_bytes(img_bytes)

    timings = body.get("timings") or {}
    parsed = {
        "status": "ok",
        "error": None,
        "load_ms": timings.get("load_ms"),
        "text_encode_ms": timings.get("text_encode_ms"),
        "diffusion_total_ms": timings.get("diffusion_total_ms"),
        "diffusion_steps": timings.get("steps", steps),
        "diffusion_ms_per_step": timings.get("diffusion_ms_per_step"),
        "diffusion_steady_ms_per_step": timings.get("diffusion_steady_ms_per_step"),
        "vae_decode_ms": timings.get("vae_decode_ms"),
        "native_total_ms": timings.get("total_ms"),
        "seed_used": items[0].get("seed", seed),
        "conditioning_cache_hit": False,
    }
    if (
        parsed["diffusion_total_ms"] is not None
        and parsed["diffusion_ms_per_step"] is None
        and parsed["diffusion_steps"]
    ):
        parsed["diffusion_ms_per_step"] = round(
            float(parsed["diffusion_total_ms"]) / int(parsed["diffusion_steps"]), 2
        )
    return {"e2e_wall_ms": round(wall_ms, 2), "parsed": parsed}


# ---------------------------------------------------------------------------
# Summary aggregation & Markdown report generation
# ---------------------------------------------------------------------------

def _metric_stats(values: Sequence[Optional[float]]) -> Optional[Dict[str, float]]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return {
        "median": round(statistics.median(clean), 2),
        "mean": round(statistics.mean(clean), 2),
        "min": round(min(clean), 2),
        "max": round(max(clean), 2),
    }


def aggregate_runs_by_size(
    sizes: Sequence[Tuple[int, int]],
    runs: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate measured (non-warmup) run records per resolution."""
    summary: Dict[str, Dict[str, Any]] = {}
    for w, h in sizes:
        label = size_label(w, h)
        matched = [r for r in runs if r.get("size") == label and not r.get("warmup")]
        ok_runs = [r for r in matched if r.get("passed")]
        summary[label] = {
            "width": w,
            "height": h,
            "measured_runs": len(matched),
            "passed_runs": len(ok_runs),
            "e2e_wall_ms": _metric_stats([r.get("e2e_wall_ms") for r in matched]),
            "native_total_ms": _metric_stats([r.get("stages", {}).get("native_total_ms") for r in matched]),
            "load_ms": _metric_stats([r.get("stages", {}).get("load_ms") for r in matched]),
            "text_encode_ms": _metric_stats([r.get("stages", {}).get("text_encode_ms") for r in matched]),
            "diffusion_total_ms": _metric_stats([r.get("stages", {}).get("diffusion_total_ms") for r in matched]),
            "diffusion_ms_per_step": _metric_stats([r.get("stages", {}).get("diffusion_ms_per_step") for r in matched]),
            "diffusion_steady_ms_per_step": _metric_stats(
                [r.get("stages", {}).get("diffusion_steady_ms_per_step") for r in matched]
            ),
            "vae_decode_ms": _metric_stats([r.get("stages", {}).get("vae_decode_ms") for r in matched]),
            "mem_before_mib": _metric_stats([r.get("memory", {}).get("before_mib") for r in matched]),
            "mem_after_mib": _metric_stats([r.get("memory", {}).get("after_mib") for r in matched]),
            "delta_mem_available_mib": _metric_stats(
                [r.get("memory", {}).get("delta_mem_available_mib") for r in matched]
            ),
            "peak_mem_delta_mib": _metric_stats(
                [r.get("memory", {}).get("peak_mem_delta_mib") for r in matched]
            ),
            "temp_before_c": _metric_stats([r.get("battery", {}).get("temp_before_c") for r in matched]),
            "temp_after_c": _metric_stats([r.get("battery", {}).get("temp_after_c") for r in matched]),
            "images_verified": sum(1 for r in matched if r.get("image", {}).get("passed")),
            "zero_ssr": all(not r.get("health", {}).get("ssr_detected", False) for r in matched),
            "zero_crash": all(not r.get("health", {}).get("crash_detected", False) for r in matched),
            "passed": bool(matched) and len(ok_runs) == len(matched),
        }
    return summary


def _fmt_ms(stat: Optional[Dict[str, float]], as_sec: bool = False) -> str:
    if not stat or stat.get("median") is None:
        return "—"
    v = stat["median"]
    return f"{v / 1000.0:.2f} s" if as_sec else f"{v:.1f} ms"


def _fmt_val(stat: Optional[Dict[str, float]], unit: str = "", digits: int = 1) -> str:
    if not stat or stat.get("median") is None:
        return "—"
    return f"{stat['median']:.{digits}f}{unit}"


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a concise human-readable Markdown summary table from a JSON report."""
    cfg = report.get("config", {})
    dev = report.get("device", {})
    lines: List[str] = [
        "# MobiInfer Text-to-Image (T2I) Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{report.get('timestamp_utc', 'unknown')}`",
        f"- **Mode:** `{report.get('mode', 'app')}`"
        + (" *(dry-run)*" if report.get("dry_run") else ""),
        f"- **Model:** `{cfg.get('model', 'unknown')}` | **Steps:** `{cfg.get('steps')}` | "
        f"**CFG:** `{cfg.get('cfg')}` | **Seed:** `{cfg.get('seed')}`",
        f"- **Resolutions:** `{', '.join(cfg.get('sizes', []))}` | "
        f"**Runs:** `{cfg.get('runs')}` measured (`{cfg.get('warmup')}` warmup)",
    ]
    if dev:
        dev_str = (
            f"{dev.get('device_model', 'unknown')} / {dev.get('soc_model', 'unknown')} "
            f"(Android {dev.get('android_release', '?')}, SDK {dev.get('sdk_int', '?')}, "
            f"RAM {dev.get('mem_total_mib', '?')} MiB, app {dev.get('app_version_name', '?')})"
        )
        lines.append(f"- **Device:** {dev_str}")
    lines.append(f"- **Prompt:** `{cfg.get('prompt', '')}`")
    lines.append(f"- **Overall Status:** `{'PASS' if report.get('overall_passed') else ('DRY_RUN' if report.get('dry_run') else 'FAIL')}`")
    lines.append("")

    summary = report.get("summary_by_size", {})
    if summary:
        lines.extend([
            "## Summary by Resolution (Median of Measured Runs)",
            "",
            "| Resolution | E2E Wall | Load | Text Encode | DiT Total | DiT ms/step (Avg / Steady) | VAE Decode | ΔMemAvail | Peak ΔMem | Batt Temp | Image Verify | Health |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for label, s in summary.items():
            dit_avg = _fmt_ms(s.get("diffusion_ms_per_step"))
            dit_steady = _fmt_ms(s.get("diffusion_steady_ms_per_step"))
            dit_col = f"{dit_avg} / {dit_steady}" if dit_steady != "—" else dit_avg
            t_b = _fmt_val(s.get("temp_before_c"), "°C", 1)
            t_a = _fmt_val(s.get("temp_after_c"), "°C", 1)
            temp_col = f"{t_b} → {t_a}" if t_b != "—" else "—"
            img_col = f"{s.get('images_verified', 0)}/{s.get('measured_runs', 0)} OK"
            health_col = "0 SSR / 0 crash" if (s.get("zero_ssr") and s.get("zero_crash")) else "ERROR"
            lines.append(
                f"| `{label}` | {_fmt_ms(s.get('e2e_wall_ms'), True)} | "
                f"{_fmt_ms(s.get('load_ms'), True)} | {_fmt_ms(s.get('text_encode_ms'), True)} | "
                f"{_fmt_ms(s.get('diffusion_total_ms'), True)} | {dit_col} | "
                f"{_fmt_ms(s.get('vae_decode_ms'), True)} | "
                f"{_fmt_val(s.get('delta_mem_available_mib'), ' MiB', 0)} | "
                f"{_fmt_val(s.get('peak_mem_delta_mib'), ' MiB', 0)} | "
                f"{temp_col} | {img_col} | {health_col} |"
            )
        lines.append("")

    runs = report.get("runs", [])
    if runs:
        lines.extend([
            "## Per-Run Details",
            "",
            "| Run | Size | Warmup | E2E Wall | Load | TE | DiT Total | Step1 / Steady | VAE | Image (WxH, std, SHA-256) | Status |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for r in runs:
            st = r.get("stages", {})
            im = r.get("image", {})
            e2e = f"{r['e2e_wall_ms'] / 1000.0:.2f} s" if r.get("e2e_wall_ms") is not None else "—"
            load_s = f"{st['load_ms'] / 1000.0:.2f} s" if st.get("load_ms") is not None else "—"
            te_s = f"{st['text_encode_ms'] / 1000.0:.2f} s" if st.get("text_encode_ms") is not None else "—"
            dit_s = f"{st['diffusion_total_ms'] / 1000.0:.2f} s" if st.get("diffusion_total_ms") is not None else "—"
            s1 = f"{st['diffusion_step1_ms']:.0f}" if st.get("diffusion_step1_ms") is not None else "—"
            ss = f"{st['diffusion_steady_ms_per_step']:.0f}" if st.get("diffusion_steady_ms_per_step") is not None else "—"
            vae_s = f"{st['vae_decode_ms'] / 1000.0:.2f} s" if st.get("vae_decode_ms") is not None else "—"
            sha_short = (im.get("sha256") or "")[:12]
            img_desc = (
                f"`{im.get('width', 0)}x{im.get('height', 0)}` std={im.get('luma_std', 0):.1f} `{sha_short}`"
                if im.get("valid_format")
                else f"FAIL ({im.get('error', 'missing')})"
            )
            status = "PASS" if r.get("passed") else f"FAIL ({r.get('error') or st.get('error') or 'check'})"
            lines.append(
                f"| `{r.get('run_id')}` | `{r.get('size')}` | `{'yes' if r.get('warmup') else 'no'}` | "
                f"{e2e} | {load_s} | {te_s} | {dit_s} | {s1} / {ss} ms | {vae_s} | {img_desc} | {status} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Benchmark execution
# ---------------------------------------------------------------------------

def execute_app_run(
    driver: AndroidAppDriver,
    *,
    run_id: str,
    model_id: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    prompt: str,
    negative_prompt: str,
    original_prefs_xml: str,
    reuse_context: bool,
    same_size_as_prev: bool,
    timeout_s: float,
    max_temp_c: float,
    min_avail_gb: float,
    out_dir: Path,
    warmup: bool,
) -> Dict[str, Any]:
    """Execute one Android app T2I benchmark run and return a structured record."""
    label = size_label(width, height)
    record: Dict[str, Any] = {
        "run_id": run_id,
        "size": label,
        "width": width,
        "height": height,
        "warmup": warmup,
        "seed_requested": seed,
        "e2e_wall_ms": None,
        "stages": {},
        "memory": {},
        "battery": {},
        "image": {},
        "health": {"crash_detected": False, "ssr_detected": False, "crash_lines": [], "ssr_lines": []},
        "artifacts": {},
        "passed": False,
        "error": None,
    }

    if not (reuse_context and same_size_as_prev and driver.pidof_app()):
        driver.graceful_stop_app()
        patched = patch_model_prefs_xml(
            existing_xml=original_prefs_xml,
            model_id=model_id,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            negative_prompt=negative_prompt,
        )
        driver.write_app_file("shared_prefs/model_prefs.xml", patched)

    mem_before = driver.get_meminfo()
    batt_before = driver.get_battery()
    avail_mib = mem_before.get("mem_available_mib")
    if avail_mib is not None and (avail_mib / 1024.0) < min_avail_gb:
        raise RuntimeError(
            f"Pre-flight MemAvailable too low: {avail_mib / 1024.0:.2f} GiB < {min_avail_gb:.2f} GiB"
        )
    temp_b = batt_before.get("temp_c")
    if temp_b is not None and temp_b > max_temp_c:
        raise RuntimeError(
            f"Pre-flight battery temperature too high: {temp_b:.1f} C > {max_temp_c:.1f} C"
        )

    marker = f"=== T2I_BENCH_RUN_START {run_id}_{label}_{int(time.time() * 1000)} ==="
    driver.prepare_pipeline_log_marker(marker)
    pre_images = set(driver.list_generated_images())
    logcat_ts = driver.device_logcat_timestamp()

    wall_start, pid_before = driver.launch_with_prompt_and_send(prompt)

    min_mem_mib = avail_mib
    parsed: Dict[str, Any] = {}
    log_slice = ""
    deadline = wall_start + timeout_s
    last_mem_sample = 0.0

    while True:
        now = time.monotonic()
        if now - last_mem_sample >= 1.0:
            cur_mem = driver.get_meminfo().get("mem_available_mib")
            if cur_mem is not None and (min_mem_mib is None or cur_mem < min_mem_mib):
                min_mem_mib = cur_mem
            last_mem_sample = now

        full_log = driver.read_pipeline_log_full()
        log_slice = extract_run_log_slice(full_log, marker, pid=pid_before)
        parsed = parse_pipeline_log(log_slice)
        if parsed["status"] in ("ok", "error"):
            break

        cur_pid = driver.pidof_app()
        if not cur_pid:
            parsed["status"] = "error"
            parsed["error"] = "app process exited unexpectedly during generation"
            break

        if now >= deadline:
            parsed["status"] = "error"
            parsed["error"] = f"timed out after {timeout_s:.0f}s"
            break
        time.sleep(1.0)

    wall_end = time.monotonic()
    e2e_wall_ms = round((wall_end - wall_start) * 1000.0, 2)
    mem_after = driver.get_meminfo()
    batt_after = driver.get_battery()
    pid_after = driver.pidof_app()

    # Final memory & delta calculations
    after_mib = mem_after.get("mem_available_mib")
    if after_mib is not None and (min_mem_mib is None or after_mib < min_mem_mib):
        min_mem_mib = after_mib
    delta_mem = (
        round(avail_mib - after_mib, 2)
        if (avail_mib is not None and after_mib is not None)
        else None
    )
    peak_delta_mem = (
        round(avail_mib - min_mem_mib, 2)
        if (avail_mib is not None and min_mem_mib is not None)
        else None
    )

    # Save log slice
    log_path = out_dir / "logs" / f"{run_id}_{label}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log_slice, encoding="utf-8")

    # Scan logcat for crashes & CDSP SSR
    logcat_text = driver.read_logcat_since(logcat_ts)
    health = scan_logcat_for_errors(logcat_text, package=driver.package)
    if pid_before and pid_after and pid_before != pid_after:
        health["crash_detected"] = True
        health["crash_lines"].append(f"app PID changed mid-run ({pid_before} -> {pid_after})")
    elif not pid_after:
        health["crash_detected"] = True
        health["crash_lines"].append("app process not running after generation")

    # Locate, pull, and verify output image
    post_images = driver.list_generated_images()
    new_images = [name for name in post_images if name not in pre_images]
    image_result: Dict[str, Any]
    pulled_path: Optional[Path] = None
    if new_images:
        chosen = new_images[-1]
        pulled_path = out_dir / "images" / f"{run_id}_{label}_{chosen}"
        pulled_path.parent.mkdir(parents=True, exist_ok=True)
        img_bytes = driver.read_app_file_bytes(f"files/generated_images/{chosen}")
        pulled_path.write_bytes(img_bytes)
        image_result = verify_image_bytes(
            img_bytes,
            expected_width=width,
            expected_height=height,
        )
        image_result["device_filename"] = chosen
    else:
        image_result = {
            "valid_format": False,
            "dimensions_match": False,
            "non_blank": False,
            "passed": False,
            "error": "no new image file created under files/generated_images/",
        }

    record["e2e_wall_ms"] = e2e_wall_ms
    record["stages"] = parsed
    record["memory"] = {
        "before_mib": avail_mib,
        "after_mib": after_mib,
        "min_available_mib": min_mem_mib,
        "delta_mem_available_mib": delta_mem,
        "peak_mem_delta_mib": peak_delta_mem,
    }
    record["battery"] = {
        "temp_before_c": batt_before.get("temp_c"),
        "temp_after_c": batt_after.get("temp_c"),
        "level_before_pct": batt_before.get("level_pct"),
        "level_after_pct": batt_after.get("level_pct"),
    }
    record["image"] = image_result
    record["health"] = health
    record["artifacts"] = {
        "log_path": str(log_path),
        "image_path": str(pulled_path) if pulled_path else None,
    }
    record["passed"] = bool(
        parsed.get("status") == "ok"
        and image_result.get("passed")
        and not health.get("crash_detected")
        and not health.get("ssr_detected")
    )
    if not record["passed"]:
        errs = [
            e
            for e in (
                parsed.get("error"),
                image_result.get("error"),
                "CDSP SSR detected" if health.get("ssr_detected") else None,
                "App crash detected" if health.get("crash_detected") else None,
            )
            if e
        ]
        record["error"] = "; ".join(errs) or "verification failed"
    return record


# ---------------------------------------------------------------------------
# Offline self-test (no device or network required)
# ---------------------------------------------------------------------------

def _make_test_png(width: int, height: int, *, blank: bool = False) -> bytes:
    """Create a valid RGB PNG using pure stdlib for offline self-test."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            if blank:
                raw.extend((128, 128, 128))
            else:
                raw.extend(((x * 7 + y * 3) & 0xFF, (y * 5) & 0xFF, ((x ^ y) * 11) & 0xFF))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _chunk(b"IEND", b"")
    )


def run_self_test() -> int:
    """Run deterministic offline checks of parsers, XML patching, PNG verify, and reports."""
    sizes = parse_sizes(DEFAULT_SIZES)
    assert sizes == [(256, 256), (1024, 1024)], f"unexpected sizes: {sizes}"

    patched = patch_model_prefs_xml(
        "<map><boolean name='image_extra_owner.sd-moss-image-q4.flux2-vae.safetensors' value='true' /></map>",
        model_id=DEFAULT_MODEL,
        width=1024,
        height=1024,
        steps=8,
        cfg=1.0,
        seed=42,
    )
    assert 'name="image_gen_width" value="1024"' in patched
    assert 'image_extra_owner.sd-moss-image-q4.flux2-vae.safetensors' in patched

    png_ok = _make_test_png(64, 64, blank=False)
    v_ok = verify_image_bytes(png_ok, 64, 64, allow_pil=False)
    assert v_ok["passed"], f"expected valid PNG pass: {v_ok}"

    png_blank = _make_test_png(64, 64, blank=True)
    v_blank = verify_image_bytes(png_blank, 64, 64, allow_pil=False)
    assert not v_blank["passed"] and not v_blank["non_blank"], f"expected blank rejection: {v_blank}"

    sample_log = "\n".join([
        "12-22 20:05:40.000 100 [imagegen] new_sd_ctx done: MOSS-Image",
        "12-22 20:05:41.000 100 [image] load OK in 4120 ms, native heap 120 MB",
        "[image_jni] 1000 generate start 256x256 steps=8 cfg=1.0 seed=42 prompt=\"test\"",
        "[image_jni] 4674 [sdcpp:I] [seg] qwen3.5 exec=3672.6ms segs=4 wstart=3415.1 sched=226.8 | dev HTP0 free=4096MB total=4096MB resident=3978MB",
        "[image_jni] 4675 [sdcpp:I] get_learned_condition completed, taking 3.67s --- image.cpp:588",
        "[image_jni] 6800 [sdcpp:I] [seg] MOSS-Image exec=2100.0ms segs=1 wstart=1500.0 sched=580.0 | dev HTP0 free=4096MB total=4096MB resident=3709MB",
        "[image_jni] 7400 [sdcpp:I] [seg] MOSS-Image exec=600.0ms segs=1 wstart=0.1 sched=580.0 | dev HTP0 free=4096MB total=4096MB resident=3709MB",
        "[image_jni] 7410 [sdcpp:I] sampling completed, taking 2.70s --- image.cpp:990",
        "[image_jni] 8200 [sdcpp:I] [seg] vae exec=780.0ms segs=1 wstart=40.0 sched=720.0 | dev HTP0 free=4096MB total=4096MB resident=95MB",
        "[image_jni] 8205 [sdcpp:I] decode_first_stage completed, taking 0.78s --- image.cpp:697",
        "[image_jni] 8210 [sdcpp:I] generate_image completed in 7.15s --- image.cpp:1183",
        "[image_jni] 8215 generate done seed=42",
        "12-22 20:05:49.000 100 [imagegen] generate finished -> ok seed=42",
    ])
    parsed = parse_pipeline_log(sample_log)
    assert parsed["status"] == "ok"
    assert parsed["load_ms"] == 4120.0
    assert parsed["text_encode_ms"] == 3670.0
    assert parsed["diffusion_total_ms"] == 2700.0
    assert parsed["diffusion_steps"] == 2
    assert parsed["diffusion_steady_ms_per_step"] == 600.0
    assert parsed["vae_decode_ms"] == 780.0
    assert parsed["seed_used"] == 42

    health = scan_logcat_for_errors("12-24 10:00:00.000 1 1 I tag: normal line\n")
    assert not health["crash_detected"] and not health["ssr_detected"]

    print("T2I_BENCH_SELF_TEST_PASS")
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reproducible Text-to-Image (T2I) benchmark for MobiInfer Android.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--sizes",
        default=DEFAULT_SIZES,
        help="Comma-separated WxH resolutions to benchmark.",
    )
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Denoising steps.")
    p.add_argument("--cfg", type=float, default=DEFAULT_CFG, help="Classifier-free guidance scale.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic 32-bit RNG seed.")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt text for generation.")
    p.add_argument("--negative-prompt", default="", help="Optional negative prompt.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Image model ID.")
    p.add_argument("--runs", type=int, default=1, help="Measured runs per resolution.")
    p.add_argument("--warmup", type=int, default=0, help="Warmup runs per resolution.")
    p.add_argument("--out", default="", help="Output directory for JSON/Markdown reports and images.")
    p.add_argument(
        "--mode",
        choices=("app", "http"),
        default="app",
        help="Execution backend: Android app over ADB (`app`) or OpenAI `/v1/images/generations` (`http`).",
    )
    p.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="Base URL for `--mode http`.",
    )
    p.add_argument(
        "--adb-port",
        default=os.environ.get("ANDROID_ADB_SERVER_PORT", "5037"),
        help="ADB server port (overrides ANDROID_ADB_SERVER_PORT).",
    )
    p.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL", ""),
        help="ADB device serial (overrides ANDROID_SERIAL).",
    )
    p.add_argument("--package", default=DEFAULT_PACKAGE, help="Android application package name.")
    p.add_argument(
        "--transport",
        choices=("auto", "run-as", "su"),
        default="auto",
        help="App data access transport on Android.",
    )
    p.add_argument("--timeout", type=float, default=600.0, help="Per-generation timeout in seconds.")
    p.add_argument("--max-temp-c", type=float, default=45.0, help="Pre-flight max battery temp (C).")
    p.add_argument("--min-avail-gb", type=float, default=3.0, help="Pre-flight min MemAvailable (GiB).")
    p.add_argument("--cool-down-s", type=float, default=2.0, help="Cool-down pause between runs (s).")
    p.add_argument(
        "--reuse-context",
        action="store_true",
        help="Keep the app process alive across repeated runs of the same resolution.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned benchmark matrix and emit dry-run reports without touching device/HTTP.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline self-test of parsers, XML patching, PNG verification, and report generation.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    sizes = parse_sizes(args.sizes)
    if args.runs < 1:
        raise ValueError("--runs must be >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.steps < 1:
        raise ValueError("--steps must be >= 1")

    ts_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_dir = (
        Path(args.out).expanduser().resolve()
        if args.out
        else Path(f"t2i_bench_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}").resolve()
    )

    config_block = {
        "model": args.model,
        "sizes": [size_label(w, h) for w, h in sizes],
        "steps": args.steps,
        "cfg": args.cfg,
        "seed": args.seed,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "runs": args.runs,
        "warmup": args.warmup,
        "reuse_context": args.reuse_context,
    }

    if args.dry_run:
        plan_runs: List[Dict[str, Any]] = []
        for w, h in sizes:
            lbl = size_label(w, h)
            for idx in range(args.warmup):
                plan_runs.append({"run_id": f"w{idx + 1}", "size": lbl, "warmup": True})
            for idx in range(args.runs):
                plan_runs.append({"run_id": f"r{idx + 1}", "size": lbl, "warmup": False})
        report = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": ts_utc,
            "mode": args.mode,
            "dry_run": True,
            "config": config_block,
            "device": {},
            "planned_runs": plan_runs,
            "summary_by_size": {},
            "runs": [],
            "overall_passed": False,
        }
        md = render_markdown_report(report)
        if args.out:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (out_dir / "report.md").write_text(md, encoding="utf-8")
        print(f"[DRY-RUN] mode={args.mode} model={args.model} sizes={config_block['sizes']} "
              f"steps={args.steps} seed={args.seed} warmup={args.warmup} runs={args.runs}")
        for pr in plan_runs:
            print(f"  - {pr['run_id']} {pr['size']} (warmup={pr['warmup']})")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    runs_out: List[Dict[str, Any]] = []
    device_info: Dict[str, Any] = {}

    if args.mode == "http":
        for w, h in sizes:
            lbl = size_label(w, h)
            total_iters = args.warmup + args.runs
            for idx in range(total_iters):
                is_warmup = idx < args.warmup
                run_id = f"w{idx + 1}" if is_warmup else f"r{idx - args.warmup + 1}"
                img_path = out_dir / "images" / f"{run_id}_{lbl}.png"
                print(f"[t2i-bench] HTTP {run_id} {lbl} (warmup={is_warmup})...", flush=True)
                res = run_http_generation(
                    base_url=args.base_url,
                    model=args.model,
                    prompt=args.prompt,
                    negative_prompt=args.negative_prompt,
                    width=w,
                    height=h,
                    steps=args.steps,
                    cfg=args.cfg,
                    seed=args.seed,
                    timeout=args.timeout,
                    out_image_path=img_path,
                )
                img_ver = verify_image_file(img_path, w, h)
                rec = {
                    "run_id": run_id,
                    "size": lbl,
                    "width": w,
                    "height": h,
                    "warmup": is_warmup,
                    "seed_requested": args.seed,
                    "e2e_wall_ms": res["e2e_wall_ms"],
                    "stages": res["parsed"],
                    "memory": {},
                    "battery": {},
                    "image": img_ver,
                    "health": {"crash_detected": False, "ssr_detected": False, "crash_lines": [], "ssr_lines": []},
                    "artifacts": {"image_path": str(img_path)},
                    "passed": bool(img_ver.get("passed")),
                    "error": img_ver.get("error"),
                }
                runs_out.append(rec)
    else:
        driver = AndroidAppDriver(
            adb_port=args.adb_port,
            serial=args.serial,
            package=args.package,
            transport=args.transport,
        )
        driver.preflight_check(args.model)
        device_info = driver.collect_device_info()
        original_prefs = driver.read_app_file("shared_prefs/model_prefs.xml")
        prev_size: Optional[str] = None
        try:
            for w, h in sizes:
                lbl = size_label(w, h)
                total_iters = args.warmup + args.runs
                for idx in range(total_iters):
                    is_warmup = idx < args.warmup
                    run_id = f"w{idx + 1}" if is_warmup else f"r{idx - args.warmup + 1}"
                    print(
                        f"[t2i-bench] APP {run_id} {lbl} steps={args.steps} seed={args.seed} "
                        f"(warmup={is_warmup})...",
                        flush=True,
                    )
                    rec = execute_app_run(
                        driver,
                        run_id=run_id,
                        model_id=args.model,
                        width=w,
                        height=h,
                        steps=args.steps,
                        cfg=args.cfg,
                        seed=args.seed,
                        prompt=args.prompt,
                        negative_prompt=args.negative_prompt,
                        original_prefs_xml=original_prefs,
                        reuse_context=args.reuse_context,
                        same_size_as_prev=(prev_size == lbl),
                        timeout_s=args.timeout,
                        max_temp_c=args.max_temp_c,
                        min_avail_gb=args.min_avail_gb,
                        out_dir=out_dir,
                        warmup=is_warmup,
                    )
                    runs_out.append(rec)
                    prev_size = lbl
                    st = rec["stages"]
                    print(
                        f"[t2i-bench]   -> {'PASS' if rec['passed'] else 'FAIL'} "
                        f"e2e={rec['e2e_wall_ms']}ms load={st.get('load_ms')}ms "
                        f"te={st.get('text_encode_ms')}ms dit={st.get('diffusion_total_ms')}ms "
                        f"({st.get('diffusion_ms_per_step')}ms/step, steady={st.get('diffusion_steady_ms_per_step')}ms/step) "
                        f"vae={st.get('vae_decode_ms')}ms "
                        f"dMem={rec['memory'].get('delta_mem_available_mib')}MiB "
                        f"peakMem={rec['memory'].get('peak_mem_delta_mib')}MiB "
                        f"img={rec['image'].get('width')}x{rec['image'].get('height')} "
                        f"std={rec['image'].get('luma_std')}",
                        flush=True,
                    )
                    if args.cool_down_s > 0:
                        time.sleep(args.cool_down_s)
        finally:
            try:
                driver.graceful_stop_app()
            except Exception:
                pass
            if original_prefs:
                try:
                    driver.write_app_file("shared_prefs/model_prefs.xml", original_prefs)
                except Exception as restore_err:
                    print(
                        f"[t2i-bench] WARN: failed to restore model_prefs.xml: {restore_err}",
                        file=sys.stderr,
                        flush=True,
                    )

    summary_by_size = aggregate_runs_by_size(sizes, runs_out)
    overall_passed = bool(summary_by_size) and all(
        s["passed"] for s in summary_by_size.values()
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": ts_utc,
        "mode": args.mode,
        "dry_run": False,
        "config": config_block,
        "device": device_info,
        "summary_by_size": summary_by_size,
        "runs": runs_out,
        "overall_passed": overall_passed,
    }
    md_text = render_markdown_report(report)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[t2i-bench] Wrote {json_path} and {md_path}", flush=True)
    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
