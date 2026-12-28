#!/usr/bin/env python3
"""Unified, fast-runtime, hardware-agnostic device regression suite for MobiInfer.

Runs targeted smoke checks against a local OpenAI-compatible server and/or an
Android device connected over ADB (never hardcoding device serials, hostnames,
or custom ADB wrapper paths):

  - text_spec (`quick` default): 2 greedy completions (temp=0, seed=42),
    exact R1 == R2 SHA-256 parity, logcat 0-SSR/crash check, ΔMemAvailable, and
    optional --baseline regression gate (TPS drop & memory rise thresholds).
  - longctx_kvsnap: two different records in a long prompt, measuring
    two-turn recall and reported prompt reuse without restarting the service.
  - vlm: two contrasting 64x64 PNGs sent to /v1/chat/completions with
    the same question. Verify the visible answer changes with the image.
  - imagegen: /v1/images/generations (or inspecting --image-out PNG), decoded
    via pure Python with PIL fallback, verifying >=64x64 dimensions and pixel
    luma std >= 5.0 (catching solid-grey/solid-black regressions).
  - android_ui: runs `adb shell am instrument -w -r ...` (supports --ui-filter),
    parses OK (N tests) / FAILURES!!!, and checks 0 SSR/crash.
  - full: runs text_spec + longctx_kvsnap + vlm + imagegen + android_ui
    (individually skippable via --skip-longctx, --skip-vlm, --skip-imagegen,
    --skip-android-ui).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
DEFAULT_IMAGE_SERVER_URL = "http://127.0.0.1:8081"
DEFAULT_PACKAGE = "com.mobiinfer.demo"
DEFAULT_TEST_RUNNER = "com.mobiinfer.demo.test/androidx.test.runner.AndroidJUnitRunner"
DEFAULT_UI_FILTER = "com.mobiinfer.demo.ExampleInstrumentedTest"
DEFAULT_NEEDLE_CODE = "NEBULA-714209"

SUITE_CHOICES = (
    "quick",
    "text_spec",
    "longctx_kvsnap",
    "vlm",
    "imagegen",
    "android_ui",
    "full",
)


# ---------------------------------------------------------------------------
# URL & Suite Resolution Helpers
# ---------------------------------------------------------------------------

def build_api_url(server_url: str, endpoint_path: str) -> str:
    """Normalize server base URL and append OpenAI `/v1/...` endpoint path."""
    base = server_url.strip().rstrip("/")
    rel = endpoint_path if endpoint_path.startswith("/") else f"/{endpoint_path}"
    if rel.startswith("/v1/"):
        rel = rel[3:]
    elif rel == "/v1":
        rel = ""
    if base.endswith("/v1"):
        return f"{base}{rel}"
    return f"{base}/v1{rel}"


def image_endpoint(args: argparse.Namespace) -> Tuple[str, str]:
    """Use separate app services unless a single custom gateway was supplied."""
    if args.image_server_url:
        return args.image_server_url, args.image_api_key or ""
    if build_api_url(args.server_url, "/v1") == build_api_url(DEFAULT_SERVER_URL, "/v1"):
        return DEFAULT_IMAGE_SERVER_URL, args.image_api_key or ""
    # Legacy --server-url targets one shared gateway for both suites.
    return args.server_url, args.api_key if args.image_api_key is None else args.image_api_key


def resolve_suite_plan(
    suite: str,
    *,
    skip_longctx: bool = False,
    skip_vlm: bool = False,
    skip_imagegen: bool = False,
    skip_android_ui: bool = False,
) -> List[str]:
    """Expand `--suite` into an ordered list of concrete sub-suites."""
    if suite == "quick":
        return ["text_spec"]
    if suite != "full":
        return [suite]

    plan: List[str] = ["text_spec"]
    if not skip_longctx:
        plan.append("longctx_kvsnap")
    if not skip_vlm:
        plan.append("vlm")
    if not skip_imagegen:
        plan.append("imagegen")
    if not skip_android_ui:
        plan.append("android_ui")
    return plan


# ---------------------------------------------------------------------------
# Pure-Python PNG Generator & Decoder (with PIL fallback)
# ---------------------------------------------------------------------------

def make_checkerboard_png_bytes(
    width: int = 64, height: int = 64, cell: int = 8,
    *, accent: Optional[Tuple[int, int, int]] = None,
) -> bytes:
    """Generate a deterministic high-contrast geometric RGB PNG using Python stdlib only."""
    if width <= 0 or height <= 0:
        raise ValueError(f"PNG dimensions must be positive: {width}x{height}")
    cell = max(1, cell)
    raw = bytearray()
    half_w = width // 2
    half_h = height // 2
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        cy = y // cell
        for x in range(width):
            cx = x // cell
            is_even = ((cx + cy) & 1) == 0
            if accent is not None:
                rgb = accent if is_even else (248, 248, 248)
            elif x < half_w and y < half_h:
                # Top-left quadrant: crisp crimson vs white checkerboard
                rgb = (235, 32, 32) if is_even else (248, 248, 248)
            elif x >= half_w and y < half_h:
                # Top-right quadrant: deep blue vs white checkerboard
                rgb = (24, 64, 235) if is_even else (248, 248, 248)
            else:
                # Bottom half: high-contrast black vs white checkerboard
                rgb = (16, 16, 16) if is_even else (248, 248, 248)
            raw.extend(rgb)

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
        if flt == 0:
            row[:] = row_in
        elif flt == 1:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row_in[i] + left) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row_in[i] + prev_row[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row_in[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif flt == 4:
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


def _compute_luma_stats(
    r_vals: Sequence[int],
    g_vals: Sequence[int],
    b_vals: Sequence[int],
) -> Dict[str, Any]:
    n = len(r_vals)
    if n == 0:
        return {
            "samples": 0,
            "luma_mean": 0.0,
            "luma_std": 0.0,
            "luma_min": 0.0,
            "luma_max": 0.0,
            "dynamic_range": 0.0,
        }
    sum_l = 0.0
    sum_l2 = 0.0
    min_l = 255.0
    max_l = 0.0
    for r, g, b in zip(r_vals, g_vals, b_vals):
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        sum_l += luma
        sum_l2 += luma * luma
        if luma < min_l:
            min_l = luma
        if luma > max_l:
            max_l = luma
    mean_l = sum_l / n
    var_l = max(0.0, (sum_l2 / n) - (mean_l * mean_l))
    return {
        "samples": n,
        "luma_mean": round(mean_l, 3),
        "luma_std": round(math.sqrt(var_l), 3),
        "luma_min": round(min_l, 3),
        "luma_max": round(max_l, 3),
        "dynamic_range": round(max_l - min_l, 3),
    }


def _decode_png_stdlib(data: bytes) -> Dict[str, Any]:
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
                f"PNG CRC mismatch in {chunk_type!r}: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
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

    step_y = max(1, height // 256)
    step_x = max(1, width // 256)
    r_vals: List[int] = []
    g_vals: List[int] = []
    b_vals: List[int] = []
    for y in range(0, height, step_y):
        row_off = y * stride
        for x in range(0, width, step_x):
            off = row_off + x * bpp
            if color_type in (2, 6):
                r = pixels[off]
                g = pixels[off + bytes_per_sample]
                b = pixels[off + 2 * bytes_per_sample]
            elif color_type in (0, 4):
                r = g = b = pixels[off]
            elif color_type == 3 and palette is not None:
                idx = pixels[off] * 3
                r = palette[idx] if idx + 2 < len(palette) else 0
                g = palette[idx + 1] if idx + 2 < len(palette) else 0
                b = palette[idx + 2] if idx + 2 < len(palette) else 0
            else:
                r = g = b = 0
            r_vals.append(r)
            g_vals.append(g)
            b_vals.append(b)

    stats = _compute_luma_stats(r_vals, g_vals, b_vals)
    return {
        "format": "PNG",
        "width": width,
        "height": height,
        "decoder": "stdlib_png",
        **stats,
    }


def _decode_pil_fallback(data: bytes) -> Optional[Dict[str, Any]]:
    try:
        import io
        from PIL import Image  # type: ignore
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            width, height = im.size
            rgb = im.convert("RGB")
            if max(width, height) > 256:
                rgb = rgb.resize((min(width, 256), min(height, 256)))
            raw = rgb.tobytes()
            stats = _compute_luma_stats(raw[0::3], raw[1::3], raw[2::3])
            return {
                "format": (im.format or "IMAGE").upper(),
                "width": width,
                "height": height,
                "decoder": "pillow_fallback",
                **stats,
            }
    except Exception:
        return None


def verify_generated_image_bytes(
    data: bytes,
    *,
    min_width: int = 64,
    min_height: int = 64,
    min_luma_std: float = 5.0,
    allow_pil: bool = True,
) -> Dict[str, Any]:
    """Decode PNG (pure Python primary, PIL fallback) and verify dimensions & pixel variance."""
    out: Dict[str, Any] = {
        "valid_format": False,
        "format": "UNKNOWN",
        "width": 0,
        "height": 0,
        "min_width": min_width,
        "min_height": min_height,
        "min_luma_std": min_luma_std,
        "luma_mean": 0.0,
        "luma_std": 0.0,
        "dynamic_range": 0.0,
        "file_size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "passed": False,
        "error": None,
    }
    if not data:
        out["error"] = "empty image bytes"
        return out

    info: Optional[Dict[str, Any]] = None
    stdlib_err: Optional[str] = None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        try:
            info = _decode_png_stdlib(data)
        except Exception as exc:
            stdlib_err = str(exc)
            if allow_pil:
                info = _decode_pil_fallback(data)
    elif allow_pil:
        info = _decode_pil_fallback(data)

    if info is None:
        out["error"] = stdlib_err or "unsupported or invalid image data"
        return out

    out.update(info)
    out["valid_format"] = True
    dims_ok = int(out["width"]) >= int(min_width) and int(out["height"]) >= int(min_height)
    std_ok = float(out["luma_std"]) >= float(min_luma_std)
    out["dimensions_ok"] = dims_ok
    out["luma_std_ok"] = std_ok
    out["passed"] = bool(dims_ok and std_ok)
    if not out["passed"]:
        reasons: List[str] = []
        if not dims_ok:
            reasons.append(
                f"dimensions {out['width']}x{out['height']} < {min_width}x{min_height}"
            )
        if not std_ok:
            reasons.append(
                f"luma_std {out['luma_std']} < {min_luma_std} (blank/solid-color image)"
            )
        out["error"] = "; ".join(reasons)
    return out


# ---------------------------------------------------------------------------
# Logcat SSR / Crash Scanner & Meminfo Parser
# ---------------------------------------------------------------------------

_SSR_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:cdsp|adsp)_ssr\b", re.IGNORECASE),
    re.compile(r"\bsubsys[-_]restart\b", re.IGNORECASE),
    re.compile(r"\bTLBMISS\b"),
    re.compile(r"\bAEE_ECONNRESET\b"),
    re.compile(r"fastrpc.*(?:crash|ssr|session\s+died|restart)", re.IGNORECASE),
    re.compile(r"\bCDSP\s+(?:SSR|crash|restart)\b", re.IGNORECASE),
)

_CRASH_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bFATAL EXCEPTION\b"),
    re.compile(r"\bFatal signal\s+\d+\s+\(SIG(?:SEGV|ABRT|BUS|ILL|FPE)\b"),
    re.compile(r"\bANR in\s+"),
)


def scan_logcat_for_ssr_and_crash(
    logcat_text: str,
    package: str = DEFAULT_PACKAGE,
) -> Dict[str, Any]:
    """Scan logcat output for CDSP/Hexagon SSR events and app crashes."""
    ssr_lines: List[str] = []
    crash_lines: List[str] = []
    for raw in logcat_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if any(p.search(line) for p in _SSR_PATTERNS):
            ssr_lines.append(line[:240])
        if any(p.search(line) for p in _CRASH_PATTERNS):
            if "ANR in " in line and package and package not in line:
                continue
            crash_lines.append(line[:240])
    return {
        "ssr_detected": bool(ssr_lines),
        "crash_detected": bool(crash_lines),
        "ssr_count": len(ssr_lines),
        "crash_count": len(crash_lines),
        "ssr_lines": ssr_lines[:20],
        "crash_lines": crash_lines[:20],
    }


def parse_meminfo_mib(meminfo_text: str) -> Dict[str, Optional[float]]:
    """Parse MemTotal and MemAvailable (MiB) from `/proc/meminfo`."""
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


# ---------------------------------------------------------------------------
# Baseline Comparison Gate
# ---------------------------------------------------------------------------

def _extract_baseline_metrics(baseline: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Extract (decode_tps, mem_rise_mib) from either a report JSON or flat dict."""
    suites = baseline.get("suites")
    if isinstance(suites, dict):
        ts = suites.get("text_spec")
        if isinstance(ts, dict):
            m = ts.get("metrics") or {}
            tps = m.get("decode_tps")
            mem = m.get("mem_rise_mib")
            if tps is not None or mem is not None:
                return (
                    float(tps) if tps is not None else None,
                    float(mem) if mem is not None else None,
                )

    metrics = baseline.get("metrics")
    if isinstance(metrics, dict):
        tps = metrics.get("decode_tps", metrics.get("tps"))
        mem = metrics.get("mem_rise_mib", metrics.get("mem_delta_mib"))
        if tps is not None or mem is not None:
            return (
                float(tps) if tps is not None else None,
                float(mem) if mem is not None else None,
            )

    tps = baseline.get("decode_tps", baseline.get("tps"))
    mem = baseline.get(
        "mem_rise_mib",
        baseline.get("mem_delta_mib", baseline.get("delta_mem_available_mib")),
    )
    return (
        float(tps) if tps is not None else None,
        float(mem) if mem is not None else None,
    )


def evaluate_baseline_gate(
    *,
    current_tps: Optional[float],
    current_mem_rise_mib: Optional[float],
    baseline: Optional[Dict[str, Any]],
    max_tps_drop_pct: float = 5.0,
    max_mem_rise_mib: float = 200.0,
) -> Dict[str, Any]:
    """Compare current TPS and memory rise against optional baseline thresholds."""
    if not baseline:
        return {
            "enabled": False,
            "passed": True,
            "baseline_tps": None,
            "current_tps": current_tps,
            "tps_drop_pct": None,
            "baseline_mem_rise_mib": None,
            "current_mem_rise_mib": current_mem_rise_mib,
            "mem_rise_delta_mib": None,
            "reasons": [],
        }

    base_tps, base_mem = _extract_baseline_metrics(baseline)
    reasons: List[str] = []
    tps_drop_pct: Optional[float] = None
    mem_rise_delta: Optional[float] = None

    if base_tps is not None and base_tps > 0 and current_tps is not None:
        tps_drop_pct = round(((base_tps - current_tps) / base_tps) * 100.0, 2)
        if tps_drop_pct > max_tps_drop_pct:
            reasons.append(
                f"decode_tps dropped {tps_drop_pct:.2f}% > {max_tps_drop_pct:.2f}% "
                f"(baseline={base_tps:.2f}, current={current_tps:.2f})"
            )

    if base_mem is not None and current_mem_rise_mib is not None:
        mem_rise_delta = round(current_mem_rise_mib - base_mem, 2)
        if mem_rise_delta > max_mem_rise_mib:
            reasons.append(
                f"mem_rise_mib increased by {mem_rise_delta:.2f} MiB > {max_mem_rise_mib:.2f} MiB "
                f"(baseline={base_mem:.2f}, current={current_mem_rise_mib:.2f})"
            )

    return {
        "enabled": True,
        "passed": len(reasons) == 0,
        "baseline_tps": base_tps,
        "current_tps": current_tps,
        "tps_drop_pct": tps_drop_pct,
        "max_tps_drop_pct": max_tps_drop_pct,
        "baseline_mem_rise_mib": base_mem,
        "current_mem_rise_mib": current_mem_rise_mib,
        "mem_rise_delta_mib": mem_rise_delta,
        "max_mem_rise_mib": max_mem_rise_mib,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Instrumentation Output Parser
# ---------------------------------------------------------------------------

_RE_INSTR_OK = re.compile(r"OK\s*\((\d+)\s+tests?\)", re.IGNORECASE)
_RE_INSTR_FAILURES = re.compile(r"FAILURES!!!")
_RE_INSTR_SUMMARY = re.compile(
    r"Tests run:\s*(\d+),\s*Failures:\s*(\d+)(?:,\s*Errors:\s*(\d+))?",
    re.IGNORECASE,
)


def parse_am_instrument_output(
    output: str, returncode: int = 0, *, require_raw: bool = False,
) -> Dict[str, Any]:
    """Parse archived JUnit summaries or validate the raw events requested by the runner."""
    m_ok = _RE_INSTR_OK.search(output)
    m_sum = _RE_INSTR_SUMMARY.search(output)
    summary = m_sum or m_ok
    tests_run = int(summary.group(1)) if summary else 0
    tests_failed = int(m_sum.group(2)) + int(m_sum.group(3) or 0) if m_sum else 0
    tests_passed = max(0, tests_run - tests_failed)
    tests_skipped = 0
    error: Optional[str] = None

    has_fatal = re.search(r"INSTRUMENTATION_(?:FAILED|ABORTED)|Process crashed|shortMsg=", output, re.I)
    if returncode or has_fatal:
        error = f"am instrument exited rc={returncode} or reported a crash"
    elif not summary:
        error = "unrecognized am instrument output"
    elif tests_run == 0:
        error = "0 instrumentation tests ran"
    elif tests_failed or _RE_INSTR_FAILURES.search(output):
        error = f"{tests_failed}/{tests_run} instrumentation tests failed"

    # AndroidJUnitRunner can print OK even when all tests were ignored (-3)
    # or failed assumptions (-4). The final -1 is a runner result, not a test.
    if require_raw or "INSTRUMENTATION_" in output:
        codes = [int(v) for v in re.findall(r"(?m)^INSTRUMENTATION_STATUS_CODE:\s*(-?\d+)\s*$", output)]
        finals = re.findall(r"(?m)^INSTRUMENTATION_CODE:\s*(-?\d+)\s*$", output)
        totals = re.findall(r"(?m)^INSTRUMENTATION_STATUS: numtests=(\d+)\s*$", output)
        tests_passed = codes.count(0)
        tests_skipped = codes.count(-3) + codes.count(-4)
        tests_failed = max(tests_failed, sum(code < 0 for code in codes) - tests_skipped)
        if tests_failed or tests_skipped:
            error = f"instrumentation failed={tests_failed}, skipped={tests_skipped}"
        elif (
            finals != ["-1"] or codes.count(1) != tests_run or tests_passed != tests_run
            or any(int(total) != tests_run for total in totals)
        ):
            error = error or "incomplete instrumentation results or test count mismatch"

    summary_line = ""
    for line in reversed(output.splitlines()):
        s = line.strip()
        if s:
            summary_line = s[:200]
            break

    return {
        "passed": error is None,
        "tests_run": tests_run,
        "tests_passed": tests_passed,
        "tests_failed": tests_failed,
        "tests_skipped": tests_skipped,
        "returncode": returncode,
        "summary_line": summary_line,
        "error": error,
    }


# ---------------------------------------------------------------------------
# ADB Driver (optional when --serial is empty on HTTP-only suites)
# ---------------------------------------------------------------------------

class AdbClient:
    """Thin ADB command runner using explicit `--adb-port` and `--serial`."""

    def __init__(self, *, serial: str = "", adb_port: str = "5037", package: str = DEFAULT_PACKAGE) -> None:
        self.serial = serial.strip()
        self.adb_port = str(adb_port).strip() or "5037"
        self.package = package

    @property
    def enabled(self) -> bool:
        return bool(self.serial)

    def base_cmd(self) -> List[str]:
        cmd = ["adb", "-P", self.adb_port]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def run(self, *args: str, timeout: float = 30.0, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [*self.base_cmd(), *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        if check and proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"adb {' '.join(args)} failed (rc={proc.returncode}): {msg}")
        return proc

    def get_meminfo(self) -> Dict[str, Optional[float]]:
        if not self.enabled:
            return {"mem_total_mib": None, "mem_available_mib": None}
        proc = self.run("shell", "grep -E '^(MemTotal|MemAvailable):' /proc/meminfo", timeout=15.0, check=False)
        return parse_meminfo_mib(proc.stdout)

    def logcat_timestamp(self) -> str:
        if not self.enabled:
            return ""
        try:
            proc = self.run("shell", 'date "+%m-%d %H:%M:%S.000"', timeout=15.0, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return proc.stdout.strip() if proc.returncode == 0 else ""

    def scan_logcat_since(self, since_ts: str) -> Dict[str, Any]:
        unchecked = {
            "logcat_checked": False,
            "ssr_detected": None,
            "crash_detected": None,
            "ssr_count": None,
            "crash_count": None,
            "ssr_lines": [],
            "crash_lines": [],
        }
        if not self.enabled:
            return unchecked
        if not since_ts:
            return {**unchecked, "error": "missing device logcat start time"}
        try:
            proc = self.run("logcat", "-d", "-T", since_ts, timeout=30.0, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {**unchecked, "error": f"logcat unavailable: {exc}"}
        if proc.returncode or not any(
                line.strip() and not line.startswith("---------") for line in proc.stdout.splitlines()):
            return {**unchecked, "error": f"logcat unavailable or empty (rc={proc.returncode})"}
        res = scan_logcat_for_ssr_and_crash(proc.stdout, package=self.package)
        res["logcat_checked"] = True
        return res


def check_device_health(adb: AdbClient, since_ts: str, errors: List[str]) -> Dict[str, Any]:
    health = adb.scan_logcat_since(since_ts)
    if health.get("error"):
        errors.append(health["error"])
    if health.get("ssr_detected"):
        errors.append(f"CDSP/Hexagon SSR detected ({health['ssr_count']} lines)")
    if health.get("crash_detected"):
        errors.append(f"app crash detected ({health['crash_count']} lines)")
    return health


# ---------------------------------------------------------------------------
# HTTP OpenAI-Compatible Clients
# ---------------------------------------------------------------------------

def post_chat_completion(
    *,
    server_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    cache_prompt: bool = False,
    answer_only: bool = False,
    timeout: float = 120.0,
    api_key: str = "",
) -> Dict[str, Any]:
    """Call OpenAI `/v1/chat/completions` (non-stream or SSE) and capture latency + text."""
    url = build_api_url(server_url, "/chat/completions")
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature == 0.0:
        payload["top_k"] = 1
    if answer_only:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    def text_part(message: Dict[str, Any]) -> str:
        # Keep the existing parity digest for text_spec. Semantic checks must
        # not count an answer that appears only in an internal reasoning field.
        reasoning = "" if answer_only else (message.get("reasoning_content") or "")
        return reasoning + (message.get("content") or "")

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    if api_key:
        req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    t_start = time.perf_counter()
    first_tok_t: Optional[float] = None
    chunks: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason = ""
    http_status = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        http_status = getattr(resp, "status", 200) or 200
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in ctype or "stream" in ctype:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if evt.get("error") is not None:
                    raise ValueError("chat completion error in stream")
                if evt.get("usage"):
                    usage = evt["usage"]
                if evt.get("timings"):
                    timings = evt["timings"]
                choices = evt.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    piece = text_part(delta)
                    if piece:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks.append(piece)
        else:
            body = json.loads(resp.read().decode("utf-8"))
            if body.get("error") is not None:
                raise ValueError("chat completion error in response")
            usage = body.get("usage") or {}
            timings = body.get("timings") or {}
            choices = body.get("choices") or []
            if choices:
                c0 = choices[0]
                finish_reason = c0.get("finish_reason") or ""
                msg = c0.get("message") or {}
                txt = text_part(msg)
                if txt:
                    first_tok_t = time.perf_counter()
                    chunks.append(txt)

    t_end = time.perf_counter()
    wall_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t is not None else wall_ms
    gen_ms = ((t_end - first_tok_t) * 1000.0) if first_tok_t is not None else 0.0

    full_text = "".join(chunks)
    if answer_only:
        full_text = re.sub(r"<think>.*?(?:</think>|$)", "", full_text, flags=re.S | re.I)
    prompt_tokens = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)

    prefill_tps = timings.get("prompt_per_second")
    if prefill_tps is None and prompt_tokens > 0 and ttft_ms > 0:
        prefill_tps = prompt_tokens / (ttft_ms / 1000.0)

    decode_tps = timings.get("predicted_per_second")
    if decode_tps is None and completion_tokens > 1 and gen_ms > 0:
        decode_tps = (completion_tokens - 1) / (gen_ms / 1000.0)

    return {
        "http_status": http_status,
        "text": full_text,
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "prefill_tps": round(float(prefill_tps), 2) if prefill_tps is not None else None,
        "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
        "finish_reason": finish_reason,
    }


def post_image_generation(
    *,
    server_url: str,
    model: str,
    prompt: str,
    size: str = "256x256",
    steps: int = 4,
    seed: int = 42,
    timeout: float = 120.0,
    api_key: str = "",
) -> Tuple[bytes, float]:
    """Call OpenAI `/v1/images/generations` and return `(png_bytes, wall_ms)`."""
    url = build_api_url(server_url, "/images/generations")
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "size": size,
        "n": 1,
        "response_format": "b64_json",
        "steps": steps,
        "cfg_scale": 1.0,
        "seed": seed,
    }
    if model:
        payload["model"] = model
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    if api_key:
        req.add_unredirected_header("Authorization", f"Bearer {api_key}")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        raw = resp.read()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if "image/" in ctype:
        return raw, wall_ms

    body = json.loads(raw.decode("utf-8"))
    items = body.get("data") or []
    if not items:
        raise RuntimeError(f"/v1/images/generations returned empty data: {body}")
    first = items[0]
    if first.get("b64_json"):
        return base64.b64decode(first["b64_json"]), wall_ms
    if first.get("url"):
        img_url = first["url"]
        if img_url.startswith("data:") and "," in img_url:
            return base64.b64decode(img_url.split(",", 1)[1]), wall_ms
        with urllib.request.urlopen(img_url, timeout=timeout) as img_resp:
            return img_resp.read(), wall_ms
    raise RuntimeError(f"/v1/images/generations response missing b64_json/url: {body}")


# ---------------------------------------------------------------------------
# Needle Prompt Builder for `longctx_kvsnap`
# ---------------------------------------------------------------------------

_VOCAB = (
    "alpha", "beacon", "cedar", "delta", "ember", "falcon", "granite", "harbor",
    "indigo", "jasper", "kernel", "lantern", "meadow", "nebula", "oak", "prism",
    "quartz", "river", "summit", "timber", "umbra", "valley", "willow", "zenith",
    "anchor", "breeze", "cobalt", "dune", "echo", "fjord", "glacier", "horizon",
)


def build_longctx_needle_prompt(
    target_tokens: int = 8192,
    seed: int = 42,
    needle_code: str = DEFAULT_NEEDLE_CODE,
    followup_code: Optional[str] = None,
) -> str:
    """Build a deterministic ~N-token non-periodic filler prompt containing a needle code."""
    target_tokens = max(256, int(target_tokens))
    rng = random.Random(seed)
    # Roughly ~1.25 tokens per word/punctuation unit for English whitespace text.
    word_budget = max(128, int(target_tokens * 0.78))
    half = word_budget // 2

    def _chunk_words(count: int) -> str:
        return " ".join(_VOCAB[rng.randrange(len(_VOCAB))] for _ in range(count))

    part_a = _chunk_words(half)
    part_b = _chunk_words(word_budget - half)
    if followup_code is not None:
        part_b = (
            f"IMPORTANT_PASSCODE_RECORD: The verification needle code for session beta-17 is {followup_code}.\n"
            f"{part_b}"
        )
    return (
        "You are reading a long diagnostic log. Memorize any verification code inside it.\n"
        f"{part_a}\n"
        f"IMPORTANT_PASSCODE_RECORD: The verification needle code for session alpha-42 is {needle_code}.\n"
        f"{part_b}\n"
        "Question: Reply with ONLY the exact verification needle code for session alpha-42."
    )


# ---------------------------------------------------------------------------
# Suite Runners
# ---------------------------------------------------------------------------

def run_suite_text_spec(args: argparse.Namespace, adb: AdbClient, baseline: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Run 2 greedy completions (R1, R2), verify exact SHA-256 parity, SSR=0, ΔMem, baseline gate."""
    t0 = time.monotonic()
    mem_before = adb.get_meminfo()
    since_ts = adb.logcat_timestamp()
    errors: List[str] = []

    prompt = "Count from 1 to 12 separated by commas, then state the sum of those twelve integers."
    runs: List[Dict[str, Any]] = []

    for idx in (1, 2):
        try:
            if args.cli_cmd:
                ct0 = time.perf_counter()
                proc = subprocess.run(
                    args.cli_cmd,
                    shell=True,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=args.timeout,
                )
                wall_ms = round((time.perf_counter() - ct0) * 1000.0, 2)
                if proc.returncode != 0:
                    raise RuntimeError(f"cli-cmd rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:240]}")
                txt = proc.stdout.strip()
                runs.append({
                    "run": idx,
                    "text": txt,
                    "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                    "wall_ms": wall_ms,
                    "decode_tps": None,
                    "prefill_tps": None,
                    "completion_tokens": len(txt.split()),
                })
            else:
                res = post_chat_completion(
                    server_url=args.server_url,
                    model=args.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    seed=args.seed,
                    cache_prompt=False,
                    timeout=args.timeout,
                    api_key=args.api_key,
                )
                runs.append({"run": idx, **res})
        except Exception as exc:
            errors.append(f"R{idx} failed: {exc}")

    mem_after = adb.get_meminfo()
    b_avail = mem_before.get("mem_available_mib")
    a_avail = mem_after.get("mem_available_mib")
    mem_rise_mib = round(b_avail - a_avail, 2) if (b_avail is not None and a_avail is not None) else None

    r1_sha = runs[0]["sha256"] if len(runs) >= 1 else None
    r2_sha = runs[1]["sha256"] if len(runs) >= 2 else None
    r1_nonempty = bool(runs and runs[0].get("text", "").strip())
    r2_nonempty = bool(len(runs) >= 2 and runs[1].get("text", "").strip())
    sha_match = bool(r1_sha and r2_sha and r1_sha == r2_sha and r1_nonempty and r2_nonempty)

    if len(runs) == 2 and not (r1_nonempty and r2_nonempty):
        errors.append("empty completion output")
    if len(runs) == 2 and r1_sha != r2_sha:
        errors.append(f"greedy SHA-256 mismatch: R1={r1_sha[:12]} != R2={r2_sha[:12]}")
    health = check_device_health(adb, since_ts, errors)

    tps_vals = [float(r["decode_tps"]) for r in runs if r.get("decode_tps") is not None]
    decode_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
    pf_vals = [float(r["prefill_tps"]) for r in runs if r.get("prefill_tps") is not None]
    prefill_tps = round(sum(pf_vals) / len(pf_vals), 2) if pf_vals else None

    base_cmp = evaluate_baseline_gate(
        current_tps=decode_tps,
        current_mem_rise_mib=mem_rise_mib,
        baseline=baseline,
        max_tps_drop_pct=args.max_tps_drop_pct,
        max_mem_rise_mib=args.max_mem_rise_mib,
    )
    if not base_cmp["passed"]:
        errors.extend(base_cmp["reasons"])

    passed = len(errors) == 0 and sha_match
    return {
        "verdict": "PASS" if passed else "FAIL",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "metrics": {
            "r1_sha256": r1_sha,
            "r2_sha256": r2_sha,
            "sha256_match": sha_match,
            "decode_tps": decode_tps,
            "prefill_tps": prefill_tps,
            "r1_wall_ms": runs[0]["wall_ms"] if len(runs) >= 1 else None,
            "r2_wall_ms": runs[1]["wall_ms"] if len(runs) >= 2 else None,
            "mem_before_mib": b_avail,
            "mem_after_mib": a_avail,
            "mem_rise_mib": mem_rise_mib,
            "ssr_count": health["ssr_count"],
            "crash_count": health["crash_count"],
        },
        "baseline_comparison": base_cmp,
        "health": health,
        "errors": errors,
    }


def matches_short_answer(text: str, pattern: str) -> bool:
    """Allow common answer formatting, but reject negations and extra guesses."""
    answer = text.strip().strip("。.!！").strip().strip("*`'\"")
    return re.fullmatch(pattern, answer, re.I) is not None


def run_suite_longctx_kvsnap(args: argparse.Namespace, adb: AdbClient) -> Dict[str, Any]:
    """Measure two-turn recall with a shared prompt. This does not force disk restore."""
    t0 = time.monotonic()
    mem_before = adb.get_meminfo()
    since_ts = adb.logcat_timestamp()
    errors: List[str] = []

    first, second = random.Random(args.seed).sample(range(100000, 1000000), 2)
    needle_prompt = build_longctx_needle_prompt(
        target_tokens=args.longctx_tokens,
        seed=args.seed,
        needle_code=f"NEBULA-{first}",
        followup_code=f"NEBULA-{second}",
    )

    t1_res: Optional[Dict[str, Any]] = None
    t2_res: Optional[Dict[str, Any]] = None
    t1_hit = False
    t2_hit = False

    try:
        t1_res = post_chat_completion(
            server_url=args.server_url,
            model=args.model,
            messages=[{"role": "user", "content": needle_prompt}],
            max_tokens=args.max_tokens,
            temperature=0.0,
            seed=args.seed,
            cache_prompt=True,
            answer_only=True,
            timeout=args.timeout,
            api_key=args.api_key,
        )
        # Reject a reply that lists both records before it enters the history.
        t1_hit = matches_short_answer(t1_res["text"], rf"(?:code:\s*[*`]*)?NEBULA-{first}")
        if not t1_hit:
            raise ValueError(f"turn1 needle miss or ambiguous reply: {t1_res['text'][:80]!r}")

        t2_res = post_chat_completion(
            server_url=args.server_url,
            model=args.model,
            messages=[
                {"role": "user", "content": needle_prompt},
                {"role": "assistant", "content": t1_res["text"]},
                {
                    "role": "user",
                    "content": "Reply with ONLY the exact verification needle code for session beta-17.",
                },
            ],
            max_tokens=min(64, args.max_tokens),
            temperature=0.0,
            seed=args.seed,
            cache_prompt=True,
            answer_only=True,
            timeout=args.timeout,
            api_key=args.api_key,
        )
        t2_hit = matches_short_answer(t2_res["text"], rf"(?:code:\s*[*`]*)?NEBULA-{second}")
        if not t2_hit:
            errors.append(f"turn2 needle miss (reply={t2_res['text'][:80]!r})")
    except Exception as exc:
        errors.append(f"longctx_kvsnap request failed: {exc}")

    mem_after = adb.get_meminfo()
    health = check_device_health(adb, since_ts, errors)

    b_avail = mem_before.get("mem_available_mib")
    a_avail = mem_after.get("mem_available_mib")
    mem_rise_mib = round(b_avail - a_avail, 2) if (b_avail is not None and a_avail is not None) else None

    passed = len(errors) == 0 and t1_hit and t2_hit
    return {
        "verdict": "PASS" if passed else "FAIL",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "metrics": {
            "target_tokens": args.longctx_tokens,
            "turn1_prompt_tokens": t1_res.get("prompt_tokens") if t1_res else None,
            "turn1_ttft_ms": t1_res.get("ttft_ms") if t1_res else None,
            "turn1_wall_ms": t1_res.get("wall_ms") if t1_res else None,
            "turn1_needle_hit": t1_hit,
            "turn2_ttft_ms": t2_res.get("ttft_ms") if t2_res else None,
            "turn2_wall_ms": t2_res.get("wall_ms") if t2_res else None,
            "turn2_needle_hit": t2_hit,
            "turn2_cached_tokens": t2_res.get("cached_tokens") if t2_res else None,
            "snapshot_reload_checked": False,
            "mem_rise_mib": mem_rise_mib,
            "ssr_count": health["ssr_count"],
            "crash_count": health["crash_count"],
        },
        "health": health,
        "errors": errors,
    }


def run_suite_vlm(args: argparse.Namespace, adb: AdbClient) -> Dict[str, Any]:
    """Generate 64x64 geometric PNG in pure Python and verify multimodal VLM reply."""
    t0 = time.monotonic()
    mem_before = adb.get_meminfo()
    since_ts = adb.logcat_timestamp()
    errors: List[str] = []

    # Hold the question fixed so an image-independent reply cannot pass both.
    cases = {
        "red": ((235, 32, 32), r"\b(?:red|crimson|scarlet)\b|[红紅]"),
        "blue": ((24, 64, 235), r"\b(?:blue|azure)\b|[蓝藍]"),
    }
    results: List[Dict[str, Any]] = []
    for color, (rgb, _) in cases.items():
        png_bytes = make_checkerboard_png_bytes(accent=rgb)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What color are the nonwhite squares? Reply red or blue."},
                ],
            }
        ]
        try:
            result = post_chat_completion(
                server_url=args.server_url,
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=0.0,
                seed=args.seed,
                cache_prompt=False,
                answer_only=True,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            if result.get("http_status") != 200:
                errors.append(f"{color} VLM unexpected HTTP status: {result.get('http_status')}")
            pattern = rf"(?:(?:the )?(?:tiles|squares|nonwhite squares) are |(?:格子|方块)是)?(?:{cases[color][1]})(?:色的?)?"
            if not matches_short_answer(result["text"], pattern):
                errors.append(f"{color} VLM color miss or ambiguous reply: {result['text'][:80]!r}")
            results.append({"input_png_bytes": len(png_bytes), **result})
        except Exception as exc:
            errors.append(f"{color} VLM request failed: {exc}")
            break

    res = results[0] if results else None
    mem_after = adb.get_meminfo()
    health = check_device_health(adb, since_ts, errors)

    b_avail = mem_before.get("mem_available_mib")
    a_avail = mem_after.get("mem_available_mib")
    mem_rise_mib = round(b_avail - a_avail, 2) if (b_avail is not None and a_avail is not None) else None

    passed = len(errors) == 0 and len(results) == len(cases)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "metrics": {
            "input_png_bytes": res["input_png_bytes"] if res else 0,
            "control_reply_sha256": results[1].get("sha256") if len(results) > 1 else None,
            "http_status": res.get("http_status") if res else None,
            "ttft_ms": res.get("ttft_ms") if res else None,
            "wall_ms": res.get("wall_ms") if res else None,
            "output_chars": len(res.get("text", "")) if res else 0,
            "reply_sha256": res.get("sha256") if res else None,
            "mem_rise_mib": mem_rise_mib,
            "ssr_count": health["ssr_count"],
            "crash_count": health["crash_count"],
        },
        "health": health,
        "errors": errors,
    }


def run_suite_imagegen(args: argparse.Namespace, adb: AdbClient) -> Dict[str, Any]:
    """Generate via /v1/images/generations (or inspect --image-out PNG) and check dims + luma std."""
    t0 = time.monotonic()
    mem_before = adb.get_meminfo()
    since_ts = adb.logcat_timestamp()
    errors: List[str] = []

    image_url, image_key = image_endpoint(args)
    image_path = Path(args.image_out).expanduser() if args.image_out else None
    use_disk = (
        args.image_source == "file"
        or (args.image_source == "auto" and image_path is not None and image_path.is_file())
    )

    wall_ms: Optional[float] = None
    verification: Dict[str, Any] = {}

    try:
        if use_disk:
            if image_path is None or not image_path.is_file():
                raise FileNotFoundError(f"--image-out file not found: {args.image_out}")
            img_bytes = image_path.read_bytes()
        else:
            img_bytes, wall_ms = post_image_generation(
                server_url=image_url,
                model=args.image_model,
                prompt="A high-contrast ceramic teapot on a bright wooden desk",
                size=args.image_size,
                steps=args.image_steps,
                seed=args.seed,
                timeout=args.timeout,
                api_key=image_key,
            )
            wall_ms = round(wall_ms, 2)
            if image_path is not None:
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(img_bytes)

        verification = verify_generated_image_bytes(
            img_bytes,
            min_width=args.min_image_dim,
            min_height=args.min_image_dim,
            min_luma_std=args.min_luma_std,
            allow_pil=True,
        )
        if not verification["passed"] and verification.get("error"):
            errors.append(verification["error"])
    except Exception as exc:
        errors.append(f"imagegen check failed: {exc}")

    mem_after = adb.get_meminfo()
    health = check_device_health(adb, since_ts, errors)

    b_avail = mem_before.get("mem_available_mib")
    a_avail = mem_after.get("mem_available_mib")
    mem_rise_mib = round(b_avail - a_avail, 2) if (b_avail is not None and a_avail is not None) else None

    passed = len(errors) == 0 and bool(verification.get("passed"))
    return {
        "verdict": "PASS" if passed else "FAIL",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "metrics": {
            "source": "disk" if use_disk else "http",
            "width": verification.get("width", 0),
            "height": verification.get("height", 0),
            "luma_std": verification.get("luma_std", 0.0),
            "dynamic_range": verification.get("dynamic_range", 0.0),
            "sha256": verification.get("sha256"),
            "wall_ms": wall_ms,
            "mem_rise_mib": mem_rise_mib,
            "ssr_count": health["ssr_count"],
            "crash_count": health["crash_count"],
        },
        "health": health,
        "errors": errors,
    }


def run_suite_android_ui(args: argparse.Namespace, adb: AdbClient) -> Dict[str, Any]:
    """Run `adb shell am instrument -w -r ...` and parse test pass/fail counts."""
    t0 = time.monotonic()
    mem_before = adb.get_meminfo()
    since_ts = adb.logcat_timestamp()
    errors: List[str] = []

    if args.apk_test:
        apk_path = Path(args.apk_test).expanduser()
        if not apk_path.is_file():
            errors.append(f"--apk-test file not found: {apk_path}")
        else:
            try:
                adb.run("install", "-r", "-t", str(apk_path), timeout=args.timeout, check=True)
            except Exception as exc:
                errors.append(f"apk install failed: {exc}")

    parsed: Dict[str, Any] = {
        "passed": False,
        "tests_run": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "tests_skipped": 0,
        "returncode": -1,
        "summary_line": "",
        "error": None,
    }
    if not errors:
        instr_args = ["shell", "am", "instrument", "-w", "-r"]
        ui_filter = (args.ui_filter or "").strip()
        if ui_filter and ui_filter.lower() != "all":
            instr_args.extend(["-e", "class", ui_filter])
        instr_args.append(args.test_runner)
        try:
            proc = adb.run(*instr_args, timeout=args.timeout, check=False)
            combined = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
            parsed = parse_am_instrument_output(combined, returncode=proc.returncode, require_raw=True)
            if not parsed["passed"] and parsed.get("error"):
                errors.append(parsed["error"])
        except Exception as exc:
            errors.append(f"am instrument failed: {exc}")

    mem_after = adb.get_meminfo()
    health = check_device_health(adb, since_ts, errors)

    b_avail = mem_before.get("mem_available_mib")
    a_avail = mem_after.get("mem_available_mib")
    mem_rise_mib = round(b_avail - a_avail, 2) if (b_avail is not None and a_avail is not None) else None

    passed = len(errors) == 0 and bool(parsed.get("passed"))
    return {
        "verdict": "PASS" if passed else "FAIL",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "metrics": {
            "ui_filter": args.ui_filter,
            "test_runner": args.test_runner,
            "tests_run": parsed["tests_run"],
            "tests_passed": parsed["tests_passed"],
            "tests_failed": parsed["tests_failed"],
            "tests_skipped": parsed["tests_skipped"],
            "summary_line": parsed["summary_line"],
            "mem_rise_mib": mem_rise_mib,
            "ssr_count": health["ssr_count"],
            "crash_count": health["crash_count"],
        },
        "health": health,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Markdown & CLI Rendering
# ---------------------------------------------------------------------------

def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render concise Markdown summary for JSON report."""
    dev = report.get("device") or {}
    cfg = report.get("config") or {}
    lines: List[str] = [
        "# MobiInfer Device Regression Summary",
        "",
        f"- **Timestamp (UTC):** `{report.get('timestamp_utc', 'unknown')}`",
        f"- **Suite:** `{report.get('suite')}` (`{', '.join(report.get('suites_executed', []))}`)"
        + (" *(dry-run)*" if report.get("dry_run") else ""),
        f"- **Device:** serial=`{dev.get('serial') or 'none'}` adb_port=`{dev.get('adb_port', '5037')}`",
        f"- **Server URL:** `{cfg.get('server_url')}` | **Elapsed:** `{report.get('elapsed_s', 0):.2f}s`",
        f"- **Verdict:** `{report.get('verdict', 'FAIL')}`",
        "",
        "| Sub-Suite | Verdict | Elapsed | Key Metrics | Notes / Errors |",
        "|---|---|---:|---|---|",
    ]
    suites = report.get("suites") or {}
    for name, s in suites.items():
        m = s.get("metrics") or {}
        if s.get("verdict") == "DRY_RUN":
            detail = s.get("planned_action", "")
        elif name == "text_spec":
            sha_ok = "match" if m.get("sha256_match") else "MISMATCH"
            r1s = (m.get("r1_sha256") or "")[:10]
            tps = f"{m.get('decode_tps')} t/s" if m.get("decode_tps") is not None else "-"
            dmem = f"{m.get('mem_rise_mib')} MiB" if m.get("mem_rise_mib") is not None else "-"
            detail = f"sha256={sha_ok} (`{r1s}`), dec={tps}, ΔMem={dmem}"
        elif name == "longctx_kvsnap":
            detail = (
                f"tok~{m.get('target_tokens')}, "
                f"t1_ttft={m.get('turn1_ttft_ms')}ms (hit={m.get('turn1_needle_hit')}), "
                f"t2_ttft={m.get('turn2_ttft_ms')}ms (hit={m.get('turn2_needle_hit')}), "
                f"t2_cached={m.get('turn2_cached_tokens')}, disk restore not checked"
            )
        elif name == "vlm":
            detail = (
                f"http={m.get('http_status')}, ttft={m.get('ttft_ms')}ms, "
                f"chars={m.get('output_chars')}"
            )
        elif name == "imagegen":
            detail = (
                f"{m.get('width', 0)}x{m.get('height', 0)}, "
                f"luma_std={m.get('luma_std', 0):.2f}, src={m.get('source')}"
            )
        elif name == "android_ui":
            detail = (
                f"passed={m.get('tests_passed', 0)}/{m.get('tests_run', 0)}, "
                f"failed={m.get('tests_failed', 0)}, skipped={m.get('tests_skipped', 0)}"
            )
        else:
            detail = "-"
        if s.get("verdict") != "DRY_RUN":
            if (s.get("health") or {}).get("logcat_checked"):
                detail += f", SSR={m['ssr_count']}, crashes={m['crash_count']}"
            else:
                detail += ", SSR/crashes not checked"
        err_str = "; ".join(s.get("errors") or []) or "ok"
        lines.append(
            f"| `{name}` | `{s.get('verdict')}` | {s.get('elapsed_s', 0):.2f}s | {detail} | {err_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified, fast-runtime device regression suite for MobiInfer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL", ""),
        help="ADB device serial (optional for HTTP-only suites; overrides ANDROID_SERIAL).",
    )
    ap.add_argument(
        "--adb-port",
        default=os.environ.get("ANDROID_ADB_SERVER_PORT", "5037"),
        help="ADB server port.",
    )
    ap.add_argument(
        "--suite",
        choices=SUITE_CHOICES,
        default="quick",
        help="Regression suite to execute.",
    )
    ap.add_argument("--baseline", default="", help="Optional baseline JSON report for TPS/memory gate.")
    ap.add_argument("--max-tps-drop-pct", type=float, default=5.0, help="Max allowed decode TPS drop %% vs baseline.")
    ap.add_argument("--max-mem-rise-mib", type=float, default=200.0, help="Max allowed memory rise MiB vs baseline.")
    ap.add_argument("--server-url", default=DEFAULT_SERVER_URL, help="Chat API base URL or shared custom gateway.")
    ap.add_argument("--image-server-url", default="", help=(
        "Separate ImageGen API base URL. Defaults to port 8081 on localhost "
        "or the custom --server-url for a shared gateway."
    ))
    ap.add_argument("--apk-test", default="", help="Optional androidTest APK path to install before android_ui.")
    ap.add_argument("--json-out", default="", help="Optional output path for structured JSON report.")
    ap.add_argument("--md-out", default="", help="Optional output path for Markdown summary report.")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without touching device/HTTP.")

    # Tuning & sub-suite options
    ap.add_argument("--model", default="local-model", help="Text/VLM model identifier.")
    ap.add_argument("--image-model", default="", help="ImageGen model identifier (omit for the installed default).")
    ap.add_argument("--api-key", default="", help="Optional Bearer token for chat or a shared gateway.")
    ap.add_argument("--image-api-key", help="Bearer token for ImageGen. Separate services never inherit --api-key.")
    ap.add_argument("--max-tokens", type=int, default=64, help="Max completion tokens for quick smoke runs.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request / per-command timeout in seconds.")
    ap.add_argument("--cli-cmd", default="", help="Optional CLI command for text_spec instead of Local API.")
    ap.add_argument("--longctx-tokens", type=int, default=8192, help="Target prompt token count for longctx_kvsnap.")
    ap.add_argument("--image-out", default="", help="Path to inspect or save generated PNG for imagegen.")
    ap.add_argument(
        "--image-source",
        choices=("auto", "http", "file"),
        default="auto",
        help="ImageGen input source: 'file' inspects --image-out, 'http' calls /v1/images/generations.",
    )
    ap.add_argument("--image-size", default="256x256", help="ImageGen WxH size.")
    ap.add_argument("--image-steps", type=int, default=4, help="ImageGen denoising steps.")
    ap.add_argument("--min-image-dim", type=int, default=64, help="Minimum required generated image width/height.")
    ap.add_argument("--min-luma-std", type=float, default=5.0, help="Minimum required pixel luma std dev.")
    ap.add_argument(
        "--ui-filter",
        default=DEFAULT_UI_FILTER,
        help="Android instrumentation `-e class` filter (pass 'all' for full suite).",
    )
    ap.add_argument("--test-runner", default=DEFAULT_TEST_RUNNER, help="Android instrumentation runner component.")
    ap.add_argument("--package", default=DEFAULT_PACKAGE, help="Android target app package for logcat ANR filtering.")
    ap.add_argument("--skip-longctx", action="store_true", help="Skip longctx_kvsnap when running --suite full.")
    ap.add_argument("--skip-vlm", action="store_true", help="Skip vlm when running --suite full.")
    ap.add_argument("--skip-imagegen", action="store_true", help="Skip imagegen when running --suite full.")
    ap.add_argument("--skip-android-ui", action="store_true", help="Skip android_ui when running --suite full.")
    return ap


def _dry_run_action_summary(name: str, args: argparse.Namespace) -> str:
    if name == "text_spec":
        if args.cli_cmd:
            return f"cli_x2 seed={args.seed} ({args.cli_cmd})"
        return f"POST {build_api_url(args.server_url, '/chat/completions')} x2 (temp=0, seed={args.seed}, max_tokens={args.max_tokens})"
    if name == "longctx_kvsnap":
        return f"POST {build_api_url(args.server_url, '/chat/completions')} 2-turn distinct needles (~{args.longctx_tokens} tokens)"
    if name == "vlm":
        return f"POST {build_api_url(args.server_url, '/chat/completions')} x2 (64x64 red/blue PNG controls)"
    if name == "imagegen":
        if args.image_source == "file" or (args.image_source == "auto" and args.image_out and Path(args.image_out).is_file()):
            return f"inspect PNG {args.image_out} (>={args.min_image_dim}x{args.min_image_dim}, std>={args.min_luma_std})"
        return f"POST {build_api_url(image_endpoint(args)[0], '/images/generations')} size={args.image_size} steps={args.image_steps}"
    if name == "android_ui":
        flt = f"-e class {args.ui_filter} " if (args.ui_filter and args.ui_filter.lower() != "all") else ""
        return f"adb -P {args.adb_port}" + (f" -s {args.serial}" if args.serial else "") + f" shell am instrument -w -r {flt}{args.test_runner}"
    return name


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    plan = resolve_suite_plan(
        args.suite,
        skip_longctx=args.skip_longctx,
        skip_vlm=args.skip_vlm,
        skip_imagegen=args.skip_imagegen,
        skip_android_ui=args.skip_android_ui,
    )

    baseline_data: Optional[Dict[str, Any]] = None
    if args.baseline:
        bpath = Path(args.baseline).expanduser()
        if not bpath.is_file():
            print(f"ERROR: baseline JSON not found: {bpath}", file=sys.stderr)
            return 2
        baseline_data = json.loads(bpath.read_text(encoding="utf-8"))

    ts_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_suite_start = time.monotonic()

    suites_out: Dict[str, Any] = {}
    if args.dry_run:
        for name in plan:
            suites_out[name] = {
                "verdict": "DRY_RUN",
                "elapsed_s": 0.0,
                "planned_action": _dry_run_action_summary(name, args),
                "metrics": {},
                "errors": [],
            }
        verdict = "DRY_RUN"
    else:
        adb = AdbClient(serial=args.serial, adb_port=args.adb_port, package=args.package)
        for name in plan:
            if name == "text_spec":
                suites_out[name] = run_suite_text_spec(args, adb, baseline_data)
            elif name == "longctx_kvsnap":
                suites_out[name] = run_suite_longctx_kvsnap(args, adb)
            elif name == "vlm":
                suites_out[name] = run_suite_vlm(args, adb)
            elif name == "imagegen":
                suites_out[name] = run_suite_imagegen(args, adb)
            elif name == "android_ui":
                suites_out[name] = run_suite_android_ui(args, adb)
        all_ok = bool(suites_out) and all(s.get("verdict") == "PASS" for s in suites_out.values())
        verdict = "PASS" if all_ok else "FAIL"

    elapsed_s = round(time.monotonic() - t_suite_start, 3)
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": ts_utc,
        "suite": args.suite,
        "suites_executed": plan,
        "dry_run": bool(args.dry_run),
        "verdict": verdict,
        "elapsed_s": elapsed_s,
        "device": {
            "serial": args.serial,
            "adb_port": str(args.adb_port),
            "package": args.package,
        },
        "config": {
            "server_url": args.server_url,
            "model": args.model,
            "image_server_url": image_endpoint(args)[0],
            "image_model": args.image_model or None,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "longctx_tokens": args.longctx_tokens,
            "image_size": args.image_size,
            "image_steps": args.image_steps,
            "max_tps_drop_pct": args.max_tps_drop_pct,
            "max_mem_rise_mib": args.max_mem_rise_mib,
            "baseline": args.baseline or None,
        },
        "suites": suites_out,
    }

    md = render_markdown_report(report)
    if args.json_out:
        jp = Path(args.json_out).expanduser()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.md_out:
        mp = Path(args.md_out).expanduser()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8")

    print(md, flush=True)
    if args.dry_run:
        return 0
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
