#!/usr/bin/env python3
"""Repeatable L2 on-device regression harness for MiniMax-H3 (RGB + PCM + HTP + SSR).

Drives `h3_bench_cli` on a connected Android device via `adb` and enforces hard
regression gates:
  1. RGB24 Video Gate: exact byte size (`frames * width * height * 3`),
     non-black / non-flat (`std > 1.0`, `1.0 < mean < 254.0`), SHA-256,
     plus PSNR & max_channel_delta vs golden or A/B arm.
  2. 32 kHz Stereo PCM Audio Gate: exact finite float32/int16 sample check
     (`0 NaN`, `0 Inf`), non-silent RMS (`>= 1e-4`), peak (`<= 1.0` / non-clipped),
     SHA-256, plus Pearson correlation (`>= 0.999`) & `max_abs_diff` vs golden or
     A/B arm (catching #995-class audio corruption).
  3. HTP Coverage & Memory Gate: enables `SD_HEXAGON_VERBOSE=1`, parses both
     `HTP0 supports-op ...|(yes|no)` and `[opsup] ... unsupported: OP=N` plus
     per-runner `compute buffer size: ... MB(VRAM) on HTP0` from logs; verifies
     HTP op-support telemetry is observed when targeting HTP, enforces zero
     unexpected `CONCAT` CPU fallbacks, and (in `--ab-mlp-chunk` mode) enforces
     strict parity (`PSNR >= 40 dB`, `pcm_corr >= 0.9999`) plus peak compute-
     buffer reduction.
  4. Stability Gate: `rc == 0`, zero crash signatures, zero new CDSP/FastRPC SSRs
     in `dmesg` (when readable).

Presets:
  --preset quick (default): 256x160, 22 frames (17*1+5 grid), 1 step, single arm.
      Fast daily PR regression (~20-60s on Snapdragon HTP) covering the full
      DiT + Video 3D VAE + Audio 1D VAE + `op_repeat` DMA path. Pass
      `--ab-mlp-chunk auto` (or an explicit chunk size, e.g. `192`) to also run
      quick A/B token-chunk parity.
  --preset full: 512x288, 73 frames (17*4+5 grid), 2 steps, `--ab-mlp-chunk 2048`.
      Deeper release sign-off preset verifying >=15% peak compute-buffer reduction.

100% generic & public-repo clean: no hardcoded device serials, hostnames, or local paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import posixpath
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Presets & geometry helpers
# ---------------------------------------------------------------------------

DEFAULT_PROMPT = (
    "A sleek crimson sports car speeding along a sunlit coastal highway at golden hour, "
    "ocean waves crashing against rocky cliffs on the side, dynamic tracking shot, "
    "cinematic lighting, roaring V8 engine sound and rushing ocean wind."
)

PRESETS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "width": 256,
        "height": 160,
        "frames": 22,  # 17*1 + 5 (smallest full-chunk H3 temporal grid)
        "fps": 24,
        "steps": 1,
        "vae_tile_w": 256,
        "vae_tile_h": 160,
        "ab_mlp_chunk": 0,
        "min_buf_reduction_pct": 5.0,
    },
    "full": {
        "width": 512,
        "height": 288,
        "frames": 73,  # 17*4 + 5
        "fps": 24,
        "steps": 2,
        "vae_tile_w": 320,
        "vae_tile_h": 288,
        "ab_mlp_chunk": 2048,
        "min_buf_reduction_pct": 15.0,
    },
}

DEFAULT_MIN_RGB_STD = 1.0
DEFAULT_MIN_RGB_MEAN = 1.0
DEFAULT_MAX_RGB_MEAN = 254.0
DEFAULT_MIN_GOLDEN_PSNR_DB = 30.0
DEFAULT_MIN_AB_PSNR_DB = 40.0
DEFAULT_MIN_PCM_RMS = 1e-4
DEFAULT_MAX_PCM_PEAK = 1.0
DEFAULT_MIN_GOLDEN_PCM_CORR = 0.999
DEFAULT_MIN_AB_PCM_CORR = 0.9999

_DANGEROUS_REMOTE_ROOTS = frozenset({
    "/",
    "/data",
    "/data/local",
    "/data/local/tmp",
    "/sdcard",
    "/storage",
    "/system",
    "/vendor",
    "/tmp",
})

# Regexes for HTP log & stability scanning
# Matches both ggml-hexagon.cpp pipe-delimited format
# (`ggml-hex: HTP0 supports-op CONCAT|...|yes|no`) and space-delimited logs.
_RE_HTP_SUPPORTS_OP = re.compile(
    r"HTP(\d+)\s+supports-op\s+([A-Za-z0-9_]+)(?:\||[\s]+)[^\n]*\|(yes|no)\b",
    re.IGNORECASE,
)
# Matches ggml_hexagon_unsup_dump_and_reset() summary at GGML_LOG_INFO:
#   `[opsup] supported=1234 mm_rej_vtcm=0 mm_rej_unsup=0 unsupported: CONCAT=2 FOO=1`
_RE_HTP_OPSUP = re.compile(
    r"\[opsup\]\s+supported=(\d+)\b[^\n]*?\bunsupported:(.*)$",
    re.IGNORECASE,
)
_RE_OPSUP_ENTRY = re.compile(r"\b([A-Za-z0-9_]+)=(\d+)\b")
# Matches ggml_runner.cpp format:
#   `minimax_h3 compute buffer size: 842.15 MB(VRAM) on HTP0 (peak across 52 segments)`
_RE_SDCPP_RUNNER_HTP_BUF = re.compile(
    r"(?:\[sdcpp:[A-Z]\]\s*)?(?P<desc>[A-Za-z0-9_.-]+)\s+compute buffer size:\s*"
    r"(?P<mb>[0-9]+(?:\.[0-9]+)?)\s*(?:MiB|MB)\([^)]*\)\s+on\s+HTP(?P<dev>\d+)\b",
    re.IGNORECASE,
)
# Matches direct/legacy format: `HTP0 compute buffer size: 1234.56 MB`
_RE_HTP_COMPUTE_BUF = re.compile(
    r"HTP(?P<dev>\d+)\s+compute buffer size:\s*(?P<mb>[0-9]+(?:\.[0-9]+)?)\s*(?:MiB|MB)\b",
    re.IGNORECASE,
)
_RE_DIT_RUNNER_NAME = re.compile(r"(?:minimax[_-]?h3|dit|diffusion|unet)", re.IGNORECASE)
_RE_CRASH_SIGS = (
    re.compile(r"\bSIGSEGV\b"),
    re.compile(r"\bSIGABRT\b"),
    re.compile(r"\bSIGBUS\b"),
    re.compile(r"\bSIGFPE\b"),
    re.compile(r"Fatal signal \d+", re.IGNORECASE),
    re.compile(r"GGML_ASSERT\("),
    re.compile(r"Assertion .* failed", re.IGNORECASE),
    re.compile(r"\bfastrpc.*(?:error|fail|timeout)\b", re.IGNORECASE),
    re.compile(r"\bDSP error\b", re.IGNORECASE),
    re.compile(r"std::bad_alloc"),
    re.compile(r"\bsegmentation fault\b", re.IGNORECASE),
)
_RE_DMESG_SSR = re.compile(
    r"(?:"
    r"subsys[-_ ]?restart|"
    r"subsystem_restart|"
    r"cdsp[^\n]*(?:crash|fatal|restart|ssr|error|err_fatal|tlbmiss|reset)|"
    r"fastrpc[^\n]*(?:ssr|restart|crash|fatal|reset|crashed)|"
    r"remoteproc[^\n]*(?:crash|fatal|restart|recovering|stopped)|"
    r"q6v5[^\n]*(?:fatal|crash|wdog|restart)|"
    r"TLBMISS\s+RW|"
    r"err_fatal"
    r")",
    re.IGNORECASE,
)
_RE_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def _is_pos_inf(val: float) -> bool:
    return math.isinf(val) and val > 0.0


def _psnr_fails_gate(psnr_db: float, min_psnr_db: float) -> bool:
    """Return True if PSNR fails the gate (NaN, -inf, or finite < min_psnr_db)."""
    if math.isnan(psnr_db):
        return True
    if _is_pos_inf(psnr_db):
        return False
    return psnr_db < min_psnr_db


def _corr_fails_gate(corr: float, min_corr: float) -> bool:
    """Return True if Pearson correlation fails the gate (non-finite or < min_corr)."""
    return (not math.isfinite(corr)) or (corr < min_corr)


def _safe_round(val: Optional[float], ndigits: int) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(val, ndigits)


def _is_valid_sha256(val: Optional[str]) -> bool:
    return isinstance(val, str) and bool(_RE_SHA256_HEX.match(val))


def align32(value: int) -> int:
    if value <= 0:
        return 0
    return ((value + 31) // 32) * 32


def video_frames_to_latent_frames(frames: int) -> int:
    return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2


def estimate_h3_dit_tokens(width: int, height: int, frames: int) -> int:
    """Estimate MiniMax-H3 DiT sequence length (video patches + audio + text)."""
    latent_t = video_frames_to_latent_frames(frames)
    patch_w = max(1, width // 32)
    patch_h = max(1, height // 32)
    video_tokens = latent_t * patch_w * patch_h
    # Approximate audio tokens (~25/s) + text prompt tokens (~48)
    audio_tokens = max(16, int(round((frames / 24.0) * 25.0)))
    return video_tokens + audio_tokens + 48


def resolve_ab_mlp_chunk(spec: str, width: int, height: int, frames: int) -> int:
    raw = str(spec).strip().lower()
    if raw in ("", "0", "off", "none", "false"):
        return 0
    if raw == "auto":
        est_rows = estimate_h3_dit_tokens(width, height, frames)
        return max(64, align32(est_rows // 2))
    val = int(raw, 10)
    if val < 0:
        raise ValueError(f"--ab-mlp-chunk must be >= 0 or 'auto', got {spec!r}")
    return align32(val) if val > 0 else 0


def validate_remote_work_dir(raw_path: str) -> str:
    """Validate --remote-work-dir so cleanup can never delete system/shared roots."""
    if not raw_path or not raw_path.startswith("/"):
        raise ValueError(f"--remote-work-dir must be an absolute path, got {raw_path!r}")
    if any(part == ".." for part in raw_path.split("/")):
        raise ValueError(f"--remote-work-dir must not contain '..' components: {raw_path!r}")
    norm = posixpath.normpath(raw_path)
    if norm in _DANGEROUS_REMOTE_ROOTS or norm.count("/") < 3:
        raise ValueError(
            f"--remote-work-dir {raw_path!r} (normalized {norm!r}) is too broad; "
            "use a dedicated subdirectory such as /data/local/tmp/h3-regression-run"
        )
    return norm


# ---------------------------------------------------------------------------
# Pure-Python validation gates (unit-testable offline with zero phone)
# ---------------------------------------------------------------------------

@dataclass
class RgbGateResult:
    passed: bool
    actual_bytes: int
    expected_bytes: int
    mean: float
    std: float
    sha256: str
    hash_scope: str = "full_stream"  # "full_stream" | "keyframes_only" | "none"
    psnr_db: Optional[float] = None
    max_channel_delta: Optional[int] = None
    reasons: List[str] = field(default_factory=list)


def parse_ppm_rgb24(data: bytes) -> Tuple[int, int, bytes]:
    """Parse a binary P6 PPM image into (width, height, raw_rgb24)."""
    if not data.startswith(b"P6"):
        raise ValueError("not a P6 PPM file")
    idx = 2
    tokens: List[bytes] = []
    n = len(data)
    while len(tokens) < 3 and idx < n:
        while idx < n and data[idx] in b" \t\r\n":
            idx += 1
        if idx < n and data[idx] == ord("#"):
            while idx < n and data[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and data[idx] not in b" \t\r\n#":
            idx += 1
        if idx > start:
            tokens.append(data[start:idx])
    if len(tokens) != 3:
        raise ValueError("incomplete PPM header")
    width = int(tokens[0])
    height = int(tokens[1])
    maxval = int(tokens[2])
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid PPM dimensions {width}x{height}")
    if maxval != 255:
        raise ValueError(f"unsupported PPM maxval={maxval}")
    if idx >= n or data[idx] not in b" \t\r\n":
        raise ValueError("missing whitespace after PPM maxval")
    idx += 1
    payload = data[idx:]
    expected = width * height * 3
    if len(payload) != expected:
        raise ValueError(f"PPM payload length {len(payload)} != expected {expected}")
    return width, height, payload


def compute_rgb_mean_std(rgb: bytes) -> Tuple[float, float]:
    n = len(rgb)
    if n == 0:
        return 0.0, 0.0
    counts = [rgb.count(v) for v in range(256)]
    total = sum(counts)
    if total == 0:
        return 0.0, 0.0
    mean = sum(v * c for v, c in enumerate(counts)) / total
    var = sum(((v - mean) ** 2) * c for v, c in enumerate(counts)) / total
    return mean, math.sqrt(max(0.0, var))


def compute_rgb_psnr_and_max_delta(rgb_a: bytes, rgb_b: bytes) -> Tuple[float, int]:
    if len(rgb_a) != len(rgb_b) or not rgb_a:
        raise ValueError(f"RGB length mismatch: {len(rgb_a)} vs {len(rgb_b)}")
    if rgb_a == rgb_b:
        return float("inf"), 0
    sq_sum = 0
    max_delta = 0
    for a, b in zip(rgb_a, rgb_b):
        d = abs(a - b)
        if d > max_delta:
            max_delta = d
        sq_sum += d * d
    if sq_sum == 0:
        return float("inf"), 0
    mse = sq_sum / len(rgb_a)
    psnr = 10.0 * math.log10((255.0 * 255.0) / mse)
    return psnr, max_delta


def validate_rgb24_bytes(
    rgb: bytes,
    frames: int,
    width: int,
    height: int,
    *,
    actual_bytes_override: Optional[int] = None,
    sha256_override: Optional[str] = None,
    hash_scope: Optional[str] = None,
    ref_rgb: Optional[bytes] = None,
    psnr_db_override: Optional[float] = None,
    max_channel_delta_override: Optional[int] = None,
    min_std: float = DEFAULT_MIN_RGB_STD,
    min_mean: float = DEFAULT_MIN_RGB_MEAN,
    max_mean: float = DEFAULT_MAX_RGB_MEAN,
    min_psnr_db: Optional[float] = None,
    extra_reasons: Optional[Sequence[str]] = None,
) -> RgbGateResult:
    expected_bytes = int(frames) * int(width) * int(height) * 3
    actual_bytes = actual_bytes_override if actual_bytes_override is not None else len(rgb)

    if sha256_override:
        sha = sha256_override
        resolved_scope = hash_scope or (
            "full_stream" if (actual_bytes == expected_bytes and expected_bytes > 0) else "none"
        )
    elif rgb:
        sha = hashlib.sha256(rgb).hexdigest()
        if hash_scope:
            resolved_scope = hash_scope
        elif len(rgb) == expected_bytes and expected_bytes > 0:
            resolved_scope = "full_stream"
        else:
            resolved_scope = "keyframes_only"
    else:
        sha = ""
        resolved_scope = "none"

    mean, std = compute_rgb_mean_std(rgb)

    reasons: List[str] = list(extra_reasons or [])
    if expected_bytes <= 0 or actual_bytes != expected_bytes:
        reasons.append(f"rgb_byte_size_mismatch(actual={actual_bytes}, expected={expected_bytes})")
    if not rgb:
        reasons.append("rgb_sample_bytes_empty")
    else:
        if not (min_mean < mean < max_mean):
            reasons.append(f"rgb_mean_out_of_range(mean={mean:.3f}, range=({min_mean}, {max_mean}))")
        if std <= min_std:
            reasons.append(f"rgb_std_too_low(std={std:.3f} <= {min_std})")

    psnr_db = psnr_db_override
    max_delta = max_channel_delta_override
    if ref_rgb is not None:
        if len(ref_rgb) != len(rgb) or not rgb:
            reasons.append(f"rgb_ref_length_mismatch(actual={len(rgb)}, ref={len(ref_rgb)})")
        else:
            psnr_db, max_delta = compute_rgb_psnr_and_max_delta(rgb, ref_rgb)

    if min_psnr_db is not None and psnr_db is not None:
        if _psnr_fails_gate(psnr_db, min_psnr_db):
            reasons.append(f"rgb_psnr_below_gate(psnr_db={psnr_db}, gate={min_psnr_db:.3f})")

    return RgbGateResult(
        passed=len(reasons) == 0,
        actual_bytes=actual_bytes,
        expected_bytes=expected_bytes,
        mean=round(mean, 4),
        std=round(std, 4),
        sha256=sha,
        hash_scope=resolved_scope,
        psnr_db=_safe_round(psnr_db, 3),
        max_channel_delta=max_delta,
        reasons=reasons,
    )


@dataclass
class PcmGateResult:
    passed: bool
    sample_format: str
    sample_rate: int
    channels: int
    sample_count: int
    actual_bytes: int
    expected_bytes: int
    nan_count: int
    inf_count: int
    rms: float
    peak: float
    sha256: str
    pearson_corr: Optional[float] = None
    max_abs_diff: Optional[float] = None
    reasons: List[str] = field(default_factory=list)


def decode_pcm_samples(raw: bytes, sample_format: str = "f32") -> List[float]:
    if sample_format == "f32":
        if len(raw) % 4 != 0:
            raise ValueError(f"f32 PCM byte length {len(raw)} not divisible by 4")
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw))
    if sample_format == "s16":
        if len(raw) % 2 != 0:
            raise ValueError(f"s16 PCM byte length {len(raw)} not divisible by 2")
        n = len(raw) // 2
        ints = struct.unpack(f"<{n}h", raw)
        return [v / 32768.0 for v in ints]
    raise ValueError(f"unsupported sample_format={sample_format!r} (expected 'f32' or 's16')")


def compute_pcm_correlation_and_diff(
    samples_a: Sequence[float],
    samples_b: Sequence[float],
    channels: int = 2,
) -> Tuple[float, float]:
    if len(samples_a) != len(samples_b) or not samples_a:
        raise ValueError(f"PCM sample count mismatch: {len(samples_a)} vs {len(samples_b)}")
    max_abs_diff = 0.0
    for a, b in zip(samples_a, samples_b):
        if not math.isfinite(a) or not math.isfinite(b):
            return float("nan"), float("inf")
        d = abs(a - b)
        if d > max_abs_diff:
            max_abs_diff = d

    ch = max(1, int(channels))
    min_corr = 1.0
    for c in range(ch):
        xa = samples_a[c::ch]
        xb = samples_b[c::ch]
        n = len(xa)
        if n == 0:
            return float("nan"), max_abs_diff
        ma = sum(xa) / n
        mb = sum(xb) / n
        num = 0.0
        da = 0.0
        db = 0.0
        for va, vb in zip(xa, xb):
            ea = va - ma
            eb = vb - mb
            num += ea * eb
            da += ea * ea
            db += eb * eb
        corr = (num / math.sqrt(da * db)) if (da > 0.0 and db > 0.0) else 0.0
        if math.isnan(corr) or corr < min_corr:
            min_corr = corr
    return min_corr, max_abs_diff


def validate_pcm_bytes(
    raw: bytes,
    *,
    sample_rate: int = 32000,
    channels: int = 2,
    sample_count: Optional[int] = None,
    sample_format: str = "f32",
    ref_raw: Optional[bytes] = None,
    min_rms: float = DEFAULT_MIN_PCM_RMS,
    max_peak: float = DEFAULT_MAX_PCM_PEAK,
    min_corr: Optional[float] = None,
) -> PcmGateResult:
    bps = 4 if sample_format == "f32" else (2 if sample_format == "s16" else 0)
    reasons: List[str] = []
    if bps == 0:
        reasons.append(f"unsupported_pcm_format({sample_format})")
        return PcmGateResult(
            passed=False,
            sample_format=sample_format,
            sample_rate=sample_rate,
            channels=channels,
            sample_count=sample_count or 0,
            actual_bytes=len(raw),
            expected_bytes=0,
            nan_count=0,
            inf_count=0,
            rms=0.0,
            peak=0.0,
            sha256=(hashlib.sha256(raw).hexdigest() if raw else ""),
            reasons=reasons,
        )

    actual_bytes = len(raw)
    if sample_count is None:
        inferred = actual_bytes // (bps * max(1, channels))
        expected_bytes = inferred * bps * max(1, channels)
        sc = inferred
    else:
        sc = int(sample_count)
        expected_bytes = sc * bps * max(1, channels)

    sha = hashlib.sha256(raw).hexdigest() if actual_bytes > 0 else ""
    if actual_bytes == 0 or sc <= 0 or channels <= 0:
        reasons.append(f"pcm_empty(bytes={actual_bytes}, sample_count={sc}, channels={channels})")
    if actual_bytes != expected_bytes:
        reasons.append(f"pcm_byte_size_mismatch(actual={actual_bytes}, expected={expected_bytes})")

    samples: List[float] = []
    if actual_bytes > 0 and actual_bytes % bps == 0:
        samples = decode_pcm_samples(raw, sample_format=sample_format)

    nan_count = 0
    inf_count = 0
    sq_sum = 0.0
    peak = 0.0
    finite_n = 0
    for v in samples:
        if math.isnan(v):
            nan_count += 1
        elif math.isinf(v):
            inf_count += 1
        else:
            av = abs(v)
            if av > peak:
                peak = av
            sq_sum += v * v
            finite_n += 1

    rms = math.sqrt(sq_sum / finite_n) if finite_n > 0 else 0.0
    if nan_count > 0:
        reasons.append(f"pcm_nan_detected(count={nan_count})")
    if inf_count > 0:
        reasons.append(f"pcm_inf_detected(count={inf_count})")
    if rms < min_rms:
        reasons.append(f"pcm_silent_or_low_rms(rms={rms:.6g} < {min_rms:.6g})")
    if peak > max_peak:
        reasons.append(f"pcm_clipped(peak={peak:.6f} > {max_peak:.6f})")

    pearson_corr: Optional[float] = None
    max_abs_diff: Optional[float] = None
    if ref_raw is not None:
        if len(ref_raw) != len(raw) or not raw:
            reasons.append(f"pcm_ref_length_mismatch(actual={len(raw)}, ref={len(ref_raw)})")
        elif samples:
            ref_samples = decode_pcm_samples(ref_raw, sample_format=sample_format)
            pearson_corr, max_abs_diff = compute_pcm_correlation_and_diff(
                samples, ref_samples, channels=channels
            )
            if min_corr is not None and _corr_fails_gate(pearson_corr, min_corr):
                reasons.append(
                    f"pcm_corr_below_gate(corr={pearson_corr}, gate={min_corr:.6f})"
                )

    return PcmGateResult(
        passed=len(reasons) == 0,
        sample_format=sample_format,
        sample_rate=sample_rate,
        channels=channels,
        sample_count=sc,
        actual_bytes=actual_bytes,
        expected_bytes=expected_bytes,
        nan_count=nan_count,
        inf_count=inf_count,
        rms=round(rms, 6),
        peak=round(peak, 6),
        sha256=sha,
        pearson_corr=_safe_round(pearson_corr, 6),
        max_abs_diff=_safe_round(max_abs_diff, 6),
        reasons=reasons,
    )


def extract_golden_hashes(golden_doc: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Extract expected (rgb_sha256, pcm_sha256) from either flat JSON or --out-json report."""
    if not isinstance(golden_doc, dict):
        return None, None
    rgb_sha = golden_doc.get("rgb_sha256")
    pcm_sha = golden_doc.get("pcm_sha256")
    if isinstance(rgb_sha, str) or isinstance(pcm_sha, str):
        return (
            rgb_sha.strip().lower() if isinstance(rgb_sha, str) and rgb_sha.strip() else None,
            pcm_sha.strip().lower() if isinstance(pcm_sha, str) and pcm_sha.strip() else None,
        )
    arms = golden_doc.get("arms")
    if isinstance(arms, list) and arms and isinstance(arms[0], dict):
        arm0 = arms[0]
        r_obj = arm0.get("rgb")
        p_obj = arm0.get("pcm")
        r_val = r_obj.get("sha256") if isinstance(r_obj, dict) else None
        p_val = p_obj.get("sha256") if isinstance(p_obj, dict) else None
        return (
            r_val.strip().lower() if isinstance(r_val, str) and r_val.strip() else None,
            p_val.strip().lower() if isinstance(p_val, str) and p_val.strip() else None,
        )
    return None, None


def check_golden_reference(
    golden_doc: Dict[str, Any],
    rgb_gate: RgbGateResult,
    pcm_gate: PcmGateResult,
    *,
    compared: bool = False,
    min_psnr_db: Optional[float] = None,
    min_pcm_corr: Optional[float] = None,
) -> List[str]:
    """Compare actual RGB/PCM full-stream hashes against a golden reference JSON."""
    reasons: List[str] = []
    exp_rgb_sha, exp_pcm_sha = extract_golden_hashes(golden_doc)
    if not exp_rgb_sha and not exp_pcm_sha:
        return ["golden_json_missing_hashes(expected rgb_sha256/pcm_sha256 or arms[0].{rgb,pcm}.sha256)"]

    if exp_rgb_sha:
        if not _is_valid_sha256(rgb_gate.sha256):
            reasons.append("golden_actual_rgb_sha256_missing")
        elif rgb_gate.hash_scope != "full_stream":
            reasons.append(f"golden_actual_rgb_not_full_stream(scope={rgb_gate.hash_scope})")
        elif rgb_gate.sha256 != exp_rgb_sha:
            if min_psnr_db is None or not compared:
                reasons.append(
                    f"golden_rgb_sha256_mismatch(got={rgb_gate.sha256[:12]}, expected={exp_rgb_sha[:12]})"
                )

    if exp_pcm_sha:
        if not _is_valid_sha256(pcm_gate.sha256):
            reasons.append("golden_actual_pcm_sha256_missing")
        elif pcm_gate.sha256 != exp_pcm_sha:
            if min_pcm_corr is None or not compared:
                reasons.append(
                    f"golden_pcm_sha256_mismatch(got={pcm_gate.sha256[:12]}, expected={exp_pcm_sha[:12]})"
                )

    return reasons


@dataclass
class HtpLogSummary:
    unsupported_ops: Dict[str, int]
    concat_fallbacks: int
    supports_op_lines: int
    opsup_lines: int
    op_support_observed: bool
    peak_compute_buf_mb: Optional[float]
    dit_peak_compute_buf_mb: Optional[float]
    runner_peak_buf_mb: Dict[str, float]
    compute_buf_samples_mb: List[float]
    passed: bool
    reasons: List[str] = field(default_factory=list)


def parse_htp_log(
    log_text: str,
    *,
    allow_concat_fallback: int = 0,
    require_op_support_log: bool = False,
) -> HtpLogSummary:
    supp_unsupported: Dict[str, int] = {}
    opsup_unsupported: Dict[str, int] = {}
    supports_op_lines = 0
    opsup_lines = 0
    buf_samples: List[float] = []
    runner_peaks: Dict[str, float] = {}
    dit_samples: List[float] = []

    for line in log_text.splitlines():
        m_op = _RE_HTP_SUPPORTS_OP.search(line)
        if m_op:
            supports_op_lines += 1
            if m_op.group(3).lower() == "no":
                op_name = m_op.group(2).upper()
                supp_unsupported[op_name] = supp_unsupported.get(op_name, 0) + 1

        m_opsup = _RE_HTP_OPSUP.search(line)
        if m_opsup:
            opsup_lines += 1
            tail = m_opsup.group(2)
            for m_ent in _RE_OPSUP_ENTRY.finditer(tail):
                op_name = m_ent.group(1).upper()
                cnt = int(m_ent.group(2))
                opsup_unsupported[op_name] = opsup_unsupported.get(op_name, 0) + cnt

        m_runner = _RE_SDCPP_RUNNER_HTP_BUF.search(line)
        if m_runner:
            desc = m_runner.group("desc")
            mb = float(m_runner.group("mb"))
            buf_samples.append(mb)
            prev = runner_peaks.get(desc)
            if prev is None or mb > prev:
                runner_peaks[desc] = round(mb, 3)
            if _RE_DIT_RUNNER_NAME.search(desc) and "vae" not in desc.lower():
                dit_samples.append(mb)
            continue

        m_buf = _RE_HTP_COMPUTE_BUF.search(line)
        if m_buf:
            buf_samples.append(float(m_buf.group("mb")))

    # Merge supports-op and [opsup] counts without double-counting when both appear.
    all_ops = set(supp_unsupported) | set(opsup_unsupported)
    unsupported = {
        op: max(supp_unsupported.get(op, 0), opsup_unsupported.get(op, 0))
        for op in sorted(all_ops)
    }

    concat_fallbacks = unsupported.get("CONCAT", 0)
    op_support_observed = (supports_op_lines > 0) or (opsup_lines > 0)
    peak_mb = max(buf_samples) if buf_samples else None
    dit_peak_mb = max(dit_samples) if dit_samples else None

    reasons: List[str] = []
    if require_op_support_log and not op_support_observed:
        reasons.append("htp_op_support_log_not_observed(check SD_HEXAGON_VERBOSE=1)")
    if concat_fallbacks > allow_concat_fallback:
        reasons.append(
            f"htp_concat_fallback(count={concat_fallbacks} > allowed={allow_concat_fallback})"
        )

    return HtpLogSummary(
        unsupported_ops=unsupported,
        concat_fallbacks=concat_fallbacks,
        supports_op_lines=supports_op_lines,
        opsup_lines=opsup_lines,
        op_support_observed=op_support_observed,
        peak_compute_buf_mb=_safe_round(peak_mb, 3),
        dit_peak_compute_buf_mb=_safe_round(dit_peak_mb, 3),
        runner_peak_buf_mb=runner_peaks,
        compute_buf_samples_mb=[round(x, 3) for x in buf_samples],
        passed=len(reasons) == 0,
        reasons=reasons,
    )


@dataclass
class StabilityGateResult:
    passed: bool
    return_code: int
    crash_hits: List[str]
    dmesg_status: str
    new_ssr_lines: List[str]
    reasons: List[str] = field(default_factory=list)


def diff_dmesg_new_lines(before: str, after: str) -> List[str]:
    """Return lines appended to `after` since `before` using a multi-line non-empty anchor."""
    before_lines = [ln for ln in before.splitlines() if ln.strip()]
    after_lines = [ln for ln in after.splitlines() if ln.strip()]
    if not before_lines:
        return after_lines

    max_anchor = min(5, len(before_lines))
    for k in range(max_anchor, 0, -1):
        anchor = before_lines[-k:]
        # Search from the end for the full k-line suffix sequence.
        for idx in range(len(after_lines) - k, -1, -1):
            if after_lines[idx : idx + k] == anchor:
                return after_lines[idx + k :]

    before_set = set(before_lines)
    return [line for line in after_lines if line not in before_set]


def scan_dmesg_ssr(before: str, after: str) -> List[str]:
    new_lines = diff_dmesg_new_lines(before, after)
    return [line for line in new_lines if _RE_DMESG_SSR.search(line)]


def check_stability(
    return_code: int,
    log_text: str,
    *,
    dmesg_before: Optional[str] = None,
    dmesg_after: Optional[str] = None,
    dmesg_status: str = "skipped",
    extra_reasons: Optional[Sequence[str]] = None,
) -> StabilityGateResult:
    crash_hits: List[str] = []
    for line in log_text.splitlines():
        for rx in _RE_CRASH_SIGS:
            if rx.search(line):
                crash_hits.append(line.strip()[:200])
                break
        if len(crash_hits) >= 10:
            break

    new_ssr: List[str] = []
    if dmesg_status == "ok" and dmesg_before is not None and dmesg_after is not None:
        new_ssr = scan_dmesg_ssr(dmesg_before, dmesg_after)[:10]

    reasons: List[str] = list(extra_reasons or [])
    if return_code != 0:
        reasons.append(f"nonzero_exit_code(rc={return_code})")
    if crash_hits:
        reasons.append(f"crash_signatures_detected(count={len(crash_hits)})")
    if new_ssr:
        reasons.append(f"new_cdsp_fastrpc_ssr_detected(count={len(new_ssr)})")

    return StabilityGateResult(
        passed=len(reasons) == 0,
        return_code=return_code,
        crash_hits=crash_hits,
        dmesg_status=dmesg_status,
        new_ssr_lines=new_ssr,
        reasons=reasons,
    )


@dataclass
class AbComparisonResult:
    passed: bool
    mlp_token_chunk: int
    psnr_db: Optional[float]
    exact_rgb: bool
    max_channel_delta: Optional[int]
    pcm_corr: Optional[float]
    pcm_max_abs_diff: Optional[float]
    exact_pcm: bool
    arm_a_peak_buf_mb: Optional[float]
    arm_b_peak_buf_mb: Optional[float]
    buf_reduction_pct: Optional[float]
    min_buf_reduction_pct: float
    arm_a_concat_fallbacks: int
    arm_b_concat_fallbacks: int
    reasons: List[str] = field(default_factory=list)


def evaluate_ab_comparison(
    *,
    mlp_token_chunk: int,
    psnr_db: Optional[float],
    exact_rgb: bool,
    max_channel_delta: Optional[int],
    pcm_corr: Optional[float],
    pcm_max_abs_diff: Optional[float],
    exact_pcm: bool,
    arm_a_htp: HtpLogSummary,
    arm_b_htp: HtpLogSummary,
    min_psnr_db: float = DEFAULT_MIN_AB_PSNR_DB,
    min_pcm_corr: float = DEFAULT_MIN_AB_PCM_CORR,
    min_buf_reduction_pct: float = 15.0,
) -> AbComparisonResult:
    reasons: List[str] = []
    if not exact_rgb:
        if psnr_db is None:
            reasons.append("ab_missing_psnr_db")
        elif _psnr_fails_gate(psnr_db, min_psnr_db):
            reasons.append(f"ab_psnr_below_gate(psnr_db={psnr_db}, gate={min_psnr_db:.3f})")

    if not exact_pcm:
        if pcm_corr is None:
            reasons.append("ab_missing_pcm_corr")
        elif _corr_fails_gate(pcm_corr, min_pcm_corr):
            reasons.append(f"ab_pcm_corr_below_gate(corr={pcm_corr}, gate={min_pcm_corr:.6f})")

    if arm_b_htp.concat_fallbacks > 0 or arm_b_htp.concat_fallbacks > arm_a_htp.concat_fallbacks:
        reasons.append(
            f"ab_concat_fallback_regression(arm_a={arm_a_htp.concat_fallbacks}, "
            f"arm_b={arm_b_htp.concat_fallbacks})"
        )

    # Prefer DiT-specific HTP compute buffer when both arms report runner-level
    # breakdown (so short quick clips aren't masked by constant Video VAE buffer);
    # otherwise fall back to overall HTP0 peak compute buffer.
    use_dit = (
        arm_a_htp.dit_peak_compute_buf_mb is not None
        and arm_b_htp.dit_peak_compute_buf_mb is not None
    )
    ref_a_mb = arm_a_htp.dit_peak_compute_buf_mb if use_dit else arm_a_htp.peak_compute_buf_mb
    ref_b_mb = arm_b_htp.dit_peak_compute_buf_mb if use_dit else arm_b_htp.peak_compute_buf_mb

    buf_red_pct: Optional[float] = None
    if ref_a_mb is not None and ref_b_mb is not None and ref_a_mb > 0.0:
        buf_red_pct = (ref_a_mb - ref_b_mb) / ref_a_mb * 100.0
        if min_buf_reduction_pct > 0.0 and buf_red_pct < min_buf_reduction_pct:
            reasons.append(
                f"ab_peak_buf_reduction_below_gate(reduction={buf_red_pct:.2f}% < "
                f"{min_buf_reduction_pct:.2f}%, arm_a={ref_a_mb:.2f}MB, "
                f"arm_b={ref_b_mb:.2f}MB)"
            )
    elif min_buf_reduction_pct > 0.0:
        reasons.append("ab_missing_htp_peak_compute_buf_mb")

    return AbComparisonResult(
        passed=len(reasons) == 0,
        mlp_token_chunk=mlp_token_chunk,
        psnr_db=_safe_round(psnr_db, 3),
        exact_rgb=exact_rgb,
        max_channel_delta=max_channel_delta,
        pcm_corr=_safe_round(pcm_corr, 6),
        pcm_max_abs_diff=_safe_round(pcm_max_abs_diff, 6),
        exact_pcm=exact_pcm,
        arm_a_peak_buf_mb=_safe_round(ref_a_mb, 3),
        arm_b_peak_buf_mb=_safe_round(ref_b_mb, 3),
        buf_reduction_pct=_safe_round(buf_red_pct, 2),
        min_buf_reduction_pct=min_buf_reduction_pct,
        arm_a_concat_fallbacks=arm_a_htp.concat_fallbacks,
        arm_b_concat_fallbacks=arm_b_htp.concat_fallbacks,
        reasons=reasons,
    )


# ---------------------------------------------------------------------------
# ADB execution helpers
# ---------------------------------------------------------------------------

class AdbRunner:
    def __init__(self, adb_bin: str, serial: Optional[str], adb_port: Optional[int]):
        self.adb_bin = adb_bin
        self.serial = serial
        self.adb_port = adb_port

    def base_cmd(self) -> List[str]:
        cmd = [self.adb_bin]
        if self.adb_port is not None:
            cmd.extend(["-P", str(self.adb_port)])
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def run(
        self,
        args: Sequence[str],
        *,
        timeout: int = 120,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self.base_cmd() + list(args)
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"adb command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                f"stderr: {proc.stderr.strip()}"
            )
        return proc

    def shell(self, script: str, *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        return self.run(["shell", script], timeout=timeout, check=False)

    def pull(self, remote: str, local: Path, *, timeout: int = 120) -> bool:
        try:
            proc = self.run(["pull", remote, str(local)], timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return False
        return proc.returncode == 0 and local.is_file()

    def read_dmesg(self) -> Tuple[str, str]:
        try:
            proc = self.shell("dmesg 2>&1 || true", timeout=20)
        except subprocess.TimeoutExpired:
            return "unreadable", ""
        text = proc.stdout or ""
        lower = text.lower()
        if (
            proc.returncode != 0
            or "operation not permitted" in lower
            or "permission denied" in lower
            or "klogctl" in lower
        ):
            return "unreadable", ""
        return "ok", text


def _safe_parse_stat_bytes(stdout: Optional[str]) -> int:
    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    if not lines:
        return 0
    try:
        val = int(lines[-1], 10)
        return val if val > 0 else 0
    except ValueError:
        return 0


def run_single_arm(
    adb: AdbRunner,
    *,
    arm_name: str,
    remote_bin_dir: str,
    model_dir: str,
    remote_arm_dir: str,
    arch: str,
    width: int,
    height: int,
    frames: int,
    fps: int,
    steps: int,
    cfg: float,
    seed: int,
    max_vram: str,
    vae_tile_w: int,
    vae_tile_h: int,
    backend: str,
    params_backend: str,
    prompt: str,
    mlp_token_chunk: int,
    compare_golden_dir: Optional[str],
    save_golden_dir: Optional[str],
    skip_dmesg: bool,
    timeout_sec: int,
    allow_concat_fallback: int,
    min_psnr_db: Optional[float],
    min_pcm_corr: Optional[float],
    max_pcm_peak: float,
    golden_ref: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    dmesg_status = "skipped"
    dmesg_before: Optional[str] = None
    dmesg_after: Optional[str] = None
    if not skip_dmesg:
        dmesg_status, dmesg_before = adb.read_dmesg()

    # Patched sdcpp/imagegen Hexagon backend reads SD_HEXAGON_VERBOSE (legacy
    # GGML_HEXAGON_VERBOSE is intentionally ignored by ggml-hexagon-sd-config.h).
    env_parts = [
        f"LD_LIBRARY_PATH={shlex.quote(remote_bin_dir)}",
        f"ADSP_LIBRARY_PATH={shlex.quote(remote_bin_dir + ';/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp')}",
        "SD_HEXAGON_VERBOSE=1",
    ]
    if mlp_token_chunk > 0:
        env_parts.append(f"SD_H3_MLP_TOKEN_CHUNK={mlp_token_chunk}")

    cli_parts = [
        f"{shlex.quote(remote_bin_dir.rstrip('/') + '/h3_bench_cli')}",
        "--models-dir", shlex.quote(model_dir),
        "--out-dir", shlex.quote(remote_arm_dir),
        "--arch", shlex.quote(arch),
        "--backend", shlex.quote(backend),
        "--params-backend", shlex.quote(params_backend),
        "--max-vram", shlex.quote(max_vram),
        "--width", str(width),
        "--height", str(height),
        "--frames", str(frames),
        "--fps", str(fps),
        "--steps", str(steps),
        "--cfg", str(cfg),
        "--seed", str(seed),
        "--vae-tile-w", str(vae_tile_w),
        "--vae-tile-h", str(vae_tile_h),
        "--prompt", shlex.quote(prompt),
    ]
    prep_parts = [f"rm -rf {shlex.quote(remote_arm_dir)} && mkdir -p {shlex.quote(remote_arm_dir)}"]
    if save_golden_dir:
        prep_parts.append(
            f"rm -rf {shlex.quote(save_golden_dir)} && mkdir -p {shlex.quote(save_golden_dir)}"
        )
        cli_parts.extend(["--save-golden-dir", shlex.quote(save_golden_dir)])
    if compare_golden_dir:
        cli_parts.extend(["--compare-golden-dir", shlex.quote(compare_golden_dir)])

    remote_log = f"{remote_arm_dir}/run.log"
    shell_cmd = (
        f"{' && '.join(prep_parts)} && "
        f"{' '.join(env_parts)} {' '.join(cli_parts)} > {shlex.quote(remote_log)} 2>&1"
    )

    t0 = time.monotonic()
    stab_extra_reasons: List[str] = []
    proc_stdout = ""
    proc_stderr = ""
    try:
        proc = adb.shell(shell_cmd, timeout=timeout_sec)
        rc = proc.returncode
        proc_stdout = proc.stdout or ""
        proc_stderr = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        rc = 124
        stab_extra_reasons.append(f"arm_timeout(timeout_sec={timeout_sec})")
        if isinstance(exc.stdout, str):
            proc_stdout = exc.stdout
        elif isinstance(exc.stdout, bytes):
            proc_stdout = exc.stdout.decode("utf-8", errors="replace")
        if isinstance(exc.stderr, str):
            proc_stderr = exc.stderr
        elif isinstance(exc.stderr, bytes):
            proc_stderr = exc.stderr.decode("utf-8", errors="replace")
    wall_s = round(time.monotonic() - t0, 3)

    if dmesg_status == "ok":
        after_status, dmesg_after = adb.read_dmesg()
        if after_status != "ok":
            dmesg_status = after_status

    with tempfile.TemporaryDirectory(prefix=f"h3-reg-{arm_name}-") as tmpdir:
        tmp = Path(tmpdir)
        local_log = tmp / "run.log"
        if adb.pull(remote_log, local_log, timeout=60):
            log_text = local_log.read_text(encoding="utf-8", errors="replace")
        else:
            log_text = proc_stdout + "\n" + proc_stderr

        local_metrics = tmp / "metrics.json"
        metrics: Dict[str, Any] = {}
        metrics_reasons: List[str] = []
        if adb.pull(f"{remote_arm_dir}/metrics.json", local_metrics, timeout=30):
            try:
                parsed = json.loads(local_metrics.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    metrics = parsed
                else:
                    metrics_reasons.append("metrics_json_not_object")
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                metrics_reasons.append(f"metrics_json_parse_error({exc})")
        else:
            metrics_reasons.append("metrics_json_missing")

        stability = check_stability(
            rc,
            log_text,
            dmesg_before=dmesg_before,
            dmesg_after=dmesg_after,
            dmesg_status=dmesg_status,
            extra_reasons=stab_extra_reasons + metrics_reasons,
        )
        require_htp_ops = "htp" in backend.lower()
        htp = parse_htp_log(
            log_text,
            allow_concat_fallback=allow_concat_fallback,
            require_op_support_log=require_htp_ops,
        )

        # Validate RGB24 output without fabricating sizes when save_golden_dir was requested.
        expected_rgb_bytes = frames * width * height * 3
        actual_rgb_bytes = 0
        rgb_sample_bytes = b""
        rgb_extra_reasons: List[str] = []
        rgb_hash_scope = "none"

        if save_golden_dir:
            try:
                stat_proc = adb.shell(
                    f"stat -c %s {shlex.quote(save_golden_dir + '/golden_rgb.bin')} 2>/dev/null || true",
                    timeout=15,
                )
                actual_rgb_bytes = _safe_parse_stat_bytes(stat_proc.stdout)
            except subprocess.TimeoutExpired:
                actual_rgb_bytes = 0
                rgb_extra_reasons.append("rgb_stat_timeout")

            if actual_rgb_bytes == 0:
                rgb_extra_reasons.append("rgb_dump_missing_or_empty")
            elif actual_rgb_bytes <= 16 * 1024 * 1024:
                local_rgb = tmp / "golden_rgb.bin"
                if adb.pull(f"{save_golden_dir}/golden_rgb.bin", local_rgb, timeout=60):
                    rgb_sample_bytes = local_rgb.read_bytes()
                    if len(rgb_sample_bytes) == expected_rgb_bytes and expected_rgb_bytes > 0:
                        rgb_hash_scope = "full_stream"
                else:
                    rgb_extra_reasons.append("rgb_dump_pull_failed")

        if not rgb_sample_bytes and (not save_golden_dir or actual_rgb_bytes > 16 * 1024 * 1024):
            # For >16 MiB clips (or when no raw dump was requested), inspect PPM keyframes for mean/std.
            kf_chunks: List[bytes] = []
            for kf in ("frame_first.ppm", "frame_mid.ppm", "frame_last.ppm"):
                local_kf = tmp / kf
                if adb.pull(f"{remote_arm_dir}/{kf}", local_kf, timeout=30):
                    try:
                        _, _, raw_kf = parse_ppm_rgb24(local_kf.read_bytes())
                        kf_chunks.append(raw_kf)
                    except (ValueError, OSError) as exc:
                        rgb_extra_reasons.append(f"ppm_parse_failed({kf}: {exc})")
            rgb_sample_bytes = b"".join(kf_chunks)
            if not save_golden_dir and actual_rgb_bytes == 0 and metrics:
                actual_rgb_bytes = (
                    int(metrics.get("frames", 0))
                    * int(metrics.get("width", 0))
                    * int(metrics.get("height", 0))
                    * 3
                )

        quality = metrics.get("quality", {}) if isinstance(metrics.get("quality"), dict) else {}
        compared = bool(quality.get("compared"))
        raw_cli_rgb_sha = quality.get("rgb_sha256")
        cli_rgb_sha = raw_cli_rgb_sha.strip().lower() if isinstance(raw_cli_rgb_sha, str) and raw_cli_rgb_sha.strip() else None

        if cli_rgb_sha and actual_rgb_bytes == expected_rgb_bytes and expected_rgb_bytes > 0:
            rgb_hash_scope = "full_stream"
        elif rgb_sample_bytes and rgb_hash_scope == "none":
            rgb_hash_scope = "keyframes_only"

        cli_psnr = quality.get("psnr_db")
        if not compared:
            cli_psnr_val: Optional[float] = None
        elif quality.get("exact_rgb") is True and actual_rgb_bytes == expected_rgb_bytes and expected_rgb_bytes > 0:
            cli_psnr_val = float("inf")
        elif cli_psnr is not None:
            cli_psnr_val = float(cli_psnr)
        else:
            cli_psnr_val = None
        cli_max_delta = quality.get("max_channel_delta") if compared else None

        rgb_gate = validate_rgb24_bytes(
            rgb_sample_bytes,
            frames,
            width,
            height,
            actual_bytes_override=actual_rgb_bytes,
            sha256_override=cli_rgb_sha,
            hash_scope=rgb_hash_scope,
            psnr_db_override=cli_psnr_val,
            max_channel_delta_override=(int(cli_max_delta) if cli_max_delta is not None else None),
            min_psnr_db=(min_psnr_db if compared else None),
            extra_reasons=rgb_extra_reasons,
        )

        # Pull PCM bytes (32 kHz stereo float32 is small: ~256 KB/s).
        # Never fabricate actual_bytes or peak=0.0 if save_golden_dir was requested and dump is missing!
        sr = int(metrics.get("sample_rate", 32000) or 32000)
        ch = int(metrics.get("channels", 2) or 2)
        sc = int(metrics.get("sample_count", 0) or 0)
        pcm_raw = b""
        if save_golden_dir:
            local_pcm = tmp / "golden_pcm.bin"
            if adb.pull(f"{save_golden_dir}/golden_pcm.bin", local_pcm, timeout=30):
                pcm_raw = local_pcm.read_bytes()

        if pcm_raw:
            pcm_gate = validate_pcm_bytes(
                pcm_raw,
                sample_rate=sr,
                channels=ch,
                sample_count=(sc if sc > 0 else None),
                sample_format="f32",
                max_peak=max_pcm_peak,
            )
        elif save_golden_dir:
            pcm_gate = PcmGateResult(
                passed=False,
                sample_format="f32",
                sample_rate=sr,
                channels=ch,
                sample_count=sc,
                actual_bytes=0,
                expected_bytes=sc * ch * 4,
                nan_count=int(quality.get("pcm_nan_inf", 0)),
                inf_count=0,
                rms=0.0,
                peak=0.0,
                sha256="",
                reasons=["pcm_dump_missing_or_empty"],
            )
        else:
            cli_nan_inf = int(quality.get("pcm_nan_inf", 0))
            rms_dbs = quality.get("pcm_rms_db", [-120.0, -120.0])
            lin_rms = max(10.0 ** (float(x) / 20.0) for x in rms_dbs) if rms_dbs else 0.0
            pcm_reasons: List[str] = []
            if sc <= 0 or ch <= 0:
                pcm_reasons.append(f"pcm_missing(sample_count={sc}, channels={ch})")
            if cli_nan_inf > 0:
                pcm_reasons.append(f"pcm_nan_inf_detected(count={cli_nan_inf})")
            if lin_rms < DEFAULT_MIN_PCM_RMS:
                pcm_reasons.append(f"pcm_silent_or_low_rms(rms={lin_rms:.6g})")
            raw_cli_pcm_sha = quality.get("pcm_sha256")
            pcm_sha = raw_cli_pcm_sha.strip().lower() if isinstance(raw_cli_pcm_sha, str) else ""
            pcm_gate = PcmGateResult(
                passed=len(pcm_reasons) == 0,
                sample_format="f32",
                sample_rate=sr,
                channels=ch,
                sample_count=sc,
                actual_bytes=sc * ch * 4,
                expected_bytes=sc * ch * 4,
                nan_count=cli_nan_inf,
                inf_count=0,
                rms=round(lin_rms, 6),
                peak=0.0,
                sha256=pcm_sha,
                reasons=pcm_reasons,
            )

        if compared:
            corr_raw = quality.get("pcm_corr_min")
            diff_raw = quality.get("pcm_max_abs_diff")
            if corr_raw is not None:
                corr_val = float(corr_raw)
                pcm_gate.pearson_corr = _safe_round(corr_val, 6)
                if min_pcm_corr is not None and _corr_fails_gate(corr_val, min_pcm_corr):
                    pcm_gate.passed = False
                    pcm_gate.reasons.append(
                        f"pcm_corr_below_gate(corr={corr_val}, gate={min_pcm_corr:.6f})"
                    )
            if diff_raw is not None:
                pcm_gate.max_abs_diff = _safe_round(float(diff_raw), 6)

        golden_reasons: List[str] = []
        if golden_ref is not None:
            golden_reasons = check_golden_reference(
                golden_ref,
                rgb_gate,
                pcm_gate,
                compared=compared,
                min_psnr_db=min_psnr_db,
                min_pcm_corr=min_pcm_corr,
            )

        arm_passed = (
            stability.passed
            and htp.passed
            and rgb_gate.passed
            and pcm_gate.passed
            and len(golden_reasons) == 0
        )

        return {
            "arm": arm_name,
            "mlp_token_chunk": mlp_token_chunk,
            "passed": arm_passed,
            "wall_seconds": wall_s,
            "init_seconds": metrics.get("init_seconds"),
            "generate_seconds": metrics.get("generate_seconds"),
            "peak_process_rss_kib": metrics.get("peak_process_rss_kib"),
            "stability": asdict(stability),
            "htp": asdict(htp),
            "rgb": asdict(rgb_gate),
            "pcm": asdict(pcm_gate),
            "cli_quality": quality,
            "golden_reasons": golden_reasons,
        }


def format_summary_table(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    cfg = report["config"]
    lines.append("=" * 88)
    lines.append(
        f"MiniMax-H3 On-Device Regression ({cfg['preset']}): "
        f"{cfg['width']}x{cfg['height']} x {cfg['frames']}f, {cfg['steps']} step(s), "
        f"arch={cfg['arch']}, seed={cfg['seed']}"
    )
    lines.append("=" * 88)
    header = (
        f"{'Arm':<14} {'Status':<6} {'Wall(s)':>7} {'Gen(s)':>7} "
        f"{'RGB mean/std':>13} {'PCM rms/pk':>15} {'HTP MB':>8} {'OpLog':>5} {'CONCAT':>6} {'SSR':>3}"
    )
    lines.append(header)
    lines.append("-" * 88)
    for arm in report["arms"]:
        rgb = arm["rgb"]
        pcm = arm["pcm"]
        htp = arm["htp"]
        stab = arm["stability"]
        status = "PASS" if arm["passed"] else "FAIL"
        gen_s = arm.get("generate_seconds")
        gen_str = f"{gen_s:.1f}" if isinstance(gen_s, (int, float)) else "-"
        buf_mb = htp.get("peak_compute_buf_mb")
        buf_str = f"{buf_mb:.1f}" if isinstance(buf_mb, (int, float)) else "-"
        rgb_str = f"{rgb['mean']:.1f}/{rgb['std']:.1f}"
        pcm_str = f"{pcm['rms']:.4f}/{pcm['peak']:.2f}"
        oplog_str = "yes" if htp.get("op_support_observed") else "no"
        lines.append(
            f"{arm['arm']:<14} {status:<6} {arm['wall_seconds']:>7.1f} {gen_str:>7} "
            f"{rgb_str:>13} {pcm_str:>15} {buf_str:>8} {oplog_str:>5} {htp['concat_fallbacks']:>6} "
            f"{len(stab['new_ssr_lines']):>3}"
        )
    ab = report.get("ab_comparison")
    if ab:
        lines.append("-" * 88)
        ab_status = "PASS" if ab["passed"] else "FAIL"
        psnr_str = "INF(exact)" if ab["exact_rgb"] else (
            f"{ab['psnr_db']:.2f}dB" if ab["psnr_db"] is not None else "N/A"
        )
        corr_str = "1.000000(exact)" if ab["exact_pcm"] else (
            f"{ab['pcm_corr']:.6f}" if ab["pcm_corr"] is not None else "N/A"
        )
        red_str = (
            f"{ab['buf_reduction_pct']:+.2f}%"
            if ab["buf_reduction_pct"] is not None
            else "N/A"
        )
        lines.append(
            f"A/B Chunk={ab['mlp_token_chunk']} [{ab_status}]: "
            f"PSNR={psnr_str} max_delta={ab['max_channel_delta']} | "
            f"PCM_corr={corr_str} | HTP_peak_delta={red_str} "
            f"(gate>={ab['min_buf_reduction_pct']:.1f}%)"
        )
        if ab["reasons"]:
            lines.append("  A/B fail reasons: " + "; ".join(ab["reasons"]))

    for arm in report["arms"]:
        all_reasons = (
            arm["stability"]["reasons"]
            + arm["htp"]["reasons"]
            + arm["rgb"]["reasons"]
            + arm["pcm"]["reasons"]
            + arm.get("golden_reasons", [])
        )
        if all_reasons:
            lines.append(f"  [{arm['arm']}] fail reasons: " + "; ".join(all_reasons))

    lines.append("=" * 88)
    lines.append(
        f"OVERALL VERDICT: {'PASS' if report['passed'] else 'FAIL'} "
        f"(total_wall={report['total_wall_seconds']:.1f}s)"
    )
    lines.append("=" * 88)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Repeatable L2 on-device MiniMax-H3 regression harness (RGB + PCM + HTP + SSR)."
    )
    p.add_argument(
        "--preset",
        choices=("quick", "full"),
        default="quick",
        help="quick (default: 256x160 22f 1-step single arm, ~20-60s) or full (512x288 73f 2-step A/B chunk=2048).",
    )
    p.add_argument("--adb", default=os.environ.get("ADB", "adb"), help="Path to adb binary.")
    p.add_argument(
        "--adb-port",
        type=int,
        default=(
            int(os.environ["ANDROID_ADB_SERVER_PORT"])
            if os.environ.get("ANDROID_ADB_SERVER_PORT", "").isdigit()
            else None
        ),
        help="Optional ADB server port (default: adb's own default or $ANDROID_ADB_SERVER_PORT).",
    )
    p.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL", ""),
        help="Target Android device serial (default: $ANDROID_SERIAL).",
    )
    p.add_argument(
        "--remote-bin-dir",
        required=True,
        help="On-device directory holding h3_bench_cli, libimagegen.so, libstable-diffusion.so, and libggml-htp-img-vXX.so.",
    )
    p.add_argument(
        "--model-dir",
        required=True,
        help="On-device directory holding the MiniMax-H3 model bundle.",
    )
    p.add_argument(
        "--remote-work-dir",
        default="/data/local/tmp/h3-regression-run",
        help="Temporary on-device workspace parent for per-run subdir (cleaned up on exit unless --keep-remote-artifacts).",
    )
    p.add_argument("--arch", choices=("v79", "v81", "v85"), default="v81", help="Hexagon HTP arch.")
    p.add_argument("--width", type=int, default=None, help="Video width (multiple of 32).")
    p.add_argument("--height", type=int, default=None, help="Video height (multiple of 32).")
    p.add_argument("--frames", type=int, default=None, help="Video frame count (17*k + 5 grid, e.g. 22 or 73).")
    p.add_argument("--fps", type=int, default=None, help="Video FPS (default: 24).")
    p.add_argument("--steps", type=int, default=None, help="Diffusion steps (default: 1 in quick, 2 in full).")
    p.add_argument("--cfg", type=float, default=1.0, help="CFG scale (default: 1.0).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    p.add_argument("--max-vram", default="4", help="max_vram budget in GiB (default: 4).")
    p.add_argument("--vae-tile-w", type=int, default=None, help="Video VAE tile width.")
    p.add_argument("--vae-tile-h", type=int, default=None, help="Video VAE tile height.")
    p.add_argument("--backend", default="diffusion=HTP0,te=cpu,vae=HTP0", help="Backend placement string.")
    p.add_argument("--params-backend", default="diffusion=disk,te=cpu,vae=disk", help="Params backend string.")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt string.")
    p.add_argument(
        "--ab-mlp-chunk",
        default=None,
        help="Enable A/B SD_H3_MLP_TOKEN_CHUNK parity run ('0' off, 'auto', or integer tokens; default: 0 in quick, 2048 in full).",
    )
    p.add_argument(
        "--golden-json",
        default="",
        help="Optional golden JSON file (flat {rgb_sha256, pcm_sha256} or prior --out-json report).",
    )
    p.add_argument("--out-json", default="", help="Path to write structured JSON report.")
    p.add_argument("--skip-dmesg", action="store_true", help="Skip dmesg CDSP/FastRPC SSR checks.")
    p.add_argument("--keep-remote-artifacts", action="store_true", help="Keep remote work directory after completion.")
    p.add_argument("--timeout-sec", type=int, default=900, help="Per-arm ADB execution timeout in seconds.")
    p.add_argument("--min-psnr-db", type=float, default=DEFAULT_MIN_GOLDEN_PSNR_DB, help="Golden PSNR gate (dB).")
    p.add_argument("--ab-min-psnr-db", type=float, default=DEFAULT_MIN_AB_PSNR_DB, help="A/B chunk PSNR gate (dB).")
    p.add_argument("--min-pcm-corr", type=float, default=DEFAULT_MIN_GOLDEN_PCM_CORR, help="Golden PCM Pearson gate.")
    p.add_argument("--ab-min-pcm-corr", type=float, default=DEFAULT_MIN_AB_PCM_CORR, help="A/B chunk PCM Pearson gate.")
    p.add_argument("--max-pcm-peak", type=float, default=DEFAULT_MAX_PCM_PEAK, help="Maximum allowed PCM peak amplitude.")
    p.add_argument(
        "--min-buf-reduction-pct",
        type=float,
        default=None,
        help="Minimum HTP0 peak compute buffer reduction %% in A/B chunk mode (default: 5%% in quick, 15%% in full; 0 disables).",
    )
    p.add_argument("--allow-concat-fallback", type=int, default=0, help="Allowed HTP0 CONCAT CPU fallback count (default: 0).")
    return p


def resolve_effective_config(args: argparse.Namespace) -> Dict[str, Any]:
    preset = PRESETS[args.preset]
    width = args.width if args.width is not None else preset["width"]
    height = args.height if args.height is not None else preset["height"]
    frames = args.frames if args.frames is not None else preset["frames"]
    fps = args.fps if args.fps is not None else preset["fps"]
    steps = args.steps if args.steps is not None else preset["steps"]
    vae_tile_w = args.vae_tile_w if args.vae_tile_w is not None else min(width, preset["vae_tile_w"])
    vae_tile_h = args.vae_tile_h if args.vae_tile_h is not None else min(height, preset["vae_tile_h"])

    if width <= 0 or height <= 0 or width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"width and height must be positive multiples of 32, got {width}x{height}")
    if frames < 5:
        raise ValueError(f"frames must be >= 5, got {frames}")
    if steps <= 0:
        raise ValueError(f"steps must be >= 1, got {steps}")

    remote_work_dir = validate_remote_work_dir(args.remote_work_dir)
    ab_spec = args.ab_mlp_chunk if args.ab_mlp_chunk is not None else str(preset["ab_mlp_chunk"])
    ab_mlp_chunk = resolve_ab_mlp_chunk(ab_spec, width, height, frames)
    min_buf_red = (
        args.min_buf_reduction_pct
        if args.min_buf_reduction_pct is not None
        else float(preset["min_buf_reduction_pct"])
    )

    return {
        "preset": args.preset,
        "arch": args.arch,
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "steps": steps,
        "cfg": args.cfg,
        "seed": args.seed,
        "max_vram": str(args.max_vram),
        "vae_tile_w": vae_tile_w,
        "vae_tile_h": vae_tile_h,
        "backend": args.backend,
        "params_backend": args.params_backend,
        "remote_work_dir": remote_work_dir,
        "ab_mlp_chunk": ab_mlp_chunk,
        "min_buf_reduction_pct": min_buf_red,
        "estimated_dit_tokens": estimate_h3_dit_tokens(width, height, frames),
    }


def _arm_rgb_exact_eligible(arm: Dict[str, Any]) -> bool:
    rgb = arm.get("rgb") or {}
    return (
        rgb.get("actual_bytes", 0) > 0
        and rgb.get("actual_bytes") == rgb.get("expected_bytes")
        and rgb.get("hash_scope") == "full_stream"
        and _is_valid_sha256(rgb.get("sha256"))
    )


def _arm_pcm_exact_eligible(arm: Dict[str, Any]) -> bool:
    pcm = arm.get("pcm") or {}
    return (
        pcm.get("actual_bytes", 0) > 0
        and pcm.get("actual_bytes") == pcm.get("expected_bytes")
        and _is_valid_sha256(pcm.get("sha256"))
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        cfg = resolve_effective_config(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    golden_ref: Optional[Dict[str, Any]] = None
    if args.golden_json:
        try:
            loaded = json.loads(Path(args.golden_json).read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                print("ERROR: --golden-json must contain a JSON object", file=sys.stderr)
                return 2
            golden_ref = loaded
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: failed to read --golden-json {args.golden_json!r}: {exc}", file=sys.stderr)
            return 2

    adb = AdbRunner(args.adb, args.serial or None, args.adb_port)
    run_id = f"run-{os.getpid()}-{int(time.time())}"
    remote_run_dir = f"{cfg['remote_work_dir']}/{run_id}"
    t_all0 = time.monotonic()

    arms: List[Dict[str, Any]] = []
    ab_result: Optional[AbComparisonResult] = None
    try:
        arm_a_dir = f"{remote_run_dir}/arm_a_dense"
        arm_a_golden = f"{remote_run_dir}/golden_a"
        arm_a = run_single_arm(
            adb,
            arm_name="arm_a_dense",
            remote_bin_dir=args.remote_bin_dir,
            model_dir=args.model_dir,
            remote_arm_dir=arm_a_dir,
            arch=cfg["arch"],
            width=cfg["width"],
            height=cfg["height"],
            frames=cfg["frames"],
            fps=cfg["fps"],
            steps=cfg["steps"],
            cfg=cfg["cfg"],
            seed=cfg["seed"],
            max_vram=cfg["max_vram"],
            vae_tile_w=cfg["vae_tile_w"],
            vae_tile_h=cfg["vae_tile_h"],
            backend=cfg["backend"],
            params_backend=cfg["params_backend"],
            prompt=args.prompt,
            mlp_token_chunk=0,
            compare_golden_dir=None,
            save_golden_dir=arm_a_golden,
            skip_dmesg=args.skip_dmesg,
            timeout_sec=args.timeout_sec,
            allow_concat_fallback=args.allow_concat_fallback,
            min_psnr_db=args.min_psnr_db,
            min_pcm_corr=args.min_pcm_corr,
            max_pcm_peak=args.max_pcm_peak,
            golden_ref=golden_ref,
        )
        arms.append(arm_a)

        if cfg["ab_mlp_chunk"] > 0:
            arm_b_dir = f"{remote_run_dir}/arm_b_chunk{cfg['ab_mlp_chunk']}"
            arm_b_golden = f"{remote_run_dir}/golden_b"
            arm_b = run_single_arm(
                adb,
                arm_name=f"arm_b_c{cfg['ab_mlp_chunk']}",
                remote_bin_dir=args.remote_bin_dir,
                model_dir=args.model_dir,
                remote_arm_dir=arm_b_dir,
                arch=cfg["arch"],
                width=cfg["width"],
                height=cfg["height"],
                frames=cfg["frames"],
                fps=cfg["fps"],
                steps=cfg["steps"],
                cfg=cfg["cfg"],
                seed=cfg["seed"],
                max_vram=cfg["max_vram"],
                vae_tile_w=cfg["vae_tile_w"],
                vae_tile_h=cfg["vae_tile_h"],
                backend=cfg["backend"],
                params_backend=cfg["params_backend"],
                prompt=args.prompt,
                mlp_token_chunk=cfg["ab_mlp_chunk"],
                compare_golden_dir=arm_a_golden,
                save_golden_dir=arm_b_golden,
                skip_dmesg=args.skip_dmesg,
                timeout_sec=args.timeout_sec,
                allow_concat_fallback=args.allow_concat_fallback,
                min_psnr_db=args.ab_min_psnr_db,
                min_pcm_corr=args.ab_min_pcm_corr,
                max_pcm_peak=args.max_pcm_peak,
                golden_ref=None,
            )
            arms.append(arm_b)

            q_b = arm_b.get("cli_quality") or {}
            rgb_eligible = _arm_rgb_exact_eligible(arm_a) and _arm_rgb_exact_eligible(arm_b)
            pcm_eligible = _arm_pcm_exact_eligible(arm_a) and _arm_pcm_exact_eligible(arm_b)
            exact_rgb = rgb_eligible and (
                bool(q_b.get("exact_rgb"))
                or (arm_a["rgb"]["sha256"] == arm_b["rgb"]["sha256"])
            )
            exact_pcm = pcm_eligible and (
                bool(q_b.get("exact_pcm"))
                or (arm_a["pcm"]["sha256"] == arm_b["pcm"]["sha256"])
            )
            psnr_val = float("inf") if exact_rgb else (
                float(q_b["psnr_db"]) if (q_b.get("compared") and q_b.get("psnr_db") is not None) else None
            )
            pcm_corr_val = 1.0 if exact_pcm else (
                float(q_b["pcm_corr_min"]) if (q_b.get("compared") and q_b.get("pcm_corr_min") is not None) else None
            )
            pcm_diff_val = 0.0 if exact_pcm else (
                float(q_b["pcm_max_abs_diff"]) if (q_b.get("compared") and q_b.get("pcm_max_abs_diff") is not None) else None
            )
            htp_a = HtpLogSummary(**arm_a["htp"])
            htp_b = HtpLogSummary(**arm_b["htp"])
            ab_result = evaluate_ab_comparison(
                mlp_token_chunk=cfg["ab_mlp_chunk"],
                psnr_db=psnr_val,
                exact_rgb=exact_rgb,
                max_channel_delta=(q_b.get("max_channel_delta") if q_b.get("compared") else None),
                pcm_corr=pcm_corr_val,
                pcm_max_abs_diff=pcm_diff_val,
                exact_pcm=exact_pcm,
                arm_a_htp=htp_a,
                arm_b_htp=htp_b,
                min_psnr_db=args.ab_min_psnr_db,
                min_pcm_corr=args.ab_min_pcm_corr,
                min_buf_reduction_pct=cfg["min_buf_reduction_pct"],
            )
    finally:
        if not args.keep_remote_artifacts:
            try:
                adb.shell(f"rm -rf {shlex.quote(remote_run_dir)}", timeout=30)
            except subprocess.TimeoutExpired:
                pass

    total_wall_s = round(time.monotonic() - t_all0, 3)
    overall_pass = all(a["passed"] for a in arms) and (ab_result is None or ab_result.passed)

    report = {
        "schema_version": 1,
        "passed": overall_pass,
        "total_wall_seconds": total_wall_s,
        "config": cfg,
        "arms": arms,
        "ab_comparison": asdict(ab_result) if ab_result is not None else None,
    }

    print(format_summary_table(report))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote report JSON: {out_path}")

    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
