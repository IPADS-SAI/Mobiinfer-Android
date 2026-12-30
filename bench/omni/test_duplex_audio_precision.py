#!/usr/bin/env python3
"""MiniCPM-o 5.5 Full-Duplex Audio Precision & Anti-Swallow-Word Regression Harness.

Pure Python standard-library waveform verifier and Android real-silicon runner.
Validates generated 24 kHz PCM/WAV outputs against five quantitative precision gates:
  1. Speech-band RMS (> 0.01, < 0.50), bounded peak [-1.0, 1.0], zero NaN/Inf, low DC offset.
  2. Duration alignment with generated audio token count (+-10% of N_tokens / 25.0 s).
  3. Zero abnormal mid-utterance silence holes (> 250 ms dead drop = swallow-word detector).
  4. Zero seam click spikes at 1.0 s (24,000-sample) and chunk boundaries.
  5. Zero repeated tail-flush artifact at utterance end (plus clean edge fade).

Modes:
  --self-test      Run offline synthetic positive/negative unit checks on all 5 gates.
  --analyze-wav    Inspect a local merged WAV (and optional chunk directory / token count).
  --run-device     Execute token2wav-example or llama-omni-test-duplex over ADB on an
                   Android device, pull generated WAV/token artifacts, and run all 5 gates.
"""

import argparse
import json
import math
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import wave


DEFAULT_SAMPLE_RATE = 24000
AUDIO_TOKEN_RATE_HZ = 25.0  # 25 tokens/s = 960 samples/token @ 24 kHz
NOMINAL_CHUNK_SAMPLES = 24000  # 1.0 s steady chunk


def read_wav_mono_f32(path: Path):
    """Read PCM16 or IEEE-float32 mono WAV into (sample_rate, list[float])."""
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {path}")

    pos = 12
    audio_format = None
    channels = None
    sample_rate = None
    bits_per_sample = None
    pcm_bytes = None

    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = min(len(data), chunk_start + chunk_size)
        if chunk_id == b"fmt " and chunk_size >= 16:
            audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", data, chunk_start
            )
        elif chunk_id == b"data":
            pcm_bytes = data[chunk_start:chunk_end]
        pos = chunk_start + chunk_size + (chunk_size & 1)

    if pcm_bytes is None or sample_rate is None or channels is None:
        raise ValueError(f"Incomplete WAV chunks in {path}")
    if channels != 1:
        raise ValueError(f"Expected mono WAV (channels=1), got channels={channels} in {path}")

    if audio_format == 1 and bits_per_sample == 16:
        count = len(pcm_bytes) // 2
        raw = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
        samples = [v / 32768.0 for v in raw]
    elif audio_format == 3 and bits_per_sample == 32:
        count = len(pcm_bytes) // 4
        samples = list(struct.unpack(f"<{count}f", pcm_bytes[: count * 4]))
    else:
        raise ValueError(f"Unsupported WAV format={audio_format} bits={bits_per_sample} in {path}")
    return sample_rate, samples


def write_wav_mono_i16(path: Path, samples, sample_rate: int = DEFAULT_SAMPLE_RATE):
    path.parent.mkdir(parents=True, exist_ok=True)
    ints = []
    for x in samples:
        if not math.isfinite(x):
            x = 0.0
        clamped = max(-1.0, min(1.0, x))
        val = int(round(clamped * 32767.0))
        ints.append(max(-32768, min(32767, val)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))


def _frame_rms_series(samples, frame_len: int):
    rms_vals = []
    for start in range(0, len(samples) - frame_len + 1, frame_len):
        acc = 0.0
        for v in samples[start : start + frame_len]:
            acc += v * v
        rms_vals.append(math.sqrt(acc / frame_len))
    return rms_vals


def _normalized_corr(a, b):
    n = min(len(a), len(b))
    if n <= 0:
        return 0.0
    dot = 0.0
    ea = 0.0
    eb = 0.0
    for i in range(n):
        va = a[i]
        vb = b[i]
        dot += va * vb
        ea += va * va
        eb += vb * vb
    if ea <= 1e-9 or eb <= 1e-9:
        return 0.0
    return dot / math.sqrt(ea * eb)


def _percentile(values, pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


def analyze_waveform(
    samples,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    chunk_boundaries=None,
    chunk_waveforms=None,
    token_count=None,
    token_count_offset: int = 0,
    min_rms: float = 0.01,
    max_rms: float = 0.50,
    max_dc_offset: float = 0.02,
    duration_tol_ratio: float = 0.10,
    max_silence_hole_ms: float = 250.0,
    seam_ratio_limit: float = 4.0,
    seam_abs_jump_limit: float = 0.50,
    tail_dup_corr_limit: float = 0.92,
):
    """Run all 5 audio precision regression gates and return structured metrics + errors."""
    errors = []
    n = len(samples)
    if n == 0:
        return {"status": "fail", "errors": ["empty waveform"], "metrics": {"samples": 0}}
    if sample_rate <= 0:
        return {"status": "fail", "errors": [f"invalid sample_rate={sample_rate}"], "metrics": {}}

    # Gate 1: Finite, speech-band RMS, bounded peak [-1, 1], low DC offset.
    nonfinite = 0
    sum_val = 0.0
    sum_sq = 0.0
    peak_abs = 0.0
    clipped = 0
    for v in samples:
        if not math.isfinite(v):
            nonfinite += 1
            continue
        sum_val += v
        sum_sq += v * v
        av = abs(v)
        if av > peak_abs:
            peak_abs = av
        if av >= 0.999:
            clipped += 1

    valid_n = max(1, n - nonfinite)
    mean_dc = sum_val / valid_n
    rms = math.sqrt(sum_sq / valid_n)
    clip_fraction = clipped / valid_n
    duration_s = n / float(sample_rate)

    if nonfinite > 0:
        errors.append(f"non-finite samples detected: {nonfinite}")
    if not (min_rms < rms < max_rms):
        errors.append(f"RMS {rms:.5f} outside speech band ({min_rms}, {max_rms})")
    if peak_abs > 1.0:
        errors.append(f"peak amplitude {peak_abs:.5f} exceeds [-1.0, 1.0]")
    if clip_fraction > 0.005:
        errors.append(f"excessive hard-clipping fraction {clip_fraction:.4f} > 0.005")
    if abs(mean_dc) > max_dc_offset:
        errors.append(f"DC offset {mean_dc:.5f} exceeds +/-{max_dc_offset}")

    # Gate 2: Duration vs generated audio token count (+-10% of N_tokens / 25.0 s).
    expected_duration_s = None
    duration_rel_error = None
    if token_count is not None and token_count > 0:
        expected_duration_s = (token_count + token_count_offset) / AUDIO_TOKEN_RATE_HZ
        duration_rel_error = abs(duration_s - expected_duration_s) / max(1e-6, expected_duration_s)
        if duration_rel_error > duration_tol_ratio:
            errors.append(
                f"duration {duration_s:.3f}s deviates {duration_rel_error * 100:.2f}% from "
                f"expected {expected_duration_s:.3f}s (tokens={token_count}, offset={token_count_offset})"
            )

    # Gate 3: Anti-swallow-word mid-utterance abnormal silence hole detector (> 250 ms).
    frame_ms = 20.0
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    frame_rms = _frame_rms_series(samples, frame_len)
    active_thresh = max(0.005, rms * 0.08)
    active_indices = [i for i, v in enumerate(frame_rms) if v >= active_thresh]

    max_hole_ms = 0.0
    hole_threshold = 0.0
    active_span_ms = 0.0
    if len(active_indices) >= 2:
        first_active = active_indices[0]
        last_active = active_indices[-1]
        active_span_ms = (last_active - first_active + 1) * frame_ms
        active_values = [frame_rms[i] for i in active_indices]
        median_speech_rms = _percentile(active_values, 0.50)
        # Dead-drop floor (swallow-word / energy dropout mid-sentence).
        hole_threshold = max(0.0025, min(0.008, median_speech_rms * 0.04))
        run_len = 0
        for idx in range(first_active, last_active + 1):
            if frame_rms[idx] < hole_threshold:
                run_len += 1
                max_hole_ms = max(max_hole_ms, run_len * frame_ms)
            else:
                run_len = 0
        if max_hole_ms > max_silence_hole_ms:
            errors.append(
                f"mid-utterance silence hole {max_hole_ms:.1f}ms exceeds {max_silence_hole_ms:.1f}ms "
                f"(floor={hole_threshold:.5f})"
            )
    else:
        errors.append("no active speech region detected")

    # Gate 4: Zero seam click spikes at 1.0 s (24,000-sample) and actual chunk boundaries.
    seams = set()
    if chunk_boundaries:
        for b in chunk_boundaries:
            if 64 <= b <= n - 64:
                seams.add(int(b))
    else:
        pos = NOMINAL_CHUNK_SAMPLES
        while pos <= n - 64:
            seams.add(pos)
            pos += NOMINAL_CHUNK_SAMPLES

    seam_reports = []
    worst_seam_ratio = 0.0
    worst_seam_jump = 0.0
    for b in sorted(seams):
        win_lo = max(1, b - 16)
        win_hi = min(n, b + 16)
        seam_jump = max(abs(samples[i] - samples[i - 1]) for i in range(win_lo, win_hi))

        # Local interior derivative distribution excluding +-200 samples around the seam.
        local_diffs = []
        left_lo = max(1, b - 2400)
        left_hi = max(left_lo, b - 200)
        right_lo = min(n, b + 200)
        right_hi = min(n, b + 2400)
        for i in range(left_lo, left_hi):
            local_diffs.append(abs(samples[i] - samples[i - 1]))
        for i in range(right_lo, right_hi):
            local_diffs.append(abs(samples[i] - samples[i - 1]))

        local_p99 = _percentile(local_diffs, 0.99) if local_diffs else 0.0
        # Guard quiet boundaries with a small floor so near-zero silence doesn't divide by 0.
        denom = max(local_p99, 0.05)
        ratio = seam_jump / denom
        worst_seam_ratio = max(worst_seam_ratio, ratio)
        worst_seam_jump = max(worst_seam_jump, seam_jump)
        seam_reports.append(
            {
                "offset": b,
                "seam_max_diff": round(seam_jump, 6),
                "local_p99_diff": round(local_p99, 6),
                "ratio": round(ratio, 3),
            }
        )
        if seam_jump > seam_abs_jump_limit or (seam_jump > 0.20 and ratio > seam_ratio_limit):
            errors.append(
                f"seam click spike at sample {b}: max_diff={seam_jump:.4f}, "
                f"local_p99={local_p99:.4f}, ratio={ratio:.2f}"
            )

    # Gate 5: Zero repeated tail-flush artifact at utterance end.
    tail_max_corr = 0.0
    chunk_tail_dup_corr = 0.0
    if chunk_waveforms and len(chunk_waveforms) >= 2:
        prev_c = chunk_waveforms[-2]
        last_c = chunk_waveforms[-1]
        if len(prev_c) >= 2400 and len(last_c) >= 2400:
            # Compare last chunk against matching tail/head slices of penultimate chunk.
            cmp_len = min(len(prev_c), len(last_c), sample_rate)
            corr_head = _normalized_corr(prev_c[:cmp_len], last_c[:cmp_len])
            corr_tail = _normalized_corr(prev_c[-cmp_len:], last_c[-cmp_len:])
            chunk_tail_dup_corr = max(corr_head, corr_tail)
            if chunk_tail_dup_corr > tail_dup_corr_limit:
                errors.append(
                    f"duplicate trailing chunk detected (corr={chunk_tail_dup_corr:.4f} > {tail_dup_corr_limit})"
                )

    # Self-correlation tail check on the merged waveform (detects repeated 0.4s..1.1s flush burst).
    if n >= int(sample_rate * 1.4):
        win = min(int(sample_rate * 0.5), n // 3)
        tail_seg = samples[n - win : n]
        tail_rms = math.sqrt(sum(v * v for v in tail_seg) / win)
        if tail_rms > 0.01:
            # Downsample by 4x for fast lag scan over 200 ms .. 1250 ms before the end.
            ds_step = 4
            tail_ds = tail_seg[::ds_step]
            min_lag = int(sample_rate * 0.20)
            max_lag = min(int(sample_rate * 1.25), n - win)
            lag_step = int(sample_rate * 0.01)  # 10 ms stride
            for lag in range(min_lag, max_lag + 1, lag_step):
                start = n - win - lag
                if start < 0:
                    break
                cand_ds = samples[start : start + win : ds_step]
                c = _normalized_corr(tail_ds, cand_ds)
                if c > tail_max_corr:
                    tail_max_corr = c
            if tail_max_corr > tail_dup_corr_limit:
                errors.append(
                    f"repeated tail-flush artifact detected (corr={tail_max_corr:.4f} > {tail_dup_corr_limit})"
                )

    start_edge_abs = abs(samples[0])
    end_edge_abs = abs(samples[-1])
    if start_edge_abs > 0.15 or end_edge_abs > 0.15:
        errors.append(f"un-faded edge discontinuity: start={start_edge_abs:.4f}, end={end_edge_abs:.4f}")

    return {
        "status": "fail" if errors else "pass",
        "errors": errors,
        "metrics": {
            "sample_rate_hz": sample_rate,
            "samples": n,
            "duration_s": round(duration_s, 4),
            "expected_duration_s": round(expected_duration_s, 4) if expected_duration_s is not None else None,
            "duration_rel_error": round(duration_rel_error, 5) if duration_rel_error is not None else None,
            "token_count": token_count,
            "rms": round(rms, 6),
            "peak_abs": round(peak_abs, 6),
            "mean_dc": round(mean_dc, 6),
            "nonfinite_samples": nonfinite,
            "clip_fraction": round(clip_fraction, 6),
            "active_span_ms": round(active_span_ms, 1),
            "max_silence_hole_ms": round(max_hole_ms, 1),
            "seams_checked": len(seam_reports),
            "worst_seam_jump": round(worst_seam_jump, 6),
            "worst_seam_ratio": round(worst_seam_ratio, 3),
            "tail_dup_corr": round(max(tail_max_corr, chunk_tail_dup_corr), 4),
            "start_edge_abs": round(start_edge_abs, 6),
            "end_edge_abs": round(end_edge_abs, 6),
            "seams": seam_reports,
        },
    }


def load_chunk_directory(chunk_dir: Path):
    """Load ordered per-chunk WAVs (call*.wav or wav_*.wav) and concatenate."""
    def sort_key(p: Path):
        nums = re.findall(r"\d+", p.stem)
        return (tuple(int(x) for x in nums), p.name)

    wavs = sorted(
        [p for p in chunk_dir.iterdir() if p.suffix.lower() == ".wav" and p.is_file()],
        key=sort_key,
    )
    if not wavs:
        raise ValueError(f"No .wav chunk files found in {chunk_dir}")

    merged = []
    boundaries = []
    chunks = []
    sr = None
    for p in wavs:
        csr, samples = read_wav_mono_f32(p)
        if sr is None:
            sr = csr
        elif csr != sr:
            raise ValueError(f"Sample rate mismatch in {p}: {csr} != {sr}")
        if merged:
            boundaries.append(len(merged))
        merged.extend(samples)
        chunks.append(samples)
    return sr, merged, boundaries, chunks, [p.name for p in wavs]


def count_token_dump_bins(token_dir: Path):
    """Count total int32 audio tokens in audio_tokens_chunk_*.bin files if present."""
    bins = sorted(token_dir.glob("audio_tokens_chunk_*.bin"))
    if not bins:
        return None
    total = 0
    for p in bins:
        total += p.stat().st_size // 4
    return total


def _adb_base(adb_bin: str, serial: str, adb_port):
    cmd = [adb_bin]
    if adb_port:
        cmd.extend(["-P", str(adb_port)])
    if serial:
        cmd.extend(["-s", serial])
    return cmd


def run_device_regression(args):
    """Run deterministic Token2Wav or full end-to-end duplex synthesis on an Android device."""
    adb = _adb_base(args.adb_bin, args.serial, args.adb_port)
    remote_dir = args.remote_work_dir.rstrip("/")
    local_out = Path(args.pull_dir) if args.pull_dir else Path(tempfile.mkdtemp(prefix="omni-audio-prec-"))
    local_out.mkdir(parents=True, exist_ok=True)

    def adb_shell(script: str, timeout: int = 300):
        res = subprocess.run(
            adb + ["shell", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return res

    def adb_pull(remote_path: str, dest: Path):
        subprocess.run(adb + ["pull", remote_path, str(dest)], check=True, capture_output=True)

    if args.mode == "token2wav":
        # Deterministic 24 kHz streaming Token2Wav synthesis (94 * repeat tokens).
        repeat = args.t2w_repeat
        expected_tokens = 94 * repeat
        t2w_model_dir = args.t2w_model_dir or f"{args.model_dir.rstrip('/')}/token2wav-gguf"
        remote_out = f"{remote_dir}/t2w_out"
        remote_chunks = f"{remote_out}/chunks"
        remote_wav = f"{remote_out}/merged.wav"
        remote_links = f"{remote_dir}/t2w_links"

        # Resolve encoder/flow_matching/prompt_cache naming flexibly without mutating model_dir.
        setup_and_run = f"""
set -e
rm -rf {shlex.quote(remote_out)} {shlex.quote(remote_links)}
mkdir -p {shlex.quote(remote_chunks)} {shlex.quote(remote_links)}
pick_first() {{
  for p in "$@"; do
    if [ -f "$p" ]; then echo "$p"; return 0; fi
  done
  return 1
}}
ENC=$(pick_first {shlex.quote(t2w_model_dir)}/encoder.gguf {shlex.quote(t2w_model_dir)}/encoder-Q8_0.gguf {shlex.quote(t2w_model_dir)}/encoder-F16.gguf)
FM=$(pick_first {shlex.quote(t2w_model_dir)}/flow_matching.gguf {shlex.quote(t2w_model_dir)}/flow_matching-Q8_0.gguf {shlex.quote(t2w_model_dir)}/flow_matching-F16.gguf)
FE=$(pick_first {shlex.quote(t2w_model_dir)}/flow_extra.gguf {shlex.quote(t2w_model_dir)}/flow_extra-Q8_0.gguf)
VOC=$(pick_first {shlex.quote(t2w_model_dir)}/causal_hift.gguf {shlex.quote(t2w_model_dir)}/hifigan2.gguf)
PC=$(pick_first {shlex.quote(t2w_model_dir)}/prompt_cache-nt4.gguf {shlex.quote(t2w_model_dir)}/prompt_cache-nt3.gguf {shlex.quote(t2w_model_dir)}/prompt_cache.gguf {shlex.quote(t2w_model_dir)}/prompt_cache-nt6.gguf)
ln -sf "$ENC" {shlex.quote(remote_links)}/encoder.gguf
ln -sf "$FM" {shlex.quote(remote_links)}/flow_matching.gguf
ln -sf "$FE" {shlex.quote(remote_links)}/flow_extra.gguf
ln -sf "$VOC" {shlex.quote(remote_links)}/causal_hift.gguf
ln -sf "$PC" {shlex.quote(remote_links)}/prompt_cache.gguf
LD_LIBRARY_PATH={shlex.quote(args.device_bin_dir)} \
  OMNI_T2W_MODEL_DIR={shlex.quote(remote_links)} \
  OMNI_T2W_PROMPT_CACHE_GGUF={shlex.quote(remote_links)}/prompt_cache.gguf \
  OMNI_T2W_VOCODER_GGUF={shlex.quote(remote_links)}/causal_hift.gguf \
  OMNI_T2W_DEVICE={shlex.quote(args.t2w_device)} \
  OMNI_VOC_DEVICE={shlex.quote(args.voc_device)} \
  OMNI_T2W_REPEAT={repeat} \
  OMNI_T2W_OUT_WAV={shlex.quote(remote_wav)} \
  OMNI_T2W_OUT_CHUNK_DIR={shlex.quote(remote_chunks)} \
  {shlex.quote(args.device_bin_dir)}/token2wav-example
"""
        proc = adb_shell(setup_and_run, timeout=args.timeout)
        if proc.returncode != 0:
            return {
                "status": "fail",
                "errors": [f"device token2wav-example failed rc={proc.returncode}"],
                "stderr_tail": proc.stderr[-800:],
                "stdout_tail": proc.stdout[-800:],
            }
        adb_pull(remote_wav, local_out / "merged.wav")
        local_chunks = local_out / "chunks"
        local_chunks.mkdir(parents=True, exist_ok=True)
        adb_pull(remote_chunks, local_out)

        sr, merged, boundaries, chunks, names = load_chunk_directory(local_chunks)
        sr_m, merged_file = read_wav_mono_f32(local_out / "merged.wav")
        report = analyze_waveform(
            merged_file,
            sample_rate=sr_m,
            chunk_boundaries=boundaries,
            chunk_waveforms=chunks,
            token_count=expected_tokens,
            token_count_offset=0,
            max_silence_hole_ms=args.max_silence_hole_ms,
        )
        report["mode"] = "token2wav"
        report["chunk_files"] = names
        report["local_out"] = str(local_out)
        return report

    # Mode == "duplex": full end-to-end MiniCPM-o 5.5 LLM + APM + TTS + Token2Wav via llama-omni-test-duplex.
    remote_out = f"{remote_dir}/duplex_out"
    model_dir = args.model_dir.rstrip("/")
    llm_path = args.llm_path or f"{model_dir}/models/o5-llm-purenpu-iq3g16-les.gguf"
    moe_dir = args.moe_experts or f"{model_dir}/experts-htp-tiled/manifest.json"
    moe_packed_dir = str(Path(moe_dir).parent) if moe_dir.endswith(".json") else moe_dir
    audio_path = args.audio_model or f"{model_dir}/audio/MiniCPM-o-5-audio-Q8_0.gguf"
    tts_path = args.tts_model or f"{model_dir}/tts/MiniCPM-o-5-tts-Q8_0.gguf"
    proj_path = args.projector_model or f"{model_dir}/tts/projector.gguf"
    bin_dir = args.device_bin_dir.rstrip("/")

    moe_window_env = ""
    if args.moe_decode_window > 0:
        moe_window_env = f"  LLAMA_MOE_DECODE_WINDOW={args.moe_decode_window} \\\n"

    run_script = f"""
set -e
rm -rf {shlex.quote(remote_out)}
mkdir -p {shlex.quote(remote_out)}
LD_LIBRARY_PATH={shlex.quote(bin_dir)} \
  ADSP_LIBRARY_PATH={shlex.quote(bin_dir)} \
  GGML_HEXAGON_OPPOLL=1 \
  GGML_HEXAGON_DEVICES=1 \
  GGML_HEXAGON_MBUF="256M,512M,4G" \
{moe_window_env}  LLAMA_MOE_PREFETCH_MAX_ROWS=8 \
  LLAMA_MOE_HTP_PACKED_DIR={shlex.quote(moe_packed_dir)} \
  GGML_HEXAGON_MOE_HMX_PIPELINE=1 \
  KMP_BLOCKTIME=0 \
  OMP_WAIT_POLICY=PASSIVE \
  OMNI_SAMPLER_SEED={args.seed} \
  OMNI_DUPLEX_DEBUG_DUMPS=1 \
  OMNI_T2W_DEVICE={shlex.quote(args.t2w_device)} \
  OMNI_VOC_DEVICE={shlex.quote(args.voc_device)} \
  {shlex.quote(bin_dir)}/llama-omni-test-duplex \
    -m {shlex.quote(llm_path)} \
    --moe-experts {shlex.quote(moe_dir)} \
    --moe-slot-bank {args.moe_slot_bank} \
    -dev {shlex.quote(args.llm_device)} \
    --audio {shlex.quote(audio_path)} \
    --tts {shlex.quote(tts_path)} \
    --projector {shlex.quote(proj_path)} \
    --test {shlex.quote(args.stimulus_prefix)} {args.stimulus_count} \
    --stream-interval {args.stream_interval_ms} \
    -c {args.ctx_size} \
    -o {shlex.quote(remote_out)}
"""
    proc = adb_shell(run_script, timeout=args.timeout)
    if proc.returncode != 0:
        return {
            "status": "fail",
            "errors": [f"device llama-omni-test-duplex failed rc={proc.returncode}"],
            "stderr_tail": proc.stderr[-1200:],
            "stdout_tail": proc.stdout[-1200:],
        }

    local_tts_wav = local_out / "tts_wav"
    local_tts_wav.mkdir(parents=True, exist_ok=True)
    adb_pull(f"{remote_out}/tts_wav", local_out)

    sr, merged, boundaries, chunks, names = load_chunk_directory(local_tts_wav)
    merged_path = local_out / "duplex_merged.wav"
    write_wav_mono_i16(merged_path, merged, sr)

    token_count = count_token_dump_bins(local_tts_wav)
    # In duplex T2W, each turn starts with the 3-token silence prefix {4218, 4218, 4218}.
    token_offset = 3 if token_count is not None else 0
    report = analyze_waveform(
        merged,
        sample_rate=sr,
        chunk_boundaries=boundaries,
        chunk_waveforms=chunks,
        token_count=token_count,
        token_count_offset=token_offset,
        max_silence_hole_ms=args.max_silence_hole_ms,
    )
    report["mode"] = "duplex"
    report["chunk_files"] = names
    report["local_out"] = str(local_out)
    return report


def run_self_test():
    """Verify every positive and negative gate deterministically on synthetic 24 kHz waveforms."""
    sr = DEFAULT_SAMPLE_RATE
    n_tokens = 100  # 4.0 s = 96,000 samples (4 x 1.0 s chunks)
    total = n_tokens * 960

    def synth_clean(length: int):
        out = []
        phase = 0.0
        for i in range(length):
            t = i / float(sr)
            # Non-repeating syllable intonation & formant trajectory (like real continuous speech).
            f0 = 155.0 + 55.0 * math.sin(2.0 * math.pi * 0.43 * t + 0.2) + 25.0 * math.cos(2.0 * math.pi * 1.17 * t)
            phase += 2.0 * math.pi * f0 / float(sr)
            env = 0.22 * (0.75 + 0.25 * math.sin(2.0 * math.pi * 2.7 * t + 0.5 * math.sin(1.3 * t)))
            f2_phase = phase * (2.0 + 0.17 * math.sin(0.91 * t))
            val = env * (
                0.60 * math.sin(phase)
                + 0.30 * math.sin(f2_phase + 0.4)
                + 0.15 * math.sin(3.0 * phase + 1.1 * t)
            )
            out.append(val)
        # Apply 6 ms (144-sample) edge fades.
        fade = 144
        for i in range(fade):
            g = 0.5 * (1.0 - math.cos(math.pi * i / (fade - 1)))
            out[i] *= g
            out[length - 1 - i] *= g
        out[0] = 0.0
        out[-1] = 0.0
        return out

    # 1. Clean 4-chunk utterance passes all 5 gates.
    clean = synth_clean(total)
    res_clean = analyze_waveform(
        clean,
        sample_rate=sr,
        chunk_boundaries=[24000, 48000, 72000],
        chunk_waveforms=[clean[0:24000], clean[24000:48000], clean[48000:72000], clean[72000:96000]],
        token_count=n_tokens,
    )
    assert res_clean["status"] == "pass", f"Clean waveform unexpectedly failed: {res_clean}"

    # 2. Injected 320 ms mid-utterance silence hole fails Gate 3 (swallow-word detector).
    holed = list(clean)
    for i in range(36000, 36000 + int(sr * 0.32)):
        holed[i] = 0.0
    res_hole = analyze_waveform(holed, sample_rate=sr, token_count=n_tokens)
    assert res_hole["status"] == "fail" and any("silence hole" in e for e in res_hole["errors"]), res_hole

    # 3. Injected click spike at 24,000-sample seam fails Gate 4.
    clicked = list(clean)
    clicked[24000] = 0.85
    clicked[24001] = -0.85
    res_click = analyze_waveform(clicked, sample_rate=sr, chunk_boundaries=[24000, 48000, 72000], token_count=n_tokens)
    assert res_click["status"] == "fail" and any("seam click" in e for e in res_click["errors"]), res_click

    # 4. Injected repeated tail-flush chunk fails Gate 5.
    dup = list(clean) + list(clean[-24000:])
    res_dup = analyze_waveform(
        dup,
        sample_rate=sr,
        chunk_boundaries=[24000, 48000, 72000, 96000],
        chunk_waveforms=[dup[i : i + 24000] for i in range(0, len(dup), 24000)],
        token_count=125,
    )
    assert res_dup["status"] == "fail" and any("duplicate" in e or "repeated tail-flush" in e for e in res_dup["errors"]), res_dup

    # 5. Duration mismatch (> 10%) fails Gate 2.
    res_dur = analyze_waveform(clean, sample_rate=sr, token_count=140)
    assert res_dur["status"] == "fail" and any("duration" in e for e in res_dur["errors"]), res_dur

    # 6. NaN sample fails Gate 1.
    nan_sig = list(clean)
    nan_sig[500] = float("nan")
    res_nan = analyze_waveform(nan_sig, sample_rate=sr, token_count=n_tokens)
    assert res_nan["status"] == "fail" and any("non-finite" in e for e in res_nan["errors"]), res_nan

    # 7. WAV round-trip read/write works cleanly.
    with tempfile.TemporaryDirectory(prefix="omni-prec-selftest-") as td:
        wav_path = Path(td) / "clean.wav"
        write_wav_mono_i16(wav_path, clean, sr)
        rt_sr, rt_samples = read_wav_mono_f32(wav_path)
        assert rt_sr == sr and len(rt_samples) == len(clean)
        res_rt = analyze_waveform(rt_samples, sample_rate=rt_sr, token_count=n_tokens)
        assert res_rt["status"] == "pass", res_rt

    print("test_duplex_audio_precision self-test: ALL 7 CHECKS PASSED")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="run offline synthetic self-tests")
    mode.add_argument("--analyze-wav", type=Path, help="analyze an existing merged WAV file")
    mode.add_argument("--analyze-chunk-dir", type=Path, help="merge and analyze a directory of chunk WAVs")
    mode.add_argument("--run-device", action="store_true", help="run synthesis on an Android device via ADB")

    p.add_argument("--chunk-dir", type=Path, help="optional per-chunk WAV dir accompanying --analyze-wav")
    p.add_argument("--token-count", type=int, default=None, help="generated audio token count (25 Hz)")
    p.add_argument("--token-count-offset", type=int, default=0, help="prefix silence token offset (e.g. 3 in duplex)")
    p.add_argument("--max-silence-hole-ms", type=float, default=250.0, help="max allowed interior silence hole (ms)")
    p.add_argument("--json-out", type=Path, help="write JSON report to file")

    # Device options (all runtime-configurable; no private paths/serials hardcoded).
    p.add_argument("--mode", choices=("token2wav", "duplex"), default="token2wav")
    p.add_argument("--adb-bin", default="adb")
    p.add_argument("--adb-port", type=int, default=None)
    p.add_argument("--serial", default="")
    p.add_argument("--device-bin-dir", default="/data/local/tmp/omni-duplex-regress")
    p.add_argument("--remote-work-dir", default="/data/local/tmp/omni-duplex-regress")
    p.add_argument("--model-dir", default="/data/local/tmp/minicpm-o55-iq3nl")
    p.add_argument("--t2w-model-dir", default="")
    p.add_argument("--llm-path", default="")
    p.add_argument("--moe-experts", default="")
    p.add_argument("--moe-slot-bank", type=int, default=160)
    p.add_argument("--moe-decode-window", type=int, default=0)
    p.add_argument("--audio-model", default="")
    p.add_argument("--tts-model", default="")
    p.add_argument("--projector-model", default="")
    p.add_argument("--llm-device", default="HTP0")
    p.add_argument("--t2w-device", default="cpu")
    p.add_argument("--voc-device", default="cpu")
    p.add_argument("--t2w-repeat", type=int, default=2)
    p.add_argument("--stimulus-prefix", default="")
    p.add_argument("--stimulus-count", type=int, default=2)
    p.add_argument("--stream-interval-ms", type=int, default=1000)
    p.add_argument("--ctx-size", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--pull-dir", default="")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.analyze_wav:
        sr, samples = read_wav_mono_f32(args.analyze_wav)
        boundaries = None
        chunks = None
        if args.chunk_dir:
            _, _, boundaries, chunks, _ = load_chunk_directory(args.chunk_dir)
        report = analyze_waveform(
            samples,
            sample_rate=sr,
            chunk_boundaries=boundaries,
            chunk_waveforms=chunks,
            token_count=args.token_count,
            token_count_offset=args.token_count_offset,
            max_silence_hole_ms=args.max_silence_hole_ms,
        )
    elif args.analyze_chunk_dir:
        sr, merged, boundaries, chunks, names = load_chunk_directory(args.analyze_chunk_dir)
        tok_cnt = args.token_count if args.token_count is not None else count_token_dump_bins(args.analyze_chunk_dir)
        report = analyze_waveform(
            merged,
            sample_rate=sr,
            chunk_boundaries=boundaries,
            chunk_waveforms=chunks,
            token_count=tok_cnt,
            token_count_offset=args.token_count_offset,
            max_silence_hole_ms=args.max_silence_hole_ms,
        )
        report["chunk_files"] = names
    else:
        report = run_device_regression(args)

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.get("status") == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
