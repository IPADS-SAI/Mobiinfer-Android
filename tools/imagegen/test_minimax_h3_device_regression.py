#!/usr/bin/env python3
"""Offline unit tests for tools/imagegen/run-minimax-h3-device-regression.py.

Covers RGB24 video integrity, 32 kHz stereo PCM audio integrity (f32 & s16),
NaN/-inf gate enforcement & strict JSON serialization, HTP op-support &
[opsup] / peak compute-buffer parsing, SD_HEXAGON_VERBOSE=1 env propagation,
--golden-json (flat & --out-json schemas), failure resilience on ADB timeout /
truncated metrics.json / empty stat / corrupt PPM / missing dumps, remote path
safety, multi-line dmesg SSR anchoring, and mocked end-to-end execution.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_MODULE_PATH = Path(__file__).resolve().parent / "run-minimax-h3-device-regression.py"


def _load_harness():
    loader = importlib.machinery.SourceFileLoader("minimax_h3_device_regression", str(_MODULE_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[loader.name] = mod
    loader.exec_module(mod)
    return mod


H3 = _load_harness()


def _make_gradient_rgb(frames: int, width: int, height: int) -> bytes:
    n = frames * width * height * 3
    return bytes(((i * 37 + 19) % 220 + 16) for i in range(n))


def _make_stereo_f32_pcm(sample_count: int = 1024, sample_rate: int = 32000, amp: float = 0.4) -> bytes:
    vals = []
    for i in range(sample_count):
        t = i / float(sample_rate)
        vals.append(amp * math.sin(2.0 * math.pi * 440.0 * t))
        vals.append(amp * 0.8 * math.cos(2.0 * math.pi * 880.0 * t))
    return struct.pack(f"<{len(vals)}f", *vals)


def _make_stereo_s16_pcm(sample_count: int = 1024, sample_rate: int = 32000, amp: float = 0.4) -> bytes:
    vals = []
    for i in range(sample_count):
        t = i / float(sample_rate)
        vals.append(int(round(amp * 32767 * math.sin(2.0 * math.pi * 440.0 * t))))
        vals.append(int(round(amp * 0.8 * 32767 * math.cos(2.0 * math.pi * 880.0 * t))))
    return struct.pack(f"<{len(vals)}h", *vals)


class TestPresetsAndGeometry(unittest.TestCase):
    def test_quick_preset_is_default_and_fast(self) -> None:
        parser = H3.build_arg_parser()
        args = parser.parse_args(["--remote-bin-dir", "/tmp/bin", "--model-dir", "/tmp/models"])
        cfg = H3.resolve_effective_config(args)
        self.assertEqual(cfg["preset"], "quick")
        self.assertEqual((cfg["width"], cfg["height"], cfg["frames"], cfg["steps"]), (256, 160, 22, 1))
        self.assertEqual(cfg["ab_mlp_chunk"], 0)
        self.assertEqual(H3.video_frames_to_latent_frames(cfg["frames"]), 7)

    def test_full_preset_matches_release_signoff(self) -> None:
        parser = H3.build_arg_parser()
        args = parser.parse_args(
            ["--preset", "full", "--remote-bin-dir", "/tmp/bin", "--model-dir", "/tmp/models"]
        )
        cfg = H3.resolve_effective_config(args)
        self.assertEqual((cfg["width"], cfg["height"], cfg["frames"], cfg["steps"]), (512, 288, 73, 2))
        self.assertEqual(cfg["ab_mlp_chunk"], 2048)
        self.assertEqual(cfg["min_buf_reduction_pct"], 15.0)

    def test_auto_mlp_chunk_aligns_to_32_and_splits_quick_sequence(self) -> None:
        parser = H3.build_arg_parser()
        args = parser.parse_args(
            [
                "--preset", "quick",
                "--ab-mlp-chunk", "auto",
                "--remote-bin-dir", "/tmp/bin",
                "--model-dir", "/tmp/models",
            ]
        )
        cfg = H3.resolve_effective_config(args)
        self.assertGreater(cfg["ab_mlp_chunk"], 0)
        self.assertEqual(cfg["ab_mlp_chunk"] % 32, 0)
        self.assertLess(cfg["ab_mlp_chunk"], cfg["estimated_dit_tokens"])

    def test_invalid_dimensions_and_dangerous_remote_work_dir_rejected(self) -> None:
        parser = H3.build_arg_parser()
        args = parser.parse_args(
            ["--width", "250", "--remote-bin-dir", "/tmp/bin", "--model-dir", "/tmp/models"]
        )
        with self.assertRaises(ValueError):
            H3.resolve_effective_config(args)

        for bad_dir in ("/", "/data", "/data/local", "/data/local/tmp", "relative/path", "/data/local/tmp/../foo"):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad_dir}"):
                H3.validate_remote_work_dir(bad_dir)


class TestRgb24Gate(unittest.TestCase):
    def test_valid_rgb24_passes(self) -> None:
        rgb = _make_gradient_rgb(4, 16, 8)
        res = H3.validate_rgb24_bytes(rgb, 4, 16, 8, ref_rgb=rgb, min_psnr_db=30.0)
        self.assertTrue(res.passed, res.reasons)
        self.assertEqual(res.actual_bytes, 4 * 16 * 8 * 3)
        self.assertEqual(res.hash_scope, "full_stream")
        self.assertEqual(res.max_channel_delta, 0)
        self.assertIsNone(res.psnr_db)  # +inf serialized as None
        self.assertGreater(res.std, 1.0)
        self.assertTrue(1.0 < res.mean < 254.0)

    def test_all_black_and_truncated_and_empty_rgb24_fail(self) -> None:
        rgb_black = bytes(4 * 16 * 8 * 3)
        res_black = H3.validate_rgb24_bytes(rgb_black, 4, 16, 8)
        self.assertFalse(res_black.passed)
        self.assertTrue(any("rgb_mean_out_of_range" in r for r in res_black.reasons))
        self.assertTrue(any("rgb_std_too_low" in r for r in res_black.reasons))

        rgb_trunc = _make_gradient_rgb(4, 16, 8)[:-3]
        res_trunc = H3.validate_rgb24_bytes(rgb_trunc, 4, 16, 8)
        self.assertFalse(res_trunc.passed)
        self.assertTrue(any("rgb_byte_size_mismatch" in r for r in res_trunc.reasons))

        res_empty = H3.validate_rgb24_bytes(b"", 4, 16, 8)
        self.assertFalse(res_empty.passed)
        self.assertEqual(res_empty.sha256, "")
        self.assertEqual(res_empty.hash_scope, "none")

    def test_corrupted_and_nan_and_neginf_psnr_fail_and_serialize_cleanly(self) -> None:
        ref = _make_gradient_rgb(4, 16, 8)
        corrupt = bytes((b ^ 0x55) for b in ref)
        res = H3.validate_rgb24_bytes(corrupt, 4, 16, 8, ref_rgb=ref, min_psnr_db=30.0)
        self.assertFalse(res.passed)
        self.assertTrue(any("rgb_psnr_below_gate" in r for r in res.reasons))

        for bad_psnr in (float("nan"), float("-inf")):
            res_bad = H3.validate_rgb24_bytes(ref, 4, 16, 8, psnr_db_override=bad_psnr, min_psnr_db=30.0)
            self.assertFalse(res_bad.passed, f"expected {bad_psnr} PSNR to fail gate")
            self.assertIsNone(res_bad.psnr_db)
            json.dumps(H3.asdict(res_bad), allow_nan=False)

    def test_ppm_parser_roundtrip_and_corrupt_rejection(self) -> None:
        raw = _make_gradient_rgb(1, 8, 4)
        ppm = b"P6\n# comment\n8 4\n255\n" + raw
        w, h, parsed = H3.parse_ppm_rgb24(ppm)
        self.assertEqual((w, h), (8, 4))
        self.assertEqual(parsed, raw)

        with self.assertRaises(ValueError):
            H3.parse_ppm_rgb24(b"P5\n8 4\n255\n" + raw)
        with self.assertRaises(ValueError):
            H3.parse_ppm_rgb24(b"P6\n8 4\n255\n" + raw[:-5])


class TestPcmAudioGate(unittest.TestCase):
    def test_valid_f32_and_s16_stereo_pcm_pass(self) -> None:
        pcm_f32 = _make_stereo_f32_pcm()
        res_f32 = H3.validate_pcm_bytes(pcm_f32, sample_rate=32000, channels=2, ref_raw=pcm_f32, min_corr=0.999)
        self.assertTrue(res_f32.passed, res_f32.reasons)
        self.assertEqual((res_f32.nan_count, res_f32.inf_count), (0, 0))
        self.assertGreaterEqual(res_f32.pearson_corr, 0.999999)

        pcm_s16 = _make_stereo_s16_pcm()
        res_s16 = H3.validate_pcm_bytes(
            pcm_s16, sample_rate=32000, channels=2, sample_format="s16", ref_raw=pcm_s16, min_corr=0.999
        )
        self.assertTrue(res_s16.passed, res_s16.reasons)

    def test_nan_inf_silent_clipped_and_corrupted_pcm_fail(self) -> None:
        raw = bytearray(_make_stereo_f32_pcm(64))
        raw[0:4] = struct.pack("<f", float("nan"))
        raw[4:8] = struct.pack("<f", float("inf"))
        res_nan = H3.validate_pcm_bytes(bytes(raw), sample_rate=32000, channels=2, ref_raw=_make_stereo_f32_pcm(64), min_corr=0.999)
        self.assertFalse(res_nan.passed)
        self.assertEqual((res_nan.nan_count, res_nan.inf_count), (1, 1))
        self.assertIsNone(res_nan.pearson_corr)
        json.dumps(H3.asdict(res_nan), allow_nan=False)

        raw_silent = struct.pack("<256f", *([0.0] * 256))
        self.assertFalse(H3.validate_pcm_bytes(raw_silent, sample_rate=32000, channels=2).passed)

        raw_clip = bytearray(_make_stereo_f32_pcm(64))
        raw_clip[8:12] = struct.pack("<f", 1.5)
        self.assertFalse(H3.validate_pcm_bytes(bytes(raw_clip), sample_rate=32000, channels=2).passed)

        ref = _make_stereo_f32_pcm(512)
        vals = H3.decode_pcm_samples(ref, "f32")
        corrupt_vals = [(-v if (i % 4 == 0) else v) for i, v in enumerate(vals)]
        corrupt = struct.pack(f"<{len(corrupt_vals)}f", *corrupt_vals)
        res_corr = H3.validate_pcm_bytes(corrupt, sample_rate=32000, channels=2, ref_raw=ref, min_corr=0.999)
        self.assertFalse(res_corr.passed)
        self.assertTrue(any("pcm_corr_below_gate" in r for r in res_corr.reasons))


class TestGoldenJsonContract(unittest.TestCase):
    def test_flat_and_out_json_schemas_and_failure_modes(self) -> None:
        rgb = _make_gradient_rgb(2, 16, 8)
        pcm = _make_stereo_f32_pcm(128)
        rgb_gate = H3.validate_rgb24_bytes(rgb, 2, 16, 8)
        pcm_gate = H3.validate_pcm_bytes(pcm, sample_rate=32000, channels=2)

        # Flat schema PASS
        flat = {"rgb_sha256": rgb_gate.sha256, "pcm_sha256": pcm_gate.sha256}
        self.assertEqual(H3.check_golden_reference(flat, rgb_gate, pcm_gate), [])

        # --out-json report schema PASS
        report_schema = {
            "schema_version": 1,
            "arms": [{"rgb": {"sha256": rgb_gate.sha256}, "pcm": {"sha256": pcm_gate.sha256}}],
        }
        self.assertEqual(H3.check_golden_reference(report_schema, rgb_gate, pcm_gate), [])

        # Mismatch FAIL
        bad_report = {
            "schema_version": 1,
            "arms": [{"rgb": {"sha256": "0" * 64}, "pcm": {"sha256": "f" * 64}}],
        }
        reasons_mismatch = H3.check_golden_reference(bad_report, rgb_gate, pcm_gate)
        self.assertTrue(any("golden_rgb_sha256_mismatch" in r for r in reasons_mismatch))
        self.assertTrue(any("golden_pcm_sha256_mismatch" in r for r in reasons_mismatch))

        # Missing keys in golden JSON FAIL (never fail open)
        reasons_missing = H3.check_golden_reference({"unrelated": 123}, rgb_gate, pcm_gate)
        self.assertTrue(any("golden_json_missing_hashes" in r for r in reasons_missing))

        # Empty actual hashes FAIL
        empty_rgb = H3.validate_rgb24_bytes(b"", 2, 16, 8)
        empty_pcm = H3.validate_pcm_bytes(b"", sample_rate=32000, channels=2)
        reasons_empty = H3.check_golden_reference(flat, empty_rgb, empty_pcm)
        self.assertTrue(any("golden_actual_rgb_sha256_missing" in r for r in reasons_empty))
        self.assertTrue(any("golden_actual_pcm_sha256_missing" in r for r in reasons_empty))


class TestHtpAndAbGates(unittest.TestCase):
    def test_htp_log_parses_supports_op_opsup_and_per_runner_buffers(self) -> None:
        good_log = (
            "[sdcpp:I] minimax_h3 compute buffer size: 812.50 MB(VRAM) on HTP0 (peak across 50 segments)\n"
            "[sdcpp:I] minimax_h3_video_vae compute buffer size: 1240.00 MB(VRAM) on HTP0 (peak across 4 segments)\n"
            "ggml-hex: HTP0 supports-op RMS_NORM|x|32x64|f32|128|HTP0|yes\n"
            "[opsup] supported=512 mm_rej_vtcm=0 mm_rej_unsup=0 unsupported:\n"
        )
        res_good = H3.parse_htp_log(good_log, require_op_support_log=True)
        self.assertTrue(res_good.passed, res_good.reasons)
        self.assertTrue(res_good.op_support_observed)
        self.assertEqual(res_good.supports_op_lines, 1)
        self.assertEqual(res_good.opsup_lines, 1)
        self.assertEqual(res_good.concat_fallbacks, 0)
        self.assertEqual(res_good.peak_compute_buf_mb, 1240.0)
        self.assertEqual(res_good.dit_peak_compute_buf_mb, 812.5)

        # Missing op-support log fails when required
        no_ops_log = "[sdcpp:I] minimax_h3 compute buffer size: 812.50 MB(VRAM) on HTP0\n"
        res_missing = H3.parse_htp_log(no_ops_log, require_op_support_log=True)
        self.assertFalse(res_missing.passed)
        self.assertTrue(any("htp_op_support_log_not_observed" in r for r in res_missing.reasons))

        # CONCAT fallback detected via both supports-op|no and [opsup] without double-counting
        bad_log = (
            good_log
            + "ggml-hex: HTP0 supports-op CONCAT|out|32x2048|f32|128|HTP0|no\n"
            + "[opsup] supported=512 mm_rej_vtcm=0 mm_rej_unsup=0 unsupported: CONCAT=2\n"
        )
        res_bad = H3.parse_htp_log(bad_log, require_op_support_log=True)
        self.assertFalse(res_bad.passed)
        self.assertEqual(res_bad.concat_fallbacks, 2)

    def test_ab_parity_nan_neginf_and_buffer_reduction(self) -> None:
        htp_a = H3.parse_htp_log("HTP0 compute buffer size: 1000.00 MB\n")
        htp_b_ok = H3.parse_htp_log("HTP0 compute buffer size: 780.00 MB\n")
        ab_ok = H3.evaluate_ab_comparison(
            mlp_token_chunk=2048,
            psnr_db=46.5,
            exact_rgb=False,
            max_channel_delta=2,
            pcm_corr=0.99995,
            pcm_max_abs_diff=0.0002,
            exact_pcm=False,
            arm_a_htp=htp_a,
            arm_b_htp=htp_b_ok,
            min_buf_reduction_pct=15.0,
        )
        self.assertTrue(ab_ok.passed, ab_ok.reasons)
        self.assertAlmostEqual(ab_ok.buf_reduction_pct, 22.0, places=2)

        for bad_psnr, bad_corr in ((float("nan"), float("nan")), (float("-inf"), float("-inf"))):
            ab_nan = H3.evaluate_ab_comparison(
                mlp_token_chunk=2048,
                psnr_db=bad_psnr,
                exact_rgb=False,
                max_channel_delta=0,
                pcm_corr=bad_corr,
                pcm_max_abs_diff=float("nan"),
                exact_pcm=False,
                arm_a_htp=htp_a,
                arm_b_htp=htp_b_ok,
                min_buf_reduction_pct=15.0,
            )
            self.assertFalse(ab_nan.passed)
            self.assertTrue(any("ab_psnr_below_gate" in r for r in ab_nan.reasons))
            self.assertTrue(any("ab_pcm_corr_below_gate" in r for r in ab_nan.reasons))
            json.dumps(H3.asdict(ab_nan), allow_nan=False)


class TestStabilityAndDmesgAnchor(unittest.TestCase):
    def test_multiline_dmesg_anchor_catches_ssr_before_repeated_trailing_line(self) -> None:
        before = (
            "[10.0] remoteproc0: cdsp crash recovered earlier\n"
            "[11.0] alpha\n"
            "[12.0] beta\n"
            "[13.0] heartbeat\n"
            "\n"
        )
        # Another heartbeat occurs AFTER an intervening SSR line — single-line anchor would miss it!
        after = (
            before
            + "[20.0] q6v5-pas: cdsp fatal error: TLBMISS RW\n"
            + "[13.0] heartbeat\n"
        )
        res = H3.check_stability(0, "DONE\n", dmesg_before=before, dmesg_after=after, dmesg_status="ok")
        self.assertFalse(res.passed)
        self.assertEqual(len(res.new_ssr_lines), 1)
        self.assertIn("TLBMISS RW", res.new_ssr_lines[0])

    def test_crash_signature_and_nonzero_rc_fail(self) -> None:
        res = H3.check_stability(139, "Fatal signal 11 (SIGSEGV)\n", dmesg_status="skipped")
        self.assertFalse(res.passed)
        self.assertTrue(any("nonzero_exit_code" in r for r in res.reasons))
        self.assertTrue(any("crash_signatures_detected" in r for r in res.reasons))


class TestMockedEndToEndHarness(unittest.TestCase):
    def test_quick_ab_mocked_pass_uses_sd_hexagon_verbose_and_writes_strict_json(self) -> None:
        w, h, f = 32, 32, 5
        rgb_bytes = _make_gradient_rgb(f, w, h)
        pcm_bytes = _make_stereo_f32_pcm(256)
        rgb_sha = H3.hashlib.sha256(rgb_bytes).hexdigest()
        pcm_sha = H3.hashlib.sha256(pcm_bytes).hexdigest()
        seen_cmds = []

        def fake_shell(self, script: str, *, timeout: int = 120):
            seen_cmds.append(script)
            if "stat -c %s" in script:
                return mock.Mock(returncode=0, stdout=f"{len(rgb_bytes)}\n", stderr="")
            return mock.Mock(returncode=0, stdout="", stderr="")

        def fake_pull(self, remote: str, local: Path, *, timeout: int = 120) -> bool:
            if remote.endswith("/run.log"):
                buf = "600.00" if "arm_b" in remote else "800.00"
                local.write_text(
                    f"[sdcpp:I] minimax_h3 compute buffer size: {buf} MB(VRAM) on HTP0\n"
                    "ggml-hex: HTP0 supports-op RMS_NORM|x|32x64|f32|128|HTP0|yes\n"
                    "[h3-cli] DONE\n",
                    encoding="utf-8",
                )
                return True
            if remote.endswith("/metrics.json"):
                compared = "arm_b" in remote
                metrics = {
                    "width": w,
                    "height": h,
                    "frames": f,
                    "sample_rate": 32000,
                    "channels": 2,
                    "sample_count": 256,
                    "init_seconds": 1.2,
                    "generate_seconds": 9.8,
                    "peak_process_rss_kib": 102400,
                    "quality": {
                        "compared": compared,
                        "size_match": True,
                        "rgb_sha256": rgb_sha,
                        "pcm_sha256": pcm_sha,
                        "exact_rgb": compared,
                        "exact_pcm": compared,
                        "max_channel_delta": 0,
                        "psnr_db": None,
                        "pcm_nan_inf": 0,
                        "pcm_rms_db": [-10.0, -11.0],
                        "pcm_corr_min": 1.0,
                        "pcm_max_abs_diff": 0.0,
                    },
                }
                local.write_text(json.dumps(metrics), encoding="utf-8")
                return True
            if remote.endswith("/golden_rgb.bin"):
                local.write_bytes(rgb_bytes)
                return True
            if remote.endswith("/golden_pcm.bin"):
                local.write_bytes(pcm_bytes)
                return True
            return False

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "report.json"
            with mock.patch.object(H3.AdbRunner, "shell", fake_shell), mock.patch.object(
                H3.AdbRunner, "pull", fake_pull
            ):
                rc = H3.main(
                    [
                        "--preset", "quick",
                        "--width", str(w),
                        "--height", str(h),
                        "--frames", str(f),
                        "--ab-mlp-chunk", "64",
                        "--remote-bin-dir", "/data/local/tmp/bin",
                        "--model-dir", "/data/local/tmp/models",
                        "--skip-dmesg",
                        "--out-json", str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            cli_cmds = [c for c in seen_cmds if "h3_bench_cli" in c]
            self.assertEqual(len(cli_cmds), 2)
            for cmd in cli_cmds:
                self.assertIn("SD_HEXAGON_VERBOSE=1", cmd)
                self.assertNotIn("GGML_HEXAGON_VERBOSE", cmd)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])
            self.assertTrue(data["ab_comparison"]["passed"])
            self.assertAlmostEqual(data["ab_comparison"]["buf_reduction_pct"], 25.0, places=2)

    def test_timeout_truncated_json_empty_stat_corrupt_ppm_and_missing_dumps_fail_cleanly(self) -> None:
        def fake_shell(self, script: str, *, timeout: int = 120):
            if "h3_bench_cli" in script:
                raise subprocess.TimeoutExpired(cmd=script, timeout=timeout, output="partial out")
            if "stat -c %s" in script:
                return mock.Mock(returncode=0, stdout="   \n  \n", stderr="")
            return mock.Mock(returncode=0, stdout="", stderr="")

        def fake_pull(self, remote: str, local: Path, *, timeout: int = 120) -> bool:
            if remote.endswith("/metrics.json"):
                local.write_text("{truncated json", encoding="utf-8")
                return True
            if remote.endswith(".ppm"):
                local.write_bytes(b"NOT_A_PPM")
                return True
            return False

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "fail_report.json"
            with mock.patch.object(H3.AdbRunner, "shell", fake_shell), mock.patch.object(
                H3.AdbRunner, "pull", fake_pull
            ):
                rc = H3.main(
                    [
                        "--preset", "quick",
                        "--width", "32",
                        "--height", "32",
                        "--frames", "5",
                        "--ab-mlp-chunk", "64",
                        "--remote-bin-dir", "/data/local/tmp/bin",
                        "--model-dir", "/data/local/tmp/models",
                        "--skip-dmesg",
                        "--out-json", str(out_json),
                    ]
                )
            self.assertEqual(rc, 1)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertFalse(data["passed"])
            self.assertFalse(data["ab_comparison"]["exact_rgb"])
            self.assertFalse(data["ab_comparison"]["exact_pcm"])
            self.assertTrue(any("arm_timeout" in r for r in data["arms"][0]["stability"]["reasons"]))
            self.assertTrue(any("metrics_json_parse_error" in r for r in data["arms"][0]["stability"]["reasons"]))
            self.assertTrue(any("rgb_dump_missing_or_empty" in r for r in data["arms"][0]["rgb"]["reasons"]))
            self.assertTrue(any("pcm_dump_missing_or_empty" in r for r in data["arms"][0]["pcm"]["reasons"]))


if __name__ == "__main__":
    unittest.main()
