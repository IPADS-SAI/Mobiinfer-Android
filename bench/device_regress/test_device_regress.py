#!/usr/bin/env python3
"""Offline unit tests for `bench/device_regress/run_device_regress.py` (0 device required)."""

from __future__ import annotations

import base64
import hashlib
import http.server
import io
import json
import struct
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_device_regress as dr  # noqa: E402


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Create a valid solid-color RGB PNG for testing flat/grey image rejection."""
    raw = bytearray()
    row = bytes(rgb) * width
    for _ in range(height):
        raw.append(0)
        raw.extend(row)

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


def _make_filtered_gradient_png(width: int, height: int, filter_type: int = 4) -> bytes:
    """Create a gradient RGB PNG using the specified PNG scanline filter (0..4)."""
    stride = width * 3
    raw_pixels = bytearray(height * stride)
    for y in range(height):
        for x in range(width):
            off = y * stride + x * 3
            raw_pixels[off] = (x * 4 + y * 2) & 0xFF
            raw_pixels[off + 1] = (y * 5 + x) & 0xFF
            raw_pixels[off + 2] = ((x ^ y) * 7) & 0xFF

    filtered = bytearray()
    prev = bytes(stride)
    for y in range(height):
        row = raw_pixels[y * stride : (y + 1) * stride]
        filtered.append(filter_type)
        if filter_type == 0:
            filtered.extend(row)
        elif filter_type == 1:
            for i in range(stride):
                left = row[i - 3] if i >= 3 else 0
                filtered.append((row[i] - left) & 0xFF)
        elif filter_type == 2:
            for i in range(stride):
                filtered.append((row[i] - prev[i]) & 0xFF)
        elif filter_type == 3:
            for i in range(stride):
                left = row[i - 3] if i >= 3 else 0
                filtered.append((row[i] - ((left + prev[i]) >> 1)) & 0xFF)
        elif filter_type == 4:
            for i in range(stride):
                left = row[i - 3] if i >= 3 else 0
                up = prev[i]
                up_left = prev[i - 3] if i >= 3 else 0
                filtered.append((row[i] - dr._paeth_predictor(left, up, up_left)) & 0xFF)
        prev = bytes(row)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(filtered), level=6))
        + _chunk(b"IEND", b"")
    )


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path.endswith("/images/generations"):
            png = dr.make_checkerboard_png_bytes(64, 64, cell=8)
            resp = {
                "created": 1,
                "data": [{"b64_json": base64.b64encode(png).decode("ascii")}],
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        msgs = body.get("messages") or []
        last = msgs[-1]["content"] if msgs else ""
        if isinstance(last, list):
            reply = "Red, blue, and black/white checkerboard pattern."
        elif "verification needle code" in str(last) or "CONFIRMED" in str(last):
            reply = "NEBULA-714209 CONFIRMED"
        else:
            reply = "1,2,3,4,5,6,7,8,9,10,11,12 sum=78"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        evt = {
            "id": "mock",
            "choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 32, "completion_tokens": 12},
            "timings": {
                "prompt_n": 32,
                "prompt_per_second": 400.0,
                "predicted_n": 12,
                "predicted_per_second": 40.0,
            },
        }
        self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestPngGeneratorAndDetector(unittest.TestCase):
    def test_pure_python_png_generator_and_checkerboard_passes(self) -> None:
        png = dr.make_checkerboard_png_bytes(64, 64, cell=8)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        res = dr.verify_generated_image_bytes(
            png, min_width=64, min_height=64, min_luma_std=5.0, allow_pil=False
        )
        self.assertTrue(res["passed"], f"checkerboard failed: {res}")
        self.assertEqual((res["width"], res["height"]), (64, 64))
        self.assertGreater(res["luma_std"], 50.0)

    def test_gradient_png_filters_pass(self) -> None:
        for flt in range(5):
            png = _make_filtered_gradient_png(64, 64, filter_type=flt)
            res = dr.verify_generated_image_bytes(
                png, min_width=64, min_height=64, min_luma_std=5.0, allow_pil=False
            )
            self.assertTrue(res["passed"], f"filter={flt} failed: {res}")

    def test_flat_grey_and_black_images_fail(self) -> None:
        grey = _make_solid_png(128, 128, (128, 128, 128))
        res_grey = dr.verify_generated_image_bytes(
            grey, min_width=64, min_height=64, min_luma_std=5.0, allow_pil=False
        )
        self.assertTrue(res_grey["valid_format"])
        self.assertEqual(res_grey["luma_std"], 0.0)
        self.assertFalse(res_grey["passed"])

        black = _make_solid_png(128, 128, (0, 0, 0))
        res_black = dr.verify_generated_image_bytes(
            black, min_width=64, min_height=64, min_luma_std=5.0, allow_pil=False
        )
        self.assertFalse(res_black["passed"])

    def test_too_small_image_fails(self) -> None:
        small = dr.make_checkerboard_png_bytes(32, 32, cell=4)
        res = dr.verify_generated_image_bytes(
            small, min_width=64, min_height=64, min_luma_std=5.0, allow_pil=False
        )
        self.assertFalse(res["passed"])
        self.assertIn("32x32 < 64x64", res["error"])


class TestParsersAndGates(unittest.TestCase):
    def test_logcat_ssr_and_crash_parser(self) -> None:
        clean = "12-26 10:00:00.000 100 100 I MobiInfer: decode complete\n"
        res_clean = dr.scan_logcat_for_ssr_and_crash(clean)
        self.assertFalse(res_clean["ssr_detected"])
        self.assertFalse(res_clean["crash_detected"])

        ssr_log = (
            "12-26 10:00:01.000 100 100 E FastRPC: cdsp_ssr triggered\n"
            "12-26 10:00:02.000 100 100 E FastRPC: AEE_ECONNRESET on domain 3\n"
            "12-26 10:00:03.000 100 100 E AndroidRuntime: FATAL EXCEPTION: main\n"
        )
        res_bad = dr.scan_logcat_for_ssr_and_crash(ssr_log)
        self.assertTrue(res_bad["ssr_detected"])
        self.assertEqual(res_bad["ssr_count"], 2)
        self.assertTrue(res_bad["crash_detected"])
        self.assertEqual(res_bad["crash_count"], 1)

    def test_baseline_regression_gate(self) -> None:
        baseline = {
            "suites": {
                "text_spec": {
                    "metrics": {"decode_tps": 40.0, "mem_rise_mib": 100.0}
                }
            }
        }
        ok = dr.evaluate_baseline_gate(
            current_tps=38.5, current_mem_rise_mib=250.0, baseline=baseline
        )
        self.assertTrue(ok["passed"], f"unexpected fail: {ok}")

        tps_fail = dr.evaluate_baseline_gate(
            current_tps=36.0, current_mem_rise_mib=110.0, baseline=baseline, max_tps_drop_pct=5.0
        )
        self.assertFalse(tps_fail["passed"])
        self.assertIn("dropped 10.00%", tps_fail["reasons"][0])

        mem_fail = dr.evaluate_baseline_gate(
            current_tps=40.0, current_mem_rise_mib=320.0, baseline=baseline, max_mem_rise_mib=200.0
        )
        self.assertFalse(mem_fail["passed"])
        self.assertIn("220.00 MiB > 200.00 MiB", mem_fail["reasons"][0])

    def test_am_instrument_output_parser(self) -> None:
        ok_out = "com.mobiinfer.demo.ExampleInstrumentedTest:.\n\nTime: 0.42\n\nOK (3 tests)\n"
        r_ok = dr.parse_am_instrument_output(ok_out, returncode=0)
        self.assertTrue(r_ok["passed"])
        self.assertEqual((r_ok["tests_run"], r_ok["tests_passed"], r_ok["tests_failed"]), (3, 3, 0))

        fail_out = "Time: 1.11\nThere was 1 failure:\n...\nFAILURES!!!\nTests run: 4,  Failures: 1\n"
        r_fail = dr.parse_am_instrument_output(fail_out, returncode=0)
        self.assertFalse(r_fail["passed"])
        self.assertEqual((r_fail["tests_run"], r_fail["tests_passed"], r_fail["tests_failed"]), (4, 3, 1))

        crash_out = "INSTRUMENTATION_FAILED: com.mobiinfer.demo.test/androidx.test.runner.AndroidJUnitRunner\n"
        r_crash = dr.parse_am_instrument_output(crash_out, returncode=1)
        self.assertFalse(r_crash["passed"])

    def test_meminfo_and_url_normalization(self) -> None:
        mem = dr.parse_meminfo_mib("MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n")
        self.assertEqual(mem["mem_total_mib"], 16000.0)
        self.assertEqual(mem["mem_available_mib"], 8000.0)
        self.assertEqual(dr.build_api_url("http://127.0.0.1:8080", "/chat/completions"), "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(dr.build_api_url("http://127.0.0.1:8080/v1", "/v1/images/generations"), "http://127.0.0.1:8080/v1/images/generations")


class TestCliDryRunAndMockEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_dry_run_plan_and_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jout = Path(td) / "dry.json"
            mout = Path(td) / "dry.md"
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = dr.main([
                    "--serial", "TESTSERIAL",
                    "--suite", "full",
                    "--skip-longctx",
                    "--json-out", str(jout),
                    "--md-out", str(mout),
                    "--dry-run",
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(jout.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], "DRY_RUN")
            self.assertEqual(rep["suites_executed"], ["text_spec", "vlm", "imagegen", "android_ui"])
            self.assertIn("DRY_RUN", mout.read_text(encoding="utf-8"))

    def test_text_spec_r1_r2_sha256_parity_and_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            j1 = Path(td) / "r1.json"
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = dr.main([
                    "--suite", "quick",
                    "--server-url", self.base_url,
                    "--json-out", str(j1),
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(j1.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], "PASS")
            ts = rep["suites"]["text_spec"]["metrics"]
            self.assertTrue(ts["sha256_match"])
            expected_sha = hashlib.sha256(b"1,2,3,4,5,6,7,8,9,10,11,12 sum=78").hexdigest()
            self.assertEqual(ts["r1_sha256"], expected_sha)
            self.assertEqual(ts["r2_sha256"], expected_sha)

            # Re-run using j1 as baseline -> PASS
            with mock.patch("sys.stdout", io.StringIO()):
                rc2 = dr.main([
                    "--suite", "text_spec",
                    "--server-url", self.base_url,
                    "--baseline", str(j1),
                ])
            self.assertEqual(rc2, 0)

            # Baseline with higher TPS -> FAIL (>5% drop)
            bad_base = Path(td) / "bad_base.json"
            bad_base.write_text(json.dumps({"decode_tps": 100.0}), encoding="utf-8")
            with mock.patch("sys.stdout", io.StringIO()):
                rc3 = dr.main([
                    "--suite", "text_spec",
                    "--server-url", self.base_url,
                    "--baseline", str(bad_base),
                ])
            self.assertEqual(rc3, 1)

    def test_longctx_vlm_and_imagegen_mock_http(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jout = Path(td) / "full_no_ui.json"
            img_out = Path(td) / "gen.png"
            with mock.patch("sys.stdout", io.StringIO()):
                rc = dr.main([
                    "--suite", "full",
                    "--skip-android-ui",
                    "--longctx-tokens", "512",
                    "--server-url", self.base_url,
                    "--image-out", str(img_out),
                    "--json-out", str(jout),
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(jout.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], "PASS")
            self.assertTrue(rep["suites"]["longctx_kvsnap"]["metrics"]["turn1_needle_hit"])
            self.assertTrue(rep["suites"]["longctx_kvsnap"]["metrics"]["turn2_needle_hit"])
            self.assertEqual(rep["suites"]["vlm"]["metrics"]["http_status"], 200)
            self.assertEqual(rep["suites"]["imagegen"]["metrics"]["width"], 64)
            self.assertTrue(img_out.is_file())


if __name__ == "__main__":
    unittest.main()
