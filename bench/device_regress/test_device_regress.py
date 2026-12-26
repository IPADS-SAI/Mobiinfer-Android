#!/usr/bin/env python3
"""Offline unit tests for `bench/device_regress/run_device_regress.py` (0 device required)."""

from __future__ import annotations

import base64
import hashlib
import http.server
import io
import json
import os
import re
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

        self.server.requests.append((self.path, self.headers.get("Authorization"), body))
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
            # Read the first colored pixel independently of request order.
            image = base64.b64decode(last[0]["image_url"]["url"].split(",", 1)[1])
            start = image.index(b"IDAT") + 4
            pixels = zlib.decompress(image[start:])
            reply = "The tiles are crimson." if pixels[1] > pixels[3] else "格子是蓝色的。"
        elif "verification needle code" in str(last):
            session = "alpha-42" if len(msgs) == 1 else "beta-17"
            needle = re.search(rf"for session {session} is (NEBULA-[0-9]+)", msgs[0]["content"])
            reply = f"Code: **{needle[1]}**" if needle else "NEBULA-714209"
        else:
            reply = "1,2,3,4,5,6,7,8,9,10,11,12 sum=78"

        delta = {"content": reply}
        if self.server.answer_mode == "wrong_prefix":
            delta = {"content": reply.replace("NEBULA-", "UNKNOWN-")}
        elif self.server.answer_mode == "negative":
            delta = {"content": "not red" if "crimson" in reply else "不是蓝色"}
        elif self.server.answer_mode == "constant":
            delta = {"content": "714209"}
        elif self.server.answer_mode == "hidden":
            delta = {"reasoning_content": reply, "content": "No answer."}
        elif self.server.answer_mode == "both" and len(msgs) == 1:
            delta = {"content": " ".join(re.findall(r"NEBULA-[0-9]+", last))}
        elif self.server.answer_mode == "repeat" and len(msgs) > 1:
            delta = {"content": msgs[1]["content"]}

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        evt = {
            "id": "mock",
            "choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 32, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 16}},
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

    def test_instrumentation_requires_real_success_in_raw_output(self) -> None:
        summary = "OK (1 test)\nINSTRUMENTATION_CODE: -1\n"
        start = "INSTRUMENTATION_STATUS_CODE: 1\n"
        success = "INSTRUMENTATION_STATUS_CODE: 0\n"
        for code in (-4, -3, -2, -1):
            with self.subTest(code=code):
                result = dr.parse_am_instrument_output(
                    start + f"INSTRUMENTATION_STATUS_CODE: {code}\n" + summary,
                )
                self.assertFalse(result["passed"])
                self.assertEqual(result["tests_passed"], 0)
                self.assertEqual(result["tests_skipped"], int(code in (-3, -4)))
        for output in (
            summary, start + summary, success + summary,
            start + success + "OK (1 test)\n",
            start + success + summary.replace("CODE: -1", "CODE: 0"),
            start + success + summary.replace("1 test", "2 tests"),
            "INSTRUMENTATION_STATUS: numtests=2\n" + start + success + summary,
            "INSTRUMENTATION_RESULT: shortMsg=Process died\n" + start + success + summary,
        ):
            with self.subTest(output=output):
                self.assertFalse(dr.parse_am_instrument_output(output)["passed"])
        self.assertTrue(dr.parse_am_instrument_output(start + success + summary)["passed"])
        self.assertTrue(dr.parse_am_instrument_output(
            (start + success) * 2 + summary.replace("1 test", "2 tests"),
        )["passed"])

    def test_ui_runner_rejects_ok_without_raw_status(self) -> None:
        args = dr.build_arg_parser().parse_args([])
        adb = dr.AdbClient()
        with mock.patch.object(adb, "run", return_value=mock.Mock(
                returncode=0, stdout="OK (1 test)\n", stderr="")) as run:
            result = dr.run_suite_android_ui(args, adb)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIn("-r", run.call_args.args)

    def test_unavailable_logcat_is_not_zero_ssr(self) -> None:
        args = dr.build_arg_parser().parse_args(["--cli-cmd", "echo repeated"])
        with mock.patch.object(dr.subprocess, "run", return_value=mock.Mock(
                returncode=0, stdout="repeated", stderr="")):
            result = dr.run_suite_text_spec(args, dr.AdbClient(), None)
        self.assertEqual(result["verdict"], "PASS")
        self.assertFalse(result["health"]["logcat_checked"])
        self.assertIsNone(result["metrics"]["ssr_count"])
        self.assertIsNone(result["metrics"]["crash_count"])
        report = dr.render_markdown_report({"suites": {"text_spec": result}})
        self.assertNotIn("SSR=0", report)
        self.assertIn("not checked", report)

        adb = dr.AdbClient(serial="OFFLINE")
        for code, output in [(1, "permission denied"), (0, ""), (0, "--------- beginning of main")]:
            with self.subTest(code=code, output=output), mock.patch.object(
                adb, "run", return_value=mock.Mock(returncode=code, stdout=output),
            ), mock.patch.object(dr.subprocess, "run", return_value=mock.Mock(
                    returncode=0, stdout="repeated", stderr="")):
                result = dr.run_suite_text_spec(args, adb, None)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertFalse(result["health"]["logcat_checked"])
                self.assertIsNone(result["metrics"]["ssr_count"])
        with mock.patch.object(adb, "run", side_effect=dr.subprocess.TimeoutExpired("logcat", 30)):
            health = adb.scan_logcat_since("12-27 10:00:00.000")
            self.assertFalse(health["logcat_checked"])
            self.assertIn("unavailable", health["error"])
            self.assertFalse(adb.logcat_timestamp())
        with mock.patch.object(adb, "run", return_value=mock.Mock(returncode=0, stdout="clean logs")):
            health = adb.scan_logcat_since("12-27 10:00:00.000")
            self.assertTrue(health["logcat_checked"])
            self.assertEqual(health["ssr_count"], 0)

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

    def setUp(self) -> None:
        offline = mock.patch.dict(os.environ, {
            "ANDROID_SERIAL": "", "no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1",
        })
        offline.start()
        self.addCleanup(offline.stop)
        self.server.requests = []
        self.server.answer_mode = "normal"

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
            self.assertIn("127.0.0.1:8080/v1/chat/completions", rep["suites"]["text_spec"]["planned_action"])
            self.assertIn("127.0.0.1:8081/v1/images/generations", rep["suites"]["imagegen"]["planned_action"])
            self.assertFalse(rep["config"]["image_model"])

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

    def test_separate_chat_and_image_services(self) -> None:
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler) as image:
            image.requests = []
            url = f"http://127.0.0.1:{image.server_address[1]}/v1"
            thread = threading.Thread(target=image.serve_forever, daemon=True)
            thread.start()
            args = [
                "--server-url", self.base_url, "--api-key", "chat-only", "--model", "text-model",
                "--image-server-url", url,
            ]
            try:
                with tempfile.TemporaryDirectory() as td, mock.patch("sys.stdout", io.StringIO()) as out:
                    report = Path(td) / "full.json"
                    rc = dr.main(args + [
                        "--suite", "full", "--skip-android-ui", "--skip-vlm", "--skip-longctx",
                        "--image-api-key", "image-only", "--image-model", "moss", "--json-out", str(report),
                    ])
                    self.assertEqual(rc, 0)
                    self.assertEqual(len(self.server.requests), 2)
                    for path, key, req in self.server.requests:
                        self.assertEqual((path, key), ("/v1/chat/completions", "Bearer chat-only"))
                        self.assertEqual(req["model"], "text-model")
                    self.assertEqual(len(image.requests), 1)
                    path, key, req = image.requests[0]
                    self.assertEqual((path, key), ("/v1/images/generations", "Bearer image-only"))
                    self.assertEqual(req["model"], "moss")
                    body = report.read_text()
                    self.assertEqual(json.loads(body)["config"]["image_server_url"], url)
                    for secret in ("chat-only", "image-only"):
                        self.assertNotIn(secret, body + out.getvalue())

                    self.assertEqual(dr.main(args + ["--suite", "imagegen"]), 0)
                    self.assertEqual(len(image.requests), 2)
                    _, key, req = image.requests[-1]
                    self.assertIsNone(key)
                    self.assertNotIn("model", req)
            finally:
                image.shutdown()
                thread.join()

    def test_image_auth_only_inherited_by_legacy_shared_gateway(self) -> None:
        args = dr.build_arg_parser().parse_args(["--api-key", "chat-only"])
        with mock.patch.object(dr, "post_image_generation", return_value=(dr.make_checkerboard_png_bytes(), 1)) as post:
            self.assertEqual(dr.run_suite_imagegen(args, dr.AdbClient())["verdict"], "PASS")
            self.assertEqual(post.call_args.kwargs["server_url"], "http://127.0.0.1:8081")
            self.assertFalse(post.call_args.kwargs["api_key"])
        with mock.patch("sys.stdout", io.StringIO()):
            rc = dr.main(["--suite", "imagegen", "--server-url", self.base_url, "--api-key", "shared"])
        self.assertEqual(rc, 0)
        path, key, req = self.server.requests[-1]
        self.assertEqual((path, key), ("/v1/images/generations", "Bearer shared"))
        self.assertNotIn("model", req)

    def test_constant_hidden_and_repeated_replies_do_not_pass(self) -> None:
        for suite, modes in (
            ("longctx_kvsnap", ("constant", "hidden", "repeat", "both", "wrong_prefix")),
            ("vlm", ("constant", "hidden", "negative")),
        ):
            for mode in modes:
                with self.subTest(suite=suite, mode=mode), mock.patch("sys.stdout", io.StringIO()):
                    self.server.answer_mode = mode
                    self.assertEqual(dr.main(["--suite", suite, "--server-url", self.base_url]), 1)

    def test_error_after_visible_reply_fails(self) -> None:
        reply = {"choices": [{"delta": {"content": "red"}}]}
        error = {"error": {"message": "generation failed"}}
        for mime, body in (
            ("application/json", json.dumps(error)),
            ("text/event-stream", f"data: {json.dumps(reply)}\n\ndata: {json.dumps(error)}\n\ndata: [DONE]\n"),
        ):
            resp = io.BytesIO(body.encode())
            resp.headers = {"Content-Type": mime}
            with self.subTest(mime=mime), mock.patch.object(dr.urllib.request, "urlopen", return_value=resp):
                with self.assertRaisesRegex(ValueError, "chat completion error"):
                    dr.post_chat_completion(server_url=self.base_url, model="text", messages=[], max_tokens=8)

    def test_nonstream_visible_answer_excludes_reasoning(self) -> None:
        resp = io.BytesIO(json.dumps({
            "choices": [{"message": {"reasoning_content": "blue", "content": "<think>blue</think>red"}}],
        }).encode())
        resp.headers = {"Content-Type": "application/json"}
        with mock.patch.object(dr.urllib.request, "urlopen", return_value=resp):
            result = dr.post_chat_completion(
                server_url=self.base_url, model="text", messages=[], max_tokens=8, answer_only=True,
            )
        self.assertEqual(result["text"], "red")
        self.assertIsNone(result["cached_tokens"])

    def test_same_color_for_both_images_fails(self) -> None:
        args = dr.build_arg_parser().parse_args([])
        for reply in ("red", "blue", "red and blue"):
            with self.subTest(reply=reply), mock.patch.object(dr, "post_chat_completion", return_value={
                "http_status": 200, "text": reply,
            }):
                self.assertEqual(dr.run_suite_vlm(args, dr.AdbClient())["verdict"], "FAIL")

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
            metrics = rep["suites"]["longctx_kvsnap"]["metrics"]
            self.assertEqual(metrics["turn2_cached_tokens"], 16)
            self.assertFalse(metrics["snapshot_reload_checked"])
            # Only the common prefix contains the second record, never the first answer.
            followup, = [req for _, _, req in self.server.requests if len(req.get("messages", [])) == 3]
            log, assistant, question = followup["messages"]
            codes = re.findall(r"NEBULA-[0-9]+", log["content"])
            self.assertEqual(len(set(codes)), 2)
            self.assertIn(codes[0], assistant["content"])
            self.assertNotIn(codes[1], assistant["content"] + question["content"])
            images = [req["messages"][0]["content"] for _, _, req in self.server.requests
                      if req.get("messages") and isinstance(req["messages"][0]["content"], list)]
            self.assertEqual(len(images), 2)
            self.assertEqual(images[0][1], images[1][1])
            self.assertNotEqual(images[0][0], images[1][0])
            self.assertEqual(rep["suites"]["vlm"]["metrics"]["http_status"], 200)
            self.assertEqual(rep["suites"]["imagegen"]["metrics"]["width"], 64)
            self.assertTrue(img_out.is_file())


if __name__ == "__main__":
    unittest.main()
