#!/usr/bin/env python3
"""Host unit tests for `bench/t2i/run_t2i_bench.py` (no phone/network required)."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_t2i_bench as t2i  # noqa: E402


def _make_png(width: int, height: int, *, filter_type: int = 0, blank: bool = False, rgba: bool = False) -> bytes:
    """Generate a valid PNG using specified PNG filter type (0..4) for testing."""
    channels = 4 if rgba else 3
    color_type = 6 if rgba else 2
    stride = width * channels
    raw_pixels = bytearray(height * stride)
    for y in range(height):
        for x in range(width):
            off = y * stride + x * channels
            if blank:
                raw_pixels[off] = 64
                raw_pixels[off + 1] = 64
                raw_pixels[off + 2] = 64
            else:
                raw_pixels[off] = (x * 5 + y * 3) & 0xFF
                raw_pixels[off + 1] = (y * 7 + x) & 0xFF
                raw_pixels[off + 2] = ((x ^ y) * 9) & 0xFF
            if rgba:
                raw_pixels[off + 3] = 255

    filtered = bytearray()
    prev = bytes(stride)
    for y in range(height):
        row = raw_pixels[y * stride : (y + 1) * stride]
        filtered.append(filter_type)
        if filter_type == 0:
            filtered.extend(row)
        elif filter_type == 1:  # Sub
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                filtered.append((row[i] - left) & 0xFF)
        elif filter_type == 2:  # Up
            for i in range(stride):
                filtered.append((row[i] - prev[i]) & 0xFF)
        elif filter_type == 3:  # Average
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                up = prev[i]
                filtered.append((row[i] - ((left + up) >> 1)) & 0xFF)
        elif filter_type == 4:  # Paeth
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                up = prev[i]
                up_left = prev[i - channels] if i >= channels else 0
                filtered.append((row[i] - t2i._paeth_predictor(left, up, up_left)) & 0xFF)
        prev = bytes(row)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(filtered), level=6))
        + _chunk(b"IEND", b"")
    )


def _make_minimal_jpeg(width: int, height: int) -> bytes:
    """Generate a minimal structurally valid JPEG header (SOI + SOF0 + payload + EOI)."""
    sof0_body = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_body) + 2) + sof0_body
    # Varied entropy bytes so stdlib fallback variance check passes cleanly.
    payload = bytes((i * 37 + 13) & 0xFF for i in range(512))
    return b"\xff\xd8" + sof0 + b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00" + payload + b"\xff\xd9"


class TestSizeParsing(unittest.TestCase):
    def test_default_two_resolutions(self) -> None:
        self.assertEqual(t2i.parse_sizes("256x256,1024x1024"), [(256, 256), (1024, 1024)])

    def test_dedup_and_whitespace(self) -> None:
        self.assertEqual(
            t2i.parse_sizes(" 256X256 , 512x512 , 256x256 "),
            [(256, 256), (512, 512)],
        )

    def test_invalid_sizes(self) -> None:
        for bad in ("", "abc", "0x256", "256x-8", "250x256", "256"):
            with self.assertRaises(ValueError):
                t2i.parse_sizes(bad)


class TestModelPrefsPatching(unittest.TestCase):
    def test_preserves_existing_keys_and_overrides_t2i(self) -> None:
        existing = (
            "<?xml version='1.0' encoding='utf-8' standalone='yes' ?>\n"
            "<map>\n"
            '    <boolean name="image_extra_owner.sd-moss-image-q4.flux2-vae.safetensors" value="true" />\n'
            '    <int name="minicpm47_memory_budget_v3_mb" value="11600" />\n'
            '    <int name="image_gen_width" value="512" />\n'
            "</map>\n"
        )
        patched = t2i.patch_model_prefs_xml(
            existing,
            model_id="sd-moss-image-q4",
            width=1024,
            height=1024,
            steps=8,
            cfg=1.0,
            seed=42,
            negative_prompt="blurry",
        )
        root = ET.fromstring(patched)
        by_name = {el.attrib["name"]: el for el in root}
        self.assertEqual(by_name["image_extra_owner.sd-moss-image-q4.flux2-vae.safetensors"].attrib["value"], "true")
        self.assertEqual(by_name["minicpm47_memory_budget_v3_mb"].attrib["value"], "11600")
        self.assertEqual(by_name["selected_model_id"].text, "sd-moss-image-q4")
        self.assertEqual(by_name["image_gen_width"].attrib["value"], "1024")
        self.assertEqual(by_name["image_gen_height"].attrib["value"], "1024")
        self.assertEqual(by_name["image_gen_steps.sd-moss-image-q4"].attrib["value"], "8")
        self.assertEqual(by_name["image_gen_steps.sd-moss-image-q4.custom"].attrib["value"], "true")
        self.assertEqual(by_name["image_gen_cfg.sd-moss-image-q4"].attrib["value"], "1.0")
        self.assertEqual(by_name["image_gen_seed"].attrib["value"], "42")
        self.assertEqual(by_name["image_gen_negative_prompt"].text, "blurry")

    def test_handles_empty_or_corrupt_xml(self) -> None:
        patched = t2i.patch_model_prefs_xml("not-xml", "sd-moss-image-q4", 256, 256, 8, 1.0, 42)
        root = ET.fromstring(patched)
        self.assertEqual(root.tag, "map")


class TestImageVerification(unittest.TestCase):
    def test_valid_png_all_filters_pure_stdlib(self) -> None:
        for flt in range(5):
            data = _make_png(64, 64, filter_type=flt, blank=False, rgba=(flt == 4))
            res = t2i.verify_image_bytes(data, 64, 64, allow_pil=False)
            self.assertTrue(res["passed"], f"filter {flt} failed: {res}")
            self.assertEqual(res["format"], "PNG")
            self.assertEqual(res["width"], 64)
            self.assertEqual(res["height"], 64)
            self.assertEqual(len(res["sha256"]), 64)
            self.assertGreater(res["luma_std"], 10.0)
            self.assertGreater(res["pixel_variance"], 100.0)

    def test_blank_png_rejected(self) -> None:
        data = _make_png(64, 64, blank=True)
        res = t2i.verify_image_bytes(data, 64, 64, allow_pil=False)
        self.assertTrue(res["valid_format"])
        self.assertTrue(res["dimensions_match"])
        self.assertFalse(res["non_blank"])
        self.assertFalse(res["passed"])

    def test_dimension_mismatch_rejected(self) -> None:
        data = _make_png(256, 256, blank=False)
        res = t2i.verify_image_bytes(data, 1024, 1024, allow_pil=False)
        self.assertTrue(res["valid_format"])
        self.assertFalse(res["dimensions_match"])
        self.assertFalse(res["passed"])

    def test_corrupt_png_crc_rejected(self) -> None:
        data = bytearray(_make_png(32, 32, blank=False))
        data[-16] ^= 0xFF
        res = t2i.verify_image_bytes(bytes(data), 32, 32, allow_pil=False)
        self.assertFalse(res["valid_format"])
        self.assertFalse(res["passed"])

    def test_jpeg_header_verification(self) -> None:
        jpg = _make_minimal_jpeg(1024, 1024)
        res = t2i.verify_image_bytes(jpg, 1024, 1024, allow_pil=False)
        self.assertTrue(res["passed"], f"JPEG failed: {res}")
        self.assertEqual(res["format"], "JPEG")
        self.assertEqual((res["width"], res["height"]), (1024, 1024))


class TestPipelineLogParser(unittest.TestCase):
    SAMPLE_LOG = """
12-22 20:05:35.001 64499 [imagegen] new_sd_ctx done: MOSS-Image @ImageEngine.kt:475
12-22 20:05:35.005 64499 [image] load OK in 4125 ms, native heap 128 MB @ImageStackLifecycleCoordinator.kt:214
12-22 20:05:35.010 64499 [image] generate start: native heap 128 MB @MainActivity.kt:1744
[image_jni] 42441200 generate start 1024x1024 steps=8 cfg=1.0 seed=42 prompt="A sunlit ceramic teapot"
[image_jni] 42444969 [sdcpp:I] [seg] qwen3.5 exec=3672.6ms segs=4 wstart=3415.1 sched=226.8 | dev HTP0 free=4096MB total=4096MB resident=3978MB --- ggml_runner.cpp:739
[image_jni] 42444969 [sdcpp:I] get_learned_condition completed, taking 3.67s --- image.cpp:588
[image_jni] 42448332 [sdcpp:I] MOSS-Image compute buffer size: 180.66 MB(VRAM) on HTP0 (peak across 1 segment) --- ggml_runner.cpp:1224
[image_jni] 42448332 [sdcpp:I] [seg] MOSS-Image exec=3338.1ms segs=1 wstart=1754.8 sched=1511.7 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42448333 PHASE sampling
[image_jni] 42449821 [sdcpp:I] [seg] MOSS-Image exec=1486.4ms segs=1 wstart=0.1 sched=1462.3 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42451336 [sdcpp:I] [seg] MOSS-Image exec=1512.5ms segs=1 wstart=0.1 sched=1488.3 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42452850 [sdcpp:I] [seg] MOSS-Image exec=1514.0ms segs=1 wstart=0.1 sched=1490.0 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42454486 [sdcpp:I] [seg] MOSS-Image exec=1593.0ms segs=1 wstart=0.1 sched=1569.3 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42456095 [sdcpp:I] [seg] MOSS-Image exec=1606.0ms segs=1 wstart=0.1 sched=1582.3 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42457720 [sdcpp:I] [seg] MOSS-Image exec=1622.9ms segs=1 wstart=0.1 sched=1599.4 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42459381 [sdcpp:I] [seg] MOSS-Image exec=1658.6ms segs=1 wstart=0.1 sched=1635.2 | dev HTP0 free=4096MB total=4096MB resident=3709MB --- ggml_runner.cpp:739
[image_jni] 42459393 [sdcpp:I] sampling completed, taking 14.41s --- image.cpp:990
[image_jni] 42459393 PHASE decoding
[image_jni] 42462083 [sdcpp:I] vae compute buffer size: 704.50 MB(VRAM) on HTP0 (peak across 1 segment) --- ggml_runner.cpp:1224
[image_jni] 42462083 [sdcpp:I] [seg] vae exec=2688.8ms segs=1 wstart=41.5 sched=2508.5 | dev HTP0 free=4096MB total=4096MB resident=95MB --- ggml_runner.cpp:739
[image_jni] 42462086 [sdcpp:I] decode_first_stage completed, taking 2.69s --- image.cpp:697
[image_jni] 42462087 [sdcpp:I] generate_image completed in 20.81s --- image.cpp:1183
[image_jni] 42462132 generate done seed=42
12-22 20:06:08.866 64499 [imagegen] generate finished -> ok seed=42 @ImageEngine.kt:630
12-22 20:06:08.869 64499 [image] generate end: seed=42, native heap 139 MB @MainActivity.kt:1762
"""

    def test_parses_full_stage_breakdown(self) -> None:
        parsed = t2i.parse_pipeline_log(self.SAMPLE_LOG)
        self.assertEqual(parsed["status"], "ok")
        self.assertEqual(parsed["model_version"], "MOSS-Image")
        self.assertEqual(parsed["load_ms"], 4125.0)
        self.assertEqual((parsed["config_width"], parsed["config_height"]), (1024, 1024))
        self.assertEqual(parsed["text_encode_ms"], 3670.0)
        self.assertEqual(parsed["text_encode_segments"], 4)
        self.assertEqual(parsed["diffusion_total_ms"], 14410.0)
        self.assertEqual(parsed["diffusion_steps"], 8)
        self.assertAlmostEqual(parsed["diffusion_ms_per_step"], 1801.25, places=2)
        self.assertEqual(parsed["diffusion_step1_ms"], 3338.1)
        self.assertEqual(parsed["diffusion_step1_wstart_ms"], 1754.8)
        self.assertAlmostEqual(parsed["diffusion_steady_ms_per_step"], 1570.49, places=2)
        self.assertEqual(parsed["diffusion_resident_mb"], 3709)
        self.assertEqual(parsed["diffusion_compute_buf_mb"], 180.66)
        self.assertEqual(parsed["vae_decode_ms"], 2690.0)
        self.assertEqual(parsed["vae_tiles"], 1)
        self.assertEqual(parsed["vae_compute_buf_mb"], 704.5)
        self.assertEqual(parsed["native_total_ms"], 20810.0)
        self.assertEqual(parsed["seed_used"], 42)
        self.assertEqual(parsed["native_heap_start_mb"], 128)
        self.assertEqual(parsed["native_heap_end_mb"], 139)

    def test_parses_native_failure(self) -> None:
        log = "12-22 20:06:08.866 64499 [imagegen] generate finished -> native failure: OOM @ImageEngine.kt:630\n"
        parsed = t2i.parse_pipeline_log(log)
        self.assertEqual(parsed["status"], "error")
        self.assertIn("native failure: OOM", parsed["error"])

    def test_extract_run_log_slice_with_marker_and_rotation_fallback(self) -> None:
        marker = "=== T2I_BENCH_RUN_START r1_1024x1024_12345 ==="
        full = (
            "old line 1\n"
            f"{marker}\n"
            "12-24 16:00:01.000 555 [image] loading sd-moss-image-q4\n"
            "[image_jni] 999 generate done seed=42\n"
        )
        sliced = t2i.extract_run_log_slice(full, marker, pid="555")
        self.assertNotIn("old line 1", sliced)
        self.assertIn("generate done seed=42", sliced)

        # Simulate CriticalLog 256 KB rotation dropping the marker line.
        rotated = (
            "12-24 15:59:00.000 444 [image] loading sd-moss-image-q4\n"
            "12-24 16:00:01.000 555 [image] loading sd-moss-image-q4\n"
            "[image_jni] 999 generate done seed=42\n"
        )
        fb = t2i.extract_run_log_slice(rotated, marker, pid="555")
        self.assertNotIn("444 [image]", fb)
        self.assertIn("555 [image] loading", fb)
        self.assertIn("generate done seed=42", fb)


class TestHealthAndSystemParsers(unittest.TestCase):
    def test_logcat_crash_and_ssr_detection(self) -> None:
        clean = "12-24 10:00:00.000 100 100 I image_jni: generate done seed=42\n"
        h_clean = t2i.scan_logcat_for_errors(clean)
        self.assertFalse(h_clean["crash_detected"])
        self.assertFalse(h_clean["ssr_detected"])

        bad = (
            "12-24 10:00:01.000 100 100 E cdsp: cdsp_ssr triggered TLBMISS RW\n"
            "12-24 10:00:02.000 100 100 F libc: Fatal signal 11 (SIGSEGV), code 1\n"
        )
        h_bad = t2i.scan_logcat_for_errors(bad)
        self.assertTrue(h_bad["crash_detected"])
        self.assertTrue(h_bad["ssr_detected"])

    def test_meminfo_and_battery_parsers(self) -> None:
        mem = t2i.parse_meminfo_kb("MemTotal:       15596872 kB\nMemAvailable:   10667212 kB\n")
        self.assertAlmostEqual(mem["mem_total_mib"], 15231.32, places=2)
        self.assertAlmostEqual(mem["mem_available_mib"], 10417.2, places=1)
        batt = t2i.parse_battery_info("  level: 71\n  temperature: 325\n")
        self.assertEqual(batt["level_pct"], 71)
        self.assertEqual(batt["temp_c"], 32.5)

    def test_ui_node_discovery(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<hierarchy>'
            '<node resource-id="com.mobiinfer.demo:id/et_input" text="A teapot" bounds="[20,100][800,200]" />'
            '<node resource-id="com.mobiinfer.demo:id/btn_send" text="" bounds="[820,100][920,200]" />'
            '</hierarchy>'
        )
        self.assertEqual(
            t2i.find_ui_node_center(xml, resource_id="com.mobiinfer.demo:id/btn_send"),
            (870, 150),
        )
        self.assertEqual(
            t2i.find_ui_node_text(xml, "com.mobiinfer.demo:id/et_input"),
            "A teapot",
        )
        # No modal dismiss when btn_send is visible.
        self.assertIsNone(t2i.find_dismiss_dialog_center(xml, "com.mobiinfer.demo:id/btn_send"))

        ota_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<hierarchy>'
            '<node resource-id="com.mobiinfer.demo:id/alertTitle" text="Version 0.5.11 is available" bounds="[100,200][900,300]" />'
            '<node resource-id="android:id/button2" text="Later" bounds="[700,600][900,700]" />'
            '</hierarchy>'
        )
        self.assertEqual(
            t2i.find_dismiss_dialog_center(ota_xml, "com.mobiinfer.demo:id/btn_send"),
            (800, 650),
        )


class TestDryRunAndReports(unittest.TestCase):
    def test_dry_run_emits_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            rc = t2i.main([
                "--sizes", "256x256,1024x1024",
                "--steps", "8",
                "--seed", "42",
                "--runs", "2",
                "--warmup", "1",
                "--out", str(out_dir),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["dry_run"])
            self.assertEqual(rep["config"]["sizes"], ["256x256", "1024x1024"])
            self.assertEqual(len(rep["planned_runs"]), 6)
            md = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("256x256, 1024x1024", md)

    def test_aggregate_and_markdown_rendering(self) -> None:
        runs = [
            {
                "run_id": "w1",
                "size": "256x256",
                "warmup": True,
                "e2e_wall_ms": 9000.0,
                "stages": {"load_ms": 4000.0, "text_encode_ms": 3600.0, "diffusion_total_ms": 2000.0, "diffusion_ms_per_step": 250.0, "diffusion_steady_ms_per_step": 200.0, "diffusion_step1_ms": 550.0, "vae_decode_ms": 700.0, "native_total_ms": 6300.0},
                "memory": {"before_mib": 10000.0, "after_mib": 7000.0, "delta_mem_available_mib": 3000.0, "peak_mem_delta_mib": 4200.0},
                "battery": {"temp_before_c": 28.0, "temp_after_c": 30.0},
                "image": {"valid_format": True, "width": 256, "height": 256, "luma_std": 42.1, "sha256": "a" * 64, "passed": True},
                "health": {"crash_detected": False, "ssr_detected": False},
                "passed": True,
            },
            {
                "run_id": "r1",
                "size": "256x256",
                "warmup": False,
                "e2e_wall_ms": 11200.0,
                "stages": {"load_ms": 3800.0, "text_encode_ms": 3500.0, "diffusion_total_ms": 3100.0, "diffusion_ms_per_step": 387.5, "diffusion_steady_ms_per_step": 310.0, "diffusion_step1_ms": 930.0, "vae_decode_ms": 750.0, "native_total_ms": 7350.0},
                "memory": {"before_mib": 10200.0, "after_mib": 6800.0, "delta_mem_available_mib": 3400.0, "peak_mem_delta_mib": 4600.0},
                "battery": {"temp_before_c": 29.0, "temp_after_c": 31.0},
                "image": {"valid_format": True, "width": 256, "height": 256, "luma_std": 44.2, "sha256": "b" * 64, "passed": True},
                "health": {"crash_detected": False, "ssr_detected": False},
                "passed": True,
            },
            {
                "run_id": "r1",
                "size": "1024x1024",
                "warmup": False,
                "e2e_wall_ms": 25100.0,
                "stages": {"load_ms": 3900.0, "text_encode_ms": 3670.0, "diffusion_total_ms": 14410.0, "diffusion_ms_per_step": 1801.25, "diffusion_steady_ms_per_step": 1570.5, "diffusion_step1_ms": 3338.1, "vae_decode_ms": 2690.0, "native_total_ms": 20810.0},
                "memory": {"before_mib": 10200.0, "after_mib": 5800.0, "delta_mem_available_mib": 4400.0, "peak_mem_delta_mib": 6200.0},
                "battery": {"temp_before_c": 31.0, "temp_after_c": 34.5},
                "image": {"valid_format": True, "width": 1024, "height": 1024, "luma_std": 52.8, "sha256": "c" * 64, "passed": True},
                "health": {"crash_detected": False, "ssr_detected": False},
                "passed": True,
            },
        ]
        summary = t2i.aggregate_runs_by_size([(256, 256), (1024, 1024)], runs)
        # Warmup must be excluded from summary_by_size
        self.assertEqual(summary["256x256"]["measured_runs"], 1)
        self.assertEqual(summary["256x256"]["e2e_wall_ms"]["median"], 11200.0)
        self.assertEqual(summary["1024x1024"]["vae_decode_ms"]["median"], 2690.0)
        self.assertTrue(summary["256x256"]["passed"])
        self.assertTrue(summary["1024x1024"]["passed"])

        md = t2i.render_markdown_report({
            "timestamp_utc": "2026-12-24T00:00:00Z",
            "mode": "app",
            "dry_run": False,
            "config": {"model": "sd-moss-image-q4", "sizes": ["256x256", "1024x1024"], "steps": 8, "cfg": 1.0, "seed": 42, "runs": 1, "warmup": 1, "prompt": "test"},
            "device": {"device_model": "TestPhone", "soc_model": "SM8850", "android_release": "16", "sdk_int": "36", "mem_total_mib": 15231, "app_version_name": "0.5.10-debug"},
            "summary_by_size": summary,
            "runs": runs,
            "overall_passed": True,
        })
        self.assertIn("`256x256`", md)
        self.assertIn("`1024x1024`", md)
        self.assertIn("0 SSR / 0 crash", md)

    def test_cli_adb_env_defaults(self) -> None:
        with mock.patch.dict(os.environ, {"ANDROID_ADB_SERVER_PORT": "5555", "ANDROID_SERIAL": "TESTSER123"}):
            args = t2i.build_arg_parser().parse_args([])
            self.assertEqual(args.adb_port, "5555")
            self.assertEqual(args.serial, "TESTSER123")
            self.assertEqual(args.sizes, "256x256,1024x1024")

    def test_self_test_entrypoint(self) -> None:
        self.assertEqual(t2i.main(["--self-test"]), 0)


if __name__ == "__main__":
    unittest.main()
