#!/usr/bin/env python3
"""Unit tests for bench/kv_first_pressure_bench.py (offline, no device needed)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import kv_first_pressure_bench as kvb  # noqa: E402


class TestKvFirstPressureBench(unittest.TestCase):
    def test_idle_restore_requires_fresh_same_pid_events_in_order(self) -> None:
        log = kvb.LogcatStreamer(MagicMock())
        save = "I/tag( 123): Tier 2 idle Flash KV offload succeeded\n"
        load = "I/tag( 123): restored idle Flash KV state\n"
        log._lines.extend([save, load])
        mark = log.mark()
        log._lines.append(save)
        resume = log.mark()
        log._lines.append(load.replace("123", "9123"))
        background = log.since(mark, 123, resume)
        self.assertFalse(kvb._idle_offload_restored(background, log.since(resume, 123)))
        log._lines.append(load)
        self.assertTrue(kvb._idle_offload_restored(background, log.since(resume, 123)))
        self.assertFalse(kvb._idle_offload_restored(log.since(mark, None), load))
        self.assertFalse(kvb._idle_offload_restored(save + load, ""))
        self.assertFalse(kvb._idle_offload_restored(save + load, load))
        self.assertFalse(kvb._idle_offload_restored(load, save))
        self.assertFalse(kvb._idle_offload_restored(log.since(mark, 123, mark), load))

    def test_restore_requires_matching_history_and_live_process(self) -> None:
        def run():
            return {
                "pid_unchanged": True,
                "turn1": {"predicted_n": 1, "response_sha256": "abc"},
                "turn2": {"predicted_n": 1, "response_sha256": "def", "resume_ttft_ms": 10,
                          "decode_tps": 12, "itl_ms": {"p50": 1, "p99": 2}, "ufs_read_bytes": 1},
                "background_transition": dict(offload_restored=True, pss_before_bg_mb=2,
                                              pss_after_bg_min_mb=1, pss_released_mb=1,
                                              offload_save_ms=1, offload_reload_ms=1),
            }

        args = MagicMock(s3_prompt_tokens=1000, arm="A", s3_ctx=32768, kv_type="q8_0")
        for field in ("valid", "history", "pid", "missing", "empty", "turn2"):
            ref, bg = run(), run()
            if field == "history":
                bg["turn1"]["response_sha256"] = "changed"
            if field == "pid":
                bg["pid_unchanged"] = False
            if field == "missing":
                bg["background_transition"]["offload_restored"] = False
            if field == "empty":
                bg["turn2"]["predicted_n"] = 0
            if field == "turn2":
                bg["turn2"]["response_sha256"] = "changed"
            with self.subTest(field=field), patch.object(kvb, "_run_two_turn_s3", side_effect=[ref, bg]):
                report = kvb.run_scenario_3(MagicMock(), args)
                self.assertEqual(report["summary"]["lossless_match"], field == "valid")

    def test_qwen4_analytical_footprint(self) -> None:
        q8_16k = kvb.qwen4_analytical_kv_mib(16384, "q8_0")
        self.assertAlmostEqual(q8_16k["full_10l_kv_mib"], 170.0, places=3)
        self.assertAlmostEqual(q8_16k["staging_2slot_mib"], 34.0, places=3)
        self.assertAlmostEqual(q8_16k["path_b_saved_mib"], 136.0, places=3)

        q8_32k = kvb.qwen4_analytical_kv_mib(32768, "q8_0")
        self.assertAlmostEqual(q8_32k["full_10l_kv_mib"], 340.0, places=3)
        self.assertAlmostEqual(q8_32k["staging_2slot_mib"], 68.0, places=3)

        f16_64k = kvb.qwen4_analytical_kv_mib(65536, "f16")
        self.assertAlmostEqual(f16_64k["full_10l_kv_mib"], 1280.0, places=3)
        self.assertAlmostEqual(f16_64k["staging_2slot_mib"], 256.0, places=3)

    def test_prompt_determinism_and_markers(self) -> None:
        p1 = kvb.build_long_prompt(12000, "S1")
        p2 = kvb.build_long_prompt(12000, "S1")
        self.assertEqual(p1, p2)
        self.assertEqual(kvb.sha256_text(p1), kvb.sha256_text(p2))
        self.assertIn("CAL-0001=", p1)
        self.assertIn("Section 66", p1)
        fup = kvb.build_followup_prompt(66)
        self.assertIn("Section 33", fup)
        self.assertIn("Section 66", fup)

    def test_parse_group_a_baseline_logs(self) -> None:
        log = """
        01-01 12:00:00.100 I MoE runtime: chunk_paging non-uniform geometry: virt_W=80 (cache=72 + prefetch=8) phys_avg_W=64 rows=8 K=8 chunk_slots=8 base=16 budget_chunks=200
        01-01 12:00:00.200 I chunk-paging: prealloc 184 growth chunk(s) (1840.0 MiB) in 41.2 ms -> resident=200/200 (mapped=2000.0 MiB)
        01-01 12:00:01.000 I [moe-ssd] decode #1 tok=6 used=40 layers=40 unique/l=14 miss=4 hit=10 pack=40/40 nth=8 pread_wall=22ms pread_sum=40ms bytes=20MiB par=2.0 io=900MiB/s readall=24MiB calls=40 realio=700MiB/s interval_ms=5200.0 span=1
        01-01 12:00:01.200 I [moe-ssd] decode #2 tok=6 used=40 layers=40 unique/l=14 miss=4 hit=10 pack=40/40 nth=8 pread_wall=22ms pread_sum=40ms bytes=20MiB par=2.0 io=900MiB/s readall=24MiB calls=40 realio=700MiB/s interval_ms=150.0 span=1
        01-01 12:00:01.400 I [moe-ssd] decode #3 tok=6 used=40 layers=40 unique/l=14 miss=4 hit=10 pack=40/40 nth=8 pread_wall=22ms pread_sum=40ms bytes=20MiB par=2.0 io=900MiB/s readall=24MiB calls=40 realio=700MiB/s interval_ms=180.0 span=1
        01-01 12:00:01.600 I [moe-ssd] decode #4 tok=6 used=40 layers=40 unique/l=14 miss=4 hit=10 pack=40/40 nth=8 pread_wall=22ms pread_sum=40ms bytes=20MiB par=2.0 io=900MiB/s readall=24MiB calls=40 realio=700MiB/s interval_ms=210.0 span=1
        01-01 12:00:01.700 I chunk-paging: pressure-shrink 50 chunk(s), 500.0 MiB freed in 10.2 ms resident=150/200
        01-01 12:00:02.000 I chunk-paging: pressure-grow 50 chunk(s), 500.0 MiB allocated in 14.8 ms resident=200/200
        """
        parsed = kvb.parse_telemetry_from_logs(log, {"predicted_n": 120, "predicted_ms": 6000.0})
        self.assertEqual(parsed["kv_telemetry"]["tier_order"], ["tier3_moe_shrink", "tier3_moe_grow"])
        self.assertEqual(parsed["moe_slots"]["pre_chunks"], 200)
        self.assertEqual(parsed["moe_slots"]["min_chunks"], 150)
        self.assertEqual(parsed["moe_slots"]["post_chunks"], 200)
        self.assertAlmostEqual(parsed["moe_slots"]["min_slots_eff"], 48.0, places=1)
        self.assertEqual(parsed["itl_ms"]["step_samples"], 3)  # #1 prefill carry-over excluded
        self.assertAlmostEqual(parsed["itl_ms"]["step_p50_ms"], 180.0, places=2)
        self.assertEqual(parsed["kv_telemetry"]["prefetch_io_us"], 0)
        self.assertEqual(len(parsed["lmkd_kill_lines"]), 0)

    def test_parse_group_b_kv_first_logs(self) -> None:
        # Exact PR #71 (eb87ad7ec) log formats: startup registration (must NOT trigger tier2),
        # llama_kv_cache (must NOT double-count HTP0 buffer + size), Tier 1 trim, Tier 2 active
        # Flash KV streaming, pressure-ladder + moe-pressure-worker + nativeMoeStats duplicate
        # cumulative counters (must take max(), never sum()).
        log = """
        01-01 12:00:00.010 I kv-offload: app cache dir registered: /data/user/0/com.mobiinfer.demo/cache
        01-01 12:00:00.020 I llama_kv_cache: HTP0 KV buffer size = 170.00 MiB
        01-01 12:00:00.021 I llama_kv_cache: size = 170.00 MiB (16384 cells, 10 layers, 1/1 seqs)
        01-01 12:00:00.100 I moe-pressure-worker: trimmed paged KV cache, reclaimed 48.00 MiB (50331648 bytes)
        01-01 12:00:00.200 I enable_flash_streaming: activated active Flash KV streaming (10 layers -> 1 backend + 2 host slots, n_live=12000/16384, old=170.00 MiB, staging=17.00+34.00 MiB, net_saved=119.00 MiB, path=/data/user/0/com.mobiinfer.demo/cache/llama_kv_stream.bin)
        01-01 12:00:00.205 I pressure-ladder: avail=1200MB low=1500 high=2200 need=400 tier=2 mode=1 delta=124780544 kv_trim=50331648 kv_offload=124780544 moe_freed=0 moe_slots=168/168 step_ms=14.50 streamer(io_us=14200 stall_us=310 qsa_us=9800 read_bytes=35651584)
        01-01 12:00:00.206 I moe-pressure-worker: mode=async co_resident=1 requested_ms=100 low=1500 high=2200 need=400 cooldown=200 executed=1 tier=2 kv_mode=1 delta=124780544 kv_trim=50331648 kv_offload=124780544 moe_slots=168/168 window=6923927552 pool=6923927552 full=6923927552 generation=2 step_us=14500 streamer(io_us=14200 stall_us=310 qsa_us=9800 read_bytes=35651584)
        01-01 12:00:00.250 I moe-pressure: low=1500 high=2200 need=400 cooldown=200 busy=0 executed=1 tier=3 kv_mode=1 delta=419430400 kv_trim=50331648 kv_offload=124780544 moe_slots=150/168 window=6181986304 pool=6923927552 full=6923927552 generation=3
        01-01 12:00:00.255 I chunk-paging: pressure-shrink 10 chunk(s), 400.0 MiB freed in 3.1 ms resident=190/200
        01-01 12:00:00.300 I MoE window stats: {"ready":true,"dynamic_env":true,"width":168,"window_bytes":6181986304,"full_bytes":6923927552,"pool_bytes":6923927552,"generation":3,"unique":100,"miss":10,"pressure_tier":3,"kv_offload_mode":1,"kv_trimmed_bytes":50331648,"kv_offloaded_bytes":124780544,"last_kv_trimmed_bytes":0,"last_kv_offloaded_bytes":0,"last_moe_freed_bytes":419430400,"last_step_us":3100,"moe_window_slots_cur":150,"moe_window_slots_max":168,"streamer_prefetch_io_us":14200,"streamer_acquire_stall_us":310,"streamer_qsa_gather_us":9800,"streamer_bytes_read":35651584,"streamer_prefetch_reqs":10,"streamer_qsa_gather_calls":2}
        """
        parsed = kvb.parse_telemetry_from_logs(log, {"predicted_n": 64, "predicted_ms": 2560.0})
        self.assertEqual(
            parsed["kv_telemetry"]["tier_order"],
            ["tier1_kv_trim", "tier2_kv_offload", "tier3_moe_shrink"],
        )
        # Cumulative counters must use max(), not sum() across duplicate pressure-ladder/worker/stats lines
        self.assertEqual(parsed["kv_telemetry"]["prefetch_io_us"], 14200)
        self.assertEqual(parsed["kv_telemetry"]["acquire_stall_us"], 310)
        self.assertEqual(parsed["kv_telemetry"]["qsa_gather_us"], 9800)
        self.assertEqual(parsed["kv_telemetry"]["streamer_read_bytes"], 35651584)
        self.assertAlmostEqual(parsed["kv_telemetry"]["kv_trim_freed_mib"], 48.0, places=2)
        # llama_kv_cache size must NOT double-count HTP0 buffer + size
        self.assertAlmostEqual(parsed["kv_telemetry"]["llama_kv_alloc_mib"], 170.0, places=2)
        # Active streaming resident staging = 17.00 + 34.00 = 51.00 MiB
        self.assertAlmostEqual(parsed["kv_telemetry"]["kv_resident_mib_log"], 51.0, places=2)
        # MoE slots parsed from PR #71 moe_slots=CUR/MAX and window_bytes parsed across kv_trim/kv_offload
        self.assertEqual(parsed["moe_slots"]["min_slots_eff"], 150.0)
        self.assertEqual(parsed["moe_slots"]["post_slots_eff"], 150.0)
        self.assertIsNotNone(parsed["moe_slots"]["min_window_mib"])

    def test_parse_pr71_idle_offload_and_restore_and_no_false_startup_tier2(self) -> None:
        # Startup cache-dir registration alone must produce empty tier_order
        startup_only = "01-01 12:00:00.010 I kv-offload: app cache dir registered: /data/user/0/com.mobiinfer.demo/cache\n"
        parsed_startup = kvb.parse_telemetry_from_logs(startup_only)
        self.assertEqual(parsed_startup["kv_telemetry"]["tier_order"], [])

        # PR #71 Path-A idle offload + foreground restore log sequence
        log = """
        01-01 12:00:00.020 I llama_kv_cache: size = 340.00 MiB (32768 cells, 10 layers, 1/1 seqs)
        01-01 12:00:01.000 I kv_flash_offload: Tier 2 idle Flash KV offload succeeded (freed=340.00 MiB, total_offloaded=340.00 MiB, file=285.50 MiB, compact=1, path=/data/user/0/com.mobiinfer.demo/cache/idle.bin)
        01-01 12:00:01.001 I pressure-ladder: avail=900MB low=1500 high=2200 need=400 tier=2 mode=2 delta=356515840 kv_trim=0 kv_offload=356515840 moe_freed=0 moe_slots=156/156 step_ms=118.40 streamer(io_us=0 stall_us=0 qsa_us=0 read_bytes=0)
        01-01 12:00:05.000 I kv_flash_restore: restored idle Flash KV state (file=285.50 MiB, ram=340.00 MiB, elapsed=132.70 ms)
        """
        parsed = kvb.parse_telemetry_from_logs(log)
        self.assertEqual(parsed["kv_telemetry"]["tier_order"], ["tier2_kv_offload"])
        self.assertAlmostEqual(parsed["kv_telemetry"]["offload_save_ms"], 118.4, places=1)
        self.assertAlmostEqual(parsed["kv_telemetry"]["offload_reload_ms"], 132.7, places=1)
        self.assertAlmostEqual(parsed["kv_telemetry"]["kv_resident_mib_log"], 340.0, places=1)

    def test_compare_markdown_renderer(self) -> None:
        base = {
            "arm": "A",
            "arm_label": "A_baseline",
            "device": "android-arm64",
            "serial": "EXAMPLE_SERIAL_0001",
            "model": "qwen4-35b-a3b-q2k",
            "kv_type": "q8_0",
            "git_commit": "c89623930",
            "timestamp_utc": "2026-12-14T09:00:00Z",
            "scenarios": {
                "S1_16K_MODERATE": {
                    "summary": {
                        "total_pss_pre_mb": 9800.0,
                        "total_pss_during_peak_mb": 9200.0,
                        "kv_resident_ram_mb": 191.25,
                        "moe_slots_pre": 64.0,
                        "moe_slots_min": 42.0,
                        "decode_tps_pre": 22.5,
                        "decode_tps_during": 16.4,
                        "p50_itl_ms": 58.1,
                        "p99_itl_ms": 112.4,
                        "prefetch_io_us": 0,
                        "acquire_stall_us": 0,
                        "qsa_gather_us": 0,
                        "ufs_read_bytes": 123456789,
                        "tier_order": ["tier3_moe_shrink"],
                        "lossless_match": True,
                    }
                }
            },
        }
        treat = json.loads(json.dumps(base))
        treat["arm"] = "B"
        treat["arm_label"] = "B_kv_first"
        treat["scenarios"]["S1_16K_MODERATE"]["summary"].update(
            {
                "kv_resident_ram_mb": 34.0,
                "moe_slots_min": 64.0,
                "decode_tps_during": 21.8,
                "prefetch_io_us": 15000,
                "acquire_stall_us": 120,
                "tier_order": ["tier1_kv_trim", "tier2_kv_offload"],
            }
        )
        md = kvb.render_e2e_markdown(base, treat)
        self.assertIn("Group A (Baseline)", md)
        self.assertIn("Group B (Treatment)", md)
        self.assertIn("P50 / P99 ITL (ms)", md)
        self.assertIn("Greedy SHA-256 Lossless", md)

        with tempfile.TemporaryDirectory() as td:
            p_a = Path(td) / "a.json"
            p_b = Path(td) / "b.json"
            p_out = Path(td) / "ab.md"
            p_a.write_text(json.dumps(base), encoding="utf-8")
            p_b.write_text(json.dumps(treat), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(HERE / "kv_first_pressure_bench.py"), "compare", "--baseline", str(p_a), "--treatment", str(p_b), "--out", str(p_out)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Scenario 1", res.stdout)
            self.assertTrue(p_out.is_file())

    def test_tap_prompt_chip_prefers_resource_id_and_falls_back(self) -> None:
        with patch.object(kvb.subprocess, "run", side_effect=AssertionError("unexpected adb probe")):
            dev = kvb.DeviceHarness(serial="EXAMPLE_SERIAL_0001", transport="run-as")
        dev.adb = MagicMock(return_value="")

        with patch.object(dev, "find_ui_center", side_effect=[(320, 1400)]) as mock_find:
            dev.tap_prompt_chip()
            mock_find.assert_called_once_with(
                resource_id=f"{kvb.PKG}:id/btn_suggestion_1", attempts=25, sleep_s=0.5
            )
            dev.adb.assert_called_once_with("shell", "input tap 320 1400")

        dev.adb.reset_mock()
        with patch.object(dev, "find_ui_center", side_effect=[None, (410, 1520)]) as mock_find:
            dev.tap_prompt_chip()
            self.assertEqual(mock_find.call_count, 2)
            self.assertEqual(
                mock_find.call_args_list[1].kwargs["text_any"],
                ("消费短信", "斐波那契", "Fibonacci"),
            )
            dev.adb.assert_called_once_with("shell", "input tap 410 1520")

    def test_bench_runtime_cfg_pins_deterministic_greedy(self) -> None:
        single = kvb.build_bench_runtime_cfg(
            prompt_file="prompt_s1.txt", max_tokens=128, label="B_s1", kv_type="q8_0"
        )
        self.assertEqual(single["temperature"], 0.0)
        self.assertEqual(single["seed"], 42)
        self.assertEqual(single["benchmark_prompt_file"], "prompt_s1.txt")
        self.assertNotIn("benchmark_prompt_files", single)

        multi = kvb.build_bench_runtime_cfg(
            prompt_files=["t1.txt", "t2.txt"], max_tokens=64, label="B_s3", kv_type="q8_0"
        )
        self.assertEqual(multi["temperature"], 0.0)
        self.assertEqual(multi["seed"], 42)
        self.assertEqual(multi["benchmark_prompt_files"], ["t1.txt", "t2.txt"])

    def test_parse_kv_snapshot_save_and_restore_timings(self) -> None:
        log_v057 = """
        12-17 17:05:00.100 I [kv-snapshot] SAVED prefix 256 tokens (5.12 MiB in 12.4 ms, key=aaaa1111bbbb)
        12-17 17:05:20.200 I [kv-snapshot] SAVED 7676 tokens (153.08 MiB in 104.7 ms, key=664537d3d9ef)
        12-17 17:05:35.300 I [kv-snapshot] HIT restored 7676 tokens in 218.5 ms (key=664537d3d9ef)
        """
        parsed = kvb.parse_telemetry_from_logs(log_v057)
        self.assertAlmostEqual(parsed["kv_telemetry"]["offload_save_ms"], 104.7, places=2)
        self.assertAlmostEqual(parsed["kv_telemetry"]["offload_reload_ms"], 218.5, places=2)

        log_restored_alt = """
        12-17 17:06:00.100 I [kv-snapshot] SAVED 8192 tokens (160.00 MiB in 95.3 ms, key=deadbeef1234)
        12-17 17:06:10.200 I MoE runtime: kvsnap HIT (on-submit) key=deadbeef1234 tokens=8192 bytes=167772160 load_ms=141.6
        """
        parsed2 = kvb.parse_telemetry_from_logs(log_restored_alt)
        self.assertAlmostEqual(parsed2["kv_telemetry"]["offload_save_ms"], 95.3, places=2)
        self.assertAlmostEqual(parsed2["kv_telemetry"]["offload_reload_ms"], 141.6, places=2)


if __name__ == "__main__":
    unittest.main()
