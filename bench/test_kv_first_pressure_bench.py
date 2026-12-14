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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import kv_first_pressure_bench as kvb  # noqa: E402


class TestKvFirstPressureBench(unittest.TestCase):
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
        log = """
        01-01 12:00:00.100 I llama_memory_trim freed=48 MiB
        01-01 12:00:00.200 I kv-first tier2 qwen4_kv_offload prefetch_io_us=14200 acquire_stall_us=310 qsa_gather_us=9800 kv_resident_bytes=71303168 path_a_save_ms=118.4 path_a_reload_ms=132.7
        01-01 12:00:00.300 I chunk-paging: pressure-shrink 10 chunk(s), 100.0 MiB freed in 3.1 ms resident=190/200
        """
        parsed = kvb.parse_telemetry_from_logs(log, {"predicted_n": 64, "predicted_ms": 2560.0})
        self.assertEqual(
            parsed["kv_telemetry"]["tier_order"],
            ["tier1_kv_trim", "tier2_kv_offload", "tier3_moe_shrink"],
        )
        self.assertEqual(parsed["kv_telemetry"]["prefetch_io_us"], 14200)
        self.assertEqual(parsed["kv_telemetry"]["acquire_stall_us"], 310)
        self.assertEqual(parsed["kv_telemetry"]["qsa_gather_us"], 9800)
        self.assertAlmostEqual(parsed["kv_telemetry"]["kv_resident_mib_log"], 68.0, places=1)
        self.assertAlmostEqual(parsed["kv_telemetry"]["offload_save_ms"], 118.4, places=1)
        self.assertAlmostEqual(parsed["kv_telemetry"]["offload_reload_ms"], 132.7, places=1)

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


if __name__ == "__main__":
    unittest.main()
