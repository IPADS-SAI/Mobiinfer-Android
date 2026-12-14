"""Offline regression checks. No ADB, model or Android apps required."""
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_mobiinfer as bench


class FiveTraces(unittest.TestCase):
    def test_manifest_and_order(self):
        profiles = bench.profiles()
        self.assertEqual(len(profiles), 5)
        self.assertEqual(sum(len(p["phases"]) for p in profiles.values()), 12)
        self.assertEqual(sum(p["ticks"] for p in profiles.values()), 1000)
        rows = list(bench.schedule())
        self.assertEqual(len(rows), 53)
        self.assertEqual(rows[:5], list(bench.schedule(smoke=True)))
        for name in ("llm_only", *profiles):
            self.assertEqual("".join(a for n, a, b, _ in rows if n == name and b), "ABBAABBA")

    def test_no_partial_trace(self):
        with tempfile.TemporaryDirectory() as td:
            name = bench.TRACES[0] + ".csv"
            path = bench.HERE / "templates" / name
            (Path(td) / name).write_text("\n".join(path.read_text().splitlines()[:151]))
            with self.assertRaisesRegex(ValueError, "200 consecutive"):
                bench.profiles(Path(td))

    def test_device_inputs_match_checkout(self):
        args = SimpleNamespace(adb="adb", serial="test", device_dir=Path("/work dir"),
                               a="/base", b="/candidate", model_dir="/model", ufs_file="/reads")
        profiles = bench.profiles()

        def hashes(command, **kwargs):
            names = shlex.split(command[-1])
            result = []
            for name in names[names.index("sha256sum") + 1:]:
                path = Path(name)
                if path.suffix == ".csv":
                    sha = bench.digest(bench.HERE / "templates" / path.name)
                elif path.suffix == ".sh":
                    sha = bench.digest(bench.HERE / path.name)
                else:
                    sha = "1" * 64
                result.append(f"{sha}  {name}")
            return "\n".join(result)

        with patch.object(bench.subprocess, "check_output", side_effect=hashes):
            inputs = bench.preflight(args, profiles)["inputs"]
            self.assertIn("/candidate/lib/libggml-htp-v81.so", inputs)
            args_v79 = SimpleNamespace(**(vars(args) | dict(htp_arch="79", adb_port=5098)))
            inputs_v79 = bench.preflight(args_v79, profiles)["inputs"]
            self.assertIn("/candidate/lib/libggml-htp-v79.so", inputs_v79)
            self.assertEqual(bench.remote(args_v79, ["true"], 5)[:5],
                             ["adb", "-P", "5098", "-s", "test"])
            args_split = SimpleNamespace(**(vars(args) | dict(adb="adb -P 5099")))
            self.assertEqual(bench.remote(args_split, ["true"], 5)[:5],
                             ["adb", "-P", "5099", "-s", "test"])
            profiles[bench.TRACES[0]]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "differ"):
                bench.preflight(args, profiles)

    def test_replay_checks(self):
        name = bench.TRACES[0]
        profile = bench.profiles()[name]
        summary = dict(summary=True, trace=name + ".csv", duration_s=20.01,
                       ticks=200, iters_per_ms=50000, peak_mem_mib=1360,
                       phases={p: dict(frames=1, jank=0) for p in profile["phases"]},
                       frames_total=3, jank_frames=0, severe_jank_frames=0, jank_rate_pct=0,
                       frame_p99_ms=2.0, ufs_mode="direct", ufs_errors=0, pin_failures=0,
                       ddr_target_gbps=5, ddr_actual_gbps=5, ufs_target_mbps=20,
                       ufs_actual_mbps=20, carry_quota=True, ufs_fulfillment_pct=100,
                       ddr_fulfillment_pct=100)

        def check(**changes):
            lines = [dict(ts_ms=1000 * s) for s in range(1, 21)] + [summary | changes]
            return bench.check_trace("\n".join(map(json.dumps, lines)), name, profile, 50000, 1)

        self.assertEqual(check(), summary)
        for bad in (dict(ufs_mode="disabled", ufs_target_mbps=0, ufs_actual_mbps=0),
                    dict(ufs_mode="buffered"), dict(ufs_errors=1), dict(pin_failures=1),
                    dict(iters_per_ms=60000), dict(ddr_actual_gbps=0), dict(phases={}),
                    dict(duration_s=15), dict(carry_quota=False), dict(ufs_fulfillment_pct=1449)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(**bad)

    def test_overlap_and_body(self):
        prefix = b"Loading model... \x08 \x08\n> prompt\n\n|\x08 \x08"
        data = prefix + b"xyz" + bench.FOOTER + b"5 t/s | Generation: 4 t/s ]\n\nExiting..."
        log = "| prompt eval time = 100 ms / 2 tokens\n| eval time = 24000 ms / 96 tokens"
        i = len(prefix)
        chunks = [(0, i + 1, 1), (i + 1, i + 2, 10), (i + 2, i + 3, 23), (i + 3, len(data), 24)]
        parsed = bench.parse_cli(data, log, chunks, (2, 22), 96)
        self.assertEqual(parsed["body_sha256"], hashlib.sha256(b"xyz").hexdigest())
        self.assertEqual(parsed["decode_tps"], 4)
        with self.assertRaises(ValueError):
            bench.parse_cli(data, log, chunks, (2, 23.5), 96)  # Only footer after replay.
        with self.assertRaises(ValueError):
            bench.parse_cli(data, log, chunks, None, 768)

    def test_subprocess_with_streaming_output(self):
        code = r"""
import time, sys
print('\n> prompt\n\n|\x08 \x08first', end='', flush=True)
time.sleep(.2)
print(' middle', end='', flush=True)
time.sleep(1.1)
print(' last\n\n[ Prompt: 1 t/s | Generation: 1 t/s ]\nExiting...')
print('| prompt eval time = 100 ms / 2 tokens\n| eval time = 1350 ms / 768 tokens', file=sys.stderr)
"""
        with tempfile.TemporaryDirectory() as td, patch.object(bench, "SECONDS", 1):
            row = bench.run_cli([sys.executable, "-c", code],
                                [sys.executable, "-c", "import time; time.sleep(1)"], Path(td))
            self.assertEqual(row["stream_events"], 1)
            self.assertEqual(row["body_sha256"], hashlib.sha256(b"first middle last").hexdigest())

    def test_comparison_keeps_profiles_and_percentage_points(self):
        samples = [dict(profile=n, arm=a, block=b, prompt_tps=1, decode_tps=2,
                        jank_rate_pct=2 if a == "B" else 0, frame_p99_ms=8,
                        severe_jank_frames=0, ddr_actual_gbps=1, ufs_actual_mbps=1, late_ticks=0)
                   for n, a, b, _ in bench.schedule()]
        with tempfile.TemporaryDirectory() as td:
            bench.compare(Path(td), samples)
            with (Path(td) / "comparison.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["metric"] == "jank_rate_pct"]
            self.assertEqual(len(rows), 15)
            for row in rows:
                self.assertEqual(float(row["B-A"]), 2)
                self.assertEqual(row["change_pct"], "")
                self.assertEqual(row["n_B"], "4" if row["block"] == "all" else "2")


if __name__ == "__main__":
    unittest.main()
