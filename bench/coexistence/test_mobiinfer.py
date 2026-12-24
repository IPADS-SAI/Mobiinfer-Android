"""Offline regression checks. No ADB, model or Android apps required."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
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

    def _run_launcher(self, env_overrides=None):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runtime = root / "runtime"
            model = root / "model"
            (runtime / "bin").mkdir(parents=True)
            (runtime / "lib").mkdir(parents=True)
            (model / "experts-htp-tiled").mkdir(parents=True)
            fake_cli = runtime / "bin" / "llama-cli"
            fake_cli.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "keys = [\n"
                "    'LLAMA_MOE_DECODE_WINDOW', 'LLAMA_MOE_O_DIRECT',\n"
                "    'LLAMA_MOE_DYNAMIC_WINDOW', 'LLAMA_MOE_OWNERSHIP_GROUP',\n"
                "    'LLAMA_MOE_HTP_PACKED_DIR', 'GGML_HEXAGON_ARCH',\n"
                "]\n"
                "print(json.dumps({'argv': sys.argv[1:], 'env': {k: os.environ.get(k) for k in keys}}))\n"
            )
            fake_cli.chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("MOBI_", "MOBIINFER_", "LLAMA_MOE_", "GGML_HEXAGON_"))}
            if env_overrides:
                env.update(env_overrides)
            return subprocess.run(
                ["sh", str(bench.HERE / "mobiinfer_cli.sh"), str(runtime), str(model), "128"],
                env=env, capture_output=True, text=True, check=False,
            )

    def test_launcher_default_minicpm47_profile(self):
        proc = self._run_launcher()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        argv, env = out["argv"], out["env"]
        self.assertEqual(env["LLAMA_MOE_DECODE_WINDOW"], "80")
        self.assertIsNone(env["LLAMA_MOE_O_DIRECT"])
        self.assertIsNone(env["LLAMA_MOE_DYNAMIC_WINDOW"])
        self.assertIn("-ub", argv)
        self.assertEqual(argv[argv.index("-ub") + 1], "128")
        self.assertTrue(argv[argv.index("-m") + 1].endswith("/minicpm47-les-hexagon.gguf"))
        self.assertEqual(argv[argv.index("--spec-type") + 1], "draft-dspark")
        self.assertTrue(argv[argv.index("--model-draft") + 1].endswith("/dspark-MiniCPM-V-4_7-q8_0.gguf"))
        self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "4")

    def test_launcher_qwen4_profile_and_overrides(self):
        proc = self._run_launcher({"MOBI_MODEL_PROFILE": "qwen4"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        argv, env = out["argv"], out["env"]
        self.assertEqual(env["LLAMA_MOE_DECODE_WINDOW"], "56")
        self.assertEqual(env["LLAMA_MOE_O_DIRECT"], "1")
        self.assertEqual(env["LLAMA_MOE_DYNAMIC_WINDOW"], "1")
        self.assertEqual(env["LLAMA_MOE_OWNERSHIP_GROUP"], "1")
        self.assertEqual(argv[argv.index("-ub") + 1], "512")
        self.assertTrue(argv[argv.index("-m") + 1].endswith("/qwen4-les-hexagon.gguf"))
        self.assertEqual(argv[argv.index("--spec-type") + 1], "draft-dflash")
        self.assertTrue(argv[argv.index("--model-draft") + 1].endswith("/SL80K_FT_q40align.gguf"))
        self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "5")

        proc_override = self._run_launcher({
            "MOBI_MODEL_PROFILE": "qwen4",
            "LLAMA_MOE_DECODE_WINDOW": "96",
            "MOBIINFER_NO_DRAFT": "1",
        })
        self.assertEqual(proc_override.returncode, 0, proc_override.stderr)
        out2 = json.loads(proc_override.stdout)
        self.assertEqual(out2["env"]["LLAMA_MOE_DECODE_WINDOW"], "96")
        self.assertNotIn("--spec-type", out2["argv"])
        self.assertNotIn("--model-draft", out2["argv"])

    def test_launcher_rejects_unknown_profile(self):
        proc = self._run_launcher({"MOBI_MODEL_PROFILE": "unknown_model"})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("unsupported MOBI_MODEL_PROFILE", proc.stderr)


if __name__ == "__main__":
    unittest.main()
