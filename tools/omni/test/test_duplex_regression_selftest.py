"""Offline self-tests for the MiniCPM-o 5.5 regression harness."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("run_duplex_regression.py")
SPEC = importlib.util.spec_from_file_location("run_duplex_regression", SCRIPT)
harness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(harness)

ADAPTER_SCRIPT = Path(__file__).with_name("duplex_device_adapter.py")
ADAPTER_SPEC = importlib.util.spec_from_file_location("duplex_device_adapter", ADAPTER_SCRIPT)
adapter = importlib.util.module_from_spec(ADAPTER_SPEC)
with patch.dict(sys.modules, {"run_duplex_regression": harness}):
    ADAPTER_SPEC.loader.exec_module(adapter)


class DeviceAdapterTest(unittest.TestCase):
    common = ["--adb-bin", "unused-adb", "--package-name", "com.example.app"]

    def test_all_harness_scenarios_dry_run(self):
        opts = harness.parse_args([
            "--tier", "device", "--device-cmd", "duplex_device_adapter.py --dry-run",
            *self.common, "--adb-port", "12345", "--serial", "example-device",
            "--model-dir", "/data/local/tmp/example models",
        ])
        covered = set()
        for commands in harness.device_actions(opts).values():
            for command in commands:
                if command[0] != "duplex_device_adapter.py":
                    continue
                out = io.StringIO()
                with redirect_stdout(out), patch.object(adapter.subprocess, "run") as run:
                    self.assertEqual(adapter.main(command[1:]), 0)
                run.assert_not_called()
                scenario = json.loads(out.getvalue())["scenario_argv"][0]
                self.assertEqual(scenario, command[2])
                covered.add(scenario)
                for private_arg in ("example-device", "12345", "example models", "com.example.app"):
                    self.assertNotIn(private_arg, out.getvalue())
        self.assertEqual(covered, set(adapter.SCENARIOS))

    def test_command_quotes_remote_arguments(self):
        args = adapter.parse_args([
            "dspark", "--verify-width", "5", "--temp", "0", *self.common,
            "--adb-port", "12345", "--serial", "example-device",
            "--model-dir", "/data/local/tmp/model's $(fixture)",
        ])
        command = adapter.build_command(args, "/data/local/tmp/probe tool")
        self.assertEqual(command[:-1], [
            "unused-adb", "-P", "12345", "-s", "example-device", "shell", "-T",
        ])
        self.assertEqual(shlex.split(command[-1]), [
            "/data/local/tmp/probe tool", "dspark", "--verify-width", "5", "--temp", "0",
            "--package-name", "com.example.app", "--model-dir", "/data/local/tmp/model's $(fixture)",
        ])

    def test_reject_invalid_scenario_options(self):
        for args in (
            ["dspark", "--verify-width", "5"],
            ["dspark", "--verify-width", "1", "--temp", "1"],
            ["t2w", "--ctx-size", "4096"],
            ["vision", "--watch-seconds", "0"],
            ["soak-status", "--adb-port", "65536"],
        ):
            with self.subTest(args=args), patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit) as failure:
                    adapter.parse_args([*args, *self.common])
                self.assertEqual(failure.exception.code, 2)

    def test_probe_prints_only_the_evidence(self):
        completed = subprocess.CompletedProcess([], 0, '{"call_active":true}', "diagnostics")
        out = io.StringIO()
        with redirect_stdout(out), patch.object(adapter.subprocess, "run", return_value=completed) as run:
            self.assertEqual(adapter.main([
                "soak-status", *self.common, "--device-probe", "/data/local/tmp/example-probe",
            ]), 0)
        run.assert_called_once()
        self.assertEqual(json.loads(out.getvalue()), {"call_active": True})

    def test_rejects_malformed_or_non_object_evidence(self):
        for stdout in ("[]", "null", '{}\n{}', 'diagnostics\n{}', '{"n":NaN}', '{"n":1e999}'):
            with self.subTest(stdout=stdout), self.assertRaisesRegex(ValueError, "one valid JSON object"):
                adapter.parse_evidence(stdout)
        self.assertEqual(adapter.parse_evidence("{}\n"), {})


EMPTY_EXIT_INFO = "ACTIVITY MANAGER PROCESS EXIT INFO (dumpsys activity exit-info)\n"


def exit_info(*records):
    return EMPTY_EXIT_INFO + "".join(
        f"  ApplicationExitInfo #{index}:\n"
        f"      timestamp={stamp} pid=123 process=com.example.app reason={reason} subreason=0\n"
        for index, (stamp, reason) in enumerate(records)
    )


class EvaluatorTest(unittest.TestCase):
    def assertPass(self, outcome):
        self.assertEqual(outcome["status"], "pass", outcome)

    def assertFail(self, outcome, message):
        self.assertEqual(outcome["status"], "fail", outcome)
        self.assertTrue(any(message in error for error in outcome["errors"]), outcome)

    def test_memavailable_parser(self):
        self.assertEqual(harness.parse_memavailable(
            "MemTotal: 8192000 kB\nMemFree:  999 kB\nMemAvailable:  1536512 kB\n"
        ), 1500.5)
        for text in ("MemFree: 1024 kB", "MemAvailable: 512 MB", "MemAvailable: -1 kB"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                harness.parse_memavailable(text)

    def test_soak_accepts_boundary_and_memory_surplus(self):
        good = dict(baseline_mib=2048, in_call_min_mib=1500, post_hangup_mib=1798,
                    teardown_s=2.999, baseline_dmabuf_bytes=4096, post_dmabuf_bytes=4096)
        outcome = harness.evaluate_dmabuf_soak([good, good, dict(good, post_hangup_mib=2300)])
        self.assertPass(outcome)
        self.assertEqual(outcome["metrics"]["cycles"][0]["recovery_shortfall_mib"], 250)

    def test_soak_rejects_each_failed_gate_and_missing_data(self):
        good = dict(baseline_mib=2048, in_call_min_mib=1700, post_hangup_mib=2000,
                    teardown_s=2, baseline_dmabuf_bytes=4096, post_dmabuf_bytes=4096)
        for field, value, error in (
            ("in_call_min_mib", 1499.9, "below 1500"),
            ("teardown_s", 3, "3 seconds or more"),
            ("post_hangup_mib", 1797.99, "shortfall"),
            ("post_dmabuf_bytes", 4097, "DMA-BUF bytes grew"),
            ("post_dmabuf_bytes", None, "DMA-BUF measurement"),
            ("baseline_mib", float("nan"), "memory or timing measurement"),
        ):
            with self.subTest(field=field, value=value):
                self.assertFail(harness.evaluate_dmabuf_soak(
                    [good, dict(good, **{field: value}), good]
                ), error)
        self.assertFail(harness.evaluate_dmabuf_soak([good]), "number of soak cycles")

    def test_soak_detects_cumulative_memory_loss(self):
        cycles = [
            dict(baseline_mib=2400 - 200 * index, in_call_min_mib=1600,
                 post_hangup_mib=2200 - 200 * index, teardown_s=1,
                 baseline_dmabuf_bytes=0, post_dmabuf_bytes=0)
            for index in range(3)
        ]
        self.assertFail(harness.evaluate_dmabuf_soak(cycles), "from the initial baseline")
        cycles[0].update(baseline_dmabuf_bytes=0, post_dmabuf_bytes=0)
        cycles[1].update(baseline_dmabuf_bytes=4096, post_dmabuf_bytes=4096)
        self.assertFail(harness.evaluate_dmabuf_soak(cycles), "DMA-BUF bytes exceeded")

    def t2w(self, logs, **overrides):
        config = dict(sample_rate_hz=24000, nt3=True, causal_hift_dtype="F16", nonfinite_samples=0)
        config.update(overrides)
        return harness.evaluate_t2w_rtf_logs(logs, **config)

    def test_t2w_native_and_profile_logs(self):
        logs = (
            "unrelated RTF=3.0\nT2W线程: wav_3.wav | 0.75s audio | 440.0ms inference | RTF=0.59\n"
            "[profile] audio=1.0s compute=0.723s RTF=7.23e-1 (<1 is faster than realtime)\n"
            "[prof] ai_speaking=false APM=8.1ms\n[prof] ai_speaking=true APM=0.0ms\n"
            "[prof] ai_speaking=1 APM: 0 ms\n"
        )
        self.assertEqual(harness.parse_t2w_logs(logs), ([0.59, 0.723], [0.0, 0.0], 0, 0))
        outcome = self.t2w(logs)
        self.assertPass(outcome)
        self.assertAlmostEqual(outcome["metrics"]["max_rtf"], 0.723)

    def test_t2w_threshold_format_nonfinite_and_apm_failures(self):
        good = "T2W RTF=.79\nai_speaking=true APM=0ms"
        cases = (
            ("T2W RTF=0.80\nai_speaking=true APM=0ms", "below 0.80"),
            (good + "\nT2W RTF=0.9", "below 0.80"),
            (good + "\nT2W RTF=NaN", "NaN/Inf"),
            (good + "\nT2W produced +Infinity", "NaN/Inf"),
            (good + "\nT2W RTF=bad", "invalid RTF"),
            (good + "\nT2W RTF=-0.1", "invalid RTF"),
            (good + "\nai_speaking=true APM=0.1ms", "0 ms"),
            (good + "\nai_speaking=true APM=-Infms", "invalid RTF or APM"),
            ("T2W RTF=.7\nai_speaking=false APM=0ms", "0 ms"),
            ("T2W RTF=.7\nai_speaking=10 APM=0ms", "0 ms"),
            ("RTF=.7\nai_speaking=true APM=0ms", "below 0.80"),
        )
        for logs, error in cases:
            with self.subTest(logs=logs):
                self.assertFail(self.t2w(logs), error)
        for config, error in (
            ({"nonfinite_samples": 1}, "NaN/Inf"),
            ({"nonfinite_samples": False}, "NaN/Inf"),
            ({"sample_rate_hz": 16000}, "24 kHz"),
            ({"nt3": False}, "nt3"),
            ({"causal_hift_dtype": "F32"}, "F16"),
        ):
            with self.subTest(config=config):
                self.assertFail(self.t2w(good, **config), error)

    def vision(self, samples=None, **options):
        config = dict(watch_seconds=60, cdsp_ssr=0)
        config.update(options)
        if samples is None:
            samples = [dict(time_s=i, seq=i, in_flight=i % 2) for i in range(61)]
        return harness.evaluate_vision_pacing_samples(samples, **config)

    def test_vision_continuous_pacing_with_repeated_samples(self):
        self.assertPass(self.vision())
        rows = [dict(time_s=i / 2, seq=i // 2, in_flight=1) for i in range(121)]
        report = self.vision(rows)
        self.assertPass(report)
        self.assertEqual(report["metrics"], dict(duration_s=60, peak_in_flight=1, badge_updates=60))

    def test_vision_backpressure_stall_ssr_and_missing_telemetry(self):
        self.assertFail(self.vision(cdsp_ssr=1), "CDSP SSR")
        self.assertFail(self.vision(cdsp_ssr=None), "CDSP SSR")
        self.assertFail(self.vision([]), "telemetry")
        self.assertFail(self.vision([dict(time_s=i, seq=i // 2, in_flight=1)
                                     for i in range(61)]), "below 0.8 Hz")
        for changes, error in (
            ({15: {"in_flight": 2}}, "exceeded 1"),
            ({15: {"seq": 16}}, "sequence discontinuity"),
            ({15: {"seq": 13}}, "sequence discontinuity"),
            ({15: {"time_s": 14.1}}, "cadence"),
            ({15: {"time_s": 14}}, "time regression"),
            ({60: {"time_s": 59.9}}, "shorter"),
            ({15: {"seq": False}}, "invalid vision telemetry"),
            ({57: {"seq": 56}, 58: {"seq": 56}, 59: {"seq": 56}, 60: {"seq": 56}}, "stalled"),
        ):
            rows = [dict(time_s=i, seq=i, in_flight=0) for i in range(61)]
            for index, update in changes.items():
                rows[index].update(update)
            with self.subTest(changes=changes):
                self.assertFail(self.vision(rows), error)

    def test_exit_info_filters_historical_lmk_and_ignores_subreason(self):
        old = ("old", "3 (LOW_MEMORY)")
        new_crash = ("now", "4 (CRASH)")
        report = harness.evaluate_exit_info_lmk(exit_info(old), exit_info(new_crash, old))
        self.assertPass(report)
        self.assertEqual(report["metrics"]["new_low_memory_exits"], 0)
        self.assertPass(harness.evaluate_exit_info_lmk(EMPTY_EXIT_INFO, EMPTY_EXIT_INFO))
        text = exit_info(new_crash).replace("subreason=0", "subreason=3 description=REASON_LOW_MEMORY")
        self.assertPass(harness.evaluate_exit_info_lmk(EMPTY_EXIT_INFO, text))
        self.assertPass(harness.evaluate_exit_info_lmk(exit_info(old), exit_info(old) + " trace=changed\n"))

    def test_exit_info_new_lmk_and_invalid_history(self):
        for reason in ("3 (LOW MEMORY)", "3", "LOW_MEMORY", "REASON_LOW_MEMORY"):
            with self.subTest(reason=reason):
                report = harness.evaluate_exit_info_lmk(EMPTY_EXIT_INFO, exit_info(("now", reason)))
                self.assertFail(report, "REASON_LOW_MEMORY")
                self.assertEqual(report["metrics"]["new_low_memory_exits"], 1)
        for bad, error in (
            ("", "exit history"),
            ("Permission Denial", "exit history"),
            (EMPTY_EXIT_INFO + "ApplicationExitInfo #0: pid=123", "missing a reason"),
        ):
            with self.subTest(bad=bad):
                self.assertFail(harness.evaluate_exit_info_lmk(EMPTY_EXIT_INFO, bad), error)

    def test_forced_speak_step0_and_event_consumption(self):
        good = dict(step0=[harness.LISTEN, harness.SPEAK],
                    event_slot_consumed=True, forced_branch=harness.SPEAK)
        self.assertPass(harness.evaluate_forced_speak(good))
        for override in (dict(step0=[harness.SPEAK, harness.SPEAK]),
                         dict(event_slot_consumed=False), dict(forced_branch=harness.LISTEN)):
            with self.subTest(override=override):
                self.assertFail(harness.evaluate_forced_speak(dict(good, **override)), "")

    def test_dspark_parity_configuration_and_speed_gate(self):
        baseline = dict(width=1, temperature=0, token_ids=[2, 10], tokens_per_second=20,
                        tts_hidden_aligned=True)
        draft = dict(baseline, width=5, tokens_per_second=24)
        report = harness.evaluate_dspark(draft, baseline, min_ratio=1.2)
        self.assertPass(report)
        self.assertAlmostEqual(report["metrics"]["throughput_ratio"], 1.2)
        for change, error in (
            (dict(width=1), "incorrect"),
            (dict(temperature=0.1), "temperature"),
            (dict(token_ids=[10, 2]), "parity"),
            (dict(token_ids=[2.0, 10]), "parity"),
            (dict(tokens_per_second=19), "throughput ratio"),
            (dict(tokens_per_second=float("inf")), "invalid DSpark tok/s"),
            (dict(tts_hidden_aligned=False), "tts_hidden_aligned"),
        ):
            with self.subTest(change=change):
                self.assertFail(harness.evaluate_dspark(dict(draft, **change), baseline), error)

    def test_barge_in_latency_pre_roll_and_session(self):
        good = dict(latency_ms=139.99, pre_roll_ms=200, interrupted_during_speech=True, same_session=True)
        self.assertPass(harness.evaluate_barge_in(good))
        for change, error in (
            (dict(latency_ms=140), "below 140"),
            (dict(latency_ms=0), "positive"),
            (dict(pre_roll_ms=180), "200 ms"),
            (dict(interrupted_during_speech=False), "interrupted_during_speech"),
            (dict(same_session=False), "same_session"),
        ):
            with self.subTest(change=change):
                self.assertFail(harness.evaluate_barge_in(dict(good, **change)), error)

    def test_quick_tasks_require_each_observation_for_each_task(self):
        observations = dict(live_subtitle=True, vector_icon=True, chat_card=True,
                            completed_during_speech=True, speech_uninterrupted=True, effect_verified=True)
        good = [dict(id=task, **observations) for task in harness.QUICK_TASKS]
        self.assertPass(harness.evaluate_quick_tasks({"tasks": good}))
        for missing in observations:
            with self.subTest(missing=missing):
                incomplete = dict(good[0])
                del incomplete[missing]
                self.assertFail(harness.evaluate_quick_tasks({"tasks": [incomplete, *good[1:]]}), missing)
        self.assertFail(harness.evaluate_quick_tasks({"tasks": good[:2]}), "exactly one")
        self.assertFail(harness.evaluate_quick_tasks({"tasks": [good[0], good[0], good[2]]}), "exactly one")
        self.assertFail(harness.evaluate_quick_tasks({"tasks": [None]}), "invalid")

    def test_rollover_requires_real_restore_recovery_fallback_and_no_lmk(self):
        good = dict(borrow_fallback=True, ctx_size=4096, recovered=True,
                    logs="omni: hybrid/M-RoPE snapshot rollover done: n_past 3810 -> 120 (restored=1)")
        self.assertPass(harness.evaluate_rollover(good, EMPTY_EXIT_INFO, EMPTY_EXIT_INFO))
        for change, error in (
            (dict(ctx_size=8192), "4096-context"),
            (dict(logs=good["logs"].replace("restored=1", "restored=0")), "restore"),
            (dict(borrow_fallback=False), "borrow_fallback"),
            (dict(recovered=False), "recovered"),
        ):
            with self.subTest(change=change):
                self.assertFail(harness.evaluate_rollover(dict(good, **change), EMPTY_EXIT_INFO,
                                                          EMPTY_EXIT_INFO), error)
        self.assertFail(harness.evaluate_rollover(
            good, EMPTY_EXIT_INFO, exit_info(("now", "3 (LOW_MEMORY)"))
        ), "REASON_LOW_MEMORY")


class ExecutionTest(unittest.TestCase):
    def test_default_host_plan_covers_existing_targets(self):
        opts = harness.parse_args([])
        self.assertEqual(opts.tier, "host")
        self.assertEqual(opts.adb_bin, "adb")
        self.assertEqual(opts.serial, "")
        self.assertIsNone(opts.adb_port)
        plan = harness.build_plan(opts)
        self.assertEqual([entry["dimension"] for entry in plan], [1, 2, 4, 5])
        self.assertEqual(plan[0]["commands"][1][-1], "^test-omni-fc-protocol$")
        self.assertIn("--no-tests=error", plan[0]["commands"][0])
        self.assertEqual(plan[1]["commands"][1][-1], "^test-dspark-shortlist$")
        self.assertEqual(plan[2]["commands"][0][-1], "*OmniDuplexToolBridgeTest")

    def test_cli_overrides_routing_and_public_plan(self):
        opts = harness.parse_args([
            "--tier", "device", "--device-smoke", "--adb-bin", "bridge",
            "--adb-port", "12345", "--serial", "fixture-unit", "--build-dir", "build fixture",
            "--model-dir", "/models/test bundle", "--device-cmd", "probe 'test arg'",
            "--host-cmd", "native-runner 'test build'", "--jvm-cmd", "jvm-runner",
            "--package-name", "com.example.app", "--soak-cycles", "2", "--watch-seconds", "10",
        ])
        plan = harness.build_plan(opts)
        self.assertEqual([entry["dimension"] for entry in plan], list(range(1, 9)))
        self.assertTrue(plan[1]["enabled"])
        self.assertEqual(plan[6]["cycles"], 2)
        live = harness.device_actions(opts)
        self.assertEqual(live[8][0], ["bridge", "-P", "12345", "-s", "fixture-unit",
                                     "shell", "dumpsys", "activity", "exit-info", "com.example.app"])
        self.assertEqual(live[2][0], [
            "probe", "test arg", "dspark", "--verify-width", "5", "--temp", "0",
            "--adb-bin", "bridge", "--package-name", "com.example.app", "--serial", "fixture-unit",
            "--adb-port", "12345", "--model-dir", "/models/test bundle",
        ])
        self.assertEqual(live[5][0][3:5], ["--watch-seconds", "10"])
        self.assertEqual(harness.native_command(opts, "test-omni-o55"), [
            "native-runner", "test build", "test-omni-o55",
        ])
        self.assertEqual(harness.jvm_command(opts), ["jvm-runner"])
        report = json.dumps(plan)
        for value in ("fixture-unit", "12345", "/models/test bundle", "test arg", "com.example.app"):
            self.assertNotIn(value, report)

    def test_cli_rejects_invalid_configuration(self):
        for flags in (["--watch-seconds", "0"], ["--soak-cycles", "-1"], ["--adb-port", "65536"],
                      ["--jvm-cmd", "'"], ["--dspark-min-ratio", "nan"], ["--package-name", "bad;pkg"]):
            with self.subTest(flags=flags), redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    harness.parse_args(flags)
                self.assertEqual(caught.exception.code, 2)

    def test_host_deduplicates_o55_and_jvm_and_reports_failed_commands(self):
        opts = harness.parse_args(["--host-cmd", "host-test", "--jvm-cmd", "jvm-test"])
        with patch.object(harness.Runner, "run", side_effect=[
            harness.ProbeError("command exited with status 1"), "", "", "",
        ]) as run:
            reports = harness.execute(opts, harness.build_plan(opts))
        self.assertEqual([entry["status"] for entry in reports], ["fail", "fail", "pass", "pass"])
        self.assertEqual([call.args[0] for call in run.call_args_list], [
            ["host-test", "test-omni-o55"], ["host-test", "test-omni-fc-protocol"],
            ["host-test", "test-dspark-shortlist"], ["jvm-test"],
        ])

    def test_required_device_checks_fail_without_adapter(self):
        opts = harness.parse_args(["--tier", "device"])
        with patch.object(harness.Runner, "run") as run:
            reports = harness.execute(opts, harness.build_plan(opts))
        run.assert_not_called()
        self.assertEqual([row["status"] for row in reports],
                         ["skip", "skip", "fail", "skip", "fail", "fail", "fail", "fail"])

    def test_vision_dispatch_checks_privacy_and_backend(self):
        runner = harness.Runner(harness.parse_args(["--watch-seconds", "1"]))
        good = dict(samples=[dict(time_s=i, seq=i, in_flight=1) for i in range(2)],
                    cdsp_ssr=0, backend="HTP0", encoder="16x-Q8_0",
                    mic_mute_exercised=True, camera_off_exercised=True,
                    stale_mic_units=0, stale_camera_frames=0)
        for config in ({}, {"stale_mic_units": 1}, {"stale_camera_frames": None},
                       {"camera_off_exercised": False}, {"backend": "CPU"}):
            with self.subTest(config=config), patch.object(runner, "probe", return_value=dict(good, **config)):
                self.assertEqual(runner.device(5, ["vision"])["status"], "fail" if config else "pass")

    def test_soak_samples_memory_and_uses_graceful_back(self):
        runner = harness.Runner(harness.parse_args(["--soak-cycles", "1"]))
        initial = dict(main_activity=True, call_active=False, teardown_complete=True, dmabuf_bytes=16)
        active = dict(call_active=True)
        probes = [initial, {}, active, active, dict(active, teardown_complete=False), initial]
        # The first memory read in the call reaches the sampling deadline.
        with patch.object(runner, "probe", side_effect=probes), patch.object(
            runner, "run", side_effect=["MemAvailable: 2097152 kB", "MemAvailable: 1572864 kB",
                                        "", "MemAvailable: 2048000 kB"],
        ) as run, patch.object(harness.time, "monotonic", side_effect=[0, 10, 11, 11, 11.1, 11.2, 11.3]), patch.object(
            harness.time, "sleep",
        ):
            outcome = runner.soak(["status", "memory", "enter", "back"])
        self.assertEqual(outcome["status"], "pass", outcome)
        self.assertEqual([call.args[0] for call in run.call_args_list], ["memory", "memory", "back", "memory"])
        self.assertAlmostEqual(outcome["metrics"]["cycles"][0]["teardown_s"], 0.3)

    def test_soak_sends_back_even_when_entry_fails(self):
        runner = harness.Runner(harness.parse_args([]))
        initial = dict(main_activity=True, call_active=False, teardown_complete=True)
        with patch.object(runner, "probe", side_effect=[initial, harness.ProbeError("entry failed")]), patch.object(
            runner, "run", return_value="MemAvailable: 2048000 kB",
        ) as run, self.assertRaisesRegex(harness.ProbeError, "entry failed"):
            runner.soak(["status", "memory", "enter", "back"])
        self.assertEqual([call.args[0] for call in run.call_args_list], ["memory", "back"])

    def test_dry_run_does_not_spawn_any_external_command(self):
        opts = harness.parse_args(["--tier", "all", "--dry-run"])
        with patch.object(harness.subprocess, "run") as spawn:
            reports = harness.execute(opts, harness.build_plan(opts))
        spawn.assert_not_called()
        self.assertTrue(all(row["status"] == "planned" for row in reports))

    def test_executable_dry_run_writes_public_json_end_to_end(self):
        self.assertTrue(os.access(SCRIPT, os.X_OK))
        self.assertTrue(SCRIPT.read_bytes().startswith(b"#!/usr/bin/env python3\n"))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            completed = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), "--tier", "all", "--dry-run", "--json-out", str(output)],
                capture_output=True, text=True, check=False, timeout=10,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stderr, "")
            document = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(document["tier"], "all")
        self.assertTrue(document["dry_run"])
        self.assertEqual(len(document["checks"]), 12)
        self.assertEqual({entry["dimension"] for entry in document["checks"]}, set(range(1, 9)))
        self.assertTrue(all(entry["status"] == "planned" for entry in document["checks"]))
        self.assertIn("KEYCODE_BACK", completed.stdout)


if __name__ == "__main__":
    unittest.main()
