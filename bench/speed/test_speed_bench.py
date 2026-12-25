#!/usr/bin/env python3
"""Offline unit tests for bench/speed/run_speed_bench.py and committed en/zh 4x5 packs."""

from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_speed_bench as sb  # noqa: E402


class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        n_msgs = len(body.get("messages", []))
        last_content = body["messages"][-1]["content"]
        has_image = isinstance(last_content, list) and any(
            isinstance(x, dict) and x.get("type") == "image_url" for x in last_content
        )
        tokens = ["Image", " ok", "."] if has_image else ["Turn", f" {n_msgs}", " summary", " done."]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for idx, tok in enumerate(tokens):
            evt = {
                "id": "mock-sse",
                "choices": [{
                    "index": 0,
                    "delta": {"content": tok},
                    "finish_reason": "stop" if idx == len(tokens) - 1 else None,
                }],
            }
            if idx == len(tokens) - 1:
                evt["usage"] = {"prompt_tokens": 200 * n_msgs, "completion_tokens": len(tokens)}
                evt["timings"] = {
                    "prompt_n": 200 * n_msgs,
                    "prompt_per_second": 600.0,
                    "predicted_n": len(tokens),
                    "predicted_per_second": 42.5,
                    "draft_n": 6,
                    "draft_n_accepted": 3,
                }
            self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestSpeedBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_builtin_en_and_zh_4x5_packs(self) -> None:
        en_pack = sb.load_builtin_datasets("en")
        zh_pack = sb.load_builtin_datasets("zh")
        both_pack = sb.load_builtin_datasets("both")
        self.assertEqual(len(en_pack), 20)
        self.assertEqual(len(zh_pack), 20)
        self.assertEqual(len(both_pack), 40)
        self.assertEqual({r["bucket"] for r in en_pack}, {"mt_bench", "gsm8k", "humaneval", "gov_report"})
        self.assertEqual({r["bucket"] for r in zh_pack}, {"qa_zh", "gsm8k_zh", "humaneval_zh", "vcsum"})

        # Alias resolution & max-input-tokens filter (all built-ins are already <=10K)
        self.assertTrue(all(r["approx_input_tokens"] <= 10000 for r in both_pack))
        en_8k = sb.load_builtin_datasets("en", ["mt_bench", "gsm8k", "humaneval", "gov_report"], max_input_tokens=8000)
        self.assertEqual(len(en_8k), 17)  # keeps 2 gov_report (~4.1K, 4.3K), skips 3 >8K
        zh_6k = sb.load_builtin_datasets("zh", max_input_tokens=6000)
        self.assertEqual(len(zh_6k), 18)  # keeps 3 vcsum (~5.0K-5.3K), skips 2 >6K
        # Reject language-mismatched dataset aliases
        with self.assertRaises(ValueError):
            sb.load_builtin_datasets("en", ["vcsum"])

    def test_prefill_decode_en_zh_and_compare_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_a = Path(td) / "a"
            out_b = Path(td) / "b"
            out_zh = Path(td) / "zh"
            cmp_md = Path(td) / "cmp.md"

            self.assertEqual(sb.main([
                "prefill-decode", "--base-url", self.base_url, "--label", "arm_a",
                "--lang", "en", "--max-tokens", "64", "--out-dir", str(out_a),
            ]), 0)
            self.assertEqual(sb.main([
                "prefill-decode", "--base-url", self.base_url, "--label", "arm_b",
                "--lang", "en", "--max-tokens", "64", "--out-dir", str(out_b),
            ]), 0)
            self.assertEqual(sb.main([
                "prefill-decode", "--base-url", self.base_url, "--label", "app_zh",
                "--lang", "zh", "--max-tokens", "64", "--out-dir", str(out_zh),
            ]), 0)

            res_a = json.loads((out_a / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(res_a["records"]), 20)
            self.assertEqual(res_a["summary"]["overall"]["median_decode_tps"], 42.5)
            self.assertEqual(res_a["summary"]["overall"]["mean_acceptance_len"], 4.0)

            res_zh = json.loads((out_zh / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(res_zh["records"]), 20)

            self.assertEqual(sb.main([
                "compare", "--a", str(out_a / "results.json"),
                "--b", str(out_b / "results.json"), "--out", str(cmp_md),
            ]), 0)
            self.assertIn("20/20 (100.0%)", cmp_md.read_text(encoding="utf-8"))

    def test_multimodal_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mm_dir = Path(td) / "mm"
            self.assertEqual(sb.main([
                "multimodal", "--base-url", self.base_url, "--num-synthetic", "2",
                "--image-size", "32", "--repeats", "2", "--out-dir", str(mm_dir),
            ]), 0)
            mm = json.loads((mm_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(mm["image_count"], 2)
            self.assertEqual(len(mm["records"]), 2)


if __name__ == "__main__":
    unittest.main()
