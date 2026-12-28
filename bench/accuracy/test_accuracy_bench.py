#!/usr/bin/env python3
"""Offline unit tests for bench/accuracy/run_accuracy_bench.py."""

from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_accuracy_bench as ab  # noqa: E402


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body["messages"][-1]["content"]

        # Answer RULER / GSM8K / QA deterministically from prompt content
        if "magic code for" in prompt:
            key = prompt.split("magic code for ")[-1].split("?")[0].strip()
            marker = f"magic code for {key} is "
            ans = prompt.split(marker)[1].split(".")[0]
        elif "authorization pins" in prompt:
            key = prompt.split("associated with ")[-1].split(",")[0].strip()
            parts = prompt.split(f"pins for {key} is ")[1:]
            ans = ", ".join(p.split(".")[0] for p in parts)
        elif "####" in prompt:
            ans = "<think>2+2=4</think>\nTherefore #### 42"
        elif "会议总结" in prompt:
            ans = "本次会议讨论了长上下文优化方案，并决定下周完成回归测试。"
        else:
            ans = "Paris"

        resp = {
            "id": "mock-1",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": ans}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 16},
            "timings": {"prompt_per_second": 420.0, "predicted_per_second": 35.5},
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestAccuracyBench(unittest.TestCase):
    def test_rouge_l_en_and_zh(self) -> None:
        self.assertAlmostEqual(
            ab.score_rouge_l("Government agencies cut energy waste in half.",
                             ["Government agencies cut energy waste in half."], lang="en"),
            1.0,
        )
        zh_score = ab.score_rouge_l(
            "会议确定了长上下文摘要基准和内存压力测试规范。",
            ["会议确定了长上下文摘要基准与内存压力测试规范。"],
            lang="zh",
        )
        self.assertGreater(zh_score, 0.90)

    def test_qa_f1_strips_think(self) -> None:
        self.assertEqual(
            ab.score_qa_f1("<think>Let me verify...</think>\nThe capital is Paris.", ["Paris"], lang="en"),
            2.0 / 4.0,  # tokens: capital, is, paris vs paris -> 1/3 precision, 1/1 recall -> 0.5
        )
        self.assertEqual(ab.score_qa_f1("<think>check</think>Paris", ["Paris"], lang="en"), 1.0)

    def test_edit_sim(self) -> None:
        pred = "```python\n# comment\nreturn sum(items) / len(items)\n```"
        self.assertEqual(ab.score_edit_sim(pred, ["return sum(items) / len(items)"]), 1.0)

    def test_gsm8k_and_math500(self) -> None:
        self.assertEqual(ab.score_gsm8k("Answer: #### 1,024", "#### 1024"), 1.0)
        self.assertEqual(ab.score_gsm8k("Final value is \\boxed{7.5}.", "#### 7.50"), 1.0)
        self.assertEqual(ab.score_math500("Thus \\boxed{\\dfrac{3}{4}}", "\\boxed{0.75}"), 1.0)
        self.assertEqual(ab.score_math500("Thus \\boxed{-\\frac{1}{2}}", "\\boxed{-0.5}"), 1.0)
        self.assertEqual(ab.score_math500("\\boxed{2x + 1}", "\\boxed{2x+1}"), 1.0)
        self.assertEqual(ab.score_math500("\\boxed{99}", "\\boxed{100}"), 0.0)
        self.assertEqual(ab.strip_thinking("step 1\n</think>\n42"), "42")
        self.assertEqual(ab.extract_mc_choice("This is a test. The answer is B."), "B")
        self.assertEqual(ab.extract_mc_choice("C. Because of X."), "C")

    def test_humaneval_sandbox(self) -> None:
        # Preserves prompt imports when model emits full def and supports __future__ imports
        prompt = "from __future__ import annotations\nfrom typing import List\n\ndef double_all(xs: List[int]) -> List[int]:\n"
        completion = "```python\ndef double_all(xs: List[int]) -> List[int]:\n    return [x * 2 for x in xs]\n```"
        prog = ab.extract_python_code(prompt, completion, entry_point="double_all")
        ok, err = ab.run_humaneval_sandbox(
            prog,
            "def check(candidate):\n    assert candidate([2, 3]) == [4, 6]\n",
            "double_all",
        )
        self.assertTrue(ok, err)
        # Nested helper inside completion body does not drop outer def from prompt
        nested = "    def helper(v):\n        return v * 2\n    return [helper(x) for x in xs]\n"
        prog2 = ab.extract_python_code(prompt, nested, entry_point="double_all")
        ok2, err2 = ab.run_humaneval_sandbox(
            prog2,
            "def check(candidate):\n    assert candidate([2, 3]) == [4, 6]\n",
            "double_all",
        )
        self.assertTrue(ok2, err2)
        bad_ok, _ = ab.run_humaneval_sandbox(
            "def double(x):\n    return x + 1\n",
            "def check(candidate):\n    assert candidate(4) == 8\n",
            "double",
        )
        self.assertFalse(bad_ok)

    def test_ruler_deterministic_multi_length(self) -> None:
        for task in ("ruler_niah_mk", "ruler_niah_mv", "ruler_vt", "ruler_fwe"):
            a = ab.generate_ruler_samples(task, 4096, 2, seed=7)
            b = ab.generate_ruler_samples(task, 4096, 2, seed=7)
            self.assertEqual(a, b)
            self.assertGreaterEqual(ab._approx_tokens(a[0]["prompt"]), 2800)

    def test_end_to_end_mock_server_and_compare(self) -> None:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                data_dir = td_path / "data"
                data_dir.mkdir()
                ab._save_jsonl(data_dir / "gsm8k.jsonl", [
                    {"id": "g0", "task": "gsm8k", "prompt": "What is 6*7? Put after #### ", "answer": "#### 42"},
                ])
                ab._save_jsonl(data_dir / "vcsum.jsonl", [
                    {
                        "id": "v0", "task": "vcsum",
                        "prompt": "会议记录：讨论长上下文优化。\n会议总结：",
                        "answers": ["本次会议讨论了长上下文优化方案，并决定下周完成回归测试。"],
                    },
                ])
                out_a = td_path / "run_a"
                out_b = td_path / "run_b"
                base_url = f"http://127.0.0.1:{port}/v1"

                rc_a = ab.main([
                    "run", "--base-url", base_url, "--label", "arm_a",
                    "--tasks", "ruler_niah_mk,ruler_niah_mv,gsm8k,vcsum",
                    "--ctx-sizes", "4096", "--limit", "1",
                    "--data-dir", str(data_dir), "--out-dir", str(out_a),
                ])
                self.assertEqual(rc_a, 0)

                rc_b = ab.main([
                    "run", "--base-url", base_url, "--label", "arm_b",
                    "--tasks", "ruler_niah_mk,ruler_niah_mv,gsm8k,vcsum",
                    "--ctx-sizes", "4096", "--limit", "1",
                    "--data-dir", str(data_dir), "--out-dir", str(out_b),
                    "--parity-ref", str(out_a),
                ])
                self.assertEqual(rc_b, 0)

                res_b = json.loads((out_b / "results.json").read_text(encoding="utf-8"))
                scores = {r["task"]: r["score_pct"] for r in res_b["tasks"]}
                self.assertEqual(scores["ruler_niah_mk"], 100.0)
                self.assertEqual(scores["ruler_niah_mv"], 100.0)
                self.assertEqual(scores["gsm8k"], 100.0)
                self.assertEqual(scores["vcsum"], 100.0)
                for r in res_b["tasks"]:
                    self.assertEqual(r["parity"]["parity_pct"], 100.0)

                cmp_md = td_path / "compare.md"
                rc_c = ab.main(["compare", "--a", str(out_a), "--b", str(out_b), "--out", str(cmp_md)])
                self.assertEqual(rc_c, 0)
                self.assertIn("100.0%", cmp_md.read_text(encoding="utf-8"))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
