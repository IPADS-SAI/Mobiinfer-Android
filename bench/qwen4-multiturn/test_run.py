import argparse
import io
import json
import unittest
from unittest.mock import patch

import run


class ReplayTests(unittest.TestCase):
    def replay(self, replies, case="recall"):
        requests = []

        def respond(req, timeout):
            requests.append(json.loads(req.data))
            reply = next(replies)
            if isinstance(reply, bytes):
                return io.BytesIO(reply)
            data = {"choices": [{"message": {"content": reply}}],
                    "timings": {"draft_n": 4, "draft_n_accepted": 2}}
            return io.BytesIO(json.dumps(data).encode())

        output = io.StringIO()
        args = argparse.Namespace(case=case, base_url="http://localhost", model="test", timeout=5)
        with patch.object(run.urllib.request, "urlopen", respond):
            code = run.replay(args, output)
        return code, requests, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_history_and_timings(self):
        code, requests, rows = self.replay(iter(["你好我是助手", "因为瑞利散射", "晚霞和蓝天。", "收到", "714209"]))
        self.assertEqual(code, 0)
        self.assertEqual([len(r["messages"]) for r in requests], [3, 5, 7, 9, 11])
        self.assertEqual(requests[1]["messages"][-2], {"role": "assistant", "content": "你好我是助手"})
        self.assertEqual(rows[-1]["acceptance"], 0.5)

    def test_long_inputs(self):
        report = "东城区和北郊的客流变化明显，建议在早高峰增加公交班次。"
        for case, replies in [("long-first", [report]), ("long-followup", ["你好！", report])]:
            code, requests, rows = self.replay(iter(replies), case)
            self.assertEqual(code, 0)
            self.assertEqual(len(requests[0]["messages"]), 1)
            self.assertEqual(len(requests), len(replies))
            self.assertEqual(requests[-1]["max_tokens"], 384)
            self.assertEqual(len(rows[-1]["prompt"]), 1216)
            if case == "long-followup":
                self.assertEqual(requests[0]["max_tokens"], 24)
                self.assertEqual(requests[1]["messages"][1]["content"], "你好！")
        self.assertEqual(self.replay(iter(["收到"]), "long-first")[0], 1)

    def test_invalid_outputs_stop_replay(self):
        for bad in (None, "", "坏字节\ufffd", "重复" * 12, b"\xff", b"{}", b"not JSON"):
            with self.subTest(bad=bad):
                code, requests, rows = self.replay(iter([bad]))
                self.assertEqual(code, 1)
                self.assertEqual(len(requests), 1)
                self.assertTrue(rows[0]["error"])

    def test_semantic_checks(self):
        self.assertTrue(run.check(2, "我想给你讲一个故事。"))
        self.assertTrue(run.check(3, "蓝色，**很近**，很远，光线，天空，视感，短波。"))
        self.assertTrue(run.check(4, "收到 714209"))
        self.assertIsNone(run.check(4, "收到。"))
        self.assertTrue(run.check(5, "714208"))


if __name__ == "__main__":
    unittest.main()
