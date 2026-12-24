import argparse
import io
import json
import unittest
from unittest.mock import patch

import run


class ReplayTests(unittest.TestCase):
    def replay(self, replies):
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
        args = argparse.Namespace(base_url="http://localhost", model="test", timeout=5)
        with patch.object(run.urllib.request, "urlopen", respond):
            code = run.replay(args, output)
        return code, requests, [json.loads(line) for line in output.getvalue().splitlines()]

    def test_history_and_timings(self):
        code, requests, rows = self.replay(iter(["你好我是助手", "因为瑞利散射", "晚霞和蓝天。", "收到", "714209"]))
        self.assertEqual(code, 0)
        self.assertEqual([len(r["messages"]) for r in requests], [3, 5, 7, 9, 11])
        self.assertEqual(requests[1]["messages"][-2], {"role": "assistant", "content": "你好我是助手"})
        self.assertEqual(rows[-1]["acceptance"], 0.5)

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
