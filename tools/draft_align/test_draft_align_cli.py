#!/usr/bin/env python3
"""Offline CLI, syntax, helper, and QAT reference tests for tools/draft_align."""

import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import rollout_and_dump_fast as rollout_mod
import train_dflash2_fast as train_mod

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


class DraftAlignCLITest(unittest.TestCase):
    def test_py_compile_all_scripts(self):
        py_files = sorted(f for f in os.listdir(THIS_DIR) if f.endswith(".py"))
        self.assertGreaterEqual(len(py_files), 5)
        with tempfile.TemporaryDirectory() as td:
            for fname in py_files:
                path = os.path.join(THIS_DIR, fname)
                py_compile.compile(path, cfile=os.path.join(td, fname + "c"), doraise=True)

    def test_cli_help_exits_zero(self):
        cmds = [
            [sys.executable, os.path.join(THIS_DIR, "rollout_and_dump_fast.py"), "--help"],
            [sys.executable, os.path.join(THIS_DIR, "train_dflash2_fast.py"), "--help"],
            ["sh", os.path.join(THIS_DIR, "build_dump_tool.sh"), "--help"],
        ]
        for cmd in cmds:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=f"Command failed: {cmd}\nstderr={res.stderr}")
            self.assertTrue(res.stdout.strip(), msg=f"Empty --help output for {cmd}")

    def test_rollout_arg_parser_and_helpers(self):
        ap = rollout_mod.build_arg_parser()
        args = ap.parse_args([
            "--tgt-model", "model.gguf",
            "--src-prompt-dir", "prompts",
            "--out-dir", "out",
            "--gpus", "0,2",
            "--layers", "4,8,12,16",
        ])
        self.assertEqual(args.spec_type, "draft-dflash")
        self.assertEqual(rollout_mod.parse_gpu_ids(args.gpus), [0, 2])
        self.assertEqual(args.layers, "4,8,12,16")
        with self.assertRaises(ValueError):
            rollout_mod.parse_gpu_ids("  ")

    def test_start_servers_cleans_up_on_health_failure(self):
        from unittest import mock

        ap = rollout_mod.build_arg_parser()
        with tempfile.TemporaryDirectory() as td:
            args = ap.parse_args([
                "--tgt-model", "model.gguf",
                "--src-prompt-dir", td,
                "--out-dir", td,
                "--gpus", "0,1",
            ])
            fake_procs = []

            class FakeProc:
                def __init__(self):
                    self.terminated = False
                    self.waited = False

                def poll(self):
                    return None if not self.terminated else 0

                def send_signal(self, sig):
                    self.terminated = True

                def wait(self, timeout=None):
                    self.waited = True
                    return 0

            def fake_popen(cmd, **kwargs):
                self.assertIn("--no-ui", cmd)
                self.assertNotIn("--no-webui", cmd)
                p = FakeProc()
                fake_procs.append(p)
                return p

            with mock.patch.object(rollout_mod.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(rollout_mod, "_wait_health", side_effect=[True, False]):
                with self.assertRaises(RuntimeError):
                    rollout_mod._start_servers(None, args, [0, 1])

            self.assertEqual(len(fake_procs), 2)
            for p in fake_procs:
                self.assertTrue(p.terminated)
                self.assertTrue(p.waited)

    def test_discover_and_load_prompt_shards(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. JSONL shard
            jsonl_p = os.path.join(td, "code.jsonl")
            with open(jsonl_p, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "c1", "split": "train", "bucket": "code", "prompt": "hi"}) + "\n")
                f.write(json.dumps({"split": "val", "prompt": "bye"}) + "\n")
            # 2. .meta.json shard (plus a _data.meta.json that must be ignored)
            meta_p = os.path.join(td, "math.meta.json")
            with open(meta_p, "w", encoding="utf-8") as f:
                json.dump({"seqs": [{"id": "m1", "split": "train", "prompt": "2+2"}]}, f)
            with open(os.path.join(td, "math_data.meta.json"), "w", encoding="utf-8") as f:
                json.dump({"n_seqs": 1}, f)

            shards = rollout_mod.discover_prompt_shards(td)
            self.assertEqual([s for s, _ in shards], ["math", "code"])

            code_items = rollout_mod.load_prompt_items("code", jsonl_p)
            self.assertEqual(len(code_items), 2)
            self.assertEqual(code_items[0]["id"], "c1")
            self.assertEqual(code_items[1]["id"], "code_00001")
            self.assertEqual(code_items[1]["bucket"], "code")

            math_items = rollout_mod.load_prompt_items("math", meta_p)
            self.assertEqual(len(math_items), 1)
            self.assertEqual(math_items[0]["bucket"], "math")

    def test_train_arg_parser_and_shard_discovery(self):
        ap = train_mod.build_arg_parser()
        args = ap.parse_args([
            "--init-f16", "init.gguf",
            "--sl-ids-npy", "ids.npy",
            "--sl-out-f32-npy", "head.npy",
            "--out-f16", "out.gguf",
            "--base-data-dir", "data",
            "--qat-trunk",
            "--ctrl-id-range", "248044,248077",
        ])
        self.assertTrue(args.qat_trunk)
        self.assertEqual(train_mod.parse_ctrl_id_range(args.ctrl_id_range), (248044, 248077))
        self.assertIsNone(train_mod.parse_ctrl_id_range(""))
        with self.assertRaises(ValueError):
            train_mod.parse_ctrl_id_range("10,10")

        self.assertEqual(train_mod.resolve_bucket_name("q3k_code", {}), "code")
        self.assertEqual(train_mod.resolve_bucket_name("shard0", {"bucket": "math"}), "math")
        self.assertEqual(train_mod.resolve_bucket_name("custom", {}), "custom")

        with tempfile.TemporaryDirectory() as td:
            for ext in (".meta.json", ".bin", "_data.htap.f16"):
                open(os.path.join(td, f"alpha{ext}"), "wb").close()
            # Incomplete shard should be ignored
            open(os.path.join(td, "incomplete_data.htap.f16"), "wb").close()
            self.assertEqual(train_mod.discover_dumped_shards(td), ["alpha"])

    def test_public_hygiene_no_internal_paths(self):
        doc_path = os.path.join(REPO_ROOT, "docs", "draft-quant-drift-alignment-guide.md")
        files_to_scan = [
            os.path.join(THIS_DIR, f)
            for f in sorted(os.listdir(THIS_DIR))
            if f.endswith((".py", ".cpp", ".sh", ".md")) and f != os.path.basename(__file__)
        ]
        if os.path.exists(doc_path):
            files_to_scan.append(doc_path)

        forbidden = [
            r"/home/[a-zA-Z0-9._-]+/",
            r"/Users/[a-zA-Z0-9._-]+/",
        ]
        for path in files_to_scan:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            for pat in forbidden:
                self.assertIsNone(
                    re.search(pat, text),
                    msg=f"Unexpected local path pattern {pat!r} found in {path}",
                )


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TritonQ40RefTest(unittest.TestCase):
    def test_fake_q4_0_and_q8_0_invariants(self):
        import triton_q4_0 as tq

        # Zero block must remain exact zero without NaN/Inf
        zeros = torch.zeros((4, 64), dtype=torch.float32)
        q4z = tq.fake_q4_0_ref(zeros, out_bf16=False)
        q8z = tq.fake_q8_0_ref(zeros, out_bf16=False)
        self.assertTrue(torch.equal(q4z, zeros))
        self.assertTrue(torch.equal(q8z, zeros))

        # Exact representable values on a Q4_0 grid (d = -max_val / 8 = 0.25 -> max_val = -2.0)
        row = torch.zeros((1, 32), dtype=torch.float32)
        row[0, 0] = -2.0
        row[0, 1] = 1.75
        row[0, 2] = -0.5
        q4r = tq.fake_q4_0_ref(row, out_bf16=False)
        self.assertTrue(torch.allclose(q4r, row, atol=1e-6))

        # Random tensor round-trip stays finite and reasonably close
        g = torch.Generator().manual_seed(123)
        w = torch.randn((16, 128), generator=g, dtype=torch.float32)
        y4 = tq.fake_q4_0_triton(w, out_bf16=False)
        y8 = tq.fake_q8_0_triton(w, out_bf16=False)
        self.assertTrue(torch.isfinite(y4).all())
        self.assertTrue(torch.isfinite(y8).all())
        self.assertLess((y8 - w).abs().mean().item(), (y4 - w).abs().mean().item())

        # Cached STE passes forward cached value and exact backward identity gradient
        param = torch.nn.Parameter(w.clone())
        cached = tq.fake_q4_0_triton(param, out_bf16=False)
        out = tq.ste_from_cached(param, cached)
        self.assertTrue(torch.equal(out.detach(), cached))
        loss = (out * 2.0).sum()
        loss.backward()
        self.assertTrue(torch.allclose(param.grad, torch.full_like(w, 2.0)))

    def test_triton_cuda_matches_ref_if_available(self):
        import triton_q4_0 as tq

        if not (tq.HAS_TRITON and torch.cuda.is_available()):
            self.skipTest("CUDA + Triton not available on this host")
        torch.manual_seed(7)
        w = torch.randn((64, 256), device="cuda", dtype=torch.bfloat16)
        # Include tie-breaking and zero blocks
        w[0].zero_()
        w[1, 0] = 1.5
        w[1, 5] = -1.5
        q4_tr = tq.fake_q4_0_triton(w, out_bf16=True)
        q4_ref = tq.fake_q4_0_ref(w, out_bf16=True)
        self.assertTrue(torch.equal(q4_tr, q4_ref))

        q8_tr = tq.fake_q8_0_triton(w, out_bf16=True)
        q8_ref = tq.fake_q8_0_ref(w, out_bf16=True)
        self.assertTrue(torch.equal(q8_tr, q8_ref))


if __name__ == "__main__":
    unittest.main()
