#!/usr/bin/env python3
"""Unit tests for tools/residual_proj/extract_residual_proj.py (CPU / NumPy only)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import extract_residual_proj as erp


def _make_synthetic_groups(rng: np.random.Generator, n: int = 32, dim: int = 64):
    """Build synthetic residual states with known concise, neutral, and verbose subspaces.

    Constructed so that plain (mu_verbose - mu_concise) has a negative dot product with
    mu_neutral (reproducing the symmetry trap), while concise_orth produces exact
    u1 . mu_concise == 0 and u1 . mu_neutral > 0, u1 . mu_verbose > 0.
    """
    base_dir = rng.normal(size=dim)
    base_dir /= np.linalg.norm(base_dir)

    style_dir = rng.normal(size=dim)
    style_dir -= np.dot(style_dir, base_dir) * base_dir
    style_dir /= np.linalg.norm(style_dir)

    think_dir = rng.normal(size=dim)
    think_dir -= np.dot(think_dir, base_dir) * base_dir
    think_dir -= np.dot(think_dir, style_dir) * style_dir
    think_dir /= np.linalg.norm(think_dir)

    noise = lambda scale=0.15: rng.normal(scale=scale, size=(n, dim)).astype(np.float32)

    # Concise sits strongly along base_dir - 12 * style_dir; neutral at base_dir - 2 * style_dir;
    # verbose at base_dir + 10 * style_dir.
    # Thus (mu_v - mu_c) aligns with +style_dir, giving (mu_v - mu_c) . mu_n < 0!
    concise = (15.0 * base_dir - 12.0 * style_dir)[None, :] + noise()
    neutral = (15.0 * base_dir - 2.0 * style_dir)[None, :] + noise()
    verbose = (15.0 * base_dir + 10.0 * style_dir)[None, :] + noise()

    concise_think = (15.0 * base_dir - 8.0 * think_dir)[None, :] + noise()
    neutral_think = (15.0 * base_dir - 1.0 * think_dir + 2.0 * style_dir)[None, :] + noise()
    verbose_think = (15.0 * base_dir + 9.0 * think_dir + 3.0 * style_dir)[None, :] + noise()

    return {
        "concise": concise.astype(np.float32),
        "neutral": neutral.astype(np.float32),
        "verbose": verbose.astype(np.float32),
        "concise_think": concise_think.astype(np.float32),
        "neutral_think": neutral_think.astype(np.float32),
        "verbose_think": verbose_think.astype(np.float32),
    }


class TestResidualProjExtraction(unittest.TestCase):
    def test_concise_orth_rank1_and_rank2_properties(self):
        rng = np.random.default_rng(42)
        groups = _make_synthetic_groups(rng, n=40, dim=128)

        # Rank 1
        B1, d1 = erp.compute_layer_basis(groups, mode="concise_orth", rank=1)
        self.assertEqual(B1.shape, (128, 1))
        self.assertEqual(B1.dtype, np.float32)
        self.assertLess(d1["orth_err"], 1e-5)
        self.assertLess(abs(d1["u1_dot_concise"]), 1e-5)
        self.assertGreater(d1["u1_dot_neutral"], 0.0)
        self.assertGreater(d1["u1_dot_verbose"], 0.0)

        # Rank 2 (thinking-off + thinking-on)
        B2, d2 = erp.compute_layer_basis(groups, mode="concise_orth", rank=2)
        self.assertEqual(B2.shape, (128, 2))
        self.assertLess(float(np.max(np.abs(B2.T @ B2 - np.eye(2, dtype=np.float32)))), 1e-5)
        self.assertLess(abs(d2["u1_dot_concise"]), 1e-5)
        self.assertGreater(d2["u1_dot_neutral"], 0.0)
        self.assertGreater(d2["u1_dot_verbose"], 0.0)
        self.assertGreater(d2["u2_dot_verbose_think"], 0.0)

        # Verify orthogonal projection preserves mu_concise along u1 and moves mu_neutral toward mu_concise
        mu_c = groups["concise"].mean(axis=0)
        mu_n = groups["neutral"].mean(axis=0)
        u1 = B1[:, 0]
        mu_c_proj = mu_c - 0.65 * np.dot(u1, mu_c) * u1
        mu_n_proj = mu_n - 0.65 * np.dot(u1, mu_n) * u1
        self.assertLess(float(np.linalg.norm(mu_c_proj - mu_c)), 1e-4)
        self.assertLess(float(np.linalg.norm(mu_n_proj - mu_c)), float(np.linalg.norm(mu_n - mu_c)))

    def test_diff_means_demonstrates_sign_flip_vs_concise_orth(self):
        rng = np.random.default_rng(7)
        groups = _make_synthetic_groups(rng, n=40, dim=128)

        B_dm, diag_dm = erp.compute_layer_basis(groups, mode="diff_means", rank=2)
        self.assertEqual(B_dm.shape, (128, 2))
        self.assertLess(diag_dm["orth_err"], 1e-5)
        # In this synthetic setup, naive diff_means has u1 . mu_neutral < 0
        self.assertLess(diag_dm["u1_dot_neutral"], 0.0)
        # Whereas concise_orth guarantees u1 . mu_neutral > 0 and u1 . mu_concise == 0
        _, diag_co = erp.compute_layer_basis(groups, mode="concise_orth", rank=2)
        self.assertGreater(diag_co["u1_dot_neutral"], 0.0)
        self.assertLess(abs(diag_co["u1_dot_concise"]), 1e-5)

    def test_safetensors_binary_format_and_inspect_roundtrip(self):
        rng = np.random.default_rng(123)
        dim = 64
        per_layer = {}
        for lid in range(4, 10):
            groups = _make_synthetic_groups(rng, n=16, dim=dim)
            B, _ = erp.compute_layer_basis(groups, mode="concise_orth", rank=2)
            per_layer[lid] = (B, 0.65)

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "adapter.safetensors"
            info = erp.export_residual_proj_safetensors(
                per_layer,
                out_path,
                sites=erp.DEFAULT_SITES,
                dtype="F32",
                metadata={"arch": "minicpm5_moe", "purpose": "benign_test"},
            )
            self.assertEqual(info["n_layers"], 6)
            self.assertEqual(info["n_tensors"], 6 * 3 * 2)  # 6 layers * 3 sites * (B + s)

            # Verify raw binary header matches src/llama-residual-proj.cpp expectations
            raw = out_path.read_bytes()
            header_len = struct.unpack("<Q", raw[:8])[0]
            header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
            self.assertIn("__metadata__", header)
            b_meta = header["model.layers.4.self_attn.o_proj.B"]
            s_meta = header["model.layers.4.self_attn.o_proj.s"]
            self.assertEqual(b_meta["dtype"], "F32")
            self.assertEqual(b_meta["shape"], [dim, 2])
            self.assertEqual(b_meta["data_offsets"][1] - b_meta["data_offsets"][0], dim * 2 * 4)
            self.assertEqual(s_meta["dtype"], "F32")
            self.assertEqual(s_meta["shape"], [1])
            self.assertEqual(s_meta["data_offsets"][1] - s_meta["data_offsets"][0], 4)

            # Verify --inspect validates exact 3x deduplication and runtime bytes
            summary = erp.inspect_safetensors(out_path)
            self.assertEqual(summary["hidden_dim"], dim)
            self.assertEqual(summary["n_layers_active"], 6)
            self.assertEqual(summary["layer_range"], "4..9")
            self.assertEqual(summary["max_rank"], 2)
            self.assertEqual(summary["total_sublayer_entries"], 18)
            self.assertEqual(summary["unique_dedup_pairs"], 6)
            self.assertEqual(summary["dedup_ratio"], 3.0)
            self.assertEqual(summary["runtime_bytes"], 6 * 2 * dim * 2 * 4)
            self.assertLess(summary["max_orth_err"], 1e-5)

    def test_bf16_and_f16_inspect_support(self):
        rng = np.random.default_rng(99)
        dim = 32
        groups = _make_synthetic_groups(rng, n=16, dim=dim)
        B, _ = erp.compute_layer_basis(groups, mode="concise_orth", rank=2)

        with tempfile.TemporaryDirectory() as td:
            # F16 export & inspect
            f16_path = Path(td) / "f16.safetensors"
            erp.export_residual_proj_safetensors({2: (B, 0.5)}, f16_path, dtype="F16")
            s_f16 = erp.inspect_safetensors(f16_path)
            self.assertEqual(s_f16["n_layers_active"], 1)
            self.assertLess(s_f16["max_orth_err"], 1e-3)

            # BF16 manual binary fixture matching llama-residual-proj.cpp BF16 support
            bf16_path = Path(td) / "bf16.safetensors"
            u32 = B.view(np.uint32)
            b_bf16 = ((u32 >> np.uint32(16)) & np.uint32(0xFFFF)).astype("<u2").tobytes()
            s_u32 = np.array([0.75], dtype=np.float32).view(np.uint32)
            s_bf16 = ((s_u32 >> np.uint32(16)) & np.uint32(0xFFFF)).astype("<u2").tobytes()
            hdr = {
                "model.layers.3.self_attn.o_proj.B": {
                    "dtype": "BF16",
                    "shape": [dim, 2],
                    "data_offsets": [0, len(b_bf16)],
                },
                "model.layers.3.self_attn.o_proj.s": {
                    "dtype": "BF16",
                    "shape": [1],
                    "data_offsets": [len(b_bf16), len(b_bf16) + len(s_bf16)],
                },
            }
            hb = json.dumps(hdr).encode("utf-8")
            bf16_path.write_bytes(struct.pack("<Q", len(hb)) + hb + b_bf16 + s_bf16)
            s_bf16_info = erp.inspect_safetensors(bf16_path)
            self.assertEqual(s_bf16_info["n_layers_active"], 1)
            self.assertEqual(s_bf16_info["active_layers"], [3])

    def test_cli_end_to_end_npz_and_hidden_dir_layouts(self):
        rng = np.random.default_rng(321)
        dim = 48
        n_layers = 8
        n_seq = 12

        # Build 3D [N, n_layers, D] tensors
        stacked = {k: np.empty((n_seq, n_layers, dim), dtype=np.float32) for k in ("concise", "neutral", "verbose", "concise_think", "verbose_think")}
        for lid in range(n_layers):
            g = _make_synthetic_groups(rng, n=n_seq, dim=dim)
            for k in stacked:
                stacked[k][:, lid, :] = g[k]

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1) NPZ path
            npz_path = td_path / "states.npz"
            np.savez(str(npz_path), layer_indices=np.arange(n_layers, dtype=np.int32), **stacked)
            out_st = td_path / "out_npz.safetensors"
            rep_json = td_path / "report.json"
            rc = erp.main([
                "--hidden-npz", str(npz_path),
                "--mode", "concise_orth",
                "--rank", "2",
                "--layer-start", "2",
                "--layer-end", "5",
                "--strength", "0.60",
                "--out", str(out_st),
                "--report-json", str(rep_json),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_st.exists())
            rep = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["inspect"]["active_layers"], [2, 3, 4, 5])
            self.assertEqual(rep["inspect"]["dedup_ratio"], 3.0)

            # Verify --inspect CLI subcommand
            rc_insp = erp.main(["--inspect", str(out_st)])
            self.assertEqual(rc_insp, 0)

            # 2) Directory layout A (<group>.npy)
            dir_a = td_path / "dir_a"
            dir_a.mkdir()
            for k, arr in stacked.items():
                np.save(str(dir_a / f"{k}.npy"), arr)
            out_a = td_path / "out_a.safetensors"
            self.assertEqual(
                erp.main(["--hidden-dir", str(dir_a), "--layer-start", "2", "--layer-end", "5", "--strength", "0.60", "--out", str(out_a)]),
                0,
            )
            self.assertEqual(erp.inspect_safetensors(out_a)["sha256"], erp.inspect_safetensors(out_st)["sha256"])

            # 3) Directory layout B (layer_<L>/<group>.npy)
            dir_b = td_path / "dir_b"
            for lid in range(2, 6):
                ld = dir_b / f"layer_{lid}"
                ld.mkdir(parents=True)
                for k, arr in stacked.items():
                    np.save(str(ld / f"{k}.npy"), arr[:, lid, :])
            out_b = td_path / "out_b.safetensors"
            self.assertEqual(
                erp.main(["--hidden-dir", str(dir_b), "--layer-start", "2", "--layer-end", "5", "--strength", "0.60", "--out", str(out_b)]),
                0,
            )
            self.assertEqual(erp.inspect_safetensors(out_b)["sha256"], erp.inspect_safetensors(out_st)["sha256"])

            # 4) Directory layout C (.htap.f16 + .meta.json + .groups.json)
            dir_c = td_path / "dir_c"
            dir_c.mkdir()
            tap_layers = list(range(1, n_layers + 1))  # shifted by layer_offset = -1
            seq_lengths = []
            seq_groups = []
            tok_blocks = []
            for k in ("concise", "neutral", "verbose", "concise_think", "verbose_think"):
                for i in range(n_seq):
                    # 2-token sequence where last token carries the target hidden state
                    block = np.zeros((2, n_layers, dim), dtype=np.float16)
                    block[1] = stacked[k][i].astype(np.float16)
                    tok_blocks.append(block)
                    seq_lengths.append(2)
                    seq_groups.append(k)
            full_htap = np.concatenate(tok_blocks, axis=0)
            full_htap.tofile(str(dir_c / "dump.htap.f16"))
            (dir_c / "dump.meta.json").write_text(json.dumps({"total_tokens": int(full_htap.shape[0]), "n_embd": dim}))
            (dir_c / "dump.groups.json").write_text(
                json.dumps({"tap_layers": tap_layers, "layer_offset": -1, "seq_lengths": seq_lengths, "groups": seq_groups})
            )
            out_c = td_path / "out_c.safetensors"
            self.assertEqual(
                erp.main(["--hidden-dir", str(dir_c), "--layer-start", "2", "--layer-end", "5", "--out", str(out_c)]),
                0,
            )
            self.assertEqual(erp.inspect_safetensors(out_c)["active_layers"], [2, 3, 4, 5])

    def test_edge_cases_and_error_guards(self):
        rng = np.random.default_rng(11)
        dim = 32
        groups = _make_synthetic_groups(rng, n=8, dim=dim)

        # Collinear / zero-norm vectors rejected
        v = np.ones(dim, dtype=np.float64)
        with self.assertRaises(ValueError):
            erp.project_orthogonal_to_ref(2.0 * v, v)
        with self.assertRaises(ValueError):
            erp.project_orthogonal_to_ref(v, np.zeros(dim))
        with self.assertRaises(ValueError):
            erp.orthonormalize_columns([v, 3.0 * v])

        # NaN input rejected
        bad_groups = dict(groups)
        bad_arr = groups["neutral"].copy()
        bad_arr[0, 0] = np.nan
        bad_groups["neutral"] = bad_arr
        with self.assertRaises(ValueError):
            erp.compute_layer_basis(bad_groups, mode="concise_orth", rank=1)

        # Rank > available vectors in diff_means rejected
        with self.assertRaises(ValueError):
            erp.compute_layer_basis({"concise": groups["concise"], "verbose": groups["verbose"]}, mode="diff_means", rank=2)

        # Unrecognized site rejected
        B, _ = erp.compute_layer_basis(groups, mode="concise_orth", rank=1)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                erp.export_residual_proj_safetensors({0: (B, 0.5)}, Path(td) / "bad.safetensors", sites=["invalid.site"])

            # Distinct ffn_moe and ffn_shexp rejected by inspect_safetensors
            B2, _ = erp.compute_layer_basis(groups, mode="concise_orth", rank=2)
            bad_st = Path(td) / "distinct_ffn.safetensors"
            erp.write_safetensors(
                bad_st,
                {
                    "model.layers.5.mlp.experts.down_proj.B": B2[:, :1],
                    "model.layers.5.mlp.experts.down_proj.s": np.array([0.5], dtype=np.float32),
                    "model.layers.5.mlp.shared_expert.down_proj.B": B2[:, 1:2],
                    "model.layers.5.mlp.shared_expert.down_proj.s": np.array([0.5], dtype=np.float32),
                },
            )
            with self.assertRaises(ValueError):
                erp.inspect_safetensors(bad_st)

            # Non-orthonormal basis rejected by inspect_safetensors
            bad_orth_st = Path(td) / "non_orth.safetensors"
            erp.write_safetensors(
                bad_orth_st,
                {
                    "model.layers.5.self_attn.o_proj.B": (2.0 * B).astype(np.float32),
                    "model.layers.5.self_attn.o_proj.s": np.array([0.5], dtype=np.float32),
                },
            )
            with self.assertRaises(ValueError):
                erp.inspect_safetensors(bad_orth_st)

            # Invalid layer range rejected by CLI
            npz_path = Path(td) / "small.npz"
            np.savez(str(npz_path), concise=groups["concise"][:, None, :], neutral=groups["neutral"][:, None, :])
            with self.assertRaises(ValueError):
                erp.main(["--hidden-npz", str(npz_path), "--rank", "1", "--layer-start", "5", "--layer-end", "2", "--out", str(Path(td) / "o.safetensors")])

    def test_p1_safetensors_header_guards_and_unrecognized_i64_skip(self):
        rng = np.random.default_rng(77)
        dim = 16
        groups = _make_synthetic_groups(rng, n=8, dim=dim)
        B, _ = erp.compute_layer_basis(groups, mode="concise_orth", rank=2)

        def _write_raw(path: Path, hdr: dict, payload: bytes) -> None:
            hb = json.dumps(hdr).encode("utf-8")
            path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1) Malformed / bool JSON headers must raise ValueError (not TypeError/KeyError)
            bad_headers = [
                {"model.layers.0.self_attn.o_proj.B": "not_a_dict"},
                {"model.layers.0.self_attn.o_proj.B": {"dtype": "F32", "data_offsets": [0, 4]}},
                {"model.layers.0.self_attn.o_proj.B": {"dtype": "F32", "shape": [True, 2], "data_offsets": [0, 8]}},
                {"model.layers.0.self_attn.o_proj.B": {"dtype": "F32", "shape": [1, 1], "data_offsets": [False, 4]}},
                {"model.layers.0.self_attn.o_proj.B": {"dtype": 123, "shape": [1, 1], "data_offsets": [0, 4]}},
            ]
            for i, hdr in enumerate(bad_headers):
                p = tdp / f"bad_hdr_{i}.safetensors"
                _write_raw(p, hdr, b"\x00" * 16)
                with self.assertRaises(ValueError):
                    erp.inspect_safetensors(p)

            # 2) r > D rejected (matching src/llama-residual-proj.cpp:300-302)
            b_wide = np.eye(2, 4, dtype=np.float32)  # D=2, r=4 > D
            s_one = np.array([0.5], dtype=np.float32)
            p_wide = tdp / "r_gt_d.safetensors"
            erp.write_safetensors(
                p_wide,
                {
                    "model.layers.0.self_attn.o_proj.B": b_wide,
                    "model.layers.0.self_attn.o_proj.s": s_one,
                },
            )
            with self.assertRaises(ValueError):
                erp.inspect_safetensors(p_wide)

            # 3) Unrecognized non-float (I64) tensor skipped cleanly during --inspect
            b_bytes = np.ascontiguousarray(B, dtype="<f4").tobytes()
            s_bytes = np.ascontiguousarray(s_one, dtype="<f4").tobytes()
            i64_bytes = np.array([1, 2, 3], dtype="<i8").tobytes()
            off0 = 0
            off1 = off0 + len(b_bytes)
            off2 = off1 + len(s_bytes)
            off3 = off2 + len(i64_bytes)
            p_mixed = tdp / "mixed_with_i64.safetensors"
            _write_raw(
                p_mixed,
                {
                    "model.layers.5.self_attn.o_proj.B": {"dtype": "F32", "shape": [dim, 2], "data_offsets": [off0, off1]},
                    "model.layers.5.self_attn.o_proj.s": {"dtype": "F32", "shape": [1], "data_offsets": [off1, off2]},
                    "custom.meta.step_ids": {"dtype": "I64", "shape": [3], "data_offsets": [off2, off3]},
                },
                b_bytes + s_bytes + i64_bytes,
            )
            info = erp.inspect_safetensors(p_mixed)
            self.assertEqual(info["active_layers"], [5])
            self.assertEqual(info["unrecognized_keys"], ["custom.meta.step_ids"])

    def test_p1_htap_bounds_validation_and_nested_report_dir(self):
        rng = np.random.default_rng(88)
        dim = 16
        groups = _make_synthetic_groups(rng, n=6, dim=dim)

        def _make_htap_case(base_dir: Path, meta: dict, grp: dict, n_bytes: int):
            base_dir.mkdir(parents=True, exist_ok=True)
            (base_dir / "dump.htap.f16").write_bytes(b"\x00" * n_bytes)
            (base_dir / "dump.meta.json").write_text(json.dumps(meta), encoding="utf-8")
            (base_dir / "dump.groups.json").write_text(json.dumps(grp), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Mismatched groups vs seq_lengths
            _make_htap_case(
                tdp / "c1",
                {"total_tokens": 4, "n_embd": dim},
                {"tap_layers": [1], "seq_lengths": [2, 2], "groups": ["concise"]},
                4 * 1 * dim * 2,
            )
            with self.assertRaises(ValueError):
                erp.load_hidden_states_dir(tdp / "c1")

            # Non-positive seq_length
            _make_htap_case(
                tdp / "c2",
                {"total_tokens": 2, "n_embd": dim},
                {"tap_layers": [1], "seq_lengths": [2, 0], "groups": ["concise", "neutral"]},
                2 * 1 * dim * 2,
            )
            with self.assertRaises(ValueError):
                erp.load_hidden_states_dir(tdp / "c2")

            # Bool in seq_lengths
            _make_htap_case(
                tdp / "c3",
                {"total_tokens": 2, "n_embd": dim},
                {"tap_layers": [1], "seq_lengths": [True, 1], "groups": ["concise", "neutral"]},
                2 * 1 * dim * 2,
            )
            with self.assertRaises(ValueError):
                erp.load_hidden_states_dir(tdp / "c3")

            # Negative effective layer index via layer_offset
            _make_htap_case(
                tdp / "c4",
                {"total_tokens": 2, "n_embd": dim},
                {"tap_layers": [0], "layer_offset": -1, "seq_lengths": [2], "groups": ["concise"]},
                2 * 1 * dim * 2,
            )
            with self.assertRaises(ValueError):
                erp.load_hidden_states_dir(tdp / "c4")

            # Truncated .htap.f16 file
            _make_htap_case(
                tdp / "c5",
                {"total_tokens": 4, "n_embd": dim},
                {"tap_layers": [1, 2], "seq_lengths": [2, 2], "groups": ["concise", "neutral"]},
                4 * 2 * dim * 2 - 4,
            )
            with self.assertRaises(ValueError):
                erp.load_hidden_states_dir(tdp / "c5")

            # Nested --report-json parent directory auto-creation
            npz_path = tdp / "states.npz"
            np.savez(
                str(npz_path),
                concise=groups["concise"][:, None, :],
                neutral=groups["neutral"][:, None, :],
                verbose=groups["verbose"][:, None, :],
            )
            nested_report = tdp / "nested" / "deep" / "report.json"
            rc = erp.main([
                "--hidden-npz", str(npz_path),
                "--rank", "1",
                "--layer-start", "0",
                "--layer-end", "0",
                "--out", str(tdp / "out.safetensors"),
                "--report-json", str(nested_report),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(nested_report.is_file())
            rep = json.loads(nested_report.read_text(encoding="utf-8"))
            self.assertEqual(rep["inspect"]["active_layers"], [0])

    def test_key_parser_matches_cpp_rules(self):
        self.assertEqual(erp.parse_residual_proj_key("model.layers.6.self_attn.o_proj.B"), (6, "attn", "B"))
        self.assertEqual(erp.parse_residual_proj_key("model.layers.6.linear_attn.out_proj.weight.s"), (6, "attn", "s"))
        self.assertEqual(erp.parse_residual_proj_key("model.layers.23.mlp.experts.down_proj.B"), (23, "ffn_moe", "B"))
        self.assertEqual(erp.parse_residual_proj_key("model.layers.23.mlp.down_proj.B"), (23, "ffn_moe", "B"))
        self.assertEqual(erp.parse_residual_proj_key("model.layers.23.mlp.shared_expert.down_proj.s"), (23, "ffn_shexp", "s"))
        self.assertEqual(erp.parse_residual_proj_key("model.layers.23.mlp.shared_experts.down_proj.B"), (23, "ffn_shexp", "B"))
        self.assertIsNone(erp.parse_residual_proj_key("model.layers.6.self_attn.q_proj.B"))
        self.assertIsNone(erp.parse_residual_proj_key("not_layers.6.self_attn.o_proj.B"))

    def test_example_concise_pairs_json_schema(self):
        ex_path = THIS_DIR / "examples" / "concise_pairs.json"
        self.assertTrue(ex_path.exists())
        data = json.loads(ex_path.read_text(encoding="utf-8"))
        self.assertIn("pairs", data)
        pairs = data["pairs"]
        self.assertEqual(len(pairs), 16)
        langs = set()
        ids = set()
        for item in pairs:
            self.assertIn("id", item)
            self.assertIn("lang", item)
            self.assertIn("neutral", item)
            self.assertIn("concise", item)
            self.assertIn("verbose", item)
            self.assertTrue(len(item["neutral"].strip()) > 5)
            self.assertTrue(len(item["concise"].strip()) > len(item["neutral"].strip()))
            self.assertTrue(len(item["verbose"].strip()) > len(item["neutral"].strip()))
            langs.add(item["lang"])
            ids.add(item["id"])
        self.assertEqual(langs, {"en", "zh"})
        self.assertEqual(len(ids), 16)


if __name__ == "__main__":
    unittest.main()
