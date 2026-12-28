"""CPU checks for calibration input validation and mixed HQ2/HQ3 models."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

if __package__:
    from . import expert_calibration as calibration
    from .gguf_io import TensorInfo
    from .ptq_calibrate import FMT_SPECS
else:
    import expert_calibration as calibration
    from gguf_io import TensorInfo
    from ptq_calibrate import FMT_SPECS


class ExpertCalibrationTests(unittest.TestCase):
    def test_cli_options(self):
        def parse(*values):
            parser = argparse.ArgumentParser()
            parser.add_argument("--fmt", default="mix23")
            parser.add_argument("--batch-exp", type=int, default=8)
            parser.add_argument("--tau-in", type=float, default=4096.0)
            parser.add_argument("--damp", type=float, default=0.25)
            parser.add_argument("--damp-down", type=float, default=0.08)
            parser.add_argument("--gpus", default="0")
            with mock.patch.object(sys, "argv", ["calibration", *values]):
                return calibration.parse_args(parser)

        self.assertIsNone(parse().int_hmx)
        self.assertEqual(parse("--int-hmx", "4096").int_hmx, 4096)
        options = parse("--gpus", "4,5", "--int-hmx", "auto", "--int-hmx-fwht")
        self.assertEqual(options.gpus, [4, 5])
        self.assertTrue(options.int_hmx_fwht)
        for argv in (
            ("--gpus", "0,0"),
            ("--gpus", "0,1,2"),
            ("--gpus", "-1"),
            ("--gpus", "0,bad"),
            ("--batch-exp", "0"),
            ("--tau-in", "nan"),
            ("--tau-in", "-1"),
            ("--damp", "inf"),
            ("--damp-down", "nan"),
            ("--int-hmx", "64"),
            ("--int-hmx-fwht",),
            ("--fmt", "iq2_nl", "--int-hmx", "auto"),
        ):
            with (
                self.subTest(args=argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(*argv)

    def test_reject_bad_worker_results_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                base_gguf=root / "base.gguf",
                f16_gguf=root / "f16.gguf",
                out_gguf=root / "out.gguf",
                gpus=[0],
                fmt="mix23",
            )
            for path in (args.base_gguf, args.f16_gguf, args.out_gguf):
                path.write_bytes(b"original")
            stats = [{"layer": i} for i in range(40)]
            for invalid in (
                stats[:-1],
                stats + [stats[-1]],
                [*stats[:-1], {"layer": 39, "mse_gate": float("nan")}],
                [*stats[:-1], {"layer": 39, "int_hmx_replay": {"sse": float("inf")}}],
            ):
                with (
                    mock.patch.object(
                        calibration, "parse_gguf", return_value=(0, {})
                    ) as parse,
                    mock.patch.object(
                        calibration, "validate_tensors", return_value=([], {})
                    ),
                    mock.patch.object(calibration, "patch_experts") as patch,
                    self.assertRaises(ValueError),
                ):
                    calibration.run(args, {}, mock.Mock(return_value=invalid))
                parse.assert_any_call(args.base_gguf, validate_layout=True)
                parse.assert_any_call(args.f16_gguf, validate_layout=True)
                patch.assert_not_called()
                self.assertEqual(args.out_gguf.read_bytes(), b"original")
                self.assertFalse(list(root.glob(".ptq-layers-*")))

    def test_reject_alias_before_copy(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "source.gguf"
            base = Path(d) / "base.gguf"
            src.write_bytes(b"full precision source")
            base.write_bytes(b"quantized model")
            alias = Path(d) / "alias"
            alias.symlink_to(src)
            for out in (src, base, alias):
                args = SimpleNamespace(base_gguf=base, out_gguf=out, f16_gguf=src)
                with self.assertRaisesRegex(ValueError, "must differ"):
                    calibration.run(args, {}, None)
            self.assertEqual(src.read_bytes(), b"full precision source")

    def test_stats_do_not_truncate_the_model_or_a_previous_report(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "out.gguf"
            stats = Path(str(model) + ".ptq_stats.json")
            stats.symlink_to(model)
            model.write_bytes(b"calibrated weights")
            calibration.write_stats(model, {"layers": []})
            self.assertEqual(model.read_bytes(), b"calibrated weights")
            self.assertFalse(stats.is_symlink())
            self.assertEqual(json.loads(stats.read_text()), {"layers": []})
            before = stats.read_bytes()
            with self.assertRaises(ValueError):
                calibration.write_stats(model, {"sse": float("nan")})
            self.assertEqual(stats.read_bytes(), before)

    def test_mixed_layout(self):
        tensors, source = {}, {}
        for layer in range(40):
            for kind, dims in calibration.PROJECTIONS.items():
                name = f"blk.{layer}.ffn_{kind}_exps.weight"
                source[name] = TensorInfo(name, dims, 1, 0, len(source) * (512 << 20))
                tensors[name] = TensorInfo(
                    name, dims, 46 if layer % 4 == 0 else 45, 0, 0
                )

        def validate(fmt="mix23"):
            return calibration.validate_tensors(fmt, FMT_SPECS, tensors, source)

        formats, offsets = validate()
        self.assertEqual(formats, (["iq3_nl_g16"] + ["iq2_nl_g16"] * 3) * 10)
        self.assertEqual(offsets, {name: t.abs_offset for name, t in source.items()})
        with self.assertRaisesRegex(ValueError, "iq3_nl_g16"):
            validate("iq3_nl_g16")
        key = "blk.39.ffn_down_exps.weight"
        tensors[key].ggml_type = 46
        with self.assertRaisesRegex(ValueError, "one expert format"):
            validate()
        tensors[key].ggml_type = 20
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate()
        tensors[key].ggml_type = 45
        tensors[key].dims = (2048, 512, 256)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            validate()
        del tensors[key]
        with self.assertRaisesRegex(KeyError, key):
            validate()

    def test_calibration_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            x = np.zeros((2, 2048), dtype=np.float16)
            ids = np.arange(16, dtype=np.int16).reshape(2, 8)
            counts = np.bincount(ids.ravel(), minlength=256)
            x.tofile(root / "X_L39.fp16")
            path = root / "ids_L39.i16"
            ids.tofile(path)
            a, b = calibration.load_inputs(root, 39, counts)
            np.testing.assert_array_equal(x, a)
            np.testing.assert_array_equal(ids, b)
            x[1, -1] = np.nan
            x.tofile(root / "X_L39.fp16")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                calibration.load_inputs(root, 39, counts)
            x.fill(0)
            x.tofile(root / "X_L39.fp16")
            for bad in (ids[:1], ids[::-1] + 1, -ids, ids + 256, ids[:0]):
                bad.tofile(path)
                with self.assertRaisesRegex(ValueError, "layer 39"):
                    calibration.load_inputs(root, 39, counts)

            duplicate = ids.copy()
            duplicate[1, 0] = duplicate[1, 1]
            duplicate.tofile(path)
            with self.assertRaisesRegex(ValueError, "layer 39"):
                calibration.load_inputs(
                    root, 39, np.bincount(duplicate.ravel(), minlength=256)
                )
            ids.tofile(path)
            with path.open("ab") as out:
                out.write(b"x")
            with self.assertRaisesRegex(ValueError, "sizes at layer 39"):
                calibration.load_inputs(root, 39, counts)

    def test_patch_follows_tensor_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                base_gguf=root / "base.gguf", out_gguf=root / "out.gguf"
            )
            original = b"header" + b"." * (120 * 16) + b"footer"
            args.base_gguf.write_bytes(original)
            expected = bytearray(original)
            tensors = {}
            for layer in range(40):
                for kind in calibration.PROJECTIONS:
                    name = f"blk.{layer}.ffn_{kind}_exps.weight"
                    offset = len(b"header") + (119 - len(tensors)) * 16
                    info = TensorInfo(name, (16,), 45 + layer % 2, 0, offset)
                    tensors[name] = info
                    data = bytes([len(tensors)]) * info.n_bytes()
                    expected[offset : offset + len(data)] = data
                    path = root / f"L{layer:02d}_{kind}.bin"
                    path.write_bytes(data)
            path.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "Size mismatch"):
                calibration.patch_experts(args, tensors, root)
            self.assertFalse(args.out_gguf.exists())
            path.write_bytes(data)
            args.out_gguf.write_bytes(b"previous")
            with (
                mock.patch.object(
                    calibration.shutil,
                    "copyfileobj",
                    side_effect=OSError("write failure"),
                ),
                self.assertRaises(OSError),
            ):
                calibration.patch_experts(args, tensors, root)
            self.assertEqual(args.out_gguf.read_bytes(), b"previous")
            calibration.patch_experts(args, tensors, root)
            self.assertEqual(args.out_gguf.read_bytes(), expected)
            self.assertEqual(args.base_gguf.read_bytes(), original)
