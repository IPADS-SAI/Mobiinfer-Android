"""CPU coverage for the dense W8A8 GGUF patcher."""

import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Dense INT HMX replay requires PyTorch") from exc

if __package__:
    from . import dense_calibrate as dense
    from .gguf_io import TensorInfo, parse_gguf
else:
    import dense_calibrate as dense
    from gguf_io import TensorInfo, parse_gguf


def write_gguf(path, tensors, overlap=False):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0))
    data = bytearray()
    for name, dims, kind, value in tensors:
        name = name.encode()
        header += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims)
        header += struct.pack("<IQ", kind, 0 if overlap else len(data))
        data += value.numpy().tobytes()
        data += bytes(-len(data) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + data)


class TestDenseCalibration(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args = SimpleNamespace(
            base_gguf=self.root / "base.gguf",
            f16_gguf=self.root / "f16.gguf",
            samples=self.root / "samples.gguf",
            out_gguf=self.root / "result.gguf",
            device="cpu",
            int_hmx="256",
            int_hmx_fwht=False,
        )
        self.base, self.ref, self.samples = [], [], []
        generator = torch.Generator().manual_seed(42)
        for layer, (kind, fmt) in enumerate(dense.FORMATS.items()):
            name = f"blk.{layer}.ffn_gate.weight"
            levels = torch.as_tensor(fmt["kvalues"])
            width = fmt["g"]
            codes = torch.randint(
                len(levels),
                (64, 64 // width, width),
                dtype=torch.uint8,
                generator=generator,
            )
            if kind == 20:
                scales = torch.full(codes.shape[:2], 0.002, dtype=torch.float16)
                scales[::2] *= -1
                target = scales.float() * 1.02
            else:
                scales = torch.full(codes.shape[:2], 48, dtype=torch.uint8)
                target = torch.as_tensor(dense.UE5M3_LUT_NP)[scales.long() + 1]
            weights = (target[..., None] * levels[codes.long()]).half()
            block = fmt["pack_torch_fn"](scales, codes)
            d, ids = dense.unpack(block, kind)
            self.assertTrue(torch.equal(d, scales) and torch.equal(ids, codes))
            self.base.append((name, (64, 64), kind, block))
            self.ref.append((name, (64, 64), 1, weights))
            self.samples.append(
                (name, (64, 12), 0, torch.randn(12, 64, generator=generator))
            )
        self.base.append(("output.weight", (64, 64), kind, block))
        self.base.append(
            ("blk.0.exps.weight", (64, 64, 2), kind, block.repeat(2, 1, 1))
        )
        write_gguf(self.args.base_gguf, self.base)
        write_gguf(self.args.f16_gguf, self.ref)
        write_gguf(self.args.samples, self.samples)

    def test_mixed_hq_roundtrip(self):
        blob = self.args.base_gguf.read_bytes()
        header, ts = parse_gguf(self.args.base_gguf)
        for fwht in (False, True):
            self.args.int_hmx_fwht = fwht
            result = dense.calibrate(self.args)
            self.assertEqual(set(result), {t[0] for t in self.samples})
            self.assertEqual((header, ts), parse_gguf(self.args.out_gguf))
            got = self.args.out_gguf.read_bytes()
            self.assertEqual(len(got), len(blob))
            self.assertEqual(got[:header], blob[:header])
            for name, t in ts.items():
                sl = slice(t.abs_offset, t.abs_offset + t.n_bytes())
                if name in result:
                    self.assertNotEqual(got[sl], blob[sl])
                    self.assertGreater(result[name]["channels_changed"], 0)
                    self.assertLess(
                        result[name]["sse_after"], result[name]["sse_before"]
                    )
                else:
                    self.assertEqual(got[sl], blob[sl])
            self.assertEqual(self.args.base_gguf.read_bytes(), blob)

    def test_single_activation_row(self):
        def run(dims):
            rows = [(name, dims, kind, x[:1]) for name, _, kind, x in self.samples]
            write_gguf(self.args.samples, rows)
            report = dense.calibrate(self.args)
            return report, self.args.out_gguf.read_bytes()

        self.assertEqual(run((64,)), run((64, 1)))

    def test_auto_selection(self):
        for k, n, want in [
            (1536, 1024, 2048),
            (2048, 32768, 2048),
            (2112, 1024, 4096),
            (4096, 1024, 4096),
            (4160, 1024, None),
            (2048, 512, None),
            (2048, 1087, None),
            (2048, 32832, None),
        ]:
            t = TensorInfo("test", (k, n), 46, 0, 0)
            self.assertEqual(dense.projection_group(t, "auto"), want)
        self.args.int_hmx = "auto"
        with self.assertRaisesRegex(ValueError, "No eligible"):
            dense.calibrate(self.args)

    def test_invalid_inputs_preserve_output(self):
        self.args.out_gguf.write_bytes(b"prior")

        def reject(reason):
            with self.assertRaisesRegex(ValueError, reason):
                dense.calibrate(self.args)
            self.assertEqual(self.args.out_gguf.read_bytes(), b"prior")
            self.assertFalse(list(self.root.glob(".dense-ptq-*")))

        write_gguf(self.args.samples, self.samples[:-1])
        reject("F32 activation")
        write_gguf(self.args.samples, self.samples + self.samples[:1])
        reject("duplicate")
        write_gguf(self.args.samples, self.samples, overlap=True)
        reject("Overlapping")
        write_gguf(self.args.samples, self.samples)
        with self.args.samples.open("ab") as f:
            f.truncate(f.tell() - 64)
        reject("Truncated")
        write_gguf(self.args.samples, self.samples)
        write_gguf(self.args.f16_gguf, self.ref[:-1])
        reject("F16 weights")
        write_gguf(self.args.f16_gguf, self.ref)
        self.samples[-1][-1][0, 0] = float("nan")
        write_gguf(self.args.samples, self.samples)
        reject("Non-finite")
        write_gguf(
            self.args.samples,
            self.samples[:-1] + [self.samples[-1][:-1] + (torch.zeros(12, 64),)],
        )
        for _, _, kind, data in self.base:
            if kind == 46:
                data[0, 0, 0] = 248
                break
        write_gguf(self.args.base_gguf, self.base)
        reject("UE5M3")

    def test_refuse_input_alias(self):
        self.args.out_gguf.hardlink_to(self.args.base_gguf)
        with self.assertRaisesRegex(ValueError, "differ"):
            dense.calibrate(self.args)


if __name__ == "__main__":
    unittest.main()
