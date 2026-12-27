#!/usr/bin/env python3
"""Refine dense HQ projections for the Hexagon W8A8 prefill kernels."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .gguf_io import parse_gguf
    from .int_hmx import refine
    from .ptq_calibrate import FMT_SPECS, UE5M3_LUT_NP
else:
    from gguf_io import parse_gguf
    from int_hmx import refine
    from ptq_calibrate import FMT_SPECS, UE5M3_LUT_NP


FORMATS = {
    s["ggml_type"]: s for s in FMT_SPECS.values() if s["ggml_type"] in (20, 45, 46, 47)
}


def unpack(packed, kind):
    """Unpack the GGUF scale and indices, keeping the original scale bits."""
    if kind == 20:
        scale = packed[..., :2].contiguous().view(torch.float16).squeeze(-1)
        return scale, torch.cat((packed[..., 2:] & 15, packed[..., 2:] >> 4), -1)
    bits = {45: 2, 46: 3, 47: 5}[kind]
    low = 2 if bits <= 3 else 4
    end = 1 + 2 * low
    shifts = torch.arange(0, 8, low, dtype=torch.uint8, device=packed.device)
    ids = ((packed[..., 1:end, None] >> shifts) & ((1 << low) - 1)).flatten(-2)
    if low != bits:
        shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
        ids |= ((packed[..., end:, None] >> shifts) & 1).flatten(-2) << low
    return packed[..., 0], ids


def projection_group(t, group):
    if t.ggml_type not in FORMATS or len(t.dims) != 2:
        return None
    k, n = t.dims
    if not 64 <= k <= 8192 or k % 64 or n < 64 or n % 64:
        return None
    if group == "auto":
        if not 1536 <= k <= 4096 or not 1024 <= n <= 32768:
            return None
        return 2048 if k <= 2048 else 4096
    return int(group)


def read(path, t, dtype, shape, device):
    data = np.memmap(path, mode="c", dtype=dtype, offset=t.abs_offset, shape=shape)
    return torch.from_numpy(data).to(device)


@torch.no_grad()
def calibrate(args):
    out = Path(args.out_gguf)
    paths = [args.base_gguf, args.f16_gguf, args.samples]
    if out.exists() and any(out.samefile(p) for p in paths):
        raise ValueError("Output must differ from all input files")
    base, src, samples = (parse_gguf(p, validate_layout=True)[1] for p in paths)
    plan = []
    for name, t in base.items():
        group = projection_group(t, args.int_hmx)
        if not group or not name.startswith("blk.") or not name.endswith(".weight"):
            continue
        weight = src.get(name)
        x = samples.get(name)
        if weight is None or weight.ggml_type != 1 or weight.dims != t.dims:
            raise ValueError(f"Expected matching F16 weights for {name}")
        if (
            x is None
            or x.ggml_type != 0
            or len(x.dims) not in (1, 2)
            or x.dims[0] != t.dims[0]
            or x.dims[-1] <= 0
        ):
            raise ValueError(f"Expected F32 activation rows for {name}")
        plan.append((name, t, weight, x, group))
    if not plan:
        raise ValueError("No eligible dense HQ projections")
    out.parent.mkdir(parents=True, exist_ok=True)
    lut = torch.as_tensor(UE5M3_LUT_NP, device=args.device)
    report = {}
    with tempfile.TemporaryDirectory(prefix=".dense-ptq-", dir=out.parent) as tmp:
        staged = Path(tmp) / "model.gguf"
        shutil.copyfile(args.base_gguf, staged)
        with staged.open("r+b") as f:
            for name, t, w, act, group in plan:
                k, n = t.dims
                spec = FORMATS[t.ggml_type]
                packed = read(
                    args.base_gguf,
                    t,
                    "u1",
                    (n, k // spec["g"], spec["block_bytes"]),
                    args.device,
                )
                weight = read(args.f16_gguf, w, "<f2", (n, k), args.device)
                # GGUF omits the trailing unit dimension for --dense-rows 1.
                x = read(args.samples, act, "<f4", act.dims[::-1], args.device).reshape(
                    -1, k
                )
                levels = torch.as_tensor(spec["kvalues"], device=args.device)
                h = x.T @ x / len(x)
                if not torch.isfinite(h).all() or not torch.isfinite(weight).all():
                    raise ValueError(f"Non-finite calibration data for {name}")
                metrics = torch.zeros(3, dtype=torch.float64, device=args.device)
                f.seek(t.abs_offset)
                for a, b in zip(packed.split(512), weight.split(512)):
                    d, idx = unpack(a, t.ggml_type)
                    if d.dtype == torch.uint8 and d.max() >= len(lut):
                        raise ValueError(f"Invalid UE5M3 scale in {name}")
                    if d.dtype == torch.float16 and not torch.isfinite(d).all():
                        raise ValueError(f"Invalid FP16 scale in {name}")
                    d, idx, _ = refine(
                        x, b, d, idx, levels, lut, group, args.int_hmx_fwht, h, metrics
                    )
                    block = spec["pack_torch_fn"](d, idx)
                    f.write(block.cpu().numpy().tobytes())
                before, after, changed = metrics.tolist()
                if (
                    f.tell() != t.abs_offset + t.n_bytes()
                    or not 0 <= after <= before < np.inf
                ):
                    raise ValueError(f"Invalid calibration result for {name}")
                report[name] = {
                    "sse_before": before,
                    "sse_after": after,
                    "channels_changed": int(changed),
                }
        staged.replace(out)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base-gguf", "f16-gguf", "samples", "out-gguf"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--int-hmx",
        choices=["auto", "256", "512", "1024", "2048", "4096"],
        default="auto",
    )
    p.add_argument("--int-hmx-fwht", action="store_true")
    args = p.parse_args()
    report = calibrate(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
