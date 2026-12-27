"""GGUF and activation handling shared by the Qwen4 expert calibrators."""

import json
import math
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if __package__:
    from .gguf_io import parse_gguf
else:
    from gguf_io import parse_gguf

MIX23 = ("iq2_nl_g16", "iq3_nl_g16")
PROJECTIONS = {
    "gate": (2048, 512, 256),
    "up": (2048, 512, 256),
    "down": (512, 2048, 256),
}


def parse_args(parser):
    parser.add_argument(
        "--int-hmx",
        choices=["auto", "256", "512", "1024", "2048", "4096"],
        help="Refine HQ scales for automatic gate/up selection or a fixed K group",
    )
    parser.add_argument(
        "--int-hmx-fwht", action="store_true", help="Simulate signed FWHT-32"
    )
    args = parser.parse_args()
    if args.int_hmx and args.int_hmx != "auto":
        args.int_hmx = int(args.int_hmx)
    if args.int_hmx_fwht and not args.int_hmx:
        parser.error("--int-hmx-fwht requires --int-hmx")
    if args.int_hmx and args.fmt == "iq2_nl":
        parser.error("--int-hmx requires HQ2, HQ3, HQ4, HQ5 or Mix23")
    if args.batch_exp <= 0:
        parser.error("--batch-exp must be positive")
    for name in ("damp", "damp_down", "tau_in"):
        value = getattr(args, name, 0)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    try:
        args.gpus = [int(x) for x in args.gpus.split(",")]
    except ValueError:
        parser.error("--gpus expects comma-separated GPU IDs")
    if (
        not 1 <= len(args.gpus) <= 2
        or len(set(args.gpus)) != len(args.gpus)
        or min(args.gpus) < 0
    ):
        parser.error("--gpus expects one or two distinct nonnegative GPU IDs")
    return args


def validate_tensors(fmt, specs, base, f16):
    """Resolve the layer format from the base GGUF before allocating a GPU."""
    allowed = MIX23 if fmt == "mix23" else (fmt,)
    by_type = {specs[name]["ggml_type"]: name for name in allowed}
    offsets = {}
    formats = []
    for layer in range(40):
        layer_fmt = None
        for kind, dims in PROJECTIONS.items():
            name = f"blk.{layer}.ffn_{kind}_exps.weight"
            if name not in f16 or name not in base:
                raise KeyError(
                    f"Missing routed expert tensor {name} in F16 or base GGUF"
                )
            src, dst = f16[name], base[name]
            if src.dims != dims or dst.dims != dims:
                raise ValueError(f"{name} must have dimensions {dims} in both GGUFs")
            if src.ggml_type != 1 or src.n_bytes() != 256 * 512 * 2048 * 2:
                raise ValueError(f"{name} must be F16 in the source GGUF")
            offsets[name] = src.abs_offset

            current = by_type.get(dst.ggml_type)
            if current is None:
                raise ValueError(
                    f"{name} has ggml_type={dst.ggml_type}, incompatible with --fmt {fmt}"
                )
            if layer_fmt is not None and current != layer_fmt:
                raise ValueError(
                    f"Layer {layer} must use one expert format for gate, up and down"
                )
            layer_fmt = current
            spec = specs[current]
            expected = (256 * 512 * 2048 // spec["g"]) * spec["block_bytes"]
            if dst.n_bytes() != expected:
                raise ValueError(
                    f"Base GGUF tensor {name} must contain {expected} bytes"
                )
        formats.append(layer_fmt)
    return formats, offsets


def read_finite(path, dtype, shape, offset=0):
    data = np.fromfile(path, dtype=dtype, count=math.prod(shape), offset=offset)
    # Bound the temporary mask for multi-hundred-MiB expert tensors.
    step = 8 << 20
    for start in range(0, len(data), step):
        if not np.isfinite(data[start : start + step]).all():
            raise ValueError(f"Non-finite data in {path} at tensor offset {offset}")
    return data.reshape(shape)


def read_down_hessian(directory, layer):
    path = Path(directory) / f"H_down_L{layer:02d}.f32"
    shape = (256, 512, 512)
    if path.stat().st_size != math.prod(shape) * np.dtype(np.float32).itemsize:
        raise ValueError(f"Inconsistent Hessian size at layer {layer}")
    return read_finite(path, np.float32, shape)


def read_weights(path, offsets, layer):
    def read(name, dims):
        return read_finite(path, np.float16, dims[::-1], offsets[name])

    return tuple(
        read(f"blk.{layer}.ffn_{kind}_exps.weight", dims)
        for kind, dims in PROJECTIONS.items()
    )


def group_routes(ids, counts):
    """Use the validated counts and group token positions by expert."""
    # In a top-8 routing table the token position is the flat index divided by 8.
    order = ids.flatten().argsort(stable=True)
    return order // 8, [0, *counts.cumsum().tolist()]


def run(args, specs, worker):
    """Check the two GGUFs before starting GPU workers and publish complete results."""
    out = Path(args.out_gguf)
    for destination in (out, Path(str(out) + ".ptq_stats.json")):
        if destination.exists() and any(
            destination.samefile(p) for p in (args.base_gguf, args.f16_gguf)
        ):
            raise ValueError("Calibration output must differ from both input GGUFs")
    _, f16 = parse_gguf(args.f16_gguf, validate_layout=True)
    _, base = parse_gguf(args.base_gguf, validate_layout=True)
    formats, offsets = validate_tensors(args.fmt, specs, base, f16)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ptq-layers-", dir=out.parent) as tmp:
        n = len(args.gpus)
        jobs = [
            (args, gpu, range(i, 40, n), formats, offsets, tmp)
            for i, gpu in enumerate(args.gpus)
        ]
        if n == 1:
            stats = worker(jobs[0])
        else:
            with ProcessPoolExecutor(max_workers=n) as pool:
                stats = [s for part in pool.map(worker, jobs) for s in part]
        stats.sort(key=lambda layer: layer["layer"])
        if [item["layer"] for item in stats] != list(range(40)):
            raise ValueError("Expected exactly one calibration result per layer")
        # Check nested replay metrics as well, before replacing a working model.
        json.dumps(stats, allow_nan=False)
        patch_experts(args, base, tmp)
    return stats


def load_inputs(directory, layer, counts):
    """Require a one-to-one match between captured activations and top-8 routes."""
    root = Path(directory)
    x_path = root / f"X_L{layer:02d}.fp16"
    ids_path = root / f"ids_L{layer:02d}.i16"
    n, remainder = divmod(int(counts.sum()), 8)
    if (
        not n
        or remainder
        or ids_path.stat().st_size != n * 16
        or x_path.stat().st_size != n * 4096
    ):
        raise ValueError(f"Inconsistent calibration file sizes at layer {layer}")
    ids = np.fromfile(ids_path, dtype=np.int16).reshape(-1, 8)
    if (
        ids.min() < 0
        or ids.max() >= 256
        or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
        or not np.array_equal(np.bincount(ids.ravel(), minlength=256), counts)
    ):
        raise ValueError(
            f"Inconsistent calibration rows or routing counts at layer {layer}"
        )
    x = read_finite(x_path, np.float16, (n, 2048))
    return x, ids


def make_replay(group, fwht, offsets, levels, lut):
    if group is None:
        return None
    if __package__:
        from .int_hmx import ExpertReplay
    else:
        from int_hmx import ExpertReplay
    return ExpertReplay(group, fwht, offsets, levels, lut)


def record_replay(summary, args):
    if not args.int_hmx:
        return
    summary["int_hmx"] = args.int_hmx
    summary["int_hmx_fwht"] = args.int_hmx_fwht
    summary["int_hmx_coverage"] = {
        key: sum(layer["int_hmx_replay"][key] for layer in summary["layers"])
        for key in (
            "experts_replayed",
            "experts_without_samples",
            "routed_rows_replayed",
        )
    }
    print(f"[INT HMX] {summary['int_hmx_coverage']}", flush=True)


def write_stats(model, summary):
    """Publish the report without following a link to a model or truncating it."""
    path = Path(str(model) + ".ptq_stats.json")
    with tempfile.TemporaryDirectory(prefix=".ptq-stats-", dir=path.parent) as tmp:
        staged = Path(tmp) / "stats.json"
        with staged.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        staged.replace(path)


def patch_experts(args, tensors, tmp_dir):
    """Check all sizes before patching. Mix23 tensor sizes vary across layers."""
    patches = []
    for layer in range(40):
        for kind in PROJECTIONS:
            name = f"blk.{layer}.ffn_{kind}_exps.weight"
            tensor = tensors[name]
            path = Path(tmp_dir) / f"L{layer:02d}_{kind}.bin"
            if path.stat().st_size != tensor.n_bytes():
                raise ValueError(
                    f"Size mismatch for {name}, expected {tensor.n_bytes()} bytes"
                )
            patches.append((path, tensor.abs_offset))

    print(
        f"[PATCH] Copying {args.base_gguf} to {args.out_gguf} and patching experts",
        flush=True,
    )
    # The staging directory is on the output filesystem. A failed write must
    # leave any previous model intact.
    staged = Path(tmp_dir) / "patched.gguf"
    shutil.copyfile(args.base_gguf, staged)
    with staged.open("r+b") as out:
        for path, offset in patches:
            out.seek(offset)
            with path.open("rb") as src:
                shutil.copyfileobj(src, out, length=8 << 20)
    staged.replace(args.out_gguf)
