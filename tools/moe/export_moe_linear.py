"""Export the six-target Qwen4Exp hidden-only lookahead checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch


def export(base, checkpoints, output):
    banks = []
    with base.open("rb") as f:
        for _ in range(2):
            bias = np.fromfile(f, "<f4", 38 * 256).reshape(38, 256)
            weight = np.fromfile(f, "<f2", 38 * 256 * 2048).reshape(38, 256, 2048)
            banks.append((bias, weight))
        if f.read(1):
            raise ValueError("unexpected base bank length")

    biases, matrices = [], []
    for target in (2, 9, 16, 22, 29, 38):
        for distance in (1, 2):
            k = 2 - distance
            src = target - distance
            path = checkpoints / f"linh_{target}_{k}.pt"
            model = torch.load(path, map_location="cpu", weights_only=True)
            if (model["kind"], model["src"], model["target"]) != ("linh", src, target):
                raise ValueError(f"incompatible checkpoint {path}")
            gain = float(model["gain"])
            state = model["state"]
            w, b = state["weight"].numpy(), state["bias"].numpy()
            if w.shape != (256, 2048) or b.shape != (256,):
                raise ValueError(f"invalid shape in {path}")
            bias, weight = banks[k]
            biases.append(bias[src] + gain * b)
            matrices.extend((weight[src], gain * w))

    with output.open("xb") as f:
        f.write(b"MOELIN01")
        for array in biases + matrices:
            if not np.isfinite(array).all():
                raise ValueError("non-finite projection")
            np.asarray(array, dtype="<f4", order="C").tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "checkpoints", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    export(args.base, args.checkpoints, args.output)
