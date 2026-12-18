"""Train Qwen4Exp lookahead residuals from per-request verify traces."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def read_split(paths, layer, k, device):
    hidden, labels, prev, offsets = [], [], [], []
    start = 0
    for path in paths:
        with np.load(path) as trace:
            h = trace["h"][layer, :, k * 2048:(k + 1) * 2048].copy()
            y = trace["y"][layer].copy()
            pos, widths = trace["meta"].T
        if len(h) != widths.sum() or y.shape != (len(h), 256):
            raise ValueError(f"bad trace shape in {path}")
        last = -1
        for i, width in enumerate(widths):
            if not 1 <= width <= 6:
                raise ValueError(f"invalid verify width in {path}")
            prev.extend([last] * width)
            offsets.extend(range(width))
            if i + 1 < len(widths):
                accepted = pos[i + 1] - pos[i]
                if not 1 <= accepted <= width:
                    raise ValueError(f"invalid accepted prefix in {path}")
                last = start + accepted - 1
            start += width
        hidden.append(h)
        labels.append(y)
    return tuple(torch.as_tensor(x, device=device) for x in
                 (np.concatenate(hidden), np.concatenate(labels), prev, offsets))


def normalize(h):
    return F.normalize(h.float(), dim=1, eps=1e-5) * math.sqrt(2048)


def fit(train, val, weight, bias):
    h, y = train[:2]
    base = F.linear(h.float(), weight, bias)
    torch.manual_seed(33)
    net = torch.nn.Linear(2048, 256).to(h.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.03)
    ids = y.topk(8).indices
    for lr in (.001, .0007, .00035, .00015):
        opt.param_groups[0]["lr"] = lr
        for ix in torch.randperm(len(h), device=h.device).split(4096):
            opt.zero_grad(set_to_none=True)
            z = base[ix] + net(normalize(h[ix]))
            loss = -F.log_softmax(2.5 * z, dim=1).gather(1, ids[ix]).mean()
            loss = loss + .3 * F.mse_loss(z, y[ix])
            loss.backward()
            opt.step()

    with torch.no_grad():
        h, y, prev, row = val
        v = F.linear(h.float(), weight, bias)
        delta = net(normalize(h))
        truth = y.topk(8).indices

        def overlap(gain):
            pred = v + gain * delta
            residual = (y - pred)[prev] * (prev >= 0)[:, None]
            adjusted = pred + .35 * .75 ** row[:, None] * residual
            pick = adjusted.topk(8).indices
            return (pick[:, :, None] == truth[:, None, :]).any(-1).float().mean().item()

        gain = max((0., .125, .25, .5, .75, 1.), key=overlap)
        return gain, net.cpu().state_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "val", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train = sorted(args.train.glob("*.npz"))
    val = sorted(args.val.glob("*.npz"))
    if not train or not val or {p.resolve() for p in train} & {p.resolve() for p in val}:
        parser.error("provide nonempty, disjoint trace directories")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    with args.base.open("rb") as f:
        for k in range(2):
            b = np.fromfile(f, "<f4", 38 * 256).reshape(38, 256)
            w = np.fromfile(f, "<f2", 38 * 256 * 2048).reshape(38, 256, 2048)
            for layer, target in enumerate((2, 9, 16, 22, 29, 38)):
                src = target + k - 2
                gain, state = fit(read_split(train, layer, k, args.device),
                                  read_split(val, layer, k, args.device),
                                  torch.as_tensor(w[src], device=args.device).float(),
                                  torch.as_tensor(b[src], device=args.device))
                print(src, target, gain, flush=True)
                torch.save(dict(kind="linh", gain=gain, src=src, target=target, state=state),
                           args.output / f"linh_{target}_{k}.pt")


if __name__ == "__main__":
    main()
