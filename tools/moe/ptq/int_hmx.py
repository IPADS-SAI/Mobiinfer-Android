"""Optional HQ calibration pass for the MobiInfer INT HMX path (CPU or CUDA)."""

import torch


def _fwht32(x):
    """Unnormalised Sylvester transform on consecutive blocks of 32."""
    shape = x.shape
    for width in (1, 2, 4, 8, 16):
        a, b = x.reshape(-1, 2, width).unbind(1)
        x = torch.stack((a + b, a - b), dim=1)
    return x.reshape(shape)


def simulate(x, scales, codes, group=2048, fwht=False, level_count=8):
    """Predict [tokens, channels] outputs from decoded scales and signed LUT values.

    Models alternating ties, asymmetric activation storage (after zero-point
    cancellation), and the HMX high/low byte conversion. Float operations here
    approximate the DSP reciprocal and qf32 arithmetic.
    """
    if (
        x.ndim != 2
        or scales.ndim != 2
        or codes.ndim != 3
        or scales.shape != codes.shape[:2]
        or level_count not in (4, 8, 16, 32)
    ):
        raise ValueError(
            "Expected tokens[K], scales[channels, blocks], and HQ codes[channels, blocks, width]"
        )
    k = x.shape[-1]
    width = codes.shape[-1]
    if (
        group not in (256, 512, 1024, 2048, 4096)
        or not k
        or k % 64
        or width not in (16, 32)
        or scales.shape[-1] * width != k
    ):
        raise ValueError(
            "Expected a whole number of 64-wide HQ tiles and a supported group"
        )
    x = x.float()
    out = x.new_zeros((len(x), len(scales)))
    if not len(x) or not len(scales):
        return out
    # Mirror w8_fwht_shift on the DSP. HQ2 and HQ4 use one extra bit.
    divisor = 128 if level_count in (4, 16) else 64
    pos = torch.arange(32, device=x.device)
    tie = (pos // 4) % 2
    # Rudin-Shapiro sign is (-1) to the count of adjacent 11 bit pairs.
    signs = x.new_tensor([(-1) ** (i & (i >> 1)).bit_count() for i in range(32)])
    for start in range(0, k, group):
        a = x[:, start : start + group]
        d = scales[:, start // width : (start + group) // width].float()
        q = codes[:, start // width : (start + group) // width].float()
        # IQ4_NL uses a signed FP16 scale. Preserve its sign only in mult.
        peak = d.abs().amax(1, keepdim=True)
        mult = (d * 127 / peak.clamp_min(1e-30) + 0.5).floor()
        w = (q * mult[..., None]).reshape(len(q), -1, 32)
        if fwht:
            a = _fwht32(a.reshape(len(a), -1, 32) * signs).reshape_as(a)
            w = _fwht32(((w * signs + 8 - tie) / 16).floor())
            w = ((w + divisor // 2 - tie) / divisor).floor()
        else:
            w = ((w + 64 - tie) / 128).floor()
        w = w.clamp(-128, 127).flatten(1)
        da = a.abs().amax(1, keepdim=True) / 127
        aq = (a / da.clamp_min(1e-30) + 0.5).floor().clamp(-127, 127)
        # p = max(0, bit_length(128*l1) - 15)
        shift = (torch.frexp(w.abs().sum(1) * 128).exponent - 15).clamp_min(0)
        step = (1 << shift).float()
        acc = ((aq @ w.T) / step + 0.5).floor().clamp(-32768, 32767)
        out += acc * da * (peak.T * ((divisor // 2 if fwht else 128) / 127) * step)
    return out


@torch.no_grad()
def refine(x, weight, d, idx, levels, lut, group, fwht, hessian=None, metrics=None):
    """Search adjacent HQ block scales with fixed legacy and Hessian bounds.

    The INT objective uses a short activation replay. The Hessian covers
    additional calibration tokens in the same (possibly AWQ-scaled) basis.
    Only accept changes that preserve both legacy bounds for each channel.
    """
    if d.dtype not in (torch.uint8, torch.float16) or idx.dtype != torch.uint8:
        raise ValueError("Expected UE5M3 or FP16 scales and byte indices")
    if (
        x.ndim != 2
        or weight.ndim != 2
        or idx.ndim != 3
        or d.shape != idx.shape[:2]
        or x.shape[1] != weight.shape[1]
        or weight.shape != (len(d), d.shape[1] * idx.shape[-1])
    ):
        raise ValueError("Inconsistent activation, weight and block shapes")
    if hessian is not None and hessian.shape != (x.shape[1], x.shape[1]):
        raise ValueError("Expected the input Hessian in weight coordinates")
    x, weight = x.float(), weight.float()

    def decode(raw):
        return lut[raw.long()] if raw.dtype == torch.uint8 else raw.float()

    scales = decode(d)
    codes = levels[idx.long()]
    decoded = (scales[..., None] * codes).flatten(1)
    if not len(x) or not len(d):
        return d, idx, decoded

    target = x @ weight.T
    legacy_err = x @ decoded.T - target
    error = simulate(x, scales, codes, group, fwht, len(levels)) - target
    initial_loss = best_loss = error.square().sum(0)
    bound = legacy_err.square().sum(0)
    best_d, best_ids = d, idx
    mids = 0.5 * (levels[:-1] + levels[1:])
    blocks = x.reshape(len(x), -1, idx.shape[-1]).transpose(0, 1)

    width = idx.shape[-1]
    h = x.T @ x / len(x) if hessian is None else hessian.float()
    # Per-block Hessian diagonals give the exact quadratic term when a
    # single scale changes. Compute the cross-block linear term only once.
    hdiag = (
        h.reshape(len(h) // width, width, -1, width)
        .diagonal(dim1=0, dim2=2)
        .movedim(-1, 0)
    )
    grad = (decoded - weight) @ h

    def consider(candidate, ids):
        nonlocal best_d, best_ids, best_loss
        sc = decode(candidate)
        q = levels[ids.long()]
        pred = x @ (sc[..., None] * q).flatten(1).T
        legacy = (pred - target).square().sum(0)
        replay = simulate(x, sc, q, group, fwht, len(levels))
        loss = (replay - target).square().sum(0)
        better = (loss < best_loss) & (legacy <= bound)
        change = (sc[..., None] * q).flatten(1) - decoded
        cost = (change * (2 * grad + change @ h)).sum(1)
        better &= cost <= 0
        best_d = torch.where(better[:, None], candidate, best_d)
        best_ids = torch.where(better[:, None, None], ids, best_ids)
        best_loss = torch.where(better, loss, best_loss)

    for offset in (-1, 1):
        if d.dtype == torch.float16:
            raw = (scales * (1 + 0.02 * offset)).clamp(-65504, 65504).half()
        else:
            raw = torch.where(d == 0, 0, (d.int() + offset).clamp(1, 247)).byte()
        alt = decode(raw)
        # IQ4 scales can be negative. A zero scale has no preference between
        # codes, so keep its original bytes when an adjacent block wins.
        nonzero = alt[..., None] != 0
        denom = torch.where(nonzero, alt[..., None], 1.0)
        ids = torch.bucketize(weight.reshape_as(idx) / denom, mids).byte()
        ids = torch.where(nonzero, ids, idx)
        consider(raw, ids)

        # Estimate the change in squared error for a single block with fixed
        # indices. Validate the best proposal by replaying the complete row:
        # changing even one block can affect the peak and the HMX shift.
        dw = (alt - scales)[..., None] * codes
        dy = torch.bmm(blocks, dw.permute(1, 2, 0))
        cost = dy.square().sum(1)
        regular = cost + 2 * (dy * legacy_err).sum(1)
        score = cost + 2 * (dy * error).sum(1)
        quad = torch.bmm(dw.transpose(0, 1), hdiag).transpose(0, 1)
        prior = (dw * (2 * grad.reshape_as(idx) + quad)).sum(-1).T
        valid = (regular <= 0) & (prior <= 0)
        choose = score.masked_fill(~valid, torch.inf).argmin(0)[:, None]
        raw = torch.where(valid.T, raw, d)
        consider(d.scatter(1, choose, raw.gather(1, choose)), idx)

    if metrics is not None:
        # Keep these counters on device until the layer is complete.
        metrics[0] += initial_loss.sum(dtype=torch.float64)
        metrics[1] += best_loss.sum(dtype=torch.float64)
        metrics[2] += (best_loss < initial_loss).sum()

    return (
        best_d,
        best_ids,
        (decode(best_d)[..., None] * levels[best_ids.long()]).flatten(1),
    )


class ExpertReplay:
    """Layer-local samples and metrics for Qwen4 routed projection replay."""

    max_rows = 128

    def __init__(self, group, fwht, offsets, levels, lut):
        # Runtime auto selects gate/up at K=2048. Down at K=512 stays
        # on its legacy path. An explicit K group opts into all projections.
        self.group = 2048 if group == "auto" else group
        self.fwht = fwht
        self.offsets = offsets
        self.levels = levels
        self.lut = lut
        self.names = ("gate", "up") if group == "auto" else ("gate", "up", "down")
        self.selection = torch.arange(self.max_rows, device=levels.device)
        self.metrics = torch.zeros(
            len(self.names), 3, dtype=torch.float64, device=levels.device
        )

    @torch.no_grad()
    def apply(self, x, sorted_tokens, first, gate, up, down):
        """Update an expert batch of (weights, scales, codes, decoded, Hessian)."""
        for i in range(len(gate[0])):
            e = first + i
            start, end = self.offsets[e : e + 2]
            if start == end:
                continue
            rows = sorted_tokens[start:end]
            if len(rows) > self.max_rows:
                rows = rows[self.selection * (len(rows) - 1) // (self.max_rows - 1)]
            inputs = x[rows].float()
            for p, name in enumerate(self.names):
                weights, scales, ids, decoded, hessian = (gate, up, down)[p]
                samples = inputs
                if name == "down":
                    # Reconstruct down in the same AWQ coordinates as its Hessian.
                    samples = torch.nn.functional.silu(inputs @ gate[0][i].T) * (
                        inputs @ up[0][i].T
                    )
                scales[i], ids[i], decoded[i] = refine(
                    samples,
                    weights[i],
                    scales[i],
                    ids[i],
                    self.levels,
                    self.lut,
                    self.group,
                    self.fwht,
                    hessian[i],
                    self.metrics[p],
                )

    def summary(self):
        counts = [b - a for a, b in zip(self.offsets, self.offsets[1:])]
        return {
            "experts_replayed": len(counts) - counts.count(0),
            "experts_without_samples": counts.count(0),
            "routed_rows_replayed": sum(min(self.max_rows, count) for count in counts),
            "projections": {
                name: {
                    "sse_before": before,
                    "sse_after": after,
                    "channels_changed": int(changed),
                }
                for name, (before, after, changed) in zip(
                    self.names, self.metrics.tolist()
                )
            },
        }
